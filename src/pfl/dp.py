"""Differential privacy from scratch: an RDP accountant for the Poisson-subsampled Gaussian mechanism and
DP-SGD with per-example gradient clipping.

Accountant (Mironov 2017; Mironov, Talwar & Zhang 2019): for integer order alpha, sampling rate q and noise
multiplier sigma,

    RDP(alpha) = 1/(alpha-1) * log sum_{k=0}^{alpha} C(alpha,k) (1-q)^(alpha-k) q^k exp((k^2 - k) / (2 sigma^2)),

composition over T steps multiplies by T, and RDP converts to (epsilon, delta)-DP with the tighter bound of
Canonne, Kamath & Steinke (2020): eps = rdp + log((alpha-1)/alpha) - (log delta + log alpha)/(alpha-1).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import gammaln, logsumexp
from torch.func import functional_call, grad, vmap

ORDERS = list(range(2, 64)) + [80, 96, 128, 160, 192, 256, 384, 512]


def rdp_subsampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    if q == 0:
        return 0.0
    if q == 1.0:
        return alpha / (2 * sigma ** 2)
    k = np.arange(alpha + 1)
    log_binom = gammaln(alpha + 1) - gammaln(k + 1) - gammaln(alpha - k + 1)
    terms = log_binom + (alpha - k) * math.log1p(-q) + k * math.log(q) + (k * k - k) / (2 * sigma ** 2)
    return float(logsumexp(terms) / (alpha - 1))


def epsilon(q: float, sigma: float, steps: int, delta: float = 1e-5, orders=ORDERS) -> tuple[float, int]:
    """(epsilon, best order) after `steps` compositions of the subsampled Gaussian mechanism."""
    best = (math.inf, None)
    for a in orders:
        rdp = steps * rdp_subsampled_gaussian(q, sigma, a)
        eps = rdp + math.log((a - 1) / a) - (math.log(delta) + math.log(a)) / (a - 1)
        if eps < best[0]:
            best = (eps, a)
    return best


def noise_for_epsilon(target_eps: float, q: float, steps: int, delta: float = 1e-5, lo=0.3, hi=50.0) -> float:
    """Smallest noise multiplier reaching target_eps (bisection; epsilon is decreasing in sigma)."""
    for _ in range(60):
        mid = (lo + hi) / 2
        if epsilon(q, mid, steps, delta)[0] > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


# ------------------------------------------------------------------ DP-SGD
def per_example_grads(model, x, y, loss_fn):
    params = {k: v.detach() for k, v in model.named_parameters()}

    def loss_one(p, xi, yi):
        out = functional_call(model, p, (xi[None],))
        return loss_fn(out, yi[None])

    return vmap(grad(loss_one), in_dims=(None, 0, 0))(params, x, y)


def dp_sgd_step(model, opt, x, y, loss_fn, clip: float, sigma: float, expected_batch: float, generator=None):
    """One DP-SGD step: clip every example's gradient to L2 norm `clip`, sum, add N(0, (sigma*clip)^2), divide
    by the EXPECTED batch size (required for the Poisson-sampling analysis)."""
    names = [k for k, _ in model.named_parameters()]
    if len(x):
        g = per_example_grads(model, x, y, loss_fn)
        flat = torch.cat([g[k].reshape(len(x), -1) for k in names], 1)
        factor = (clip / (flat.norm(dim=1) + 1e-12)).clamp(max=1.0)
    for k, p in model.named_parameters():
        summed = (g[k] * factor.view(-1, *[1] * (g[k].dim() - 1))).sum(0) if len(x) else torch.zeros_like(p)
        noise = torch.randn(p.shape, generator=generator) * sigma * clip
        p.grad = (summed + noise) / expected_batch
    opt.step()
    opt.zero_grad(set_to_none=True)
