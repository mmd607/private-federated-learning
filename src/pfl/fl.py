"""Federated optimisation from scratch: FedAvg (McMahan et al. 2017), FedProx (Li et al. 2020), SCAFFOLD
(Karimireddy et al. 2020) and user-level DP-FedAvg (McMahan et al. 2018), plus centralised and local-only
baselines, DP-SGD training and a loss-threshold membership-inference attack."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from torch.nn.utils import parameters_to_vector as to_vec
from torch.nn.utils import vector_to_parameters as from_vec

from .data import C, D, FederatedData, pooled
from .dp import dp_sgd_step, epsilon


def mlp(hidden: int = 128) -> nn.Module:
    return nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, C))


@torch.no_grad()
def accuracy(model, X, y) -> float:
    return float((model(torch.from_numpy(X)).argmax(1).numpy() == y).mean())


def _sgd_steps(model, X, y, epochs, lr, batch, rng, extra_grad=None):
    """Plain local SGD; `extra_grad(model)` returns a flat vector added to the gradient (FedProx / SCAFFOLD)."""
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    steps = 0
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            i = perm[s:s + batch]
            loss = F.cross_entropy(model(Xt[i]), yt[i])
            model.zero_grad(set_to_none=True)
            loss.backward()
            with torch.no_grad():
                g = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
                if extra_grad is not None:
                    g = g + extra_grad(model)
                from_vec(to_vec(model.parameters()) - lr * g, model.parameters())
            steps += 1
    return steps


def run_federated(fd: FederatedData, algo: str = "fedavg", rounds: int = 200, clients_per_round: int = 10,
                  local_epochs: int = 2, lr: float = 0.05, batch: int = 32, mu: float = 0.1, seed: int = 0,
                  dp: dict | None = None, eval_every: int = 10, hidden: int = 128):
    """algo in {fedavg, fedprox, scaffold}. dp = dict(clip=..., sigma=...) turns FedAvg into user-level
    DP-FedAvg: Poisson client sampling with q = clients_per_round / N, per-client update clipping, Gaussian
    noise on the sum, and division by the expected number of clients."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = mlp(hidden)
    w = to_vec(model.parameters()).detach().clone()
    N = len(fd.clients)
    sizes = np.array([len(c[1]) for c in fd.clients])
    c_glob = torch.zeros_like(w)
    c_loc = [torch.zeros_like(w) for _ in range(N)] if algo == "scaffold" else None
    q = clients_per_round / N
    curve, t0 = [], time.time()
    for r in range(rounds):
        if dp is None:
            chosen = rng.choice(N, clients_per_round, replace=False)
        else:
            chosen = np.flatnonzero(rng.random(N) < q)
        deltas, weights, dcs = [], [], []
        for k in chosen:
            X, y = fd.clients[k]
            from_vec(w, model.parameters())
            if algo == "fedprox":
                extra = lambda m: mu * (to_vec(m.parameters()) - w)
            elif algo == "scaffold":
                corr = c_glob - c_loc[k]
                extra = lambda m, corr=corr: corr
            else:
                extra = None
            K = _sgd_steps(model, X, y, local_epochs, lr, batch, rng, extra)
            w_k = to_vec(model.parameters()).detach()
            delta = w_k - w
            if algo == "scaffold":  # option II control-variate update
                c_new = c_loc[k] - c_glob + (w - w_k) / (K * lr)
                dcs.append(c_new - c_loc[k])
                c_loc[k] = c_new
            if dp is not None:
                delta = delta * min(1.0, dp["clip"] / (delta.norm().item() + 1e-12))
            deltas.append(delta)
            weights.append(sizes[k])
        if dp is None:
            if deltas:
                wts = torch.tensor(weights, dtype=torch.float32)
                w = w + (torch.stack(deltas) * (wts / wts.sum())[:, None]).sum(0)
        else:
            total = torch.stack(deltas).sum(0) if deltas else torch.zeros_like(w)
            noise = torch.randn(w.shape) * dp["sigma"] * dp["clip"]
            w = w + (total + noise) / (q * N)
        if algo == "scaffold" and dcs:
            c_glob = c_glob + torch.stack(dcs).sum(0) / N
        if (r + 1) % eval_every == 0 or r == rounds - 1:
            from_vec(w, model.parameters())
            curve.append((r + 1, accuracy(model, fd.X_test, fd.y_test)))
    from_vec(w, model.parameters())
    out = dict(algo=algo, final_acc=curve[-1][1], curve=curve, seconds=time.time() - t0)
    if dp is not None:
        out["epsilon"] = epsilon(q, dp["sigma"], rounds, dp.get("delta", 1e-5))[0]
    return out, model


def run_centralised(X, y, X_test, y_test, epochs=30, lr=0.05, batch=64, seed=0, hidden=128, weight_decay=0.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = mlp(hidden)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    steps = epochs * math.ceil(len(X) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            i = perm[s:s + batch]
            loss = F.cross_entropy(model(Xt[i]), yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return accuracy(model, X_test, y_test), model


def run_local_only(fd: FederatedData, epochs=20, lr=0.05, seed=0):
    """Every client trains alone on its own data; mean accuracy on the global test set."""
    accs = []
    for k, (X, y) in enumerate(fd.clients[:30]):
        a, _ = run_centralised(X, y, fd.X_test, fd.y_test, epochs=epochs, lr=lr, batch=32, seed=seed + k)
        accs.append(a)
    return float(np.mean(accs))


def run_dp_sgd(X, y, X_test, y_test, sigma, clip=1.0, epochs=30, expected_batch=128, lr=0.5, seed=0, hidden=128,
               delta=1e-5):
    """DP-SGD with Poisson sampling (rate q = expected_batch / n) and per-example clipping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    model = mlp(hidden)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    n = len(X)
    q = expected_batch / n
    steps = int(epochs / q)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = np.flatnonzero(rng.random(n) < q)
        dp_sgd_step(model, opt, Xt[i], yt[i], F.cross_entropy, clip, sigma, expected_batch, g)
        sched.step()
    eps = epsilon(q, sigma, steps, delta)[0] if sigma > 0 else math.inf
    return accuracy(model, X_test, y_test), eps, model


# ------------------------------------------------------------------ membership inference
@torch.no_grad()
def per_example_loss(model, X, y):
    return F.cross_entropy(model(torch.from_numpy(X)), torch.from_numpy(y), reduction="none").numpy()


def mia_auc(model, X_in, y_in, X_out, y_out) -> float:
    """Loss-threshold attack (Yeom et al. 2018): members tend to have lower loss. AUC 0.5 = no leakage."""
    s_in, s_out = -per_example_loss(model, X_in, y_in), -per_example_loss(model, X_out, y_out)
    scores = np.r_[s_in, s_out]
    labels = np.r_[np.ones(len(s_in)), np.zeros(len(s_out))]
    ranks = rankdata(scores)                       # average ranks, so ties count as half (Mann-Whitney U)
    n1, n0 = labels.sum(), len(labels) - labels.sum()
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
