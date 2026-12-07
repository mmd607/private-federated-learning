"""Federated classification data with a known Bayes-optimal accuracy.

Features x ~ N(mu_client, I) in 40-d; labels are SAMPLED from softmax(teacher(x) / tau), where the teacher is a
fixed random 2-layer network. The best possible accuracy is therefore E_x[max_c p(c | x)], computable exactly
by Monte Carlo, so every result can be compared with the true ceiling.

Heterogeneity across clients ("non-IID"), as in real cross-device federated learning:
* label skew: each client's class mix is drawn from Dirichlet(alpha); small alpha = few classes per client;
* covariate shift: each client has its own feature offset mu_client;
* quantity skew: client dataset sizes are log-normal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

D, C = 40, 10


@dataclass
class Teacher:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    tau: float

    def probs(self, x):
        h = np.tanh(x @ self.W1 + self.b1)
        z = (h @ self.W2) / self.tau
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)


def make_teacher(seed: int = 0, hidden: int = 32, tau: float = 0.5) -> Teacher:
    rng = np.random.default_rng(seed)
    return Teacher(rng.standard_normal((D, hidden)) / np.sqrt(D) * 0.4, rng.standard_normal(hidden) * 0.5,
                   rng.standard_normal((hidden, C)) * 2.5, tau)


def sample_labels(teacher, x, rng):
    p = teacher.probs(x)
    u = rng.random((len(x), 1))
    return np.minimum((np.cumsum(p, 1) < u).sum(1), C - 1)


def bayes_accuracy(teacher, n: int = 200_000, seed: int = 99) -> float:
    """Accuracy of the Bayes classifier argmax_c p(c | x) on the population x ~ N(0, I)."""
    x = np.random.default_rng(seed).standard_normal((n, D))
    return float(teacher.probs(x).max(1).mean())


@dataclass
class FederatedData:
    clients: list            # list of (X, y) per client
    X_test: np.ndarray       # global test set (IID from the population)
    y_test: np.ndarray
    bayes_acc: float
    alpha: float


def make_federated(n_clients: int = 100, mean_size: int = 300, alpha: float = 0.5, shift: float = 0.3,
                   seed: int = 0, n_test: int = 10_000, teacher: Teacher | None = None) -> FederatedData:
    """Rejection-free construction: draw a big labelled pool per client, then subsample to its class mix."""
    rng = np.random.default_rng(seed)
    teacher = teacher or make_teacher(0)
    sizes = np.maximum(20, rng.lognormal(np.log(mean_size), 0.6, n_clients).astype(int))
    clients = []
    for k in range(n_clients):
        mix = rng.dirichlet(np.full(C, alpha))
        mu = shift * rng.standard_normal(D)
        want = rng.multinomial(sizes[k], mix)
        Xs, ys = [], []
        pool_x = rng.standard_normal((sizes[k] * 30, D)) + mu
        pool_y = sample_labels(teacher, pool_x, rng)
        for c in range(C):
            idx = np.flatnonzero(pool_y == c)[: want[c]]
            Xs.append(pool_x[idx])
            ys.append(pool_y[idx])
        X, y = np.concatenate(Xs), np.concatenate(ys)
        perm = rng.permutation(len(y))
        clients.append((X[perm].astype(np.float32), y[perm].astype(np.int64)))
    Xt = rng.standard_normal((n_test, D))
    yt = sample_labels(teacher, Xt, rng)
    return FederatedData(clients, Xt.astype(np.float32), yt.astype(np.int64), bayes_accuracy(teacher), alpha)


def pooled(fd: FederatedData):
    return np.concatenate([c[0] for c in fd.clients]), np.concatenate([c[1] for c in fd.clients])
