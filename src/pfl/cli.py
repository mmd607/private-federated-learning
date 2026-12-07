"""pfl: federated learning and differential privacy from scratch.

  pfl all             every experiment + figure (~1 h on CPU)
  pfl all --quick     smoke test
  pfl epsilon --q 0.01 --sigma 1.1 --steps 10000     privacy accountant
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .data import make_federated, pooled
from .dp import epsilon, noise_for_epsilon
from .fl import mia_auc, run_centralised, run_dp_sgd, run_federated, run_local_only

CLIP, DP_LR = 0.3, 0.5


def exp_heterogeneity(alphas=(100.0, 1.0, 0.1), seeds=(0, 1, 2), rounds=120, local_epochs=5, quick=False, verbose=True):
    rows, curves = [], {}
    for alpha in alphas:
        fd = make_federated(alpha=alpha, seed=0, n_clients=20 if quick else 100, mean_size=100 if quick else 300)
        X, y = pooled(fd)
        cen = [run_centralised(X, y, fd.X_test, fd.y_test, epochs=3 if quick else 20, seed=s)[0] for s in seeds]
        loc = run_local_only(fd, epochs=3 if quick else 20)
        rows.append(dict(alpha=alpha, method="centralised (pooled data)", acc=float(np.mean(cen)), sd=float(np.std(cen))))
        rows.append(dict(alpha=alpha, method="local only (each client alone)", acc=loc, sd=None))  # one run, mean of 30 clients
        for algo in ("fedavg", "fedprox", "scaffold"):
            accs, hit = [], []
            for s in seeds:
                r, _ = run_federated(fd, algo, rounds=rounds, local_epochs=local_epochs, seed=s, eval_every=5 if not quick else 1,
                                     clients_per_round=10 if not quick else 4)
                c = np.array(r["curve"])
                curves[(alpha, algo, s)] = c
                accs.append(float(c[-3:, 1].mean()))
                reach = c[c[:, 1] >= 0.80, 0]
                hit.append(float(reach[0]) if len(reach) else math.inf)
            rows.append(dict(alpha=alpha, method=algo, acc=float(np.mean(accs)), sd=float(np.std(accs)),
                             rounds_to_80=float(np.median(hit))))
        if verbose:
            for r in rows[-5:]:
                extra = f"  rounds to 80%: {r['rounds_to_80']:.0f}" if "rounds_to_80" in r and np.isfinite(r["rounds_to_80"]) else ""
                print(f"  alpha={alpha:<6g} {r['method']:32s} acc {r['acc']:.3f}" + (f" +/- {r['sd']:.3f}" if r["sd"] is not None else " (one run, mean of 30 clients)") + extra)
    return rows, curves, fd.bayes_acc


def exp_dp_sgd(eps_list=(0.5, 1.0, 2.0, 4.0, 8.0), epochs=15, batch=256, quick=False, verbose=True):
    fd = make_federated(alpha=1.0, seed=0, n_clients=20 if quick else 100, mean_size=100 if quick else 300)
    X, y = pooled(fd)
    q = batch / len(y)
    steps = int(epochs / q)
    rows = []
    acc, _ = run_centralised(X, y, fd.X_test, fd.y_test, epochs=epochs)
    rows.append(dict(epsilon=math.inf, sigma=0.0, acc=acc))
    acc, _, _ = run_dp_sgd(X, y, fd.X_test, fd.y_test, sigma=0.0, clip=CLIP, epochs=epochs, expected_batch=batch, lr=DP_LR)
    rows.append(dict(epsilon=math.inf, sigma=0.0, acc=acc, note="clipping only, no noise"))
    for e in eps_list:
        s = noise_for_epsilon(e, q, steps)
        acc, e_chk, _ = run_dp_sgd(X, y, fd.X_test, fd.y_test, sigma=s, clip=CLIP, epochs=epochs, expected_batch=batch, lr=DP_LR)
        rows.append(dict(epsilon=e_chk, sigma=s, acc=acc))
    if verbose:
        print(f"  n = {len(y)}, q = {q:.4f}, {steps} steps, delta = 1e-5")
        for r in rows:
            print(f"  epsilon {r['epsilon']:>5.2f}  sigma {r['sigma']:.2f}  accuracy {r['acc']:.3f}  {r.get('note', '')}")
    return rows, fd.bayes_acc


def exp_dp_fedavg(n_clients_list=(100, 1000, 5000), eps=2.0, rounds=200, per_round=(10, 50, 100), quick=False, verbose=True):
    """User-level DP: the guarantee covers a client's ENTIRE dataset. Utility depends on how many users there are."""
    rows = []
    for N, m in zip(n_clients_list, per_round):
        fd = make_federated(alpha=1.0, seed=1, n_clients=N, mean_size=60, n_test=5000)
        q = m / N
        sigma = noise_for_epsilon(eps, q, rounds)
        base, _ = run_federated(fd, "fedavg", rounds=rounds, clients_per_round=m, local_epochs=2, eval_every=rounds // 4)
        dp, _ = run_federated(fd, "fedavg", rounds=rounds, clients_per_round=m, local_epochs=2, eval_every=rounds // 4,
                              dp=dict(clip=1.0, sigma=sigma))
        rows.append(dict(clients=N, per_round=m, sigma=sigma, epsilon=dp["epsilon"], acc_nonprivate=base["final_acc"],
                         acc_dp=dp["final_acc"], noise_std_on_mean=sigma * 1.0 / m))
        if verbose:
            r = rows[-1]
            print(f"  {N:5d} clients ({m} per round)  sigma {sigma:.2f}  epsilon {r['epsilon']:.2f}  "
                  f"non-private {r['acc_nonprivate']:.3f}  DP-FedAvg {r['acc_dp']:.3f}")
    return rows


def exp_membership(n_train=1000, epochs=300, eps_list=(1.0, 8.0), quick=False, verbose=True):
    fd = make_federated(alpha=1.0, seed=2, n_clients=20 if quick else 100, mean_size=100 if quick else 300)
    X, y = pooled(fd)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    tr, out = perm[:n_train], perm[n_train:2 * n_train]
    rows = []
    acc, model = run_centralised(X[tr], y[tr], fd.X_test, fd.y_test, epochs=epochs, lr=0.05, batch=32, hidden=256)
    rows.append(dict(model="non-private (overfits)", epsilon=math.inf, test_acc=acc,
                     train_acc=float((model(torch.from_numpy(X[tr])).argmax(1).numpy() == y[tr]).mean()),
                     mia_auc=mia_auc(model, X[tr], y[tr], X[out], y[out])))
    batch = 100
    q, steps = batch / n_train, int(epochs / 3 / (batch / n_train))
    for e in eps_list:
        s = noise_for_epsilon(e, q, steps)
        acc, e_chk, model = run_dp_sgd(X[tr], y[tr], fd.X_test, fd.y_test, sigma=s, clip=CLIP, epochs=epochs // 3,
                                       expected_batch=batch, lr=DP_LR, hidden=256)
        rows.append(dict(model="DP-SGD", epsilon=e_chk, test_acc=acc,
                         train_acc=float((model(torch.from_numpy(X[tr])).argmax(1).numpy() == y[tr]).mean()),
                         mia_auc=mia_auc(model, X[tr], y[tr], X[out], y[out])))
    if verbose:
        for r in rows:
            print(f"  {r['model']:24s} epsilon {r['epsilon']:>5.2f}  train acc {r['train_acc']:.3f}  test acc {r['test_acc']:.3f}  "
                  f"attack AUC {r['mia_auc']:.3f}")
    return rows


def plot(res, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    het, curves, bayes = res["heterogeneity"]
    alphas = sorted({r["alpha"] for r in het}, reverse=True)
    colors = {"fedavg": "#2563eb", "fedprox": "#16a34a", "scaffold": "#dc2626"}
    for j, a in enumerate([alphas[0], alphas[-1]]):
        ax = axes[0, j]
        for algo, c in colors.items():
            cs = [v for (al, alg, _), v in curves.items() if al == a and alg == algo]
            if not cs:
                continue
            m = np.mean([v[:, 1] for v in cs], 0)
            ax.plot(cs[0][:, 0], m, color=c, label=algo)
        cen = [r["acc"] for r in het if r["alpha"] == a and r["method"].startswith("centralised")][0]
        ax.axhline(cen, color="k", ls=":", label="centralised")
        ax.axhline(bayes, color="k", ls="--", label="Bayes-optimal")
        ax.set(xlabel="communication round", ylabel="test accuracy", ylim=(0.4, 0.95),
               title=f"Label skew alpha = {a:g} ({'IID' if a >= 100 else 'non-IID'})")
        ax.legend(fontsize=8)
    ax = axes[0, 2]
    methods = ["local only (each client alone)", "fedavg", "fedprox", "scaffold", "centralised (pooled data)"]
    x = np.arange(len(alphas))
    for i, mth in enumerate(methods):
        v = [next(r["acc"] for r in het if r["alpha"] == a and r["method"] == mth) for a in alphas]
        ax.bar(x + (i - 2) * 0.16, v, 0.16, label=mth.split(" (")[0])
    ax.set_xticks(x, [f"alpha={a:g}" for a in alphas])
    ax.axhline(bayes, color="k", ls="--", lw=0.8)
    ax.set(ylim=(0.3, 0.95), ylabel="test accuracy", title="Final accuracy by heterogeneity")
    ax.legend(fontsize=7)
    dps, _ = res["dp_sgd"]
    ax = axes[1, 0]
    e = [r["epsilon"] for r in dps if np.isfinite(r["epsilon"])]
    ax.plot(e, [r["acc"] for r in dps if np.isfinite(r["epsilon"])], "o-", color="#2563eb", label="DP-SGD")
    ax.axhline(dps[0]["acc"], color="k", ls=":", label="non-private")
    ax.axhline(dps[1]["acc"], color="grey", ls="--", label="clipping only")
    ax.set_xscale("log")
    ax.set(xlabel="epsilon (delta = 1e-5)", ylabel="test accuracy", title="Record-level privacy: DP-SGD")
    ax.legend(fontsize=8)
    fed = res["dp_fedavg"]
    ax = axes[1, 1]
    n = [r["clients"] for r in fed]
    ax.plot(n, [r["acc_nonprivate"] for r in fed], "o-", color="k", label="FedAvg (non-private)")
    ax.plot(n, [r["acc_dp"] for r in fed], "s-", color="#dc2626", label=f"DP-FedAvg, user-level epsilon = {fed[0]['epsilon']:.0f}")
    ax.set_xscale("log")
    ax.set(xlabel="number of clients", ylabel="test accuracy", title="User-level privacy needs many users")
    ax.legend(fontsize=8)
    mia = res["membership"]
    ax = axes[1, 2]
    lab = [f"{r['model']}\n(eps={'inf' if not np.isfinite(r['epsilon']) else round(r['epsilon'], 1)})" for r in mia]
    ax.bar(lab, [r["mia_auc"] for r in mia], color=["#dc2626"] + ["#2563eb"] * (len(mia) - 1))
    ax.axhline(0.5, color="k", ls="--", label="random guessing")
    ax.set(ylabel="membership-inference AUC", ylim=(0.4, max(0.8, max(r["mia_auc"] for r in mia) + 0.05)),
           title="Does the model leak who was in the training set?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = out / "benchmark.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pfl", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a_all = sub.add_parser("all")
    a_all.add_argument("--quick", action="store_true")
    a_all.add_argument("--out", type=Path, default=Path("outputs"))
    a_all.add_argument("--no-plot", action="store_true")
    a_eps = sub.add_parser("epsilon")
    a_eps.add_argument("--q", type=float, required=True)
    a_eps.add_argument("--sigma", type=float, required=True)
    a_eps.add_argument("--steps", type=int, required=True)
    a_eps.add_argument("--delta", type=float, default=1e-5)
    a = ap.parse_args(argv)
    if a.cmd == "epsilon":
        e, order = epsilon(a.q, a.sigma, a.steps, a.delta)
        print(f"epsilon = {e:.3f} at delta = {a.delta:g} (best RDP order {order})")
        return 0
    q = a.quick
    res = {}
    print("== heterogeneity: centralised vs local vs FedAvg / FedProx / SCAFFOLD")
    res["heterogeneity"] = exp_heterogeneity(seeds=(0,) if q else (0, 1, 2), rounds=4 if q else 120,
                                             local_epochs=1 if q else 5, quick=q)
    print("== record-level DP: DP-SGD")
    res["dp_sgd"] = exp_dp_sgd(eps_list=(1.0, 8.0) if q else (0.5, 1.0, 2.0, 4.0, 8.0), epochs=1 if q else 15, quick=q)
    print("== user-level DP: DP-FedAvg vs number of clients")
    res["dp_fedavg"] = exp_dp_fedavg((50, 200) if q else (100, 1000, 5000), rounds=8 if q else 200,
                                     per_round=(5, 10) if q else (10, 50, 100), quick=q)
    print("== membership inference")
    res["membership"] = exp_membership(n_train=200 if q else 1000, epochs=6 if q else 300, quick=q)
    a.out.mkdir(parents=True, exist_ok=True)
    ser = dict(res)
    rows, curves, bayes = res["heterogeneity"]
    ser["heterogeneity"] = dict(rows=rows, bayes_acc=bayes,
                                curves={f"{k[0]}|{k[1]}|{k[2]}": v.tolist() for k, v in curves.items()})
    ser["dp_sgd"] = dict(rows=res["dp_sgd"][0], bayes_acc=res["dp_sgd"][1])
    (a.out / "results.json").write_text(json.dumps(ser, indent=1, default=float).replace("Infinity", '"inf"'))
    if not a.no_plot:
        print(f"Plot: {plot(res, a.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
