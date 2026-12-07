# private-federated-learning: federated learning and differential privacy, from scratch

Hospitals, phones and banks hold data that cannot be pooled. **Federated learning** trains one model without moving the data. **Differential privacy** bounds what the model can reveal about any single record or user. This project implements both from scratch in PyTorch and measures what each costs, on federated data with a **known Bayes-optimal accuracy**, so every number has a ceiling:

| | Implemented |
|---|---|
| **Federated optimisation** | **FedAvg** (McMahan et al. 2017), **FedProx** (proximal term), **SCAFFOLD** (control variates, option II), plus centralised and local-only baselines |
| **Non-IID clients** | label skew from Dirichlet(α), per-client covariate shift, log-normal dataset sizes |
| **Privacy accountant** | **Rényi-DP of the Poisson-subsampled Gaussian mechanism** (exact integer-order formula, Mironov et al. 2019), composition, conversion to (ε, δ) with the Canonne–Kamath–Steinke bound, noise calibration by bisection |
| **Record-level DP** | **DP-SGD**: per-example gradients with `torch.func` (vmap + grad), per-example clipping, Gaussian noise, Poisson sampling |
| **User-level DP** | **DP-FedAvg** (McMahan et al. 2018): Poisson client sampling, per-client update clipping, noise on the sum |
| **Attack** | **membership inference** by loss threshold (Yeom et al. 2018), scored by AUC |

**Data.** Features x ~ N(μ_client, I) in 40-d; labels are *sampled* from softmax(teacher(x)/τ), where the teacher is a fixed random 2-layer network and there are 10 classes. Because labels are noisy by construction, the best achievable accuracy is E[max_c p(c|x)] = **0.920**, computed exactly. A 2-layer MLP (128 hidden units) trained on all the pooled data reaches 0.84–0.855.

![Benchmark](docs/benchmark.png)

## 1. Federated vs centralised under heterogeneity

100 clients (≈ 33k records in total), 10 clients per round, 5 local epochs, 120 rounds, 3 seeds:

| Label skew | centralised (pooled) | local only (each client alone) | FedAvg | FedProx (μ = 0.1) | SCAFFOLD | rounds to 80%: FedAvg / FedProx / SCAFFOLD |
|---|---|---|---|---|---|---|
| α = 100 (≈ IID) | 0.842 ± 0.001 | 0.490 | 0.828 ± 0.002 | 0.830 ± 0.002 | **0.840 ± 0.004** | 20 / 20 / 20 |
| α = 1 | 0.851 ± 0.003 | 0.408 | 0.839 ± 0.003 | 0.841 ± 0.003 | **0.845 ± 0.002** | 20 / 20 / 20 |
| α = 0.1 (1–2 classes per client) | 0.839 ± 0.001 | **0.197** | 0.811 ± 0.009 | **0.812 ± 0.009** | 0.794 ± 0.019 | 40 / 40 / 60 |

("local only" is the mean over 30 clients, one run each. The ± values are standard deviations over 3 seeds; the seeds vary initialisation and client sampling, and the data partition is fixed.)

- **Federation is what makes learning possible at all.** Alone, a client with 1–2 classes reaches 20% test accuracy. Federated, the same clients reach 81%, within 3 points of pooling all the data.
- **Heterogeneity costs about 3 points of accuracy and doubles the rounds needed to reach 80%.** With near-IID clients, FedAvg is within 1.4 points of centralised training.
- **SCAFFOLD helps on mild skew and hurts on extreme skew.** Its control variates correct client drift when they are up to date. Here, with partial participation (10% of clients per round), each client's variate is refreshed only every ~10 rounds, and on α = 0.1 the stale corrections make training noisier (larger seed variance, slower to 80%). This is a known practical weakness that the convergence theory does not show. FedProx's proximal term changes little at μ = 0.1.
- Every method stays 8–11 points below the Bayes ceiling (0.920). The gap is the model and the data size, not federation: centralised training is just as far from it.

## 2. Record-level privacy: DP-SGD

Same pooled data (n = 32,722), expected batch 256 (q = 0.0078), 15 epochs (1,917 steps), δ = 10⁻⁵, clipping norm 0.3:

| ε | noise multiplier σ | Test accuracy |
|---|---|---|
| ∞ (plain SGD) | 0 | 0.855 |
| ∞ (clipping only) | 0 | 0.828 |
| 8 | 0.62 | 0.818 |
| 4 | 0.79 | 0.811 |
| 2 | 1.04 | 0.803 |
| 1 | 1.59 | 0.765 |
| 0.5 | 2.76 | 0.653 |

- **At ε = 8, DP-SGD loses 3.7 points, and 2.7 of them come from clipping alone, not from noise.** Clipping biases the gradient: per-example gradients larger than 0.3 are shrunk, which slows learning on hard examples.
- **The privacy/utility curve is flat down to ε ≈ 2 and falls steeply below it.** ε = 1 costs 9 points, ε = 0.5 costs 20.
- The noise multiplier for each ε is computed by the accountant and checked by recomputing ε after training (the table shows the achieved ε).

## 3. User-level privacy needs many users

DP-FedAvg protects a client's **entire** dataset (ε = 2, δ = 10⁻⁵, 200 rounds, update clipping norm 1.0):

| Clients | Sampled per round | Noise multiplier σ | Noise std on the averaged update | Non-private FedAvg | **DP-FedAvg** |
|---|---|---|---|---|---|
| 100 | 10 | 3.24 | 0.324 | 0.781 | **0.106** (chance) |
| 1,000 | 50 | 1.80 | 0.036 | 0.816 | **0.528** |
| 5,000 | 100 | 1.05 | 0.011 | 0.803 | **0.731** |

**The same privacy guarantee goes from useless to practical as the population grows.** Noise is added once per round to the *sum* of updates, so its effect on the *average* shrinks as 1/(clients per round). A lower sampling rate also amplifies privacy, which allows a smaller σ. With 100 users, ε = 2 destroys the model; with 5,000 it costs 7 points. This is why user-level DP is deployed by companies with millions of devices, and why it is hard for, say, a consortium of 20 hospitals.

## 4. Does the model leak who was in the training set?

A deliberately overfitted model (1,000 training records, 256-unit MLP, 300 epochs) against DP-SGD models on the same records, attacked with the loss-threshold membership test (1,000 members vs 1,000 non-members):

| Model | Train accuracy | Test accuracy | Attack AUC |
|---|---|---|---|
| non-private | 1.000 | 0.698 | **0.765** |
| DP-SGD, ε = 8 | 0.609 | 0.386 | 0.597 |
| DP-SGD, ε = 1 | 0.220 | 0.161 | **0.522** |

- **The overfitted model leaks badly**: an attacker who only sees per-record losses tells members from non-members with AUC 0.77.
- **DP pushes the attack towards a coin flip (0.52 at ε = 1), but on 1,000 records it also destroys utility** (16% test accuracy, barely above the 10% chance level). Privacy is cheap with lots of data (Section 2: n = 32k, 5 points at ε = 2) and very expensive with little. The ε guarantee is per record, and each record's influence must be hidden among only 999 others.
- The DP models were trained for 100 epochs against the non-private model's 300; this is not an equal-compute comparison of accuracy.

## Honest caveats

- **The DP hyper-parameters (clipping norm 0.3, learning rate 0.5) were chosen by looking at test accuracy at ε = 1 and ε = 8.** Tuning on the private data itself consumes privacy budget that is not counted here, which is standard practice in papers but optimistic. The reported ε covers training only.
- Synthetic data with a small MLP. The qualitative findings (clipping bias, user-level DP needs scale, stale SCAFFOLD variates under partial participation) match the literature; the exact numbers belong to this setup.
- 3 seeds for the federated comparison; the differences between FedAvg and FedProx (≤ 0.002) are within noise.
- No secure aggregation. The server sees individual client updates in plain FedAvg; DP-FedAvg's guarantee assumes a trusted aggregator adding the noise.
- The membership attack is the simplest one. Stronger attacks (shadow models, LiRA) would give higher AUCs on the non-private model; DP's bound holds against all of them.

## Usage

```bash
pip install -e ".[dev]"
pytest -q                                  # 13 tests, ~1 min on CPU
pfl all --out outputs                      # full benchmark, ~1 hour on a laptop CPU
pfl all --quick --out /tmp/q --no-plot     # smoke test
pfl epsilon --q 0.01 --sigma 1.1 --steps 1000   # the accountant on its own
```

```python
from pfl.data import make_federated
from pfl.fl import run_federated

fd = make_federated(n_clients=100, alpha=0.1)
result, model = run_federated(fd, "scaffold", rounds=100, clients_per_round=10)
private, _ = run_federated(fd, "fedavg", rounds=100, dp=dict(clip=1.0, sigma=1.0))
print(result["final_acc"], private["final_acc"], private["epsilon"])
```

## Layout

```
src/pfl/
  data.py   teacher network, exact Bayes accuracy, Dirichlet label skew, covariate and quantity skew
  dp.py     RDP accountant (subsampled Gaussian), epsilon <-> sigma, per-example gradients, DP-SGD step
  fl.py     FedAvg / FedProx / SCAFFOLD / DP-FedAvg, centralised, local-only, DP-SGD training, membership attack
  cli.py    the four experiments and the figure
tests/      13 tests: accountant reduces to the Gaussian mechanism at q = 1, amplification by subsampling,
            sigma <-> epsilon round trip, per-example gradients match a loop, clipped-sum sensitivity bound,
            FedAvg matches centralised on IID data, Bayes accuracy is an upper bound, ...
```

## References

- McMahan, Moore, Ramage, Hampson & Agüera y Arcas (2017). *Communication-efficient learning of deep networks from decentralized data.* AISTATS.
- Li, Sahu, Zaheer, Sanjabi, Talwalkar & Smith (2020). *Federated optimization in heterogeneous networks (FedProx).* MLSys.
- Karimireddy, Kale, Mohri, Reddi, Stich & Suresh (2020). *SCAFFOLD.* ICML.
- Abadi, Chu, Goodfellow, McMahan, Mironov, Talwar & Zhang (2016). *Deep learning with differential privacy.* CCS.
- McMahan, Ramage, Talwar & Zhang (2018). *Learning differentially private recurrent language models.* ICLR.
- Mironov (2017). *Rényi differential privacy.* CSF. Mironov, Talwar & Zhang (2019). *Rényi DP of the sampled Gaussian mechanism.*
- Canonne, Kamath & Steinke (2020). *The discrete Gaussian for differential privacy.* NeurIPS.
- Yeom, Giacomelli, Fredrikson & Jha (2018). *Privacy risk in machine learning.* CSF.

## License

MIT
