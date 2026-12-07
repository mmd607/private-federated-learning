import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as to_vec

from pfl.cli import main
from pfl.data import C, make_federated, make_teacher, pooled
from pfl.dp import dp_sgd_step, epsilon, noise_for_epsilon, per_example_grads, rdp_subsampled_gaussian
from pfl.fl import mia_auc, mlp, run_centralised, run_federated


@pytest.fixture(scope="module")
def small():
    return make_federated(n_clients=12, mean_size=120, alpha=0.3, n_test=2000)


# ------------------------------------------------------------- data
def test_bayes_accuracy_is_an_upper_bound(small):
    X, y = pooled(small)
    acc, _ = run_centralised(X, y, small.X_test, small.y_test, epochs=10)
    assert 1 / C < acc < small.bayes_acc + 0.01
    # the Bayes classifier itself achieves (about) the computed ceiling on the test set
    t = make_teacher(0)
    bayes_pred = t.probs(small.X_test.astype(np.float64)).argmax(1)
    assert (bayes_pred == small.y_test).mean() == pytest.approx(small.bayes_acc, abs=0.02)


def test_dirichlet_alpha_controls_label_skew():
    def skew(alpha):
        fd = make_federated(n_clients=20, mean_size=200, alpha=alpha, n_test=10)
        return np.mean([np.bincount(y, minlength=C).max() / len(y) for _, y in fd.clients])

    assert skew(0.1) > skew(100.0) + 0.3


# ------------------------------------------------------------- accountant
def test_rdp_without_subsampling_is_the_gaussian_mechanism():
    for a in (2, 5, 32):
        assert rdp_subsampled_gaussian(1.0, 1.5, a) == pytest.approx(a / (2 * 1.5 ** 2))
    # the generic formula agrees with the closed form when q -> 1
    assert rdp_subsampled_gaussian(0.999999, 1.5, 8) == pytest.approx(8 / (2 * 1.5 ** 2), rel=1e-3)


def test_subsampling_amplifies_privacy_and_composition_adds_up():
    full = rdp_subsampled_gaussian(1.0, 1.0, 8)
    sub = rdp_subsampled_gaussian(0.01, 1.0, 8)
    assert sub < 0.01 * full * 5  # roughly O(q^2) for small q
    e1, _ = epsilon(0.01, 1.0, 1000)
    e2, _ = epsilon(0.01, 1.0, 4000)
    assert e1 < e2 < 4 * e1  # epsilon grows sub-linearly in the number of steps
    assert epsilon(0.01, 2.0, 1000)[0] < e1  # more noise, more privacy


def test_noise_calibration_round_trips():
    s = noise_for_epsilon(2.0, 0.02, 3000)
    assert epsilon(0.02, s, 3000)[0] == pytest.approx(2.0, abs=0.01)


# ------------------------------------------------------------- DP-SGD
def test_per_example_gradients_match_a_loop():
    torch.manual_seed(0)
    m = mlp(16)
    x, y = torch.randn(5, 40), torch.randint(0, C, (5,))
    g = per_example_grads(m, x, y, F.cross_entropy)
    for i in range(5):
        m.zero_grad()
        F.cross_entropy(m(x[i:i + 1]), y[i:i + 1]).backward()
        for k, p in m.named_parameters():
            assert torch.allclose(g[k][i], p.grad, atol=1e-6)


def test_dp_sgd_step_applies_the_clipped_sum_and_bounds_sensitivity():
    torch.manual_seed(1)
    m = mlp(16)
    x, y = torch.randn(8, 40) * 50, torch.randint(0, C, (8,))
    names = [k for k, _ in m.named_parameters()]
    g = per_example_grads(m, x, y, F.cross_entropy)
    flat = torch.cat([g[k].reshape(8, -1) for k in names], 1)
    clipped = flat * (0.5 / flat.norm(dim=1, keepdim=True)).clamp(max=1)
    assert torch.all(clipped.norm(dim=1) <= 0.5 + 1e-5)
    # removing any one example moves the sum by at most the clipping norm (the sensitivity)
    assert (clipped.sum(0) - clipped[1:].sum(0)).norm() <= 0.5 + 1e-5
    # with lr = 1 and no noise, the step moves the weights by exactly clipped_sum / expected_batch
    before = to_vec(m.parameters()).detach().clone()
    dp_sgd_step(m, torch.optim.SGD(m.parameters(), lr=1.0), x, y, F.cross_entropy, clip=0.5, sigma=0.0, expected_batch=4.0)
    assert torch.allclose(before - to_vec(m.parameters()).detach(), clipped.sum(0) / 4.0, atol=1e-5)


# ------------------------------------------------------------- federated
def test_fedavg_learns_and_matches_centralised_on_iid_data():
    fd = make_federated(n_clients=10, mean_size=200, alpha=100.0, n_test=2000)
    r, _ = run_federated(fd, "fedavg", rounds=60, clients_per_round=5, local_epochs=2)
    X, y = pooled(fd)
    cen, _ = run_centralised(X, y, fd.X_test, fd.y_test, epochs=10)
    assert r["final_acc"] > 0.5 and r["final_acc"] > cen - 0.1


@pytest.mark.parametrize("algo", ["fedprox", "scaffold"])
def test_other_algorithms_run_and_learn(small, algo):
    r, _ = run_federated(small, algo, rounds=40, clients_per_round=4, local_epochs=2, eval_every=10)
    accs = [a for _, a in r["curve"]]
    assert accs[-1] > 0.25 and max(accs) > accs[0]  # well above chance (0.1) on a hard, skewed 12-client setup


def test_dp_fedavg_reports_epsilon_and_more_noise_hurts(small):
    clean, _ = run_federated(small, "fedavg", rounds=15, clients_per_round=6, local_epochs=1, dp=dict(clip=1.0, sigma=0.01))
    noisy, _ = run_federated(small, "fedavg", rounds=15, clients_per_round=6, local_epochs=1, dp=dict(clip=1.0, sigma=20.0))
    assert math.isfinite(noisy["epsilon"]) and noisy["epsilon"] < clean["epsilon"]
    assert clean["final_acc"] > noisy["final_acc"]


def test_membership_auc():
    class Perfect(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(len(x), C)

    X = np.zeros((10, 40), np.float32)
    assert mia_auc(Perfect(), X, np.zeros(10, int), X, np.zeros(10, int)) == pytest.approx(0.5)


def test_cli_quick(tmp_path):
    assert main(["all", "--quick", "--out", str(tmp_path), "--no-plot"]) == 0
    assert (tmp_path / "results.json").exists()
    assert main(["epsilon", "--q", "0.01", "--sigma", "1.1", "--steps", "1000"]) == 0
