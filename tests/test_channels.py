import itertools

import numpy as np
import pytest

from rmfsc.bcjr import bcjr_extrinsic, loglik, loglik_uniform
from rmfsc.capacity import block_rate, csi_rate, iid_rate, sym_capacity
from rmfsc.channels import FSC, fading_bsc, gilbert_elliott


def random_fsc(K=3, Ny=3, seed=0):
    """A random input-dependent FSC (not fading, not symmetric)."""
    rng = np.random.default_rng(seed)
    P = rng.random((K, 2, Ny, K)) + 0.05
    P /= P.sum(axis=(2, 3), keepdims=True)
    return FSC(P, name="Random")


def brute_seq_prob(fsc, x, y):
    """Pr(y | x) by summing over all state sequences (tiny N only)."""
    N = len(x)
    tot = 0.0
    for s in itertools.product(range(fsc.K), repeat=N + 1):
        p = fsc.stationary[s[0]]
        for i in range(N):
            p *= fsc.P[s[i], x[i], y[i], s[i + 1]]
        tot += p
    return tot


def test_ge_stationary_and_statistics():
    ch = gilbert_elliott(0.02, 0.1, 0.01, 0.3)
    pb = 0.02 / 0.12
    assert np.allclose(ch.stationary, [1 - pb, pb])
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, size=(200, 2000), dtype=np.uint8)
    y, s = ch.simulate(x, rng)
    assert abs((s == 1).mean() - pb) < 0.01
    eps_bar = (1 - pb) * 0.01 + pb * 0.3
    assert abs((x != y).mean() - eps_bar) < 0.003
    assert abs(ch.summary()["eps_bar"] - eps_bar) < 1e-12
    # mean Bad-run length ~ 1 / p_bg
    runs = []
    for row in s[:50]:
        d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
        runs.extend(np.flatnonzero(d == -1) - np.flatnonzero(d == 1))
    assert abs(np.mean(runs) - 10.0) < 1.0


@pytest.mark.parametrize("fsc", [gilbert_elliott(0.05, 0.2, 0.02, 0.4), random_fsc()])
def test_loglik_matches_brute_force(fsc):
    rng = np.random.default_rng(1)
    N = 5
    for _ in range(5):
        x = rng.integers(0, 2, N).astype(np.uint8)
        y = rng.integers(0, fsc.Ny, N).astype(np.uint8)
        assert np.isclose(np.exp(loglik(fsc, x, y)[0]), brute_seq_prob(fsc, x, y))
        py = np.mean([brute_seq_prob(fsc, np.array(xx), y)
                      for xx in itertools.product((0, 1), repeat=N)])
        assert np.isclose(np.exp(loglik_uniform(fsc, y)[0]), py)


@pytest.mark.parametrize("fsc", [gilbert_elliott(0.05, 0.2, 0.02, 0.4), random_fsc(seed=3)])
def test_bcjr_extrinsic_matches_brute_force(fsc):
    rng = np.random.default_rng(2)
    N = 5
    y = rng.integers(0, fsc.Ny, N).astype(np.uint8)
    La = rng.normal(0, 2, N)
    Le = bcjr_extrinsic(fsc, y[None], La[None])[0]
    xs = np.array(list(itertools.product((0, 1), repeat=N)), dtype=np.uint8)
    lik = np.array([brute_seq_prob(fsc, xx, y) for xx in xs])
    p0 = 1 / (1 + np.exp(-La))
    prior = np.where(xs == 0, p0, 1 - p0)                       # (2^N, N)
    for i in range(N):
        w = lik * np.prod(np.delete(prior, i, axis=1), axis=1)
        ref = np.log(w[xs[:, i] == 0].sum()) - np.log(w[xs[:, i] == 1].sum())
        assert np.isclose(Le[i], ref, atol=1e-9)


def test_bcjr_uniform_priors_reduce_to_memoryless_on_ge():
    """Key structural fact: on Gilbert--Elliott, BCJR with uniform priors == BSC(eps_bar) LLRs."""
    ch = gilbert_elliott(0.02, 0.1, 0.01, 0.3)
    rng = np.random.default_rng(3)
    x = rng.integers(0, 2, size=(20, 256), dtype=np.uint8)
    y, _ = ch.simulate(x, rng)
    Le = bcjr_extrinsic(ch, y)
    assert np.allclose(Le, ch.memoryless_llr[y], atol=1e-9)


def test_rates_equal_when_memory_is_irrelevant():
    eps = 0.07
    ch = gilbert_elliott(0.1, 0.3, eps, eps)
    target = 1 + eps * np.log2(eps) + (1 - eps) * np.log2(1 - eps)
    assert np.isclose(iid_rate(ch), target)
    assert np.isclose(csi_rate(ch), target)
    for b in (1, 2, 4, 8):
        assert np.isclose(block_rate(ch, b), target)
    c, se = sym_capacity(ch, n=50_000, reps=4, rng=np.random.default_rng(4))
    assert abs(c - target) < 5 * se + 1e-3


def test_rate_ordering_and_methods_agree():
    ch = gilbert_elliott(0.02, 0.1, 0.01, 0.3)
    rng = np.random.default_rng(5)
    Cb = [block_rate(ch, b) for b in (1, 2, 4, 8, 16)]
    assert np.isclose(Cb[0], iid_rate(ch))
    assert all(np.diff(Cb) > 0)
    assert np.isclose(block_rate(ch, 4, "exact"), block_rate(ch, 4, "noise"))
    assert abs(block_rate(ch, 8, "mc", n_samples=100_000, rng=rng) - Cb[3]) < 0.01
    c, se = sym_capacity(ch, n=200_000, reps=6, rng=rng)
    assert Cb[-1] - 3 * se < c < csi_rate(ch)


def test_general_fsc_block_rate_exact_vs_mc():
    fsc = random_fsc(K=3, Ny=3, seed=7)
    ex = block_rate(fsc, 3, "exact")
    mc = block_rate(fsc, 3, "mc", n_samples=200_000, rng=np.random.default_rng(8))
    assert abs(ex - mc) < 0.01


def test_fading_bsc_three_states():
    Phi = [[0.95, 0.04, 0.01], [0.05, 0.9, 0.05], [0.02, 0.08, 0.9]]
    ch = fading_bsc(Phi, [0.005, 0.05, 0.3])
    assert ch.K == 3 and ch.is_fading
    assert np.allclose(ch.stationary @ np.array(Phi), ch.stationary)
    assert iid_rate(ch) < block_rate(ch, 8) < csi_rate(ch)
