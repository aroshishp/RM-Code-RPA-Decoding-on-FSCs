"""Tests for the extension-1 additions: new FSC families, analysis tools, automorphism ensembles."""

import itertools

import numpy as np
import pytest

from rmfsc import RMCode, RPADecoder
from rmfsc.analysis import (dispersion_index, error_count_pmf, fw_curve, mixing_tv, pkcr_depth,
                            pkcr_tv_bound, predict_bler)
from rmfsc.bcjr import bcjr_extrinsic, loglik
from rmfsc.capacity import iid_rate, sym_capacity
from rmfsc.channels import (PR_TARGETS, fsmc_rayleigh, ge_from_stats, isi_awgn,
                            memoryless_equivalent)
from rmfsc.montecarlo import channel_from_spec
from rmfsc.receivers import Receiver, Scheme, run_frames
from rmfsc.rm import affine_permutation


# ------------------------------------------------------------------ channels
@pytest.mark.parametrize("K", [2, 3, 8])
def test_fsmc_matches_rayleigh_ber_and_is_reversible(K):
    f = fsmc_rayleigh(K, 6.3, 0.01)
    g = 10 ** 0.63
    eps = f.emission[:, 0, 1]
    assert np.isclose(f.stationary @ eps, 0.5 * (1 - np.sqrt(g / (1 + g))), rtol=1e-6)
    assert np.allclose(f.stationary, 1.0 / K)
    Phi = f.P.sum(axis=2)[:, 0, :]
    assert np.allclose(Phi * f.stationary[:, None], (Phi * f.stationary[:, None]).T)  # detailed balance
    assert np.all(np.diff(eps) < 0)               # states ordered from deep fade to good


@pytest.mark.parametrize("name", list(PR_TARGETS))
def test_isi_channel_structure(name):
    c = isi_awgn(PR_TARGETS[name], 2.0, levels=8)
    L = len(PR_TARGETS[name]) - 1
    assert c.K == 2**L and c.Ny == 8
    assert np.allclose(c.P.sum(axis=(2, 3)), 1.0)
    T = c.P.sum(axis=2)                           # Pr(s' | s, x): deterministic shift register
    for s, x in itertools.product(range(c.K), range(2)):
        assert np.isclose(T[s, x, ((s << 1) | x) % c.K], 1.0)
    assert not c.is_fading and np.allclose(c.stationary, 1.0 / c.K)


def test_isi_bcjr_matches_brute_force():
    rng = np.random.default_rng(3)
    c = isi_awgn(PR_TARGETS["EPR4"], 1.0, levels=6)
    n = 7
    x = rng.integers(0, 2, size=(1, n), dtype=np.uint8)
    y, _ = c.simulate(x, rng)
    La = rng.normal(0, 1.5, size=(1, n))
    Le = bcjr_extrinsic(c, y, La)[0]
    allx = np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.uint8)
    ll = loglik(c, allx, np.repeat(y, len(allx), axis=0))
    prior = -(allx * La[0]).sum(axis=1) - np.log1p(np.exp(-La[0])).sum()   # log Pr(x) up to const
    for i in range(n):
        w = ll + prior + allx[:, i] * La[0, i]                 # remove bit i's own prior
        l0 = np.logaddexp.reduce(w[allx[:, i] == 0])
        l1 = np.logaddexp.reduce(w[allx[:, i] == 1])
        assert np.isclose(Le[i], l0 - l1, atol=1e-6)


def test_memoryless_equivalent_has_same_marginals_and_iid_rate():
    c = isi_awgn(PR_TARGETS["dicode"], 2.0)
    m = memoryless_equivalent(c)
    assert m.K == 1 and np.allclose(m.memoryless, c.memoryless)
    assert np.isclose(iid_rate(m), iid_rate(c))
    cs, _ = sym_capacity(m, n=20_000, reps=2, rng=np.random.default_rng(0))
    assert abs(cs - iid_rate(c)) < 0.02


def test_channel_specs_build():
    for spec in ({"type": "fsmc", "K": 4, "snr_db": 6.3, "fd_t": 0.01},
                 {"type": "isi", "target": "EPR4", "snr_db": 2.0},
                 {"type": "memoryless", "base": {"type": "isi", "target": "EPR4", "snr_db": 2.0}}):
        assert channel_from_spec(spec) is channel_from_spec(dict(spec))     # cached


# ------------------------------------------------------------------ analysis
def test_dispersion_index_two_state_closed_form():
    A = ge_from_stats(0.1, 10, 0.005, 0.5)
    pB, pG = 0.1, 0.9
    lam = 1 - A.P.sum(axis=2)[0, 0, 1] - A.P.sum(axis=2)[1, 0, 0]
    eb = pG * 0.005 + pB * 0.5
    D = 1 + 2 * pG * pB * (0.5 - 0.005) ** 2 * lam / (1 - lam) / (eb * (1 - eb))
    assert np.isclose(dispersion_index(A), D)
    bsc = ge_from_stats(0.3, 4, 0.05, 0.05)       # identical states: no memory in the noise
    assert np.isclose(dispersion_index(bsc), 1.0)


def test_error_count_pmf_matches_simulation():
    rng = np.random.default_rng(5)
    f = fsmc_rayleigh(4, 6.3, 0.02)
    n = 64
    pmf = error_count_pmf(f, n)
    assert np.isclose(pmf.sum(), 1.0)
    y, _ = f.simulate(np.zeros((100_000, n), np.uint8), rng)
    emp = np.bincount(y.sum(axis=1), minlength=n + 1) / 100_000
    assert np.abs(pmf - emp).max() < 0.005
    bsc = ge_from_stats(0.3, 4, 0.05, 0.05)
    from scipy.stats import binom
    assert np.allclose(error_count_pmf(bsc, 50), binom.pmf(np.arange(51), 50, 0.05))


def test_pkcr_bound_decreases_with_depth_and_vanishes_for_isi():
    A = ge_from_stats(0.1, 10, 0.005, 0.5)
    vals = [pkcr_tv_bound(A, 4, 12, g) for g in range(0, 6)]
    assert all(b2 <= b1 + 1e-12 for b1, b2 in zip(vals, vals[1:]))
    epr4 = isi_awgn(PR_TARGETS["EPR4"], 2.0)
    assert mixing_tv(epr4, [3])[0] < 1e-12          # state = last 3 inputs: exact after 3 uses
    assert pkcr_depth(epr4, 4, 10) == 1
    assert pkcr_depth(A, 4, 10) >= 4


def test_predict_bler_reduces_to_binomial_average():
    from scipy.stats import binom
    pmf = binom.pmf(np.arange(65), 64, 0.1)
    wg = np.arange(0, 65, 4)
    f = 1 / (1 + np.exp(-(wg - 12) / 2))
    exact = np.sum(pmf * 1 / (1 + np.exp(-(np.arange(65) - 12) / 2)))
    assert abs(predict_bler(pmf, wg, f) - exact) < 1e-3


def test_fw_curve_tail_respects_zero_failure_points():
    # a bounded-distance-like cliff: no failures up to w = 3, then 55% at w = 4
    w = np.array([1, 2, 3, 4, 5, 6, 7])
    e = np.array([0, 0, 0, 2206, 3522, 3933, 4000])
    F = np.array([20000, 20000, 20000, 4000, 4000, 4000, 4000])
    f = fw_curve(w, e, F, 32)
    assert np.all(np.diff(f) >= 0)
    assert np.allclose(f[4:8], e[3:] / F[3:])            # observed rates kept
    assert f[3] <= 0.5 / 20000 * (1 + 1e-9)               # at most half a failure expected
    assert np.all(f[8:] == 1.0)
    # gradual tail: the slope of the first two failure points is kept
    w = np.array([30, 33, 36, 39, 42, 45])
    e = np.array([0, 0, 0, 1, 7, 170])
    F = np.array([1875, 1875, 1875, 1875, 1875, 1500])
    f = fw_curve(w, e, F, 512)
    lg = {k: np.log(f[k] / (1 - f[k])) for k in (36, 39)}
    slope = (np.log(7 / 1868) - np.log(1 / 1874)) / 3
    assert abs((lg[39] - lg[36]) / 3 - slope) < 1e-9


# ------------------------------------------------------- automorphism ensembles
def test_affine_permutation_is_code_automorphism():
    rng = np.random.default_rng(8)
    for r, m in [(1, 5), (2, 6), (3, 7)]:
        code = RMCode(r, m)
        _, c = code.random_codewords(20, rng)
        for _ in range(3):
            perm = affine_permutation(m, rng)
            assert sorted(perm) == list(range(code.n))
            assert code.is_codeword(c[:, perm]).all()


def test_automorphism_ensemble_outputs_codewords_and_helps():
    rng = np.random.default_rng(9)
    code = RMCode(4, 8)
    _, c = code.random_codewords(150, rng)
    p = 0.04
    y = c ^ (rng.random(c.shape) < p)
    L = np.log((1 - p) / p) * (1 - 2.0 * y)
    plain = RPADecoder(code).decode(L)
    ens = RPADecoder(code, n_aut=4)
    out = ens.decode(L)
    assert code.is_codeword(out).all()
    assert (out != c).any(axis=1).sum() <= (plain != c).any(axis=1).sum()
    C, metric = ens.candidates(L[:5])
    assert C.shape == (5, 4, code.n) and metric.shape == (5, 4)


# ---------------------------------------------------------------- receivers
def test_genie_x_and_turbo_run_on_isi():
    rng = np.random.default_rng(10)
    code = RMCode(2, 6)
    c = isi_awgn(PR_TARGETS["EPR4"], 2.0)
    res = {}
    for kind in ("memoryless", "bcjr", "turbo", "genie_x"):
        rx = Receiver(Scheme(kind, kind, interleaver="random", siso_list_t=1), code, c)
        res[kind] = run_frames(rx, 300, rng)["errors"]
    # equalisation must matter on EPR4, and the known-other-inputs genie is the easiest case
    assert res["genie_x"] <= res["turbo"] <= res["bcjr"] < res["memoryless"]
