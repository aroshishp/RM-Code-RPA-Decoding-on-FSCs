import itertools
from collections import Counter

import numpy as np
import pytest

from rmfsc.bcjr import loglik
from rmfsc.channels import gilbert_elliott
from rmfsc.frontends import block_llrs, memoryless_llrs
from rmfsc.montecarlo import MCRunner, clopper_pearson
from rmfsc.receivers import Receiver, Scheme, run_frames
from rmfsc.rm import RMCode
from rmfsc.scrambling import BlockScrambler, _invertible, sample_gl2

GE = gilbert_elliott(0.02, 0.1, 0.005, 0.5)
GE_SPEC = {"type": "ge", "p_gb": 0.02, "p_bg": 0.1, "eps_g": 0.005, "eps_b": 0.5}


def test_gl2_sampling_is_uniform_and_invertible():
    rng = np.random.default_rng(0)
    A = sample_gl2(60000, 2, rng)
    cnt = Counter(map(tuple, A))
    assert len(cnt) == 6                                 # |GL(2,2)| = 6
    assert max(cnt.values()) / min(cnt.values()) < 1.1
    A8 = sample_gl2(500, 8, rng)
    assert all(_invertible(a, 8) for a in A8)


@pytest.mark.parametrize("mode", ["none", "beta", "affine"])
def test_scrambler_is_bijective_per_block(mode):
    rng = np.random.default_rng(1)
    scr = BlockScrambler(4, mode)
    cols, beta = scr.draw(3, 64, rng)
    xs = np.array(list(itertools.product((0, 1), repeat=4)), dtype=np.uint8)
    for k in range(16):
        c = np.zeros((16, 64), dtype=np.uint8)
        c[:, 4 * k:4 * k + 4] = xs
        z = scr.scramble(c, np.repeat(cols[:1], 16, 0), np.repeat(beta[:1], 16, 0))
        assert len({tuple(r) for r in z[:, 4 * k:4 * k + 4]}) == 16


def test_block_frontend_without_scrambling_equals_memoryless_on_ge():
    rng = np.random.default_rng(2)
    x = rng.integers(0, 2, size=(10, 64), dtype=np.uint8)
    y, _ = GE.simulate(x, rng)
    cols, beta = BlockScrambler(8, "none").draw(10, 64, rng)
    assert np.allclose(block_llrs(GE, y, 8, cols, beta), memoryless_llrs(GE, y), atol=1e-9)


@pytest.mark.parametrize("b", [2, 4])
def test_block_frontend_matches_brute_force(b):
    rng = np.random.default_rng(3)
    scr = BlockScrambler(b, "affine")
    cols, beta = scr.draw(1, 4 * b, rng)
    c = rng.integers(0, 2, size=(1, 4 * b), dtype=np.uint8)
    y, _ = GE.simulate(scr.scramble(c, cols, beta), rng)
    L = block_llrs(GE, y, b, cols, beta)[0]
    xs = np.array(list(itertools.product((0, 1), repeat=b)), dtype=np.uint8)[:, ::-1]
    for k in range(4):
        # posterior over the code bits of block k under the stationary block channel
        full = np.zeros((len(xs), 4 * b), dtype=np.uint8)
        full[:, k * b:(k + 1) * b] = xs
        cc = np.repeat(cols, len(xs), 0)
        bb = np.repeat(beta, len(xs), 0)
        z = scr.scramble(full, cc, bb)[:, k * b:(k + 1) * b]
        post = np.exp(loglik(GE, z, np.repeat(y[:, k * b:(k + 1) * b], len(xs), 0)))
        for j in range(b):
            ref = np.log(post[xs[:, j] == 0].sum()) - np.log(post[xs[:, j] == 1].sum())
            assert np.isclose(L[k * b + j], ref, atol=1e-8)


SCHEMES = [
    Scheme("naive", "memoryless"),
    Scheme("interleaved", "memoryless", interleaver="random"),
    Scheme("block-interleaved", "memoryless", interleaver="block", b=4),
    Scheme("pkcr-b4-joint", "pkcr", b=4, g=0, scramble="affine"),
    Scheme("pkcr-b2-g2", "pkcr", b=2, g=2, scramble="affine"),
    Scheme("pkcr-b4-none", "pkcr", b=4, g=1, scramble="none"),
    Scheme("pkcr-b4-blockint", "pkcr", b=4, g=0, scramble="affine", interleaver="block"),
    Scheme("pkcr-b4-blockint-g1", "pkcr", b=4, g=1, scramble="beta", interleaver="block"),
    Scheme("bcjr", "bcjr"),
    Scheme("genie", "genie"),
    Scheme("genie-int", "genie", interleaver="random"),
    Scheme("turbo-list", "turbo", turbo_iters=3, siso="list", siso_list_t=2),
    Scheme("turbo-list-int", "turbo", turbo_iters=3, siso="list", siso_list_t=2, interleaver="random"),
    Scheme("turbo-agg", "turbo", turbo_iters=3, siso="agg", alpha=0.5),
]


def test_block_interleaver_keeps_blocks_contiguous():
    from rmfsc.receivers import make_permutation
    p = make_permutation("block", 64, 8, 0)
    assert sorted(p) == list(range(64))
    assert (np.diff(p.reshape(8, 8), axis=1) == 1).all()


def test_interleaved_bcjr_uniform_priors_equal_memoryless():
    """Interleaving does not change the uniform-prior collapse on GE."""
    from rmfsc.bcjr import bcjr_extrinsic
    rx = Receiver(Scheme("b", "bcjr", interleaver="random"), RMCode(2, 6), GE)
    rng = np.random.default_rng(9)
    _, c = RMCode(2, 6).random_codewords(50, rng)
    y, _ = GE.simulate(rx.transmit_map(c, None), rng)
    assert np.allclose(rx.to_code(bcjr_extrinsic(GE, y)), rx.to_code(memoryless_llrs(GE, y)))


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.name)
def test_receivers_decode_clean_channel(scheme):
    clean = gilbert_elliott(0.02, 0.1, 1e-6, 1e-6)
    rx = Receiver(scheme, RMCode(2, 6), clean)
    res = run_frames(rx, 20, np.random.default_rng(4))
    assert res["errors"] == 0


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.name)
def test_receivers_on_ge_and_ml_bound(scheme):
    rx = Receiver(scheme, RMCode(2, 6), GE)
    res = run_frames(rx, 300, np.random.default_rng(5))
    assert 0 <= res["ml_lb"] <= res["undetected"] <= res["errors"] < 300


def test_bcjr_with_perfect_feedback_recovers_state_information():
    """Channel half of the turbo loop: if the decoder feeds back the true code
    bits, the error positions are known and the BCJR extrinsic LLRs separate
    Good-state positions (reliable) from Bad-state positions (unreliable), unlike
    the memoryless LLRs, which have the same magnitude everywhere.  (They cannot
    equal the genie LLRs: a short Bad run without flips is never ruled out.)"""
    from rmfsc.bcjr import bcjr_extrinsic
    rng = np.random.default_rng(6)
    x = rng.integers(0, 2, size=(50, 512), dtype=np.uint8)
    y, st = GE.simulate(x, rng)
    Le = bcjr_extrinsic(GE, y, 30.0 * (1.0 - 2.0 * x))
    l_mem = abs(GE.memoryless_llr[0])                       # ~2.85 for this channel
    good, bad = np.abs(Le[st == 0]), np.abs(Le[st == 1])
    assert np.median(good) > l_mem + 1.0
    assert np.median(bad) < 0.5
    assert np.mean(np.sign(Le[st == 0]) == 1.0 - 2.0 * y[st == 0]) > 0.99


def test_turbo_exploits_memory_where_ml_does():
    """In a regime where true-channel ML clearly beats memoryless ML on RM(2,5)
    (Gilbert channel, eps_G = 0, short bursts), turbo equalization with an exact
    MAP SISO and true-likelihood candidate selection captures that gain."""
    from rmfsc.channels import ge_from_stats
    ch = ge_from_stats(0.1, 4, 0.0, 0.5)
    code = RMCode(2, 5)
    naive = run_frames(Receiver(Scheme("naive", "memoryless"), code, ch), 1500,
                       np.random.default_rng(7), ml_lb=False)
    turbo = run_frames(Receiver(Scheme("t", "turbo", turbo_iters=4, siso="map", alpha=0.5),
                                code, ch), 1500, np.random.default_rng(7), ml_lb=False)
    assert turbo["errors"] < 0.9 * naive["errors"]


def test_mc_runner_serial_and_parallel_agree_on_counts():
    sch = Scheme("naive", "memoryless")
    with MCRunner(workers=0) as mc:
        a = mc.run_point(sch, 2, 6, GE_SPEC, target_errors=10**9, max_frames=400, chunk=200, seed=7)
    assert a["frames"] == 400 and a["bler_lo"] <= a["bler"] <= a["bler_hi"]
    lo, hi = clopper_pearson(0, 100)
    assert lo == 0.0 and 0.03 < hi < 0.04
