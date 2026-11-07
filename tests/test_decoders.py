import numpy as np
import pytest

from rmfsc.decoders import RPADecoder
from rmfsc.fht import decode_rm1_batch
from rmfsc.ml import all_codewords, bitwise_map, ml_decode
from rmfsc.rm import RMCode


def awgn_llrs(c, snr_db, rate, rng):
    """BPSK over AWGN at Eb/N0 = snr_db; returns channel LLRs."""
    ebn0 = 10 ** (snr_db / 10)
    sigma = np.sqrt(1.0 / (2 * rate * ebn0))
    x = 1.0 - 2.0 * c
    y = x + sigma * rng.standard_normal(c.shape)
    return 2.0 * y / sigma**2


def brute_ml(code, L):
    C = all_codewords(code)
    return C[np.argmax(L @ (1.0 - 2.0 * C).T, axis=1)]


@pytest.mark.parametrize("m", [3, 5, 7])
def test_fht_decoder_is_ml(m):
    rng = np.random.default_rng(10)
    code = RMCode(1, m)
    L = rng.standard_normal((300, code.n))
    assert (decode_rm1_batch(L) == brute_ml(code, L)).all()


@pytest.mark.parametrize("m,r", [(4, 2), (5, 2), (4, 3)])
def test_coset_ml_equals_brute_force(m, r):
    rng = np.random.default_rng(11)
    code = RMCode(r, m)
    _, c = code.random_codewords(100, rng)
    L = awgn_llrs(c, 1.0, code.rate, rng)
    assert (ml_decode(code, L) == brute_ml(code, L)).all()


@pytest.mark.parametrize("m,r,variant", [(6, 2, "rpa"), (6, 3, "rpa"), (7, 3, "rpa"),
                                         (7, 4, "srpa"), (8, 5, "srpa")])
def test_rpa_decodes_noiseless(m, r, variant):
    rng = np.random.default_rng(12)
    code = RMCode(r, m)
    _, c = code.random_codewords(10, rng)
    L = 3.0 * (1.0 - 2.0 * c)
    assert (RPADecoder(code, variant).decode(L) == c).all()


def test_rpa_corrects_errors_bsc():
    rng = np.random.default_rng(13)
    code = RMCode(2, 7)
    _, c = code.random_codewords(100, rng)
    y = c ^ (rng.random(c.shape) < 0.03).astype(np.uint8)
    L = (1.0 - 2.0 * y) * np.log(0.97 / 0.03)
    assert (RPADecoder(code).decode(L) == c).all(axis=1).mean() > 0.95


def test_rpa_close_to_ml_awgn():
    """Ye--Abbe: RPA is near-ML. Check on RM(2,6), where exact ML is cheap."""
    rng = np.random.default_rng(14)
    code = RMCode(2, 6)
    _, c = code.random_codewords(1500, rng)
    L = awgn_llrs(c, 1.5, code.rate, rng)
    err_rpa = (RPADecoder(code).decode(L) != c).any(axis=1).sum()
    err_ml = (ml_decode(code, L) != c).any(axis=1).sum()
    assert err_ml > 20
    assert err_ml <= err_rpa <= 1.5 * err_ml + 5


def test_rpa_codeword_symmetry():
    """Ye--Abbe Lemma 3: flipping LLR signs by a codeword c0 shifts the output by c0."""
    rng = np.random.default_rng(15)
    code = RMCode(3, 6)
    dec = RPADecoder(code)
    _, c = code.random_codewords(200, rng)
    L = awgn_llrs(c, 2.0, code.rate, rng)
    _, c0 = code.random_codewords(200, rng)
    out1 = dec.decode(L)
    out2 = dec.decode(L * (1.0 - 2.0 * c0))
    assert ((out1 ^ c0) == out2).all(axis=1).mean() > 0.99


def test_rpa_affine_equivariance():
    """RPA commutes with affine automorphisms of the code (up to FP tie effects)."""
    rng = np.random.default_rng(16)
    m, code = 6, RMCode(2, 6)
    dec = RPADecoder(code)
    while True:
        A = rng.integers(0, 2, size=(m, m))
        if round(abs(np.linalg.det(A))) % 2 == 1:
            break
    beta = rng.integers(0, 2, size=m)
    z = ((np.arange(code.n)[:, None] >> np.arange(m)) & 1)
    Tz = (z @ A.T + beta) % 2
    perm = (Tz << np.arange(m)).sum(axis=1)               # T as a permutation of [n]
    _, c = code.random_codewords(200, rng)
    L = awgn_llrs(c, 2.0, code.rate, rng)
    out = dec.decode(L)
    out_perm = dec.decode(L[:, perm])
    assert (out[:, perm] == out_perm).all(axis=1).mean() > 0.98


def test_chase_list_not_worse_than_plain():
    rng = np.random.default_rng(17)
    code = RMCode(3, 7)
    _, c = code.random_codewords(300, rng)
    L = awgn_llrs(c, 2.0, code.rate, rng)
    e0 = (RPADecoder(code).decode(L) != c).any(axis=1).sum()
    e3 = (RPADecoder(code, list_t=3).decode(L) != c).any(axis=1).sum()
    assert e3 <= e0


def test_siso_outputs_consistent():
    rng = np.random.default_rng(18)
    code = RMCode(2, 5)
    _, c = code.random_codewords(200, rng)
    L = awgn_llrs(c, 1.0, code.rate, rng)
    dec = RPADecoder(code, list_t=3)
    ch, Lout, cands = dec.siso(L, "list")
    assert cands.shape == (200, 8, code.n) and code.is_codeword(cands.reshape(-1, code.n)).all()
    assert code.is_codeword(ch).all()
    assert ((Lout < 0) == (ch == 1)).all()
    chm, Lm, _ = dec.siso(L, "map")
    Lb = bitwise_map(code, L)
    assert np.allclose(Lm, Lb)
    # list max-log LLRs have the right sign far more often than not vs exact MAP
    assert (np.sign(Lout) == np.sign(Lm)).mean() > 0.97
