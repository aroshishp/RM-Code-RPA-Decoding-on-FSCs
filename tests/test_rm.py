import itertools

import numpy as np
import pytest

from rmfsc.rm import RMCode, interleave_positions, rm_dimension
from rmfsc.rpa import _insert_zero, _msb


def gf2_rank(M: np.ndarray) -> int:
    M = M.copy() % 2
    rank = 0
    rows, cols = M.shape
    for c in range(cols):
        piv = [i for i in range(rank, rows) if M[i, c]]
        if not piv:
            continue
        M[[rank, piv[0]]] = M[[piv[0], rank]]
        for i in range(rows):
            if i != rank and M[i, c]:
                M[i] ^= M[rank]
        rank += 1
    return rank


@pytest.mark.parametrize("m,r", [(3, 1), (4, 2), (5, 2), (6, 3), (7, 3)])
def test_dimension_rank_and_duality(m, r):
    code = RMCode(r, m)
    assert code.k == rm_dimension(m, r) == code.G.shape[0]
    assert gf2_rank(code.G) == code.k
    assert not ((code.G.astype(int) @ code.H.T.astype(int)) % 2).any()
    assert code.G.shape[0] + code.H.shape[0] == code.n


@pytest.mark.parametrize("m,r", [(3, 1), (4, 1), (4, 2), (5, 2)])
def test_min_distance(m, r):
    code = RMCode(r, m)
    u = np.array(list(itertools.product((0, 1), repeat=code.k)), dtype=np.uint8)[1:]
    w = code.encode(u).sum(axis=1)
    assert w.min() == code.dmin == 2 ** (m - r)


def test_is_codeword():
    rng = np.random.default_rng(0)
    code = RMCode(2, 6)
    _, c = code.random_codewords(50, rng)
    assert code.is_codeword(c).all()
    c[:, 3] ^= 1
    assert not code.is_codeword(c).any()


@pytest.mark.parametrize("m,r", [(5, 2), (6, 3), (7, 2)])
def test_quotient_1d_is_rm(m, r):
    """Projection onto cosets of {0, z0} with the RPA labelling gives RM(r-1, m-1)."""
    rng = np.random.default_rng(1)
    code, sub = RMCode(r, m), RMCode(r - 1, m - 1)
    _, c = code.random_codewords(20, rng)
    half = code.n // 2
    for z0 in range(1, code.n):
        j = _msb(z0)
        a = np.array([_insert_zero(t, j) for t in range(half)])
        proj = c[:, a] ^ c[:, a ^ z0]
        assert sub.is_codeword(proj).all(), z0


@pytest.mark.parametrize("m,r", [(5, 3), (6, 4)])
def test_quotient_2d_is_rm(m, r):
    """Projection onto cosets of span(e_i, e_j) (Simplified RPA) gives RM(r-2, m-2)."""
    rng = np.random.default_rng(2)
    code, sub = RMCode(r, m), RMCode(r - 2, m - 2)
    _, c = code.random_codewords(20, rng)
    q = code.n // 4
    for i in range(m):
        for j in range(i + 1, m):
            a = np.array([_insert_zero(_insert_zero(t, i), j) for t in range(q)])
            bi, bj = 1 << i, 1 << j
            proj = c[:, a] ^ c[:, a | bi] ^ c[:, a | bj] ^ c[:, a | bi | bj]
            assert sub.is_codeword(proj).all()


@pytest.mark.parametrize("m,r,h,g", [(7, 3, 1, 2), (8, 2, 2, 1), (8, 3, 3, 2), (6, 2, 0, 3)])
def test_implicit_interleave_is_rm(m, r, h, g):
    """Fixing the interleave bits z gives RM(r, m-g) in (u, w) order (Pfister et al.)."""
    rng = np.random.default_rng(3)
    code, sub = RMCode(r, m), RMCode(r, m - g)
    _, c = code.random_codewords(20, rng)
    seen = np.zeros(code.n, dtype=int)
    for z in range(1 << g):
        pos = interleave_positions(m, h, g, z)
        seen[pos] += 1
        assert sub.is_codeword(c[:, pos]).all()
        # protected blocks of b = 2**h consecutive bits are b*d apart in time
        blocks = pos.reshape(-1, 1 << h)
        assert (np.diff(blocks, axis=1) == 1).all()
        assert (np.diff(blocks[:, 0]) == (1 << h) * (1 << g)).all()
    assert (seen == 1).all()


@pytest.mark.parametrize("m,r", [(5, 2), (6, 2), (6, 3), (7, 3)])
def test_reed_decoder_corrects_up_to_half_distance(m, r):
    rng = np.random.default_rng(4)
    code = RMCode(r, m)
    t = code.dmin // 2 - 1
    u, c = code.random_codewords(200, rng)
    y = c.copy()
    for b in range(len(y)):
        y[b, rng.choice(code.n, size=t, replace=False)] ^= 1
    uh, ch = code.reed_decode(y)
    assert (ch == c).all() and (uh == u).all()
