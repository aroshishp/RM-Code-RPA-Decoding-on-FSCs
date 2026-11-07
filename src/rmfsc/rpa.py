"""Recursive Projection-Aggregation (RPA) decoding of RM codes (Ye & Abbe).

Implements, as numba kernels operating on LLR vectors (L > 0 favours bit 0):

* ``rpa``  -- soft RPA for general binary-input memoryless channels
  (Ye--Abbe Algorithms 3, 4 and 9): projection onto the cosets of all n-1
  one-dimensional subspaces with the exact two-bit LLR combination (13),
  recursive decoding of the RM(r-1, m-1) quotient codes (first-order codes
  are decoded exactly by the fast Hadamard transform), and aggregation by
  averaging the sign-corrected partner LLRs.  Iterated at most ``nmax`` times,
  stopping once every LLR changes by at most ``theta`` in relative terms.

* ``srpa`` -- Simplified RPA for high-rate codes (Ye--Abbe Sec. V, Algs. 6, 7):
  projection onto the C(m, 2) two-dimensional subspaces span(e_i, e_j) only,
  using the four-bit combination (14) and estimate (15); recursion reduces the
  order by two and finishes with the ordinary RPA at order <= 2.

Coset labelling.  For a 1-D subspace B = {0, z0} with most-significant set
bit j, the coset representatives are the points with bit j cleared, and the
label of a coset is the representative with bit j deleted.  This is a linear
bijection E/B -> F_2^{m-1}, so the quotient code is RM(r-1, m-1) in the
standard coordinates (checked in tests/test_rm.py).  Similarly for the 2-D
subspaces span(e_i, e_j) the label deletes bits i and j.

All recursion levels share one preallocated workspace (no allocation inside
the recursion), which matters because a single RM(3, 7) decode makes ~10^5
recursive calls.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .fht import fht_inplace

DEFAULT_THETA = 0.05


def default_nmax(m: int) -> int:
    """Ye--Abbe use N_max = ceil(m / 2) at every level of the recursion."""
    return (m + 1) // 2


@njit(cache=True)
def boxplus(a, b):
    """LLR of the XOR of two independent bits: log((1+e^{a+b}) / (e^a+e^b))."""
    s = 1.0
    if a < 0.0:
        s = -s
    if b < 0.0:
        s = -s
    m = min(abs(a), abs(b))
    return s * m + np.log1p(np.exp(-abs(a + b))) - np.log1p(np.exp(-abs(a - b)))


TMAX = 1.0 - 2.0**-52


@njit(cache=True)
def _tanh_half(L):
    t = np.tanh(0.5 * L)
    if t > TMAX:
        return TMAX
    if t < -TMAX:
        return -TMAX
    return t


@njit(cache=True)
def _llr_of_t(t):
    """2 atanh(t): the LLR whose tanh(L/2) is t."""
    return np.log((1.0 + t) / (1.0 - t))


@njit(cache=True)
def _insert_zero(t, j):
    """Insert a zero bit at position j of integer t."""
    return (t & ((1 << j) - 1)) | ((t >> j) << (j + 1))


@njit(cache=True)
def _msb(x):
    j = -1
    while x:
        x >>= 1
        j += 1
    return j


WS_FLOAT = 10     # workspace size factors (multiples of n)
WS_UINT8 = 2


@njit(cache=True)
def _fht_decode_ws(L, out_c, w):
    """Exact ML decoding of RM(1, m) using workspace w (len >= n)."""
    n = L.shape[0]
    v = w[:n]
    for z in range(n):
        v[z] = L[z]
    fht_inplace(v)
    best = 0
    bestval = -1.0
    for u in range(n):
        a = abs(v[u])
        if a > bestval:
            bestval = a
            best = u
    out_c[0] = 1 if v[best] < 0.0 else 0
    h = 1
    j = 0
    while h < n:
        bit = (best >> j) & 1
        for z in range(h):
            out_c[z + h] = out_c[z] ^ bit
        h <<= 1
        j += 1


@njit(cache=True)
def _base_cases(L, m, r, out_c, out_L, wf):
    """Handle r >= m (full space), r == 0 (repetition) and r == 1 (FHT)."""
    n = 1 << m
    if r >= m:
        for z in range(n):
            out_c[z] = 1 if L[z] < 0.0 else 0
            out_L[z] = L[z]
        return True
    if r == 0:
        s = 0.0
        for z in range(n):
            s += L[z]
        bit = 1 if s < 0.0 else 0
        for z in range(n):
            out_c[z] = bit
            out_L[z] = s
        return True
    if r == 1:
        _fht_decode_ws(L, out_c, wf)
        for z in range(n):
            out_L[z] = L[z]
        return True
    return False


@njit(cache=True)
def _rpa_ws(L, m, r, nmax, theta, out_c, out_L, wf, wu):
    """Soft RPA (Ye--Abbe Alg. 9) for one LLR vector; wf/wu are workspaces."""
    if _base_cases(L, m, r, out_c, out_L, wf):
        return
    n = 1 << m
    half = n >> 1
    Lcur = wf[0:n]
    cumu = wf[n:2 * n]
    T = wf[2 * n:3 * n]
    proj = wf[3 * n:3 * n + half]
    sub_L = wf[3 * n + half:4 * n]
    sub_c = wu[0:half]
    cwf = wf[4 * n:]
    cwu = wu[half:]
    for z in range(n):
        Lcur[z] = L[z]
    inv = 1.0 / (n - 1)
    for _ in range(nmax):
        for z in range(n):
            cumu[z] = 0.0
            T[z] = _tanh_half(Lcur[z])
        for z0 in range(1, n):
            j = _msb(z0)
            for t in range(half):
                a = _insert_zero(t, j)
                proj[t] = _llr_of_t(T[a] * T[a ^ z0])     # = boxplus(L[a], L[a^z0])
            _rpa_ws(proj, m - 1, r - 1, nmax, theta, sub_c, sub_L, cwf, cwu)
            for t in range(half):
                a = _insert_zero(t, j)
                b = a ^ z0
                if sub_c[t] == 0:
                    cumu[a] += Lcur[b]
                    cumu[b] += Lcur[a]
                else:
                    cumu[a] -= Lcur[b]
                    cumu[b] -= Lcur[a]
        changed = 0
        for z in range(n):
            v = cumu[z] * inv
            if abs(v - Lcur[z]) > theta * abs(Lcur[z]):
                changed += 1
            Lcur[z] = v
        if changed == 0:
            break
    for z in range(n):
        out_c[z] = 1 if Lcur[z] < 0.0 else 0
        out_L[z] = Lcur[z]


@njit(cache=True)
def _srpa_ws(L, m, r, nmax, theta, out_c, out_L, wf, wu):
    """Simplified RPA (Ye--Abbe Algs. 6-7) for one LLR vector."""
    if r <= 2 or r >= m:
        _rpa_ws(L, m, r, nmax, theta, out_c, out_L, wf, wu)
        return
    n = 1 << m
    q = n >> 2
    npairs = m * (m - 1) // 2
    Lcur = wf[0:n]
    cumu = wf[n:2 * n]
    T = wf[2 * n:3 * n]
    proj = wf[3 * n:3 * n + q]
    sub_L = wf[3 * n + q:3 * n + 2 * q]
    sub_c = wu[0:q]
    cwf = wf[3 * n + 2 * q:]
    cwu = wu[q:]
    scale0 = 0.0
    for z in range(n):
        Lcur[z] = L[z]
        scale0 += abs(L[z])
    inv = 1.0 / npairs
    for _ in range(nmax):
        for z in range(n):
            cumu[z] = 0.0
            T[z] = _tanh_half(Lcur[z])
        for i in range(m):
            bi = 1 << i
            for j in range(i + 1, m):
                bj = 1 << j
                for t in range(q):
                    a = _insert_zero(_insert_zero(t, i), j)
                    proj[t] = _llr_of_t(T[a] * T[a | bi] * T[a | bj] * T[a | bi | bj])
                _srpa_ws(proj, m - 2, r - 2, nmax, theta, sub_c, sub_L, cwf, cwu)
                for t in range(q):
                    a = _insert_zero(_insert_zero(t, i), j)
                    b = a | bi
                    c = a | bj
                    d = a | bi | bj
                    s = 1.0 - 2.0 * sub_c[t]
                    ta = T[a]
                    tb = T[b]
                    tc = T[c]
                    td = T[d]
                    cumu[a] += s * _llr_of_t(tb * tc * td)
                    cumu[b] += s * _llr_of_t(ta * tc * td)
                    cumu[c] += s * _llr_of_t(ta * tb * td)
                    cumu[d] += s * _llr_of_t(ta * tb * tc)
        # Deviation from Ye--Abbe: the 3-way box-plus in (15) shrinks LLR
        # magnitudes ~cubically per iteration, which underflows to 0 through
        # nested recursion levels.  Rescale to the input's mean |LLR| (does
        # not change any sign).
        tot = 0.0
        for z in range(n):
            tot += abs(cumu[z])
        rescale = inv if tot == 0.0 else scale0 / tot
        changed = 0
        for z in range(n):
            v = cumu[z] * rescale
            if abs(v - Lcur[z]) > theta * abs(Lcur[z]):
                changed += 1
            Lcur[z] = v
        if changed == 0:
            break
    for z in range(n):
        out_c[z] = 1 if Lcur[z] < 0.0 else 0
        out_L[z] = Lcur[z]


@njit(cache=True)
def rpa_core(L, m, r, nmax, theta, out_c, out_L):
    """Soft RPA decoding of one LLR vector of RM(r, m) (allocates a workspace)."""
    n = 1 << m
    _rpa_ws(L, m, r, nmax, theta, out_c, out_L,
            np.empty(WS_FLOAT * n), np.empty(WS_UINT8 * n, dtype=np.uint8))


@njit(cache=True)
def srpa_core(L, m, r, nmax, theta, out_c, out_L):
    """Simplified RPA decoding of one LLR vector of RM(r, m)."""
    n = 1 << m
    _srpa_ws(L, m, r, nmax, theta, out_c, out_L,
             np.empty(WS_FLOAT * n), np.empty(WS_UINT8 * n, dtype=np.uint8))


@njit(cache=True)
def rpa_batch(L, m, r, nmax, theta):
    """Decode a batch of LLR vectors (B, 2**m) with soft RPA."""
    B = L.shape[0]
    n = 1 << m
    C = np.empty((B, n), dtype=np.uint8)
    Lo = np.empty((B, n))
    wf = np.empty(WS_FLOAT * n)
    wu = np.empty(WS_UINT8 * n, dtype=np.uint8)
    for b in range(B):
        _rpa_ws(L[b], m, r, nmax, theta, C[b], Lo[b], wf, wu)
    return C, Lo


@njit(cache=True)
def srpa_batch(L, m, r, nmax, theta):
    """Decode a batch of LLR vectors (B, 2**m) with Simplified RPA."""
    B = L.shape[0]
    n = 1 << m
    C = np.empty((B, n), dtype=np.uint8)
    Lo = np.empty((B, n))
    wf = np.empty(WS_FLOAT * n)
    wu = np.empty(WS_UINT8 * n, dtype=np.uint8)
    for b in range(B):
        _srpa_ws(L[b], m, r, nmax, theta, C[b], Lo[b], wf, wu)
    return C, Lo
