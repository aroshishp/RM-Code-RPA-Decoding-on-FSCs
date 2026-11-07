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
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .fht import decode_rm1_into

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


@njit(cache=True)
def _base_cases(L, m, r, out_c, out_L):
    """Handle r >= m (full space), r == 0 (repetition) and r == 1 (FHT).

    Returns True if a base case was applied.
    """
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
        decode_rm1_into(L, out_c)
        for z in range(n):
            out_L[z] = L[z]
        return True
    return False


@njit(cache=True)
def rpa_core(L, m, r, nmax, theta, out_c, out_L):
    """Soft RPA decoding of one LLR vector of RM(r, m) (Ye--Abbe Alg. 9).

    Writes the hard decision into ``out_c`` and the final (aggregated) LLRs
    into ``out_L``.  ``L`` is not modified.
    """
    if _base_cases(L, m, r, out_c, out_L):
        return
    n = 1 << m
    half = n >> 1
    Lcur = L.copy()
    proj = np.empty(half)
    sub_c = np.empty(half, dtype=np.uint8)
    sub_L = np.empty(half)
    cumu = np.empty(n)
    inv = 1.0 / (n - 1)
    for _ in range(nmax):
        cumu[:] = 0.0
        for z0 in range(1, n):
            j = _msb(z0)
            for t in range(half):
                a = _insert_zero(t, j)
                proj[t] = boxplus(Lcur[a], Lcur[a ^ z0])
            rpa_core(proj, m - 1, r - 1, nmax, theta, sub_c, sub_L)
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
def srpa_core(L, m, r, nmax, theta, out_c, out_L):
    """Simplified RPA (Ye--Abbe Algs. 6-7) for one LLR vector of RM(r, m)."""
    if r <= 2 or r >= m:
        rpa_core(L, m, r, nmax, theta, out_c, out_L)
        return
    n = 1 << m
    q = n >> 2
    npairs = m * (m - 1) // 2
    Lcur = L.copy()
    proj = np.empty(q)
    sub_c = np.empty(q, dtype=np.uint8)
    sub_L = np.empty(q)
    cumu = np.empty(n)
    inv = 1.0 / npairs
    scale0 = 0.0
    for z in range(n):
        scale0 += abs(L[z])
    for _ in range(nmax):
        cumu[:] = 0.0
        for i in range(m):
            bi = 1 << i
            for j in range(i + 1, m):
                bj = 1 << j
                for t in range(q):
                    a = _insert_zero(_insert_zero(t, i), j)
                    proj[t] = boxplus(boxplus(Lcur[a], Lcur[a | bi]),
                                      boxplus(Lcur[a | bj], Lcur[a | bi | bj]))
                srpa_core(proj, m - 2, r - 2, nmax, theta, sub_c, sub_L)
                for t in range(q):
                    a = _insert_zero(_insert_zero(t, i), j)
                    b = a | bi
                    c = a | bj
                    d = a | bi | bj
                    s = 1.0 - 2.0 * sub_c[t]
                    la = Lcur[a]
                    lb = Lcur[b]
                    lc = Lcur[c]
                    ld = Lcur[d]
                    cumu[a] += s * boxplus(boxplus(lb, lc), ld)
                    cumu[b] += s * boxplus(boxplus(la, lc), ld)
                    cumu[c] += s * boxplus(boxplus(la, lb), ld)
                    cumu[d] += s * boxplus(boxplus(la, lb), lc)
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
def rpa_batch(L, m, r, nmax, theta):
    """Decode a batch of LLR vectors (B, 2**m) with soft RPA."""
    B = L.shape[0]
    n = 1 << m
    C = np.empty((B, n), dtype=np.uint8)
    Lo = np.empty((B, n))
    for b in range(B):
        rpa_core(L[b], m, r, nmax, theta, C[b], Lo[b])
    return C, Lo


@njit(cache=True)
def srpa_batch(L, m, r, nmax, theta):
    """Decode a batch of LLR vectors (B, 2**m) with Simplified RPA."""
    B = L.shape[0]
    n = 1 << m
    C = np.empty((B, n), dtype=np.uint8)
    Lo = np.empty((B, n))
    for b in range(B):
        srpa_core(L[b], m, r, nmax, theta, C[b], Lo[b])
    return C, Lo
