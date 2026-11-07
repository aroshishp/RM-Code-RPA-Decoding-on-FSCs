"""Fast Hadamard transform and exact ML decoding of first-order RM codes.

For an LLR vector L indexed by z in F_2^m, the ML codeword of RM(1, m),
c(z) = u0 + <u, z>, maximises sum_z (-1)^{c(z)} L(z) = (-1)^{u0} Lhat(u),
where Lhat is the Hadamard transform of L (Ye--Abbe, Sec. IV, eqs. (9)-(10)).
The transform below uses natural (Sylvester) ordering, so that
Lhat(u) = sum_z (-1)^{popcount(u & z)} L(z) with the same index convention as
:mod:`rmfsc.rm`.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def parity(x: int) -> int:
    p = 0
    while x:
        p ^= 1
        x &= x - 1
    return p


@njit(cache=True)
def fht_inplace(x):
    """In-place fast Walsh--Hadamard transform of a 1-D float array (len 2**m)."""
    n = x.shape[0]
    h = 1
    while h < n:
        for i in range(0, n, 2 * h):
            for j in range(i, i + h):
                a = x[j]
                b = x[j + h]
                x[j] = a + b
                x[j + h] = a - b
        h *= 2


@njit(cache=True)
def decode_rm1_into(L, out):
    """Exact ML decoding of RM(1, m) from LLRs ``L``; writes bits into ``out``.

    Returns the index u* of the selected linear part and the sign bit u0.
    Ties in |Lhat| are broken towards the smallest index (deterministic).
    """
    n = L.shape[0]
    w = L.copy()
    fht_inplace(w)
    best = 0
    bestval = -1.0
    for u in range(n):
        v = abs(w[u])
        if v > bestval:
            bestval = v
            best = u
    u0 = 1 if w[best] < 0 else 0
    for z in range(n):
        out[z] = u0 ^ parity(best & z)
    return best, u0


@njit(cache=True)
def decode_rm1_batch(L):
    B, n = L.shape
    out = np.empty((B, n), dtype=np.uint8)
    for b in range(B):
        decode_rm1_into(L[b], out[b])
    return out
