"""Reference decoders for validation: exact ML and exact bitwise MAP.

* :func:`ml_decode` -- exact block-ML decoding of RM(r, m) for memoryless LLR
  metrics.  RM(r, m) is the union of 2**(k - m - 1) cosets of RM(1, m); each
  coset is ML-decoded by one fast Hadamard transform, and the cosets are
  enumerated in Gray-code order.  Feasible for k - m - 1 <= ~22.
* :func:`bitwise_map` -- exact bit-wise a-posteriori LLRs by enumerating all
  2**k codewords (k <= ~18).  Used to validate the turbo-equalization loop
  with an ideal soft-output decoder.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .fht import fht_inplace, parity
from .rm import RMCode, popcount


@njit(cache=True)
def _ml_coset_enum(L, rows, out):
    n = L.shape[0]
    q = rows.shape[0]
    lead = np.zeros(n, dtype=np.uint8)
    best_lead = np.zeros(n, dtype=np.uint8)
    w = np.empty(n)
    best_metric = -1.0
    best_u = 0
    best_u0 = 0
    for g in range(1 << q):
        if g > 0:
            bit = 0
            while not (g >> bit) & 1:
                bit += 1
            for z in range(n):
                lead[z] ^= rows[bit, z]
        for z in range(n):
            w[z] = -L[z] if lead[z] else L[z]
        fht_inplace(w)
        for u in range(n):
            v = abs(w[u])
            if v > best_metric:
                best_metric = v
                best_u = u
                best_u0 = 1 if w[u] < 0.0 else 0
                for z in range(n):
                    best_lead[z] = lead[z]
    for z in range(n):
        out[z] = best_lead[z] ^ best_u0 ^ parity(best_u & z)


def ml_decode(code: RMCode, L: np.ndarray) -> np.ndarray:
    """Exact ML codewords for a batch of LLR vectors (B, n)."""
    L = np.atleast_2d(np.asarray(L, dtype=np.float64))
    hi = [A for A in code.monomials if popcount(A) >= 2]
    if len(hi) > 26:
        raise ValueError(f"{code}: 2**{len(hi)} cosets is too many for exact ML")
    rows = code.G[[code.monomials.index(A) for A in hi]].copy() if hi else np.zeros((0, code.n), np.uint8)
    out = np.empty(L.shape, dtype=np.uint8)
    for b in range(L.shape[0]):
        _ml_coset_enum(L[b], rows, out[b])
    return out


def all_codewords(code: RMCode) -> np.ndarray:
    if code.k > 20:
        raise ValueError("too many codewords to enumerate")
    u = ((np.arange(1 << code.k)[:, None] >> np.arange(code.k)[None, :]) & 1).astype(np.uint8)
    return code.encode(u)


def bitwise_map(code: RMCode, L: np.ndarray, codewords: np.ndarray | None = None) -> np.ndarray:
    """Exact a-posteriori bit LLRs given input LLRs L (B, n), uniform codeword prior."""
    L = np.atleast_2d(np.asarray(L, dtype=np.float64))
    C = all_codewords(code) if codewords is None else codewords
    S = 1.0 - 2.0 * C                       # (M, n) signs
    metric = 0.5 * (L @ S.T)                # (B, M) log-likelihoods up to a constant
    metric -= metric.max(axis=1, keepdims=True)
    p = np.exp(metric)                      # (B, M)
    p0 = p @ (1 - C)                        # (B, n)
    p1 = p @ C
    tiny = 1e-300
    return np.log(np.maximum(p0, tiny)) - np.log(np.maximum(p1, tiny))
