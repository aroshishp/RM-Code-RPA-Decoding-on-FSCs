"""Receiver front ends: channel outputs -> code-bit LLRs.

* :func:`memoryless_llrs` -- per-bit LLRs of the stationary-average channel
  W-bar (treats the FSC as memoryless; for Gilbert--Elliott this is the
  BSC(eps_bar) LLR).
* :func:`genie_llrs`      -- per-bit LLRs with the true state known.
* :func:`block_llrs`      -- the Pfister et al. front end: each b-bit block is
  treated as one use of the stationary block channel W-bar^b (exact channel
  inside the block, boundary state ~ pi, blocks independent).  For every
  block the likelihood Pr(y_block | z) of all 2**b transmitted patterns z is
  computed by a forward recursion, the revealed scrambler is inverted at the
  *symbol* level (x -> z = A x + beta), and the resulting block posterior
  over the code bits x is marginalised to bit LLRs.

The last step (symbol posterior -> bit marginals) is where a bitwise decoder
such as RPA loses the intra-block dependence that the symbol-MAP decoder of
the theorem exploits.  For additive channels without scrambling the bit
marginals are exactly the memoryless LLRs.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .channels import FSC, LLR_CLIP


def memoryless_llrs(fsc: FSC, y: np.ndarray) -> np.ndarray:
    return fsc.memoryless_llr[np.asarray(y)]


def genie_llrs(fsc: FSC, y: np.ndarray, states: np.ndarray) -> np.ndarray:
    return fsc.state_llr[np.asarray(states, dtype=np.int64), np.asarray(y)]


@njit(cache=True)
def _block_llrs(P, pi, y, b, cols, beta, clip):
    B, N = y.shape
    K = P.shape[0]
    nb = N // b
    Q = 1 << b
    out = np.empty((B, N))
    alph = np.empty((Q, K))
    tmp = np.empty((Q, K))
    lik = np.empty(Q)
    ax = np.empty(Q, dtype=np.int64)
    post = np.empty(Q)
    for bb in range(B):
        for k in range(nb):
            base = k * b
            # forward recursion over the block for every input pattern z
            for s in range(K):
                alph[0, s] = pi[s]
            cnt = 1
            for j in range(b):
                yj = y[bb, base + j]
                for p in range(cnt):
                    for xb in range(2):
                        q = p | (xb << j)
                        for s2 in range(K):
                            acc = 0.0
                            for s in range(K):
                                acc += alph[p, s] * P[s, xb, yj, s2]
                            tmp[q, s2] = acc
                cnt *= 2
                for q in range(cnt):
                    for s in range(K):
                        alph[q, s] = tmp[q, s]
            for z in range(Q):
                acc = 0.0
                for s in range(K):
                    acc += alph[z, s]
                lik[z] = acc
            # A x for every x, then posterior over the code bits x
            ax[0] = 0
            for xx in range(1, Q):
                j = 0
                while not (xx >> j) & 1:
                    j += 1
                ax[xx] = ax[xx ^ (1 << j)] ^ cols[bb, k, j]
            bt = beta[bb, k]
            for xx in range(Q):
                post[xx] = lik[ax[xx] ^ bt]
            for j in range(b):
                s0 = 0.0
                s1 = 0.0
                for xx in range(Q):
                    if (xx >> j) & 1:
                        s1 += post[xx]
                    else:
                        s0 += post[xx]
                if s0 <= 0.0 and s1 <= 0.0:
                    v = 0.0
                elif s1 <= 0.0:
                    v = clip
                elif s0 <= 0.0:
                    v = -clip
                else:
                    v = min(clip, max(-clip, np.log(s0) - np.log(s1)))
                out[bb, base + j] = v
    return out


def block_llrs(fsc: FSC, y: np.ndarray, b: int, cols: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Pfister et al. block front end; cols/beta describe the revealed scrambler."""
    y = np.ascontiguousarray(np.atleast_2d(y), dtype=np.uint8)
    cols = np.ascontiguousarray(cols, dtype=np.int64)
    beta = np.ascontiguousarray(beta, dtype=np.int64)
    if b > 12:
        raise ValueError("block front end enumerates 2**b patterns; use b <= 12")
    return _block_llrs(fsc.P, fsc.stationary, y, b, cols, beta, LLR_CLIP)
