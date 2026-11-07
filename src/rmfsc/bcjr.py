"""Forward-backward (BCJR) computations on a finite-state channel.

* :func:`bcjr_extrinsic` -- channel-detector extrinsic LLRs
      L_e(i) = log Pr(x_i = 0 | y, priors on x_{-i}) / Pr(x_i = 1 | ...)
  given a-priori LLRs on the inputs (zero for uniform priors).  This is the
  channel half of turbo equalization.  The initial state is drawn from the
  stationary distribution pi (the channel is in steady state).
* :func:`loglik` -- log Pr(y | x) of whole sequences under the true FSC law
  (used for the ML lower bound on the true channel).
* :func:`loglik_uniform` -- log Pr(y) for i.i.d. uniform inputs.

Note on additive channels.  If every state's channel is a BSC and the state
evolves independently of the input (e.g. Gilbert--Elliott), then with
*uniform* priors Pr(y_j | s) = 1/2 for every s, so the output carries no
information about the state and the BCJR LLRs reduce exactly to the
memoryless BSC(eps_bar) LLRs.  State information can only enter through
non-uniform priors, i.e. through decoder feedback.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .channels import FSC, LLR_CLIP


@njit(cache=True)
def _p0(la):
    if la >= 0.0:
        return 1.0 / (1.0 + np.exp(-la))
    e = np.exp(la)
    return e / (1.0 + e)


@njit(cache=True)
def _bcjr(P, pi, y, La, clip):
    B, N = y.shape
    K = P.shape[0]
    Le = np.empty((B, N))
    alpha = np.empty((N + 1, K))
    beta = np.empty((N + 1, K))
    for b in range(B):
        for s in range(K):
            alpha[0, s] = pi[s]
        for i in range(N):
            p0 = _p0(La[b, i])
            p1 = 1.0 - p0
            yi = y[b, i]
            tot = 0.0
            for s2 in range(K):
                acc = 0.0
                for s in range(K):
                    acc += alpha[i, s] * (p0 * P[s, 0, yi, s2] + p1 * P[s, 1, yi, s2])
                alpha[i + 1, s2] = acc
                tot += acc
            for s2 in range(K):
                alpha[i + 1, s2] /= tot
        for s in range(K):
            beta[N, s] = 1.0 / K
        for i in range(N - 1, -1, -1):
            p0 = _p0(La[b, i])
            p1 = 1.0 - p0
            yi = y[b, i]
            tot = 0.0
            for s in range(K):
                acc = 0.0
                for s2 in range(K):
                    acc += (p0 * P[s, 0, yi, s2] + p1 * P[s, 1, yi, s2]) * beta[i + 1, s2]
                beta[i, s] = acc
                tot += acc
            for s in range(K):
                beta[i, s] /= tot
        for i in range(N):
            yi = y[b, i]
            l0 = 0.0
            l1 = 0.0
            for s in range(K):
                a = alpha[i, s]
                for s2 in range(K):
                    l0 += a * P[s, 0, yi, s2] * beta[i + 1, s2]
                    l1 += a * P[s, 1, yi, s2] * beta[i + 1, s2]
            if l0 <= 0.0 and l1 <= 0.0:
                Le[b, i] = 0.0
            elif l1 <= 0.0:
                Le[b, i] = clip
            elif l0 <= 0.0:
                Le[b, i] = -clip
            else:
                v = np.log(l0) - np.log(l1)
                Le[b, i] = min(clip, max(-clip, v))
    return Le


@njit(cache=True)
def _loglik(P, pi, x, y, uniform):
    B, N = y.shape
    K = P.shape[0]
    out = np.empty(B)
    alpha = np.empty(K)
    new = np.empty(K)
    for b in range(B):
        for s in range(K):
            alpha[s] = pi[s]
        ll = 0.0
        for i in range(N):
            yi = y[b, i]
            tot = 0.0
            for s2 in range(K):
                acc = 0.0
                for s in range(K):
                    if uniform:
                        w = 0.5 * (P[s, 0, yi, s2] + P[s, 1, yi, s2])
                    else:
                        w = P[s, x[b, i], yi, s2]
                    acc += alpha[s] * w
                new[s2] = acc
                tot += acc
            if tot <= 0.0:
                ll = -np.inf
                break
            ll += np.log(tot)
            for s2 in range(K):
                alpha[s2] = new[s2] / tot
        out[b] = ll
    return out


def bcjr_extrinsic(fsc: FSC, y: np.ndarray, La: np.ndarray | None = None) -> np.ndarray:
    """Extrinsic input LLRs (B, N) from the channel detector given priors La."""
    y = np.ascontiguousarray(np.atleast_2d(y), dtype=np.uint8)
    if La is None:
        La = np.zeros(y.shape)
    La = np.ascontiguousarray(La, dtype=np.float64)
    return _bcjr(fsc.P, fsc.stationary, y, La, LLR_CLIP)


def loglik(fsc: FSC, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """log Pr(y | x) under the true FSC (S_0 ~ pi), natural log, shape (B,)."""
    x = np.ascontiguousarray(np.atleast_2d(x), dtype=np.uint8)
    y = np.ascontiguousarray(np.atleast_2d(y), dtype=np.uint8)
    return _loglik(fsc.P, fsc.stationary, x, y, False)


def loglik_uniform(fsc: FSC, y: np.ndarray) -> np.ndarray:
    """log Pr(y) for i.i.d. uniform inputs (S_0 ~ pi), natural log, shape (B,)."""
    y = np.ascontiguousarray(np.atleast_2d(y), dtype=np.uint8)
    return _loglik(fsc.P, fsc.stationary, y, y, True)
