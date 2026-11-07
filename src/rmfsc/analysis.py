"""Analytic tools for extension 1 (larger state spaces and longer codes).

Two questions are answered here without Monte Carlo over decoders.

1. **How deep must Pfister et al.'s implicit interleaving be?**  With blocks
   of b bits and depth d = 2**g, consecutive blocks of one interleave are
   separated by b(d - 1) channel uses carrying other interleaves' (uniform)
   bits, so the state entering each block is the previous one pushed through
   Phi-bar**(b(d-1)).  Replacing every block's entry state by pi changes the
   joint law of the interleave's outputs by at most

        (N_I - 1) * max_s || Phi-bar**(b(d-1))(s, .) - pi ||_TV ,

   N_I = 2**(m-h-g) blocks per interleave.  This is the exact-gap version of
   [PKCR] Lemma 3 (which writes the mixing term as rho**(b(d-1))).  When the
   bound is small, *any* decoder of one interleave behaves as on the
   memoryless block channel W-bar^b, which is what the capacity proof needs.
   :func:`pkcr_depth` returns the smallest g that achieves a tolerance, hence
   the length 2**(m-g) of the sub-codes that the theorem's decoder must then
   handle.

2. **What does a memoryless decoder see after a random interleaver?**  On a
   fading-type channel with a BSC in every state (Gilbert--Elliott and its
   K-state relatives), the error pattern is independent of the codeword.  If
   the interleaver is uniformly random, the de-interleaved pattern given its
   weight w is uniform over weight-w patterns, so for a decoder that sees
   constant-magnitude LLRs,

        BLER = sum_w Pr(W = w) f(w),

   where f(w) (failure probability on a random weight-w pattern) depends only
   on the code and decoder, and Pr(W = w) only on the channel
   (:func:`error_count_pmf`, exact forward recursion).  The channel's memory
   enters only through the spread of W: Var(W) ~ n eps_bar (1 - eps_bar) D,
   with the dispersion index D of :func:`dispersion_index`.  To first order
   the interleaved channel acts like the memoryless BSC(eps_bar) at the
   shorter length n / D.
"""

from __future__ import annotations

import numpy as np

from .channels import FSC


# ------------------------------------------------------------ mixing / PKCR
def mixing_tv(fsc: FSC, gaps) -> np.ndarray:
    """max_s TV(Phi-bar**g (s, .), pi) for every g in ``gaps``."""
    Phi, pi = fsc.phibar, fsc.stationary
    gaps = np.asarray(gaps, dtype=int)
    out = np.empty(len(gaps))
    for i, g in enumerate(gaps):
        M = np.linalg.matrix_power(Phi, int(g))
        out[i] = 0.5 * np.abs(M - pi[None, :]).sum(axis=1).max()
    return out


def pkcr_tv_bound(fsc: FSC, b: int, m: int, g: int) -> float:
    """Upper bound on TV(one interleave's true channel, memoryless W-bar^b)."""
    h = int(np.log2(b))
    n_blocks = 1 << (m - h - g)
    if n_blocks <= 1:
        return 0.0
    gap = b * ((1 << g) - 1)
    return float((n_blocks - 1) * mixing_tv(fsc, [gap])[0])


def pkcr_depth(fsc: FSC, b: int, m: int, tol: float = 1e-2) -> int | None:
    """Smallest g with pkcr_tv_bound <= tol (None if no g <= m - log2 b works)."""
    h = int(np.log2(b))
    for g in range(0, m - h + 1):
        if pkcr_tv_bound(fsc, b, m, g) <= tol:
            return g
    return None


# ------------------------------------------------------- error-count model
def _fading_bsc_parts(fsc: FSC):
    E = fsc.emission
    if not (fsc.Ny == 2 and fsc.is_fading and np.allclose(E[:, 0, 1], E[:, 1, 0])):
        raise ValueError("defined for fading-type channels with a BSC in every state")
    Phi = fsc.P.sum(axis=2)[:, 0, :]                    # Pr(s' | s)
    return E[:, 0, 1].copy(), Phi


def error_count_pmf(fsc: FSC, n: int) -> np.ndarray:
    """Pr(W = w), w = 0..n, for the number W of flipped bits in n uses (S_0 ~ pi)."""
    eps, Phi = _fading_bsc_parts(fsc)
    K = fsc.K
    alpha = np.zeros((n + 1, K))
    alpha[0] = fsc.stationary
    for i in range(n):
        ok = alpha * (1 - eps)[None, :]
        bad = alpha * eps[None, :]
        new = ok @ Phi
        new[1:] += bad[:-1] @ Phi
        alpha = new
    return alpha.sum(axis=1)


def dispersion_index(fsc: FSC) -> float:
    """D = lim Var(W_n) / (n eps_bar (1 - eps_bar)); D = 1 for a memoryless BSC."""
    eps, Phi = _fading_bsc_parts(fsc)
    pi = fsc.stationary
    K = fsc.K
    ebar = float(pi @ eps)
    Z = np.linalg.inv(np.eye(K) - Phi + np.outer(np.ones(K), pi))   # fundamental matrix
    cov_sum = float((pi * eps) @ (Z - np.eye(K)) @ eps)               # sum_{k>=1} Cov(e_0, e_k)
    return 1.0 + 2.0 * cov_sum / (ebar * (1.0 - ebar))


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))


def fw_curve(w: np.ndarray, errors: np.ndarray, frames: np.ndarray, n: int) -> np.ndarray:
    """f(w) for w = 0..n from failure counts on a grid of weights.

    * From the smallest weight w1 with an observed failure upwards: the empirical rates,
      interpolated linearly in logit scale (a zero-failure point above w1 enters with
      half a pseudo-failure).  Above the grid f = 1.
    * Below w1 (the unobserved tail): logit f falls linearly from w1 with the slope of
      the first two failure points, steepened where needed so that the curve predicts
      at most half a failure at every zero-failure grid point below w1.

    The result is made non-decreasing in w.
    """
    w, e, F = (np.asarray(a, float) for a in (w, errors, frames))
    o = np.argsort(w)
    w, e, F = w[o], e[o], F[o]
    hit = e > 0
    if not hit.any():
        raise ValueError("f(w) needs at least one grid point with a failure")
    w1 = w[hit].min()
    up = w >= w1
    fu = np.where(e[up] > 0, e[up] / F[up], 0.5 / F[up])
    lu = _logit(fu)
    ww = np.arange(n + 1, dtype=float)
    lg = np.interp(ww, w[up], lu)
    s = 0.0
    if hit.sum() > 1:
        w2 = np.sort(w[hit])[1]
        j1, j2 = np.nonzero(w == w1)[0][0], np.nonzero(w == w2)[0][0]
        s = max(0.0, (_logit(e[j2] / F[j2]) - _logit(e[j1] / F[j1])) / (w2 - w1))
    zero = ~up                          # all zero-failure points below w1
    if zero.any():
        need = (lu[0] - _logit(0.5 / F[zero])) / (w1 - w[zero])
        s = max(s, float(need.max()))
    low = ww < w1
    lg[low] = lu[0] + s * (ww[low] - w1)
    f = 1.0 / (1.0 + np.exp(-lg))
    f[ww > w.max()] = 1.0
    return np.maximum.accumulate(f)


def predict_bler(pmf: np.ndarray, w_grid: np.ndarray, f_grid: np.ndarray) -> float:
    """sum_w Pr(W = w) f(w), with f interpolated (in logit scale) between grid points.

    Below the grid the logit of f is extrapolated linearly, with the slope from the first
    grid point to the next grid point with a larger value; above the grid f = 1.  Pass
    only grid points with observed failures: a zero-failure point carries no estimate of
    f (only an upper bound), and a pseudo-count there would put a floor under the result.
    """
    w = np.arange(len(pmf))
    fc = np.clip(np.asarray(f_grid, float), 1e-12, 1 - 1e-12)
    logit = np.log(fc / (1 - fc))
    lw = np.interp(w, w_grid, logit, left=np.nan, right=np.nan)
    f = 1.0 / (1.0 + np.exp(-lw))
    lo = w < w_grid[0]
    if lo.any():                    # extrapolate with the slope up to the next larger grid value
        up = np.nonzero(logit > logit[0])[0]
        slope = (logit[up[0]] - logit[0]) / (w_grid[up[0]] - w_grid[0]) if up.size else 0.0
        f[lo] = 1.0 / (1.0 + np.exp(-(logit[0] + slope * (w[lo] - w_grid[0]))))
    f[w > w_grid[-1]] = 1.0
    return float(np.sum(pmf * f))
