"""Information rates (bits per channel use) of a binary-input FSC.

All rates use i.i.d. uniform inputs (symmetric information rates):

* :func:`iid_rate`    -- I(X;Y) of the stationary-average memoryless channel
  W-bar.  The rate available to any receiver that treats the channel as
  memoryless bit by bit (= 1 - h(eps_bar) for Gilbert--Elliott).
* :func:`block_rate`  -- C_b = (1/b) I(X^b; Y^b | S_0 ~ pi), the rate of the
  stationary block channel used by Pfister et al.; non-decreasing in b and
  tends to C_sym.  Exact by enumeration for small b (or up to b ~ 22 for
  fading-BSC channels via the noise entropy); Monte Carlo otherwise.
* :func:`sym_capacity` -- C_sym = lim (1/n) I(X^n; Y^n), estimated by the
  simulation-based forward recursion (Arnold--Loeliger / Pfister et al. 2001).
* :func:`csi_rate`    -- sum_s pi(s) I(X; Y | S = s): rate with the state known
  at the receiver (fading-type FSCs only); an upper bound on C_sym.
"""

from __future__ import annotations

import numpy as np

from .bcjr import loglik, loglik_uniform
from .channels import FSC

LN2 = np.log(2.0)


def _entropy_bits(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _mi_uniform(W: np.ndarray) -> float:
    """I(X;Y) in bits for a DMC W (|X|, |Y|) with uniform input."""
    py = W.mean(axis=0)
    return _entropy_bits(py) - float(np.mean([_entropy_bits(row) for row in W]))


def iid_rate(fsc: FSC) -> float:
    return _mi_uniform(fsc.memoryless)


def csi_rate(fsc: FSC) -> float:
    if not fsc.is_fading:
        raise ValueError("csi_rate is defined here for fading-type FSCs only")
    return float(sum(p * _mi_uniform(fsc.emission[s]) for s, p in enumerate(fsc.stationary)))


def _is_fading_bsc(fsc: FSC) -> bool:
    E = fsc.emission
    return (fsc.Ny == 2 and fsc.is_fading
            and np.allclose(E[:, 0, 1], E[:, 1, 0]) and np.allclose(E[:, 0, 0], E[:, 1, 1]))


def noise_block_entropy(fsc: FSC, b: int) -> float:
    """H(E^b) in bits for a fading-BSC FSC started in steady state."""
    eps = fsc.emission[:, 0, 1]
    Phi = fsc.P.sum(axis=2)[:, 0, :]              # Pr(s' | s)
    T = np.stack([(1 - eps)[:, None] * Phi, eps[:, None] * Phi])    # (2, K, K)
    alpha = fsc.stationary[None, :].copy()          # (patterns, K)
    for _ in range(b):
        alpha = np.einsum("ms,est->met", alpha, T).reshape(-1, fsc.K)
    return _entropy_bits(alpha.sum(axis=1))


def block_rate(fsc: FSC, b: int, method: str = "auto", n_samples: int = 200_000,
               rng: np.random.Generator | None = None) -> float:
    """C_b = (1/b) I(X^b; Y^b | S_0 ~ pi) in bits per channel use."""
    if method == "auto":
        if _is_fading_bsc(fsc) and b <= 22:
            method = "noise"
        elif (2 * fsc.Ny) ** b * fsc.K <= 2**23:
            method = "exact"
        else:
            method = "mc"
    if method == "noise":
        return (b - noise_block_entropy(fsc, b)) / b
    if method == "exact":
        Ny = fsc.Ny
        Td = np.stack([fsc.P[:, x, y, :] for x in range(2) for y in range(Ny)])  # (2Ny, K, K)
        alpha = fsc.stationary[None, :].copy()
        for _ in range(b):
            alpha = np.einsum("ms,dst->mdt", alpha, Td).reshape(-1, fsc.K)
        joint = alpha.sum(axis=1) / 2.0**b                      # Pr(x, y), digits (x_j, y_j)
        py = joint.reshape([2, Ny] * b).sum(axis=tuple(range(0, 2 * b, 2))).ravel()
        return (_entropy_bits(py) + b - _entropy_bits(joint)) / b
    if method == "mc":
        rng = np.random.default_rng() if rng is None else rng
        x = rng.integers(0, 2, size=(n_samples, b), dtype=np.uint8)
        y, _ = fsc.simulate(x, rng)
        return float(np.mean(loglik(fsc, x, y) - loglik_uniform(fsc, y)) / (b * LN2))
    raise ValueError(method)


def sym_capacity(fsc: FSC, n: int = 200_000, reps: int = 8,
                 rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Monte Carlo estimate of C_sym; returns (mean, standard error)."""
    rng = np.random.default_rng() if rng is None else rng
    x = rng.integers(0, 2, size=(reps, n), dtype=np.uint8)
    y, _ = fsc.simulate(x, rng)
    vals = (loglik(fsc, x, y) - loglik_uniform(fsc, y)) / (n * LN2)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(reps)) if reps > 1 else 0.0


def rate_landscape(fsc: FSC, bs=(1, 2, 4, 8, 16), n: int = 200_000, reps: int = 8,
                   rng: np.random.Generator | None = None) -> dict:
    """All reference rates for one channel (used for plots and tables)."""
    rng = np.random.default_rng(0) if rng is None else rng
    csym, se = sym_capacity(fsc, n=n, reps=reps, rng=rng)
    out = {"C_iid": iid_rate(fsc), "C_sym": csym, "C_sym_se": se,
           "C_b": {int(b): block_rate(fsc, int(b), rng=rng) for b in bs}}
    if fsc.is_fading:
        out["C_csi"] = csi_rate(fsc)
    return out
