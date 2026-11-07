"""Finite-state channels (FSCs) with binary input.

An FSC (X, Y, S, P) is stored as the tensor

    P[s, x, y, s'] = Pr(Y_i = y, S_{i+1} = s' | X_i = x, S_i = s),

with X = {0, 1}, Y = {0, ..., Ny-1} and S = {0, ..., K-1}; S_i is the state
that governs the channel from X_i to Y_i (Pfister et al.'s convention).
All quantities used by the receivers are derived from this tensor, so any
indecomposable binary-input FSC can be simulated and decoded.

Presets
-------
* :func:`gilbert_elliott` -- the classic 2-state Gilbert--Elliott channel:
  a Markov state (Good/Bad), independent of the input, and a BSC with
  crossover eps_G / eps_B in each state.
* :func:`fading_bsc` -- the K-state generalisation (any K x K transition
  matrix, one BSC per state).
* :func:`fsmc_rayleigh` -- the Wang--Moayeri finite-state Markov model of a
  Rayleigh-fading BPSK link with hard decisions: K equiprobable SNR
  intervals, a BSC per interval, transitions between neighbouring intervals
  from the level-crossing rates.
* :func:`isi_awgn` -- a binary-input intersymbol-interference channel
  y_i = sum_j h_j (1 - 2 x_{i-j}) + noise with a uniformly quantised output;
  the state is the last L = len(h) - 1 inputs (2**L states, input-dependent
  transitions).
* :func:`memoryless_equivalent` -- the one-state channel W-bar(y | x), used
  as the "same marginals, no memory" reference.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
from numba import njit

LLR_CLIP = 40.0


def _h2(p):
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    return np.nan_to_num(v)


class FSC:
    """A binary-input finite-state channel given by P[s, x, y, s']."""

    def __init__(self, P: np.ndarray, name: str = "FSC", params: dict | None = None):
        P = np.asarray(P, dtype=np.float64)
        if P.ndim != 4 or P.shape[1] != 2 or P.shape[0] != P.shape[3]:
            raise ValueError("P must have shape (K, 2, Ny, K)")
        if not np.allclose(P.sum(axis=(2, 3)), 1.0):
            raise ValueError("P[s, x, :, :] must sum to one")
        self.P = np.ascontiguousarray(P)
        self.name = name
        self.params = dict(params or {})

    # ----------------------------------------------------------- structure
    @property
    def K(self) -> int:
        return self.P.shape[0]

    @property
    def Ny(self) -> int:
        return self.P.shape[2]

    def __repr__(self) -> str:
        p = ", ".join(f"{k}={v:g}" for k, v in self.params.items())
        return f"{self.name}({p})"

    @cached_property
    def emission(self) -> np.ndarray:
        """Pr(y | x, s), shape (K, 2, Ny)."""
        return self.P.sum(axis=3)

    @cached_property
    def phibar(self) -> np.ndarray:
        """Uniform-input state-transition matrix Phi-bar (Pfister et al.)."""
        return 0.5 * self.P.sum(axis=(1, 2))

    @cached_property
    def stationary(self) -> np.ndarray:
        """Stationary distribution pi of Phi-bar (unique for indecomposable FSCs)."""
        K = self.K
        A = np.vstack([self.phibar.T - np.eye(K), np.ones((1, K))])
        rhs = np.zeros(K + 1)
        rhs[-1] = 1.0
        pi, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        pi = np.clip(pi, 0.0, None)
        return pi / pi.sum()

    @cached_property
    def mixing_rate(self) -> float:
        """Second-largest eigenvalue modulus of Phi-bar (geometric mixing rate)."""
        ev = np.sort(np.abs(np.linalg.eigvals(self.phibar)))[::-1]
        return float(ev[1]) if len(ev) > 1 else 0.0

    @cached_property
    def memoryless(self) -> np.ndarray:
        """Stationary-average memoryless channel W-bar(y | x), shape (2, Ny)."""
        return np.einsum("s,sxy->xy", self.stationary, self.emission)

    @cached_property
    def is_fading(self) -> bool:
        """True if the state evolves independently of the input."""
        T = self.P.sum(axis=2)                  # Pr(s' | x, s), (K, 2, K)
        return bool(np.allclose(T[:, 0, :], T[:, 1, :]))

    # ------------------------------------------------------------- LLR tables
    @cached_property
    def memoryless_llr(self) -> np.ndarray:
        """log W-bar(y|0)/W-bar(y|1) for each output y."""
        W = self.memoryless
        with np.errstate(divide="ignore"):
            L = np.log(W[0]) - np.log(W[1])
        return np.clip(np.nan_to_num(L), -LLR_CLIP, LLR_CLIP)

    @cached_property
    def state_llr(self) -> np.ndarray:
        """log Pr(y|0,s)/Pr(y|1,s), shape (K, Ny) (genie receiver)."""
        E = self.emission
        with np.errstate(divide="ignore"):
            L = np.log(E[:, 0, :]) - np.log(E[:, 1, :])
        return np.clip(np.nan_to_num(L), -LLR_CLIP, LLR_CLIP)

    # ------------------------------------------------------------- simulation
    def simulate(self, x: np.ndarray, rng: np.random.Generator):
        """Send inputs x (B, N) through the channel, S_0 ~ pi.

        Returns (outputs y (B, N) uint8, states s (B, N) int8), where s[:, i]
        is the state that governed use i.
        """
        x = np.ascontiguousarray(np.atleast_2d(x), dtype=np.uint8)
        B, N = x.shape
        cum = np.cumsum(self.P.reshape(self.K, 2, self.Ny * self.K), axis=2)
        cum[:, :, -1] = 1.0
        pic = np.cumsum(self.stationary)
        pic[-1] = 1.0
        u0 = rng.random(B)
        U = rng.random((B, N))
        return _simulate(cum, pic, x, u0, U, self.K)

    # ---------------------------------------------------------- summaries
    def summary(self) -> dict:
        d = {"name": self.name, "K": self.K, **self.params,
             "pi": self.stationary.round(6).tolist(),
             "mixing_rate": round(self.mixing_rate, 6)}
        if self.Ny == 2 and self.is_fading:
            eps = self.emission[:, 0, 1]
            d["eps_bar"] = float(self.stationary @ eps)
        return d


@njit(cache=True)
def _simulate(cum, pic, x, u0, U, K):
    B, N = x.shape
    M = cum.shape[2]
    y = np.empty((B, N), dtype=np.uint8)
    st = np.empty((B, N), dtype=np.int8)
    for b in range(B):
        s = 0
        while s < K - 1 and u0[b] >= pic[s]:
            s += 1
        for i in range(N):
            st[b, i] = s
            row = cum[s, x[b, i]]
            k = 0
            while k < M - 1 and U[b, i] >= row[k]:
                k += 1
            y[b, i] = k // K
            s = k % K
    return y, st


# --------------------------------------------------------------------- presets
def fading_bsc(Phi, eps, name: str = "FadingBSC", params: dict | None = None) -> FSC:
    """K-state fading-type FSC: Markov state with matrix Phi, BSC(eps[s]) per state."""
    Phi = np.asarray(Phi, dtype=float)
    eps = np.asarray(eps, dtype=float)
    K = len(eps)
    if Phi.shape != (K, K) or not np.allclose(Phi.sum(axis=1), 1.0):
        raise ValueError("Phi must be a K x K stochastic matrix")
    W = np.empty((K, 2, 2))
    W[:, 0, 0] = W[:, 1, 1] = 1 - eps
    W[:, 0, 1] = W[:, 1, 0] = eps
    P = W[:, :, :, None] * Phi[:, None, None, :]
    if params is None:
        params = {f"eps{s}": float(e) for s, e in enumerate(eps)}
    return FSC(P, name=name, params=params)


def gilbert_elliott(p_gb: float, p_bg: float, eps_g: float, eps_b: float) -> FSC:
    """Gilbert--Elliott channel. State 0 = Good, 1 = Bad.

    p_gb = Pr(G -> B), p_bg = Pr(B -> G); BSC(eps_g) in G, BSC(eps_b) in B.
    Mean burst (Bad-run) length is 1 / p_bg; stationary Pr(B) = p_gb / (p_gb + p_bg).
    """
    Phi = [[1 - p_gb, p_gb], [p_bg, 1 - p_bg]]
    return fading_bsc(Phi, [eps_g, eps_b], name="GilbertElliott",
                      params={"p_gb": p_gb, "p_bg": p_bg, "eps_g": eps_g, "eps_b": eps_b})


def ge_from_stats(pi_b: float, burst: float, eps_g: float, eps_b: float) -> FSC:
    """Gilbert--Elliott channel from Pr(Bad) and mean Bad-burst length."""
    p_bg = 1.0 / burst
    p_gb = pi_b * p_bg / (1.0 - pi_b)
    return gilbert_elliott(p_gb, p_bg, eps_g, eps_b)


def _qfunc(x):
    from scipy.special import erfc
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


def fsmc_rayleigh(K: int, snr_db: float, fd_t: float) -> FSC:
    """Wang--Moayeri finite-state Markov channel for Rayleigh fading (BPSK, hard decisions).

    The instantaneous SNR gamma ~ Exp(mean gbar), gbar = 10**(snr_db/10), is cut
    into K equiprobable intervals [G_k, G_{k+1}).  State k is a BSC whose
    crossover is the average BPSK bit error rate Q(sqrt(2 gamma)) over the
    interval.  Transitions go to neighbouring intervals only, with
    probabilities N(G) T / pi_k from the level-crossing rate
    N(G) T = sqrt(2 pi G / gbar) * fd_t * exp(-G / gbar), where fd_t is the
    Doppler frequency times the symbol time.  This satisfies detailed balance,
    so the stationary law is uniform.  (H. S. Wang, N. Moayeri, IEEE Trans.
    Veh. Technol. 1995; Q. Zhang, S. A. Kassam, IEEE Trans. Commun. 1999.)
    """
    from scipy.integrate import quad

    if K < 1:
        raise ValueError("K >= 1")
    gbar = 10.0 ** (snr_db / 10.0)
    with np.errstate(divide="ignore"):
        thr = -gbar * np.log(1.0 - np.arange(K + 1) / K)
    thr[-1] = np.inf
    pdf = lambda g: np.exp(-g / gbar) / gbar  # noqa: E731
    eps = np.array([K * quad(lambda g: _qfunc(np.sqrt(2 * g)) * pdf(g), thr[k], thr[k + 1])[0]
                    for k in range(K)])
    lcr = lambda G: np.sqrt(2 * np.pi * G / gbar) * fd_t * np.exp(-G / gbar)  # noqa: E731
    Phi = np.zeros((K, K))
    for k in range(K):
        if k + 1 < K:
            Phi[k, k + 1] = K * lcr(thr[k + 1])
        if k > 0:
            Phi[k, k - 1] = K * lcr(thr[k])
        if Phi[k].sum() > 1.0:
            raise ValueError("fading too fast for this K (transition probabilities exceed 1)")
        Phi[k, k] = 1.0 - Phi[k].sum()
    return fading_bsc(Phi, eps, name="FSMC-Rayleigh",
                      params={"K": K, "snr_db": snr_db, "fd_t": fd_t})


def isi_awgn(taps, snr_db: float, levels: int = 16, clip_sigmas: float = 2.0,
             name: str = "ISI") -> FSC:
    """Binary-input ISI channel with AWGN and a uniform output quantiser.

    y_i = sum_{j=0}^{L} h_j (1 - 2 x_{i-j}) + w_i,  w_i ~ N(0, sigma^2), with the
    taps normalised to ||h|| = 1 and Es/N0 = 1 / (2 sigma^2) = 10**(snr_db/10).
    The output is quantised to ``levels`` cells: uniform on [-A, A] with
    A = sum|h_j| + clip_sigmas * sigma (outer cells unbounded).  State
    s = sum_j 2**j x_{i-1-j} (the last L inputs); next state ((s << 1) | x) mod 2**L.
    """
    from scipy.stats import norm

    h = np.asarray(taps, dtype=float)
    h = h / np.linalg.norm(h)
    L = len(h) - 1
    K = 1 << L
    sigma = np.sqrt(1.0 / (2.0 * 10.0 ** (snr_db / 10.0)))
    A = np.abs(h).sum() + clip_sigmas * sigma
    edges = np.concatenate([[-np.inf], np.linspace(-A, A, levels + 1)[1:-1], [np.inf]])
    P = np.zeros((K, 2, levels, K))
    for s in range(K):
        past = sum(h[j + 1] * (1 - 2 * ((s >> j) & 1)) for j in range(L))
        for x in range(2):
            mu = h[0] * (1 - 2 * x) + past
            cdf = norm.cdf((edges - mu) / sigma)
            P[s, x, :, ((s << 1) | x) & (K - 1)] = np.diff(cdf)
    return FSC(P, name=name, params={"taps": [round(float(v), 6) for v in h],
                                     "snr_db": snr_db, "levels": levels})


#: the (1 - D)(1 + D)^k partial-response family used in magnetic recording
PR_TARGETS = {"dicode": [1, -1], "PR4": [1, 0, -1], "EPR4": [1, 1, -1, -1],
              "E2PR4": [1, 2, 0, -2, -1]}


def memoryless_equivalent(fsc: FSC) -> FSC:
    """The one-state channel W-bar(y | x) with the same per-use marginals."""
    W = fsc.memoryless
    return FSC(W[None, :, :, None], name=f"Memoryless[{fsc.name}]", params=dict(fsc.params))
