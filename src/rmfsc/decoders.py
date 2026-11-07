"""High-level RM decoders built on the RPA kernels.

:class:`RPADecoder` wraps

* plain soft RPA / Simplified RPA (Ye--Abbe Algs. 3, 6),
* the Chase-type list version (Ye--Abbe Alg. 5): the t least reliable
  positions are pinned to +-L_max (L_max = 2 max|L|), each of the 2**t inputs
  is RPA-decoded, mapped onto the code with Reed's decoder, and the candidate
  with the best memoryless metric sum_z (-1)^{c(z)} L(z) is returned,
* soft-output (SISO) decoding for turbo equalization:
    - ``"list"``: max-log a-posteriori LLRs over the Chase list (the
      Pyndiah-style soft output used for algebraic codes in turbo product
      codes); bits with no competitor in the list get the reliability
      |L(z)| + delta, where delta is the smallest metric gap to a distinct
      list member (or, if there is none, the sum of the d_min smallest |L|);
    - ``"agg"``: the final aggregated LLRs of soft RPA itself;
    - ``"map"``: exact bitwise MAP by codeword enumeration (tiny codes only).

Automorphism ensemble (``n_aut = M > 1``; used for the longer codes of
extension 1): the input is also decoded after M - 1 fixed random affine
automorphisms z -> A z + beta of the code's coordinates, each output is
mapped back and projected onto the code, and the candidate with the best
memoryless metric wins.  The candidates of all ensemble members (times the
Chase pins, if any) form the list for SISO decoding.  Unlike the Chase list,
the ensemble gives diversity even when every |L| is equal (BSC-type LLRs).
(M. Geiselhart, A. Elkelesh, M. Ebada, S. Cammerer, S. ten Brink,
"Automorphism ensemble decoding of Reed--Muller codes", IEEE Trans. Commun.,
2021.)
"""

from __future__ import annotations

import itertools

import numpy as np

from .ml import all_codewords, bitwise_map
from .rm import RMCode, affine_permutation
from .rpa import DEFAULT_THETA, default_nmax, rpa_batch, srpa_batch


class RPADecoder:
    def __init__(self, code: RMCode, variant: str = "auto", nmax: int | None = None,
                 theta: float = DEFAULT_THETA, list_t: int = 0, n_aut: int = 1,
                 aut_seed: int = 0):
        if variant == "auto":
            variant = "rpa" if code.r <= 3 else "srpa"
        if variant not in ("rpa", "srpa"):
            raise ValueError(f"unknown RPA variant {variant!r}")
        if n_aut < 1:
            raise ValueError("n_aut >= 1 (1 = no automorphism ensemble)")
        self.code = code
        self.variant = variant
        self.nmax = default_nmax(code.m) if nmax is None else int(nmax)
        self.theta = float(theta)
        self.list_t = int(list_t)
        self.n_aut = int(n_aut)
        rng = np.random.default_rng(aut_seed)
        self.perms = [None] + [affine_permutation(code.m, rng) for _ in range(self.n_aut - 1)]
        self._cw = None

    def __repr__(self) -> str:
        lst = f", list=2^{self.list_t}" if self.list_t else ""
        aut = f", aut={self.n_aut}" if self.n_aut > 1 else ""
        return f"RPADecoder({self.variant}, {self.code!r}, nmax={self.nmax}{lst}{aut})"

    @property
    def list_size(self) -> int:
        return self.n_aut << self.list_t

    # ------------------------------------------------------------------ core
    def core(self, L: np.ndarray):
        """Run the RPA kernel on (B, n) LLRs -> (hard bits, final LLRs)."""
        L = np.ascontiguousarray(np.atleast_2d(L), dtype=np.float64)
        fn = rpa_batch if self.variant == "rpa" else srpa_batch
        return fn(L, self.code.m, self.code.r, self.nmax, self.theta)

    def candidates(self, L: np.ndarray):
        """Chase list x automorphism ensemble.

        Returns codewords (B, M * 2**t, n) and metrics (B, M * 2**t).
        """
        L = np.ascontiguousarray(np.atleast_2d(L), dtype=np.float64)
        B, n = L.shape
        t = self.list_t
        T = 1 << t
        Lc = np.repeat(L[:, None, :], T, axis=1)            # (B, T, n)
        if t > 0:
            idx = np.argsort(np.abs(L), axis=1, kind="stable")[:, :t]     # (B, t)
            lmax = 2.0 * np.abs(L).max(axis=1)                            # (B,)
            pats = np.array(list(itertools.product((1.0, -1.0), repeat=t)))  # (T, t)
            vals = pats[None, :, :] * lmax[:, None, None]                  # (B, T, t)
            bi = np.arange(B)[:, None, None]
            ti = np.arange(T)[None, :, None]
            Lc[bi, ti, idx[:, None, :]] = vals
        Lc = Lc.reshape(B * T, n)
        parts = []
        for perm in self.perms:
            if perm is None:
                C, _ = self.core(Lc)
            else:                               # decode L o perm, then map back
                Cp, _ = self.core(np.ascontiguousarray(Lc[:, perm]))
                C = np.empty_like(Cp)
                C[:, perm] = Cp
            _, C = self.code.reed_decode(C)
            parts.append(C.reshape(B, T, n))
        C = np.concatenate(parts, axis=1)                   # (B, M*T, n)
        metric = 0.5 * np.einsum("btn,bn->bt", 1.0 - 2.0 * C, L)
        return C, metric

    # --------------------------------------------------------------- decoding
    def decode(self, L: np.ndarray) -> np.ndarray:
        """Hard-decision output (B, n)."""
        if self.list_size == 1:
            return self.core(L)[0]
        C, metric = self.candidates(L)
        best = metric.argmax(axis=1)
        return C[np.arange(C.shape[0]), best]

    def siso(self, L: np.ndarray, mode: str = "list"):
        """Soft-in soft-out decoding.

        Returns (hard decision (B, n), a-posteriori LLRs (B, n), candidate
        codewords (B, T, n)).  The extrinsic part is obtained by the caller as
        ``L_out - L`` (modes "list" and "map") or used directly (mode "agg").
        The candidates (always valid codewords) can be re-ranked by the caller,
        e.g. with the exact channel likelihood.
        """
        L = np.ascontiguousarray(np.atleast_2d(L), dtype=np.float64)
        if mode in ("agg", "map"):
            ch, Lagg = self.core(L)
            _, cw = self.code.reed_decode(ch)
            if mode == "agg":
                return ch, Lagg, cw[:, None, :]
            if self._cw is None:
                self._cw = all_codewords(self.code)
            Lout = bitwise_map(self.code, L, self._cw)
            return (Lout < 0).astype(np.uint8), Lout, cw[:, None, :]
        if mode != "list":
            raise ValueError(f"unknown SISO mode {mode!r}")
        C, metric = self.candidates(L)                       # (B, T, n), (B, T)
        B, T, n = C.shape
        best = metric.argmax(axis=1)
        cstar = C[np.arange(B), best]                        # (B, n)
        neg = -np.inf
        m0 = np.where(C == 0, metric[:, :, None], neg).max(axis=1)   # (B, n)
        m1 = np.where(C == 1, metric[:, :, None], neg).max(axis=1)
        Lout = m0 - m1                                       # +-inf where no competitor
        # reliability for bits without a competitor
        mstar = metric[np.arange(B), best]
        distinct = (C != cstar[:, None, :]).any(axis=2)      # (B, T)
        gaps = np.where(distinct, mstar[:, None] - metric, np.inf).min(axis=1)
        d = self.code.dmin
        fallback = np.sort(np.abs(L), axis=1)[:, :d].sum(axis=1)
        delta = np.where(np.isfinite(gaps), gaps, fallback)
        nocomp = ~np.isfinite(Lout)
        sgn = 1.0 - 2.0 * cstar
        Lout = np.where(nocomp, sgn * (np.abs(L) + delta[:, None]), Lout)
        return cstar, Lout, C
