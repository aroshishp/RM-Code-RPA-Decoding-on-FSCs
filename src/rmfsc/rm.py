"""Binary Reed--Muller codes RM(r, m).

Coordinate convention (identical to Pfister et al., Def. 3): codeword index
``l`` in ``[0, 2**m)`` is the evaluation point ``v = theta_m(l)`` with
``v_j = (l >> j) & 1``, i.e. ``v_0`` is the least-significant bit.  A monomial
``prod_{j in A} v_j`` is represented by the bitmask ``A``; its evaluation
vector has a one at index ``l`` iff ``(l & A) == A``.

The code is the span of the evaluation vectors of all monomials of degree
``<= r``.  Its dual is RM(m - r - 1, m), which gives the parity-check matrix.
"""

from __future__ import annotations

from functools import cached_property
from math import comb

import numpy as np


def popcount(x: int) -> int:
    return bin(x).count("1")


def monomials(m: int, r: int) -> list[int]:
    """Bitmasks of all monomials in m variables of degree <= r.

    Ordered by degree, then by integer value of the mask.
    """
    out: list[int] = []
    for d in range(min(r, m) + 1):
        out.extend(A for A in range(1 << m) if popcount(A) == d)
    return out


def rm_dimension(m: int, r: int) -> int:
    if r < 0:
        return 0
    return sum(comb(m, i) for i in range(min(r, m) + 1))


def evaluation_matrix(m: int, masks: list[int]) -> np.ndarray:
    """Rows = evaluation vectors of the given monomials, shape (len(masks), 2**m)."""
    idx = np.arange(1 << m)
    rows = [((idx & A) == A) for A in masks]
    if not rows:
        return np.zeros((0, 1 << m), dtype=np.uint8)
    return np.array(rows, dtype=np.uint8)


class RMCode:
    """The Reed--Muller code RM(r, m) of length n = 2**m."""

    def __init__(self, r: int, m: int):
        if m < 0 or r < 0:
            raise ValueError("need m >= 0 and r >= 0")
        self.m = m
        self.r = min(r, m)
        self.n = 1 << m
        self.k = rm_dimension(m, self.r)
        self.monomials = monomials(m, self.r)

    # ------------------------------------------------------------------ basics
    def __repr__(self) -> str:
        return f"RMCode(r={self.r}, m={self.m})  [n={self.n}, k={self.k}, R={self.rate:.4f}]"

    @property
    def rate(self) -> float:
        return self.k / self.n

    @property
    def dmin(self) -> int:
        return 1 << (self.m - self.r)

    @cached_property
    def G(self) -> np.ndarray:
        """Generator matrix, shape (k, n), dtype uint8."""
        return evaluation_matrix(self.m, self.monomials)

    @cached_property
    def H(self) -> np.ndarray:
        """Parity-check matrix = generator of the dual code RM(m-r-1, m)."""
        if self.r >= self.m:
            return np.zeros((0, self.n), dtype=np.uint8)
        return evaluation_matrix(self.m, monomials(self.m, self.m - self.r - 1))

    @cached_property
    def _G32(self) -> np.ndarray:
        return self.G.astype(np.int32)

    @cached_property
    def _H32(self) -> np.ndarray:
        return self.H.astype(np.int32)

    # ---------------------------------------------------------------- encoding
    def encode(self, u: np.ndarray) -> np.ndarray:
        """Encode message bits u (..., k) -> codewords (..., n), dtype uint8."""
        u = np.asarray(u)
        return ((u.astype(np.int32) @ self._G32) & 1).astype(np.uint8)

    def random_codewords(self, batch: int, rng: np.random.Generator):
        u = rng.integers(0, 2, size=(batch, self.k), dtype=np.uint8)
        return u, self.encode(u)

    def syndrome(self, c: np.ndarray) -> np.ndarray:
        c = np.asarray(c)
        return ((c.astype(np.int32) @ self._H32.T) & 1).astype(np.uint8)

    def is_codeword(self, c: np.ndarray) -> np.ndarray:
        """Boolean (...,) telling whether each word lies in the code."""
        if self.H.shape[0] == 0:
            return np.ones(np.asarray(c).shape[:-1], dtype=bool)
        return ~self.syndrome(c).any(axis=-1)

    # ----------------------------------------------------------- Reed decoding
    def reed_decode(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Reed's majority-logic hard-decision decoder.

        For degree d = r, ..., 0 the coefficient of each degree-d monomial A is
        the majority, over the 2**(m-d) cosets of span{e_j : j in A}, of the
        XOR of the received bits in the coset (after removing the already
        decoded higher-degree part).  Ties are resolved to 0.

        Always returns a valid codeword; used (as in Ye--Abbe, Alg. 5) to map
        the output of RPA onto the code.

        Returns (message bits (B, k), codeword (B, n)).
        """
        y = np.atleast_2d(np.asarray(y, dtype=np.uint8)).copy()
        B = y.shape[0]
        idx = np.arange(self.n)
        msg = np.zeros((B, self.k), dtype=np.uint8)
        pos = {A: i for i, A in enumerate(self.monomials)}
        for d in range(self.r, -1, -1):
            part = np.zeros_like(y)
            for A in (A for A in self.monomials if popcount(A) == d):
                f = y.copy()
                for j in range(self.m):
                    if (A >> j) & 1:
                        f ^= f[:, idx ^ (1 << j)]
                sel = idx[(idx & A) == 0]
                votes = f[:, sel].sum(axis=1, dtype=np.int64)
                a = (2 * votes > sel.size).astype(np.uint8)
                i = pos[A]
                msg[:, i] = a
                part ^= a[:, None] * self.G[i][None, :]
            y ^= part
        return msg, self.encode(msg)


# ---------------------------------------------------------------- coordinates
def _gf2_rank(cols: list[int]) -> int:
    rank, rows = 0, list(cols)
    while rows:
        piv = rows.pop()
        if piv == 0:
            continue
        rank += 1
        low = piv & -piv
        rows = [v ^ piv if v & low else v for v in rows]
    return rank


def affine_permutation(m: int, rng: np.random.Generator) -> np.ndarray:
    """A uniformly random affine automorphism z -> A z + beta of F_2^m, as an index map.

    ``perm[z]`` is the image of evaluation point z (A uniform on GL(m, 2)).
    Every RM(r, m) code is invariant: if c is a codeword, so is c[perm].
    """
    while True:
        cols = [int(v) for v in rng.integers(0, 1 << m, size=m)]
        if _gf2_rank(cols) == m:
            break
    z = np.arange(1 << m, dtype=np.int64)
    img = np.zeros(1 << m, dtype=np.int64)
    for j, col in enumerate(cols):
        img ^= ((z >> j) & 1) * col
    return img ^ int(rng.integers(0, 1 << m))


def interleave_positions(m: int, h: int, g: int, z: int) -> np.ndarray:
    """Code positions of implicit interleave ``z`` (Pfister et al., Sec. IV-B).

    The index bits are split as v = (u, z, w) with u = the h LSBs (position
    inside a b = 2**h block), z = the next g bits (interleave label) and w =
    the remaining m-h-g bits (block number).  For fixed z the returned array
    lists the 2**(m-g) positions ordered by the sub-index u + 2**h * w, under
    which the restricted code is exactly RM(r, m-g).
    """
    if not 0 <= z < (1 << g):
        raise ValueError("interleave label out of range")
    t = np.arange(1 << (m - g))
    u = t & ((1 << h) - 1)
    w = t >> h
    return (u | (z << h) | (w << (h + g))).astype(np.int64)
