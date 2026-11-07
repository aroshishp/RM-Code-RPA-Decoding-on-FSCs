"""Random block scrambling (Pfister et al., Definition 12).

The codeword is cut into consecutive blocks of b bits (bit j of block k is
code position k*b + j, i.e. the h = log2(b) least-significant index bits
select the position inside a block).  Block k is mapped to

    z_k = A_k x_k + beta_k   over F_2^b,

with A_k uniform over GL(b, 2) and beta_k uniform over F_2^b, independently
for every block and frame; the maps are revealed to the receiver.

Matrices are stored by columns as integer bitmasks: ``cols[..., j]`` is the
image of the j-th unit vector, so A x = XOR of cols[j] over the set bits j.

Modes: ``"none"`` (A = I, beta = 0), ``"beta"`` (A = I, random beta) and
``"affine"`` (random A and beta).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

MODES = ("none", "beta", "affine")


@njit(cache=True)
def _invertible(cols, b):
    basis = np.zeros(b, dtype=np.int64)
    for j in range(b):
        v = cols[j]
        inserted = False
        for bit in range(b - 1, -1, -1):
            if not (v >> bit) & 1:
                continue
            if basis[bit] == 0:
                basis[bit] = v
                inserted = True
                break
            v ^= basis[bit]
        if not inserted:
            return False
    return True


@njit(cache=True)
def _invertible_batch(cand, b):
    out = np.empty(cand.shape[0], dtype=np.bool_)
    for i in range(cand.shape[0]):
        out[i] = _invertible(cand[i], b)
    return out


def sample_gl2(count: int, b: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` uniform elements of GL(b, 2) as column bitmasks, shape (count, b)."""
    out = np.empty((count, b), dtype=np.int64)
    filled = 0
    while filled < count:
        need = count - filled
        cand = rng.integers(0, 1 << b, size=(4 * need + 8, b), dtype=np.int64)
        ok = cand[_invertible_batch(cand, b)][:need]
        out[filled:filled + len(ok)] = ok
        filled += len(ok)
    return out


def bits_to_blocks(c: np.ndarray, b: int) -> np.ndarray:
    """(B, n) bits -> (B, n/b) integers, bit j of block k = c[k*b + j]."""
    B, n = c.shape
    w = (1 << np.arange(b, dtype=np.int64))
    return (c.reshape(B, n // b, b).astype(np.int64) * w).sum(axis=2)


def blocks_to_bits(v: np.ndarray, b: int) -> np.ndarray:
    B, nb = v.shape
    return ((v[:, :, None] >> np.arange(b)) & 1).astype(np.uint8).reshape(B, nb * b)


def apply_affine(v: np.ndarray, cols: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """z = A v + beta blockwise; v (B, nb) ints, cols (B, nb, b), beta (B, nb)."""
    z = beta.copy()
    for j in range(cols.shape[-1]):
        z ^= np.where((v >> j) & 1, cols[..., j], 0)
    return z


@dataclass
class BlockScrambler:
    b: int
    mode: str = "affine"

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.b < 1 or self.b > 16:
            raise ValueError("block size must be in [1, 16]")

    def draw(self, B: int, n: int, rng: np.random.Generator):
        """Draw the per-block maps for B frames of length n -> (cols, beta)."""
        nb = n // self.b
        if n % self.b:
            raise ValueError("block size must divide the code length")
        eye = (1 << np.arange(self.b, dtype=np.int64))
        if self.mode == "affine":
            cols = sample_gl2(B * nb, self.b, rng).reshape(B, nb, self.b)
        else:
            cols = np.broadcast_to(eye, (B, nb, self.b)).copy()
        if self.mode == "none":
            beta = np.zeros((B, nb), dtype=np.int64)
        else:
            beta = rng.integers(0, 1 << self.b, size=(B, nb), dtype=np.int64)
        return cols, beta

    def scramble(self, c: np.ndarray, cols: np.ndarray, beta: np.ndarray) -> np.ndarray:
        return blocks_to_bits(apply_affine(bits_to_blocks(c, self.b), cols, beta), self.b)
