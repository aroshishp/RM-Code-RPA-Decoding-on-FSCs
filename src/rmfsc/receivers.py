"""End-to-end transmission schemes and receivers.

A :class:`Scheme` describes the transmitter processing and the receiver.

``kind`` (receiver)
    ``"memoryless"``  LLRs of the stationary-average channel W-bar, then the
                      RM decoder.  (Memory ignored.)
    ``"pkcr"``        Pfister et al. construction: b-bit blocks with random
                      block scrambling (mode ``scramble``), block front end
                      with stationary boundary prior and symbol-level
                      descrambling; then joint RM decoding (g = 0) or separate
                      decoding of the 2**g punctured sub-codes RM(r, m-g)
                      (g >= 1, the decoder used in the theorem).
    ``"bcjr"``        one BCJR pass with uniform priors, then the RM decoder.
    ``"turbo"``       turbo equalization: BCJR <-> soft-output RM decoder,
                      exchanging extrinsic LLRs for up to ``turbo_iters``
                      iterations (see :meth:`Receiver._turbo`).
    ``"genie"``       LLRs computed with the true state sequence.
    ``"genie_x"``     BCJR given perfect priors on every *other* input, i.e. the
                      LLR of x_i when all other inputs are known (for ISI
                      channels this is the matched-filter bound; it needs the
                      transmitted inputs and is a reference, not a receiver).

``interleaver`` (transmitter, applies to every kind)
    ``"none"``    natural order -- with ``kind="pkcr"`` this is exactly the
                  construction of the theorem (implicit interleaving).
    ``"random"``  a fixed pseudo-random permutation of the n code bits.
    ``"block"``   a fixed pseudo-random permutation of the n/b blocks of b
                  bits (blocks stay contiguous on the channel, so the PKCR
                  block front end still sees each block's channel uses).

Channel position p carries code bit perm[p]; receivers compute LLRs in
channel order and de-interleave them (and interleave priors in the turbo
loop).

:func:`run_frames` simulates a batch of random codewords and returns error
counts, including a lower bound on the block error rate of the ML decoder for
the *true* channel: a decoding error is counted as ML-unavoidable when the
decoder output is a codeword whose true-channel likelihood Pr(y | tx(c_hat))
is at least that of the transmitted codeword (Ye--Abbe's method, applied with
the exact FSC likelihood).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .bcjr import bcjr_extrinsic, loglik
from .channels import FSC, LLR_CLIP
from .decoders import RPADecoder
from .frontends import block_llrs, genie_llrs, memoryless_llrs
from .rm import RMCode, interleave_positions
from .scrambling import BlockScrambler

KINDS = ("memoryless", "pkcr", "bcjr", "turbo", "genie", "genie_x")
INTERLEAVERS = ("none", "random", "block")


@dataclass
class Scheme:
    name: str
    kind: str
    interleaver: str = "none"
    interleaver_seed: int = 2026
    # Pfister et al. construction (b is also the unit of the block interleaver)
    b: int = 1
    g: int = 0
    scramble: str = "affine"
    # RM decoder
    decoder: str = "auto"
    list_t: int = 0
    n_aut: int = 1                 # automorphism-ensemble size (1 = off)
    # turbo equalization
    turbo_iters: int = 4
    siso: str = "list"
    siso_list_t: int = 3
    alpha: float = 1.0
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if self.interleaver not in INTERLEAVERS:
            raise ValueError(f"interleaver must be one of {INTERLEAVERS}")

    def to_dict(self) -> dict:
        return asdict(self)


def make_permutation(kind: str, n: int, b: int, seed: int) -> np.ndarray | None:
    rng = np.random.default_rng(seed)
    if kind == "none":
        return None
    if kind == "random":
        return rng.permutation(n)
    if kind == "block":
        if n % b:
            raise ValueError("block size must divide n")
        bp = rng.permutation(n // b)
        return (bp[:, None] * b + np.arange(b)[None, :]).ravel()
    raise ValueError(kind)


class Receiver:
    """Binds a scheme to a code and a channel; reusable across batches."""

    def __init__(self, scheme: Scheme, code: RMCode, fsc: FSC):
        self.s = scheme
        self.code = code
        self.fsc = fsc
        s = scheme
        list_t = s.siso_list_t if s.kind == "turbo" else s.list_t
        self.dec = RPADecoder(code, s.decoder, list_t=list_t, n_aut=s.n_aut)
        self.perm = make_permutation(s.interleaver, code.n, s.b, s.interleaver_seed)
        self.bperm = None if self.perm is None or s.interleaver != "block" else self.perm[::s.b] // s.b
        if s.kind != "pkcr" and s.interleaver != "block" and s.b != 1:
            raise ValueError("b only applies to kind='pkcr' or the block interleaver")
        if s.kind == "pkcr":
            if s.interleaver == "random":
                raise ValueError("a bit interleaver would split PKCR blocks; use 'block'")
            h = int(np.log2(s.b))
            if 1 << h != s.b:
                raise ValueError("block size must be a power of two")
            if h + s.g > code.m:
                raise ValueError("need h + g <= m")
            self.h = h
            self.scr = BlockScrambler(s.b, s.scramble)
            if s.g > 0:
                self.sub = RMCode(code.r, code.m - s.g)
                self.sub_dec = RPADecoder(self.sub, s.decoder, list_t=s.list_t, n_aut=s.n_aut)
                self.sub_pos = [interleave_positions(code.m, h, s.g, z) for z in range(1 << s.g)]

    # ------------------------------------------------------------ helpers
    def to_code(self, Lch: np.ndarray) -> np.ndarray:
        if self.perm is None:
            return Lch
        L = np.empty_like(Lch)
        L[:, self.perm] = Lch
        return L

    def to_chan(self, Lcode: np.ndarray) -> np.ndarray:
        return Lcode if self.perm is None else Lcode[:, self.perm]

    # ------------------------------------------------------------ transmitter
    def draw_side_info(self, B: int, rng):
        if self.s.kind == "pkcr":
            return self.scr.draw(B, self.code.n, rng)
        return None

    def transmit_map(self, c: np.ndarray, side) -> np.ndarray:
        z = c
        if self.s.kind == "pkcr":
            cols, beta = side
            z = self.scr.scramble(c, cols, beta)
        return self.to_chan(z)

    # --------------------------------------------------------------- receiver
    def receive(self, y: np.ndarray, states: np.ndarray, side,
                x: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """Decode channel outputs y; ``x`` (channel inputs) is used only by genie_x."""
        s, fsc = self.s, self.fsc
        info: dict = {}
        if s.kind == "memoryless":
            return self.dec.decode(self.to_code(memoryless_llrs(fsc, y))), info
        if s.kind == "genie":
            return self.dec.decode(self.to_code(genie_llrs(fsc, y, states))), info
        if s.kind == "genie_x":
            if x is None or s.kind == "pkcr":
                raise ValueError("genie_x needs the transmitted channel inputs")
            La = LLR_CLIP * (1.0 - 2.0 * np.asarray(x, dtype=np.float64))
            return self.dec.decode(self.to_code(bcjr_extrinsic(fsc, y, La))), info
        if s.kind == "bcjr":
            return self.dec.decode(self.to_code(bcjr_extrinsic(fsc, y))), info
        if s.kind == "pkcr":
            cols, beta = side
            if self.bperm is not None:          # channel block k carries code block bperm[k]
                cols, beta = cols[:, self.bperm], beta[:, self.bperm]
            L = self.to_code(block_llrs(fsc, y, s.b, cols, beta))
            if s.g == 0:
                return self.dec.decode(L), info
            out = np.empty(y.shape, dtype=np.uint8)
            for pos in self.sub_pos:
                out[:, pos] = self.sub_dec.decode(L[:, pos])
            return out, info
        if s.kind == "turbo":
            return self._turbo(y)
        raise AssertionError

    def _turbo(self, y: np.ndarray):
        """Turbo equalization (BCJR in channel order <-> SISO RM decoder).

        With ``select=True`` (default; ``extra={"select": False}`` disables it)
        every candidate codeword produced by the SISO decoder in every
        iteration is scored by its exact true-channel likelihood Pr(y | c),
        and the best one is output.  This removes the iteration-to-iteration
        oscillation of turbo loops on short codes and makes the receiver
        monotone in the number of iterations.
        """
        s = self.s
        select = s.extra.get("select", True)
        B, n = y.shape
        La = np.zeros((B, n))                     # priors, code order
        out = np.zeros((B, n), dtype=np.uint8)
        best_ll = np.full(B, -np.inf)
        prev = np.full((B, n), 2, dtype=np.uint8)
        active = np.arange(B)
        iters = np.zeros(B, dtype=np.int64)
        for _ in range(s.turbo_iters):
            if active.size == 0:
                break
            Le_ch = self.to_code(bcjr_extrinsic(self.fsc, y[active], self.to_chan(La[active])))
            ch, Lout, cands = self.dec.siso(Le_ch, s.siso)
            Le_dec = Lout if s.siso == "agg" else Lout - Le_ch
            La[active] = np.clip(s.alpha * Le_dec, -LLR_CLIP, LLR_CLIP)
            iters[active] += 1
            if select:
                Ba, T, _ = cands.shape
                xc = self.to_chan(cands.reshape(Ba * T, n))
                ll = loglik(self.fsc, xc, np.repeat(y[active], T, axis=0)).reshape(Ba, T)
                j = ll.argmax(axis=1)
                llj = ll[np.arange(Ba), j]
                upd = llj > best_ll[active]
                best_ll[active[upd]] = llj[upd]
                out[active[upd]] = cands[np.arange(Ba)[upd], j[upd]]
            else:
                out[active] = ch
            done = self.code.is_codeword(ch) & (ch == prev[active]).all(axis=1)
            prev[active] = ch
            active = active[~done]
        return out, {"iters": iters}


def run_frames(rx: Receiver, B: int, rng: np.random.Generator, ml_lb: bool = True) -> dict:
    """Simulate B frames; return counts."""
    code, fsc = rx.code, rx.fsc
    _, c = code.random_codewords(B, rng)
    side = rx.draw_side_info(B, rng)
    x = rx.transmit_map(c, side)
    y, states = fsc.simulate(x, rng)
    ch, info = rx.receive(y, states, side, x=x)
    err = (ch != c).any(axis=1)
    res = {"frames": int(B), "errors": int(err.sum()),
           "bit_errors": int((ch != c).sum()),
           "channel_flips": int((x != y).sum())}
    wrong = np.flatnonzero(err)
    res["undetected"] = int(code.is_codeword(ch[wrong]).sum()) if wrong.size else 0
    # ML lower bound (Ye--Abbe): a decoded codeword at least as likely as the
    # transmitted one.  ``ml_lb`` counts ">=" events, ``ml_ties`` the subset
    # with equal likelihood; an ML decoder with random tie-breaking fails on a
    # tie with probability >= 1/2, so the rigorous bound is ml_lb - ml_ties/2.
    res["ml_lb"] = res["ml_ties"] = 0
    if ml_lb and wrong.size:
        cw = wrong[code.is_codeword(ch[wrong])]
        if cw.size:
            sub_side = None if side is None else tuple(a[cw] for a in side)
            xh = rx.transmit_map(ch[cw], sub_side)
            ll_hat, ll_true = loglik(fsc, xh, y[cw]), loglik(fsc, x[cw], y[cw])
            tie = np.abs(ll_hat - ll_true) <= 1e-9 * np.maximum(1.0, np.abs(ll_true))
            res["ml_lb"] = int(((ll_hat >= ll_true) | tie).sum())
            res["ml_ties"] = int(tie.sum())
    if "iters" in info:
        res["iter_sum"] = int(info["iters"].sum())
    return res
