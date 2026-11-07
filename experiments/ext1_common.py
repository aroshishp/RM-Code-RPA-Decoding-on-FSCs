"""Shared definitions for extension 1: >= 3-state FSCs and longer RM codes.

Decoder policy (the same for every receiver and code length):
  * order r <= 3: soft RPA (Ye--Abbe), as in part (ii);
  * order r >= 4: Simplified RPA with an ensemble of 4 affine automorphisms
    (plain SRPA is far from ML at m >= 8, see docs/extension1.md).
Turbo equalization uses a list of 2 (Chase) for r <= 3 and the 4 automorphism
candidates for r >= 4 as the SISO list (ablation E4 of part (ii) showed list
size 2 is as good as 4).
"""

from __future__ import annotations

import numpy as np

from common import CH_A, ResultStore, log, stable_seed  # noqa: F401  (re-exported)
from rmfsc.receivers import Scheme

# --------------------------------------------------------------------- channels
CH_F8 = {"type": "fsmc", "K": 8, "snr_db": 6.3, "fd_t": 0.01}       # Rayleigh FSMC, eps_bar = 0.05
CH_EPR4 = {"type": "isi", "target": "EPR4", "snr_db": 2.0}            # 8-state partial response
EXT_CHANNELS = {"A": CH_A, "F8": CH_F8, "EPR4": CH_EPR4}


def fsmc(K: int, fd_t: float = 0.01) -> dict:
    return {"type": "fsmc", "K": K, "snr_db": 6.3, "fd_t": fd_t}


def pr(target: str, snr_db: float = 2.0) -> dict:
    return {"type": "isi", "target": target, "snr_db": snr_db}


def memoryless_ref(chan: dict) -> dict:
    """The same per-use marginal channel W-bar without memory."""
    return {"type": "memoryless", "base": chan}


def is_isi(chan: dict) -> bool:
    return chan["type"] == "isi"


# ------------------------------------------------------------------------ codes
#   n = 32: rate-1/2 family only;  n = 2048: RM(5,11) (rate 1/2) without turbo
EXT_CODES = [(2, 5), (2, 7), (4, 7), (2, 8), (4, 8), (3, 7), (5, 9), (4, 9),
             (3, 8), (5, 10), (3, 9), (4, 10), (5, 11)]                 # roughly by cost
HALF_RATE = [(2, 5), (3, 7), (4, 9), (5, 11)]
NO_TURBO = {(5, 11)}

# single-decode cost (ms, one core, noisy input) used for frame budgets
DEC_MS = {(2, 5): 0.02, (2, 6): 0.05, (2, 7): 0.2, (3, 7): 10, (4, 7): 1.4, (2, 8): 0.8,
          (3, 8): 110, (4, 8): 7, (3, 9): 340, (4, 9): 40, (5, 9): 18, (4, 10): 170,
          (5, 10): 88, (5, 11): 180, (3, 6): 1.0, (4, 6): 0.3, (1, 7): 0.01}


def aut_for(r: int) -> int:
    return 4 if r >= 4 else 1


# ---------------------------------------------------------------------- schemes
NAMES = {
    "naive": "Naive RPA (natural order)",
    "pkcr": "PKCR scrambling (b=4) + RPA",
    "int": "Random interleaver + RPA",
    "bcjr": "Interleaver + BCJR + RPA",
    "turbo": "Turbo-EQ + interleaver",
    "genie": "Genie state + interleaver + RPA",
    "genie_x": "Genie other inputs + interleaver + RPA",
    "ref": "RPA on memoryless W-bar (reference)",
}


def scheme(key: str, r: int, **kw) -> Scheme:
    a = aut_for(r)
    if key == "naive":
        return Scheme(NAMES[key], "memoryless", n_aut=a)
    if key == "pkcr":
        return Scheme(NAMES[key], "pkcr", b=kw.get("b", 4), g=0, scramble=kw.get("scramble", "affine"),
                      n_aut=a)
    if key in ("int", "ref"):
        return Scheme(NAMES[key], "memoryless", interleaver="random" if key == "int" else "none",
                      n_aut=a)
    if key == "bcjr":
        return Scheme(NAMES[key], "bcjr", interleaver="random", n_aut=a)
    if key == "turbo":
        return Scheme(NAMES[key], "turbo", interleaver="random", siso="list",
                      siso_list_t=1 if r <= 3 else 0, n_aut=a, turbo_iters=4)
    if key in ("genie", "genie_x"):
        return Scheme(NAMES[key], key, interleaver="random", n_aut=a)
    raise KeyError(key)


def receivers_for(chan: dict, r: int, m: int) -> list[tuple[str, Scheme, dict]]:
    """(key, scheme, channel spec) for the main receiver set on this channel."""
    keys = ["naive", "pkcr", "int"] + (["bcjr"] if is_isi(chan) else [])
    if (r, m) not in NO_TURBO:
        keys.append("turbo")
    keys += ["genie_x" if is_isi(chan) else "genie", "ref"]
    return [(k, scheme(k, r), memoryless_ref(chan) if k == "ref" else chan) for k in keys]


def cost_ms(s: Scheme, r: int, m: int) -> float:
    d = DEC_MS[(r, m)] * s.n_aut
    if s.kind == "turbo":
        d *= 3 * (1 << s.siso_list_t)          # ~3 iterations on average, list of 2**t
    return d + 0.05


def frame_budget(s: Scheme, r: int, m: int, cpu_seconds: float | None = None) -> dict:
    """Stop at 100 errors, or when the point has used its CPU budget (10 workers)."""
    cpu = cpu_seconds if cpu_seconds is not None else (3000 if s.kind == "turbo" else 1200)
    c = cost_ms(s, r, m)
    max_frames = int(np.clip(cpu * 1000 / c, 1000, 20000))
    chunk = int(np.clip(3000 / c, 4, 200))
    return {"target_errors": 100, "max_frames": max_frames, "chunk": chunk,
            "batch": min(chunk, 50)}
