"""Shared definitions for the experiments: channels, schemes, result storage."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))

from rmfsc.receivers import Scheme  # noqa: E402

# --------------------------------------------------------------------- channels
# Gilbert--Elliott channels, parametrised by Pr(Bad), mean Bad-burst length and
# the crossover probabilities in the Good / Bad states.
CH_A = {"type": "ge_stats", "pi_b": 0.10, "burst": 10, "eps_g": 0.005, "eps_b": 0.5}
CH_B = {"type": "ge_stats", "pi_b": 0.10, "burst": 20, "eps_g": 0.002, "eps_b": 0.5}
CHANNELS = {"A": CH_A, "B": CH_B}


def severity_family(pi_b: float) -> dict:
    """Channel A with a different fraction of time in the Bad state."""
    return {**CH_A, "pi_b": float(pi_b)}


def bsc_equivalent(chan: dict) -> dict:
    """Memoryless BSC with the same average crossover probability (reference)."""
    from rmfsc.montecarlo import channel_from_spec
    eb = channel_from_spec(chan).summary()["eps_bar"]
    return {"type": "ge", "p_gb": 0.5, "p_bg": 0.5, "eps_g": eb, "eps_b": eb}


# ---------------------------------------------------------------------- schemes
PKCR_B = 4
MAIN_SCHEMES = [
    Scheme("Naive (natural order)", "memoryless"),
    Scheme("PKCR scramble b=4 + RPA", "pkcr", b=PKCR_B, g=0, scramble="affine"),
    Scheme("Interleaver + RPA", "memoryless", interleaver="random"),
    Scheme("Interleaver + RPA-list4", "memoryless", interleaver="random", list_t=2),
    Scheme("Turbo-EQ + interleaver", "turbo", interleaver="random", siso="list",
           siso_list_t=2, turbo_iters=4),
    Scheme("Genie CSI + interleaver", "genie", interleaver="random"),
]

MAIN_CODES = [(1, 7), (2, 7), (3, 7), (4, 7),
              (2, 8), (3, 8), (4, 8),
              (2, 6), (3, 6), (4, 6)]


def frame_budget(scheme: Scheme, r: int, m: int) -> dict:
    """Stopping rule per point (more frames for cheap decoders)."""
    expensive = scheme.kind == "turbo" and r >= 3 and m >= 8
    chunk = 20 if expensive else (50 if (scheme.kind == "turbo" or (r >= 3 and m >= 8)) else 200)
    return {"target_errors": 100,
            "max_frames": 10_000 if expensive else 20_000,
            "chunk": chunk, "batch": min(chunk, 50)}


# ---------------------------------------------------------------- result store
class ResultStore:
    """Append-only JSON list of points; supports resuming interrupted runs."""

    def __init__(self, name: str):
        RESULTS.mkdir(exist_ok=True)
        self.path = RESULTS / f"{name}.json"
        self.points = json.loads(self.path.read_text()) if self.path.exists() else []

    @staticmethod
    def key(tag: str, scheme_name: str, r: int, m: int, chan: dict) -> str:
        return json.dumps([tag, scheme_name, r, m, chan], sort_keys=True)

    def has(self, key: str) -> bool:
        return any(p.get("key") == key for p in self.points)

    def add(self, key: str, point: dict, **meta):
        point = {"key": key, **meta, **point}
        self.points.append(point)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.points, indent=1))
        os.replace(tmp, self.path)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stable_seed(key: str) -> int:
    """Reproducible per-point seed (Python's str hash is salted per process)."""
    import zlib
    return zlib.crc32(key.encode())
