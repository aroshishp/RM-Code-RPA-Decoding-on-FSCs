"""Parallel Monte Carlo estimation of block error rates.

Work is split into chunks of frames; each chunk runs in a worker process with
its own independent random stream (``numpy.random.SeedSequence.spawn``).  A
point stops once ``target_errors`` block errors have been seen or
``max_frames`` frames have been simulated.  Error bars are exact
Clopper--Pearson 95% intervals.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
from scipy.stats import beta as beta_dist

from .channels import (FSC, PR_TARGETS, fading_bsc, fsmc_rayleigh, ge_from_stats,
                       gilbert_elliott, isi_awgn, memoryless_equivalent)
from .receivers import Receiver, Scheme, run_frames
from .rm import RMCode

_CHAN_CACHE: dict[str, FSC] = {}


def channel_from_spec(spec: dict) -> FSC:
    """Build a channel from a JSON-able spec (cached: some presets integrate numerically)."""
    key = json.dumps(spec, sort_keys=True)
    if key not in _CHAN_CACHE:
        _CHAN_CACHE[key] = _build_channel(spec)
    return _CHAN_CACHE[key]


def _build_channel(spec: dict) -> FSC:
    t = spec["type"]
    if t == "ge":
        return gilbert_elliott(spec["p_gb"], spec["p_bg"], spec["eps_g"], spec["eps_b"])
    if t == "ge_stats":
        return ge_from_stats(spec["pi_b"], spec["burst"], spec["eps_g"], spec["eps_b"])
    if t == "fading_bsc":
        return fading_bsc(spec["Phi"], spec["eps"])
    if t == "fsmc":
        return fsmc_rayleigh(spec["K"], spec["snr_db"], spec["fd_t"])
    if t == "isi":
        taps = PR_TARGETS[spec["target"]] if "target" in spec else spec["taps"]
        return isi_awgn(taps, spec["snr_db"], levels=spec.get("levels", 16),
                        name=spec.get("target", "ISI"))
    if t == "memoryless":                    # same per-use marginals as spec["base"], no memory
        return memoryless_equivalent(channel_from_spec(spec["base"]))
    if t == "fsc":
        return FSC(np.asarray(spec["P"]), name=spec.get("name", "FSC"))
    raise ValueError(f"unknown channel type {t!r}")


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    a = 1 - conf
    lo = 0.0 if k == 0 else float(beta_dist.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


_RX_CACHE: dict[str, Receiver] = {}


def _receiver(scheme: dict, r: int, m: int, chan: dict) -> Receiver:
    key = json.dumps([scheme, r, m, chan], sort_keys=True)
    rx = _RX_CACHE.get(key)
    if rx is None:
        rx = Receiver(Scheme(**scheme), RMCode(r, m), channel_from_spec(chan))
        _RX_CACHE[key] = rx
    return rx


def _chunk(scheme: dict, r: int, m: int, chan: dict, nframes: int, seed, batch: int, ml_lb: bool):
    rx = _receiver(scheme, r, m, chan)
    rng = np.random.default_rng(seed)
    tot: dict[str, int] = {}
    t0 = time.perf_counter()
    done = 0
    while done < nframes:
        B = min(batch, nframes - done)
        res = run_frames(rx, B, rng, ml_lb=ml_lb)
        for k, v in res.items():
            tot[k] = tot.get(k, 0) + v
        done += B
    tot["cpu_seconds"] = time.perf_counter() - t0
    return tot


class MCRunner:
    def __init__(self, workers: int | None = None):
        self.workers = os.cpu_count() if workers is None else workers
        self.pool = None
        if self.workers and self.workers > 1:
            self.pool = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"))

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def run_point(self, scheme: Scheme | dict, r: int, m: int, chan: dict, *,
                  target_errors: int = 100, max_frames: int = 100_000, chunk: int = 200,
                  batch: int = 50, seed: int = 0, ml_lb: bool = True, verbose: bool = False) -> dict:
        sd = scheme.to_dict() if isinstance(scheme, Scheme) else dict(scheme)
        seeds = iter(np.random.SeedSequence(seed).spawn(1_000_000))
        tot: dict[str, float] = {}
        t0 = time.perf_counter()

        def merge(res):
            for k, v in res.items():
                tot[k] = tot.get(k, 0) + v

        def stop():
            return tot.get("errors", 0) >= target_errors or tot.get("frames", 0) >= max_frames

        if self.pool is None:
            while not stop():
                n = int(min(chunk, max_frames - tot.get("frames", 0)))
                merge(_chunk(sd, r, m, chan, n, next(seeds), batch, ml_lb))
        else:
            inflight = set()
            submitted = 0
            while True:
                while not stop() and len(inflight) < self.workers and submitted < max_frames:
                    n = int(min(chunk, max_frames - submitted))
                    inflight.add(self.pool.submit(_chunk, sd, r, m, chan, n, next(seeds), batch, ml_lb))
                    submitted += n
                if not inflight:
                    break
                done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
                for f in done:
                    merge(f.result())
                if stop():
                    for f in inflight:
                        merge(f.result())
                    break
        F, E = int(tot["frames"]), int(tot["errors"])
        lo, hi = clopper_pearson(E, F)
        out = {
            "scheme": sd, "r": r, "m": m, "n": 1 << m, "k": RMCode(r, m).k,
            "rate": RMCode(r, m).rate, "channel": chan,
            "frames": F, "errors": E, "bler": E / F, "bler_lo": lo, "bler_hi": hi,
            "ber": tot["bit_errors"] / (F * (1 << m)),
            # ml_lb_errors counts ">=" events (ties included, as in Ye--Abbe);
            # ml_lb is the rigorous bound with each tie weighted 1/2.
            "ml_lb_errors": int(tot.get("ml_lb", 0)), "ml_lb_ties": int(tot.get("ml_ties", 0)),
            "ml_lb": (tot.get("ml_lb", 0) - 0.5 * tot.get("ml_ties", 0)) / F,
            "undetected": int(tot.get("undetected", 0)),
            "channel_flip_rate": tot["channel_flips"] / (F * (1 << m)),
            "cpu_ms_per_frame": 1e3 * tot["cpu_seconds"] / F,
            "wall_seconds": time.perf_counter() - t0,
        }
        if "iter_sum" in tot:
            out["avg_turbo_iters"] = tot["iter_sum"] / F
        if verbose:
            print(f"  {sd['name']:<28} RM({r},{m}) frames={F:>7} errs={E:>4} "
                  f"BLER={out['bler']:.3e} [{lo:.1e},{hi:.1e}] MLLB={out['ml_lb']:.2e} "
                  f"{out['cpu_ms_per_frame']:.2f} ms/frame", flush=True)
        return out
