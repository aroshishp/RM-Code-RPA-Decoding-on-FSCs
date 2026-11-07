"""Extension 1, experiment X4 -- the error-count model.

For a fading-type channel with a BSC in every state, an interleaved receiver
that uses constant-magnitude (memoryless) LLRs fails with probability

    BLER = sum_w Pr(W = w) f(w),

where W is the number of channel errors in the frame (rmfsc.analysis) and
f(w) is the decoder's failure probability on a uniformly random weight-w
error pattern.  This script estimates f(w) for each code by simulation with
exactly w errors (random codewords, LLR magnitude log(19), i.e. eps = 0.05):
a coarse scan locates the transition, then about 20 grid points are refined
(stop at 150 failures or a CPU budget).  It also checks how much f depends on
the LLR magnitude.  Writes results/x4_countmodel.json (resumable per code).
"""

import json
import multiprocessing as mp
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from common import RESULTS, log
from ext1_common import DEC_MS, aut_for

CODES = [(2, 5), (2, 7), (3, 7), (2, 8), (4, 8), (5, 9), (4, 9), (3, 8), (5, 10), (3, 9),
         (4, 10), (5, 11)]
ELL = float(np.log(0.95 / 0.05))
WORKERS = 10
_DEC: dict = {}


def _chunk(r, m, aut, w, F, ell, seed):
    from rmfsc import RMCode, RPADecoder
    if (r, m, aut) not in _DEC:
        code = RMCode(r, m)
        _DEC[(r, m, aut)] = (code, RPADecoder(code, n_aut=aut))
    code, dec = _DEC[(r, m, aut)]
    rng = np.random.default_rng(seed)
    errs = done = 0
    while done < F:
        B = min(50, F - done)
        _, c = code.random_codewords(B, rng)
        e = np.zeros((B, code.n), dtype=np.uint8)
        if w > 0:
            idx = np.argpartition(rng.random((B, code.n)), w - 1, axis=1)[:, :w]
            np.put_along_axis(e, idx, 1, axis=1)
        L = ell * (1.0 - 2.0 * (c ^ e))
        errs += int((dec.decode(L) != c).any(axis=1).sum())
        done += B
    return errs, done


def estimate(pool, r, m, w, ell, target, max_frames, seed):
    cost = DEC_MS[(r, m)] * aut_for(r)
    chunk = int(np.clip(2000 / cost, 4, 400))
    ss = np.random.SeedSequence(seed)
    errs = frames = submitted = 0
    inflight = set()
    while True:
        while errs < target and submitted < max_frames and len(inflight) < WORKERS:
            n = min(chunk, max_frames - submitted)
            inflight.add(pool.submit(_chunk, r, m, aut_for(r), w, n, ell, ss.spawn(1)[0]))
            submitted += n
        if not inflight:
            return errs, frames
        done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
        for f in done:
            e, d = f.result()
            errs += e
            frames += d


def run_code(pool, r, m, ell=ELL, budget_cpu=300.0):
    n = 1 << m
    cost = DEC_MS[(r, m)] * aut_for(r) / 1000.0
    cmax = int(np.clip(budget_cpu / cost, 400, 20000))
    # coarse scan for the 50% point
    coarse = sorted({max(1, int(round(n * p))) for p in
                     (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.13, 0.17, 0.22, 0.28, 0.35)})
    fc = []
    for i, w in enumerate(coarse):
        e, d = estimate(pool, r, m, w, ell, 60, min(cmax, 200), seed=1000 * m + 10 * r + i)
        fc.append(e / d)
        if e / d > 0.97:
            break
    ws, fs = np.array(coarse[:len(fc)]), np.array(fc)
    w50 = float(np.interp(0.5, fs, ws)) if fs.max() >= 0.5 else float(ws[-1])
    grid = sorted({int(round(v)) for v in np.linspace(max(1.0, 0.4 * w50), 1.7 * w50, 20)}
                  | ({*range(1, int(np.ceil(1.7 * w50)) + 1)} if w50 < 12 else set()))
    grid = [w for w in grid if 0 < w < n]
    rows = []
    for j, w in enumerate(grid):
        e, d = estimate(pool, r, m, w, ell, 150, cmax, seed=10**6 * m + 1000 * r + j)
        rows.append((w, e, d))
        if d and e / d > 0.999:
            break
    return {"r": r, "m": m, "n": n, "ell": ell, "aut": aut_for(r), "w50": w50,
            "w": [x[0] for x in rows], "errors": [x[1] for x in rows], "frames": [x[2] for x in rows],
            "coarse_w": ws.tolist(), "coarse_f": fs.tolist()}


if __name__ == "__main__":
    path = RESULTS / "x4_countmodel.json"
    res = json.loads(path.read_text()) if path.exists() else {"fw": {}, "ell_check": {}}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(WORKERS, mp_context=ctx) as pool:
        for (r, m) in CODES:
            k = f"{r},{m}"
            if k in res["fw"]:
                continue
            t = time.time()
            res["fw"][k] = run_code(pool, r, m)
            path.write_text(json.dumps(res, indent=1))
            d = res["fw"][k]
            log(f"RM({r},{m}): w50={d['w50']:.1f}, {len(d['w'])} grid points, "
                f"{sum(d['frames'])} frames, {time.time() - t:.0f}s")
        # sensitivity of f(w) to the LLR magnitude (eps from 0.015 to 0.10)
        for eps in (0.015, 0.10):
            k = f"3,7@{eps}"
            if k not in res["ell_check"]:
                res["ell_check"][k] = run_code(pool, 3, 7, ell=float(np.log((1 - eps) / eps)))
                path.write_text(json.dumps(res, indent=1))
                log(f"ell check eps={eps} done")
