"""E0 -- validation of the RPA implementation on memoryless channels.

(a) AWGN / BPSK, RM(2,6): RPA, RPA with a Chase list of 8, and *exact* ML
    (coset enumeration), BLER vs Eb/N0.
(b) BSC: RPA for RM(2,7), RM(3,7), RM(2,8), RM(3,8), BLER vs crossover
    probability, together with the ML lower bound (Ye--Abbe's method).
Writes results/e0_validation.json.
"""

import json

import numpy as np

from common import RESULTS, ResultStore, log, stable_seed
from rmfsc.decoders import RPADecoder
from rmfsc.ml import ml_decode
from rmfsc.montecarlo import MCRunner, clopper_pearson
from rmfsc.receivers import Scheme
from rmfsc.rm import RMCode

# Grids chosen so that each code sees BLER between ~1e-4 and ~1e-1 (a first pass
# with lower p gave zero errors in 5e4 frames for RM(2,8) up to p = 0.14).
BSC_GRID = {(2, 7): [0.11, 0.12, 0.13, 0.14, 0.15, 0.16],
            (3, 7): [0.03, 0.035, 0.04, 0.05, 0.06, 0.07],
            (2, 8): [0.15, 0.16, 0.17, 0.18, 0.19, 0.20],
            (3, 8): [0.08, 0.09, 0.10, 0.11]}


def awgn_part():
    code = RMCode(2, 6)
    decs = {"RPA": RPADecoder(code), "RPA-list8": RPADecoder(code, list_t=3)}
    out = []
    for snr in (1.0, 2.0, 3.0, 4.0):
        rng = np.random.default_rng(int(10 * snr))
        F = 4000 if snr < 3.5 else 12000
        _, c = code.random_codewords(F, rng)
        sigma = np.sqrt(1.0 / (2 * code.rate * 10 ** (snr / 10)))
        L = 2.0 * ((1.0 - 2.0 * c) + sigma * rng.standard_normal(c.shape)) / sigma**2
        row = {"ebn0_db": snr, "frames": F}
        for name, d in list(decs.items()) + [("ML", None)]:
            ch = ml_decode(code, L) if d is None else d.decode(L)
            e = int((ch != c).any(axis=1).sum())
            lo, hi = clopper_pearson(e, F)
            row[name] = {"errors": e, "bler": e / F, "lo": lo, "hi": hi}
        log(f"AWGN RM(2,6) {snr} dB: " + "  ".join(
            f"{k}={row[k]['bler']:.2e}" for k in ("RPA", "RPA-list8", "ML")))
        out.append(row)
    return out


if __name__ == "__main__":
    awgn_file = RESULTS / "e0_validation.json"
    if not awgn_file.exists():   # resumable, like the BSC part
        awgn_file.write_text(json.dumps({"awgn_rm26": awgn_part()}, indent=1))
    store = ResultStore("e0_bsc")
    sch = Scheme("RPA", "memoryless")
    with MCRunner() as mc:
        for (r, m), grid in BSC_GRID.items():
            for p in grid:
                chan = {"type": "ge", "p_gb": 0.5, "p_bg": 0.5, "eps_g": p, "eps_b": p}
                key = store.key("bsc", sch.name, r, m, chan)
                if store.has(key):
                    continue
                pt = mc.run_point(sch, r, m, chan, seed=stable_seed(key), verbose=True,
                                  target_errors=100,
                                  max_frames=20_000 if m == 8 and r == 3 else 50_000,
                                  chunk=50 if m == 8 and r == 3 else 500, batch=50)
                store.add(key, pt, tag="bsc", p=p)
