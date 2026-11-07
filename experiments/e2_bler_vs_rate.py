"""E2 -- main result: BLER vs code rate on fixed Gilbert--Elliott channels.

For channels A and B and every RM code in MAIN_CODES, runs all MAIN_SCHEMES
(naive, PKCR scrambling + RPA, interleaver + RPA, interleaver + RPA-list,
turbo equalization with interleaver, genie) plus a reference: RPA on a
memoryless BSC with the same average crossover probability.
Results are appended to results/e2_bler_vs_rate.json (resumable).

Usage:  python experiments/e2_bler_vs_rate.py [A|B ...]
"""

import sys

from common import (CHANNELS, MAIN_CODES, MAIN_SCHEMES, ResultStore, bsc_equivalent,
                    frame_budget, log, stable_seed)
from rmfsc.montecarlo import MCRunner
from rmfsc.receivers import Scheme

BSC_REF = Scheme("RPA on BSC(eps_bar) [memoryless ref.]", "memoryless")

if __name__ == "__main__":
    which = sys.argv[1:] or list(CHANNELS)
    store = ResultStore("e2_bler_vs_rate")
    with MCRunner() as mc:
        for cname in which:
            chan = CHANNELS[cname]
            for (r, m) in MAIN_CODES:
                todo = [(s, chan) for s in MAIN_SCHEMES] + [(BSC_REF, bsc_equivalent(chan))]
                for s, ch in todo:
                    key = store.key(cname, s.name, r, m, ch)
                    if store.has(key):
                        continue
                    log(f"channel {cname}  RM({r},{m})  {s.name}")
                    pt = mc.run_point(s, r, m, ch, seed=stable_seed(key),
                                      verbose=True, **frame_budget(s, r, m))
                    store.add(key, pt, tag=cname)
