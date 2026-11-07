"""Extension 1, experiment X2 -- BLER vs rate and length on >= 3-state channels.

Channels: Gilbert--Elliott A (2 states, for continuity), F8 (8-state Rayleigh
FSMC) and EPR4 (8-state partial-response ISI).  Codes from n = 32 to 2048
(EXT_CODES), all receivers of ext1_common.receivers_for, with the decoder
policy of ext1_common.  Results are appended to results/x2_bler.json
(resumable); codes run roughly in order of cost so partial results are useful.
"""

import sys

from ext1_common import EXT_CHANNELS, EXT_CODES, ResultStore, frame_budget, log, receivers_for, stable_seed
from rmfsc.montecarlo import MCRunner

if __name__ == "__main__":
    only = set(sys.argv[1:])                      # optional channel names
    store = ResultStore("x2_bler")
    with MCRunner() as mc:
        for (r, m) in EXT_CODES:
            for cname, chan in EXT_CHANNELS.items():
                if only and cname not in only:
                    continue
                for rx, s, spec in receivers_for(chan, r, m):
                    key = store.key(cname, s.name, r, m, spec)
                    if store.has(key):
                        continue
                    log(f"{cname:5s} RM({r},{m})  {s.name}")
                    pt = mc.run_point(s, r, m, spec, seed=stable_seed(key), verbose=True,
                                      **frame_budget(s, r, m))
                    store.add(key, pt, tag=cname, rx=rx)
