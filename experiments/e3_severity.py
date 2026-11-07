"""E3 -- BLER vs channel severity.

Channel A (mean burst 10, eps_G = 0.005, eps_B = 0.5) with the fraction of
time in the Bad state, Pr(Bad), swept over PI_B_GRID, for a few
representative codes and all MAIN_SCHEMES.
Results are appended to results/e3_severity.json (resumable).
"""

from common import MAIN_SCHEMES, ResultStore, frame_budget, log, severity_family, stable_seed
from rmfsc.montecarlo import MCRunner

PI_B_GRID = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
# RM(3,8) omitted to save ~3.5 h of compute (it is covered on channels A and B by
# E2); add (3, 8) back and re-run -- the store is resumable.
CODES = [(2, 7), (3, 7), (2, 8)]

if __name__ == "__main__":
    store = ResultStore("e3_severity")
    with MCRunner() as mc:
        for (r, m) in CODES:
            for pb in PI_B_GRID:
                chan = severity_family(pb)
                for s in MAIN_SCHEMES:
                    key = store.key("sev", s.name, r, m, chan)
                    if store.has(key):
                        continue
                    log(f"pi_b={pb:.2f}  RM({r},{m})  {s.name}")
                    pt = mc.run_point(s, r, m, chan, seed=stable_seed(key), verbose=True,
                                      **frame_budget(s, r, m))
                    store.add(key, pt, tag="sev", pi_b=pb)
