"""E4 -- ablations on channel A for RM(2,7) and RM(3,7).

Groups (the ``tag`` field of each stored point):
  scramble    PKCR block size b in {1,2,4,8} x scrambling in {none, beta,
              affine}; natural order, joint RPA decoding.
  subcode     PKCR (b = 4) with separate decoding of the 2**g punctured
              sub-codes RM(r, m-g), g in {0,1,2,3} (the decoder of the
              theorem), with and without affine scrambling.
  interleave  interleaver in {none, block (b=4), random} for the memoryless,
              PKCR (affine, b=4; block/none only), genie and turbo receivers.
  turbo       turbo-equalization design: SISO type / list size, number of
              iterations, extrinsic scaling, candidate selection on/off.
Results are appended to results/e4_ablations.json (resumable).
"""

from common import CH_A, ResultStore, frame_budget, log, stable_seed
from rmfsc.montecarlo import MCRunner
from rmfsc.receivers import Scheme

CODES = [(2, 7), (3, 7)]


def groups():
    g = {"scramble": [], "subcode": [], "interleave": [], "turbo": []}
    for b in (1, 2, 4, 8):
        for mode in ("none", "beta", "affine"):
            g["scramble"].append(Scheme(f"PKCR b={b} {mode}", "pkcr", b=b, scramble=mode))
    for mode in ("affine", "none"):
        for gg in (0, 1, 2, 3):
            g["subcode"].append(Scheme(f"PKCR b=4 {mode} g={gg}", "pkcr", b=4, g=gg, scramble=mode))
    for il in ("none", "block", "random"):
        bb = 4 if il == "block" else 1
        g["interleave"].append(Scheme(f"Memoryless RPA [{il}]", "memoryless", interleaver=il, b=bb))
        g["interleave"].append(Scheme(f"Genie CSI [{il}]", "genie", interleaver=il, b=bb))
        g["interleave"].append(Scheme(f"Turbo-EQ [{il}]", "turbo", interleaver=il, b=bb,
                                      siso_list_t=2))
        if il != "random":
            g["interleave"].append(Scheme(f"PKCR b=4 affine [{il}]", "pkcr", interleaver=il,
                                          b=4, scramble="affine"))
            g["interleave"].append(Scheme(f"PKCR b=4 none [{il}]", "pkcr", interleaver=il,
                                          b=4, scramble="none"))
    T = dict(kind="turbo", interleaver="random")
    g["turbo"] += [
        Scheme("SISO agg a=0.5", siso="agg", alpha=0.5, **T),
        Scheme("SISO agg a=1.0", siso="agg", alpha=1.0, **T),
        Scheme("SISO list2", siso="list", siso_list_t=1, **T),
        Scheme("SISO list4", siso="list", siso_list_t=2, **T),
        Scheme("SISO list8", siso="list", siso_list_t=3, **T),
        Scheme("SISO list4 a=0.5", siso="list", siso_list_t=2, alpha=0.5, **T),
        Scheme("SISO list4 no-select", siso="list", siso_list_t=2, extra={"select": False}, **T),
        Scheme("SISO list4 1 iter", siso="list", siso_list_t=2, turbo_iters=1, **T),
        Scheme("SISO list4 2 iter", siso="list", siso_list_t=2, turbo_iters=2, **T),
        Scheme("SISO list4 8 iter", siso="list", siso_list_t=2, turbo_iters=8, **T),
    ]
    return g


if __name__ == "__main__":
    store = ResultStore("e4_ablations")
    with MCRunner() as mc:
        for tag, schemes in groups().items():
            for (r, m) in CODES:
                for s in schemes:
                    key = store.key(tag, s.name, r, m, CH_A)
                    if store.has(key):
                        continue
                    log(f"[{tag}] RM({r},{m})  {s.name}")
                    pt = mc.run_point(s, r, m, CH_A, seed=stable_seed(key), verbose=True,
                                      **frame_budget(s, r, m))
                    store.add(key, pt, tag=tag)
