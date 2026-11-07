"""Extension 1, experiment X3 -- growing the state space.

(a) Fading family: Wang--Moayeri Rayleigh FSMCs with K = 2..16 states at a
    fixed Doppler (fd*T = 0.01), plus four controls at other Doppler values
    that pair up channels with *equal mixing rate but different K*
    (K=2@0.005 ~ K=4@0.01 ~ K=8@0.02 and K=4@0.005 ~ K=8@0.01 ~ K=16@0.02).
    Codes RM(3,7) and RM(4,8); receivers: interleaver + RPA, turbo, genie
    state, PKCR (b=4), plus the shared memoryless reference BSC(0.05).
(b) ISI family: dicode, PR4, EPR4, E2PR4 (2, 4, 8, 16 states) at 2 dB.
    Codes RM(2,7) and RM(3,7); receivers: interleaver + RPA, interleaver +
    BCJR + RPA, turbo, genie (other inputs known), PKCR b=4 with and without
    affine scrambling.
(c) PKCR ablation on EPR4: b in {2, 4, 8} x scrambling in {none, affine}.
Results are appended to results/x3_families.json (resumable).
"""

from dataclasses import replace

from ext1_common import ResultStore, fsmc, frame_budget, log, memoryless_ref, pr, scheme, stable_seed
from rmfsc.montecarlo import MCRunner

FADING = {"F2": fsmc(2), "F3": fsmc(3), "F4": fsmc(4), "F6": fsmc(6), "F8": fsmc(8),
          "F12": fsmc(12), "F16": fsmc(16), "F2@0.005": fsmc(2, 0.005),
          "F4@0.005": fsmc(4, 0.005), "F8@0.02": fsmc(8, 0.02), "F16@0.02": fsmc(16, 0.02)}
ISI = {t: pr(t) for t in ("dicode", "PR4", "EPR4", "E2PR4")}


def jobs():
    for (r, m) in [(3, 7), (4, 8)]:
        yield "fading", "BSC(0.05)", memoryless_ref(fsmc(2)), "ref", scheme("ref", r), r, m
        for cname, chan in FADING.items():
            for rx in ("int", "turbo", "genie", "pkcr"):
                yield "fading", cname, chan, rx, scheme(rx, r), r, m
    for (r, m) in [(2, 7), (3, 7)]:
        for cname, chan in ISI.items():
            for rx in ("int", "bcjr", "turbo", "genie_x", "pkcr"):
                yield "isi", cname, chan, rx, scheme(rx, r), r, m
            s = scheme("pkcr", r, scramble="none")
            yield "isi", cname, chan, "pkcr_none", replace(s, name="PKCR blocks (b=4), no scrambling + RPA"), r, m
    for (r, m) in [(2, 7), (3, 7)]:
        for b in (2, 4, 8):
            for scr in ("none", "affine"):
                s = replace(scheme("pkcr", r, b=b, scramble=scr), name=f"PKCR b={b} {scr}")
                yield "pkcr_ablation", "EPR4", ISI["EPR4"], f"pkcr_b{b}_{scr}", s, r, m


if __name__ == "__main__":
    store = ResultStore("x3_families")
    with MCRunner() as mc:
        for group, cname, chan, rx, s, r, m in jobs():
            key = store.key(f"{group}:{cname}", s.name, r, m, chan)
            if store.has(key):
                continue
            log(f"[{group}] {cname:9s} RM({r},{m})  {s.name}")
            pt = mc.run_point(s, r, m, chan, seed=stable_seed(key), verbose=True,
                              **frame_budget(s, r, m))
            store.add(key, pt, tag=group, chan_name=cname, rx=rx)
