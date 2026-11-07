"""Extension 1, experiment X1 -- channel catalogue: rates, memory and PKCR depth.

For the Gilbert--Elliott channels of part (ii), the Wang--Moayeri Rayleigh
FSMC family (K = 2..16 states) and the partial-response ISI family (2..16
states), computes
  C_iid, C_b (b = 1..16), C_sym, C_CSI (fading only),
  C_bcjr  -- bitwise rate of uniform-prior BCJR LLRs (separate detection),
  C_genie -- bitwise rate when all other inputs are known (ISI only),
  D       -- error-count dispersion index (fading only),
  the mixing profile of Phi-bar, and the smallest PKCR interleaving depth g
  that keeps one interleave within TV 1e-2 of memoryless (b = 4 and 8,
  m = 6..20), hence the sub-code length 2**(m-g) the theorem's decoder needs.
Writes results/x1_channels.json.
"""

import json

import numpy as np

from common import CH_B, RESULTS, log
from ext1_common import CH_A, fsmc, pr
from rmfsc.analysis import dispersion_index, mixing_tv, pkcr_depth
from rmfsc.bcjr import bcjr_extrinsic
from rmfsc.capacity import block_rate, csi_rate, iid_rate, sym_capacity
from rmfsc.montecarlo import channel_from_spec

BS = (1, 2, 4, 8, 12, 16)
MS = list(range(6, 21))
GAPS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]


def catalogue() -> dict:
    cat = {"A": CH_A, "B": CH_B}
    for K in (2, 3, 4, 6, 8, 12, 16):
        cat[f"F{K}"] = fsmc(K, 0.01)
    for K, fd in ((2, 0.005), (4, 0.005), (8, 0.02), (16, 0.02)):
        cat[f"F{K}@{fd}"] = fsmc(K, fd)
    for t in ("dicode", "PR4", "EPR4", "E2PR4"):
        cat[t] = pr(t)
    return cat


def bitwise_rate(L: np.ndarray, x: np.ndarray) -> float:
    """1 - E log2(1 + exp(-(1-2x) L)) for consistent LLRs L."""
    s = (1.0 - 2.0 * x) * L
    return float(1.0 - np.mean(np.logaddexp(0.0, -s)) / np.log(2.0))


def analyse(name: str, spec: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ch = channel_from_spec(spec)
    csym, se = sym_capacity(ch, n=1_000_000, reps=8, rng=rng)
    out = {"spec": spec, "summary": ch.summary(), "K": ch.K, "C_iid": iid_rate(ch),
           "C_sym": csym, "C_sym_se": se,
           "C_b": {int(b): block_rate(ch, int(b), rng=rng) for b in BS}}
    x = rng.integers(0, 2, size=(4, 50_000), dtype=np.uint8)
    y, _ = ch.simulate(x, rng)
    out["C_bcjr"] = bitwise_rate(bcjr_extrinsic(ch, y), x)
    if ch.is_fading:
        out["C_csi"] = csi_rate(ch)
        out["D"] = dispersion_index(ch)
    else:
        out["C_genie"] = bitwise_rate(bcjr_extrinsic(ch, y, 40.0 * (1.0 - 2.0 * x)), x)
    out["mixing_rate"] = ch.mixing_rate
    out["mixing_tv"] = dict(zip(map(str, GAPS), mixing_tv(ch, GAPS).tolist()))
    out["pkcr_depth"] = {str(b): {str(m): pkcr_depth(ch, b, m, 1e-2) for m in MS} for b in (4, 8)}
    log(f"{name:10s} K={ch.K:2d} C_iid={out['C_iid']:.3f} C_4={out['C_b'][4]:.3f} "
        f"C_16={out['C_b'][16]:.3f} C_sym={csym:.3f}±{se:.3f} C_bcjr={out['C_bcjr']:.3f} "
        + (f"C_csi={out['C_csi']:.3f} D={out['D']:.1f}" if ch.is_fading else
           f"C_genie={out['C_genie']:.3f}")
        + f"  g(m=10,b=4)={out['pkcr_depth']['4']['10']}")
    return out


if __name__ == "__main__":
    res = {name: analyse(name, spec, seed=i) for i, (name, spec) in enumerate(catalogue().items())}
    (RESULTS / "x1_channels.json").write_text(json.dumps(res, indent=1))
