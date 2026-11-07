"""E1 -- information-rate landscape of the Gilbert--Elliott channels used.

For channels A and B and for the severity family (channel A with varying
Pr(Bad)), computes
  C_iid  (memoryless, = 1 - h(eps_bar)),
  C_b    (Pfister et al. stationary block-channel rate, b = 1..16),
  C_sym  (symmetric capacity, Monte Carlo forward recursion),
  C_csi  (state known at the receiver).
Writes results/e1_rates.json.
"""

import json

import numpy as np

from common import CHANNELS, RESULTS, log, severity_family
from rmfsc.capacity import rate_landscape
from rmfsc.montecarlo import channel_from_spec

PI_B_GRID = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
BS = (1, 2, 4, 8, 12, 16)


def landscape(spec, seed):
    ch = channel_from_spec(spec)
    out = rate_landscape(ch, bs=BS, n=2_000_000, reps=12, rng=np.random.default_rng(seed))
    out.update(spec=spec, summary=ch.summary())
    return out


if __name__ == "__main__":
    res = {"channels": {}, "severity": []}
    for i, (name, spec) in enumerate(CHANNELS.items()):
        res["channels"][name] = landscape(spec, seed=i)
        r = res["channels"][name]
        log(f"channel {name}: eps_bar={r['summary']['eps_bar']:.4f} C_iid={r['C_iid']:.4f} "
            f"C_4={r['C_b'][4]:.4f} C_16={r['C_b'][16]:.4f} C_sym={r['C_sym']:.4f}"
            f"+-{r['C_sym_se']:.4f} C_csi={r['C_csi']:.4f}")
    for j, pb in enumerate(PI_B_GRID):
        r = landscape(severity_family(pb), seed=100 + j)
        res["severity"].append({"pi_b": pb, **r})
        log(f"pi_b={pb:.2f}: C_iid={r['C_iid']:.4f} C_sym={r['C_sym']:.4f} C_csi={r['C_csi']:.4f}")
    (RESULTS / "e1_rates.json").write_text(json.dumps(res, indent=1))
