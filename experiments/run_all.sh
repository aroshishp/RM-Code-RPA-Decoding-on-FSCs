#!/usr/bin/env bash
# Reproduce every result and figure.  All experiments are resumable: re-running
# skips points already stored in results/*.json.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-./.venv/bin/python}
mkdir -p results/scratch
$PY experiments/e1_rates.py                 | tee results/scratch/e1.log
$PY experiments/e0_validation.py            | tee results/scratch/e0.log
$PY experiments/e2_bler_vs_rate.py A B      | tee results/scratch/e2.log
$PY experiments/e4_ablations.py             | tee results/scratch/e4.log
$PY experiments/e3_severity.py              | tee results/scratch/e3.log
$PY scripts/plot_results.py
