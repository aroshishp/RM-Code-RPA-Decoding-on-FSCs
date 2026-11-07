#!/usr/bin/env bash
# Extension 1: reproduce every result.  All experiments are resumable.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
mkdir -p ../results/scratch
$PY x1_channels.py     | tee ../results/scratch/x1.log
$PY x2_bler.py         | tee ../results/scratch/x2.log
$PY x3_families.py     | tee ../results/scratch/x3.log
$PY x4_countmodel.py   | tee ../results/scratch/x4.log
$PY ../scripts/plot_ext1.py
