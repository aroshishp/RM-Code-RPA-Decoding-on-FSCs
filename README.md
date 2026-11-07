# RPA Decoding of Reed–Muller Codes on Finite-State Channels

Work in progress. Recursive projection–aggregation (RPA) decoding of Reed–Muller codes on
channels with memory (Gilbert–Elliott), combining the block-scrambling / implicit-interleaving
construction of Pfister, Kashyap, Chamberland & Reeves (2026) with the RPA decoder of
Ye & Abbe (2020), benchmarked against BCJR-based turbo equalization.

## Setup

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/pip install -e .
./.venv/bin/python -m pytest
```
