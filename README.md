# RPA Decoding of Reed–Muller Codes on Finite-State Channels

This repository implements and benchmarks **recursive projection–aggregation (RPA)
decoding of Reed–Muller (RM) codes on channels with memory**. It combines two
lines of work:

* **[PKCR]** Pfister, Kashyap, Chamberland and Reeves prove that RM codes achieve
  the symmetric capacity of finite-state channels (FSCs). Their transmitter
  sends the codeword in natural coordinate order, cut into blocks of `b`
  bits, and scrambles each block with a random affine map that the receiver
  knows.
* **[YA]** Ye and Abbe's RPA decoder runs close to maximum likelihood (ML)
  for RM codes on memoryless channels.

We transmit RM codes over two-state **Gilbert–Elliott** burst-noise channels.
We decode them with the PKCR transmitter and RPA, with simpler RPA variants,
and with a **BCJR/turbo-equalization baseline** that tracks the channel state.
The comparison is block error rate (BLER) against code rate, alongside the
channel's information rates. [Extension 1](#extension-1-more-states-longer-codes)
repeats the study on fading and intersymbol-interference channels with up to
16 states, and on codes up to n = 2048.

Everything is written from scratch in Python (NumPy + Numba): RM codes, RPA and
Simplified RPA, Chase-list and automorphism-ensemble decoding, an exact ML
decoder for small codes, a general FSC simulator, BCJR, the PKCR scrambling
front end, the turbo equalizer, information-rate estimators, an exact
error-count model, and a parallel Monte Carlo harness. The 108 unit tests
check the decoders and channel algorithms against brute force.

> **Scope.** This covers part (ii) of a course project on extending RPA
> decoding to finite-state channels, which is the implementation and the
> experiments. It also covers extension 1: channels with three or more states,
> and longer codes ([`docs/extension1.md`](docs/extension1.md)).

---

## Contents

- [Main result](#main-result)
- [Key findings](#key-findings)
- [Extension 1: more states, longer codes](#extension-1-more-states-longer-codes)
- [What is implemented](#what-is-implemented)
- [Experiments and figures](#experiments-and-figures)
- [Setup and reproduction](#setup-and-reproduction)
- [Repository layout](#repository-layout)
- [Deviations from the papers](#deviations-from-the-papers)
- [References](#references)

---

## Main result

![BLER vs rate on channel A](results/figures/bler_vs_rate_A.png)

**Channel A** is a Gilbert–Elliott channel: Pr(Bad) = 0.10, mean burst length
10, ε_G = 0.005 and ε_B = 0.5. Its average crossover probability is ε̄ = 0.0545.
Its rates are:

| | rate (bits/use) |
|---|---|
| C_iid (bitwise memoryless decoding) | 0.695 |
| C_4 (PKCR block channel, b = 4) | 0.748 |
| C_sym (symmetric capacity) | 0.788 |
| C_CSI (state known at the receiver) | 0.859 |

Each point is one RM(r, m) code. It ran until 100 block errors or a frame cap
of 2·10^4 (10^4 for turbo on RM(3,8) and RM(4,8)). Error bars are 95% Clopper–Pearson
intervals. A hollow marker means no errors were seen and sits at the 95%
upper bound.

Selected BLERs, channel A (full tables for both channels in
[`results/summary.md`](results/summary.md)):

| Receiver | RM(2,7), R = 0.23 | RM(3,7), R = 0.50 | RM(3,8), R = 0.36 | RM(4,8), R = 0.64 |
|---|---|---|---|---|
| PKCR scrambling (b = 4) + RPA | 6.7e-2 | 0.36 | 0.20 | 0.67 |
| Naive RPA (natural order) | 4.6e-2 | 0.25 | 0.11 | 0.53 |
| Random interleaver + RPA | 1.0e-2 | 0.15 | 1.7e-2 | 0.39 |
| Random interleaver + RPA, Chase list of 4 | 9.1e-3 | 0.16 | 1.8e-2 | 0.40 |
| **Turbo equalization + interleaver (baseline)** | **5.2e-3** | **0.097** | **8.4e-3** | **0.29** |
| Genie state + interleaver + RPA | 1.5e-4 | 9.2e-3 | 5.0e-5 | 5.6e-2 |
| *RPA on a memoryless BSC(ε̄) (reference)* | *< 1.8e-4* | *1.5e-2* | *< 1.8e-4* | *0.40* |

The ordering is the same on channel B (bursts twice as long), at all three
lengths n = 64, 128 and 256, and at every severity Pr(Bad) from 0.02 to 0.20.
The exceptions are codes above capacity, where every receiver fails and the
curves merge.

## Key findings

1. **The BCJR/turbo-equalization baseline is the best practical receiver.**
   It has the lowest BLER of all receivers without state knowledge at every
   point where the differences are statistically resolved. The one exception
   is RM(4,6) on channel B (R = 0.89, above capacity), where all receivers
   are at about 0.32.
   * At rates well below capacity, its BLER is typically 1.5–3× lower than
     RPA after a random interleaver.
   * On channel A at n = 256 it is the only such receiver to reach
     BLER ≤ 10^-2 at R = 0.36.
   * The gain over interleaved RPA is largest on mild channels. For RM(2,7)
     it is 4.5× at Pr(Bad) = 0.02 and 2× at 0.20.

2. **The PKCR pipeline as specified is the worst receiver.** It is never
   better than plain RPA without scrambling, and usually worse. Two
   structural effects cause this, and the ablations isolate both:
   * **Affine scrambling weakens the per-bit LLRs that RPA consumes.** After
     descrambling, each code bit's noise is a parity of several noise bits
     from the same burst. A block-MAP decoder would lose nothing (the
     scrambler is a known bijection), but a bitwise decoder does.
     Translation-only scrambling (A = I) is harmless. Full affine scrambling
     gets worse as b grows: RM(2,7) goes from 4.3e-2 at b = 1 to 1.4e-1 at
     b = 8.
   * **Natural order is a bad layout for bursts.** A burst covers consecutive
     indices, which form an aligned subcube. Subcubes are exactly the
     supports of minimum-weight RM codewords. RPA is equivariant under affine
     automorphisms, so no affine re-indexing helps; a pseudo-random
     interleaver does.

   The scrambler is a symmetrization device in PKCR's capacity proof. At
   these lengths, and with a bitwise decoder, it is a cost rather than a gain.

3. **Natural order is a bad layout even for an ML decoder.** We
   lower-bound true-channel ML with Ye and Abbe's method, using the exact FSC
   likelihood. For many codes, ML with natural-order transmission is already
   worse than turbo equalization with an interleaver:

   | Code, channel | ML, natural order | Turbo + interleaver |
   |---|---|---|
   | RM(2,7), A | ≥ 1.5e-2 | 5.2e-3 |
   | RM(3,8), A | ≥ 3.1e-2 | 8.4e-3 |
   | RM(3,7), A | ≥ 0.10 | 0.097 |

   The same holds for RM(2,7), RM(2,8) and RM(3,8) on channel B, and for
   RM(2,7) at every severity in E3. Naive and PKCR receivers therefore lose
   mainly through the transmission order, not through RPA.

4. **The decoder in PKCR's theorem, which decodes each interleave
   separately, is far worse than joint decoding at finite length.** For
   RM(2,7) with b = 4, the BLER is 6.8e-2 with joint decoding (g = 0). It is
   0.19 at g = 1, 0.45 at g = 2 and 0.79 at g = 3.

5. **Interleaving does not turn a bursty channel into a BSC(ε̄).** Below
   capacity, interleaved RPA is far worse than RPA on a true BSC with the same
   ε̄: 1.7e-2 against < 1.8e-4 for RM(3,8). A 256-bit codeword sees only two
   or three bursts, so the number of errors per frame is overdispersed. Above
   C_iid the same overdispersion helps. Errors bunch into fewer frames, and
   RM(4,7) at R = 0.77 has BLER 0.56 on channel A against 0.85 on the BSC.

6. **There is large headroom for decoders that use the memory.**
   * A genie that knows the state beats turbo equalization by 35× on RM(2,7)
     and 170× on RM(3,8), on channel A.
   * The true-channel ML lower bound for the interleaved system is also far
     below turbo's BLER: 2.6e-4 against 5.2e-3 for RM(2,7), and 1.4e-2
     against 9.7e-2 for RM(3,7). That gap leaves room for a better decoder,
     though a lower bound alone cannot say how much of the room is
     achievable.

7. **Ye and Abbe's Chase list barely helps on Gilbert–Elliott channels
   without state information.** The gain is within the error bars. With
   uniform priors every bit's channel LLR has the same magnitude
   ±log((1−ε̄)/ε̄), so there are no "least reliable" positions to flip. On
   AWGN the same list works as intended: RPA with a Chase list of 8 matches
   exact ML on RM(2,6).

8. **RPA itself is validated as near-ML on memoryless channels.**
   * On BPSK/AWGN, plain RPA for RM(2,6) has at most 1.3× the BLER of exact
     ML (computed by coset enumeration), about 0.15 dB.
   * On the BSC, nearly every RPA error is a frame where ML also fails or
     faces an exact likelihood tie. The share is 94–100% at n = 128 and
     75–100% at n = 256, over the whole tested range.

The information rates themselves (E1) show that PKCR's block channel
recovers the memory gain only slowly as b grows. With b = 4, C_4 recovers 57%
of C_sym − C_iid; b = 16 recovers 89%. Exploiting this needs symbol-level
(block-MAP) decoding, which RPA does not do.

## Extension 1: more states, longer codes

The first extension asks whether the trick of turning channel memory into an
effectively memoryless channel keeps working as the state space and the block
length grow. It adds:

* **two families of finite-state channels with 2–16 states.** One is
  Rayleigh-fading Markov channels, where the state ignores the input. The
  other is partial-response ISI channels (dicode, PR4, EPR4, E²PR4), where the
  state is the last inputs.
* **codes up to n = 2048**, decoded by RPA for order r ≤ 3 and by Simplified
  RPA with a 4-member automorphism ensemble for r ≥ 4.
* **two analytic tools.** One gives the interleaving depth the PKCR
  construction needs. The other is an exact model of the error count that a
  memoryless decoder sees after interleaving.

The full write-up is [`docs/extension1.md`](docs/extension1.md), and every
table is in [`results/ext1_summary.md`](results/ext1_summary.md).

![Effective length](results/figures/ext1_effective_length.png)

**Findings**

1. **On fading channels, interleaving makes each symbol memoryless, but not
   the frame.**
   * After interleaving, the error pattern is uniformly random given its
     weight W. The weight itself keeps the memory:
     Var(W) ≈ D·nε̄(1 − ε̄), where the dispersion index D is computed from
     the state chain.
   * The model BLER = Σ_w Pr(W = w)·f(w) uses the exact law of W and f(w),
     the decoder's failure rate on random weight-w patterns. It falls
     inside the 95% interval at all 58 simulated points with a block error,
     and within ±12% at the 53 points with at least 10.
2. **So the interleaved channel behaves like the memoryless one at length
   n/D.**
   * For an ideal rate-½ threshold decoder, the curves collapse when
     plotted against n/D (figure above).
   * A Rayleigh channel with 8 states (D = 16.3) at n = 2048 has the BLER
     of the memoryless BSC at n = 128.
   * The trick works in the limit of long codes, but costs a factor D in
     length.
3. **Growing the state space at fixed fading physics grows D, roughly as
   2K, and the BLER with it.**
   * For RM(3,7) after interleaving, BLER is 5.8e-2 at K = 2, 0.13 at
     K = 4 and 0.19 at K = 16. On the memoryless BSC(0.05) it is 7.8e-3.
   * Channels with the same D have the same BLER, whatever their K or
     mixing rate.
   * Turbo equalization helps at most 1.4×. Once a frame is shorter than
     the mixing time, even a genie that knows the state helps little.
4. **On ISI channels the trick needs an equalizer, and its loss grows with
   the memory.**
   * Interleaving alone fails: C_iid falls from 0.355 for dicode to 0.059
     for E²PR4.
   * Interleaving plus one BCJR pass works below C_BCJR. That rate falls
     from 0.74 to 0.58 as the number of states grows from 2 to 16, and
     RM(3,7) goes from 9.8e-3 to 0.27.
   * Turbo equalization gains 1.6–3.6×, while the matched-filter genie
     stays error-free.
5. **PKCR's construction does not reach practical lengths.**
   * On the fading channels, the interleaving depth it needs leaves
     sub-codes of 4–16 bits at n = 1024.
   * With joint decoding it is the worst receiver on every channel and at
     every length.
   * On ISI channels its scrambling hurts. Without scrambling, blocks
     longer than the channel memory help: RM(2,7) on EPR4 goes from 0.93 at
     b = 2 to 3.8e-2 at b = 8. One BCJR pass is still far better
     (< 1.8e-4).
6. **From n = 1024 the decoder, not the channel, limits the simulations.**
   * RPA (r ≤ 3) fails within 3% of the BSC capacity crossover up to
     n = 512.
   * The order-4/5 decoder falls to half of the crossover at n = 2048,
     where the ML lower bound is zero at every point.
   * Conclusions for long codes therefore come from the count model, which
     separates the channel from the decoder.

![Growing the state space of a fading channel](results/figures/ext1_state_space_fading.png)

![Error-count model](results/figures/ext1_countmodel.png)

## What is implemented

```mermaid
flowchart LR
    M[message] --> E[RM r,m encoder]
    E --> T{transmitter}
    T -->|natural order| CH
    T -->|PKCR: b-bit blocks,<br/>random affine A x + β| CH
    T -->|pseudo-random interleaver| CH
    CH[Gilbert–Elliott / general FSC] --> F{front end}
    F -->|memoryless BSC ε̄ LLRs| D[RPA / Simplified RPA<br/>± Chase list]
    F -->|PKCR block channel W̄^b,<br/>symbol-level descramble| D
    F -->|genie: true state| D
    F -->|BCJR ⇄ SISO list-RPA| TE[turbo equalizer]
```

| Module | Contents |
|---|---|
| `rm.py` | RM(r, m) generator and parity-check matrices, encoding, Reed majority-logic decoding, PKCR `(u, z, w)` interleave positions, random affine automorphisms |
| `fht.py` | fast Hadamard transform and the exact ML decoder for RM(1, m) |
| `rpa.py` | soft RPA ([YA] Alg. 3/4/9) and Simplified RPA ([YA] Sec. V) for r ≥ 4, Numba kernels |
| `decoders.py` | `RPADecoder`: automatic variant choice, Chase list ([YA] Alg. 5), automorphism-ensemble decoding [GEECB], soft-in/soft-out (SISO) outputs for turbo |
| `ml.py` | exact ML by coset enumeration (Gray code + FHT), for validation |
| `channels.py` | general FSC tensor `P[s, x, y, s']`, simulation, stationary law; Gilbert–Elliott presets; Rayleigh-fading FSMCs [WM]; quantized partial-response ISI channels; memoryless equivalents |
| `bcjr.py` | forward–backward with priors (extrinsic LLRs), exact sequence log-likelihood |
| `scrambling.py`, `frontends.py` | random GL(b, 2) affine block scrambling; exact block-channel front end |
| `receivers.py` | the receivers compared, turbo equalization, genies (true state; other inputs known), per-frame simulation |
| `capacity.py` | C_iid, C_b (exact), C_sym (Monte Carlo forward recursion), C_CSI |
| `analysis.py` | mixing and PKCR-depth bounds, exact error-count law Pr(W = w), dispersion index D, f(w) estimation, count-model BLER |
| `montecarlo.py` | parallel, resumable Monte Carlo with Clopper–Pearson intervals |

**The turbo-equalization baseline.**
* A BCJR detector runs over the channel-state trellis in transmission order.
  It exchanges extrinsic LLRs, through the interleaver, with a soft-output
  Chase-list RPA decoder, using Pyndiah max-log soft outputs from a list of 4.
* It runs up to 4 iterations and stops early once the output is a stable
  codeword.
* The final output is the candidate with the highest exact true-channel
  likelihood among all iterations. Without this, iterations oscillate on
  short codes; [`docs/method.md`](docs/method.md) has the measurements.

## Experiments and figures

All experiments are in [`experiments/`](experiments/). Figures are in
[`results/figures/`](results/figures/), raw data in `results/*.json`, and
every number shown in a table is in [`results/summary.md`](results/summary.md).

### E0 – Validating RPA on memoryless channels

![Validation](results/figures/validation.png)

**AWGN.** On RM(2,6), plain RPA has at most 1.3× the BLER of exact ML, about
0.15 dB. RPA with a Chase list of 8 matches exact ML: 394 against 397 errors
at 1 dB, and identical counts at 2–4 dB. Its curve lies under the ML curve.

**BSC.** The dotted lines are the ML lower bound, with likelihood ties
counted ½ ([`docs/method.md`](docs/method.md)). In 94–100% (n = 128) and
75–100% (n = 256) of RPA's block errors, the decoded codeword is at least as
likely as the transmitted one, so ML fails or ties on that frame too. Most of
these are exact ties, because BSC likelihoods depend only on Hamming
distance.

### E1 – Information rates

![Rates vs severity](results/figures/rates_vs_severity.png)

| Channel | ε̄ | C_iid | C_2 | C_4 | C_8 | C_16 | C_sym | C_CSI |
|---|---|---|---|---|---|---|---|---|
| A: Pr(Bad) 0.1, burst 10, ε_G 0.005 | 0.0545 | 0.695 | 0.720 | 0.748 | 0.767 | 0.777 | 0.788 | 0.859 |
| B: Pr(Bad) 0.1, burst 20, ε_G 0.002 | 0.0518 | 0.706 | 0.736 | 0.773 | 0.802 | 0.817 | 0.833 | 0.881 |

C_b is exact. C_sym is estimated by Monte Carlo over 2·10^6 channel uses ×
12 runs (standard error 5·10^-4). The two channels were picked from a survey
of candidates to make the memory gain C_sym − C_iid large.

### E2 – BLER vs rate on channels A and B

Ten codes from RM(1,7) to RM(4,8), seven receivers, and both channels. Channel
A is shown in [Main result](#main-result); channel B:

![BLER vs rate on channel B](results/figures/bler_vs_rate_B.png)

### E3 – BLER vs channel severity

Channel A with Pr(Bad) swept from 0.02 to 0.20, for RM(2,7), RM(3,7) and RM(2,8).

![BLER vs severity](results/figures/bler_vs_severity.png)

### E4 – Ablations (channel A, RM(2,7) and RM(3,7))

| | |
|---|---|
| ![Scrambling](results/figures/ablation_scrambling.png) | ![Per-interleave decoding](results/figures/ablation_subcode.png) |
| **Scrambling.** Translation-only scrambling is harmless; affine scrambling gets worse with b. | **Per-interleave decoding** (the decoder in PKCR's theorem) against joint decoding. |
| ![Interleaver](results/figures/ablation_interleaver.png) | ![Turbo design](results/figures/ablation_turbo.png) |
| **Interleaver type.** For the memoryless, genie and turbo receivers, random beats block, which beats none. PKCR can only use the block interleaver and gains little from it. | **Turbo design.** A list SISO beats an aggregation SISO. Iterations help: RM(2,7) goes from 8.1e-3 after 1 iteration to 3.8e-3 after 8. List size matters little. |

## Setup and reproduction

Requires Python ≥ 3.11.

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/pip install -e ".[dev]"
./.venv/bin/python -m pytest            # 108 tests, about 1 minute
```

The results were produced with Python 3.15, NumPy 2.5, Numba 0.68, SciPy 1.18
and Matplotlib 3.11.

**To reproduce every result and figure, run:**

```bash
./experiments/run_all.sh      # E1, E0, E2, E4, E3, then the plots
```

The full run takes roughly 3–4 hours on a 10-core Apple M5 laptop. Each experiment
uses all cores and stores results point by point in `results/*.json`. An
interrupted run resumes where it stopped, and deleting a point's entry
recomputes it. To regenerate only the figures and `results/summary.md`, run:

```bash
./.venv/bin/python scripts/plot_results.py
```

**Extension 1** has its own driver. It takes about 5.5 hours on the same
machine and resumes the same way:

```bash
./experiments/run_ext1.sh     # X1, X2, X3, X4, then the plots
./.venv/bin/python scripts/plot_ext1.py   # figures and results/ext1_summary.md only
```

**Minimal API example:**

```python
import numpy as np
from rmfsc import RMCode, RPADecoder
from rmfsc.channels import ge_from_stats
from rmfsc.receivers import Scheme, Receiver, run_frames

rng = np.random.default_rng(0)
code = RMCode(2, 7)

# RPA on its own: decode a batch of LLR vectors (BSC with p = 0.1)
_, c = code.random_codewords(100, rng)
y = c ^ (rng.random(c.shape) < 0.1)
L = np.log(9.0) * (1 - 2.0 * y)
c_hat = RPADecoder(code).decode(L)
print("block errors:", (c_hat != c).any(axis=1).sum())

# A full receiver on Gilbert-Elliott channel A
chan = ge_from_stats(pi_b=0.10, burst=10, eps_g=0.005, eps_b=0.5)
rx = Receiver(Scheme("turbo", "turbo", interleaver="random", siso_list_t=2), code, chan)
print(run_frames(rx, 200, rng))   # frames, errors, ML lower-bound counts, ...
```

## Repository layout

```
src/rmfsc/          library (see the module table above)
tests/              unit tests (pytest)
experiments/        E0–E4 scripts, shared settings (common.py), run_all.sh;
                    extension 1: X1–X4 scripts, ext1_common.py, run_ext1.sh
scripts/            plot_results.py: figures and results/summary.md
                    plot_ext1.py: extension figures and results/ext1_summary.md
results/            raw results (*.json), summary.md, ext1_summary.md, figures/
docs/method.md      implementation details, conventions, deviations, MC methodology
docs/extension1.md  extension 1: channels, analytic tools, decoders, results
```

## Deviations from the papers

The full list, with the reasons, is in [`docs/method.md`](docs/method.md).

* **Simplified RPA** (r ≥ 4): after each aggregation, the LLR vector is
  rescaled to the input's mean |L|. The three-way box-plus otherwise
  underflowed to zero for RM(5,8). The rescaling never changes a sign.
* **PKCR front end:** RPA needs bit LLRs. The exact symbol-level block
  posterior is therefore marginalised to bits, and this marginalisation is
  where scrambling costs performance (finding 2). PKCR's analysis assumes
  block-MAP decoding.
* **PKCR decoder:** joint RPA on the whole RM(r, m) is the default. The
  per-interleave decoder from the theorem (g > 0) is evaluated as an ablation.
* **ML lower bound:** Ye and Abbe's criterion, with the memoryless metric
  replaced by the exact FSC likelihood. Exact likelihood ties count ½. Ties
  are common on the BSC and absent on the Gilbert–Elliott channels.
* **Extension 1, order r ≥ 4:** Simplified RPA with an ensemble of 4 random
  affine automorphisms [GEECB] replaces full RPA, which is too slow from
  n = 512. It is far from ML from n = 1024 ([`docs/extension1.md`](docs/extension1.md) §7.7).

## References

* **[PKCR]** H. D. Pfister, N. Kashyap, J.-F. Chamberland, G. Reeves,
  "Reed–Muller Codes Achieve the Symmetric Capacity on Finite-State Channels,"
  arXiv:2604.15295, 2026.
* **[YA]** M. Ye, E. Abbe, "Recursive Projection-Aggregation Decoding of
  Reed–Muller Codes," *IEEE Trans. Inf. Theory*, 66(8):4948–4965, 2020.
* R. Pyndiah, "Near-optimum decoding of product codes: block turbo codes,"
  *IEEE Trans. Commun.*, 46(8):1003–1010, 1998.
* C. Douillard et al., "Iterative correction of intersymbol interference:
  turbo-equalization," *Eur. Trans. Telecommun.*, 6(5):507–511, 1995.
* M. Mushkin, I. Bar-David, "Capacity and coding for the Gilbert–Elliott
  channels," *IEEE Trans. Inf. Theory*, 35(6):1277–1290, 1989.
* **[GEECB]** M. Geiselhart, A. Elkelesh, M. Ebada, S. Cammerer, S. ten Brink,
  "Automorphism ensemble decoding of Reed–Muller codes," *IEEE Trans.
  Commun.*, 69(10):6424–6438, 2021.
* **[WM]** H. S. Wang, N. Moayeri, "Finite-state Markov channel — a useful
  model for radio communication channels," *IEEE Trans. Veh. Technol.*,
  44(1):163–171, 1995.
* Q. Zhang, S. A. Kassam, "Finite-state Markov model for Rayleigh fading
  channels," *IEEE Trans. Commun.*, 47(11):1688–1692, 1999.
