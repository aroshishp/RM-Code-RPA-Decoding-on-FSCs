# Extension 1: larger state spaces and longer codes

The question from the project brief: *does the scrambling/interleaving trick that
turns channel memory into an effectively memoryless channel keep working as the
state space and the block length grow, rather than only in the smallest
illustrative case?*

Part (ii) studied the 2-state Gilbert–Elliott (GE) channel at n ≤ 256. This
extension adds:

* **two families of finite-state channels with 2–16 states.** One is
  fading-type (the state ignores the input). The other is intersymbol
  interference (the state is the recent inputs). [PKCR] names both as the
  canonical FSC classes.
* **codes up to n = 1024**, and n = 2048 for a rate-½ family.
* **two analytic tools.** One measures how long a code the [PKCR]
  construction needs before its interleaves are memoryless. The other is an
  exact error-count model of what a memoryless decoder sees after a random
  interleaver.

Notation and conventions are as in [`method.md`](method.md).

---

## 1. Channels

### 1.1 Rayleigh-fading finite-state Markov channels (fading-type, K states)

`channels.fsmc_rayleigh(K, snr_db, fd_t)` is the Wang–Moayeri model of a
Rayleigh-fading BPSK link with hard decisions. (H. S. Wang, N. Moayeri, IEEE
Trans. Veh. Technol. 44(1), 1995; Q. Zhang, S. A. Kassam, IEEE Trans. Commun.
47(11), 1999.)

* The instantaneous SNR γ ~ Exp(γ̄) is cut into K equiprobable intervals
  [Γ_k, Γ_{k+1}), with `Γ_k = −γ̄ ln(1 − k/K)`.
* State k is a BSC with crossover
  `ε_k = E[Q(√(2γ)) | γ ∈ [Γ_k, Γ_{k+1})]`.
* Transitions go to neighbouring intervals only:
  `Pr(k → k±1) = N(Γ) T / π_k`, with level-crossing rate
  `N(Γ) T = √(2πΓ/γ̄) · f_D T · e^{−Γ/γ̄}`.
* These transitions satisfy detailed balance, so the stationary law is
  uniform. The tests check the average crossover against the closed-form
  Rayleigh BER `½(1 − √(γ̄/(1+γ̄)))`.

All members use γ̄ = 6.3 dB, so ε̄ = 0.050 for every K (channel A has 0.055).
Raising K at a fixed Doppler f_D T = 0.01 does two things. It refines the
quantisation of the same fading process, and it slows the chain's mixing:
the second eigenvalue goes from 0.958 at K = 2 to 0.994 at K = 16.

To separate the two effects, four controls at other Doppler values pair
channels of different K with the same mixing rate:

* K = 2 @ 0.005, K = 4 @ 0.01 and K = 8 @ 0.02 all have mixing ≈ 0.978–0.979;
* K = 4 @ 0.005, K = 8 @ 0.01 and K = 16 @ 0.02 all have mixing ≈ 0.989.

The main fading channel for the full sweeps is **F8**: K = 8, f_D T = 0.01.

### 1.2 Partial-response ISI channels (input-dependent states)

`channels.isi_awgn(h, snr_db, levels)` is a binary-input ISI channel:

* `y_i = Σ_j h_j (1 − 2x_{i−j}) + w_i`, with ‖h‖ = 1 and
  Es/N0 = 1/(2σ²).
* The output passes through a uniform 16-level quantiser on
  [−(‖h‖₁ + 2σ), ‖h‖₁ + 2σ], with unbounded outer cells. Quantising keeps
  the output alphabet finite, as [PKCR] assume.
* The state is the last L = len(h) − 1 inputs (2^L states) and evolves as a
  shift register.

The family is the magnetic-recording targets (1 − D)(1 + D)^k: dicode
(2 states), PR4 (4), EPR4 (8) and E²PR4 (16), all at Es/N0 = 2 dB. **EPR4**
is the main ISI channel. Its C_sym = 0.770 is close to the fading channels'
values.

### 1.3 The memoryless reference

`channels.memoryless_equivalent(fsc)` is the one-state channel W̄(y|x) with
the same per-use marginals: BSC(ε̄) for fading-type channels, and the
"ISI treated as noise" channel for partial response. RPA on this channel is
the target that the interleaving trick is supposed to reach.

## 2. Rates (experiment X1)

Besides C_iid, C_b, C_sym and C_CSI (defined in [`method.md`](method.md) §7),
two bitwise rates are estimated by Monte Carlo as
`1 − E log₂(1 + e^{−(1−2x)L})`, which is valid for exact LLRs:

* **C_BCJR:** with L the uniform-prior BCJR LLRs. This is the rate
  available to "equalise once, then decode as if memoryless".
* **C_genie (ISI only):** with L the LLRs given all other inputs. This is
  the matched-filter bound. (C_CSI is not an upper bound for ISI channels,
  because x_i also shows up in later outputs.)

## 3. Analytic tools (`src/rmfsc/analysis.py`)

### 3.1 How deep must the PKCR interleaving be?

With blocks of b bits and depth d = 2^g, consecutive blocks of one interleave
are b(d − 1) channel uses apart. The uses in between carry other interleaves'
bits, which are uniform. So the state entering a block is the previous one
pushed through Φ̄^{b(d−1)}. Replacing every block's entry state by π changes
the joint law of the interleave's outputs by at most

```
(N_I − 1) · max_s ‖Φ̄^{b(d−1)}(s, ·) − π‖_TV,     N_I = 2^{m−h−g} blocks per interleave.
```

This is [PKCR] Lemma 3 with the exact mixing term in place of
ρ^{b(d−1)}. Within that distance, any decoder of one interleave behaves as on
the memoryless block channel W̄^b, which is what the capacity proof needs.
`pkcr_depth` returns the smallest g that achieves TV ≤ 0.01. The sub-codes
that the theorem's decoder must then handle have length 2^{m−g}.

For an ISI channel, Φ̄^L is exactly stationary, so g = 1 suffices whenever
b ≥ L.

### 3.2 The error-count model (fading-type channels)

Take a channel with a BSC in every state and an input-independent state.

1. The error pattern e is independent of the codeword.
2. A memoryless receiver's LLRs are ±ℓ with ℓ = log((1−ε̄)/ε̄), so the
   decoder sees only the error pattern after de-interleaving.
3. If the interleaver is uniformly random, that pattern, given its weight W,
   is uniform over weight-W patterns.

Hence

```
BLER = Σ_w Pr(W = w) · f(w),
```

where:

* **f(w)** is the decoder's failure probability on a random weight-w
  pattern. It depends only on the code and decoder (and very weakly on ℓ).
* **Pr(W = w)** depends only on the channel. `error_count_pmf` computes it
  exactly by a forward recursion over (state, count).

The memoryless reference is the same sum with a binomial Pr(W = w). So the
memory enters only through the spread of W:

```
Var(W) ≈ n ε̄(1 − ε̄) D,     D = 1 + 2 (π∘ε)ᵀ (Z − I) ε / (ε̄(1 − ε̄)),
```

with Z = (I − Φ + 1πᵀ)⁻¹ the fundamental matrix of the state chain
(`dispersion_index`). D is the n → ∞ limit of Var(W)/(nε̄(1 − ε̄)), which is
reached once the frame spans many mixing times. To first order, the
interleaved channel behaves like the memoryless BSC(ε̄) at the shorter length
n/D.

The experiments use a *fixed* pseudo-random interleaver rather than a fresh
one per frame. Experiment X4 checks that the model still predicts the
simulated BLER.

**Estimating f(w).** X4 simulates each code with exactly w errors on a grid
of weights. `analysis.fw_curve` turns the counts into f(0), …, f(n):

* From the smallest weight with an observed failure upwards, it uses the
  empirical rates, interpolated linearly in logit scale.
* Below that weight the rate is unobserved. There, logit f falls linearly,
  with the slope of the first two failure points. The slope is made steeper
  where needed, so that the curve predicts at most half a failure at every
  grid point where none was seen.

The summary tables mark predictions that rest mainly on this extrapolated
tail.

**An idealised decoder.** Replacing f(w) by a step at w = n·h⁻¹(1 − R) gives
the BLER of a decoder that fails exactly when the error fraction exceeds the
BSC capacity crossover. With the exact Pr(W = w), this separates what the
channel does at long lengths from the limits of the decoders we can run
there (§7.5).

## 4. Decoders for longer codes

**Cost.** Plain RPA on RM(r, m) costs O(n^r log n), and Simplified RPA
(SRPA) uses only the C(m, 2) coordinate 2-D subspaces. Single-core decode
times on a BSC (Apple M5):

| Code | RPA | SRPA |
|---|---|---|
| RM(3,9) | 342 ms | 0.5 ms |
| RM(4,9) | — | 30 ms |
| RM(5,9) | — | 14 ms |
| RM(4,10) | — | 167 ms |
| RM(5,10) | — | 45 ms |
| RM(6,10) | — | 1160 ms |
| RM(5,11) | — | 181 ms |
| RM(4,11) | — | 1132 ms |

RM(3,10) needs about 3 s with RPA, so the order-3 codes stop at m = 9.

**Accuracy.** SRPA is far from ML at order 3, and from m = 8 also at order 4
and above. BLER on the BSC, with the ML lower bound (ties count ½) in
brackets:

| Code, p | RPA | SRPA |
|---|---|---|
| RM(3,7), 0.05 | 9.0e-3 (5.5e-3) | 3.4e-2 (4.5e-3) |
| RM(3,8), 0.10 | 4.0e-3 (2.5e-3) | 0.114 (0) |
| RM(4,7), 0.02 | 0.166 (0.088) | 0.166 (0.084) |
| RM(4,8), 0.04 | — | 0.109 (0.016) |
| RM(5,9), 0.02 | — | 0.142 (1.6e-3) |
| RM(5,10), 0.03 | — | 4.4e-2 (0) |

**Automorphism ensembles fix this.** RM codes are invariant under the affine
maps z ↦ Az + β of their coordinates. Decoding the input after M − 1 random
such maps, and keeping the most likely candidate (Geiselhart et al., IEEE
Trans. Commun. 2021), gives on the BSC:

| Code, p | M = 1 | M = 4 | M = 16 | ML lower bound |
|---|---|---|---|---|
| RM(4,8), 0.04 | 0.083 | 0.030 | 0.030 | 0.019 |
| RM(4,9), 0.06 | 0.013 | 0/300 | 0/300 | 0 |
| RM(5,9), 0.02 | 0.15 | 0.06 | 0.03 | 0.005 |

**Decoder policy for every extension-1 result:**

* **r ≤ 3:** RPA, as in part (ii).
* **r ≥ 4:** SRPA with an ensemble of M = 4 automorphisms, used by every
  receiver.
* **Turbo equalisation:** the soft-output list is a Chase list of 2 for
  r ≤ 3, and the 4 ensemble candidates for r ≥ 4. Part (ii) ablation E4
  showed a list of 2 is as good as 4.

Unlike a Chase list, an automorphism ensemble produces distinct candidates
even when every |L| is equal, which is the situation after a fading-type
channel.

## 5. Receivers

| Name | Transmitter | Receiver |
|---|---|---|
| Naive RPA | natural order | W̄ LLRs → RPA |
| PKCR scrambling (b=4) + RPA | natural order, b = 4 blocks, random affine scrambling | block front end → joint RPA |
| Random interleaver + RPA | fixed random interleaver | W̄ LLRs → RPA |
| Interleaver + BCJR + RPA (ISI only) | same | uniform-prior BCJR LLRs → RPA (one-shot equalisation) |
| Turbo-EQ + interleaver | same | BCJR ⇄ list-RPA, true-likelihood selection |
| Genie state + interleaver (fading) | same | LLRs with the true state |
| Genie other inputs + interleaver (ISI) | same | BCJR with all other inputs known (matched-filter bound) |
| RPA on memoryless W̄ (reference) | — | the same decoder on the memoryless channel W̄ |

For fading-type channels, "Interleaver + BCJR + RPA" would equal "Random
interleaver + RPA", since the uniform-prior LLRs collapse for any K. It is
therefore run only on ISI channels.

## 6. Experiments

| | What | Output |
|---|---|---|
| X1 | Rates, mixing, D and PKCR depth for 17 channels | `results/x1_channels.json` |
| X2 | BLER of all receivers on A, F8 and EPR4 for 13 codes, n = 32 … 2048 | `results/x2_bler.json` |
| X3 | State-space families: 11 FSMCs (incl. iso-mixing controls) and 4 PR channels; PKCR b × scrambling ablation on EPR4 | `results/x3_families.json` |
| X4 | f(w) for 12 codes (constant-weight simulation) and the error-count model | `results/x4_countmodel.json` |
| – | Idealised threshold decoder, rate ½, n = 32 … 8192 (exact, computed by the plot script) | `results/ext1_summary.md` |

Each Monte Carlo point stops at 100 block errors or at a CPU budget:
1200 core-seconds, or 3000 for turbo, which is 2–5 minutes on 10 cores. The
frame cap is therefore smaller for the expensive long codes. Hollow markers
in the figures are zero-error points, plotted at the 95% upper bound.

Run everything with `experiments/run_ext1.sh`. Figures and
`results/ext1_summary.md` come from `scripts/plot_ext1.py`.

---

## 7. Results

Every number below is in [`results/ext1_summary.md`](../results/ext1_summary.md).
The raw counts are in `results/x*.json`.

### 7.1 What the memory is worth as the state space grows (X1)

![Information rates](../results/figures/ext1_rates.png)

| Channel | K | C_iid | C_BCJR | C_sym | C_CSI or C_genie | D |
|---|---|---|---|---|---|---|
| F2 | 2 | 0.714 | = C_iid | 0.728 | 0.760 | 3.3 |
| F4 | 4 | 0.714 | = C_iid | 0.747 | 0.785 | 7.9 |
| F8 | 8 | 0.714 | = C_iid | 0.761 | 0.794 | 16.3 |
| F16 | 16 | 0.714 | = C_iid | 0.773 | 0.797 | 32.3 |
| dicode | 2 | 0.355 | 0.738 | 0.804 | 0.852 | – |
| PR4 | 4 | 0.355 | 0.735 | 0.803 | 0.852 | – |
| EPR4 | 8 | 0.152 | 0.659 | 0.770 | 0.850 | – |
| E²PR4 | 16 | 0.059 | 0.584 | 0.740 | 0.850 | – |

**Fading family.**
* Every member has the same per-use channel, so C_iid = 0.714 for all K.
  The memory gain C_sym − C_iid grows from 0.014 bits at K = 2 to 0.059 at
  K = 16.
* For any fading-type channel with a BSC in every state, the uniform-prior
  BCJR LLRs equal the memoryless LLRs, so C_BCJR = C_iid. (The Monte Carlo
  estimates agree within ±0.007.) Equalising once and then decoding gains
  nothing on these channels. Only feedback from the decoder (turbo) or
  knowledge of the state can help.

**ISI family.**
* Treating the ISI as noise collapses: C_iid falls from 0.355 to 0.059.
* One BCJR pass recovers most of it, but its loss to C_sym grows with the
  memory: 0.07, 0.07, 0.11 and 0.16 bits.
* The matched-filter bound C_genie stays at 0.85.

**Dispersion index.** At fixed Doppler, D grows almost linearly with K:
D ≈ 2K for K ≥ 4. In the Wang–Moayeri model, a finer SNR partition at the same
Doppler makes the state a slower random walk. The iso-mixing controls show
that D, not K or the mixing rate, is what the BLER follows (§7.4).

### 7.2 What the PKCR construction needs (X1)

| | |
|---|---|
| ![PKCR depth](../results/figures/ext1_pkcr_depth.png) | ![Block channel](../results/figures/ext1_block_memory.png) |

**Depth.** On the fading channels, the per-interleave TV bound needs depth
g = 6–8 at n = 1024 (g = 5 for channel A). That leaves the theorem's decoder
sub-codes of 4–16 bits (32 for A). Even at n = 2^16, g = 6–9. ISI channels
need only g = 1.

**Block channel.** On fading channels the block channel recovers the memory
gain slowly. At b = 16 it keeps 52–65% of C_sym − C_iid for the
f_D·T = 0.01 family, against 87–95% for the Gilbert–Elliott and ISI
channels. Fading memory spans hundreds of channel uses, so a 16-bit block
sees little of it.

### 7.3 BLER on the three main channels (X2)

![BLER vs rate, A](../results/figures/ext1_bler_vs_rate_A.png)
![BLER vs rate, F8](../results/figures/ext1_bler_vs_rate_F8.png)
![BLER vs rate, EPR4](../results/figures/ext1_bler_vs_rate_EPR4.png)

* **The ranking from part (ii) holds on both fading-type channels at nearly
  every point:** genie state < turbo ≤ interleaver + RPA ≤ naive < PKCR.
  Where turbo, the interleaver and natural order swap places (on F8 at
  n ≥ 512, and A RM(4,10)), the differences are within the error bars. The
  PKCR receiver is the worst at every point.
* **Below capacity the memoryless reference wins; above C_iid the order
  flips.**
  * Well below capacity, the memoryless reference beats every receiver
    without state knowledge. For example, on F8 RM(3,8) has BLER 2.9e-2
    after interleaving, against < 3.4e-4 on the memoryless channel.
  * Above C_iid, on A, RM(5,9) (R = 0.75) has BLER 0.79 after
    interleaving, against 0.99 on the memoryless channel. The wider spread
    of the error count leaves more frames below the decoder's threshold.
* **Natural order costs little on F8 and a lot on A.**
  * On F8: RM(3,8) gives 4.6e-2 naive against 2.9e-2 interleaved, and
    RM(4,10) gives 8.5e-3 against 1.2e-2.
  * On A: RM(4,10) gives 8.1e-2 against 1.1e-3. A's bad state
    (ε_B = 0.5, mean burst 10) puts errors on consecutive indices, which
    are the supports of minimum-weight RM codewords (part (ii),
    finding 2). F8's fades are milder.
* **On EPR4, memoryless decoding fails at every rate tested**
  (C_iid = 0.152).
  * After one BCJR pass, the interleaved system decodes RM(3,8) (R = 0.36)
    at 2.8e-4, and RM(4,10) (R = 0.38) with no errors in 1764 frames.
  * Turbo equalisation gains up to 2× more: on RM(3,7), 4.5e-2 against
    8.7e-2.
  * The matched-filter genie is up to three orders of magnitude better
    still. The equaliser, not the code, limits these receivers.

### 7.4 Growing the state space (X3)

![Fading family](../results/figures/ext1_state_space_fading.png)

The table shows RM(3,7), R = 0.50. The memoryless BSC(0.05) reference has
BLER 7.8e-3.

| Channel | K | D | Interleaver + RPA | Turbo | Genie state | PKCR (b = 4) |
|---|---|---|---|---|---|---|
| F2 | 2 | 3.3 | 5.8e-2 | 6.0e-2 | 3.3e-2 | 0.49 |
| F3 | 3 | 5.7 | 9.4e-2 | 7.7e-2 | 6.3e-2 | 0.45 |
| F4 | 4 | 7.9 | 0.13 | 9.5e-2 | 8.4e-2 | 0.43 |
| F6 | 6 | 12.2 | 0.16 | 0.14 | 0.11 | 0.39 |
| F8 | 8 | 16.3 | 0.16 | 0.14 | 0.12 | 0.37 |
| F12 | 12 | 24.3 | 0.19 | 0.16 | 0.14 | 0.36 |
| F16 | 16 | 32.3 | 0.19 | 0.16 | 0.16 | 0.34 |

* **Interleaved RPA degrades steadily as K grows.** It goes from 7× to 25×
  the memoryless reference.
* **The other receivers converge on it.** Turbo is never more than 1.4×
  better than the interleaver. The genie loses its lead, and at K = 16 all
  three receivers are between 0.16 and 0.19. A 128-bit frame spans 5 mixing
  times (1/(1 − λ₂) = 24 uses) at K = 2, but less than one (167 uses) at
  K = 16. The frame then sees an almost constant fading level, and no
  receiver has anything to average over.
* **The dispersion index decides, not the number of states.** The
  iso-mixing controls show this in two ways:
  * *Equal mixing, different D: different BLER.* F2@0.005 (D = 5.7) has
    8.9e-2, against 0.13 for F4 and F8@0.02 (D ≈ 8).
  * *Equal D, different K: equal BLER.* F3 and F2@0.005 (both D = 5.7) give
    9.4e-2 and 8.9e-2. F4@0.005, F8 and F16@0.02 (D = 15–16.5) give 0.17,
    0.16 and 0.16.

  The right-hand panel plots all 11 channels against D. The dashed lines are
  the error-count model.
* **Near threshold, the state space hardly matters.** For RM(4,8)
  (R = 0.64), the mean error count is close to the decoder's threshold. Its
  interleaved BLER stays at 0.27–0.37 for every K, because the spread of W
  then matters little.
* **PKCR improves with K but stays the worst receiver** (0.49 → 0.34). Its
  front end loses information in every 4-bit block that contains an error:
  affine scrambling spreads that error over all the block's code bits (part
  (ii)). Slower fading packs the errors into fewer blocks. The share of
  blocks hit falls from 0.173 at K = 2 to 0.152 at K = 16.

![ISI family](../results/figures/ext1_state_space_isi.png)

The table shows RM(3,7), R = 0.50.

| Channel | K | C_BCJR | Interleaver + RPA | One-shot BCJR | Turbo | Genie (MFB) | PKCR, b = 4 | PKCR, b = 4, no scrambling |
|---|---|---|---|---|---|---|---|---|
| dicode | 2 | 0.738 | 0.99 | 9.8e-3 | 2.9e-3 | 5.0e-5 | 0.64 | 0.20 |
| PR4 | 4 | 0.735 | 0.99 | 9.7e-3 | 2.7e-3 | < 1.8e-4 | 0.92 | 0.58 |
| EPR4 | 8 | 0.659 | 1.00 | 9.0e-2 | 4.0e-2 | < 1.8e-4 | 1.00 | 0.93 |
| E²PR4 | 16 | 0.584 | 1.00 | 0.27 | 0.17 | < 1.8e-4 | 1.00 | 1.00 |

* **Interleaving alone works only when R < C_iid.** At R = 0.5 it fails on
  every member (C_iid ≤ 0.355). At R = 0.23 (RM(2,7)) it works for dicode
  and PR4 (1.6e-2, 1.4e-2) but fails for EPR4 and E²PR4 (0.88, 1.00), whose
  C_iid is below the rate.
* **With an equaliser the trick keeps working, but its loss grows with the
  memory.**
  * One-shot BCJR goes from 9.8e-3 (K = 2 and 4) to 0.27 (K = 16), tracking
    C_BCJR.
  * Turbo equalisation gains 1.6–3.6× at every K, but does not close the
    gap.
  * The matched-filter genie stays error-free. So all the loss is in the
    equaliser's bitwise LLRs, not in the code.

### 7.5 Growing the length (X2 and the count model)

![Length scaling](../results/figures/ext1_length_scaling.png)

The rate-½ family is RM(2,5), RM(3,7), RM(4,9) and RM(5,11):

| Channel, receiver | n = 32 | 128 | 512 | 2048 |
|---|---|---|---|---|
| A, interleaver + RPA | 0.17 | 0.15 | 0.10 | 0.45 |
| A, memoryless reference | 6.1e-2 | 1.8e-2 | 9.3e-4 | 0.51 |
| F8, interleaver + RPA | 0.15 | 0.16 | 0.13 | 0.36 |
| F8, memoryless reference | 4.7e-2 | 8.5e-3 | < 4.9e-4 | 0.15 |
| EPR4, interleaver + one-shot BCJR | 0.14 | 8.7e-2 | 0.15 | 1.00 |
| EPR4, turbo | 7.9e-2 | 4.5e-2 | 0.14 | – |

* **Up to n = 512 the gap to the memoryless reference grows.** The reference
  improves by more than an order of magnitude for each 4× in length. The
  interleaved receiver hardly improves at all. The ratio between them grows
  from 2.8 to 8 to 110 on A, and from 3.2 to 19 to more than 270 on F8. The
  error-count model (dashed) reproduces both trends.
* **At n = 2048 every receiver gets worse, the memoryless reference
  included.** This is the decoder, not the channel. At this length, SRPA
  with 4 automorphisms fails at half the BSC capacity crossover (§7.7), and
  the ML lower bound is 0 at every n = 2048 point.

**Separating the channel from the decoder.** Replace f(w) by an ideal
threshold decoder that fails exactly when W > n·h⁻¹(1 − R), which is 0.110·n
at R = ½. RPA with r ≤ 3 fails within 3% of this crossover at every length
tested (§7.7), so the idealisation is realistic for that class of decoder.
The BLER then follows from the exact error-count law alone:

![Effective length](../results/figures/ext1_effective_length.png)

| Channel | D | n = 128 | n = 512 | n = 2048 | n = 8192 |
|---|---|---|---|---|---|
| BSC(0.05) | 1 | 1.9e-3 | 2.2e-8 | 8.4e-28 | 1.2e-104 |
| F2 | 3.3 | 3.7e-2 | 5.3e-4 | 5.1e-11 | 2.6e-38 |
| F8 | 16.3 | 0.16 | 6.7e-2 | 2.3e-3 | 1.2e-8 |
| F16 | 32.3 | 0.18 | 0.12 | 2.0e-2 | 3.5e-5 |

**The interleaved channel needs about D times the memoryless length.** The
BLER does go to zero on every member as n grows, because the chain is
ergodic and W/n → ε̄. But plotted against n/D, the curves fall onto the
memoryless one. F8 at n = 2048 performs like the BSC at n = 128.

Over n = 256–4096:

| Channel | D | Length of the BSC with the same BLER |
|---|---|---|
| F2 | 3.3 | n/2.7 to n/3.0 |
| F8 | 16.3 | n/15 to n/21 |
| F16 | 32.3 | n/17 at n = 256, rising to n/31 at n = 4096 |

F16 approaches n/D only once n is well past its 167-use mixing time.

### 7.6 Why: the error-count model (X4)

![Error-count model](../results/figures/ext1_countmodel.png)

* **(a) Decoder.** RPA (n ≤ 128) fails near the BSC capacity crossover. The
  SRPA + automorphism decoder at n = 512 and 2048 fails much earlier.
* **(b) Channel.** Every channel shown has ε̄ = 0.05. Yet at n = 512 the
  error counts of F8 and F16 put far more mass beyond RM(4,9)'s failure band
  than the binomial does. The same spread puts mass at the bottom: 9% of
  F16 frames and 3% of F8 frames have no error at all, against 4·10⁻¹² for
  the BSC. That is why memory helps above threshold (§7.3).
* **(c) Model against simulation.** The points are interleaved RPA on A, F8
  and all 11 FSMCs of X3, plus the memoryless references.
  * The model lies inside the 95% confidence interval at all 58 points with
    at least one block error.
  * At the 53 points with at least 10 errors it is within ±12% (median
    ratio 1.01).
  * It needs no channel simulation: only Pr(W = w), from an exact
    recursion, and f(w), from one constant-weight simulation per code.

**After a random interleaver, a fading-type channel affects RPA only through
the number of errors per frame.** That holds even for the fixed pseudo-random
interleaver used here. The decoder's f(w) does not depend on the channel, nor
even on the LLR magnitude. For RM(3,7), f(w) measured with ε = 0.015, 0.05
and 0.10 (|L| = 4.2, 2.9 and 2.2) agrees point by point within Monte Carlo
error.

The finite-length variance ratio reaches D only once a frame spans many
mixing times:

| Channel | D | Var(W) / (nε̄(1 − ε̄)), n = 128 | n = 512 | n = 2048 |
|---|---|---|---|---|
| A | 7.8 | 7.4 | 7.7 | 7.8 |
| F2 | 3.3 | 2.9 | 3.2 | 3.3 |
| F8 | 16.3 | 9.0 | 13.9 | 15.7 |
| F16 | 32.3 | 12.1 | 23.4 | 30.0 |

### 7.7 The decoder at long lengths (X4)

The weight at which f(w) = ½, compared with the BSC capacity crossover for
the code's rate:

| Code | n | R | Decoder | w₅₀/n | h⁻¹(1 − R) | Ratio |
|---|---|---|---|---|---|---|
| RM(2,5) | 32 | 0.50 | RPA | 0.124 | 0.110 | 1.13 |
| RM(2,7) | 128 | 0.23 | RPA | 0.235 | 0.227 | 1.03 |
| RM(3,7) | 128 | 0.50 | RPA | 0.111 | 0.110 | 1.01 |
| RM(2,8) | 256 | 0.14 | RPA | 0.282 | 0.280 | 1.01 |
| RM(3,8) | 256 | 0.36 | RPA | 0.159 | 0.161 | 0.99 |
| RM(3,9) | 512 | 0.25 | RPA | 0.209 | 0.212 | 0.98 |
| RM(4,8) | 256 | 0.64 | SRPA + 4 automorphisms | 0.063 | 0.069 | 0.92 |
| RM(4,9) | 512 | 0.50 | SRPA + 4 automorphisms | 0.092 | 0.110 | 0.84 |
| RM(5,9) | 512 | 0.75 | SRPA + 4 automorphisms | 0.030 | 0.043 | 0.71 |
| RM(4,10) | 1024 | 0.38 | SRPA + 4 automorphisms | 0.119 | 0.155 | 0.76 |
| RM(5,10) | 1024 | 0.62 | SRPA + 4 automorphisms | 0.043 | 0.073 | 0.59 |
| RM(5,11) | 2048 | 0.50 | SRPA + 4 automorphisms | 0.055 | 0.110 | 0.50 |

* **RPA (r ≤ 3)** fails within 3% of the capacity crossover at every
  length from 128 to 512. RM(2,5) at n = 32 is a short code and fails
  slightly later.
* **SRPA with 4 automorphisms (r ≥ 4)** falls further behind as n grows:
  92% of the crossover at n = 256, 84% for RM(4,9), and 50% for RM(5,11).
* **The ML lower bound agrees.** It is 0 at every n = 2048 point, and at
  most points with r ≥ 4 and n ≥ 512. Those block errors are decoder
  errors.

The n = 2048 simulations therefore measure the decoder, not the channel. A
stronger order-4/5 decoder would push them further: more automorphisms, or
list RPA. Until then, §7.5's idealised decoder shows what the channel alone
allows.

### 7.8 The PKCR block front end on ISI (X3)

![PKCR ablation](../results/figures/ext1_pkcr_ablation_isi.png)

* **Affine scrambling hurts on ISI too.** For RM(2,7), b = 4 gives 0.44
  with scrambling and 0.17 without; b = 8 gives 0.71 and 3.8e-2.
* **Without scrambling, larger blocks help once b > L = 3.** The BLER is
  0.93 at b = 2, 0.17 at b = 4 and 3.8e-2 at b = 8. A block of b inputs
  then has b − L outputs that depend only on its own inputs.
* **Even the best PKCR variant is far behind one interleaver and one BCJR
  pass**, which gives < 1.8e-4 on RM(2,7).

## 8. Answer to the question

*Does the scrambling/interleaving trick keep converting channel memory into
an effectively memoryless channel as the state space and the block length
grow?*

1. **On fading-type channels, only per symbol, not per frame.**
   * *What carries over.* After interleaving, the decoder sees an error
     pattern that is uniformly random given its weight, exactly as on a
     memoryless channel. The count model assumes nothing more, and it
     matches all 58 measured points.
   * *What does not.* The weight W keeps the memory:
     Var(W) ≈ D·nε̄(1 − ε̄). The interleaved channel behaves like the
     memoryless BSC(ε̄) at length n/D.
   * *As the length grows*, the trick works in the limit, since W/n → ε̄.
     But a given BLER needs about D times the memoryless length, and at
     practical lengths the gap to the memoryless reference widens: ×3 at
     n = 32 to ×110 at n = 512 on channel A.
   * *As the state space grows with the fading physics fixed*, D grows as
     about 2K in this family, and the interleaved BLER grows with it. For
     RM(3,7) it rises from 5.8e-2 at K = 2 to 0.19 at K = 16, against
     7.8e-3 on the memoryless channel. Channels with equal D behave alike
     whatever their K.
   * *Interleaving reaches C_iid at best.* The memory gain C_sym − C_iid
     grows from 0.014 to 0.059 bits and is left unused. One-shot
     equalisation adds nothing (C_BCJR = C_iid), and turbo equalisation is
     at most 1.4× better than the interleaver for RM(3,7).
2. **On ISI channels, only with an equaliser, and the loss grows with the
   memory.** Interleaving alone fails because the per-use channel is poor
   (C_iid = 0.06 for E²PR4). Interleaving plus BCJR works below C_BCJR. That
   rate falls from 0.74 to 0.58 as the state space grows from 2 to 16
   states, while the matched-filter genie stays at 0.85 and made no errors
   in our tests.
3. **PKCR's construction does not reach practical lengths.**
   * Its depth requirement grows with the mixing time. At n = 1024 the
     fading family needs g = 6–8, which leaves sub-codes of 4–16 bits.
   * With joint decoding (g = 0), the block front end and scrambling make
     it the worst receiver on every channel and length tested.
   * On ISI channels, removing the scrambling improves it.
4. **At n ≥ 1024 the decoder, not the channel, is the bottleneck** for the
   order-4 and order-5 codes we can afford to decode. For long codes, the
   answer therefore rests on the error-count model and its idealised-decoder
   version (§7.5). The model agrees with every simulated point it can be
   compared with.

## 9. Limitations

* **Decoders at long lengths.** For r ≥ 4 we use SRPA with 4 automorphisms,
  which is far from ML at m ≥ 10. RPA was too slow for RM(3,10) and for
  higher orders at m = 10 and 11. Turbo was not run on RM(5,11).
* **Monte Carlo budgets.** Each point stops at 100 errors or 1200 core-seconds
  (3000 for turbo). Long codes therefore get few frames, and many low-BLER
  points are only upper bounds.
* **The fading model.** The fading family is the Wang–Moayeri
  nearest-neighbour FSMC. Its D ∝ K growth at fixed Doppler is partly a
  property of that model: the state is a random walk over ever finer SNR
  intervals. The iso-mixing controls show that the results depend on D,
  so they carry over to any fading channel with the same D.
* **Operating points.** Each channel is run at one SNR: 6.3 dB with hard
  decisions for the fading channels, and 2 dB with a 16-level quantiser for
  the ISI channels.
* **The interleaver.** It is a single fixed pseudo-random permutation. The
  count model assumes a fresh uniform permutation per frame, but it matches
  the simulations.
* **The idealised decoder (§7.5).** It fails exactly at the BSC capacity
  crossover. RPA with r ≤ 3 matches that at the tested lengths, but no
  tested decoder reaches it for r ≥ 4 at n ≥ 512.
* **The PKCR decoder.** The PKCR receiver uses joint decoding (g = 0). The
  theorem's per-interleave decoder (g ≥ 1) was worse in part (ii), and here
  it would leave sub-codes of a few bits.
