# Methodology and implementation notes

This document records exactly what is implemented, how it maps onto the two
reference papers, and every place where the implementation deviates from them.

* **[PKCR]** H. D. Pfister, N. Kashyap, J.-F. Chamberland, G. Reeves,
  *Reed–Muller Codes Achieve the Symmetric Capacity on Finite-State Channels*,
  arXiv:2604.15295, 2026.
* **[YA]** M. Ye, E. Abbe, *Recursive Projection-Aggregation Decoding of
  Reed–Muller Codes*, IEEE Trans. Inf. Theory 66(8), 2020.

---

## 1. Conventions

* **Coordinates.** Codeword index `l ∈ [0, 2^m)` is the evaluation point
  `v = θ_m(l)` with `v_j = (l >> j) & 1`, i.e. `v_0` is the least-significant
  bit ([PKCR] Def. 3). RM(r, m) is the span of the evaluation vectors of all
  monomials of degree ≤ r (`src/rmfsc/rm.py`).
* **LLRs.** `L = log P(·|0) / P(·|1)`; positive favours bit 0. All channel LLRs
  are clipped to ±40.
* **Rates** are in bits per channel use; capacities use i.i.d. uniform inputs
  (symmetric information rates).

## 2. The RPA decoder (`rpa.py`, `decoders.py`)

**Soft RPA** follows [YA] Algorithms 3, 4 and 9 exactly:

1. *Projection.* For each of the n−1 one-dimensional subspaces `B = {0, z0}`,
   the LLR of each coset sum `c(z) ⊕ c(z ⊕ z0)` is computed with the exact
   two-bit rule ([YA] eq. 13).
2. *Recursion.* Each projected word is a noisy codeword of RM(r−1, m−1)
   ([YA] Lemma 1) and is decoded recursively; first-order codes are decoded
   exactly (ML) with the fast Hadamard transform.
3. *Aggregation.* `L̂(z) = (1/(n−1)) Σ_{z0} (1 − 2ŷ_{/B}([z+B])) L(z ⊕ z0)`.
4. Iterate at most `N_max = ⌈m/2⌉` times (at every level) and stop when every
   LLR changes by at most θ = 0.05 in relative terms.

*Coset labelling.* For `z0` with most-significant set bit `j`, coset
representatives are the points with bit `j` cleared, and the label deletes bit
`j`. This is a linear bijection `E/B → F_2^{m−1}`, so the quotient code is
RM(r−1, m−1) in standard coordinates. `tests/test_rm.py` checks this for every
`z0`.

**Simplified RPA** ([YA] Sec. V, Algorithms 6–7) is used for order r ≥ 4. It
projects onto the C(m,2) subspaces `span(e_i, e_j)` with the four-bit rule
(14) and estimate (15), reduces the order by 2 per level, and finishes with
ordinary RPA at order ≤ 2.

**Chase list decoding** ([YA] Algorithm 5): the t least-reliable positions are
pinned to ±2·max|L|. Each of the 2^t inputs is RPA-decoded and mapped onto the
code with Reed's majority-logic decoder, and the best candidate under the
memoryless metric `Σ (−1)^{c(z)} L(z)` is kept.

**Deviations and implementation choices**

| Item | What we do | Why |
|---|---|---|
| Simplified-RPA aggregation | After each aggregation, rescale the LLR vector to the input's mean \|L\| | The 3-way box-plus in (15) shrinks magnitudes ~cubically per iteration and underflowed to exactly 0 for RM(5,8), losing the sign (found by a test). Rescaling changes no sign. |
| Box-plus | Computed as `2·atanh(tanh(a/2)·tanh(b/2))`, with tanh(L/2) cached per iteration | Mathematically identical to (13); 2.7× faster. |
| FHT ties | The smallest index wins | Deterministic. Ties are common with hard-decision (BSC-like) LLRs, so RPA's output under an automorphism can differ on ties only. |
| Workspace | One preallocated buffer shared by all recursion levels | No allocation inside the ~10^5 recursive calls of one RM(3,7) decode. |

Measured single-core decode times (Apple M5, BSC p = 0.05):
RM(2,7) 0.1 ms, RM(3,7) 6 ms, RM(4,7) (Simplified RPA) 1.1 ms,
RM(3,8) 40 ms, RM(4,8) (Simplified RPA) 4.5 ms. Times per frame on the GE
channels, for every receiver, are in `results/summary.md`.

**Validation** (`tests/test_decoders.py`, experiment E0):
* The FHT decoder equals brute-force ML.
* Exact ML by coset enumeration (`ml.py`) equals brute force.
* RPA BLER on RM(2,6) / AWGN is within 1.5× of exact ML.
* RPA satisfies [YA] Lemma 3: flipping the LLR signs by a codeword c0 shifts the output by c0.
* RPA commutes with random affine automorphisms of the code.

## 3. Channel model (`channels.py`, `bcjr.py`)

A binary-input FSC is stored as the tensor `P[s, x, y, s'] = Pr(Y_i=y, S_{i+1}=s' | X_i=x, S_i=s)`,
so any indecomposable FSC can be simulated and decoded (needed later for the
≥3-state extension). The initial state is drawn from the stationary
distribution π of the uniform-input state matrix Φ̄.

**Gilbert–Elliott (GE):** a two-state Markov chain (Good/Bad), independent of
the input, with BSC(ε_G) in the Good state and BSC(ε_B) in the Bad state.
Parametrised by `Pr(Bad) = p_GB/(p_GB+p_BG)` and the mean Bad-burst length
`1/p_BG`.

| Channel | Pr(Bad) | mean burst | ε_G | ε_B | ε̄ | C_iid | C_sym | C_CSI |
|---|---|---|---|---|---|---|---|---|
| A (main) | 0.10 | 10 | 0.005 | 0.5 | 0.0545 | 0.695 | 0.788 | 0.859 |
| B (long bursts) | 0.10 | 20 | 0.002 | 0.5 | 0.0518 | 0.706 | 0.833 | 0.881 |

These parameters were chosen from a survey of candidates (E1) to maximise the
gap `C_sym − C_iid`, i.e. so that channel memory is worth exploiting. Taking
ε_B = 0.5 (a Bad state that carries no information) is the classic Gilbert burst
model. The *severity family* is channel A with Pr(Bad) ∈ [0.02, 0.2].

**BCJR** (`bcjr_extrinsic`) runs the forward–backward recursion over the
state trellis with a-priori input LLRs and returns extrinsic LLRs. `loglik`
gives the exact sequence likelihood `log Pr(y | x)`. Both are checked against
brute-force summation over all state sequences, on GE and on a random
input-dependent 3-state, 3-output FSC.

## 4. The Pfister et al. construction as implemented (`scrambling.py`, `frontends.py`)

* **Blocks.** The codeword is cut into consecutive blocks of `b = 2^h` bits.
  The h least-significant index bits select the position inside a block,
  exactly the `u` coordinate of the `v = (u, z, w)` split of [PKCR] Sec. IV-B.
* **Scrambling.** Block k is sent as `A_k x_k + β_k`, with `A_k` uniform on
  GL(b, 2) (rejection sampling) and `β_k` uniform on F_2^b. These are drawn
  independently per block and per frame and revealed to the receiver
  ([PKCR] Def. 12).
* **Implicit interleaving.** The codeword is transmitted in natural order.
  Fixing the g bits `z` yields the punctured code RM(r, m−g), whose b-bit
  blocks lie `b·2^g` channel uses apart (`rm.interleave_positions`; verified
  in tests).
* **Block front end.** Each block is treated as one use of the stationary
  block channel `W̄^b` ([PKCR] Sec. IV-A): the exact channel inside the block,
  the boundary state drawn from π, and blocks independent of each other.
  A forward recursion gives `Pr(y_block | z)` for all 2^b transmitted patterns.
  The scrambler is inverted *at the symbol level*: `Pr(x | y) ∝ Pr(y | A x + β)`.
  The block posterior over the code bits is then marginalised to bit LLRs for
  RPA. This is checked against brute force.
* **Decoding.** Two options:
  * *Joint:* RPA on the full RM(r, m).
  * *Per interleave:* RPA separately on each of the 2^g sub-codes RM(r, m−g),
    with the results combined. This is the decoder of [PKCR] Thm. 28.

## 5. Structural facts that shape the results

These follow from the model and the code structure; each is verified by a
test.

1. **On the binary GE channel, no front end sees the state when input priors are uniform.**
   Every state's channel is a BSC and the state evolves independently of the
   input, so with uniform priors `Pr(y_j | s) = 1/2` for every state. The
   outputs then carry no information about the state. As a result:
   * full-sequence BCJR LLRs equal the memoryless BSC(ε̄) LLRs;
   * so do the unscrambled bit marginals of the PKCR block front end.

   The memory is visible only in the *joint* law of several bits, or through
   priors supplied by a decoder. *(`test_bcjr_uniform_priors_reduce_to_memoryless_on_ge`,
   `test_block_frontend_without_scrambling_equals_memoryless_on_ge`)*
2. **Scrambling hurts a bitwise decoder.** After descrambling, the noise on code
   bit i is `⟨row_i(A^{-1}), e⟩`, the parity of several noise bits from the
   same burst, so the marginal bit LLRs get weaker. Scrambling is the
   group-symmetrisation device that makes the block channel AGL(b)-symmetric
   for the MAP proof. A symbol-MAP decoder loses nothing from it (the map is a
   revealed bijection); a bit-marginal front end does.
3. **The implicit interleaving depth only matters for per-interleave decoding.**
   With natural-order transmission, the bit LLRs do not depend on g, so a joint
   RM(r, m) decoder is unaffected by g.
4. **RPA commutes with the affine automorphisms of RM codes** (up to ties).
   Any affine re-indexing of the transmission order is therefore equivalent to
   natural order. Natural order is unfavourable on a bursty channel: a burst
   occupies consecutive indices, i.e. an aligned subcube, and subcubes are the
   supports of minimum-weight RM codewords. Only a non-affine (e.g.
   pseudo-random) interleaver changes this.

## 6. Receivers compared (`receivers.py`)

| Name in plots | Transmitter | Receiver |
|---|---|---|
| Naive RPA | natural order | memoryless LLRs → RPA |
| PKCR scrambling (b=4) + RPA | b=4 blocks, random affine scrambling, natural order | block front end → joint RPA |
| Random interleaver + RPA | fixed pseudo-random bit interleaver | memoryless LLRs → deinterleave → RPA |
| Random interleaver + RPA-list(4) | same | same with a Chase list of 4 |
| **Turbo-EQ + interleaver** (baseline) | fixed pseudo-random bit interleaver | turbo equalization (below) |
| Genie state + interleaver | same | LLRs with the true state → RPA |
| RPA on BSC(ε̄) (reference) | — | RPA on a truly memoryless BSC with the same ε̄ |

The interleaver is fixed for a run (seed 2026) and the same permutation is
used by every interleaved receiver. Ablation E4 also covers a **block**
interleaver, a random permutation of b-bit blocks that keeps each block
contiguous on the channel, so it is compatible with the PKCR block front end.

### Turbo-equalization baseline

* **Channel detector.** The BCJR runs over the GE state trellis in channel
  order. Its priors are the interleaved decoder extrinsics, and its extrinsic
  outputs are deinterleaved and passed to the decoder. This is the classical
  turbo-equalization architecture.
* **SISO decoder.** Chase-list RPA with list size 4, with Pyndiah-style
  max-log soft outputs: `L_out(i) = max_{c ∈ list, c_i=0} M(c) − max_{c ∈ list, c_i=1} M(c)`
  with `M(c) = ½ Σ (−1)^{c_z} L(z)`. Bits with no competitor in the list get
  `±(|L(i)| + δ)`, where δ is the smallest metric gap to a distinct list
  member (or the sum of the d_min smallest |L| if there is none). The
  extrinsic `L_out − L_in` is scaled by α = 1.
* **Stopping.** At most 4 iterations; a frame stops early once the decoder
  output is a codeword and unchanged from the previous iteration.
* **Candidate selection.** Every list candidate from every iteration is scored
  by its exact true-channel likelihood `Pr(y | c)` (one forward pass), and
  the best is output. Without this, turbo loops on short codes oscillate from
  iteration to iteration. On RM(2,5), where exact true-channel ML is
  computable by enumeration, turbo with an exact bitwise-MAP SISO went
  79 → 92 → 73 → 78 → 85 errors over five iterations (600 frames). With
  selection it was monotone and recovered most of the gap between memoryless ML
  and true-channel ML: 181 → 162 errors vs 153 for true ML in one setting,
  and 68 → 54 vs 53 in another. The ablation E4 quantifies selection, list
  size, iteration count and α.
* **Cheap variant (ablation).** The SISO output is RPA's own aggregated LLR
  vector.

### True-channel ML lower bound

When a receiver outputs a wrong *codeword* ĉ, we check whether
`Pr(y | tx(ĉ)) ≥ Pr(y | tx(c))` under the exact FSC law, where tx(·) includes
the interleaver and scrambler of that frame. If so, the true-channel ML
decoder would also have failed on that frame. The fraction of such frames is a
lower bound on the block error rate of ML decoding for the same transmitter on
the real channel with memory. This is [YA]'s method with the memoryless metric
replaced by the true FSC likelihood.

**Ties.** If `Pr(y | tx(ĉ)) = Pr(y | tx(c))` exactly, an ML decoder that breaks
ties at random fails only with probability ≥ ½. Each tie therefore counts ½ in
the reported bound: `ml_lb = (#{≥} − ½·#{=}) / frames`. Raw counts are stored
as `ml_lb_errors` (≥, ties included) and `ml_lb_ties`. Ties dominate on the
BSC, where likelihoods depend only on Hamming distance. For RM(3,7) at
p = 0.04, 77 of 94 qualifying frames were ties. Ties are detected with a
relative tolerance of 1e-9. The first version compared with a bare `≥`, and
forward-recursion rounding hid many exact ties: on the same RM(3,7), p = 0.04
frames it found 58 events instead of 94.

On the GE channels no ties occurred in a check of 4000 frames (38 qualifying
events). The E2–E4 runs predate the tie counter, and their bounds use the
bare `≥` count.

**Different transmitters have different ML performance.** The bound applies
to the transmitter the receiver used. Natural-order receivers (naive and PKCR)
bound ML for natural-order transmission. The interleaved receivers share one
fixed interleaver, so their bounds all apply to that interleaved system, and
the largest of them is the tightest.

## 7. Information rates (`capacity.py`)

* `C_iid`: I(X;Y) of the stationary-average memoryless channel W̄, equal to
  `1 − h(ε̄)` for GE. This is the best rate for a receiver that treats the
  channel as memoryless bit by bit.
* `C_b = (1/b) I(X^b; Y^b | S_0 ~ π)`: the rate of the PKCR block channel.
  It is non-decreasing in b, equals C_iid at b = 1, and tends to C_sym.
  For GE it is computed exactly as `1 − H(E^b)/b` by enumerating noise
  patterns (b ≤ 22).
* `C_sym`: Monte Carlo forward recursion, `(1/n)[log Pr(y|x) − log Pr(y)]`
  with n = 2·10^6 and 12 independent runs; the standard error is ≈ 4·10^-4.
* `C_CSI = Σ_s π(s) (1 − h(ε_s))`: the rate with the state known at the
  receiver, an upper bound on C_sym.

## 8. Monte Carlo methodology (`montecarlo.py`)

* A fresh random message and codeword for every frame; no all-zero-codeword
  shortcut.
* Each point stops after ≥ 100 block errors or at a frame cap (20 000; 10 000
  for turbo on RM(3,8)). Chunks already running when the target is hit are
  still counted, so error counts can exceed 100.
* Error bars are exact Clopper–Pearson 95% intervals. Points with zero errors
  are plotted as hollow markers at the 95% upper bound.
* Seeds are derived from a CRC of the point's key, so every point is
  reproducible. Each chunk gets an independent stream from
  `SeedSequence.spawn`.
* Results are appended point by point to `results/*.json`, so interrupted runs
  resume where they stopped.
