# Next KV cell: K 48/56/60 B + V 2.5-bit (40.06 B) — joint dump gate

**Labels.** `[M]` = measured on the dump; `[P]` = projected from measured bytes.
**Split.** Every cell is *fit* on the 48 even query tokens (K map, per-head α, bit
allocation, V decoder) and *tested* on the 48 held-out odd tokens = 1152 rows
(48 tokens × 24 query heads). The "all" (96-token) column is reference only.
Dump: `results/raw/kv16-16k/dump`, layer 5, 16160 keys, 8 KV heads × 3 query heads ×
128 dims, f16, `kq_scale` 0.0883883461. CPU only.

Raw artifacts: `results/raw/kwriter/cell.csv`, `cell.log`, `cell_run.log` (all cell
logs concatenated), `cell_rows.log`, `cell_flip.log`, `cell_outlier.log`,
`cell_delta.log`, `v25.log`, `v25_odd.log`, arm tensors `k_cell{48,56,60}.npz`,
`v25_33233222.npz`. Harness: `scripts/kwriter_probe.py --stage cell`.

## Verdict

- **No K 48 / 56 / 60 B + V 40 B cell passes the gate.** The mean passes all three
  (7.224 / 6.749 / 6.534 vs 8.139 `[M]`); the **p99 fails all three**
  (29.16 / 28.50 / 27.34 vs 21.37 `[M]`); the worst fails at 56 and 60 B
  (55.24 / 51.67 vs 42.99 `[M]`) and passes at 48 B (42.40 `[M]`, margin 0.59 over the
  stated gate but 1.91 over the matched odd control 40.49 `[M]`).
- The K-only floor shows the p99 is a **K artifact**: K-only p99 is
  28.71 / 28.50 / 26.97 `[M]` vs K q4's 18.09 `[M]`; V 40 B adds only
  +0.45 / +0.00 / +0.36 p99 `[M]`. V is not the binding side at these bytes.
- The only cell measured that passes all three terms is
  **K q4 blk32 + V 33233222 = 112.06 B: 6.179 / 21.20 / 41.74 `[M]`**. Packing spec §5.
- For context, the previous 64 B cell (K 32.1 + V 32.06 = 64.2 B, per-head table
  corrected) measured 10.332 / 44.56 / 79.02 `[M]` all-token. The 88 B cell is
  7.224 / 29.16 / 42.40 `[M]` on the harder odd split, so the gain is at least
  ~3.1 mean and ~15.4 p99; it is still not the gate.

## 1. Setup and calibration

- Gate (as given): mean ≤ 8.139, p99 ≤ 21.37, worst ≤ 42.99 — the all-96 K q4 + V q4
  dump gate `[M]`.
- Matched odd control: K q4 blk32 + V q4 blk32 = **8.118 / 20.02 / 40.49 `[M]`**
  (p90 13.19, cos 0.996664). The odd half is slightly easier than all-96; both gates are
  quoted below.
- V arm rebuilt with the vwriter recipe (per-channel Lloyd in the WHT basis, w1-weighted
  output-anchored 128×128 decoder μ=0.1, 2 rounds × 3 CD sweeps, even-token fit):
  **V-only 3.285% `[M]`** (vwriter reference 3.304 `[M]`), per-head bits 33233222,
  **40.063 B** `[M]` (40.00 codes + 0.063 table, vwriter 8 B/chan convention).
- K arms: `P_h` = eigenbasis of `C_k + α_h M`, `M` = softmax²-sensitivity query
  covariance fitted on even tokens, `α_h` selected on even rows at 48 B
  (0.3/0.1/0.3/0.1/0.1/0.1/0.5/0.1 `[M]`), per-channel 0–5-bit Lloyd levels, one global
  (cross-head) greedy allocation at 384/448/480 bits per head. Exact K bytes include the
  per-channel codebook: 48.194 / 56.249 / 60.279 B `[M]` per key per head.
- K q4 blk32 only = 4.298 / 18.09 / 41.89 odd `[M]` (4.338 all `[M]`); the q4 control
  reproduces.

## 2. Cells, odd test (48 tokens, 1152 rows)

All values `[M]`; p90 is the odd p90.

| cell | K B | V B | total B | mean | cos | p90 | p99 | worst | gate |
|---|---|---|---|---|---|---|---|---|---|
| K q4 + V q4 (control) | 72.000 | 72.000 | 144.000 | 8.118 | 0.996664 | 13.19 | 20.02 | 40.49 | ref |
| **K q4 + V 33233222** | 72.000 | 40.063 | **112.063** | **6.179** | 0.997064 | 13.15 | **21.20** | **41.74** | **PASS** |
| K 48 B + V 33233222 | 48.194 | 40.063 | 88.258 | 7.224 | 0.996066 | 14.98 | 29.16 | 42.40 | FAIL p99 |
| K 56 B + V 33233222 | 56.249 | 40.063 | 96.312 | 6.749 | 0.996359 | 14.21 | 28.50 | 55.24 | FAIL p99,worst |
| K 60 B + V 33233222 | 60.279 | 40.063 | 100.343 | 6.534 | 0.996592 | 13.98 | 27.34 | 51.67 | FAIL p99,worst |
| SRFT 2.125 K only (fixed Gaussian) | 36.000 | 0.000 | 36.000 | 13.711 | 0.983766 | — | 55.59 | 92.76 | FAIL |
| SRFT 2.125 K + SRFT 2.0 V | 36.000 | 34.000 | 70.000 | 22.701 | 0.973551 | — | 57.84 | 93.64 | FAIL |
| SRFT K + V 33233222 (76 B) | 36.000 | 40.063 | 76.063 | 14.771 | 0.982506 | — | 55.92 | 93.20 | FAIL |
| SRFT-TCQ K only (4-state) | 36.000 | 0.000 | 36.000 | 10.145 | 0.990613 | — | 52.60 | 83.84 | FAIL |
| SRFT-TCQ K + TCQ V | 36.000 | 34.000 | 70.000 | 14.863 | 0.983923 | — | 54.67 | 84.53 | FAIL |
| SRFT-TCQ K + V 33233222 | 36.000 | 40.063 | 76.063 | 11.398 | 0.989364 | — | 53.25 | 84.75 | FAIL |

Reference all-96 means for the same arms: 8.139 / 5.957 / 6.733 / 6.279 / 6.082 `[M]`
(the odd test is the conservative number).

### SRFT 70 B arm (P1 scout, fixed Gaussian) `[M]`

`scripts/kwriter_probe.py --arm srft`: seeded signed/permuted Hadamard (real SRFT),
fixed unit-variance Gaussian Lloyd levels (2 and 3 bit), per-key RMS norm (f16).
K 34 B codes + 2 B norm; V 32 B codes + 2 B norm; **70 B**. This is the
calibration-free scalar reading of `2611.29092`; the paper's trellis state is not in
this arm.

- K-only 36 B: **13.711 / 55.59 / 92.76** odd (even 13.102, cos 0.983766); q4 K
  control 4.298 / 18.09 / 41.89.
- Joint 70 B: **22.701 / 57.84 / 93.64**; K + V 33233222 (76.06 B): **14.771 /
  55.92 / 93.20**; K + q4 V (108 B): 16.014 / 55.81 / 92.86.
- The K q4 + V 33233222 control (112.06 B) reproduces **6.179 / 21.20 / 41.74**
  exactly, so the harness is aligned.
- Gates: K-only mean <= 4.338, p99 <= 12.46, worst <= 42.99 -> **FAIL**;
  joint <= 6.179 / 21.20 / 41.74 -> **FAIL**. No engine shader; the cos gate
  0.99999 is also missed (0.9838).
- Term: the 2.125-bit K scalar after SRFT is **3.2x** the q4 mean; the 2-bit V adds.
  Next per the paper: the **trellis state** (TCQ) and **per-channel even-fit
  adaptation**; the 256-entry half4 LUT / block-8 lazy exp2 is a kernel detail, not
  the error. The measured K requirement remains **57 B** for this metric (3.56
  bits/dim), docs/kwriter.md §11.4.

#### TCQ result (4-state rate-1/2, 16 interleaved levels) `[M]`

The requested TCQ is implemented in `tcq_quant`/`viterbi_tcq`: a 4-state
rate-1/2 trellis over the 2-bit code, 16 interleaved levels, Viterbi encode,
per-channel even-key fit, same 34+2 B K / 32+2 B V = **70 B**. The odd-test
numbers (q4 K control 4.298 / 18.09 / 41.89; K q4+V40 6.179 / 21.20 / 41.74
reproduced):

- TCQ K-only 36 B: **10.145 / 52.60 / 83.84** (even 9.697, cos 0.990613),
  gain **3.57 points** mean over the fixed scalar SRFT (13.711).
- TCQ K + TCQ V 70 B: **14.863 / 54.67 / 84.53**; TCQ K + V40 76.06 B:
  **11.398 / 53.25 / 84.75**; TCQ K + q4 V 108 B is higher.
- Gates still **FAIL** (K-only 4.338/12.46/42.99; joint 6.179/21.20/41.74).
  The 57 B K9 K-only **3.484 / 17.00 / 27.40** passes mean/worst but not the
  12.46 p99; the **97 B K9 joint 5.501 / 20.36 / 27.34** passes the joint gate.
  The 2.125-bit K is at its rate-distortion floor; the next is the 3-bit
  **57 B K9 + V40**, not another 2-bit trellis. The 70 B cell has no quality
  claim.

## 3. V-exact floor (V replaced by exact) and the V contribution

All values `[M]`, odd.

| K arm | K-only mean | K-only p99 | K-only worst | joint mean | joint p99 | joint worst | V adds (mean/p99/worst) |
|---|---|---|---|---|---|---|---|
| K q4 | 4.298 | 18.09 | 41.89 | 6.179 | 21.20 | 41.74 | +1.88 / +3.11 / −0.15 |
| K 48 B | 5.494 | 28.71 | 42.07 | 7.224 | 29.16 | 42.40 | +1.73 / +0.45 / +0.33 |
| K 56 B | 4.882 | 28.50 | 54.69 | 6.749 | 28.50 | 55.24 | +1.87 / +0.00 / +0.55 |
| K 60 B | 4.620 | 26.97 | 51.20 | 6.534 | 27.34 | 51.67 | +1.91 / +0.36 / +0.47 |

The K floor carries the p99 at 48–60 B. V 33233222 alone (K exact) is
3.601 / 16.44 / 26.59 odd `[M]`, well inside the gate, so the failing tail is separable
from V. Note the K q4 row: V's +3.11 p99 there is the one case where V, not K, moves the
p99, because K q4's own tail (18.09) is already low.

## 4. Why the p99 fails: two keys, an inner-product bias, not magnitude

The failing rows are the same at every K budget: **t85/h5** and **t93/h5** (kv1), with
attention participation `1/Σw²` = 5.8 and 3.5 `[M]` (the 5th/25th percentile of the dump
is 1.1/18.4 `[M]`).

- Dense top-1 key for both rows is **3581**; the dense top-1/top-2 gap is 0.036 and
  0.152 `[M]`. Every K arm (48/56/60 B) ranks key **3582** first `[M]`.
- Score error at the dense top key: **−1.74 / −1.88 / −1.87** `[M]` (48/56/60 B) vs
  **−0.196** for q4 `[M]`.
- Key 3581 is not a coordinate outlier (|z|max 2.8, rms z 1.08 `[M]`) and is not among the
  worst-reconstructed keys (|δK| 3.34 vs the K48 per-key mean 3.57 `[M]`). What is special
  is the score: `|q·K|` at 3581 = 353 vs the row rms 104 `[M]` (3.4σ).
- The decisive number: `q·δK` at key 3581 = **−19.72** (K48) vs **−2.21** (q4) `[M]`,
  i.e. the per-channel Lloyd error is 24% aligned with q (q4: 5% `[M]`). The 48–60 B
  family's error is q-aligned at high-score keys, so the score bias survives more bits:
  the allocation is average-MSE-optimal and cannot see this alignment.

This is why the p99 is flat in bytes (28.7 → 28.5 → 27.0 `[M]`) while the mean improves
(5.49 → 4.88 → 4.62 `[M]`), and why the 56/60 B worst (54.7 / 51.2 `[M]`) can be worse than
48 B (42.1 `[M]`): those are single rows whose discrete code alignment changes, not a
monotone reconstruction term.

## 5. Packing spec for the passing cell (112.06 B)

**K = q4 blk32, 72.000 B/key/head.** Four 32-dim blocks per head; per block one f16 scale
+ 32 × 4-bit codes (18 B/block), the engine's existing layout. No per-head allocation;
K stays at q4.

**V = 2/3-bit per-head mix `33233222`, 40.063 B/key/head.** Per head:

| KV head | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| bits | 3 | 3 | 2 | 3 | 3 | 2 | 2 | 2 |
| code B | 48 | 48 | 32 | 48 | 48 | 32 | 32 | 32 |

Per-channel normalized Lloyd levels (8 levels at 3 bit, 4 at 2 bit) in the WHT basis
(`D H D / √128`, per-head seed), plus a per-channel table (8 B/chan, amortised: 128×8 B /
16160 = 0.063 B/key/head) and one 128×128 output-anchored decoder per head, folded into
`W_o` at read time. Codes: 40.000 B/key/head (128 dims × 2.5 bits average / 8), total
40.063 B.

**Total 112.063 B/key/head = 77.8% of the 144 B q4 pair `[P]`.**

## 6. Bytes and the 500K projection

Today: 144 B/key/layer, 72 layers, 5.12 GB at 500K (the brief's arithmetic `[P]`).
New = 5.12 × total/144 `[P]`.

| cell | total B `[M]` | % of 144 | 500K GB `[P]` | save GB `[P]` |
|---|---|---|---|---|
| K q4 + V 33233222 (passes) | 112.063 | 77.8% | 3.984 | 1.136 |
| K 48 B + V (fails p99) | 88.258 | 61.3% | 3.138 | 1.982 |
| K 56 B + V (fails p99,worst) | 96.312 | 66.9% | 3.424 | 1.696 |
| K 60 B + V (fails p99,worst) | 100.343 | 69.7% | 3.568 | 1.552 |

## 7. Which cell failed, and on which term

| cell | mean vs 8.139 | p99 vs 21.37 | worst vs 42.99 |
|---|---|---|---|
| K 48 B + V | 7.224 PASS `[M]` | 29.16 FAIL (+7.79) `[M]` | 42.40 PASS (margin 0.59; fails the 40.49 odd control) `[M]` |
| K 56 B + V | 6.749 PASS `[M]` | 28.50 FAIL (+7.13) `[M]` | 55.24 FAIL (+12.25) `[M]` |
| K 60 B + V | 6.534 PASS `[M]` | 27.34 FAIL (+5.97) `[M]` | 51.67 FAIL (+8.68) `[M]` |

The binding term is **p99 at every K budget**; the 2.5–3.75 bit/dim per-channel family
reduces the mean but not the ranking tail. K per-head bits chosen by the global greedy
`[M]`: 48 B = 407/399/376/387/417/339/392/355; 56 B = 467/466/441/442/487/406/454/421;
60 B = 497/490/470/485/520/443/483/452 (out of 384/448/480 per head).

## 8. Next representation (from the literature)

The measured failure is an **inner-product bias** at a few high-score keys (q·δK = −19.7
where |q||δK| = 80.7, i.e. 24% alignment `[M]`), not a vector-magnitude error. That is
exactly what *unbiased inner-product quantisation* addresses:

- **QJL** (Zandieh et al., 2024): a 1-bit JL transform of the residual gives
  `E[⟨q, k̂⟩] = ⟨q, k⟩` with variance controlled by the residual norm — designed for KV
  caches.
- **RaBitQ** (Gao & Long, SIGMOD 2024): 1 bit/dim after a random rotation plus a 1-bit
  correction, with a rigorous inner-product error bound; the extended-bits version is the
  natural 2–3-bit regime. It is built for MIPS, i.e. exactly top-key ranking.
- **KVQuant** (Hooper et al., NeurIPS 2024) dense-and-sparse: isolate the few high-score
  keys/coordinates into an exact sparse side channel — the complement for key 3581-class
  rows.

Concrete next cell: **48 B base + 1-bit JL sketch of the residual on the top-32 query
directions (32 bits = 4 B/head) = 52 B K + 40 B V = 92 B**; decode
`s = s_base + s_JL`. Gate: K-only p99 ≤ 20 at 52 B (now 28.7 at 48 B `[M]`), then
joint p99 ≤ 21.37 at 92 B `[P]`. If the JL sketch is applied to all 128 dims
(16 B/head, K 64 B, total 104 B) the variance bound is the RaBitQ one; the top-32 variant
is the cheap first test. Both are CPU-measurable on this dump before any engine work.

## 9. Reproduction

```
python scripts/kwriter_probe.py --stage cell    # V 33233222 + K 48/56/60, even fit / odd test
```

plus the diagnostics in `cell_rows.log` / `cell_flip.log` / `cell_outlier.log` /
`cell_delta.log` (scripts in the session temp, results copied here). The K and V tensors
are saved as float16 `k_cell{48,56,60}.npz`, `v25_33233222.npz`.

## 10. Honest notes

- The stated gate is all-96; the matched odd control is 8.118 / 20.02 / 40.49 `[M]`. The
  48 B cell's worst (42.40 `[M]`) passes the stated 42.99 but fails the matched 40.49.
- This V25 rebuild measures 3.285% `[M]` vs the vwriter's 3.304% `[M]`; the K q4 + V25
  joint here is 6.179 / 21.20 / 41.74 `[M]` vs the vwriter's 6.831 / 20.80 / 41.30 `[M]`.
  Both pass; the small differences are float32 and level-fit iteration count, not a
  different recipe.
- 500K GB uses the brief's 5.12 GB at 144 B/key and 72 layers; exact bytes are in §2/§6.
- Byte-convention correction: the previous report's K table cost (0.90 B) was summed over
  the 8 heads. The per-head table is 0.11 B, so that 32 B cell is 32.11 B/key/head, not
  32.90 B (total 64.17 B with V, not 64.96 B). The error numbers are unaffected; the
  earlier GB figure is 0.8 B/key optimistic. All cells in this document use per-head bytes.
- One layer (5), one prompt, 96 queries. The p99 is 12 rows out of 1152 (`[M]` 1% quantile),
  so it is a small-sample statistic: one flipped row moves it by ~0.5–1.0. The two rows
  identified in §4 are stable across all three K budgets, which is why this is treated as
  a mechanism rather than noise.



## 11. QJL / RaBitQ unbiased inner-product sketch - measured

**What was implemented.** A per-key sketch of the K base residual in the top-32
query-relevant directions `U32` (top eigenvectors of the even-fit softmax(2) metric `M`):
`z_j = U32^T (K_j - Kb_j)`, `n_j = ||z_j||`, and
- **1-bit QJL**: `s_hat = sqrt(pi/2) n_j/m (S q32)^T sign(S z_j)` with `S` a fixed 32x32
  Gaussian (seed only), m = 32;
- **2-bit RaBitQ**: `S_o` orthogonal (QR of S), `y = S_o z_j / n_j`, a 4-level per-dim
  Lloyd codebook, `s_hat = (S_o q32)^T (n_j yq)`.
Both estimators are linear in q, so the probe reads `K_eff = Kb + U32 S^T c` and runs the
ordinary attention pass; the only approximation is the sketch. Bytes per key per head:
**2 bit: 8 B signs + 1 B u8 norm + 0.016 B codebook = 9.02 B** (an f16 norm is 10.02 B);
**1 bit: 4 B signs + 2 B f16 norm = 6.0 B**. Per-layer constants (U32 128x32 f16 = 8 KiB,
S 32x32 f16 = 2 KiB, codebook 256 B per head) are 0.65 B/key at the dump's 16.2K keys and
0.021 B/key at 500K; they are counted separately below.

**Gate, stated before the numbers.** K-only p99 <= 20 at <= 52 B; then joint mean <= 8.139,
p99 <= 21.37, worst <= 42.99. Split: even fit / odd test (1152 rows); all values `[M]`.

### 11.1 Verdict: the 92 B cell fails p99; the first passing cell is 97.26 B

| cell (odd) | K B | V B | total | K-only mean/p99/worst | joint mean/p90/p99/worst | verdict |
|---|---|---|---|---|---|---|
| K q4 + V25 (reference) | 72.00 | 40.06 | 112.06 | 4.298 / 18.09 / 41.89 | 6.179 / 13.15 / 21.20 / 41.74 | PASS |
| K 42 B + RBQ2 u8 + V | 51.16 | 40.06 | **91.22** | 4.453 / **23.06** / 32.49 | 6.280 / 13.54 / **24.08** / 33.59 | mean OK, **p99 FAIL +2.71** |
| K 45 B + RBQ2 u8 + V | 54.18 | 40.06 | **94.24** | 3.931 / **19.75** / 31.01 | 5.876 / 12.93 / **21.88** / 30.91 | mean OK, **p99 FAIL +0.51** |
| K 48 B + RBQ2 u8 + V | 57.19 | 40.06 | **97.26** | 3.493 / **17.01** / 27.40 | **5.509 / 12.50 / 20.36 / 27.33** | **PASS** |
| K 48 B + RBQ2 f16 + V | 58.19 | 40.06 | 98.26 | 3.494 / 17.00 / 27.44 | 5.510 / 12.50 / 20.36 / 27.38 | PASS |
| K 45 B + QJL1 + V | 51.18 | 40.06 | 91.24 | 6.997 / **48.10** / 95.33 | 8.559 / 17.31 / **48.55** / 95.53 | **FAIL p99,worst** |
| K 48 B + QJL1 + V | 54.19 | 40.06 | 94.26 | 6.040 / **33.32** / 86.91 | 7.689 / 15.81 / **33.52** / 87.21 | **FAIL p99,worst** |

Bases with V exact for the same split `[M]`: 42 B 6.542 / 31.95 / 44.09; 45 B
5.979 / 30.73 / 40.90; 48 B 5.494 / 28.71 / 42.07; q4 4.298 / 18.09 / 41.89.
So the 2-bit sketch improves the K-only p99 by 8.9 (42 B), 11.0 (45 B), 11.7 (48 B) and
the K-only mean by 2.1 / 2.0 / 2.0 points. The 1-bit sketch is worse than the base on all
terms.

### 11.2 Why 1-bit fails and 2-bit works: bias vs variance at the failing key

At t85/h5, key 3581 (the row that set the p99 in section 4), 200 random `S` `[M]`:
`q.r32 = +14.39`, `q.r_perp = +5.33`, `q.r = +19.72` (q.K units); the base error is +19.72.

| estimator | mean over S | bias | std | measured error at the key |
|---|---|---|---|---|
| base (no sketch) | - | - | - | +19.72 |
| QJL 1-bit | +14.43 | **+0.04** | **7.32** | -1.60 (lucky draw) |
| RaBitQ 2-bit | +12.91 | -1.47 | **2.04** | +5.99 |

The 1-bit estimator is exactly unbiased, as designed, but its variance (7.32) is larger
than the base error at most keys: it converts a sparse, q-aligned bias into dense noise of
comparable size, which is why the p99/worst get worse (33.3/86.9 at 48 B). The 2-bit
estimator cuts the top-32 error 7x (14.39 -> ~2) and leaves the **perpendicular residual
(5.33, 27% of the error at this key)** as the floor; the measured 5.99 is 5.33 + SQ noise.
That perpendicular is outside `U32` and is not sketched - it is the wall.

### 11.3 Byte accounting (exact, per key per head)

| component | 48 B cell | 42 B cell |
|---|---|---|
| base codes | 48.00 | 42.00 |
| base codebook (16.2K amortised) | 0.19 | 0.16 |
| 32 x 2-bit signs | 8.00 | 8.00 |
| u8 residual norm | 1.00 | 1.00 |
| sketch codebook (32 x 4 x 2 B / 16160) | 0.016 | 0.016 |
| **per-key total** | **57.21** | **51.18** |
| per-layer U32 + S + codebook | 0.65 (16K) / 0.021 (500K) | same |
| **all-in** | **57.86 / 57.03** | **51.83 / 51.03** |

V 33233222 = 40.063 B (40.00 codes + 0.063 table at 16K; 40.00 at 500K). Joint all-in:
**97.9 B at 16K, 97.03 B at 500K** for the passing cell; 91.8 / 91.0 for the 92 B cell.

### 11.4 Packing spec for the first passing cell (97.03 B at 500K)

- **K, 57.03 B/key/head**: 48 B base (384 bits/head, per-head allocation
  407/399/376/387/417/339/392/355 `[M]`, C+alpha M eigenbasis, per-channel Lloyd levels,
  0.006 B table at 500K) + 32 dims x 2-bit RaBitQ signs (8 B) + u8 residual norm (1 B) +
  0.016 B codebook + 0.021 B per-layer constants (U32 8 KiB, S 2 KiB, codebook 256 B per
  head; S is seed-generated if the engine prefers zero bytes).
- **V, 40.00 B/key/head**: per-head 2/3-bit mix 33233222 (48/48/32/48/48/32/32/32 B),
  WHT per-channel Lloyd, w1-weighted output-anchored decoder folded into `W_o`.
- **Total 97.03 B = 67.4% of 144**; at 500K x 72 layers **3.45 GB, save 1.67 GB** `[P]`.
- Read: `s = s_base + (S U32^T q)^T (n y2)`; the q-side 32-dim projection is computed once
  per query per head. Cost is +32 MACs per score on top of the 128-dim base dot (~25%),
  and +9 B/key of storage. The base read path is unchanged.

### 11.5 If 52 B is a hard cap: next representation

The 52 B cell is 2.71 p99 points short (24.08 vs 21.37) and the 54.2 B cell is 0.51 short;
the missing term is the perpendicular residual, not the sketch. A sparse exact side channel
for the critical keys (KVQuant dense-and-sparse) was measured to be unattractive here: the
top-1 keys are not concentrated (626 unique among the 576 even rows, the even top-1 union
covers 56.0% of the odd top-1 keys, and covering them costs ~9.5 B/key `[M]`), so it cannot
be a cheap tail fix.

Next representation: **two-plane RaBitQ with a joint base/sketch allocation** - the 2-bit
sketch is a 0.34x variance multiplier on the top-32, equivalent to ~1.5 base bits; the base
allocation should therefore move ~1.5 bits/channel from `U32` to the 96-dim complement
(the current M-weighted allocation does the opposite, redundantly). This was implemented as
the `swalloc` arm (base lambda downweighted by 0.884 x overlap with `U32`) and measured
`[M]`: it is **worse** - 42 B swalloc + RBQ2 gives 4.395 / 24.06 / 37.02 K-only (vs
4.453 / 23.06 / 32.49) and 6.259 / 24.97 / 37.03 joint (vs 6.280 / 24.08 / 33.59); 45 B
swalloc gives 3.825 / 21.96 / 40.36 K-only (vs 3.931 / 19.75 / 31.01) and
5.801 / 22.72 / 39.77 joint (vs 5.876 / 21.88 / 30.91). Spending the bits on the
complement does reduce the perpendicular, but it coarsens the top-32 residual and the SQ
error scales with it; the worst rows get worse. The joint allocation is not the fix.

The measured requirement is **57 B for K (3.56 bits/dim effective)**: the 97.26 B cell in
11.4 is the one to ship. If 52 B is a hard cap, the remaining 3 p99 points need the
perpendicular reduced *without* coarsening the top-32 - e.g. a Palu-style low-rank latent
on the residual covariance at the same bytes, or a 2-bit second plane on the next 32 dims
at a 35 B base (untested; the measured slope is ~1.7 p99 per 3 B).

## 12. The exact attention-output V decoder: clean split, corrected key map — 6.402/21.02/39.86 at 112.06 B

Written 2026-12-03, CPU only. Harness: `scripts/kwriter_probe.py --stage dec --arm v`
(module `scripts/decv_probe.py`); packing round trip: `scripts/decv_pack.py`.
Raw: `results/raw/decv/decv_run.log`, `decv.csv`, `extra/decv.csv`, `decv_pack.log`,
`decv_partial.npz`, `v40clean-16k-l5.npz`. All values `[M]` unless labelled.

### 12.1 Two corrections that change the earlier numbers

**(a) The engine q4 rows are key-shifted by +14 against the dump.** Nearest-neighbour
over 64 file rows finds file row t = dump row t+14 with 100% agreement (the engine prompt
drops 14 tokens after position 0). The same q4 K rows measured against the dump without
that map give K-only 64.700% / joint 32.722%; with the map they give **5.222%** K-only and
**8.687%** joint (80 B K + 80 B V). The 32.722 in `docs/k9-apply.md` §4 and the 40.549
K9C2 joint were both measured on the shifted source; they are alignment artifacts, not V
quality [M].

**(b) `probe_eval.py` / `attn_err.py` read the K9 V decoder transposed.** `k9-convert`
writes `vdec[c*HD+d]` (code channel c, out dim d) and its own `verify_k9` reads
`vdec[c*HD+d]`; the probe does `u @ vdec[h].T`. With the writer's layout and the key map,
the K9 container reads V-only **10.278%** (not 20.84%) and joint 12.735% (not 22.48%),
and its **K-only is 6.596%** vs q4's 4.304% (72 B) / 5.222% (80 B) — the K9 K is 1.4–2.3
points *worse*, not 1.2 better. The k9-apply §4/§5 conclusion ("K map validated, residual
is the V decoder") is withdrawn; both arms were on the shifted source and the V read was
transposed.

### 12.2 The decoder families, 8 KV heads, odd test (1152 rows)

V container unchanged: per-channel Lloyd in the WHT basis, per-head 2/3-bit `33233222`,
**40.000 B codes + 0.0951 B level table** at 16,160 keys = 40.095 B/key/head (40.003 at
500K). Only the 128x128 decoder `Vhat = b + U A` changes. Three fits, ridge-anchored
normal equation 129x129 per head (`fit_dec_anchor`, CG/ridge), anchor = per-key w1 fit:

* `denseW`: `min sum_r ||W_r(b+UA) - O_r||^2/nrm_r^2` with W from the f16 K, target dense
  (this is the V40 recipe, minus the CD loop);
* `q72W`: same, but W is the softmax of the **72 B q4 K** the engine will read (the
  exact attention-output decoder);
* `cd`: the V40 encode loop (2 rounds x 3 CD sweeps, w1 anchor) on either W.

| arm | V-only | joint + K q4 72B (odd) | p90 | p99 | worst | B |
|---|---|---|---|---|---|---|
| q4 V (no container, K exact) | 6.177 | — | — | 22.06 | 34.96 | 72 |
| K q4 72B + V q4 (144 B control) | — | 8.143 | 14.12 | 27.22 | 41.81 | 144 |
| K q4 80B + V q4 (engine rows) | — | 8.687 | 15.36 | 30.75 | 45.78 | 152 |
| perkey (K9 converter math) | 6.396 | 8.291 | 15.57 | 24.96 | 42.13 | 112.06 |
| denseW.1 | 5.537 | 7.619 | 15.70 | 23.50 | 41.76 | 112.06 |
| **q72W.1** | 6.612 | **7.227** | 15.69 | 22.84 | **38.27** | 112.06 |
| q80W.1 | 6.948 | 7.785 | 15.81 | 22.79 | 37.92 | 112.06 |
| denseW.1cd (clean rows) | 4.432 | 6.831 | 14.36 | 20.80 | 41.31 | 112.06 |
| denseW.1cd mu0.03 | 4.411 | 6.816 | 14.52 | 21.94 | 41.53 | 112.06 |
| **cd_q72W.1** (CD on dense W, final A refit through q72 W) | 5.667 | **6.402** | 14.13 | **21.02** | **39.86** | 112.06 |

Gate, stated before these numbers: joint <= 6.179 / 21.20 / 41.74 **and** <= the q4 cell.
`cd_q72W.1`: mean 6.402 **FAIL +0.22**; p99 21.02 PASS -0.18; worst 39.86 PASS -1.88; vs
the q4 cell (8.143/27.22/41.81) PASS all three (-1.74/-6.20/-1.95) at 112.06 B vs 144 B.
`denseW.1cd`: mean 6.831 FAIL +0.65, p99 20.80 PASS, worst 41.31 PASS, vs q4 PASS all.
Without CD, `q72W.1` beats `denseW.1` on all three joint terms at identical bytes
(-0.39 mean, -0.66 p99, -3.49 worst): fitting the decoder through the read-time K weights
is a real, zero-byte gain. The per-head pattern (cd_q72W.1 fit, odd): 4.0 / 10.8 / 4.9 /
10.1 / 5.4 / 4.8 / 8.2 / 3.0 — the mean is carried by kv1/kv3/kv6.

### 12.3 The published 6.179 is 0.65 optimistic: a row-mask/axis bug in `--stage cell`

`cell.csv`'s V25 anchor uses `rm_even = rows_of(even)` = `repeat(even, 3)`, which is the
**token-major** row mask, but applies it to `Wq = weights_h(h).transpose(1,0,2)` — a
**j3-major** matrix. The selected 96 rows are therefore tokens 0,1,2,6,7,8,... of each
j3, i.e. they include odd tokens (token 1 is odd). The same recipe refitted on the clean
144 even-token rows (all 3 query heads) measures **6.831/20.80/41.31**, 0.65 worse on the
mean and 0.40/0.43 better on p99/worst. V-only all-96 is 3.305 vs V40's 3.285, so the
codes/levels are otherwise identical; the whole gap is the anchor row set. Treat 6.179 as
an in-sample number, not a held-out one. The shipped container is unaffected (it is fitted
on real queries at serve time); only the *reported* cell is affected.

### 12.4 Packing round trip (the fold)

`scripts/decv_pack.py` writes `results/raw/decv/v40clean-16k-l5.npz`: per head the V40
bit-plane codes (40.000 B), `lv` 128x2^b f16 normalised, `b` 128 f32, `A` 128x128 f16
(row = out dim, col = code channel), and decodes **from those bytes**:

| from bytes | V-only | joint + K q4 72B | p90 | p99 | worst |
|---|---|---|---|---|---|
| cd_q72W.1 | 5.667 | **6.402** | 14.13 | 21.02 | 39.86 |

Identical to the in-memory arm to 3 decimals. Read: `y_i = b_i + sum_d A[i][d] lv[d][code_d]`
= `b + (sum_key w_key u_key) A^T`. `A`+`b` = 33,280 B/head and replace the V40 `A`/`b`
exactly — **zero added KV bytes**; they are layer weights read once per token (258 KiB per
layer, 18.6 MB/token over 72 layers), like the K writer map.
