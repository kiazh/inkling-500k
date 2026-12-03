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

Reference all-96 means for the same arms: 8.139 / 5.957 / 6.733 / 6.279 / 6.082 `[M]`
(the odd test is the conservative number).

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
