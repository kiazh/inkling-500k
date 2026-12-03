# Hot/cold KV split at layer 5: the per-query oracle passes, the static shape does not

Status: CPU-only analysis, 2026-12-03. **No GPU job, no build, no Rust source edit,
no commit.** Scope: the 16K dump (`results/raw/kv16-16k/dump`, layer 5, 96 query
tokens, 16,160 valid keys, 8 KV heads, 24 query heads, 128 dims, f16 K/V). The 16K QA
is **not** run here; every number is the analyzer metric of `scripts/oscar_probe.py`,
which reproduces the Rust analyzer q4 joint 8.139% / q2 35.065% exactly.

Tags: **[M]** measured (raw log cited), **[A]** arithmetic from a measured number,
**[P]** projection, **[S]** speculative.

Artifacts: `results/raw/hotcold/run.log` (main, 102 lines), `run-v1.log` (first pass,
same numbers, fewer arms), `hotcold.csv` (59 rows), `scripts/hotcold_probe.py`.
Command:
`C:\Users\kiash\machina\.venv\Scripts\python.exe -u scripts/hotcold_probe.py --dump results/raw/kv16-16k/dump --out results/raw/hotcold`

---

## 0. Verdict

1. **The per-query oracle passes the q4 gate.** q4 hot rows on the top h% of keys per
   (query token, KV head), 2-bit per-channel cold tail (K native, V WHT), gives
   **7.487% mean / 19.52 p99 / 40.98 worst at h=5%** (68.1 B/key) and 7.608 / 21.24 /
   40.93 at h=2% (65.7 B) [M]. Against the pre-registered constants (8.139 / 21.37 /
   42.99) all three pass from h=2 up. Against the matched odd-token q4 control
   (8.118 / 20.02 / 40.49) the mean is 0.63 points better, p99 is 0.50 better, and the
   worst cell is a tie (+0.49) [M].
2. **The static hot set — the only shape that can be stored without duplicating the
   cache — fails at every measured fraction up to 70%.** Best static ranking (mean cold-V error
   energy over even queries, evaluated on odd): **11.734 / 42.98 / 105.33 at h=5%**
   (68.1 B), 9.308 / 36.32 / 51.39 at h=20% (80.1 B), 8.415 / 27.26 / 50.68 at h=50%
   (104.1 B), 8.232 / 25.88 / 43.90 at h=70% (120.0 B) [M]. The first measured static
   point that passes is **h=90%: 8.134 / 20.83 / 40.49 at 136.0 B** — i.e. 8 B/key
   cheaper than q4, not 76-92 B cheaper [M/A].
3. **The binding term is selection, not precision.** At h=20% the static set with
   **exact f16 hot rows** still gives 4.877% mean but **p99 35.99 / worst 51.93**
   (153.7 B) [M]. Making the hot rows exact cannot fix the tail; the tail is the keys
   the static list does not contain. The per-(query,head) recall of the static h=5%
   set is **p10 1.4%, p50 83.5%, mean 65.1%** of the cold-V error energy; the oracle at
   h=5 covers **p10 97.9%, min 89.8%** [M].
4. **The 2.8-2.9 GB/token arm is not supported.** The oracle prize is real (68.1 B at
   q4 parity, -2.94 GB/token vs the engine's 160 B cell) but it needs a high-precision
   row for *every* key, because any key can be hot for some query. Storing q4+q2 for
   all keys is 208 B/key, worse than q4's 144-160 B; a 2-bit residual plane is 192 B,
   still worse [A]. The per-query set is an upper bound, not a byte plan.
5. **The pre-registered kill criterion fires** ("static >2 points worse than the oracle
   at the same h"): +4.25 at h=5 (11.734 vs 7.487), +2.94 at h=10, +1.53 at h=20 (but
   h=20 fails the gate anyway). The arm is closed as a 68-72 B deployable shape.
6. **What the data points to instead:** the error is *query-localized*. The next attack
   must be query-side — the **V-writer map with a w-weighted loss** (arm c/d), whose
   target this run sharpens: the top 1/8/32 keys per query carry 72.8 / 86.1 / 92.0% of
   the cold-V output error energy [M]. A uniform-MSE fit spends most of its capacity on
   keys that carry <8% of the error. A query-weighted channel boost is the parallel
   cheap arm.

---

## 1. Protocol

**Instrument.** `scripts/hotcold_probe.py`, numpy only, imports the dump reader,
metric, q4_0 dequant, per-channel fit and xorshift WHT from `scripts/oscar_probe.py`.
The metric is the Rust analyzer's: per (token, head) `rel_err = ||out-dense|| /
||dense||`, then mean / p90 / p99 / worst over the (token, head) cells, where
`out = sum_j w_j v_j / sum_j w_j` over the valid keys and `dense` is the f16 K/V pass.

**Cold tail.** Per-channel 2-bit fit (mu, rms, a, b; 4 levels `{-b,-a,+a,+b}*rms+mu`),
K in the native basis, V in the per-head WHT basis and un-rotated after accumulation.
The codebook is fit on **even key rows only** (8,080 of 16,160); the odd-key V
reconstruction is **0.2920** (29.2%), matching the prior q2+WHT 0.2922 [M]. Bytes:
32.06 B/tensor, 64.13 B joint (codes + 1 KB/head table amortised over 16,160 keys).

**Hot rows.** q4_0 blk32, 72 B/tensor (the oscar q4 control), or exact f16 in the
ceiling arm. The hot rows are the *same* K/V rows the dense pass uses; only their
precision changes.

**Hot sets.**
- `oracle-werr`: per (query token, KV head), top h% of the **valid** keys by
  `sum_a w[a,j]^2 * ||Vcold[j]-V[j]||^2`, the measured cold-V error energy. The 3
  query heads of a KV head share one mask (they share the same K/V rows).
- `oracle-wv`: same but `sum_a w[a,j]^2 * ||V[j]||^2` (the `|w|*||v||` form).
- `oracle-wv-cold`: same ranking computed with the **cold-pass** softmax weights — the
  ranking a two-pass kernel could actually compute.
- `static`: one list per KV head, top h% by mean attention mass over the **even**
  queries. `static-werr`: top h% by mean cold-V error energy over even queries.
  `static-maxmass` / `static-maxwerr`: max (not mean) over even queries.
- `random`: same size, fixed RNG, control.

**Held-out split.** Hot/static selection uses the 48 even query tokens; the metric is
reported on the 48 odd query tokens (n=1,152 cells). The cold codebook is fit on even
key rows. The "all" rows (n=2,304) are shown only for comparison with the published
8.139 / 21.37 / 42.99 constants.

**Correctness gate.** The oracle path (cold logits + hot corrections + two-part V
sum) must equal `attn_pass` on the same mask. On the static h=5% mask:
`attn_pass` 10.437202034%, oracle path 10.437202034%, max |Δ| 3.3e-13 [M]. So the
oracle is the same metric, not a different computation.

**Controls.** q4 uniform all-96 reproduces **8.139 / 21.37 / 42.99** exactly; the odd
subset is 8.118 / 20.02 / 40.49. Cold-only (K q2 per-channel, V q2 WHT) is
**17.563 / 52.13 / 99.04** on odd, 17.399 / 53.59 / 99.04 on all — 0.07 points below
the published (c') 17.473 because K stays native instead of WHT [M].

---

## 2. The oracle: the shape works

Odd tokens (n=1,152), hot = q4, cold = q2 per-channel (K native, V WHT), bytes are
joint hot+cold per key per head:

| arm | B/key | mean % | p99 | worst | gate |
|---|---:|---:|---:|---:|---|
| oracle-werr h=1% | 64.9 | 7.919 | 22.05 | 40.58 | p99 fails by 0.68 |
| oracle-werr h=2% | 65.7 | **7.608** | **21.24** | **40.93** | pass (p99 margin 0.13) |
| oracle-werr h=5% | 68.1 | **7.487** | **19.52** | **40.98** | pass |
| oracle-werr h=10% | 72.1 | **7.582** | **19.46** | **40.86** | pass |
| oracle-werr h=20% | 80.1 | **7.783** | **20.05** | **40.73** | pass |
| oracle-wv h=5% | 68.1 | 7.505 | 19.54 | 40.98 | pass |
| oracle-wv-cold h=5% | 68.1 | 7.763 | 21.10 | 46.05 | worst fails |
| oracle-wv-cold h=10% | 72.1 | 7.616 | 20.42 | 40.51 | pass |
| q4 uniform (odd control) | 144.0 | 8.118 | 20.02 | 40.49 | — |
| cold only h=0 (odd) | 64.1 | 17.563 | 52.13 | 99.04 | — |

**Readings.**

- The mean is flat from h=2 to h=20 (7.49-7.78). The h=5 minimum (7.487) is consistent
  with the top keys being exact enough that the cold tail is nearly free, without yet
  paying the q4 error on so many rows that it dominates [S]. The oracle is at **q4
  parity, not a step below**: the mean is 0.63 points better than uniform q4, but the
  worst cell is a tie (40.98 vs 40.49), and the error floor is the q4 error on the hot
  rows.
- The ranking signal barely matters: `werr` and `wv` differ by ≤0.02 points at every
  h. The cold-weight ranking costs 0.28 points at h=5 and a worse tail (46.05 vs
  40.98); h=10 recovers it. A two-pass kernel that ranks on the cold scores is
  feasible quality-wise, but see §5 for why it cannot save bytes.
- The f16-hot ceiling is far below q4: **1.206% at h=5, 2.137% at h=2, 2.978% at h=1**
  (86.5 / 73.1 / 68.6 B) [M]. So with exact top-key rows the cold 2-bit tail costs
  ~1.2%, and the gap between the f16-hot 1.21% and the q4-hot 7.49% is entirely the
  **q4 error on the hot rows**. The oracle's floor is set by the hot precision, not
  the cold tail.
- h=1 is the first miss (p99 22.05 > 21.37), so the oracle's byte minimum at the gate
  is between 1% and 2%.

---

## 3. The static set: fails every measured h <= 70%, first pass at h=90% (i.e. q4)

Odd tokens, best static ranking (`static-werr`, mean cold-V error energy over even
queries), hot = q4:

| h | B/key | mean % | p99 | worst | gate |
|---:|---:|---:|---:|---:|---|
| 2% | 65.7 | 13.208 | 48.78 | 105.39 | fail |
| 5% | 68.1 | 11.734 | 42.98 | 105.33 | fail |
| 10% | 72.1 | 10.517 | 41.15 | 56.91 | fail |
| 20% | 80.1 | 9.308 | 36.32 | 51.39 | fail |
| 30% | 88.1 | 8.878 | 34.86 | 51.52 | fail |
| 50% | 104.1 | 8.415 | 27.26 | 50.68 | fail (mean +0.28, p99 +5.9, worst +7.7) |
| 70% | 120.0 | 8.232 | 25.88 | 43.90 | fail (mean +0.09, p99 +4.5, worst +0.9) |
| 90% | 136.0 | **8.134** | **20.83** | **40.49** | pass (8 B/key cheaper than q4) |

The mean-attention static set is worse at every h (5%: 12.140 / 47.13 / 105.36; 50%:
8.563 / 28.21 / 50.84) [M]. The max-coverage variants are the best static attempts and
still fail: `static-maxwerr` 5% 11.663 / 42.97 / 104.75, 20% 9.266 / 36.35 / 51.42,
50% 8.424 / 28.96 / 50.51 [M].

Bytes in this table are hot+cold only; the hot-set index adds 0.125 B/key (bitmap) to
3.7 B/key (sorted list at h=90), tabulated in §5.

**The pass at h=90 is not the arm.** It is uniform q4 on 90% of the keys with an 8 B
discount; mean 8.134 vs q4's 8.139 is a tie, and the tail is the q4 tail. Against the
engine's 160 B cell (the q4 row is 80 B/tensor, 8 B of it never read,
`docs/attn-bytes-audit.md`) the h=90 pack is 150.4 B if the hot rows keep the engine
layout — 9.6 B/key, **-0.31 GB/token, ~1.3 ms** [A]. It is dominated by every other
open arm and is not worth a new kernel.

**The gate comparison, stated exactly.** The pre-registered gate is on the all-96 q4
constants (8.139 / 21.37 / 42.99). The oracle at h=2 passes with a p99 margin of 0.13
points; h=5 passes with margins 0.65 / 1.85 / 2.01. The static h=5 fails by +3.60 /
+21.61 / +62.34. The matched odd q4 control is 8.118 / 20.02 / 40.49; against it the
oracle h=5 is -0.63 mean, -0.50 p99, +0.49 worst (a tie on the single worst cell), and
the static h=5 is +3.62 / +22.96 / +64.84 [M/A].

**Relation to the committed cut.** Commit `1c54295` (06:43) committed a 44-row
intermediate cut of this same run and quoted "hot/cold best 9.57/36.3/104.8". That is
the `static h=10% [all]` row (9.568 / 36.28 / 104.76), where the static list was
selected on **all 96 queries and then evaluated on all 96** — the selection saw the
evaluation queries. The held-out odd-token number for that row is
**10.932 / 41.74 / 104.76**, and the honest static comparison is
11.734 at h=5 / 9.308 at h=20. This report's 58-row CSV and 102-line log supersede the
committed cut; the committed `run.log` was 0 bytes, this one is the full log.

---

## 4. Why the static set fails: the error is query-localized

The concentration is even stronger than the brief assumed. Measured on the cold-V
error with the dense weights: **top-1 key 72.8%, top-8 86.1%, top-32 92.0%** of the
output error energy [M]. (The brief's 52.6% / 70.1% do not reproduce from the current
`results/raw/oscar/run.log` §E, which gives 0.729 / 0.862 for q2 coord+WHT; the current
log and this run agree to 0.001. The concentration is stronger, not weaker.)

But the concentration is **per query**. The per-(query,head) recall of the static
`static-werr` set over odd tokens:

| h | p10 | p50 | mean | oracle-werr p10 (same h) |
|---:|---:|---:|---:|---:|
| 5% | **1.4%** | 83.5% | 65.1% | 97.9% |
| 10% | **7.0%** | 93.3% | 74.7% | 99.2% |
| 20% | 40.3% | 97.9% | 85.2% | — |
| 50% | 91.4% | 99.8% | 95.8% | — |
| 70% | 99.1% | 100.0% | 98.5% | — |
| 90% | 100.0% | 100.0% | 99.6% | — |

The median query is covered at h=5 (83.5%), but the 10th-percentile cell gets **1.4%**
— and those are exactly the cells that set p99 and worst. The static mean error is the
average of a bimodal population: queries whose top keys are in the list (near-q4) and
queries whose top keys are not (near-cold). This is why adding hot rows at q4 lowers
the mean slowly but leaves a 105% worst cell at h=5 and a 51% worst cell at h=20.

**Precision cannot fix it.** Static-maxwerr with **exact f16** hot rows:

| h | B/key | mean | p99 | worst |
|---:|---:|---:|---:|---:|
| 5% | 86.5 | 9.204 | 44.34 | 98.22 |
| 10% | 108.9 | 7.114 | 39.07 | 51.55 |
| 20% | 153.7 | 4.877 | 35.99 | 51.93 |

At h=10-20 the mean is far below q4, but p99 is 1.8-2.0x q4's and the worst cell is
~1.3x. The tail is the unlisted keys, and no hot-row precision touches them.

**Side diagnosis.** Static h=5 with only K hot: 14.722 / 47.91 / 101.33; only V hot:
15.698 / 51.91 / 96.31 (cold-only 17.563 / 52.13 / 99.04). Both sides contribute; the
static set is not failing on one tensor.

**The random control** is 17.06 / 51.94 / 127.14 at h=5 — barely below cold-only. The
static gain is real (5.8 points at h=5) but it is a *mean* gain, and the gate's tail is
untouched.

---

## 5. Bytes, index, and why the oracle is not a byte plan

Byte convention: per key per head, joint K+V. q4_0 = 72 B/tensor (144 joint, the
analyzer control); the engine's q4 cell is 80 B/tensor (160 joint,
`docs/attn-bytes-audit.md`); cold per-channel 2-bit = 32.06 B/tensor (64.13 joint).

| h | hot q4 | cold q2 | index | read B/key | GB/token | vs 160 B | vs 144 B |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2% | 2.88 | 62.84 | 0.21 | 65.93 | 2.11 | -3.01 | -2.50 |
| 5% | 7.20 | 60.92 | 0.33 | 68.45 | 2.19 | **-2.93** | -2.42 |
| 10% | 14.40 | 57.71 | 0.53 | 72.64 | 2.32 | -2.80 | -2.29 |
| 20% | 28.80 | 51.30 | 0.93 | 81.03 | 2.59 | -2.53 | -2.02 |
| 50% | 72.00 | 32.06 | 2.13 | 106.19 | 3.40 | -1.72 | -1.21 |
| 90% | 129.60 | 6.41 | 3.73 | 139.74 | 4.47 | -0.65 | -0.14 |

Index: a 1-bit hot bitmap per (layer, head) is N/8 B = **0.125 B/key** at any h; if the
kernel needs a sorted hot list instead, add 4h B/key (0.2 B at h=5, 3.6 B at h=90).
The table uses bitmap + sorted list. At h=5 the index is 0.5% of the read; at h=90 it
eats 46% of the 8 B saving (which is why the h=90 pack is 139.7 B with the list and
136.1 B with the bitmap alone).

**Cold at the brief's 40 B/tensor.** If the cold tail is q2 blk32 (40 B/tensor, 80 B
joint) instead of the per-channel 32 B, h=5 is 0.05*144 + 0.95*80 = 83.2 B →
2.66 GB, -2.46 GB vs 160 B. Quality is worse: the q2 blk32 joint is 26.8-35.1% vs
17.4% per-channel, so the hot fraction would have to be larger. Not measured here;
the measured cold is the per-channel 32 B.

**Why the per-query hot set cannot be stored.** Every key can be hot for some query.
To serve an arbitrary query's top-h% at q4 you must keep a q4 copy of *all* keys plus
the q2 cache: 144 + 64 = **208 B/key**, worse than q4's 144-160. A 2-bit residual plane
for all keys is 32 + 32 + 32 = 96 B/tensor (192 B joint), still worse than q4, and the
measured mixed-plane quality is far below q4 (K mixed m=64 full second plane: 9.657%
K-only vs q4's 4.338%, `results/raw/oscar/oscar.csv`) [M]. So the per-query oracle is
an upper bound on quality, not a deployable byte plan. This is the exact reason the
static set is the only buildable shape, and it is the shape that fails.

The **storage** is the binding constraint, not the selector scan: even a free selector
would need the high-precision row to exist. A static partition is the only way to make
the high-precision rows cost h% of the cache; a per-query partition costs 100%.

---

## 6. Engine change and container (what would be built, and why not to build it)

The only static point that passes is h=90 at 136-140 B. The container it implies is a
two-stream KV cache; the same container at h=5 is what the arm wanted, and it is
measured to fail. Spec, for the record:

1. **Hot stream** per (layer, KV head): compact q4_0 rows in key order, `h*N` rows,
   72 B/tensor (or the engine's 80 B cell). **Cold stream**: compact q2 per-channel
   codes, `(1-h)*N` rows, 32 B/tensor + a 1 KB/head LUT (4 f16 levels x 128 channels).
   Cold V is stored in the per-head WHT basis; cold K is native.
2. **Index**: one bitmap of N bits per (layer, head), 0.125 B/key, plus an optional
   sorted u32 hot list. Packed at prefill from a 96-query calibration pass over the
   f16 cache: per key, `sum_a w^2 ||Q2(v)-v||^2` averaged over the calibration queries;
   top h per head. This is exactly `static-werr`.
3. **Reader**: two-segment online softmax, no merge in the math:
   `m = max(m_hot, m_cold)`, `Z = Z_hot + Z_cold`, `o = (o_hot + o_cold)/Z`. The hot
   segment recomputes its scores at q4; the cold segment uses the q2 LUT. The key
   position for the bias term comes from the hot/cold lists. Cold V accumulates in the
   rotated basis; one `R^T` per output vector (128x128, 16K mults/head/query).
4. **Decode appends**: the static list is frozen at prefill; new tokens need a policy
   (a recency q4 window that is demoted at rebalance). Untested, and a real complexity
   for a 500K stream.
5. **First build step (if it were built):** a CPU packer + reference reader on the
   layer-5 dump that reproduces `static-werr h=5 = 11.734%` and `h=90 = 8.134%`
   bit-exactly from the packed bytes (the exactness gate used here). Only then the
   engine kernel. **Do not start the kernel for h=5:** it is 3.60 points over the gate;
   the h=90 version is -0.31 to -0.65 GB/token for 3-5 engineer-days and is dominated.

**Compute caveat for the cold q2.** The per-channel 2-bit decode is not free: 128
table lookups per key per KV head (or a sign/level select + FMA), vs ~64 nibble
extracts for q4. At 500K keys x 8 KV heads x 8 visits that is 32M key rows and
**4.1G LUT lookups per token**, on top of the 12.3G score FMAs (24 query heads x
500K keys x 8 visits x 128 dims). The q4 path does the same FMAs and ~2G nibble
extracts, but no shared-memory LUT traffic. The byte saving is 12.2 ms at 241 GB/s;
the decode could eat a material part of it. The engine has a q2_0 path for expert
weights but no per-channel KV LUT path; this is a new kernel, and the 3-5 engineer-day
estimate is optimistic if the LUT binds.

---

## 7. What the result changes: the next attack

The hot/cold experiment answers its question and redirects the arm:

1. **N1 (direct next): V-writer map with a w-weighted loss.** The per-head linear map
   `C` folded into `W_v` (arm c/d) is query-aware at zero read cost — the only place
   the query-localized error can be attacked without storing a high-precision copy of
   every key. This run gives the loss the hot/cold data was missing: weight each key's
   V reconstruction by the attention weight, because the top 1/8/32 keys carry 72.8 /
   86.1 / 92.0% of the error energy. A uniform MSE spends its capacity on the tail.
   Gate: V-only ≤6.2%, joint ≤8.1%, p99 ≤21.4. The new top-key target comes from this
   run: the V q2 reconstruction is 29.2% vs q4's 12.1% (2.4x), and the oracle at h=5
   with exact hot rows is 1.206% vs 7.487% with q4 hot rows, so the map must roughly
   halve the RMS V error on each query's top-5% keys to reach q4 parity there. Cost
   2-3 CPU-days.
2. **N2 (parallel, cheap): query-weighted channel boost.** Rank V channels by
   `sum_t w^2 (Q2(v)-v)^2` per channel and boost the top m to 4-bit/f16; the existing
   V mixed rows ranked by residual energy were flat (11.56 -> 11.25% at +2 B), so the
   ranking is the change. K is the local proof (q2 + 2 outliers: 7.724% K-only at
   51.2 B vs q2 12.04%, `docs/methodology-sweep.md`). Gate joint ≤8.1%; 68-80 B.
3. **What would revive hot/cold:** a static selector with p10 recall ≥95% at h≤10, or a
   per-query high-precision row that costs <64 B/key to store for all keys. Neither is
   observed: p10 recall is 1.4% at h=5 and 7.0% at h=10, and the cheapest full-key
   high-precision copy is +144 B/key. A learned per-key "future attention" predictor is
   the only static route; the p10 gap says mean/max statistics are far from it [S].
4. **Do not** read the oracle pass as a licence to build. It is a statement about what
   per-query selection could buy (68 B at q4 parity, or 73 B at 2.1% with f16 hot
   rows), not about what a static cache can buy.

---

## 8. Raw evidence

- `results/raw/hotcold/run.log` — main run, 102 lines, all arms, 1718 s wall (the
  per-arm timings are noisy on this box: identical arithmetic took 1.6-258.7 s across
  runs; the error numbers are deterministic and match `run-v1.log` to 3 decimals).
- `results/raw/hotcold/run-v1.log` — first pass, same controls/oracle, fewer static arms.
- `results/raw/hotcold/hotcold.csv` — 58 data rows + header, columns
  tag/mode/frac/mean/p90/p99/worst/n/cold_bytes/hot_bytes/note.
- `results/raw/oscar/oscar.csv`, `run.log` — q4 8.139 / q2 35.065 controls, §E
  concentration 0.729/0.862, V q2+WHT recon 0.2922.
- `results/raw/kv16-16k/dump` — layer 5 f16 K/V, 96 queries, 16,160 keys.
- `docs/attn-bytes-audit.md` — engine q4 cell 80 B/tensor (8 B never read), 5.12 GB
  read at 500K.
- `results/raw/kv-qat/report.md` §4f — the arm this report tests (68-72 B, P 0.20).
- `docs/methodology-sweep.md` — K q2 + 2 outliers 7.724% at 51.2 B.
- `docs/kv-sparse-engine.md` §9.3 — document vs answer query covariance cosine
  0.03-0.16 (the static set's cross-regime risk, not tested here).

---

## 9. Non-claims

- No 16K QA was run; this is the analyzer output-error metric, not the decision gate.
  The QA gate is a margin gate and has failed arms that reconstructed better
  (WHT q4: 4.23% output, 6/10 QA), so a passing analyzer is necessary, not sufficient.
- No 500K quality or speed; the GB/token and ms are arithmetic on the measured bytes at
  241 GB/s, not a benchmark.
- No claim that the static set cannot be improved by a learned selector; the measured
  p10 recall says the mean/max statistics are far from it, not that no predictor exists.
- No claim that the per-query oracle is deployable; §5 shows the storage argument
  against it.
- The h=90 static pass is a tie with q4 at 136-140 B, not a compression result.
- The `run.log` timing column is not a performance measurement; the per-arm times vary
  by 100x on the same arithmetic (OS/IO noise), and only the error statistics are used.
