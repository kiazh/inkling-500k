# KV-QAT / cache adaptation for Inkling 2 Mini: the smallest credible experiment

Status: CPU-only analysis, 2026-12-03. **No GPU job, no build, no source edit.**
Scope: the 16K QA gate on checkpoint `q16d1`, the only end-to-end quality gate this
model has at the target context. 500K quality is **not** measured by this report.
Tags: **[M]** measured (raw log cited), **[A]** arithmetic from a measured number,
**[P]** projected from a measured point, **[S]** speculative / judgement.

Inputs read: `docs/kv-precision.md`, `docs/kv-codec-trained.md`, `docs/ptq-build.md`,
`docs/quality-eval.md`, `docs/methodology-sweep.md`, `docs/methodology-sweep-2.md`,
`docs/kv-wht.md`, `docs/kv-sparse-engine.md`, `docs/regression-bisect.md`,
`docs/autonomous-log.md` (2026-12-03/04 entries), `results/raw/oscar/oscar.csv` +
`run.log`, `results/raw/ports/ports-f16.csv`, `results/raw/sel-qa-sweep/*`,
`results/raw/sel-fit/*`, `results/raw/v-union/report.md`, `results/raw/kv-next/report.md`,
`rust-engine/src/bin/attn-ports.rs`, `attn-q2.rs`, `serve-500k.rs`,
`scripts/oscar_probe.py`, `scripts/bisect-qa.ps1`, `scripts/speed-qa3.ps1`.

---

## 0. Verdict

1. **Uniform 2-bit scalar KV is at the rate-distortion frontier and is closed as PTQ.**
   The measured oracle is K 11.67%, V 10.60%, joint 15.8-17.0% at 64-104 B; q4 is
   8.14% at 144 B. The QA gate's tolerance is on the order of **1% of additional
   perturbation**; the pq selector at 4.4-5.5% absolute (with a 74% margin
   sharpening) still failed 20/30 vs dense 24/30. PTQ is 15-17x over. No rotation,
   clip fit, per-head allocation or vector codebook can close that: at 2 bits/dim
   the Gaussian rate-distortion bound is already 25% relative reconstruction error,
   and the scalar V reconstruction measures 22.7% (K's scalar output bound is 11.67%
   at 32 B) [A/M].
2. **The smallest credible QAT is V-only, not K+V.** Keep K at q4 (bit-exact scores,
   unchanged decision margin) and adapt only the V writer with a **per-head learned
   V-writer map** (folded into `W_v`) and a straight-through 2-bit quantizer. V is
   downstream of the softmax, so a V error cannot flatten the top1-top2 margin - the
   measured WHT failure mode. Expected 104-112 B/key (vs 144-160), **-1.5 to -1.8
   GB/token**, P(pass) 0.25-0.35 [S], cost **2-4 CPU-days**, no GPU. A **channel-wise
   4-bit boost** on the sensitive V channels is the cheaper variant of the same idea.
3. **The cheapest high-upside cache adaptation is a hot/cold split**: exact q4 for the
   top 2-10% of keys by attention mass, 2-bit for the cold tail. It is 1-2 CPU-days
   and could reach 66-72 B/key (-2.8 to -2.9 GB/token), P 0.20 [S]. The measured error
   is concentrated: the top key carries 52.6% of the q2 output error energy and the
   top 8 carry 70.1% (`results/raw/oscar/run.log` §E) [M]. If the oracle hot set
   passes the 8.1% gate, this dominates every QAT arm on cost.
4. **The 3-bit K+V writer QAT is the fallback with the highest P(pass) among the
   K+V arms** (0.25 [S]) because the gap is only ~1 bit-equivalent: q3 11.94% vs
   q4 8.14% [M].
   Cost 3-5 engineer-days + 1 GPU-day + 0.3-2 GB of activations. **Uniform 2-bit K+V
   QAT is a 1-2 month project with P 0.10-0.15 [S]; do not start it first.**

**Recommendation:** run the three CPU experiments (hot/cold, V-writer map, V channel
boost) in parallel this week; take the first that reaches q4 parity at layer 5, build
only that container, and run the 16K QA 3 seeds. Start the 3-bit K+V writer QAT only
if all three fail. Do **not** start uniform 2-bit QAT until the 3-bit writer shows it
can move the error by at least one bit-equivalent.

---

## 1. The measured frontier (all layer 5, 16K dump unless noted)

| arm | K | V | joint or side | B/key | mean err vs f16 | source |
|---|---|---|---:|---:|---:|---|
| q4 blk32 (llama q4_0 layout) | q4 | q4 | joint | 144 | **8.139%** | `results/raw/oscar/oscar.csv` row `(a)` [M] |
| q4 K only | q4 | exact | K | 72 | 4.338% | same, row `q4 blk32` [M] |
| q4 V only | exact | q4 | V | 72 | 6.153% | same [M] |
| q2 blk32, no rotation | q2 | q2 | joint | 80 | 35.065% | same, row `(b)` [M] |
| q2 coord-fit, no rotation | q2 | q2 | joint | 64.1 | 20.426% | same, row `(b')` [M] |
| **q2 coord + WHT** | q2 | q2 | joint | 64.1 | **19.386%** | same, row `(c')` [M] |
| q2 coord + OSCAR | q2 | q2 | joint | 64.1 | 22.638% | same, row `(d'')` [M] |
| K q2 coord + WHT, V exact | q2 | exact | K | 32.1 | 12.038% | same, §A [M] |
| V q2 coord + WHT, K exact | exact | q2 | V | 32.1 | 11.556% | same, §B [M] |
| K q2 LUT ceiling, V exact | q2 | exact | K | 32.1 | **11.600%** | same, §A [M] |
| V q2 LUT ceiling, K exact | exact | q2 | V | 32.1 | **11.511%** | same, §B [M] |
| K q2 mixed m=64, V exact | q2+2 | exact | K | 48.1 | 10.004% | same, §D [M] |
| K m=32 + V m=64 | q2+2 | q2+2 | joint | 88.1 | 17.322% | same, §D [M] |
| K m=64 + V m=96 | q2+2 | q2+2 | joint | 104.1 | **16.996%** | same, §D [M] |
| WHT + q4 | q4 | q4 | joint | 144 | **5.44%** | `docs/kv-wht.md` table [M] |
| WHT + q3 | q3 | q3 | joint | 112 | **11.94%** | same [M] |
| q3 blk32 | q3 | q3 | joint | 112 | 16.86% | `docs/methodology-sweep.md` [M] |
| q3 per-channel K | q3 | q3 | joint | 112 | 15.91% | same [M] |
| q2 K chan32 + 2 outliers, V q4 | q2+out | q4 | joint | 117.2 | **11.005%** | same [M] |
| K q4 + V q2 (WHT, engine blk32) | q4 | q2 | joint | 106 | 16.92% | `docs/kv-wht.md` [M] |
| V 2-bit per-token, K q4 | q4 | q2 | V-only / K exact | 106 | 16.35% | `docs/ports-kv.md:126` [M] |

The user's oracle numbers are **K 11.67%, V 10.60%, joint 15.8-17.0%**; the csv's
measured rows are within 0.1-0.9 points. (The csv's V 11.51% is the non-WHT LUT; the
user's 10.60% is the WHT+LUT oracle.) The joint is 2.1x the q4 error and ~16x the 1%
QA budget.

**What is not measured:** a *dense* 2-bit cache has never been through the 16K QA. The
2-bit failure is inferred from the analyzer's output error and from the pq selector's
QA. The selector is a sparse read that drops mass; a dense 2-bit cache has a different
error character. This is the missing control (section 6.0).

---

## 2. Why uniform 2-bit PTQ is closed

### 2.1 The cache is at the scalar rate-distortion frontier

For a Gaussian source at R bits/dim, the minimum relative RMSE is
`2^-R` (D = sigma^2 2^-2R). At 2/3/4 bits that is 25.0% / 12.5% / 6.25% [A].
The measured reconstruction / output errors track that curve:

| bits/dim | Gaussian RMSE bound | measured cache error | B/key joint |
|---:|---:|---|---:|
| 2 | 25.0% | V coord 22.7% recon; joint 19.4% output | 64 |
| 3 | 12.5% | WHT q3 11.94% output; blk32 16.86% | 96-112 |
| 4 | 6.25% | direct q4 8.14% output; WHT q4 5.44% | 144 |

This is the important first-principles fact: **the scalar quantizer is already at the
bound for a Gaussianized source, and WHT is the transform that Gaussianizes it.** A
vector codebook can only win on the non-Gaussian residual, which WHT removes. That is
why the OPQ/VQ work found 8 B sketches but a 12 B *dense* codec collapsed to 99.88%
error (`docs/kv-codec-trained.md` [M]), and why the oracle LUT bound (11.60/11.51) is
only 0.4-0.6 points below the coord fit. There is no 10x sitting in a better 2-bit
codebook on this cache.

### 2.2 The QA gate is a decision-margin gate, not an MSE gate

The three measured arms in the same units:

| perturbation | output error | margin | 16K QA | source |
|---|---:|---:|---:|---|
| q4 direct (engine) | 5.26% | 1.00 | **9/10** fixed seed; **24/30** 3-seed | `docs/kv-wht.md`, `docs/autonomous-log.md:6770` [M] |
| WHT q4 | **4.23%** | **-3.2%** | **6/10** | same [M] |
| pq88w selector 11-12% | 4.4-5.5% | +74% | **20/30** | `docs/kv-sparse-engine.md`, `docs/autonomous-log.md:6770` [M] |

The q4 row is a reference band across two builds, not one run: 5.26% is the engine
probe, 8.14% is the f16-dump analyzer, 9/10 is the WHT-era fixed-seed run and 24/30
is the current 3-seed aggregate. The point is that q4's ~8% absolute error passes.

A representation that reconstructs *better* (WHT q4, 4.23% vs 5.26%) loses three QA
points because it flattens the top1-top2 margin by 3.2%. A sparse selector that is
4.4% mean error loses four of thirty because it drops mass. The gate is sensitive to
**which** error, not just how much. Any QAT or codec whose loss is output MSE/cosine
can pass the proxy and fail the gate; the loss must include a margin/KL term, and the
only arbiter is the QA.

### 2.3 The delta from q4 is the quantity the gate sees

The model was validated with the q4 cache. A new cache's *absolute* error vs f16 is
not the perturbation the model sees; the perturbation is the difference from the q4
output. q2 differs from q4 by roughly 17% (19.4% and 8.1% errors are not independent),
q3 by roughly 9% [P]. The 1% budget is a heuristic for the tolerated delta, derived
from the selector's 4.4-5.5% -> -4/30. QAT is the only method that changes the model's
expectation, so the delta argument does not apply to QAT; but QAT then has to retain
the QA with a 2-bit cache, which is a training question, not a codec question.

---

## 3. The QA gate, exactly

Protocol (from `scripts/bisect-qa.ps1` and `docs/kv-sparse-engine.md` §7-9):

- checkpoint `q16d1`, `--ctx 16384`, `--no-wht`, bank plan
  `fixtures/serve-500k-expert-plan.txt`, fixture `fixtures/qa-gt16k.json` /
  `qa-gt16k-serve.tsv`, `--decode 320 --think-budget 32 --temp 0.6 --top-p 1.0
  --effort high`, seed `11400714819323198485` = `0x9e3779b97f4a7c15`.
- Dense reference: **10/10** on the current build (`094753c`, `04dd2d9`), **9/10** on
  the WHT-era build, **24/30** over the three seeds `0x9e77...`, `0x243f...`,
  `0xb7e1...` [M].
- Pre-registered gate: **>=27/30 and within 2 of dense keeps; <=25/30 off**
  (`scripts/sel-mixture-qa3.ps1`). A fixed-seed 10/10 is not enough evidence; the
  3-seed aggregate is.
- The ten questions are all inside the first 16K, at token positions 2,971-15,393
  (18-94% of the 16K prefix); this is a **16K retrieval test**, not a 500K
  long-context test. A KV change that passes 16K can still fail 500K.
- A run is 240-310 s; 3 seeds ~15 min GPU. The 500K QA (`qa-gt20`) is ~3 h/seed
  (152 min prefill + 18 x 320-token answers at ~10.3 tok/s) and should run only after
  the 16K gate passes.

The 1% budget is therefore **a heuristic, not a measured threshold**. The measured
facts are: q4 passes at 8.1% absolute; WHT q4 fails at 4.2% because of margin; the
selector fails at 4.4-5.5% because of dropped mass. The first experiment should be a
dense low-bit QA run, not more offline error minimization.

---

## 4. The options

### (a) Per-layer / per-head bit allocation

**Mechanism.** Allocate 2/3/4 bits to layers or heads by sensitivity, solving a
knapsack for bytes vs output error. The hypothesis is that a few heads/layers carry
the QA failures.

**Bytes.** If 6 of 8 global visits are q2 and 2 are q4: 6x64 + 2x144 = 672 B per key
per 8 visits, -42% vs 8x144; at 500K that is -2.0 GB/token [A]. If 4/4, -1.0 GB/token.

**Evidence.** The measured curve is **flat**: K m=32/V m=64 is 17.32% at 88 B;
K m=64/V m=96 is 17.00% at 104 B; q4 is 8.14% at 144 B. Paying 56 B buys 0.3 points.
The kv-codec per-head key budget is worth ~0.4 B of read, not a quality jump
(`docs/kv-codec-trained.md` [M]). The QA failures k02/k10 occur at every selector
fraction (`sel-qa-sweep` [M]), so they are not localized to one head.

**First experiment.** Fixture: `results/raw/kv16-16k/dump` (layer 5) plus the per-head
rows in `results/raw/oscar/oscar.csv`. Command shape:
`python scripts/kv_qat_alloc.py --dump results/raw/kv16-16k/dump --curve results/raw/oscar/oscar.csv --per-head --out results/raw/kv-qat/alloc-l5.csv`.
Gate: the predicted joint at the proposed allocation must be <=8.1% and the worst head
must not exceed q4's worst by >2x. Then the engine needs per-layer q2/q3 types;
`INKLING_KV_PREC` only supports q4/q5/q8 and q6_K is rejected for 128-dim heads
(`docs/kv-precision.md` [M]).

**Cost.** 1 CPU-day for the allocator; 2-3 engineer-days for per-layer types; 15 min
GPU for QA.

**Failure mode.** The flat curve means the last 30% of bytes buys most of the quality;
the allocation saves bytes only by accepting q4-level error on the sensitive heads,
which is exactly where the QA fails. The coarse (layer/head) granularity is dominated
by the channel/key granularity below.

**P(pass): 0.08** [S]. Bytes saved ~1.0-2.0 GB/token; expected ~0.6-0.8 ms.

### (b) Calibration of the quantizer against attention outputs (not MSE)

**Mechanism.** Fit clip thresholds / codebooks to minimize the attention output error
rather than key/value reconstruction. This is the coord-fit / LUT ceiling already
measured.

**Bytes.** Same 32 B/tensor; no additional saving.

**Evidence.** Coord-fit vs blk32: joint 35.1% -> 20.4%; WHT coord 19.4%; LUT ceiling
K 11.60%, V 11.51% at 32.06 B (the WHT+LUT V oracle is 10.60%) [M]. The oracle joint
is 15.8-17.0%, 2x q4 and 16x the 1% budget. Calibration is at its ceiling; it cannot
beat the scalar rate-distortion frontier.

**First experiment.** None needed for 2-bit; it is measured. The measured command is
`python scripts/oscar_probe.py --dump results/raw/kv16-16k/dump --out results/raw/oscar`
(256.8 s CPU); the coord-fit/LUT rows are the gate. The only open calibration is a
per-chunk/per-head mean residual and a read-side query map (section 4d/4f), which are
different mechanisms.

**Cost.** Already spent (the oscar run is 256.8 s CPU).

**Failure mode.** The LUT bound is the scalar bound; the WHT basis that minimizes MSE
costs QA (4.2% error, 6/10); fitting on the document regime does not transfer to the
answer regime (query covariance cosine 0.03-0.16, `docs/kv-sparse-engine.md` §9.3 [M]).

**P(pass): 0.02** [S]. It is a component, not a path.

### (c) LoRA / fine-tune the K/V projections with a simulated quantizer

**Mechanism.** Put the 2/3-bit quantizer in the forward pass with a straight-through
estimator and adapt the writer so the quantized cache reproduces the dense attention
output. Two granularities:

- **c1, linear writer map (no hidden states):** `K' = A K + b`, `V' = C V + d` per KV
  head, initialized to identity; `A` folds into `W_k`, `C` into `W_v`. Trained on the
  dump with the quantizer in the loop. 128x128 per head; 262K parameters for 8 heads.
- **c2, LoRA on `W_k`/`W_v` (needs hidden states):** rank 8-16 adapters on the four
  global layers, trained through the projection and the quantizer.

**Key structural advantage.** The model has **no RoPE** and the score is
`q . k + bias`; a per-head linear map on K is exactly foldable into `W_k` (or `W_q`),
and a per-head linear map on V is exactly foldable into `W_v` and the output
(`docs/kv-synthesis.md` [M]). There is no rotation caveat. This is why the linear
writer map is a real QAT experiment and not an approximation.

**The V-only special case is the smallest credible QAT.** Keep K at q4 (bit-exact
scores, unchanged margin); adapt only V. The attention output is linear in V:
`out = sum_j w_j v_j`; with K fixed, the weights `w` are known from the dump. The
loss `||W Q2(C V + d) - W V||^2` is a linear least-squares in `C` apart from the
quantizer, so it can be solved by alternating least-squares / STE in CPU-hours. The
map `C` can project V onto the query-relevant subspace (the query-weighted key energy
top-32 is 95.2% of the trace, `docs/kv-synthesis.md` [M]) and coarsen the rest. This
is the cheapest way to buy back V's 11.56% error.

**Bytes.** 3-bit K+V: 96-112 B/key, -1.5 to -2.0 GB/token vs the engine q4.
2-bit K+V: 64-80 B, -2.6 to -3.1 GB/token. V-only 2-bit: 104-112 B, -1.5 to -1.8 GB.

**Evidence.** No QAT has been run on this model. The PTQ frontier is at the scalar
bound; QAT must recover ~1 bit-equivalent at 3-bit (11.94 -> 8.14) or ~2.1
bit-equivalents at 2-bit (19.39 -> 8.14) to reach q4 parity, and ~6-7 bit-equivalents
to reach 1% [A]. The 3-bit ask is credible; the 2-bit ask is a research bet. The
query-regime finding is the main risk: document and answer queries occupy nearly
orthogonal subspaces (cosine 0.03-0.16, same layer; 0.96 same regime different
document, `docs/kv-sparse-engine.md` §9.3 [M]). A writer trained on one regime can
hurt the other. Train on a mixture and evaluate per regime.

**First experiment (V-only map).** New script `scripts/kv_qat_vmap.py`:
- fixture: `results/raw/kv16-16k/dump` (f16 K/V, 16,160 keys, 96 document queries)
  plus `results/raw/sel-fit/qdump-16k-q16d1.bin` (3,863 answer tokens, 8 slots,
  11,589 rows per KV head, layer 5) [M].
- simulate 2-bit V with the measured best basis (WHT, 32 B/head + scale), K exact;
  initialize `C=I`; 500-2000 Adam/STE steps; loss = output cosine + KL of the
  attention weights + a margin term; held-out odd queries.
- gate: **V-only output error <=6.2%** (q4 V-only is 6.15%) and joint <=8.1%, margin
  unchanged (K exact), p99 <= q4's 21.4. Then fold `C` into `W_v` and run the 16K QA.
- command shape:
  `python scripts/kv_qat_vmap.py --dump results/raw/kv16-16k/dump --qdump results/raw/sel-fit/qdump-16k-q16d1.bin --layer 5 --bits 2 --basis wht --steps 1000 --out results/raw/kv-qat/vmap-l5.npz`

**Cost.** 2-3 CPU-days (script + fit + analysis), no GPU; 1-2 engineer-days to fold
into the engine/checkpoint; 15 min GPU for the 16K QA 3 seeds. For the 3-bit K+V
version: 3-5 engineer-days + 1 GPU-day for the LoRA/linear map over the four global
layers, 0.3-2 GB of activations (16K tokens x 4 layers x 2304 x 2 B = 295 MB; 1M
tokens = 18 GB, streamable). **Training data:** layer 5 needs only the existing 16K
dump (67 MB) + qdump (380 MB); the four global layers need a new 16K f16 dump
(4 x 2 x 33.5 MB = 268 MB) for layers 11/17/23. A 1-5M-token fit is 18-90 GB of
hidden states, streamable; the full-model QAT is 10-50M tokens.

**Failure mode.** The V error is not in the query-null subspace; the rank reduction
loses V content that the answer regime needs; the map overfits 96 document queries;
the 2-bit grid is isotropic after WHT so the linear gain is small; the 3-pass loop
reads the same cache with three different hidden states, and adapting only the writer
shifts what later passes expect; the QA gate is 16K only.

**P(pass): V-only map 0.30; 3-bit K+V map/QAT 0.25; 2-bit K+V map/QAT 0.10-0.15**
[S]. Bytes saved: V-only 1.5-1.8 GB/token; 3-bit 1.5-2.0 GB; 2-bit 2.6-3.1 GB.

### (d) Keep K at q4, compress only V

**Mechanism.** K's score errors dominate the *selection* and can flatten the margin;
V is downstream of the softmax, so a V error only perturbs the readout. Keep K at q4
and spend the byte cut on V at 2 bits.

**Bytes.** K 72 B (llama q4; 80 B engine) + V 32-34 B = **104-112 B/key**, vs 144-160;
**-1.5 to -1.8 GB/token** vs the engine q4, 6.4-7.4 ms at 241 GB/s [A]. Cache:
1.66-1.70 GB vs 2.56 GB, -0.86 to -0.90 GB VRAM.

**Evidence.** V q2 coord+WHT, K exact: **11.556%** output error at 32.06 B [M]. K q4
is 4.338%; the joint is projected ~12.4% by quadrature [A], a lower bound (the q4
joint 8.14% is above its own quadrature 7.53%, so allow 13-16%). The `kv-next` report
ranks K q4 + V 2-bit as the time-safe arm with P 0.20-0.30 [S]; its 16.35% V-only reference
is the older per-token quantizer, not the coord+WHT 11.56%. The V-only WHT was measured
6.05% at q4 vs 8.14% direct, and V is the side where WHT's gain is largest
(`docs/kv-wht.md` [M]). The WHT QA failure was the K-side margin; a V-only WHT does
not move the selection.

**First experiment (CPU, no new engine).** Fixture: `results/raw/kv16-16k/dump` (K/V,
96 document queries) plus `results/raw/sel-fit/qdump-16k-q16d1.bin` (answer queries);
evaluate K q4 + V q2 coord+WHT with (i) no correction, (ii) per-chunk V mean (chunk
64/128/256/1024), (iii) per-head V-PCA rank 16/32, (iv) the V-writer map from (c).
Command shape:
`python scripts/kv_qat_vonly.py --dump results/raw/kv16-16k/dump --qdump results/raw/sel-fit/qdump-16k-q16d1.bin --quant q2-coord-wht --v-mean 64,128,256 --v-pca 16,32 --out results/raw/kv-qat/vonly-l5.csv`.
Gate: joint <=8.1%, V-only <=6.2%, margin loss <=1.7%, p99 <=21.4. Then the engine
needs a V-only q2 container; the current `serve-500k` KV is q4 only (the q2 support is
for expert weights, `serve-500k.rs` Q2_0 paths), so this is a new attention shader +
pack.

**Cost.** 1-2 CPU-days for the sweep; 2-3 engineer-days for the V-only q2 kernel;
15 min GPU for QA.

**Failure mode.** V q2's 11.56% is a weighted-average error that does not average out
because it is correlated across keys (V recon 22.7%, output 11.56% - only 2x
averaging); the per-chunk mean may not remove the correlated part. The joint is 12.4%,
above q4's 8.1%; the QA may still fail. The V-only kernel is a new format for a 22-28%
byte cut.

**P(pass): 0.25 PTQ; 0.30 with the map** [S]. Bytes saved 1.5-1.8 GB/token.

### (e) Vector codebook at 2 bits/dim

**Mechanism.** 32 B per 128-dim vector (2 bits/dim), decoded as a structured vector
code: 4-stage residual OPQ 8x8 (8 B/stage), lattice, or a shared codebook with a
per-head rotation. The codebook exploits correlation/non-Gaussianity that scalar
quantization leaves.

**Bytes.** 64 B joint (32 B/tensor + scale), -2.6 to -3.1 GB/token vs engine q4;
cache 1.02-1.28 GB, -1.3 to -1.5 GB VRAM.

**Evidence.** Scalar is at the Gaussian rate-distortion bound (V recon 22.7% at 2
bits/dim vs 25% bound; K scalar output 11.67%) [A/M]. OPQ 8x8 at 8 B gives 20.0-46.7% per-head
reconstruction (selector sketch, `docs/kv-codec-trained.md` [M]); the dense VQ at
12 B (0.75 bits/dim) collapses to 99.88% output error and shrinks attention entropy
7.10 -> 1.16 [M]. No dense VQ at 32 B (2 bits/dim) has been measured. The expected
gain over scalar is the non-Gaussian residual, which WHT removes; the realistic
reconstruction is 15-20%, output 10-15%, not 1%.

**First experiment.** Fixture: `results/raw/kv16-16k/dump`. Command shape:
`python scripts/kv_qat_vq.py --dump results/raw/kv16-16k/dump --stages 4 --sub 8 --bits 8 --basis wht --out results/raw/kv-qat/vq-l5.npz`.
Train a 4-stage residual OPQ 8x8 (32 B), evaluate the dense attention output on
held-out queries. Gate: joint <=8.1%, margin loss <=1.7%.

**Cost.** 2-4 CPU-hours to train and evaluate the 4-stage codebook (the OPQ 8x8 K
training is 7.1 CPU-min for 0.39M params, `docs/kv-codec-trained.md` [M]); 1-2
engineer-weeks for the decode kernel (4 LUTs/key); 15 min GPU for QA. Training data:
the 16K dump only (no fine-tuning).

**Failure mode.** Codebook collapse; the rate-distortion bound; the decode cost (4
LUTs/key, 32 B/key scan) eats the bandwidth win; 2 bits/dim is 32 B/tensor, so the
read is only 2x q4, not 4x.

**P(pass): 0.05-0.10** [S]. Bytes saved 2.6-3.1 GB/token; expected ~0.6-1.3 ms.

### (f) Hot/cold spatial mixed precision (new; the cheapest high-upside arm)

**Mechanism.** Keep the top h% of keys by attention mass at **exact q4** (a hot set),
store the cold tail at 2 bits, and add the exact hot rows back in the attention
reducer. The hot set is chosen at prefill from a calibration pass (static per
document/layer) or per query (a selector, but then the scan costs 8 B/key). The cold
2-bit cache keeps the tail mass, so this is not the pq selector's dropped-mass failure.

**Bytes.** h=2%: 0.02x144 + 0.98x64 = 65.6 B; h=5%: 68 B; h=10%: 72 B. At 68 B the
read is 2.18 GB vs 5.12, **-2.94 GB/token, 12.2 ms at 241 GB/s** [A]. The hot index
is ~1 bit/key (0.125 B), negligible. The hot rows are a second read stream; if they
are scattered, the gather rate is lower than dense (the 50%-density gather measured
164.5 GB/s cold vs 271.8 dense, `results/raw/v-union/report.md` [M]), so the 5% hot
stream may cost more than its bytes.

**Evidence.** The q2 output-error energy is concentrated: top-1 key 52.6%, top-8
70.1% [M]; the top-32 is not printed and is estimated at 85%+ [S]
(`results/raw/oscar/run.log` §E). If the top 8 error-contributing keys are exact, the
RMS error falls by sqrt(1-0.701)=0.547 -> 19.4% x 0.547 = 10.6%; top 32 -> ~7.5%;
top 64 -> ~5.5% [A]. The oracle is a per-query hot set ranked by error contribution;
the deployable set is static and ranked by attention mass, and the gap between them is
the experiment. The oracle is a diagnostic, not a byte plan: the 68-72 B numbers
assume a static h% hot set, not a per-query union. The kv-codec report explicitly
recommends this shape: "exact q4 for the top 1-2% + a mean for the tail, not a uniform
12 B code" (`docs/kv-codec-trained.md` §"What this rules out" [M]).

**First experiment (CPU, no engine).** Extend `scripts/oscar_probe.py` with a
`--hot` sweep:
- oracle per-query hot set (upper bound), static top-mass hot set (deployable), and a
  random hot set (control), h = 1/2/5/10/20%.
- hot rows exact q4 (dequantized), cold rows q2 coord+WHT, same metric, held-out odd
  queries.
- gate: joint <=8.1%, margin loss <=1.7%, p99 <=21.4. If the **oracle** fails, stop;
  if the oracle passes but the static set fails, the gap is the selection problem.
- command shape:
  `python scripts/kv_qat_hotcold.py --dump results/raw/kv16-16k/dump --qdump results/raw/sel-fit/qdump-16k-q16d1.bin --layer 5 --hot 0.01,0.02,0.05,0.10 --quant q2-coord-wht --mode oracle,static,random --out results/raw/kv-qat/hotcold-l5.csv`

**Cost.** 1-2 CPU-days; 3-5 engineer-days for the engine hot/cold read (two streams,
a bitmask/index, the reducer); 15 min GPU for QA. The 500K hot set is 2-10% of 500K
keys x 8 heads x 144 B = 12-58 MB/slot, negligible VRAM.

**Failure mode.** The per-query oracle hot set is not deployable without a scan; the
static hot set may not capture the answer-regime top keys (document vs answer query
covariance cosine 0.03-0.16 [M]); the scattered hot read loses bandwidth; the cold
2-bit error remains 19.4% on 90-98% of keys; the hot set does not fix the V error if
the error is in the values of cold keys.

**P(pass): 0.20** [S]. Bytes saved 2.8-2.9 GB/token (68-72 B); expected ~2.4 ms.

### (a+) Channel-wise precision boost (the fine-grained form of (a))

**Mechanism.** 2-bit base + 4-bit (or f16) boost on the top-m **channels** ranked by
query-weighted sensitivity, per head. This is Kitty's "Dynamic Channel-wise Precision
Boost" (MLSys 2026), which reports near-zero loss at ~2-bit average on Qwen3-8B /
LLaMA3-8B [external, [S] for our model]. Our own K q2 chan32 + 2 outliers row is the
same mechanism: **7.724% K-only at 51.2 B**, better than the q2 K 12.04% and close to
the K q4 4.34% [M]. The V side is the open question.

**Bytes.** 2-bit base 32 B + m x 0.25 B (4-bit boost adds 2 bits/channel):
m=8 -> 34 B; m=16 -> 36 B; m=32 -> 40 B per tensor. Joint 68-80 B, **-2.4 to -2.9
GB/token** vs engine q4. If the boost is f16, m=8 -> 46 B, joint 92 B.

**Evidence.** K q2 + 2 outliers 7.724% K-only [M]; the K mixed m=8/16/32/64 rows
(OSCAR basis, 2-bit second plane) are 13.11 -> 10.00% for +16 B, against a 12.04%
base [M] - the boost must be 4-bit/f16 in the **native/per-channel** basis, not a
second 2-bit plane. Kitty's
published result says the channel boost is the mechanism that closes 2-bit; our K
outlier row is the local confirmation. The V boost has not been measured; the oscar
V mixed rows improve only 11.56 -> 11.25% at +2 B, so the V channels may be diffuse.

**First experiment (CPU).** Fixture: `results/raw/kv16-16k/dump`. Command shape:
`python scripts/kv_qat_chanboost.py --dump results/raw/kv16-16k/dump --bits 2 --boost 4 --m 8,16,32 --rank query,residual,kurt --sides k,v,both --out results/raw/kv-qat/chanboost-l5.csv`.
Rank channels by (a) query energy, (b) residual energy, (c) kurtosis; keep the top-m
at 4-bit, base 2-bit; sweep m=8/16/32 and K-only/V-only/both. Gate: joint <=8.1%,
margin <=1.7%. If only K passes, the arm is the K q2 outlier + V q4 at 117 B (11.0%
joint, already measured [M]) - not enough; the V boost must work.

**Cost.** 1-2 CPU-days; 2-3 engineer-days for a per-channel mixed container/kernel
(the engine currently has a uniform q4 KV block); 15 min GPU QA.

**Failure mode.** The sensitive channels are regime-specific; the V channels are
diffuse (the measured V mixed rows are flat); the 4-bit boost adds a second code path
and bytes; the K boost can improve K-only but the V side still limits the joint.

**P(pass): 0.18** [S]. Bytes saved 2.4-2.9 GB/token.

---

## 5. Ranking by P(pass) x bytes saved

Bytes saved are vs the engine q4 read of 5.12 GB/token (8 visits x 500K x 8 heads x
160 B). Expected ms = P x ms saved at 241 GB/s; it is a ranking device, not a claim.
P is a judgement from the measured distance to the gate and the mechanism; it is not a
measurement.

| rank | arm | P(pass) | B/key | GB/token saved | ms saved | E[ms] | cost | first gate |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | **(f) hot/cold 5-10% + 2-bit cold** | 0.20 | 68-72 | 2.8-2.9 | 11.7-12.2 | 2.4 | 1-2 CPU-d + 3-5 eng-d | oracle/static layer err <=8.1% |
| 2 | **(d+c) K q4 + V 2-bit + V map** | 0.30 | 104-112 | 1.5-1.8 | 6.4-7.4 | 2.1 | 2-4 CPU-d + 2-3 eng-d | V-only <=6.2%, joint <=8.1% |
| 3 | **(a+) channel boost** | 0.18 | 68-80 | 2.4-2.9 | 10.0-12.2 | 2.0 | 1-2 CPU-d + 2-3 eng-d | joint <=8.1% |
| 4 | **(c) 3-bit K+V writer QAT** | 0.25 | 96-112 | 1.5-2.0 | 6.4-8.5 | 1.9 | 3-5 eng-d + 1 GPU-d | layer <=8.1%, margin <=1.7% |
| 5 | **(d) K q4 + V 2-bit PTQ** | 0.25 | 104-112 | 1.5-1.8 | 6.4-7.4 | 1.7 | 1-2 CPU-d + 2-3 eng-d | layer <=8.1% |
| 6 | **(c) 2-bit K+V writer QAT** | 0.10 | 64-80 | 2.6-3.1 | 10.6-12.7 | 1.2 | 3-5 eng-d + 1 GPU-d | layer <=8.1% |
| 7 | **(e) vector codebook 2 b/dim** | 0.05-0.10 | 64 | 2.6-3.1 | 10.6-12.7 | 0.6-1.3 | 2-4 CPU-h + 1-2 eng-wk | joint <=8.1% |
| 8 | **(a) per-layer/head mixed** | 0.08 | 80-112 | 1.5-2.6 | 6.4-10.4 | 0.7 | 1 CPU-d + 2-3 eng-d | predicted joint <=8.1% |
| 9 | **(b) calibration alone** | 0.02 | 64 | 2.6-3.1 | 10.6-12.7 | 0.25 | 0 (measured) | none |
| - | **dense q2/q3 QA control** | - | 64-96 | - | - | - | 3-5 eng-d + 15 min GPU | QA 3 seeds |

The top four are within the P uncertainty of each other. Choose by **cost and
mechanism**: (f), (d+c) and (a+) are CPU-only; (c) 3-bit has a high P (0.25) but needs
a GPU-day and 3-5 engineer-days. The dense q2/q3 QA control is not an arm; it is the
measurement that would validate or kill the 1% budget premise, and it should run as
soon as the engine has a q2/q3 container.

---

## 6. Recommended sequence and cost

### 6.0 The missing control (do this first if the engine slot exists)

**Dense q3 QA, then dense q2 QA, with no QAT.** Build a 16K checkpoint with the best
PTQ quantizer (coord-fit/LUT, native K, WHT V) and run the 16K QA 3 seeds. This
measures whether *any* dense low-bit cache passes without adaptation. It is the
single most informative experiment because the 1% budget is inferred, not measured.
Cost: 3-5 engineer-days for a q3 container + checkpoint (the q2 container is the same
work with a different pack); 15 min GPU. If dense q3 passes 27/30, ship it and stop;
if it passes 22/30, it is an opt-in; if it fails 3-5/10, the QAT gap is quantified.

The engine today has no q2/q3 KV path: the KV cache is q4 80 B, and the q2/Q2_0
support in `serve-500k.rs` is for expert weights, not attention. A q2/q3 container is
a new pack + attention shader (the analyzer `attn-q2.rs`/`attn-ports.rs` already has
the scalar reference math). Budget 3-5 engineer-days for q3, 3-5 for q2, plus 1 day
for the checkpoint basis.

### 6.1 Week 1 (CPU only, parallel)

| experiment | fixture | gate | cost |
|---|---|---|---|
| hot/cold oracle + static (f) | `kv16-16k/dump` + `qdump-16k-q16d1.bin` | joint <=8.1%, margin <=1.7% | 1-2 CPU-d |
| V-only 2-bit sweep (d) | same | joint <=8.1%, V-only <=6.2% | 1 CPU-d |
| V-writer map (c, V-only) | same | V-only <=6.2%, joint <=8.1% | 2-3 CPU-d |
| channel boost (a+) | same | joint <=8.1% | 1-2 CPU-d |

All four can share one analyzer extension; the metric is the existing
`oscar_probe.py` metric (attention output error / cos / p90 / p99 vs the f16 dense
reference), with the q4 and q2 rows as controls. The scripts are new; the interface
is the command shapes in section 4.

### 6.2 Week 2 (engine + QA, only for the winner)

- Build the winner's container: V-only q2 (if d/c wins), hot/cold q2+q4 (if f wins),
  or channel boost (if a+ wins).
- Build a 16K checkpoint from f16 K/V with the new pack; the q16d1 checkpoint is q4,
  so a q2 checkpoint should be rebuilt from the f16 source rather than re-quantized
  from q4 (which would add the q4 error). The `prefill-chain` 16K prefill is ~80 s;
  the checkpoint basis byte must record the new format.
- Run the 16K QA 3 seeds:
  ```
  pwsh -File scripts/bisect-qa.ps1 -Tag kvq-v2 -Seed 11400714819323198485 -ExtraArgs @('--kv-v-bits','2')
  pwsh -File scripts/bisect-qa.ps1 -Tag kvq-v2-s2 -Seed 2611923443488327891 -ExtraArgs @('--kv-v-bits','2')
  pwsh -File scripts/bisect-qa.ps1 -Tag kvq-v2-s3 -Seed 13249961062380153450 -ExtraArgs @('--kv-v-bits','2')
  python scripts/qa-groundtruth.py --fixture fixtures/qa-gt16k.json --transcript results/raw/regression-bisect/kvq-v2.txt --gate 10
  ```
  (The `--kv-v-bits` flag is new; the existing command and seeds are the protocol.)
- Gate: 3-seed total >=22/30 to keep as opt-in, >=27/30 to ship; never worse than
  dense by >2. If it passes, run the 500K QA (`qa-gt20`, ~3 h/seed) before any 500K
  claim.

### 6.3 Week 3-4 (only if Week 1-2 fail): 3-bit K+V writer QAT

- Linear map first (c1) on the four global layers; if it saturates, LoRA rank 8-16
  on `W_k`/`W_v` (c2). Train on a mixture of document and answer queries; evaluate
  per regime; gate layer <=8.1%, margin <=1.7%, then QA.
- Cost: 3-5 engineer-days + 1 GPU-day + 0.3-2 GB activations. The full-model QAT is
  **not** this experiment; it is 3-6 engineer-weeks + 2-5 GPU-days + 10-50M tokens,
  and the model has no training code in the repo. Do not start it first.

### 6.4 Cost summary

| item | engineer-days | CPU-days | GPU-days | data |
|---|---:|---:|---:|---|
| hot/cold + V sweep + V map + channel boost (Week 1) | 3-5 | 5-8 | 0 | 67 MB dump + 380 MB qdump |
| q3/q2 engine container + checkpoint | 3-5 | 0 | 0.1 | 16K checkpoint |
| 16K QA 3 seeds per arm | 0.5 | 0 | 0.05 | fixture |
| 500K QA 3 seeds (after 16K) | 0.5 | 0 | 9 h total (3 h/seed) | `qa-gt20` |
| 3-bit K+V writer QAT | 3-5 | 1-2 | 1 | 0.3-2 GB activations |
| full-model 2-bit QAT (not recommended first) | 15-30 | - | 2-5 (80 GB rented) | 10-50M tokens |

The smallest credible experiment is **Week 1, 5-8 CPU-days and 3-5 engineer-days,
zero GPU**. The smallest credible QAT is the **V-only writer map** in that set. The
3-bit K+V QAT is the fallback at ~1 GPU-day; the 2-bit uniform QAT is a research
project, not a two-week experiment.

---

## 7. Kill criteria and what would change the verdict

**Kill criteria (any one stops the arm):**
- The oracle hot set at 20% cannot bring the joint below 8.1%: the error is not
  exploitable by exacting keys; stop (f).
- The V-only map cannot bring V-only below 6.2% on held-out answer queries: stop
  (d/c V-only).
- The 3-bit linear map cannot bring the joint below 8.1% on held-out queries: the
  writer has no leverage; do not escalate to LoRA or full QAT without a new mechanism.
- The QA 3-seed total is <=21/30 or worse than dense by >3: stop the container.
- The hot/cold static set is >2 points worse than the oracle at the same h: the
  selection problem dominates; use a per-query selector only if the scan is cheap
  enough (it is not, at 8 B/key; see `v-union` [M]).

**What would change the verdict:**
- A dense q2 or q3 QA run at >=22/30: the 1% budget is wrong; low-bit PTQ is viable
  and the priority shifts to the container/kernel, not QAT.
- A V-only PTQ run at >=22/30: the K-side risk is the whole story; V-only is the
  product, and the QAT is unnecessary.
- A query-regime map that transfers (answer vs document cosine >0.5): the Sigma_q
  hazard is smaller than measured; writer maps become more attractive.
- The 3-pass loop's cross-pass sharing being relaxed (per-pass K/V): the writer QAT
  could adapt per pass, but the cache cost triples; this is an architecture change,
  not a codec.

**The honest alternative if QAT fails:** an architecture with linear-attention prefix
layers (LightTransfer/LoLCATs class) or a hot/cold exact set. Both change the
representation rather than the bits. The repo's `docs/lit-kv-2026.md` already ranks
the training-free `LightTransfer` as a 2.17x throughput / <1.5% LongBench option; it
is a different track, not a KV-QAT result.

---

## 8. Raw evidence and citations

- `results/raw/oscar/oscar.csv`, `run.log` - q4/q3/q2/mixed/LUT rows, error
  concentration (§E), the 256.8 s CPU run.
- `results/raw/ports/ports-f16.csv`, `results/raw/ports/ports-f16.txt` - WHT q4/q3,
  K-only/V-only, per-head errors.
- `results/raw/attn-ports/kv2.log` - KIVI/KVQuant per-channel, Quest, q3/q4 table
  (`docs/methodology-sweep.md` cites it).
- `docs/kv-wht.md` - WHT q4 5.44% vs q4 8.14%, QA 9/10 -> 6/10, margin -3.2%,
  V-only WHT, q4K/q2V 16.92%.
- `results/raw/sel-qa-sweep/` - dense 10/10, f=0.08 8/10, f=0.11 7/10, f=0.15 8/10.
- `docs/autonomous-log.md:6770` - 3-seed dense 24/30, selector 20/30; the gate
  `>=27/30 and within 2`. Raw transcripts: `results/raw/sel-fit/mixture/qa3/`
  (`s*-dense.score.txt`, `s*-sel-ans.score.txt`).
- `results/raw/sel-fit/qdump-16k-q16d1.bin` - 8 slots, 3,863 tokens, 11,589 rows per
  KV head, layer 5; the answer-regime query set.
- `docs/kv-sparse-engine.md` §9.2-9.3 - query covariance spectrum, document vs
  answer cosine 0.03-0.16, Sigma_q 3.2-5.6x.
- `docs/kv-codec-trained.md` - OPQ 8 B 4.054%, dense VQ 12 B 99.88%, 7.1 CPU-min
  training, "hot/cold exact q4 top 1-2% + mean" recommendation.
- `results/raw/v-union/report.md` - 50%-density gather 164.5 GB/s cold vs 271.8 dense;
  the V-union is a time tie, the quality candidate 0.709% is un-QA'd.
- `results/raw/kv-next/report.md` - K q4 + V 2-bit 3.39 GB, V-only 16.35%, P 0.20-0.30;
  the 72 B cell -0.517 GB.
- `docs/ptq-build.md` - the 4K PPL harness and the 32K/500K PPL impossibility (26.3 GB
  logits at 32K; the 500K quality path is QA, not PPL).
- `docs/kv-precision.md` - cross-pass sharing loss is representational; q8 recovers
  1.0%; q6_K is rejected for 128-dim heads.
- `docs/regression-bisect.md` - the 16K QA build variance (dense 10/10 -> 7-10/10
  across commits); the 3-seed protocol is the only stable gate.
- `rust-engine/src/bin/attn-ports.rs`, `attn-q2.rs` - the analyzer metric and the
  scalar reference; `serve-500k.rs` - the q4 KV block (80 B), the q2/Q2_0 expert
  paths (not KV), and the `--wht` basis byte.
- External: Kitty (arXiv 2511.18643, MLSys 2026) - dynamic channel-wise precision
  boost, 2-bit KV near-parity; KVQuant (2401.18079) - 2-bit <0.5 PPL on LLaMA-7B;
  LoLCATs (2410.10254) - 40M tokens, 0.2% params, 40 GB GPU (the cost anchor for a
  full fine-tune). These are [S] for this model; our own K q2 outlier row is the local
  confirmation of the channel mechanism.

---

## 9. Non-claims

- No 2-bit or 3-bit cache has passed the 16K QA in this report; the P values are
  judgements, not measured pass rates.
- No 500K quality result; the 16K QA is a short-context retrieval test and the 500K
  QA is ~3 h/seed, not run here.
- No end-to-end tok/s claim; the ms saved are arithmetic on the measured 5.12 GB read
  at 241 GB/s, and the 500K token is 57-66 ms, so a 1.5-2.9 GB cut is 6-12 ms, not 50
  tok/s. The 50 target still needs the weight/barrier terms.
- No QAT has been run on this model; the training cost is an estimate, and the model
  has no training code in the repo. The 2-bit full QAT is not a two-week experiment.
- No claim that the 1% QA budget is a law; it is a heuristic from the selector's
  20/30. The dense q2/q3 QA control is the measurement that would replace it.
- No claim that the WHT basis is safe for K; it is measured unsafe at q4 (9/10 ->
  6/10). WHT is used for V only in the recommended arms; the K basis stays native.
