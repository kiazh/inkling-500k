# Weight bytes 2026: the training-free deletion frontier at 2.06 bits

Status: literature/methodology scout, started 2026-11-30, finalized 2026-12-03.
**CPU/web only; no GPU binary was launched, no cargo build was run.** All
model-specific numbers below are either
read from the committed raw artifacts or measured on CPU with the shipped GGUF.
Tags: **[M]** measured, **[A]** arithmetic from measured bytes/rates, **[L]** literature,
**[P]** projection/estimate.

Inputs: `docs/weight-reduction.md`, `docs/weight-path.md`, `docs/head-candidates.md`,
`docs/early-exit.md`, `docs/m1-audit.md`, `docs/loop-reuse.md`, `docs/expert-pin.md`,
`docs/cisa-prescreen.md`, the GGUF tensor table, and the 2024-2026 papers cited inline.

New artifacts from this scout:

- `scripts/wina-block-gate.py` - real-Q8_0/Q6_K block-granularity gate.
- `results/raw/wina-block/gate.txt` - its raw output.
- The router-tail numbers are read from `results/raw/layer-seq/pair0-layer0.txt` and
  `pair1-layer1.txt` (real GPU router weights, one token per layer).
- CPU PPL timing: `build/b12810-cpu-quant/llama-perplexity.exe`, 256 tokens in 20.7 s.

---

## 0. The answer

**At m=1, 2.06-4.25 bits/weight, and no training, no published method reduces the
2.81 GB/token active-weight read by more than about 15%.** The best training-free
combination that survives the evidence is:

| lever | bytes/token | ms at 140.6 GB/s | P(+2% PPL) |
|---|---:|---:|---:|
| drop 2 of 8 experts per visit (K=6) | 215 MB | 1.54 | 0.35 |
| prune 25% of expert gate/up neurons | 135 MB | 0.96 | 0.30 |
| block-gated activation sparsity, 5% dense / 3% expert / 5% head blocks | 123 MB | 0.88 | 0.20 |
| **total** | **473 MB** | **3.38** | - |

The P column is per lever, not a joint probability. If all three pass, the saving
is 3.38 ms; at these P values the expected saving is **~1.0 ms**, and the three
one-hour gates below are designed to replace each P with a measurement. That is
2.81 GB -> 2.34 GB, 20.1 ms -> 16.7 ms, and a real token of 71-78 ms ->
67.6-74.6 ms: **+0.6 to +0.8 tok/s, about 5%.** It is not a path to 50 tok/s; the
weight term alone is already 20.1 ms, and the measured token also pays ~23-33 ms of
KV (depending on the attention rate) and ~18-25 ms of overhead.

The reason is structural, not a missing paper:

1. **The 2-bit format forbids reparameterisation.** A low-rank or shared-base
   representation stores factors at 8-16 bits; at 2.06 bits/weight the factors are
   larger than the original unless the rank is tiny. The break-even rank for a
   2304x2304 matrix is 148 at f16 (6.4% of full rank) or 1152 at 2 bits (50%).
   D2-MoE, MoE-SVD, ASVD and low-rank residual corrections all live on the wrong
   side of that line. This is a property of the representation, not of training.
2. **Block granularity erases activation sparsity.** WINA/TEAL's 25% is
   element-wise. Our formats skip 16 values (Q6_K scale group), 32 (Q8_0), or 256
   (IQ2_XXS). Measured on the real layer input, dropping the lowest 25% of
   *elements* costs 3.3-7.1% per-matrix output error; dropping the lowest 25% of
   *blocks* costs 16.0-39.0% (5.4x), because the lowest quarter of the blocks still
   carries 13-15% of the score energy. At equal error only ~5% of blocks can go.
3. **The only clean deletions are whole experts, whole neurons, and whole layers.**
   Experts are 0.86 GB (30.6%); a K=6 skip saves 1.54 ms. Neurons are inside the
   same 0.86 GB; a 25% gate/up prune saves 0.96 ms. Layers are 1.70 GB, but the
   3-pass loop is a trained fixed point: the measured 2-pass is +72.8% PPL, and
   ShortGPT-style deletion removes 25% of layers for a GSM8K collapse. The 1.70 GB
   dense term has no training-free deletion that passes +2%.
4. **The 3-pass re-read is schedule-bound.** The unique resident dense weights are
   752 MB; the token reads 1.70 GB because the core block is visited three times.
   Reading each weight once would save 0.94 GB (6.7 ms), but `docs/loop-reuse.md`
   proves pass p+1 layer 6 cannot start before pass p layer 17. At m=1 there is no
   legal reuse. At m>=3 the KV term dominates: the measured 4-token speculative
   pass costs 3.08x a plain pass with 1.48 accepted tokens, i.e. ~1.0x.

The exact constraint that must relax is therefore one of: **precision** (excluded),
**training** (excluded), **m>=3 with a KV read <=1/3 of today's** (quality-blocked),
or **a finer weight format at the same precision** (a representation change, not a
lower bit-width; engineering, and the arithmetic gives ~3 ms, not 10x).

---

## 1. The byte ledger and the measured rate

The user's ledger is the engine's active read at 500K:

| term | GB/token | share | ms at 140.6 GB/s | source |
|---|---:|---:|---:|---|
| dense + loop (1.70 GB = 752 MB resident + 0.94 GB re-read) | 1.70 | 60.5% | 12.09 | `weight-reduction.md` table 0, `weight-path.md` 6.2 |
| experts (8 of 128, 48 visits) | 0.86 | 30.6% | 6.12 | 0.945 GB measured at 126 GB/s = 7.51 ms; 0.86 GB at 140.6 = 6.12 ms |
| head (IQ4_XS 201,024 x 2,304) | 0.25 | 8.9% | 1.75 (2.02 measured at 122 GB/s) | `head-candidates.md` 1 |
| **weights** | **2.81** | 100% | **20.1** | user's measured bound |
| KV q4 at 500K | 4.655 | - | 33.1 | `loop-reuse.md` 0 |
| overhead (barriers, ctrl, router, gather, copies) | - | - | 18-25 | 71-78 ms measured minus 53.2 ms bytes |

Unit costs used throughout (all [A] from the 140.6 GB/s cold plateau and the exact
per-visit sizes):

| change | bytes/token | ms |
|---|---:|---:|
| one expert skipped per visit (1/8 of experts) | 107.5 MB | 0.77 |
| 25% of expert gate/up neurons (all 8 experts) | 135 MB | 0.96 |
| 25% of expert down neurons (all 8 experts) | 79.5 MB | 0.57 |
| 5% of dense blocks | 85 MB | 0.60 |
| one core layer removed (3 visits) | 165 MB | 1.17 |
| one loop pass removed (12 layers, 3->2) | 690 MB | 4.91 |
| 25% of the full head (candidate list, not exact) | 61.5 MB | 0.44 |

The measured cold plateau is **139.5-141.4 GB/s** for every read-only pattern over
>=180 MB; the expert GEMV is 136.0-137.1 GB/s, 97% of the stream
(`weight-path.md` 5.5). The 312.5 GB/s number does not reproduce and is not used.
The head runs at 122 GB/s because its IQ4_XS nibble dequant is instruction-bound;
its 2.02 ms is 246.05 MB / 122 GB/s, not 140.6.

---

## 2. What was screened, and the rules

A candidate is admitted only if it is **training-free** (no gradient training, QAT,
distillation, or recovery fine-tuning), **same precision** (no lower bit-width),
**inference-only** (post-hoc weight deletion is allowed; a new checkpoint trained
from scratch is not), and **quality-gated** at <= +2% PPL on the repository's 4K
baseline 8.3848 / 32K 8.5989. A gate must run on CPU in <= 1 hour; the shipped
`build/b12810-cpu-quant/llama-perplexity.exe` does 256 tokens in 20.7 s, so 4K is
~5.5 min and three arms fit in ~17 min.

Excluded by rule, before any merit discussion: QAT/ternary/Bonsai-style recipes,
GPTQ/AWQ/QuIP#, 2:4 quantised formats, distillation, 1-pass/2-pass students, and
any method whose published result uses recovery fine-tuning (SliceGPT's 99%
zero-shot, LLM-Pruner, MoE-I2, LaCo).

---

## 3. New measurements

### 3.1 The block-granularity penalty is 5x, and it is the binding term

`scripts/wina-block-gate.py` dequantises the real `blk.0`/`blk.6` Q8_0 and Q6_K
matrices from `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` and uses the real layer input
`results/raw/layer-seq/pair0/xin.bin` (2304 f32, norm 44.899). For each matrix it
compares two masks at the same fraction of dropped columns:

- `elem`: drop the lowest `|x_i| * ||W[:,i]||_2` elements (WINA/TEAL's ideal).
- `block`: drop the lowest aggregate-score blocks at the format's skip granularity
  (32 for Q8_0, 16 for Q6_K).

Relative output error `||Wx - W(x*mask)|| / ||Wx||` on the real weights [M]:

| matrix | format/block | 10% elem | 10% block | 25% elem | 25% block | 40% elem | 40% block |
|---|---|---:|---:|---:|---:|---:|---:|
| blk.6 q | Q8_0 / 32 | 0.0127 | 0.2231 | 0.0685 | 0.3760 | 0.1420 | 0.4911 |
| blk.6 k | Q8_0 / 32 | 0.0132 | 0.2291 | 0.0705 | 0.3888 | 0.1476 | 0.5118 |
| blk.6 v | Q8_0 / 32 | 0.0144 | 0.2169 | 0.0695 | 0.3771 | 0.1453 | 0.4879 |
| blk.6 gate | Q8_0 / 32 | 0.0119 | 0.1720 | 0.0578 | 0.3066 | 0.1203 | 0.3976 |
| blk.0 q | Q6_K / 16 | 0.0128 | 0.1551 | 0.0637 | 0.2809 | 0.1285 | 0.4016 |
| blk.0 gate | Q6_K / 16 | 0.0066 | 0.0807 | 0.0327 | 0.1599 | 0.0681 | 0.2386 |

The median block/element error ratio is **5.4x at 25%** (range 4.4-5.5x on the six
matrices) and **15-17x at 10%**. The energy accounting explains it: at 25% element
sparsity only **0.49-0.53%** of the score energy is removed; at 25% block sparsity
**13.4-14.7%** is removed, because the lowest quarter of the blocks still contains
13-15% of the energy. Block scores concentrate (a 32-block is a chi-square with 32
degrees of freedom; a 256-block is even tighter), so block selection is a much
weaker approximation than element selection.

**Consequence.** The literature's 25% element sparsity (WINA/TEAL) does **not**
become 25% bytes. To stay at the element-wise 25% error (3-7% per matrix), the
block mask can drop only ~5% of blocks; that is 0.085 GB of the 1.70 GB dense term
= **0.60 ms**, not 5.0 ms. At 10% block drop the error is 8-23% per matrix, which
is a different quality regime and must be gated end-to-end.

This is a statement about our representation at this block size, not about
activation sparsity in general. A finer skip granularity at the same precision
(e.g. per-32 scales in the expert IQ2 blocks) would recover most of the paper's
win, but it adds scale bytes and is a new format, not a free change; see section 6.

### 3.2 The router tail is real but not tiny (one token per layer)

The repository's `layer-attn` dumps the real top-8 router weights in
`results/raw/layer-seq/pair0-layer0.txt` and `pair1-layer1.txt`. The printed
`weights=` are the eight gate values (they sum to 8.0). Sorted and normalised [M]:

| layer | sorted top-8 normalised weights | K=7 mass | K=6 mass | K=5 mass | K=4 mass |
|---|---|---:|---:|---:|---:|
| blk.0 | .402, .170, .145, .0835, .0775, .0463, .0378, .0375 | 96.3% | 92.5% | 87.9% | 80.1% |
| blk.1 | .185, .140, .139, .1145, .1134, .1122, .1053, .0895 | 91.1% | 80.5% | 69.2% | 57.7% |

The margin between the 8th and 9th expert is **1.07e-3** at blk.0 and **1.02e-2**
at blk.1: the last slot is a near-tie, so a K=7 skip (or a top-6 mask before the
top-8, which promotes the 9th) replaces a 4-9%-weight expert with one of almost
the same weight. The *weight* loss is small; the *expert identity* change is the
risk. The core layers (6-17) are 76% of expert bytes and are **not** in this dump;
the two prelude layers are a warning, not a verdict.

For comparison, the paper's Qwen3VL-MoE-30B-A3B has the same 8-of-128 shape and
ProSE reports 100.8% of dense at 75% skip (average K=2) and 96.7% at 88% (K=1)
[L]. Our blk.1 tail mass at K=2 would be ~42%, which is a much larger perturbation
than a 8-10% tail. The difference is the router: sigmoid routing with top-8
renormalisation here, softmax routing there. **Do not port the paper's skip ratio;
port the threshold-and-measure method.**

### 3.3 The CPU PPL harness is fast enough for every gate

`build/b12810-cpu-quant/llama-perplexity.exe -m models/Inkling-2-Mini-UD-IQ2_XXS.gguf
-f fixtures/prompt-32k.txt -c 256 --chunks 1 -t 6` measured **20.72 s per 256-token
pass** (28.5 s wall including load), PPL 2.3533. A 4K PPL is ~5.5 min; a three-arm
A/B is ~17 min. This makes every gate below a same-hour experiment, not a GPU
campaign.

---

## 4. Ranked candidates

Ranking is by expected ms saved per gate-day, `ms x P(pass) / gate_days`; the ship
cost is a separate column because a cheap gate can hide an expensive kernel. The
P(pass) values are **[P]** estimates from the cited literature plus our measured
counter-signals, not measured results.

### 4.1 Per-token expert tail skipping (K=6 / threshold)

**What they measured.** ProSE (arXiv 2611.20885, Nov 2026) calibrates a per-layer
router threshold by minimising masked reconstruction error on 128 samples; on
Qwen3VL-MoE-30B-A3B (8 of 128, 48 MoE layers) it keeps 100.8% of the dense average
at 75% skip, 99.4% at 63%, and 96.7% at 88%. MoDES (arXiv 2511.15690, CVPR 2026)
reports 97.33% vs 86.66% at 88% skip, 2.16x prefill and 1.26x decode on
Qwen3-VL-MoE-30B. ACE (arXiv 2609.05228, Sep 2026) is calibration-free: a global
spectral proxy plus a router-conditioned score, 50% skip on Qwen3.6-35B-A3B with
-7.96% WikiText-2 PPL and +4.15 points over the strongest competing method. The
older "Not All Experts are Equal" (ACL 2024) established the skip-vs-prune
distinction.

**Mechanism.** After the top-8, drop slots whose router weight (or ACE score) is
below a per-layer threshold; either renormalise the survivors or mask before the
top-k so the 9th/10th are promoted. This is a per-token deletion, so it removes
whole expert matrices: no block penalty, no precision change.

**Our term.** Experts, 0.86 GB. One skipped expert per visit = 107.5 MB = 0.77 ms;
K=6 = 1.54 ms; K=4 = 3.08 ms.

**Estimated saving.** 1.54 ms at K=6 (central), 3.08 ms at K=4. Our real router
tail says K=6 keeps 92.5% (blk.0) / 80.5% (blk.1) of the weight mass; the core is
unknown. The 9th expert is a near-tie, so promotion may recover much of the loss.

**Quality risk.** Medium. The failure mode is a slow PPL rise on rare-topic
prompts, not a collapse. The existing 316-token trace supports top-6 selection
availability (98.7% of visits keep 6 of the top-8) but not the weight mass; the
new router dump is the missing measurement.

**Gate (<= 1 hour, CPU).** Patch the CPU llama.cpp fork's router to mask logits to
`-inf` before the top-8 (`INKLING_ROUTER_MASK=top6`), then run 4K PPL on the fixed
War and Peace fixture at 1K/4K context, three arms: baseline, top-7, top-6. Gate:
PPL <= +2% at top-7 (0.77 ms) ships immediately; top-6 (1.54 ms) ships at <= +2%;
top-5 (2.31 ms) is tested only if top-6 is <= +1%. Then the 18-question 500K
harness on the engine. The same patch can dump the 128 router weights per visit
for the core layers, which closes the "is the core like blk.0 or blk.1?" question.

**Cost.** Gate 0.5 day; ship 2 days (mask + renormalise + QA). Score
1.54 x 0.35 / 0.5 = **1.08**.

---

### 4.2 Expert neuron pruning (TENP / ENP), gate/up rows only

**What they measured.** TENP (arXiv 2606.09885, ACL 2026 Findings) keeps every
expert routable and prunes the least important intermediate neurons inside each
expert, using a projection-magnitude score on a few samples and a trapezoidal
allocation (aggressive in shallow layers, conservative in deep). On
DeepSeek-V2-Lite at 60% routed-expert sparsity and 63.76% activated parameters it
scores 51.98 vs 52.98 (-1.9%); on Qwen1.5-MoE-A2.7B 59.06 vs 61.16 (-3.4%). Pure
ENP at 60% activated parameters is much worse (43.80 vs 52.98 on DeepSeek, 55.88
vs 61.16 on Qwen), so the safe point is the combined trapezoid, ~30-36% active
parameter reduction. Less-Is-MoE (arXiv 2606.05538, EMNLP 2026) is the same family
with Fisher importance. Both are training-free calibration, not gradient training.

**Mechanism.** Remove output rows of `ffn_gate_up_exps` (the 2,304-row fused
gate/up matrix has 1,152 gate + 1,152 up; a neuron is one gate row and one up row)
and the corresponding column of `ffn_down_exps`. On this GGUF the gate/up row is
2304 input values in 9 IQ blocks, so **row deletion is byte-clean and needs no
re-quantisation**; the down column is a 32-value Q2_0 block, so column deletion
needs a re-block or is left in place.

**Our term.** Experts, 0.86 GB. 25% of gate/up = 135 MB = 0.96 ms; 25% of down =
79.5 MB = 0.57 ms; both = 1.53 ms. Gate/up only is the clean part.

**Estimated saving.** 0.96 ms at 25% gate/up; 1.53 ms if the down columns are also
re-blocked. The core layers are 76% of expert bytes and the paper's trapezoid
would keep them wider, so the realistic central value is **0.96-1.2 ms**.

**Quality risk.** Medium-high. The paper's 1-point drop is on a 16B model with
16-bit experts; our 26B model is 2-bit and less redundant. The 3-pass loop means a
"deep layer" and a "shallow layer" share the same core weights across passes, so
the trapezoid can only be allocated by physical layer, not by pass. Prune the
prelude/postlude more than the core.

**Gate (<= 1 hour, CPU).** First pass, no dequant: for one core layer's gate/up,
compute each output row's cheap norm proxy from its 9 IQ2 block scales `d`
(sum |d| over the 9 input blocks), rank the 1,152 gate rows, and drop the lowest
25% of gate+up row pairs in a patched GGUF (a row deletion, no re-quantisation),
then run 4K CPU PPL. If <= +2%, the full neuron-level gate (8 samples x 128
tokens, projection-magnitude ranking, 25% keep) is worth the 2-day calibration.
A faster first pass is the same PPL with the 8th expert's gate/up rows zeroed,
which is a 1/8 proxy.

**Cost.** Gate 0.5 day (block proxy) + 2 days (neuron calibration); ship 5 days
(variable per-expert row counts in the bank/GEMV). Score 0.96 x 0.30 / 0.5 =
**0.58** on the block proxy; the full gate score is 0.29.

---

### 4.3 Block-gated activation sparsity (WINA / TEAL)

**What they measured.** WINA (arXiv 2505.19427, ICML 2025 / ICLR 2026) gates input
features by `|x_i| * ||W[:,i]||_2`, training-free and calibration-free, with a
tight approximation bound; on Llama-2-7B/3-8B/Mistral-7B/Phi-4-14B, 25% sparsity is
within noise of dense, 40% loses ~1%, 50% ~1.5-2%, 65% ~4-7%. TEAL (arXiv
2408.14690, ICLR 2025 Spotlight) uses magnitude-only thresholds on every matrix;
on Llama-2-7B PPL 5.07 -> 5.09 at 25%, 5.22 at 40%, 5.43 at 50%, with 1.53x/1.8x
decode at 40/50%. Both are training-free; the speedups use column-major weights
and a sparse GEMV that loads only the selected columns.

**Mechanism.** Zero low-score input features, skip the corresponding weight
columns. On our formats the column block is 16/32/256 values, so the skip is
block-granular, which is the measured 5x penalty above.

**Our term.** All weights: dense 1.70 GB, experts 0.86, head 0.25.

**Estimated saving.** At the measured equal-error point (~5% dense block drop,
3% expert block drop because the IQ2 block is 256 values):
0.085 GB dense + 0.026 GB experts + 0.012 GB head = 0.123 GB = **0.88 ms**.
At 10% dense / 5% expert blocks the total is 0.238 GB = **1.69 ms**, but the
per-matrix dense error is 8-23% and P(pass) drops to ~0.10. This is the paper's
25% cut divided by the measured 5.4x block penalty.

**Quality risk.** Medium at 5% block drop; high at 10%. The per-matrix error at 5%
is 5-17% (blk.0 gate 5.3%, blk.6 k 16.1%), which is 2-3x the element-wise 25%
error. The block-wise greedy allocation (TEAL Algorithm 1) should spend the budget
on the matrices with the lowest block error (blk.0 gate/q) and skip the worst
(blk.6 k/v). A per-matrix allocation is the difference between 0.6 and 1.0 ms.

**Gate (<= 1 hour, CPU).** The block curve is already measured
(`results/raw/wina-block/gate.txt`). The remaining gate is a 4K PPL run with the
5%-block mask applied to the dense matrices of the CPU build (a small GGUF/weight
patch), and a second arm at 10%. Gate: PPL <= +2% at 5% (0.88 ms); <= +3% at 10%
(1.69 ms). No GPU, no new kernel.

**Cost.** Gate 0.25 day (PPL patch; the curve is done); ship 10 days (block-major
repack + sparse GEMV on IQ2/Q8_0/Q6_K, plus the head if included). The block-major
repack is byte-neutral but touches `build_bank`, the gather and three kernels.
Score 0.88 x 0.20 / 0.25 = **0.70** on the gate; 0.018 on ship cost.

---

### 4.4 Layer deletion / early exit (one core layer)

**What they measured.** ShortGPT (arXiv 2403.03853, ACL 2025 Findings) removes the
25% most redundant layers by Block Influence; on Llama-2-7B GSM8K falls to nearly
zero. Prune&Comp (arXiv 2507.18212, AAAI 2026) adds a training-free magnitude
compensation and recovers 5 of 12 removed layers to 93.19% QA on Llama-3-8B, still
a 6.8-point drop. Our own 2-pass ablation is the strongest datum: 4K PPL 8.3848 ->
14.4907 (+72.8%), 1K 3.3329 -> 7.4916 (+124.8%), and 4 passes is also +68.1%
(`early-exit.md`). The 3-pass count is a trained fixed point, not a convergence
point.

**Mechanism.** Delete a physical core layer (3 visits) or a whole loop pass (12
layers, 3->2). The weights are not read at all for the deleted visits.

**Our term.** Dense 1.70 GB + experts 0.86; one core layer = 165 MB = 1.17 ms; one
pass = 690 MB = 4.91 ms.

**Quality risk.** Very high. The measured 2-pass is +72.8% PPL; removing one core
layer is a smaller perturbation but still out-of-distribution for a fixed point.
The only plausible version is deleting one of the 12 core layers *and* keeping the
3-pass count, which is not supported by `loop.count` and needs a graph patch.

**Gate (<= 1 hour, CPU).** 4K CPU PPL with one core layer skipped (the CPU build's
`--override-kv` cannot delete a single layer, so a small GGUF/graph patch is
needed). Gate: <= +2%. Expect fail; the value of the gate is to close the family
with a local measurement rather than a paper.

**Cost.** Gate 0.25 day; ship 1 day. Score 1.17 x 0.05 / 0.25 = **0.23**.

---

### 4.5 The head: no exact bound, 0 ms

**What was measured.** `head-candidates.md` dequantised all 201,024 IQ4_XS rows and
evaluated row-norm, 9-block, 72-sub-block, and low-rank bounds against the real
logits. Every bound includes **all 201,024 rows**: the minimum sub-block bound is
120.7 vs the raw max 41.98 (2.9x), the row-norm bound is 161.0 vs 41.98 (3.8x).
The top1-top2 capped margin is **0.0037** (raw 0.0135), so an exact greedy sketch
must resolve 0.0037; the rank-1024 residual is 0.329 and the sketch is 411 MB,
larger than the 246 MB head. A static 32K list has no bound and its argmax recall
is unmeasured; sampling with a list changes the partition function.

**Mechanism.** None that is exact and cheaper than the head. A learned certificate
or cluster tree is training; a candidate list is approximate; a low-rank head is
larger at these bits (break-even rank 605 at f16, and the spectrum is flat).

**Our term.** Head 0.25 GB / 2.02 ms. A hypothetical 32K list would save 0.44 ms if
exact; it is not.

**Gate.** No gate. The family is closed by the measured bound, not by a quality
run. Re-open only with a certified per-row residual < 0.26 of the row norm and a
sketch smaller than 246 MB.

**Cost.** 0. Score 0.

---

### 4.6 Ranked table

| rank | method | term | bytes saved | ms saved | P(+2%) | gate days | ship days | gate score | ship score | verdict |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | expert tail skip K=6 | experts | 215 MB | 1.54 | 0.35 | 0.5 | 2 | **1.08** | 0.27 | test first; real router tail says 80-93% mass kept |
| 2 | WINA/TEAL 5% blocks | dense+exp+head | 123 MB | 0.88 | 0.20 | 0.25 | 10 | **0.70** | 0.018 | curve already measured; 5.4x block penalty |
| 3 | TENP gate/up 25% | experts | 135 MB | 0.96 | 0.30 | 0.5 | 5 | **0.58** | 0.06 | block-scale proxy gate in 1 h |
| 4 | layer delete 1 core | dense+exp | 165 MB | 1.17 | 0.05 | 0.25 | 1 | 0.23 | 0.06 | close with a 1-h PPL run |
| 5 | head exact bound | head | 0 | 0 | 0.00 | 0 | 0 | 0 | 0 | closed by measurement |

The combined best case is 3.38 ms if ranks 1-3 all pass, 4.92 ms if rank 1 is K=4
and ranks 2-3 pass. Neither is a 50 tok/s path; both are a 5-6% token improvement.

Ranks 2 and 3 are a near-tie: WINA's 0.70 is within the P uncertainty of TENP's
0.58, and its 10-day ship cost is 2x TENP's 5-day. If the next experiment is chosen
purely by gate cost, WINA is second; if by shipped value, TENP is second. Both
should be gated in the same week.

---

## 5. Families that cannot work without training or a precision change

### 5.1 Cross-layer weight sharing / layer merging (YOCO, CLA, LaCo, ShortGPT)

YOCO (arXiv 2405.05254) and CLA (cross-layer attention) require training the shared
cache/weights; the repository's `lit-kv-2026.md` already marks them training-only.
LaCo (layer collapse) and ShortGPT's layer removal are training-free but change the
function: ShortGPT's 25% removal collapses GSM8K, and LaCo's own 27% point is 38.41
vs 44.52 dense on Llama-2-7B. On this model the core block is already weight-shared
across the 3 passes; the 1.70 GB read is not redundancy, it is the loop dependency
(`loop-reuse.md`: pass 1 layer 6 cannot start before pass 0 layer 17). The only
exact reuse is to hold the 471.74 MB core block resident, which the 96 MB Infinity
Cache cannot; or to batch m>=3, which is KV-blocked. **No training-free exact
cross-layer byte cut exists here.** A trained 1-pass/2-pass student is the real
version and is excluded by the operator.

### 5.2 Low-rank, shared bases, D2-MoE, MoE-SVD, low-rank residual correction

At 2.06 bits/weight the arithmetic is decisive. A 2304x2304 matrix is 1.367 MB at
2.06 bits. A rank-r f16 factorization is `2*r*2304*2 = 9216*r` bytes; break-even is
**r = 148** (6.4% of rank). A rank-r 2-bit factorization is 1187*r bytes; break-even
is **r = 1152** (50%). D2-MoE (arXiv 2502.17298, ICML 2025) and MoE-SVD (ICML 2025)
are training-free but were measured against 16-bit experts; their shared base +
low-rank delta is *larger* than the 2-bit expert unless the delta is rank <150.
A low-rank residual correction fitted post-hoc has the same problem: it adds bytes
to recover quality, and at 2 bits the correction costs more than the bytes it could
enable you to prune. The head is no better: break-even rank 605 at f16 and a flat
spectrum (rank 64 = 18% energy, rank 1024 = 89%). **This family cannot reduce bytes
at this precision; it is excluded by the representation, not by training.**

### 5.3 SliceGPT and other dimension slicing

SliceGPT (arXiv 2401.15024, ICLR 2024) is post-training and can remove 25% of the
embedding dimension, but the "99% zero-shot" headline uses recovery fine-tuning
(LoRA, 1k-5k sequences). Without RFT the measured WikiText-2 PPL is 5.47 -> 7.24
(+32%) at 25% on Llama-2-7B and 3.32 -> 4.60 (+38%) on Llama-2-70B; 10% is +7.7%
and +11%. Our gate is +2%, so the training-free slice is quality-blocked at 10-25%.
A 5% slice might be +2-3% for 0.14 GB (1.0 ms), which is not worth the surgery.
**The useful version needs RFT; excluded.**

### 5.4 SparseGPT / Wanda / 2:4 weight pruning

SparseGPT (arXiv 2301.00774) is one-shot and training-free, but its 50%
unstructured mask does not reduce DRAM bytes at m=1 (the kernel still reads the
dense lines unless it has a sparse format, and the indices cost bytes), and its 2:4
point on Llama-2-7B is PPL 8.69 vs 5.47 dense (+59%, from SliceGPT's Table 1).
On a 2.06-bit model with a 68-byte block codebook, a 2:4 mask is a new format and a
new quantisation; the quality budget is already spent. **Excluded by quality and by
the lack of a byte-clean sparse layout.**

### 5.5 Expert pruning (REAP, RAZOR, SEER-MoE, EASY-EP, HC-SMoE, DERN)

These remove or merge experts in the *store*. A token still reads top-k experts, so
the active bytes/token are unchanged. The repository's Razor rejection is a quality
result; even a perfect Razor would save **0 ms** of the 20.1 ms, because it changes
which experts are resident, not how many are read. Use expert pruning for fit and
cold-path latency (the 5.10 GB bank), not for the weight term. The one exception is
TENP/ENP, which prunes *inside* the expert and therefore does reduce active bytes.

### 5.6 Weight prefetch / overlap / the 6700 async copy queue

The 20.1 ms is a DRAM read by the GEMV, not a host->device copy; the copy queue
cannot feed the GEMV faster than the 140.6 GB/s stream. The measured cold matrix
shows every pattern converges to 139.5-141.4 GB/s, the real GEMV is at 136-137
(97%), and the depth/pipeline variants are neutral or slower (`weight-path.md`
5.2-5.4). The 6700's async queue is useful for the **4.1 ms expert gather** (host
store -> VRAM, PCIe 12.6 GB/s), which is a separate latency term counted in
`lookup`, not in the 2.81 GB. Hiding the gather behind attention is a real ~4 ms
opportunity, but it is not a weight-byte reduction and it does not change the 20.1
ms bound. **0 bytes; do not count it as a weight lever.**

### 5.7 Expert early exit (skip the down projection)

The expert output is `down(SiLU(gate(x)) * up(x))`. If you skip the down
projection, the expert contributes zero, but you have already read gate/up (63% of
the expert bytes); skipping the whole expert saves 100% of its bytes and is
strictly better. A per-expert early exit that thresholds the *intermediate norm*
could skip the down only when the expert is weak, saving 37% of that expert's
bytes, but the router weight already gives a cheaper signal and whole-expert
skipping dominates it. **No published training-free method claims this variant;
it is dominated, not forbidden.**

### 5.8 Speculative batching / m>1

This is the one exact lever: read each weight once for m tokens. The repository
measured it: a 4-token verification pass costs **3.08x** a plain pass with 1.48
accepted tokens, so tokens/pass ~1.27 and wall time ~1.00x (`spec-decode.md`).
The reason is the 500K KV term: each extra query reads the same 4.6 GB of KV, so
the weight amortisation (15 ms) is smaller than the extra KV (3 x 33 ms). At 16K,
where KV is small, the same path is 30.54 vs 38.53 tok/s (slower) because the
draft/verification overhead dominates. **The exact m>1 lever is real but blocked by
KV, not by weights.** If the KV read per verification fell to <=1/3, m=3 would
save 0.94 GB of loop re-read (6.7 ms) and the weight term would fall to 1.86 GB /
13.2 ms. That is the constraint to relax, and sparse KV is already quality-blocked.

---

## 6. The exact lever and what must relax

At m=1 the active read is 2.81 GB/token. The unique resident dense weights are
752 MB and the unique expert read is 0.86 GB; reading each unique weight once would
be 1.86 GB, a 0.95 GB (6.7 ms) saving. The 3-pass loop is the only reason the
dense term is 1.70 GB instead of 0.75 GB, and `loop-reuse.md` proves the dependency
is strict. So the m=1 bound is not an implementation artifact; it is the product
of (unique active bytes) x (1 + 2 re-reads).

The five ways to break it, with their measured/cost status:

| lever | weight term | new cost | status |
|---|---:|---|---|
| lower precision (1.5 bits) | 2.81 -> ~2.1 GB, 20.1 -> 15 ms | operator excludes | excluded |
| 1-bit / ternary | 2.81 -> ~1.4 GB, 20.1 -> 10 ms | QAT/training; operator excludes | excluded |
| m>=3 with KV sharing | 2.81 -> 1.86 GB, 20.1 -> 13.2 ms | KV read must fall 3x; sparse KV quality-blocked | blocked |
| trained 1-pass/2-pass student | 2.81 -> 1.43/2.12 GB, 20.1 -> 10.2/15.1 ms | training; 2-pass untrained is +72.8% | excluded |
| finer block format at same bits | 5% block drop -> 0.88 ms; 25% block drop -> 3.2 ms if error held | +12% scale bytes, new format, re-quantisation | not free; ~3 ms best case |

The "finer block format" row is the only one that stays inside the operator's
constraints without training or lower precision, and it is not a free win: adding
a 1-byte sub-block scale per 32 values to IQ2_XXS adds 0.25 bits/value (2.06 ->
2.31, +12% bytes) and requires re-encoding the weights, which is a representation
change with its own quality risk. At 25% block sparsity the net is
0.75 x 1.12 = 0.84 of the original bytes, a 16% cut of the dense/expert term
(~3.2 ms), not the 10x the 50 tok/s target needs. It is a real project, but it is
not a paper port and it does not close the gap.

**The honest bottom line.** The 2024-2026 training-free literature has three useful
mechanisms for this box: per-token expert skipping (1.5 ms), expert neuron pruning
(1.0 ms), and block-gated activation sparsity (0.9 ms). Together they are ~3.4 ms,
5% of the token, and they all fit in one CPU-gated week. No training-free method
reduces the 2.81 GB by 2x, because the 2-bit block representation makes
reparameterisation larger and the 3-pass m=1 schedule makes the re-read mandatory.
The exact constraint that must relax is **m>=3 with a 3x cheaper KV read**, or the
operator's precision/training rules.

---

## 7. Reproduction

```powershell
cd C:\Users\kiash\inkling-500k
# block-granularity gate (CPU, real GGUF + real xin)
C:\Users\kiash\machina\.venv\Scripts\python.exe scripts\wina-block-gate.py
# raw output
Get-Content results\raw\wina-block\gate.txt

# CPU PPL harness timing (256 tokens, 20.7 s/pass)
.\build\b12810-cpu-quant\llama-perplexity.exe `
  -m models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  -f fixtures\prompt-32k.txt -c 256 --chunks 1 -t 6
```

The router-tail numbers are in
`results/raw/layer-seq/pair0-layer0.txt` (blk.0) and `pair1-layer1.txt` (blk.1),
lines beginning `full cpu ref:` and `full: gpu top8`.

---

## 8. Honesty notes

- The block-granularity measurement uses **one real activation per layer**
  (`pair0/xin.bin`, blk.0 and blk.6) and per-matrix output error, not end-to-end
  PPL. It establishes the 5x block penalty; it does not establish the PPL cost of a
  5% block mask. That is the remaining gate.
- The router-tail measurement is **one token per layer**, blk.0 and blk.1 only.
  The core layers 6-17 are 76% of expert bytes and are not in the dump. The
  blk.1 distribution (tail 9%) is the more conservative prior; the gate must dump
  the core.
- The literature numbers are on Llama-2/3, Mistral, Phi-4, Qwen3VL, KimiVL,
  DeepSeek-V2-Lite and Qwen1.5-MoE, at 16-bit or 4-bit weights. None is a 2.06-bit
  26B looped model at 500K. The mechanisms port; the ratios do not.
- P(pass) values are **[P]**, not measurements. They combine the cited paper's
  retention with our counter-signals (block penalty, router tail). The gates are
  designed to replace them with measurements in <= 1 hour each.
- The 140.6 GB/s cold plateau is the measured median of the flush protocol; the
  old 312.5 GB/s stream is not reproducible and is not used. The head's 122 GB/s is
  a separate instruction-bound rate.
- No GPU binary was launched and no cargo build was run. The CPU PPL run used the
  shipped `b12810-cpu-quant` binary; the block gate used the shipped GGUF and the
  committed `xin.bin`.
