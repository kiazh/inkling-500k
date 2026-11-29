# Weight reduction: the 100 tok/s byte budget at 500K

Date: 2026-11-29. CPU-only study. No GPU run, no training run, no model change.
Every token/s number here is a **byte/bandwidth model** built from measured component
rates; it is not an end-to-end decode. **No 50 or 100 tok/s claim is made.**
`docs/MASTER-HANDOFF.md` is not modified.

Inputs:

- `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` tensor table (26.07B params, 8.474 GB).
- `results/raw/loop-bytes.txt` exact per-layer, per-visit byte counts.
- `results/raw/moe-cache-tune-32k/run-640-0.trace` MCT1 MoE trace, 316 clean decode
  tokens, 30 host-layer visits/token, 8 expert ids per visit.
- Measured rates: q4 KV attention 255 GB/s (18.07 ms for 8 global visits at 500K),
  312 GB/s stream ceiling, in-graph IQ4_XS head 91 GB/s, sparse-KV scan times from
  `docs/MASTER-HANDOFF.md` section 0d.

Raw analysis: `scripts/weight_reduction.py` writes
`results/raw/weight-reduction/{summary.json,experts.csv,layers.csv,prune.csv,head.csv,loop.csv,time.csv,student.csv,report.txt}`.

## 0. The budget, and why the naive answer is wrong

100 tok/s = 10 ms/token. At the two measured bandwidths:

| Bandwidth | Bytes available in 10 ms |
|---|---:|
| 255 GB/s (attention pattern) | **2,550 MB** |
| 312 GB/s (sequential stream ceiling) | **3,120 MB** |

The current exact traffic is **7,465.9 MB/token**:

| Component | MB/token | Share |
|---|---:|---:|
| Attention weights (3x core + 1x outer) | 1,246.1 | 16.7% |
| Experts, 8/128 active | 920.4 | 12.3% |
| FFN dense / router | 57.1 | 0.8% |
| Loop control (F32) | 341.1 | 4.6% |
| Output head | 246.1 | 3.3% |
| **Weights total** | **2,810.7** | **37.6%** |
| KV q4 at 500K (8 global + 40 SWA) | 4,655.2 | 62.4% |
| **Total** | **7,465.9** | |

At 255 GB/s that is 29.28 ms = 34.16 tok/s byte ceiling; the measured kernel floor is
33.8 ms = 29.6 tok/s. The 100 tok/s target is a **2.93x byte reduction**, not a 2.93x
kernel-speedup.

The decisive arithmetic is the KV floor. A 1-pass model still has four global-attention
visits (layers 5, 11, 17, 23). At 500K, q4 K+V is 576 MB per global visit, so dense KV is
**2,304 MB = 90% of the 2,550 MB budget** at 255 GB/s (74% at 312). No weight-reduction
scheme can reach 100 tok/s with dense q4 KV: even a zero-byte model would spend 9.0 ms on
KV reads alone. **At the current four global layers, 100 tok/s at 500K requires sparse KV,
independent of the weight path.**

That reframes the four levers:

| Lever | Max byte cut | Verified? | Changes the model? |
|---|---:|---|---|
| Sparse KV (per-head 25% -> 10% -> 5%) | -3.5 GB | Attention error measured (1.22% / 4.44% / 4.97%) | No, but scan cost |
| 1-pass instead of 3-pass | -3.71 GB | Quality **fails untrained** (+72.8% PPL at 2-pass) | Yes, needs training |
| Expert pruning 50% | -3.64 GB of **store**, 0 MB/token | Selection share measured | Yes (router mask) |
| Head candidate list | -0.21 GB | Prior only; recall unmeasured | Inference only |

The one exception to the sparse-KV requirement is an architecture change: a student with
two global layers instead of four halves dense KV to 1,178 MB (row 13), which does allow
100 tok/s at 255 GB/s without a sparse selector. It is the largest quality bet in this
document and is treated separately in section 4.1.

Expert pruning is the surprise: it removes **half the expert store and none of the
per-token bytes**, because a token still reads 8 experts per visit. Its value is fit and
cold-path latency, not bandwidth. The doc treats it that way.

## 1. Expert pruning

### 1.1 What was measured

The trace is 316 clean decode tokens of a 32K run with `--n-cpu-moe 14`, so it logs
physical layers 0-13: prelude 0-5 once and core 6-13 three times. For the full 24-layer
model the same transplant as `docs/expert-prefetch.md` is used: layers 14-17 borrow the
routing sequences of 10-13 (core, 3 visits), layers 18-23 borrow 0-5 (outer, 1 visit).
Per-layer statistics are real routing data; token-level joint statistics are a model.
316 tokens is a thin calibration window; a 500K prefill histogram is the production
calibrator and is strictly better.

There are **121,344 selections** (316 tokens x 48 visits x 8). 493 of the 3,072
(layer, expert) slots are never selected in this window. The distribution is extremely
skewed:

| Slice of the 3,072 entries | Share of selections |
|---|---:|
| Hottest 25% | 82.1% |
| Hottest 50% | 96.5% |
| Hottest 75% | 99.7% |
| Coldest 25% | **0.27%** |
| Coldest 50% | **3.51%** |

### 1.2 Layer ranking

Expert bytes per token are the visit-weighted active bytes (`loop-bytes.txt`). Store is
all 128 experts of the layer.

| Layer | Visits | Distinct used | Store/expert MiB | MB/token | Share of expert bytes | top-64 coverage |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 98 | 1.70 | 14.27 | 1.55% | 97.2% |
| 1 | 1 | 102 | 1.70 | 14.27 | 1.55% | 96.0% |
| 2 | 1 | 110 | 1.70 | 14.27 | 1.55% | 92.4% |
| 3 | 1 | 116 | 1.70 | 14.27 | 1.55% | 92.7% |
| 4 | 1 | 115 | 1.70 | 14.27 | 1.55% | 91.5% |
| 5 | 1 | 110 | 2.73 | 22.89 | 2.49% | 95.5% |
| 6 | 3 | 114 | 1.70 | 42.80 | 4.65% | 93.1% |
| 7 | 3 | 110 | 2.02 | 50.76 | 5.52% | 95.9% |
| 8 | 3 | 110 | 2.73 | 68.68 | 7.46% | 97.0% |
| 9 | 3 | 99 | 2.89 | 72.66 | 7.89% | 97.7% |
| 10 | 3 | 106 | 2.18 | 54.74 | 5.95% | 96.6% |
| 11 | 3 | 112 | 2.89 | 72.66 | 7.89% | 96.9% |
| 12 | 3 | 104 | 2.02 | 50.76 | 5.52% | 95.3% |
| 13 | 3 | 100 | 2.02 | 50.76 | 5.52% | 97.6% |
| 14 | 3 | 106* | 2.02 | 50.76 | 5.52% | 96.6%* |
| 15 | 3 | 112* | 2.18 | 54.74 | 5.95% | 96.9%* |
| 16 | 3 | 104* | 2.33 | 58.72 | 6.38% | 95.3%* |
| 17 | 3 | 100* | 2.89 | 72.66 | 7.89% | 97.6%* |
| 18 | 1 | 98* | 2.73 | 22.89 | 2.49% | 97.2%* |
| 19 | 1 | 102* | 3.05 | 25.55 | 2.78% | 96.0%* |
| 20 | 1 | 110* | 2.33 | 19.57 | 2.13% | 92.4%* |
| 21 | 1 | 116* | 2.33 | 19.57 | 2.13% | 92.7%* |
| 22 | 1 | 115* | 2.18 | 18.25 | 1.98% | 91.5%* |
| 23 | 1 | 110* | 2.33 | 19.57 | 2.13% | 95.5%* |
| **sum** | **48** | | **7,251 MB store** | **920.4** | 100% | 95.4% mean |

`*` transplanted sequence, real sizes.

Ranking: **core 6-17 = 76.1% of expert bytes/token and 51.5% of the store**; prelude
10.2% of bytes / 20.8% of store; postlude 13.6% / 27.7%. The three most expensive layers
are 9, 11 and 17 (72.66 MB/token each, 7.89% each). The cheapest are the 1x layers 0-4
(14.27 MB each).

The hottest single experts confirm the same skew (share of all 121,344 selections):

| Rank | (layer, expert) | Selections | Share |
|---:|---|---:|---:|
| 1 | (7, 78) | 823 | 0.68% |
| 2 | (12, 12) | 811 | 0.67% |
| 3 | (16, 12) *transplant* | 811 | 0.67% |
| 4 | (10, 61) | 690 | 0.57% |
| 5 | (14, 61) *transplant* | 690 | 0.57% |
| 6 | (9, 114) | 646 | 0.53% |
| 7 | (8, 102) | 617 | 0.51% |
| 8 | (10, 11) | 602 | 0.50% |

No single expert is load-bearing: the hottest is 0.68% of selections. 493 of 3,072
entries (16%) are never selected in this window. The tail is the lever, not any one head.

### 1.3 Prune scenarios: 25% and 50%

Four policies. "Global" ranks all 3,072 entries by visit-weighted count; "per layer"
removes the coldest 32/64 of every layer; "core only" removes only core experts.

| Plan | Entries | Store removed MB | Store left MB | Selection loss | Visits untouched | Mean survivors of top-8 | Core / outer |
|---|---:|---:|---:|---:|---:|---:|---:|
| global cold 25% | 768 | 1,813.7 | 5,437.6 | **0.27%** | 97.95% | 7.98 | 359 / 409 |
| global cold 25%, per byte | 768 | 1,866.1 | 5,385.2 | 0.27% | 98.00% | 7.98 | 372 / 396 |
| per-layer cold 25% | 768 | 1,812.8 | 5,438.5 | 0.33% | 97.44% | 7.97 | 384 / 384 |
| core-only cold 25% | 384 | 931.8 | 6,319.5 | 0.14% | 98.95% | 7.99 | 384 / 0 |
| global cold 50% | 1,536 | **3,640.3** | **3,611.1** | **3.51%** | 79.02% | 7.72 | 653 / 883 |
| global cold 50%, per byte | 1,536 | 3,681.3 | 3,570.0 | 3.57% | 78.88% | 7.71 | 665 / 871 |
| per-layer cold 50% | 1,536 | 3,625.7 | 3,625.7 | 4.17% | 74.41% | 7.67 | 768 / 768 |
| core-only cold 50% | 768 | 1,883.9 | 5,367.4 | 2.56% | 83.23% | 7.80 | 768 / 0 |

Reading:

- Global ranking is the best policy per byte removed. At 50% it touches all 24 layers
  (40-87 entries each), not whole layers, so it keeps each layer's specialist tail while
  removing the shared cold tail.
- **Rank matters.** Of the 4,265 pruned selections at global 50%, 2,177 (51%) are at rank
  6-7, 1,203 (28%) at rank 4-5, and 885 (21%) at rank 0-3. The removed mass is
  concentrated where the router weight is smallest.
- 98.7% of visits keep at least 6 of the top-8 after a 50% prune. That is the condition
  for a top-6 variant to be trace-determinable (section 1.4).

### 1.4 Bytes/token: pruning is not a bandwidth lever

Active expert bytes are `8 experts x per-visit size`, unchanged by pruning. A token still
reads 8 experts. What changes is the store and the cold path. The only ways pruning cuts
bytes/token are top-k reduction, a dense fallback, or a smaller cache.

| Change | Expert MB/token | Delta vs 920.4 |
|---|---:|---:|
| 8 of 128 (current) | **920.4** | - |
| 7 of 128 | 805.3 | -115.1 |
| 6 of 128 (after 50% prune) | **690.3** | **-230.1** |
| 5 of 128 | 575.2 | -345.2 |
| 4 of 128 | 460.2 | -460.2 |
| 50% prune, dense FFN fallback in every layer | 358.1 (48 x 7.46 MB) | -562.3 |

Top-6 is the only cut that is both large and trace-supported: with 98.7% of visits keeping
six or more of today's top-8, a 64-expert layer selecting 6 has a measured, not guessed,
selection path in 98.7% of visits. The other 1.3% need a rank-9+ expert and are
unmeasured.

A dense FFN fallback (one 13.27M-param FFN at 4.5 bpw = 7.46 MB, read every visit) saves
562 MB/token but collapses 128 experts to one per layer. That is a distilled student in
all but name; it is not a pruning operation.

### 1.5 Quality risk

Measured exposure: 0.27% (25%) and 3.51% (50%) of selections, 98% / 79% of visits
untouched, and a rank-6/7 skew.

Unmeasured: the router *weight mass* on the pruned experts. The trace records ids, not
sigmoid weights. A 3.5% selection share that is mostly rank 6-7 is plausibly 1-2% of the
normalized router mass, but that is an inference, not a measurement. The substitution
(the 9th expert taking the slot) also changes the layer output even at equal mass.

Risk rating: **low at 25%, medium-low at 50%**. The failure mode is slow, not
catastrophic: a gradual PPL rise, worse on rare-topic prompts.

Cheap gate (one patch, two PPL runs, no new kernel): mask the pruned experts' router
logits to `-inf` before the top-8, run 4K and 32K PPL against the 8.3848 / 8.5989
baselines. Ship at **<= +2%**; try 25% at +2-5%; reject above +5%. Then re-run the
18-question 500K harness. A 500K prefill histogram should replace the 316-token trace
before any production plan is frozen.

### 1.6 Cache and fit impact

At 500K the non-expert budget is fixed: KV 4,655 MB + dense 1,050 MB + workspace 500 MB
= 6,205 MB. The card is 10,740 MB, so at most **4,535 MB of expert store can be
resident**. That is a **37.5% prune**; 50% leaves 924 MB of slack.

| Prune | Store GB | 500K all-resident? | Cache needed | Cold path | PCIe time |
|---|---:|---|---:|---:|---:|
| 0% | 7.25 | no (13.46 GB) | 4 GiB | 16.4 MB/token | 1.3 ms |
| 25% | 5.44 | no (11.65 GB) | ~4.0 GiB (store 5.44) | ~5-10 MB/token est. | 0.4-0.8 ms |
| **38%** | **4.50** | **yes (10.70 GB)** | 0 | 0 | 0 |
| 50% | 3.61 | yes (9.82 GB) | 0 | 0 | 0 |

The speed effect is **+1.0-1.3 ms/token at best** (the measured 16.4 MB/token cold path at
12.7 GB/s), i.e. 35.1 -> 33.8 ms in the serial cold-path model, ~+1 tok/s. It removes a
failure mode and frees 4 GiB of VRAM, but that VRAM has no buyer at 500K: q8 KV needs
+2.0 GB for shared-only and +4.1 GB uniform, and a bigger cache cannot beat zero misses.

**Verdict: expert pruning is a fit/latency lever. It does not move the 2.93x bandwidth
gap. Its 50% point is still worth building because it eliminates the expert stream and
the 10.5 GB fit risk, and because it is the cheapest quality experiment on the list.**

## 2. Head and vocabulary

### 2.1 Cost

`output.weight` is 201,024 rows x 2,304 at IQ4_XS (type 23), **246.05 MB/token**, 3.3% of
weight bytes. Measured: 40 GiB/s kernel-only (5.7 ms), 91 GB/s in-graph (2.74 ms in the
M14 26 ms graph). The kernel is instruction-bound on nibble dequant, not bandwidth-bound,
which is why a smaller head buys more than its byte share suggests.

At the 255 GB/s byte model the head is 0.96 ms; at the measured 91 GB/s it is 2.70 ms. On
the 100 tok/s budget it is 10% of the bytes but only 1 ms; on the current graph it is 10%
of the time.

### 2.2 Candidate list

Score only K rows. Bytes = 246.05 x K / 201,024.

| K | MB | ms @ 91 GB/s | ms @ 255 | Saved vs full @ 91 |
|---:|---:|---:|---:|---:|
| 8,192 | 10.03 | 0.110 | 0.039 | 2.59 |
| 16,384 | 20.05 | 0.220 | 0.079 | 2.48 |
| **32,768** | **40.11** | **0.441** | **0.157** | **2.26** |
| 65,536 | 80.21 | 0.881 | 0.315 | 1.82 |
| 100,000 | 122.40 | 1.345 | 0.480 | 1.35 |

The prior is favorable but not sufficient. The real 499,995-token War and Peace prompt has
only **14,448 distinct tokens**; its top-8k unigram covers 98.27% of occurrences and its
top-16k covers 100%. That says a 16-32K list is plausible for document QA; it says nothing
about generation, where the argmax distribution is not the document unigram.

### 2.3 Hierarchical softmax

Two-level: C cluster centroids x 2,304 (same 4.25 bpw), then the top-8 clusters x
(201,024/C) rows.

| C | Cluster MB | Leaf MB | Total MB | ms @ 91 | ms @ 255 |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.63 | 3.84 | 4.47 | 0.049 | 0.018 |
| 1,024 | 1.25 | 1.92 | 3.18 | 0.035 | 0.012 |
| 2,048 | 2.51 | 0.96 | 3.47 | 0.038 | 0.014 |

That is an 80x byte cut and ~2.7 ms saved at 91 GB/s. But it is **not exact**: the cluster
score is a centroid inner product, and the softmax denominator is over a subset. Exact
greedy is possible only with a provable per-cluster upper bound (Cauchy-Schwarz), which is
loose here because all 201K rows have similar norms; a trained cluster tree is required to
make the bound tight. Exact temperature/top-p sampling is not possible at all without all
logits.

### 2.4 Quality risk and gate

- **Greedy with a candidate list is exact when the argmax is in the list.** That is a
  measurable recall, not a quality guess.
- **Sampling with a candidate list is biased**: the partition function omits the tail. For
  temperature 0.7-1.0 this is a real distribution change. Ship greedy-first; gate sampling
  separately.
- **Hierarchy** adds a learned approximation on top; it is a training project, not an
  inference patch.

Gate: dump logits for 4K, 32K and 500K prompts, then measure (a) argmax recall, (b) top-5
recall, (c) KL of the temperature-1 distribution, for lists built from (i) prompt unigram,
(ii) previous-token top-32 + unigram, (iii) 64K static. Ship greedy at argmax recall
>= 99.5%; ship sampling only at KL <= 0.02 nats. The existing 18-question harness catches
entity/numeric tails that recall averages hide.

**Verdict: -2.26 ms on the measured M17 graph (26.03 ms / 38.4 tok/s -> 23.77 ms /
42.1 tok/s), -0.8 ms on the 100 tok/s byte budget. Cheap, low risk for greedy, not a structural lever.**

## 3. Layer and loop reduction

### 3.1 The 3-pass loop is a trained fixed point, not a convergence curve

`loop.start=6, loop.end=18, loop.count=3`. Measured ablations (`docs/MASTER-HANDOFF.md`
0e):

| Count | 4K PPL | vs 8.3848 | 1K PPL | vs 3.3329 |
|---:|---:|---:|---:|---:|
| 3 (trained) | 8.3848 | - | 3.3329 | - |
| 2 | 14.4907 | **+72.8%** | 7.4916 | **+124.8%** |
| 4 | 14.0961 | **+68.1%** | - | - |

Both directions are bad, and 4 is as bad as 2. That rules out "the loop is converging, so
one pass is enough": the model was optimized for exactly three passes, and the third pass
carries information the first two do not. Generation degenerates into repetition at 2.

### 3.2 2-pass byte and time model

| Passes | Visits | Weights MB | Dense KV MB | Total MB | 255 GB/s | 312 GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 48 | 2,810.7 | 4,655.2 | 7,465.9 | 34.2 | 41.8 |
| 2 | 36 | 2,120.4 | 3,491.4 | 5,611.8 | 45.4 | 55.6 |
| 1 | 24 | 1,430.1 | 2,327.6 | 3,757.7 | 67.9 | 83.0 |

With the measured scan-inclusive attention times (13.55 ms for 2-pass, 9.04 for 1-pass):
2-pass = 45.7 / 49.1 tok/s, 1-pass = 68.3 / 73.4. The handoff's 5,609 MB / 45.5 for 2-pass
matches within rounding.

So an untrained 2-pass is +33% speed for +72.8% PPL: a bad trade, already closed. The
interesting version is the trained one (section 4).

### 3.3 Removing physical layers

One core layer is three visits: 3 x (26.0 attention + 19.5 experts average + 9.5 loop) =
**~165 MB/token, 2.2% of total**. Removing a *global* core layer (11 or 17) also removes
3 x 576 MB of KV, which looks like 25% of traffic, but those are the two layers that carry
long-range attention across the loop, and the global-layer ablation has never survived a
quality gate. Layer removal is not a credible byte lever on its own.

### 3.4 The structural option

Only training changes the pass count safely. A student trained at 2 or 1 passes can
recover a large part of the teacher's function; an inference-time override cannot. The
untrained 2-pass failure is evidence that the computation is not redundant, not evidence
that a trained 2-pass cannot work.

## 4. A 1-pass or 2-pass distilled student

### 4.1 Byte and parameter target

Same width, same expert count, trained at a lower pass count. Reads scale with visits;
parameters do not (the loop already shares core weights across passes).

| Student | Visits | Weights MB | Dense KV MB | Total MB | Token-active params | 255 GB/s | 312 GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3-pass (teacher) | 48 | 2,810.7 | 4,655.2 | 7,465.9 | 5.26B | 34.2 | 41.8 |
| 2-pass | 36 | 2,120.4 | 3,491.4 | 5,611.8 | 3.95B | 45.4 | 55.6 |
| 1-pass | 24 | 1,430.1 | 2,327.6 | 3,757.7 | 2.63B | 67.9 | 83.0 |
| 1-pass + 32K head | 24 | 1,224.1 | 2,327.6 | 3,551.7 | 2.63B | 71.8 | 87.8 |
| 1-pass + 32K head + top-6 | 24 | 1,109.1 | 2,327.6 | 3,436.7 | 2.63B | 74.1 | 90.6 |

Parameter facts from the GGUF: 26.07B total, 3.14B unique active, **5.26B token-active**
(visit-weighted), 2.60 bits/weight over the file and **4.27 bits/weight over the active
set** (experts are ~2 bit, dense/loop/head 4-8 bit). A student retrained at 3.0 bits/weight
over the active set would read 1,430 x 3.0/4.27 = **1.00 GB** at 1 pass, or 1.49 GB at 2
passes. Precision is a design choice for a new model; it is not a re-quantization of the
frozen GGUF, which the project forbids.

**With four global layers, the 100 tok/s target cannot be met with dense KV by any
student.** A 1-pass student still has 4 global visits = 2,304 MB of KV, 90% of the 255 GB/s
budget. The target therefore has
two parts:

1. Weights <= ~1.2 GB: 1-pass, 32K head list, optionally top-6.
2. KV <= ~1.3 GB and attention <= ~4.7 ms: a sparse selector at 5-10% per head.

The selector's *scan* is as important as its sparsity. With the 1-pass + 32K head student
(1,224 MB weights = 4.80 ms at 255):

| KV mode | Union bytes | KV MB | Measured attention (4 visits) | Total ms | tok/s @255 | tok/s @312 |
|---|---:|---:|---:|---:|---:|---:|
| dense | 100% | 2,304 | 9.04 | 13.84 | 72.3 | 77.2 |
| per-head 25% | 49.4% | 1,138 | 8.99 | 13.79 | 72.5 | 77.4 |
| q2 10% | 23.1% | 532 | 6.62 | 11.42 | 87.6 | 94.8 |
| q2 5% | 20.3% | 471 | 6.36 | 11.16 | 89.6 | 97.3 |
| 1-bit 5% | 27.3% | 636 | 4.74 | 9.54 | **104.8** | **115.4** |
| 25%, 1 ms scan (target) | 49.4% | 1,138 | 5.46 | 10.26 | 97.5 | 102.5 |
| 10%, 1 ms scan (target) | 23.1% | 532 | 3.09 | 7.89 | 126.7 | 133.6 |

Two results matter:

- **25% sparse KV is a wash in time** (17.99 vs 18.07 ms at 8 visits, 8.99 vs 9.04 at 4),
  even though it halves the KV bytes. The measured q2 scan costs exactly what the KV read
  saves. The earlier 25% = 2.275 GB (8 visits) byte result is a storage result, not a speed
  result.
- **The only modeled 100+ at 255 GB/s that keeps the four global layers is 1-pass + 32K
  head + top-6 + 5% 1-bit**: 1,109.1 MB weights / 255 = 4.35 ms + 4.74 ms attention =
  9.09 ms = **110.0 tok/s**; 120.6 at 312. At 10% with a 1 ms scan it is 126.7, but that
  selector does not exist yet.

Second structural option: a student with **2 global layers instead of 4** (layers 5 and 23
become SWA). KV drops to 1,178 MB dense, so 1-pass + 32K head + dense KV = 2,402 MB = 9.42
ms = **106.2 tok/s at 255**, 129.9 at 312, with no sparse scan at all. This trades
long-range attention capacity for KV bytes and is a much bigger quality bet than it looks:
the prelude/postlude global layers are part of how the model carries 500K context.

### 4.2 Training cost

Assumptions, stated so they can be challenged:

- FLOPs = 6 x N_token-active x D for the student, plus 2 x N_teacher-token-active x D for
  teacher logits. N_token-active = 2.63B for the 1-pass student, 5.26B for the teacher.
- H100 bf16 dense 989 TFLOP/s, 15-30% MFU, $2.50/GPU-hour.
- No allowance for data pipeline, restarts, evaluation, or failed runs; multiply by 2-3
  for a real program.

| Tokens | GPUs | MFU | Wall days | Rented cost |
|---:|---:|---:|---:|---:|
| 20B | 8 | 25% | 3.8 | $1,805 |
| 20B | 8 | 15% | 6.3 | $3,609 |
| 50B | 8 | 25% | 9.4 | $4,512 |
| 50B | 8 | 15% | 15.7 | $9,024 |
| 100B | 8 | 25% | 18.8 | $9,024 |
| 100B | 8 | 15% | 31.3 | $18,047 |
| 100B | 16 | 30% | 7.8 | $7,520 |

With the 2-3x program multiplier: **$5k-55k rented**, most likely $10-25k for a 30-50B
token distillation with a 128K long-context phase. The long-context phase roughly doubles
per-token cost at 128K, so budget it as +50-100% on top of the table.

Local: the RX 6700 is 22 TFLOP/s fp16 peak, ~6 TFLOP/s effective, and 10 GB cannot hold
even the 2-bit 26B-param student for training. At 6 TFLOP/s and 20B tokens the compute is
3.16e20 / 6e12 = 5.3e7 s = **605 GPU-days** before memory failure. Local training is not a
slower option; it is not an option. The local machine's role is data generation, eval, and
the 500K harness.

Cost is not the binding constraint. The binding constraint is that no one has shown a
trained 1-pass student of this architecture retains the 3-pass fixed point. A 1-2B-token
pilot ($300-800) answers that before the full run.

### 4.3 Quality gates

Run in this order; each is cheap relative to the next.

1. **Pilot (1-2B tokens, 1-pass and 2-pass, small learning-rate sweep).** Gate: 4K PPL
   within +10% of the teacher at 2-pass, +20% at 1-pass. If the pilot cannot beat the
   untrained 2-pass (+72.8%), stop.
2. **Full distillation, 4K/32K PPL.** Gate: **<= +2%** vs 8.3848 at 4K and 8.5989 at 32K.
   The global-KV-sharing patch already costs +6.3%; a student that costs more than that is
   not worth its speed.
3. **Logit fidelity.** KL <= 0.05 nats/token and top-1 agreement >= 90% on held-out text.
   This catches distribution drift that PPL hides.
4. **Pass-ablation sanity.** The student must be *worse* when run at 2 passes than at its
   trained 1 pass. If 2 passes improves it, the student did not learn a 1-pass function and
   the speed claim is an artifact.
5. **500K quality harness.** 18 questions at 5/25/50/75/95% depth, score >= 90% of teacher,
   unique-token ratio >= 0.5, 6-gram repetition <= 2x teacher. The pre-fix run58 failure
   (unique 0.024, 6-gram 236x) is the bar for "degenerate".
6. **Sparse-selector gate.** Union attention error <= 2% mean and <= 20% worst head at the
   chosen sparsity; the measured 10% q2 point is 4.44% mean / 24.4% worst, which is above
   the old 2% codec gate but acceptable only if the end-to-end harness holds.
7. **Precision gate.** The student at its shipping bpw must pass 1-5; do not evaluate only
   the bf16 student.
8. **End-to-end 500K decode, 256 tokens.** This is the only number that can be called a
   result.

### 4.4 Risks

- **The fixed point may not compress.** 2-pass untrained is +72.8% PPL; 1-pass untrained is
  worse. A student has to learn new weights, not skip computation, and the 12-layer core
  may not have the capacity to absorb three passes into one at the same width.
- **Long context may not transfer.** Training at 32K and evaluating at 500K is an
  extrapolation. The teacher's relative-position bias and SWA are what make 500K work; the
  student must inherit them, and the 128K phase is where that is won or lost.
- **The sparse selector may not be near-free.** The measured scan is 9.05 ms for 8 visits.
  A 1 ms scan is a research target, not a plan. If the scan stays at 5 ms, the 5% 1-bit
  path is 1,109/255 + 4.74 + 4 = 13.1 ms = 76 tok/s, not 110.
- **Calibration drift.** Expert pruning and the head list are calibrated on 316 tokens and
  one document. The 500K prefill histogram and a multi-domain eval set are mandatory.

## 5. Ranked table

All rows are **projections** from the byte model plus measured component rates at 500K.
"Tok/s" is not an end-to-end decode. Weights include the head; KV is q4 dense unless the
row says sparse; the attention term is the measured scan-inclusive time (so the @312
column scales only weights, not attention).

| # | Path | Weights MB | KV MB | Total MB | tok/s @255 | tok/s @312 | Quality risk | Build effort |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | Current 3-pass, dense KV, full head | 2,810.7 | 4,655.2 | 7,465.9 | 34.4 | 36.9 | none (baseline) | - |
| 2 | + 32K head candidate list | 2,604.7 | 4,655.2 | 7,259.9 | 35.4 | 37.9 | low (greedy) / medium (sampling) | S |
| 3 | + 50% expert prune + top-6 | 2,374.7 | 4,655.2 | 7,029.9 | 36.5 | 38.9 | medium-high | M |
| 4 | 50% expert prune only (fit; +~1 from removing cold path) | 2,810.7 | 4,655.2 | 7,465.9 | 34.4 | 36.9 | medium-low | M |
| 5 | 2-pass untrained (rejected: +72.8% PPL) | 2,120.4 | 3,491.4 | 5,611.8 | 45.7 | 49.1 | **measured fail** | XS |
| 6 | 2-pass student, dense KV | 2,120.4 | 3,491.4 | 5,611.8 | 45.7 | 49.1 | high | XL |
| 7 | 2-pass student + 32K head + 10% sparse | 1,914.4 | 805.1 | 2,719.6 | 57.3 | 62.2 | high | XL |
| 8 | 1-pass untrained (extrapolation) | 1,430.1 | 2,327.6 | 3,757.7 | 68.3 | 73.4 | **very high, expected fail** | S |
| 9 | 1-pass student, dense KV | 1,430.1 | 2,327.6 | 3,757.7 | 68.3 | 73.4 | very high | XL |
| 10 | 1-pass student + 32K head, dense KV | 1,224.1 | 2,327.6 | 3,551.7 | 72.3 | 77.2 | very high | XL |
| 11 | 1-pass student + 32K head + 25% per-head | 1,224.1 | 1,138 | 2,362 | 72.5 | 77.4 | very high | XL |
| 12 | 1-pass student + 32K head + 10% q2 | 1,224.1 | 532 | 1,756 | 87.6 | 94.8 | very high | XL |
| 13 | 1-pass student + 2 global layers, dense KV | 1,224.1 | 1,178 | 2,402 | 106.2 | 129.9 | extreme (architecture) | XL+ |
| 14 | 1-pass + 32K head + 5% 1-bit selector | 1,224.1 | 636 | 1,860 | 104.8 | 115.4 | very high | XL+ |
| 15 | #14 + top-6 experts | 1,109.1 | 636 | 1,745 | **110.0** | **120.6** | extreme | XL+ |

Effort: XS = config override; S = days; M = 1-2 weeks; L = 3-4 weeks (kernel + harness);
XL = months + $10-25k training; XL+ = XL plus an architecture change.

What the table says:

- Rows 1-4 are the no-training frontier; it tops out at **36.5 tok/s at 255 GB/s**.
  Head list and expert pruning are worth ~2 tok/s together, not 3x.
- Rows 5-7 show why a 2-pass student is not enough: even with 10% sparse KV it projects
  57-62 tok/s, because 6 global visits at 500K are 3.5 GB dense and the scan erodes the
  sparse saving.
- Rows 10-12 are the 1-pass frontier with dense or conservative sparse KV: **72-95 tok/s**.
  This is the realistic "trained student, no new selector" outcome.
- Row 13 is the only dense-KV path above 100, and it needs an attention-architecture change.
- Row 14-15 are the only paths that model 100+ at 255 GB/s without changing which layers
  are global, and both need a 5% 1-bit selector that has not been built (the measured
  1-bit 5% attention is 9.48 ms for 8 visits, and the scan at that sparsity is the
  remaining unknown).

## 6. Verdict and next gates

1. **100 tok/s at 500K is a KV problem first and a weight problem second.** With the
   current 4 global layers, dense q4 KV is 2,304 MB, 90% of the 10 ms budget at 255 GB/s.
   No weight cut reaches 100 with dense KV unless the global-layer count changes (row 13).
2. **At 255 GB/s the modeled 100+ configuration is:** 1-pass distilled student (1,224 MB
   with a 32K head list) and a 5% 1-bit selector (4.74 ms attention) -> 4.80 + 4.74 =
   9.54 ms = 104.8 tok/s (row 14). Adding top-6 experts removes another 115 MB ->
   4.35 + 4.74 = 9.09 ms = 110.0 tok/s (row 15). Neither is a run.
3. **At 312 GB/s** the same configuration is 115.4-120.6 tok/s, and 1-pass + 10% q2 +
   head list is 94.8 (close to 100 but not over).
4. **Expert pruning is a fit win, not a bandwidth win.** 50% removes 3.64 GB of store and
   3.51% of selections, makes the 500K working set all-resident at 9.82 GB, and buys about
   1 tok/s. Its real value is deleting the expert stream and the 10.5 GB fit risk.
5. **Head reduction is worth ~2.3 ms on the current graph** (38.4 -> 42.1 tok/s at
   91 GB/s) and ~0.8 ms on the 100 path. Do it early: it is cheap, it is exact for greedy if the
   argmax is in the list, and it compounds with everything else.
6. **The untrained pass cuts are closed.** 2-pass +72.8% PPL, 4-pass +68.1%; the loop is a
   trained fixed point. A trained 2-pass or 1-pass student is the only structural option,
   and its quality is unproven.
7. **Training is affordable; the evidence is not yet there.** A 20-50B-token distillation
   is $5-25k rented (8-16 H100s, 2-31 wall days at 15-30% MFU, plus 2-3x program overhead).
   Local is 605 GPU-days of compute on a card that cannot hold the model. Start with a
   1-2B-token pilot ($300-800) to test whether a 1-pass student can beat the untrained
   2-pass failure.

Next gates, in order:

1. **Mask-prune PPL** (50% and 25%) at 4K/32K. One router patch, two runs. Gate <= +2%.
2. **Head candidate recall** on 4K/32K/500K logit dumps for 8K/32K/64K lists. Gate argmax
   recall >= 99.5%, sampling KL <= 0.02.
3. **500K prefill histogram** to replace the 316-token calibration and re-rank experts.
4. **1-2B-token 1-pass and 2-pass distillation pilot.** Gate: 4K PPL within +20% / +10% of
   teacher.
5. **Near-free selector** (hash/bias prior) at 5-10%; gate attention <= 4 ms for 4 visits.
6. **Full distillation + 500K harness + end-to-end 256-token decode.** No 100 claim before
   that run exists.

No 50 or 100 tok/s claim is made. The numbers above are byte and component-time models
over measured rates. The only end-to-end 500K number in the repository is the chunked
prefill at 56.2 tok/s; 500K decode is unmeasured.

## Appendix: reproduction

```powershell
cd C:\Users\kiash\inkling-500k
python scripts/weight_reduction.py
```

Outputs in `results/raw/weight-reduction/`. The script reads the GGUF tensor table, the
MCT1 trace, and `loop-bytes.txt`; it uses no GPU and writes no model.
