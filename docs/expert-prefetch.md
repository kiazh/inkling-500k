# Predictive expert prefetch and caching for the cold path

Date: 2026-11-28. Scope: the host-expert cold path of the Rust engine at 500K.
No GPU run. Every number below is either a static byte count from the GGUF, a
measurement already in the repository, or an offline replay of the MoE trace in
`results/raw/moe-cache-tune-32k/run-640-0.trace`.

Artifacts:

- `scripts/expert_prefetch_sim.py` - parser, predictor evaluation, cache replay.
- `results/raw/expert-prefetch/*.csv`, `summary.json` - raw simulator output.
- This document. `docs/MASTER-HANDOFF.md` is not modified.

No 40 or 50 tok/s claim is made. The serial estimate at the end is below the
program gate and is not an end-to-end result.

## Verdict

1. **The 4 GiB cache is a placement problem, not a prediction problem.** The
   best measured layout is a 3.5 GiB static pin plus a 0.44 GiB LRU tail plus a
   64 MiB staging ring. Replay cold traffic is **16.4 MB/token** (16-22 MB
   across train splits), **1.3 ms** at the measured 12.7 GB/s PCIe rate. A pure
   static 4 GiB pin gives 32.0 MB / 2.5 ms; a pure 4 GiB LRU gives 22.6 MB /
   1.8 ms.
2. **Do not pin all 3x core experts.** With 4 GiB, an all-core pin leaves only
   0.52 GiB for the 1x outer layers and costs **96.6 MB/token / 7.6 ms**. The
   global, visit-weighted popularity plan costs 32.0 MB / 2.5 ms at the same
   capacity. The 3x visit count is a weight in the ranking, not a rule.
3. **Previous-token and previous-layer predictors are not accurate enough to
   prefetch the tail.** Overall recall on held-out decode is 53.9% for
   prev-visit, 47.1% for prev-token, 49.1% for prev-layer, and 60.1% for their
   union (at about 1.3x the bytes). Exact set match is below 1%. On the experts
   that actually miss a 4 GiB cache, only **24-30%** are predicted. Prefetching
   the unpinned predicted set raises total PCIe bytes by about 75% to cut the
   demand path by about 25%; it is a loss unless the copy is free.
4. **A 4 GiB cache is enough because routing is skewed.** Per-layer top-64
   experts cover 91.5-97.7% of requests (mean 95.4%). The handoff's uniform
   assumption (4.2 GB covers 58% of weights, so cold = 0.19 GB) is a worst case,
   not the trace result. The measured tail is much smaller.
5. **The serial cold-path estimate is 35.1 ms = 28.5 tok/s** (33.8 ms measured
   kernel floor + 1.3 ms PCIe). This is a model, not a run. The cache does not
   reduce VRAM traffic; it only removes host uploads from the critical path.

## 1. What the trace contains

`run-640-0.trace` is an MCT1 MoE trace written by
`llama_moe_cache` (`LLAMA_MOE_CACHE_TRACE`) from the b12810 run:

```
llama-server -c 32768 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -b 2048 -ub 256
  --n-cpu-moe 14 --moe-cache-mib 640 ...  (32K, 147-token prompt, 319 tokens)
```

The trace has 9,555 records, 316 clean single-token decode steps, 30 host-layer
visits per token and 240 expert requests per token (8 per visit, no duplicate
IDs). The 30 visits are:

| Section | Physical layers | Visits/token |
|---|---|---:|
| prelude | 0-5 | 1 each (6) |
| core pass 0 | 6-13 | 1 each (8) |
| core pass 1 | 6-13 | 1 each (8) |
| core pass 2 | 6-13 | 1 each (8) |

The trace only logs layers whose experts are on the host. With `--n-cpu-moe 14`
that is physical layers 0-13; layers 14-23 and their repeat visits stayed on the
GPU and are absent. The 30 records are the complete request stream for the host
cache, but not the full 48-visit model.

For the full model the simulator builds a **transplanted** 48-visit stream:

- layers 0-13 use their own trace sequences;
- layers 14-17 use the sequences of layers 10-13 (core, similar expert bytes);
- layers 18-23 use the sequences of layers 0-5 (outer, similar expert bytes).

Every per-layer sequence is real routing data. Only the layer label and the
expert byte size change. Cross-layer correlation is not preserved, which does
not affect a per-layer cache. This is a model. It reproduces the exact
**920.3 MB/token** active expert traffic of `docs/loop-reuse.md`, which is the
main check that the expansion is sized correctly.

Expert sizes are from `results/raw/loop-bytes.txt`: 1.70-3.05 MiB per expert,
7,251 MB for all 24x128 experts. Cache sizes below are MiB; traffic is decimal
MB.

## 2. Popularity: the tail is small

Per-layer frequency over the 316 clean tokens:

| Layer | Visits | Distinct of 128 | top-8 | top-32 | top-64 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 98 | 49.7% | 84.5% | 97.2% |
| 1 | 1 | 102 | 30.3% | 74.5% | 96.0% |
| 2 | 1 | 110 | 32.2% | 74.1% | 92.4% |
| 3 | 1 | 116 | 26.9% | 71.1% | 92.7% |
| 4 | 1 | 115 | 28.7% | 71.6% | 91.5% |
| 5 | 1 | 110 | 33.2% | 78.9% | 95.5% |
| 6 | 3 | 114 | 32.2% | 73.7% | 93.1% |
| 7 | 3 | 110 | 44.0% | 80.9% | 95.9% |
| 8 | 3 | 110 | 40.7% | 83.8% | 97.0% |
| 9 | 3 | 99 | 44.7% | 85.0% | 97.7% |
| 10 | 3 | 106 | 46.1% | 84.2% | 96.5% |
| 11 | 3 | 112 | 37.0% | 81.3% | 96.9% |
| 12 | 3 | 104 | 37.7% | 75.6% | 95.3% |
| 13 | 3 | 100 | 36.9% | 83.5% | 97.6% |
| **mean** | | | **37.2%** | **78.8%** | **95.4%** |

The 14-layer host subset is 3,981 MB; the six outer layers are 1,508 MB and the
eight core layers 2,474 MB. Gini is 0.54-0.70 per layer. Only 95-125 experts per
layer appear in 316 tokens, so the unobserved tail is thin: the difference
between top-96 and top-128 is below 1-2% of requests in every layer.

This is the single most important number in the document. A 4 GiB cache holds
about 58% of the 7,251 MB of expert weights. It does not hold 58% of the
*requests*; it holds roughly the top 60-80 experts of each layer, which is
94-97% of the requests. The cold path is the residual tail, not half the model.

## 3. Reuse distance

For every repeat of a (physical layer, expert) pair, the simulator records:

- **stack bytes**: the sum of the sizes of the distinct experts touched since
  that pair was last used. This is the working set an ideal LRU must hold to
  turn the repeat into a hit.
- **token distance**: how many decode steps since the previous use.

74,334 repeats over 316 tokens:

| Statistic | Value |
|---|---:|
| stack bytes p25 | 145 MiB |
| stack bytes p50 | 245 MiB |
| stack bytes p75 | 578 MiB |
| stack bytes p90 | 1,172 MiB |
| stack bytes p99 | 2,340 MiB |
| token distance 0 (same token, across passes) | 36.5% |
| token distance 1 | 31.4% |
| token distance <= 4 | 81.5% |
| token distance <= 16 | 94.3% |

The fraction of repeats whose stack bytes fit a capacity, i.e. the ideal-LRU
guaranteed-hit bound on the 14-layer trace:

| Capacity | Reuses inside |
|---:|---:|
| 256 MiB | 50.2% |
| 512 MiB | 72.4% |
| 1 GiB | 87.0% |
| 2 GiB | 97.9% |
| 3 GiB | 100.0% |

These distances are for the 30 host visits per token. The full 48-visit model
interleaves 18 more visits (10 outer layers and 8 core repeats), so its
distances are roughly 1.5-1.8x larger. That is why the 4 GiB operating point,
not 1-2 GiB, is the interesting one.

Two consequences:

- 36.5% of repeats are within the same token, i.e. the core passes re-select
  many of the same experts. Pass 0 -> pass 1 intersection is 4.6-5.5 of 8 for
  layers 6-13; pass 1 -> pass 2 is 4.2-5.1; pass 0 -> pass 2 is 3.8-4.7.
  Routing is stable across passes but not identical.
- Previous-token overlap is 2.2-4.4 of 8 (27-55%). A cache that holds the last
  few tokens' active sets captures most of the short-distance reuse; a 4 GiB
  cache holds about seven tokens of unique active bytes (602 MB/token mean).

## 4. Predictors: accuracy and the miss problem

Definitions, all evaluated on the held-out second half with the first half used
for history/transition counts:

| Name | Prediction for the current visit |
|---|---|
| static-top8 | top 8 experts of the layer by training frequency |
| prev-token | the last visit of the same physical layer in the previous token |
| prev-visit | the previous pass of the same physical layer in the same token; pass 0 falls back to prev-token |
| union | prev-visit OR prev-token |
| markov-visit | 128x128 transition matrix from the previous pass set, top 8 |
| prev-layer | 128x128 co-occurrence from the previous host layer's set, top 8 |
| oracle | the actual set (upper bound only) |

Recall is the fraction of the 8 actual experts predicted; precision is the
fraction of predicted experts that are used; exact is the fraction of visits
where the whole set matches.

| Predictor | Recall | Precision | Exact | Predicted MB/tok | Overfetch MB/tok | Underfetch MB/tok |
|---|---:|---:|---:|---:|---:|---:|
| static-top8 | 34.2% | 34.2% | 0.02% | 893 | 585 | 585 |
| prev-token | 47.1% | 47.1% | 0.32% | 893 | 462 | 462 |
| prev-visit | 53.9% | 53.9% | 0.87% | 893 | 400 | 400 |
| union | 60.1% | 47.4% | 0.04% | 1,140 | 589 | 343 |
| markov-visit | 39.8% | 49.8% | 0.17% | 742 | 368 | 518 |
| prev-layer | 49.1% | 49.1% | 0.11% | 893 | 449 | 449 |
| oracle | 100% | 100% | 100% | 893 | 0 | 0 |

`MB/tok` is for 48 visits at 8 experts each; the trace only has 30 visits, so
the simulator scales by 48/30. The union buys 6.2 points of recall over
prev-visit for 247 MB/token of extra predictions. The Markov model is worse than
exact set repetition: the transition matrix smooths away the strong
set-level repetition.

**The number that decides prefetch is not the overall recall. It is the recall
on the experts that miss the cache.** The static pin covers the hot experts, so
the prev-visit prediction is usually a hit: the previous visit's experts are
still resident. The residual misses are the changed or rare experts, which the
predictor does not know. Replay of the full 24-layer stream with a static pin:

| Pin | Miss experts/tok | Miss MB/tok | Predicted share of misses | Prefetch MB/tok | Overfetch MB/tok | Demand MB/tok |
|---:|---:|---:|---:|---:|---:|---:|
| 1 GiB | 143.3 | 337 | 35.2% | 337 | 217 | 218 |
| 2 GiB | 67.8 | 160 | 29.7% | 160 | 112 | 112 |
| 3 GiB | 31.1 | 74 | 28.5% | 74 | 52 | 52 |
| 3.5 GiB | 21.0 | 49 | 26.7% | 49 | 36 | 36 |
| 3.875 GiB | 14.6 | 34 | 23.8% | 34 | 26 | 26 |
| 4 GiB | 13.7 | 32 | 24.6% | 32 | 24 | 24 |

At 4 GiB, prefetching every predicted unpinned expert moves 32 MB/token and
covers 25% of the 32 MB of misses. Demand falls from 32 to 24 MB (0.6 ms at
12.7 GB/s) but total PCIe rises from 32 to 56 MB. That is a bad trade when PCIe
is the critical resource. At 2 GiB the demand path falls from 160 to 112 MB
(-30%) for 160 MB of prefetch; if the prefetch overlaps with the 3x core compute
it can win, otherwise it loses. The cache size, not the predictor, is the lever.

The one predictor with enough lead time is a **pre-attention probe**. The router
runs after attention, so the actual IDs are known only one expert-GEMV ahead.
A probe on the layer input can run before attention and has 0.1-2 ms of lead
depending on the layer (global layers have the most), enough for 1-25 MB at
12.7 GB/s. That probe is not in this trace and is not claimed. Section 7 gives
the gate.

## 5. Cache simulation

Policy definitions:

- **LRU**: byte-capacity cache over (layer, expert) entries, exact simulation.
- **global static**: rank every (layer, expert) by `visits * count / bytes`,
  fill from the top of the training half, never evict. The training half is a
  stand-in for a prefill histogram.
- **core-first**: observed core entries first, then outer by frequency. This is
  a softened `docs/loop-reuse.md` "pin the 3x core" policy.
- **all-core**: every core expert pinned, including experts not seen in the
  calibration half, then outer by frequency.
- **per-layer quota**: equal bytes per physical layer, top experts in each.
- **pin+tail**: static global pin plus an LRU over the remaining slots.
- **outer-first**: negative control.

Cold MB/token on the transplanted 24-layer stream, 158 held-out tokens:

| Capacity | LRU | global static | core-first | all-core | per-layer quota |
|---:|---:|---:|---:|---:|---:|
| 512 MiB | 473 | 504 | 506 | 822 | 589 |
| 1 GiB | 252 | 338 | 364 | 714 | 397 |
| 2 GiB | 115 | 160 | 248 | 519 | 193 |
| 3 GiB | 48.5 | 73.8 | 127 | 315 | 96.0 |
| 3.5 GiB | 33.6 | 49.2 | 62.2 | 206 | 66.7 |
| 4 GiB | 22.6 | 32.0 | 32.2 | 96.6 | 46.0 |

Hit rate and composition at 4 GiB:

| Policy | Hit | Cold MB/tok | Core entries | Outer entries | Core MiB | Outer MiB |
|---|---:|---:|---:|---:|---:|---:|
| global static | 96.5% | 32.0 | 982 | 844 | 2,267 | 1,828 |
| core-first | 96.5% | 32.2 | 1,162 | 648 | 2,690 | 1,405 |
| all-core | 89.5% | 96.6 | 1,536 | 242 | 3,564 | 531 |
| per-layer quota | 95.0% | 46.0 | 904 | 968 | 2,038 | 2,025 |
| outer-first | 91.6% | 76.9 | 629 | 1,220 | 1,442 | 2,654 |
| LRU | 97.5% | 22.6 | dynamic | dynamic | | |

The 4 GiB point is forgiving: global and core-first are within 0.2 MB/token
because there is enough capacity to include most of the observed core set. The
separation appears below 3.5 GiB. If a future fit reduces the expert cache to
3 GiB (for example after a KV change), the global plan is worth 53 MB/token
(4.2 ms) over core-first.

### 5.1 Placement: what the 3x core is worth

The optimal static rule is a value-density sort:

```
value(layer, expert) = count(layer, expert) / expert_bytes(layer)
```

`count` is the number of router selections in the calibration window with every
visit counted, so the 3x core layers already carry 3x weight. Equivalently,
`value = visits(layer) * per_pass_count(layer, expert) / expert_bytes(layer)`.
The top of this sort is the knapsack solution for maximizing saved bytes per
byte of cache.

At a 3.5 GiB pin the plan is **897 core entries (2,066 MiB) and 701 outer
entries (1,518 MiB)**. Per layer the slot counts are not 3:1:

| Layers | Slots per layer | MiB per layer |
|---|---:|---:|
| prelude 0-5 | 47-66 | 80-145 |
| core 6-13 | 68-88 | 137-228 |
| core 14-17 (transplanted) | 68-79 | 145-196 |
| postlude 18-23 (transplanted) | 47-66 | 121-177 |

Core gets about 1.2-1.5x the slots per layer, not 3x. The shapes are similar
(mean top-8: 33.5% outer, 39.8% core), so the 3x visit weight shifts the cutoff
by only about 1.3x in rank: the cache is large enough to reach the flat part of
both distributions. A rule that forces 128 core experts per layer and only the
outer leftovers is strictly worse: 96.6 MB/token versus 16-32 MB for the global
plan.

The same effect appears in the per-layer quota: equal bytes per layer wastes
capacity on flat layers (46.0 MB at 4 GiB versus 32.0 for global). Allocation
must follow popularity, not layer index and not a fixed 64/64 split.

### 5.2 The recommended layout

```
total VRAM expert budget        4096 MiB
  static pin                    3584 MiB   (897 core + 701 outer entries)
  LRU tail                       448 MiB   (about 190 entries, dynamic)
  staging ring                    64 MiB   (2 x 8 slots, max visit 17.2 MB)
```

Replay: **98.3% hit, 16.4 MB/token, p95 51.3 MB/token**. The p95 is a whole-token
sum; the largest single-visit miss is 17.2 MB, so 64 MiB is enough for two
in-flight visits. The tail is what recovers experts that were rare in the
calibration window but become hot in decode: a pure 3.5 GiB pin is 49.2 MB, a
pure 4 GiB LRU is 22.6 MB, and the combination is 15.6-16.4 MB.

Train-split sensitivity (pin 3.5 GiB + 448 MiB tail): 21.8 MB with a 79-token
calibration, 16.4-18.2 MB with 158, 16.5 MB with 237 (the 158 value differs by
whether the first 16 test tokens are counted as warmup). In production the
calibration is a 500K prefill, which is far larger than any of these. The trace
number should therefore be read as a conservative decode estimate, not an upper
bound.

### 5.3 Cold bytes and PCIe time

Measured pinned upload is **12.7 GB/s** (handoff). The table adds the upload to
the measured **33.8 ms** kernel floor. This is a serial cold-path model: it
assumes no overlap between the copy and GPU compute. The earlier two-queue test
was negative, so serial is the conservative budget.

| Layout | Cold MB/tok | PCIe ms | Serial ms | Est tok/s |
|---|---:|---:|---:|---:|
| no cache, all experts host | 920.3 | 72.4 | 106.2 | 9.4 |
| 2 GiB global static | 160.2 | 12.6 | 46.4 | 21.6 |
| 3 GiB global static | 73.8 | 5.8 | 39.6 | 25.3 |
| 3.5 GiB global static | 49.2 | 3.9 | 37.7 | 26.5 |
| 4 GiB global static | 32.0 | 2.5 | 36.3 | 27.5 |
| 4 GiB LRU | 22.6 | 1.8 | 35.6 | 28.1 |
| **3.5 GiB pin + 0.44 GiB tail** | **16.4** | **1.3** | **35.1** | **28.5** |
| 4 GiB all-core | 96.6 | 7.6 | 41.4 | 24.2 |
| 4 GiB outer-first | 76.9 | 6.1 | 39.9 | 25.1 |

The table is a model, not a run. The 33.8 ms floor already includes reading all
920 MB of expert bytes from VRAM; the cache does not reduce that. The PCIe term
is the extra host upload. If a copy overlaps with even 1 ms of GPU work, the
serial estimate improves by that amount; do not assume it does.

Sensitivity to a fatter tail than the trace:

| Cold share of 920 MB | Cold MB/tok | PCIe ms | Serial ms | Est tok/s |
|---:|---:|---:|---:|---:|
| 1.8% (trace hybrid) | 16.4 | 1.3 | 35.1 | 28.5 |
| 3.5% (static 4 GiB) | 32.0 | 2.5 | 36.3 | 27.5 |
| 5% | 46 | 3.6 | 37.4 | 26.7 |
| 8% | 74 | 5.8 | 39.6 | 25.3 |
| 10% | 92 | 7.2 | 41.0 | 24.4 |
| 20.7% (uniform handoff) | 190 | 15.0 | 48.8 | 20.5 |

The uniform 190 MB case in section 0b of the handoff is the top of this range.
The trace says the tail is 1.8-3.5% at 4 GiB. A fatter tail is the main risk;
the design does not depend on the optimistic end, but the throughput estimate
does.

## 6. Prefetch schedule

### 6.1 Why a prefetch is hard here

The decode order inside a layer is fixed:

```
attention -> FFN input -> router -> top-8 IDs -> expert GEMV
```

The router needs the attention output. The expert GEMV needs the upload. There
is no compute between the IDs becoming known and the GEMV that can hide a
multi-megabyte copy. The only lead time is before the current router: a
speculative prediction from the layer input, or a prediction from an earlier
visit/pass, which has more lead but a weaker prediction.

Cross-pass reuse is real (36.5% of repeats are same-token) but the pass barrier
is hard: pass p+1 layer 6 cannot start before pass p layer 17 completes
(`docs/loop-reuse.md`). You can prefetch pass p+1's predicted set during pass p,
because the prediction is speculative; you cannot compute it. The lead time is
11 core visits plus the GPU-resident layers, which is plenty for the bytes, but
the prediction is only 54% accurate overall and 24-30% accurate on the misses.

### 6.2 The schedule that is worth building

**Phase A, prefill histogram (no cache).** The prefill router already sees every
(layer, expert) selection. Add a 24x128 u32 histogram, atomically incremented
per visit. At the end of prefill, read 12 KB and run the value-density planner
on the host. This is the "frequency predictor"; it is measured and stable.

**Phase B, transition.** Allocate the slot bank and the 64 MiB stage. Upload the
3.5 GiB pin (about 296 ms at 12.7 GB/s, once) and the 24x128 slot maps (12 KB).
The 448 MiB tail starts empty.

**Phase C, steady decode.**

1. Attention and router run as today.
2. A one-workgroup `slot_lookup` kernel maps the 8 IDs through the layer's pin
   map. Pinned IDs keep their static slot. Unpinned IDs get one of 8 stage slots
   and are appended to `stage_ids`; the kernel writes `slots[0..7]` and
   `n_stage`.
3. If `n_stage > 0`, an `expert_gather` kernel copies those experts from the
   host-visible store (or a pinned staging window) to the stage slots. The GEMV
   reads `slots[e]` instead of `ids[e]`.
4. After the visit, insert the stage experts into the tail LRU. Keep the pin bank
   immutable; the tail evicts its own least-recently-used entry. Update the
   4-byte slot map entry between visits, never in the middle of a GEMV.

**Phase D, optional bounded prefetch.** Only enable when the measured miss rate
is above 5% (cache below about 3 GiB on this trace). Predict the next host
visit from the previous pass (core) or the previous token (outer), map the
prediction through the pin map, and gather the unpinned predicted entries into
the second stage buffer during the current visit. At the next visit, use the
prefetched slots if the IDs match; otherwise discard and demand. Measured
coverage of misses is 24-30%, so the expected saving at 4 GiB is 0.3-0.6 ms for
about 1.7-1.8x the PCIe bytes. The default at 4 GiB is **off**.

The stage is 64 MiB: 2 buffers x 8 slots x 3.05 MiB = 48.8 MiB, plus alignment.
The largest observed single-visit miss is 17.2 MB, so one buffer can hold a full
visit with headroom. A 128 MiB stage is only needed if Phase D is enabled.

Timeline for one decode token with Phase D off (the default):

| Window | Work | Cold path |
|---|---|---|
| prefill end | histogram, plan, upload pin | 3.5 GiB once, 296 ms |
| token start | pin resident, tail warm from previous token | none |
| prelude 0-5 | attention, router, slot lookup, demand gather | 0-2 misses/visit |
| core pass 0, 6-13 | same; pin covers most | 0-1 miss/visit |
| core pass 1, 6-13 | same; pass-0 sets are the prediction if D is on | 0-1 miss/visit |
| core pass 2, 6-13 | same | 0-1 miss/visit |
| postlude 18-23 | same | 0-1 miss/visit |

If Phase D is enabled, issue the pass p+1 visit i gather during pass p visit i
(core), and the next token's prelude/postlude gathers during the current token's
pass 2 (outer). Spread the 20-50 MB/token of predicted unpinned bytes over the
10-20 ms of core compute so the PCIe rate stays below 12.7 GB/s.

### 6.3 What not to build

- A full-set prefetch of prev-visit/union for every visit. The union predicts
  1,140 MB/token, 90 ms at 12.7 GB/s, before any cache filtering.
- A prefetch keyed on the previous pass without a pin cache. It predicts 54% of
  all experts, but the 46% it misses are the demand-critical ones.
- A "prefetch everything hot at token start" schedule. The prelude runs first
  and has no lead time; a token-start prefetch has to be fully synchronous.
- Host BAR reads of the full 7.25 GB without measuring the aperture. If the
  driver exposes only a 256 MB window, the gather must use a staging buffer.

## 7. Predictor with lead time: the pre-attention probe (gated)

The trace can measure history predictors; it cannot measure a probe on the
current hidden state because it has no hidden-state dumps. The probe is the only
predictor that can run before attention and therefore the only one that can hide
the upload. Proposed experiment, not a claim:

- For each physical layer, train a linear map `2304 -> 128` (or a 64-rank
  bottleneck) on prefill hidden states to predict the router's top-8. The
  training target is the actual top-8; the loss is a softmax over 128 experts.
- Run the probe on the layer input before attention. Prefetch its top-2 or top-4
  unpinned experts during attention. At 0.1-2 ms of attention and 4.6-9.2 MB,
  the copy fits the global-layer lead time. Top-2 is the right starting point;
  top-4 overfetches.
- Gate: on held-out prefill/decode, cover at least 50% of the cache-miss bytes
  at no more than 1.5x overfetch, and save at least 1 ms/token end to end. If
  the probe cannot beat the 24-30% miss coverage of prev-visit, drop it.

Prior art for routing prediction exists, but none of it is measured on this
checkpoint. Do not budget it until the gate passes.

## 8. Rust engine integration plan

No code is changed in this track. This section is the implementation plan for a
later change, scoped so that the prefill and decode files are not touched until
the offline and block tests pass.

### 8.1 New module and data structures

`rust-engine/src/expert_cache.rs` (new):

```rust
pub struct ExpertStore {
    gguf: gguf::Gguf,                    // the existing reader, read-only
    layers: Vec<LayerExperts>,           // gate_up + down base/size/rows
}

pub struct LayerExperts {
    gate_up: TensorRef,                  // row stride nb[2]
    down: TensorRef,
    bytes_per_expert: u64,               // both tensors
    rows_per_expert: u32,
}

pub struct PlacementPlan {
    slots: Vec<[u32; 128]>,              // per layer, u32::MAX = unpinned
    pin_slots: Vec<u32>,                 // per layer
    core_entries: usize,
    outer_entries: usize,
}

pub struct SlotBank {
    buffer: gpu::Buf,                    // one bank per layer (recommended)
    stage_base: u32,                     // first stage slot
    n_stage: u32,                        // 8
}
```

The planner is a pure function over `Histogram` (24x128 u32), `visits` (1 or 3)
and `expert_bytes`. It sorts 3,072 entries by visit-weighted `count / bytes` and
fills the budget. No GPU work; it runs in under a millisecond on the host.

### 8.2 Shader changes

- `shaders/slot_lookup.comp` (new): 128 threads, one workgroup. Bindings:
  `ids[8]`, `pin_map[128]`, `stage_base`; outputs `slots[8]`, `stage_ids[8]`,
  `n_stage`. This replaces the direct use of `ids` in the expert GEMV.
- `shaders/expert_gather.comp` (new): one workgroup per stage expert. Reads
  `stage_ids` and the host-visible expert rows, writes the stage slots. The row
  copy is 16-byte vectorized; `rows_per_expert` and `row_bytes` are push
  constants.
- Existing dynamic GEMV shaders (`iq1s_gemv_dyn_fast.comp`,
  `iq2xxs_gemv_dyn_fast.comp`, `iq2xs_gemv_dyn_fast.comp`,
  `iq2s_gemv_dyn_fast.comp`, `q2_0_gemv_dyn_fast.comp`,
  `nvfp4_gemv_dyn_fast.comp`) already take an `ids` SSBO and compute
  `ids[e] * rows_per_expert`. They need no arithmetic change: bind the slot map
  as `ids` and the slot bank as `W`. The row base becomes
  `slots[e] * rows_per_expert`. This is a data-layout change, not a kernel
  rewrite. The `rows_per_expert` push constant stays the same.
- The bank must contain `pin_slots[l] + 8` expert-sized slots per layer. The
  GEMV's `n_rows` stays `rows_per_expert`; only the base buffer changes.

### 8.3 Host/GPU synchronization

The expensive part is not the shader; it is the copy. Three options, in order of
preference:

1. **Host-visible expert store, GPU gather.** One host-visible buffer for the
   streamed experts (3.49 GB after the pin) and a gather kernel that reads it
   over PCIe. No host round-trip, no CPU memcpy. Risk: the BAR aperture. Test
   with `vkGetPhysicalDeviceMemoryProperties` and a 256 MB and a 4 GB
   allocation before committing. The engine already has a `--host-weights`
   path that creates host-visible buffers; use the same allocator.
2. **Pinned staging, CPU copy.** The host reads the 8 IDs after the router
   (32 B), copies the miss rows from the mmap to a 64 MiB pinned staging buffer,
   and the GPU copies staging to the stage slots. This is one host sync per
   visit. The CPU copy is ~2 MB at 20 GB/s = 0.1 ms; the sync is the risk.
   Measure it before choosing.
3. **Full host BAR reads in the GEMV.** Bind the host expert buffer directly and
   let the GEMV read random 2 MB rows over PCIe. Simplest, but the 4K all-host
   llama.cpp result (12.58 tok/s) shows the cost. Do not use without a direct
   measurement.

The gather and the GEMV are separated by a pipeline barrier in the same command
buffer. The host-side tail update is between visits. A double-buffered slot map
(two 12 KB buffers, swap per token) avoids a race with the next visit.

### 8.4 Memory budget at 500K

| Item | GB |
|---|---:|
| KV q4, 8 global + 40 SWA visits | 4.655 |
| Dense weights (attention, FFN, loop control, head) | 1.05 |
| Expert cache (pin + tail + stage) | 4.295 |
| Workspace | 0.50 |
| **Total** | **10.50** |

The card has 10.74 GB (10 GiB). The fit has 0.24 GB of headroom. It is slightly
above the handoff's 10.36 GB fit because the expert cache is 4 GiB and the KV
includes the 47 MB of SWA slots. The 4 GiB cache is 4,096 MiB = 4.295 GB; a
decimal 4 GB cache would leave another 0.295 GB of headroom at the cost of a
slightly larger tail.

### 8.5 Tests and gates

1. **Offline replay.** `python scripts/expert_prefetch_sim.py` must reproduce
   the cold numbers in this document. No GPU.
2. **Gather byte-exactness.** For 100 random (layer, expert) pairs, compare the
   gathered rows with `gguf.read_rows`. Require 0 differing bytes.
3. **Slot map.** For all 128 experts of a layer, `slots[e]` must map to the same
   row as `e` in the full-tensor baseline. Run the existing GEMV with both
   bindings; require bit-exact output (same kernel, different base).
4. **Block replay.** A 4-layer block with a 512 MiB cache; compare cold
   bytes/token against the simulator. Require within 10%.
5. **End-to-end 32K, 256 tokens.** Measure cold bytes/token, PCIe time, and
   tok/s. Gate: cold <= 35 MB/token for the static pin, or <= 25 MB/token with
   the tail, and no more than 2 ms/token of added serial time versus the
   all-resident kernel floor.
6. **500K fit and stability.** Allocate the 10.50 GB budget, decode 256 tokens,
   watch for device loss. No 500K prefill in this gate.

Do not start with the predictor or the tail LRU. Start with the static pin and
the stage. A 4 GiB static pin is 32 MB/token (2.5 ms) and already keeps 96.5% of
expert requests off the host path; the tail is 16 MB/token (1.3 ms) of
additional gain at higher complexity, and the predictor is not worth it at 4 GiB.

## 9. Answers to the brief

**Reuse distance.** Median 245 MiB of distinct expert bytes between repeats,
p90 1,172 MiB, p99 2,340 MiB on the 14-layer host stream. 81.5% of repeats are
within four tokens, 36.5% within the same token. A 4 GiB cache covers most of
the full-model reuse; a 1-2 GiB cache does not.

**Prediction accuracy.** Prev-visit 53.9%, prev-token 47.1%, prev-layer 49.1%,
union 60.1%; exact set match 0.04-0.87%. On cache misses, only 24-30% are
predicted. The predictors are useful for ranking, not for exact prefetch.

**Cache/prefetch schedule.** 3.5 GiB static pin by visit-weighted
`count / bytes`, 0.44 GiB LRU tail, 64 MiB stage. Optional bounded prev-pass
prefetch only when the miss rate is above 5%; off at 4 GiB.

**Cold bytes and PCIe.** 16.4 MB/token (range 16-22), 1.3 ms at 12.7 GB/s.
Static-only 32 MB/2.5 ms. All-core 96.6 MB/7.6 ms. Uniform worst case 190 MB/
15 ms.

**Hit rate vs cache size.** LRU/global static/all-core curves are in section 5.
At 4 GiB: 97.5% LRU, 96.5% global static, 96.5% core-first, 89.5% all-core,
98.3% pin+tail.

**Best placement for 3x core vs 1x outer.** Global value density, not all-core.
At a 3.5 GiB pin: 897 core entries (2,066 MiB) and 701 outer entries
(1,518 MiB), 68-88 slots per core layer and 47-66 per outer layer. Forcing all
core costs 96.6 MB/token versus 16-32 MB.

**Rust integration.** New `expert_cache` module, slot lookup and gather shaders,
existing dynamic GEMV kernels rebound to the slot bank, one pin map and one
double-buffered tail map. The prefill and decode files are untouched until the
offline, gather, and block gates pass.

## Appendix: reproduction and trace format

```
python scripts/expert_prefetch_sim.py
```

The script reads the MCT1 trace directly. Header: `MCT1`, u32 `n_layer`,
`n_expert_used`, `n_groups`; per group `device, n_expert, n_layers, layers[],
f64 split, f64 split_sum, u64 host_bytes, u64 device_host_bytes, u64 alignment,
u32 n_tensors, u64 bytes_per_expert[]`; then records `i32 layer, i32 n_used,
i32 n_ids, i32 ids[n_ids]`. The file is little-endian. The last record is
truncated because the server was stopped; the parser drops it.

The 30 host visits map to physical layers as:

```
slot 0..23   -> physical layer = slot
slot 24..35  -> physical layer = slot - 18
slot 36..47  -> physical layer = slot - 30
```

The two-token step (30 records with `n_ids = 16`) and the truncated final step
are excluded from the token-level statistics. All cache and predictor numbers
use the 316 clean single-token steps.

Raw files:

- `results/raw/expert-prefetch/layer-popularity.csv`
- `results/raw/expert-prefetch/reuse-distance.csv`
- `results/raw/expert-prefetch/predictors.csv`
- `results/raw/expert-prefetch/cache-static.csv`
- `results/raw/expert-prefetch/cache-lru.csv`
- `results/raw/expert-prefetch/cache-hybrid.csv`
- `results/raw/expert-prefetch/prefetch-conditional.csv`
- `results/raw/expert-prefetch/summary.json`
