# serve-500k: persistent 500K Q&A with a 4 GiB GPU expert bank

Status: 2026-11-30 (engine repro). **Our engine is wrong on a 17-token
prompt.** Same question as llama.cpp ("What is the capital of France? Answer in
one word."), ctx=1 so no document: 77 prompt tokens (llama.cpp: 17) and the
output is "France France capital France FrenchFrance Paris ?????ParisparisPar?s
Paris?????Par?sParisPariparis Francia?????????pari PARPAR..." with mojibake and
literal <|end_message|> strings. llama.cpp on the same model is coherent.
Two measured anomalies point at one cause: the 77-vs-17 prompt length and the
literal special-token text in output say our renderer's markers are being
*spelled out as text* instead of encoded as control ids, so the model continues
the template instead of acting inside it. No Q&A claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Phase table by in-graph repetition (measured)

`--bench-rpt` repeats one phase N times inside the recorded 48-visit token and
reports the p50 slope (N=5 minus N=1)/4 per occurrence. This is the method that
resolved the router. Baseline p50 78.1 ms. "Isolated" = slope x occurrences;
because the six projections run back-to-back with no barrier they overlap in
the token, so their isolated sum is an upper bound.

| phase | occ/tok | us/occ | ms/tok (isolated) |
|---|---:|---:|---:|
| global attention (8 visits) | 8 | 3024 | 24.2 |
| ctrl (pass>0 visits) | 24 | 492 | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down (8 experts) | 48 | 64.7 | 3.1 |
| q GEMV (3072x2304 Q6_K) | 48 | 58.5 | 2.8 |
| gate GEMV (3072x2304) | 48 | 60.1 | 2.9 |
| O GEMV (2304x3072 Q8) | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9/11.8/5.9/1.3 | 0.67/0.57/0.29/0.06 |
| head_q+head_r, conv_k+conv_v | 48 | 0.3/0.3 | 0.03/0.03 |
| append (k+v) | 48 | 7.1 | 0.34 |
| router block (3 dispatches) | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup (slot+2 gathers) | 48 | 9.0 | 0.43 |
| hist | 48 | 3.5 | 0.17 |
| ffnpost (sigmul+conv+add) | 48 | 3.3 | 0.16 |
| situ / wsum / mix / ffnmix | 48 | 1.7/2.3/0.0/1.2 | 0.08/0.11/0.0/0.05 |

Sum of serial phases: attention 24.2 + ctrl 11.8 + FFN 8.1 + dense
projections 9.0 + o 1.9 + SWA 2.1 + rest 2.7 + head ~6 + copies/barriers ~9
= **~75 ms, matching the 76 ms p50**. The projections overlap (their slopes sum
to more than their token contribution); everything else is serial. **ctrl is
the largest non-attention phase at 11.8 ms** (492 us per pass>0 visit, a
chain of small dependent dispatches), not dispatch overhead (5 us), not router
(0.75 ms), not cold bank (~4 ms).

## Task 2: K/V layout

No test needed and none built: K and V are already **separate planes**.
`Attn2::new` binds the score pipe to `l.kcache` and the V-sum pipe to
`l.vcache` (distinct buffers), and the 80 B per key is one 128-dim q4 vector,
not an interleaved pair. The bandwidth premise was also off by 1.67x: NKV=8,
so one visit reads 8 x 500K x 80 B = 320 MB of K plus 320 MB of V = 640 MB in
3.16 ms = **202 GB/s**, near the 255 GB/s ceiling. Floor at 255 GB/s is
2.5 ms/visit = 20.1 ms for 8 visits, so the <=18 ms gate is unreachable
without reducing bytes, not by re-laying them out.

## Task 3: compressed-KV projection (measured inputs, no build)

Selector scan is 2.02 ms/visit (given), 8 visits = 16.2 ms.

| KV | bytes | per visit (1/24) | 8 visits @120 GB/s | @202 GB/s | + selector | total |
|---|---:|---:|---:|---:|---:|---:|
| dense (today) | - | 640 MB | - | - | - | **25.3** |
| pq88w 23% (4.82% err) | 0.68 GB | 28.3 MB | 1.9 ms | 1.1 ms | 16.2 | **18.1 / 17.3** |
| pq88w 49% (1.68% err) | 1.44 GB | 60.0 MB | 4.0 ms | 2.4 ms | 16.2 | **20.2 / 18.6** |

The compressed representation buys 5-8 ms of the 40 ms target (25.3 -> 17-20),
limited by the 16.2 ms selector scan, plus an unquantified union-gather cost
(fetching the selected rows is not the same as streaming: unknown, and it can
erase the gain). The remaining 35-40 ms to 25 tok/s must come from the visit
table: ctrl 11.8, FFN 8.1, projections 9.0, o 1.9, overhead ~9.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.Status: 2026-11-29 (phase table). **Measured.** 11.55 tok/s, p50 76 ms,
p95 78 ms. Attention 25.3 ms (8 x 3.16, at 202 GB/s of a 255 GB/s ceiling:
NKV=8, so a visit reads 8x500Kx80 B K + V = 640 MB). The per-visit phases are
now measured by in-graph repetition (`--bench-rpt`, the router method): ctrl
11.8, gate/up 4.8, down 3.1, q 2.8, gate 2.9, o 1.9, SWA attention 2.1, router
0.75, norms 0.86, everything else <1. ctrl is the largest non-attention phase.
No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Task 2a: per-visit profile (measured)

A per-visit split (`--bench-vseg`: one command buffer per visit, submitted and
waited one at a time, empty-buffer control 0.11-0.13 ms) plus a phase sweep
(`--ablate <phase>`) on the real 499,995 checkpoint. The visit split sums to
250 ms in the split harness before Task 2b (the one-CB token is ~220 ms of
visits + ~6 ms head).

| phase | before (ms/token) | note |
|---|---:|---|
| attention | 100 | global 41 (8 visits), SWA 59 (40 visits x 1.5) |
| router block (ffnnorm + router GEMM + top-8) | 41 | 3 dispatches/visit |
| pre (norms, q/k/v/rel/sink/gate, conv, append) | 29 | 18 dispatches/visit |
| post (sigmul, O GEMM, conv, add) | 22 | |
| ctrl (pass>0 visits, 2-3 dims) | 18 | 24 visits |
| gate/up + SiTU + down + wsum | 61 | 4 dispatches/visit |
| mix/copies/hist/head | ~25 | 25 copies, 37.6 barriers/visit |

Command counts in serve were already graph48-shaped: **44.4 dispatches and 37.6
barriers per visit** vs graph48's 43 and 35, and the token is already one
command buffer. The gap was per-kernel throughput. A standalone bench on the
real buffers (`--bench-mats`, 100 reps) found it: the six dense projections
(q/k/v/rel/sink/gate) ran the *prefill* GEMM shader as a 1-row GEMV at
**312-354 us each (16 GB/s)**, and the router GEMM at **404 us**; graph48's
dedicated warp GEMV does the identical dot in 12-42 us and 5.3 us.

## Task 2b: graph48 dense GEMVs + SWA two-pass (measured)

- The packed weight type is detected from the row stride and mapped to
  graph48's kernel with the same layout: Q8_0 (36 B/32), Q6_K (212 B/256),
  Q5_K (176 B/256), Q4_K (144 B/256), IQ3_XXS (100 B/256), F32. Same buffers,
  same x/y as the GEMM path.
- Verified on identical inputs against the old path at L0 (SWA) and L5
  (global): 16 comparisons, **max_abs <= 7e-6, cos >= 0.999999991**.
- The O projection in `record_post` uses the same kernel (serve records its own
  post with the same ops and order; `prefill-chain.rs` is untouched).
- SWA attention now uses the same two-pass kernels on the linearised window
  copy (`wck`/`wcv`, 1024-key window, `query_pos = len-1`, tau = 1):
  **old vs new max_abs 9.5e-6, cos 1.000000002**. It removed ~58 ms/token.
- Visit split after: global **7.62 ms/v**, SWA pass0 **1.49**, SWA pass>0
  **1.94**; 48 visits sum **129.7 ms** (was 250). In the one-CB token the
  visits are ~95 ms.

| run | tok/s | p50 | p95 | cold |
|---|---:|---:|---:|---:|
| before Task 2b (`transcript-2pass`) | 4.05 | 236 | 241 | 65.2 MB/tok |
| after Task 2b (`transcript-gemv2`) | **8.84** | **102** | **107** | 42.4 MB/tok |

Attention A/B at 16K after the change: **fast2 vs fast1 max_abs 1.788e-5, cos
1.000000000**; fast1 vs slow 4.768e-5. Above the >=0.99999 gate.

Remaining in the 102 ms token: global attention ~41 ms (V sum 30, scores 10),
router ~20, ctrl ~18, FFN ~30, pre/post ~15, head ~6. The next representation
is the sparse/top-k V sum for the 500K softmax (attention gate <=20 ms), then
fusing the FFN/copy phases.

## Task 2c: the 500K V sum (measured)

The softmax is **not** sparse at 500K. `--dump-scores` runs one real token and
reports the per-head pass-A distribution over 499,996 keys: 18 of 24 heads have
180K-500K keys above 1e-6 weight, the top 32 blocks (64K keys) hold only
17-73% of the mass, and reaching 1-1e-7 needs **all 245 blocks** on every head.
A top-k V sum therefore cannot hold cos >= 0.99999; the representation was
rejected by measurement before it was built.

The V sum was latency-bound, not bandwidth-bound: pass A streams the same 80 B
per-key q4 layout at 121 GB/s, the V sum ran at 42 GB/s. Pass A reads 20 words
per key in parallel; the V loop issued two dependent loads per key. Unrolling
the key loop 8 deep (16 independent loads in flight) took the V sum from
**3.78 to 1.50 ms** (107 GB/s):

| pass | ms/visit |
|---|---:|
| A scores | 1.30 |
| B1 stats block | 0.31 |
| B2 stats reduce | 0.07 |
| B3 V sum (8-key unroll) | **1.50** |
| B4 V reduce | 0.09 |
| one visit | **3.26** |
| 8 visits | **26.1** (gate 20, 6 ms over) |

Accumulation order is unchanged (keys still summed in order), so the A/B is
unchanged: **fast2 vs fast1 max_abs 1.788e-5, cos 1.000000000** at 16K.

| run | tok/s | p50 | p95 |
|---|---:|---:|---:|
| before Task 2b | 4.05 | 236 | 241 |
| after dense GEMVs + SWA two-pass | 8.84 | 102 | 107 |
| after V-sum unroll (`transcript-vsum`) | **10.98** | **80** | **85** |

Remaining 80 ms: attention 26, non-attention visits ~48 (router, ctrl, FFN,
pre/post), head ~6. Next: fold the block-stats pass into pass A (removes a
48 MB re-read, ~3 ms), then fuse the router/ctrl/pre dispatches per visit.

## Step 1: block stats folded into pass A (measured)

`attn_scores.comp` is now one 256-key block per workgroup: it writes the three
query-head scores and reduces the per-head block max and sumexp in shared,
writing the same `part` partials `attn_stats_reduce.comp` already consumed. The
2048-key `attn_stats.comp` pass is gone (48 MB score re-read removed).

- A latent race had to be fixed: after the max tree every thread reads `sm[0]`
  as its block max and then overwrites `sm[0]` with its own weight; warps that
  read late saw a weight (sumexp inflated 200x, cos 0.9386). One barrier
  between the read and the overwrite fixes it.
- Attention one visit 3.26 -> **3.16 ms**; 8 visits 26.1 -> **25.3 ms**
  (gate 23 missed by 2.3). Pass A 1.30 -> 1.35, stats pass 0.31 -> 0, reduce
  0.07 -> 0.10, V sum 1.50 -> 1.60.
- 16K A/B: **fast2 vs fast1 max_abs 1.669e-5, cos 1.000000000**.
- Token at this point: 11.04 tok/s, p50 80 ms.

## Step 2: what the router block actually costs (measured)

The ablation said the router block (ffnnorm + router GEMM + top-8) costs
~20 ms/token. That is not its cost: repeating the block 5x per visit
(`--repeat-router`) moved p50 from 81.3 to 84.3 ms, i.e. **16 us per block**
(3 dispatches + 3 barriers, ~5 us each). Fusing the three kernels into one
dispatch can therefore save at most ~0.8 ms/token. The ablation delta was the
dependency chain (removing the block lets the next phase start earlier), not
fusion headroom, so the fusion was not built and no regression was taken.

The same number bounds step 3: 2112 dispatches at ~5 us is ~10 ms of launch
overhead, so a complete pre/post fusion is worth ~5-7 ms, not 30.

## Step 4: expert bank tail (measured)

`TAIL_SLOTS` 16 -> 30 and `BANK_BUDGET` 4 -> 5 GiB (device 8.32 -> 9.39 GB,
under the 9.88 GB budget):

| bank | pin | tail | cold MB/token (q1/q2/q3) | tok/s | p50 | p95 |
|---|---:|---:|---|---:|---:|---:|
| 4 GiB, 16 slots | 3.35 GB | 0.94 GB | 51.8 / 46.6 / 40.9 | 11.04 | 80 | 84 |
| 4 GiB, 30 slots | 2.52 GB | 1.77 GB | 35.1 / 29.8 / - | 11.28 | 78 | 81 |
| **5 GiB, 30 slots** | **3.60 GB** | **1.77 GB** | **18.7 / 14.0 / 12.8** | **11.55** | **76** | **78** |

Options with measured cold MB/token: 16 slots 40.9-51.8, 30 slots 12.8-18.7,
and a 5.5 GiB bank is not available (9.39 GB device, 9.88 GB budget). Cold now
costs ~4 ms/token, so the remaining visit time is not bank traffic.

## Where the remaining 76 ms is

attention 25.3, visits ~45, head ~6. The visits are ~1 ms each and are not
dispatch-bound (5 us/dispatch), not router (16 us), not cold bank traffic
(~4 ms/token). The next step is to repeat each remaining phase in-graph the
way the router was measured (`--repeat-router` pattern) to find the real
per-visit wall; a 25 tok/s representation (40 ms) needs attention <=20 and
visits <=15, i.e. fewer and fatter visit kernels, not more launches.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
