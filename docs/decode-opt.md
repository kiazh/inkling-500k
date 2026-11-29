# Decode optimization: 23.37 -> 37.43 tok/s at the M11 graph shape

Track M14 (decode). Date 2026-11-28. Owner: decode subagent.

## Headline

| run | record | GPU | total | tok/s | token / top5 |
|---|---:|---:|---:|---:|---|
| M11 reference (2026-11-26, pre-plan-fix) | 1.91 | 40.89 | 42.79 | 23.37 | 149877, same top5 |
| first re-run on an idle GPU, corrected plan | 3.20 | 35.19 | 38.39 | 26.05 | 149877, same top5 |
| barrier regrouping (this track) | 0.92 | 32.27 | 33.29 | 30.04 | 149877, same top5 |
| + warp head, fused O/post-conv/residual, fused wsum/post-conv/add | 0.86 | 31.73 | 32.59 | 30.69 | 149877, same top5 |
| + parallel router top-8 | 1.10 | 27.48 | 28.58 | **34.995** | 149877, same top5 |
| same graph, repeat batch | 0.84 | 28.54 | 29.38 | 34.04 | 149877, same top5 |
| + control interleave + warp Q8_0 | 0.75 | 25.96 | 26.71 | **37.434** | 149877, same top5 |
| real 4K attention, same build (timing graph, synthetic KV) | 0.86 | 30.65 | 31.51 | **31.732** | 105407 (timing only) |
| real 4K, pre-Q8-warp build (timing graph) | 0.83 | 32.24 | 33.07 | 30.24 | 105407 (timing only) |
| same 4K graph, second run | 1.02 | 32.53 | 33.55 | 29.81 | 105407 (timing only) |

The 4K row is the same 48-visit graph with `--ctx 4096`: per-layer q4 KV caches and
`attn_fast` + combine replace the one-key stub. The caches are zero-filled, so the
token is not meaningful; the *timing* is, because the kernels read the same bytes from
the same layout. It does not model the per-token q4 append (2 dispatches, ~3 us/visit,
~0.15 ms/token). On the final build the delta over the stub graph is **4.7 ms**; it was 3.7 ms before the Q8_0 warp change, not the 9.6 ms the
isolated `attn4k-test` numbers suggest: those are best-of-5 around `queue_submit` +
`wait_idle`, and on this driver submit/teardown dominates a 0.2 ms kernel. Warm,
back-to-back inside one command buffer, the same attention costs ~77 us per visit
(8 global + 40 SWA).

Validated on the real GGUF, one token, the true 48-visit order (prelude 0-5, core
6-17 pass 0/1/2, postlude 18-23), output mix, norm, 201024-row IQ4_XS head, softcap,
argmax. `results/raw/m14/fused2.txt` is the run; `results/raw/m14/fused2/` has the
state dump; `results/raw/m14/final-q8warp-1key.txt` is the final run and `q8warp-final/` its dump.

Quality: the final norm vs the M11 corrected-host reference
(`results/raw/m11/final_norm_ref.bin`) is max_abs 0.186, rel 1.05%, **cos 0.9999463**
(M11 reported 0.9998108). The greedy token and the whole top-5 are identical:
149877, 272, 1513, 3282, 916; logits 19.603493 / 19.504267 / 19.288185 / 19.211372 /
19.069702 (the warp Q8_0 kernel changes only the per-uint scale order, so the last
digits move by <=6e-6 vs the previous build). The fused1 and fused2 state dumps are
byte-identical, and the router rewrite did not change any expert id.

Caveat that must travel with these numbers: the validated token/top5 graph still uses
the **one-key token-0 attention stub** (`attn_t0_q4`). The `--ctx 4096` timing graph
has real per-layer 4K KV caches and real `attn_fast`, but zero-filled KV, so it measures
**31.7 tok/s** without validating a 4K token. That is the honest state: 30+ at 4K is
measured as a timing result, not as a quality-validated 4K decode.

## What was actually slow

The graph is a chain of ~1400 tiny dispatches with a full pipeline barrier between
dependent steps. Ablation on the post-router graph (one flag removes a category and its
barriers; the token is garbage in those runs, only the time is used). Rows come from
separate runs, so they do not sum exactly to the baseline (variance is ~1 ms):

| ablation | GPU ms | marginal cost | share |
|---|---:|---:|---:|
| none (post-router) | 27.5-28.5 | - | - |
| skip moe | 14.86 | ~12.6 ms | 45% |
| skip dense | 20.79 | ~6.7 ms | 24% |
| skip attn | 25.35 | 3.2 ms | 11% |
| skip ctrl | 25.22 | 3.3 ms | 12% |
| skip head | 25.56 | ~1.9 ms | 7% |
| `--no-barriers` (timing only, races) | 20.45 | ~7 ms sync | 25% |

The control was more expensive than its kernel bytes (0.9 ms of kernels, 232/201 GB/s on the final bench)
because 24 of the 48 visits run 22 barriers of control bookkeeping. That is the next
target; the interleave in change 6 cuts 8 barriers per pass>0 visit. A full
four-direction fusion (repacked control weights, 4 dispatches total) would cut the
remaining ~10. An earlier 0.9 ms control reading came from a mislabeled raw file and is
superseded by the saved `abl2-ctrl.txt` (25.22 ms).

The single largest per-kernel finding was not bandwidth: the router's top-8 selection was **one thread doing 8 x 128
serial comparisons**, 92 us of latency per visit = 4.4 ms/token. Its back-to-back
number looked like 1.2 us because 200 independent single-workgroup dispatches
overlap across CUs; a barrier exposes the true latency. Anything measured
"back-to-back" in this engine is throughput, not graph latency.

## Per-kernel profile (isolated dispatches, real weights)

`graph48 --bench-kernels --bench-layers 11 --bench-reps 200`, ms/call with a
barrier after each call vs back-to-back, and GB/s from the repacked weight bytes.
Layer 11 is a core layer (3 visits/token, 2 of them with the loop control).

| kernel | ms (barrier) | ms (back-to-back) | GB/s | ms/token |
|---|---:|---:|---:|---:|
| Q (Q8_0, warp) | 0.0280 | 0.0233 | 268.8 | 0.084 |
| K (Q8_0, warp) | 0.0112 | 0.0074 | 224.5 | 0.034 |
| V (Q8_0, warp) | 0.0106 | 0.0075 | 235.8 | 0.032 |
| R (Q8_0, 384 rows, warp) | 0.0094 | 0.0029 | 100.0 | 0.028 |
| sink (BF16, 24 rows) | 0.0077 | 0.0006 | - | 0.023 |
| attn gate (Q8_0, warp) | 0.0268 | 0.0232 | 280.2 | 0.081 |
| O (Q8_0, warp, gated+post+residual) | 0.0320 | 0.0273 | 235.2 | 0.096 |
| input norm (1 WG) | 0.0050 | 0.0007 | - | 0.015 |
| q4 K build | 0.0018 | 0.0005 | - | 0.005 |
| rel bias | 0.0023 | 0.0007 | - | 0.007 |
| attention stub (1 key) | 0.0024 | 0.0007 | - | 0.007 |
| router GEMV | 0.0037 | 0.0010 | 319.7 | 0.011 |
| route top-8 (old) | **0.0949** | 0.0012 | - | 0.285 |
| route top-8 (parallel) | 0.0094 | 0.0008 | - | 0.028 |
| gate/up (IQ2_XS) | 0.1040 | 0.0951 | 118.1 | 0.312 |
| SiTU | 0.0016 | 0.0008 | - | 0.005 |
| down (NVFP4) | 0.1455 | 0.1368 | 82.1 | 0.436 |
| wsum+post+add (fused) | 0.0032 | 0.0004 | - | 0.010 |
| ctrl rms / down / gain / apply | 0.0051 / 0.0051 / 0.0029 / 0.0014 | - | 232 / 201 | 0.030 total |

Layer 18 (Q4_K q, Q5_K k, Q6_K O): Q 0.0567, K 0.0181, V 0.0180, gate 0.0383,
O 0.0474, gate/up 0.0738 (148.3 GB/s), down 0.1431 (83.4 GB/s).
Layer 0 (IQ1_S gate/up, Q2_0 down): gate/up 0.1090 (76.1 GB/s), down 0.0686
(99.0 GB/s). The Q8_0 numbers above are the warp kernels; the K-type dense kernels
(Q4_K/Q5_K/Q6_K) are unchanged. M16 re-measured IQ2_XS gate/up at 0.0724 ms /
169.5 GB/s in a dedicated window; the 0.104 / 118.1 row above appears to include
contention (see M16).

After the warp Q8_0 and control changes the graph is 25.96 ms. The isolated Q8_0
kernels improved 1.75x, which accounts for ~2.2 ms of dense, and the control barrier
count fell by 8 per pass>0 visit (~0.9 ms). The remaining split is approximately:
moe 12.6, dense 4.5, attention 3.2, control 2.4, head 2.7 ms. (The ablation rows in
the previous section were measured on the 27.5-28.5 ms build; these are the measured
kernel deltas applied to it, except head, which was re-measured on the final build:
`abl3-head.txt` 23.22 ms vs 25.96, marginal 2.74 ms.)

The head is not in this table because it is one 201024-row dispatch, not a per-layer
pipe. Its marginal in-graph cost is the `--skip head` difference: **1.0-2.7 ms** for
246 MB, i.e. 91-250 GB/s (noisy across builds; the final build measured 2.74 ms,
`abl3-head.txt`). The old 28-row kernel was ~6 ms of the 32 ms graph. Next lever for
it is rows/WG and shared-staged block scales; at 300 GB/s the floor is 0.8 ms.

## Changes

1. **Barrier regrouping** (`record_visit`). The Q/K/V input norms were three
   dispatches with three barriers; they are independent, so one barrier. Q/K/V/R/sink
   likewise: five dispatches, one barrier. The attention prep went from 9 barriers
   (SWA) / 10 (global) to 3 / 4 by grouping clip/conv/q4-build/rel-bias into their
   real dependency levels. The three loop-control input rows are copied in one group
   and the three (rms, down, gain+forget, apply) chains no longer insert a barrier
   between the copies of different rows.
2. **Parallel router** (`router_top8_par.comp`). Tree reduction for each of the 8
   selection rounds, same tie-break (lowest index wins). 92 us -> 7.8 us per visit,
   ids identical.
3. **Warp head** (`iq4xs_gemv_warp.comp`). One warp per output row, lane l reads
   uint l, l+32, ... of the 306-uint row, so a warp instruction touches 128 B
   contiguous instead of a 136 B stride per thread. The 16-entry IQ4_NL codebook is
   packed into 4 uints (a dynamically indexed `const int[16]` is a slow path here).
   28 rows/WG -> 8 rows/WG. In-graph head ~6 ms -> 1-2 ms.
4. **Fused O** (`q*_gemv_*_gated.comp`). O now stages
   `attn * sigmoid(gate)` itself (same stable sigmoid as `sigmoid_mul.comp`), then
   applies the token-0 post-conv `(y + w[3+4r]*y)/sqrt(5)` and the residual
   `+prev` in the row write. Removes `sigmul`, `postconv` and `ffnadd`: 3 dispatches
   and 3 barriers per visit, and the `gated`/`out` round trips.
5. **Fused wsum** (`weighted_sum_post.comp`). The expert weighted sum now applies
   the FFN post-conv and the residual add and writes `layer` directly. Removes
   `ffnpost` and `add`: 2 dispatches and 2 barriers per visit.
6. **Control interleave** (`record_visit`). The three attention-input control chains
   (`q`,`k`,`v` for each pass>0 visit) are independent but were run to completion one
   after another with a barrier between every stage (12). Interleaving the stages
   (all rms, then all down, then all gain/forget, then all apply) uses 4 barriers with
   the same dispatches, buffers and arithmetic. The msg_rows and cat copies are also
   one group now.
7. **Warp Q8_0 dense** (`q8_0_gemv_warps{,_gated}.comp`). K/V/R/gate/O for the many
   Q8_0 projections use the head's mapping: warp-per-row, lane-per-uint, 8 rows/WG.
   `dense-diff` on real GGUF rows: blk.0 K/O/rel 2.4/2.4/3.6e-7, all 8 shapes, 0 bad
   rows. Isolated layer 11: gate 160 -> **280 GB/s**, O 130 -> **235**, K 127 -> **224**,
   V 139 -> **236**, Q 159 -> **269** (~1.75x). The graph token/logits confirm it
   (149877, top5 identical; logits move by <=6e-6 from the per-uint scale order).
8. **Preserved** the M13 dense fast path and the M12 expert fast paths; the K-type
   dense kernels are unchanged.

Rejected:

- **Compute-only ("lite") barrier**: wrong results (copies are transfer ops) and
  slower (32.31 ms vs 31.48), so the full compute+transfer barrier stays.
- **NVFP4 packed codebook** (`nvfp4_gemv_dyn_fast2.comp`): same 84 GB/s as the
  `const int[16]` version, no win. The NVFP4 down kernel is not codebook-bound; it
  is limited by something else (likely occupancy / the 1152-float shared stage per
  workgroup, 1320 workgroups per visit).
- **Barrier removal outright** (`--no-barriers`): 20.45 ms, but races; kept only as
  a lower-bound tool.

## Real 4K attention: measured in-graph 31.7 tok/s

The validated 1-key graph uses `attn_t0_q4`, which is exact only for a one-key cache.
`--ctx 4096` replaces it with per-layer q4 KV caches (4 global x 2.62 MB, 20 SWA x
0.66 MB) and `attn_fast` + `attn_fast_combine`: **31.51 ms = 31.73 tok/s** on the
final build (32.24 / 32.53 ms = 30.2 before the warp Q8_0 change). The caches are
zero-filled, so the token (105407) is not a quality result; the timing is real because
the same kernels read the same bytes from the same layout. The path does not model the
per-token q4 append (2 dispatches, ~0.15 ms/token).

Isolated kernel numbers (`attn4k-test --fast`, best of 5, CPU-verified, around
`queue_submit` + `wait_idle`):

| case | ms | unique KV | GB/s |
|---|---:|---:|---:|
| 4096 keys, global, chunk 512 | 0.248-0.297 | 5.00 MiB | 17.7-21.1 |
| 1024 keys, window 1024, chunk 128 | 0.169-0.186 | 1.25 MiB | 7.0-7.8 |

Those overstate the in-graph cost ~3x: submit/teardown dominates a 0.2 ms kernel.
Warm and back-to-back in one command buffer the 48 attention visits add **4.7 ms**
(~98 us/visit) on the final build.

Two attention optimizations were built, validated against the CPU reference, and
rejected on speed:

- **Precomputed per-(head,distance) bias table** (`rel_bias_table.comp` +
  `attn_fast_b.comp`): correct (max_abs 1.25e-8) but 0.671 ms vs 0.440 ms at 4096. The
  16-term lane-0 bias dot is L1-resident; the table lookup is a worse access pattern.
- **64-key K/V tiles in shared memory** (`attn_fast_smem.comp`): correct; 0.227-0.304
  vs 0.248-0.297, within noise. It is retained in `attn4k-test --smem`, not wired into
  the graph.

Remaining attention ideas: one workgroup per (KV head, chunk) computing all 3 Q heads
was built and is 18x slower (see M15 below); the useful direction is the prefill tile
kernel at M=1, which stages K/V tiles once for all heads. Not built.


## M15: expert warp remap refuted; head pinned at 132 GB/s

M14 left MoE at 12.6 ms (gate/up 104 us at 118 GB/s, down 145 us at 82 GB/s), the
largest remaining cost. The warp-coalesced mapping that gave dense Q8_0 1.75x was
applied to the expert GEMVs. It is **2x slower**, and the hypothesis is closed for
this kernel family.

| kernel | mapping | ms/call | GB/s |
|---|---:|---:|---:|
| Q2_0 down (shipped) | thread per (row, block), 14 rows/WG | 0.0693 | 100.5 |
| Q2_0 down warp | warp per row, lane per u32, 8 rows/WG | 0.1340 | 52.0 |
| Q2_0 down 28-row | 28 rows/WG, two 14-row batches | 0.0681 | 102.3 |
| NVFP4 down (shipped) | 14 rows/WG | 0.1484 | 80.5 |
| NVFP4 down 28-row | 28 rows/WG, two batches | 0.1618 | 73.8 |

`expert-diff` on real GGUF expert rows (experts 3/77/120, 64 rows each): the warp
kernel is correct (rel 1.5-1.9e-7) and both 28-row kernels are bit-identical (max_abs 0.0).
Why the remap fails: the existing thread-per-block mapping already coalesces a warp
over ~1.8 rows (640 B contiguous) and the 36 B per-thread block stays in L1;
lane-per-u32 adds a redundant block-scale load per data word and shortens each lane's
chain to 3 words, losing ILP. The 28-row batch halves the x re-stage (which is ~46% of
the weight bytes at 14 rows) but adds two serial batches and two in-kernel barriers:
neutral for Q2_0, 11% worse for NVFP4. Neither is wired into the graph.

Head: `--bench-head` measures the shipped kernel at **1.858 ms / 132.4 GB/s** (the
2.74 ms skip-head ablation was cold-cache + single-sample variance). Three variants:

| head variant | ms | GB/s |
|---|---:|---:|
| shipped warp1 (warp/row, packed LUT) | 1.858 | 132.4 |
| warp2: per-row scales staged in shared + vec4 x | 1.993 | 123.4 |
| warp4: two rows per warp, bit-identical | 1.790 | 137.5 |

warp4 is 3.7% faster and numerically exact, but 0.07 ms does not justify a second
kernel; the head stays at ~132 GB/s, far below its 0.82 ms bandwidth floor. The limit
is not coalescing, x staging or the block-scale re-reads; it is something structural
(rows are only 1.2 KB, 25128 workgroups) that these three mappings do not move.

Net M15: **no tok/s change**. The graph remains 25.96 ms / 37.434 tok/s and 31.51 ms /
31.732 tok/s at 4K. The expert GEMVs need a different representation (fewer codebook
loads per value, or an L1-resident dequantized tile / hot-expert cache), not a remap.

Also attempted and rejected: **3 Q heads per KV-head workgroup** (`attn_fast3.comp`).
One workgroup per (KV head, chunk) loads K/V once and computes all 3 heads, cutting
issued K/V bytes 3x. It is numerically correct (rel 2.1e-6) but **18x slower**:
4.60-4.88 ms vs 0.25 at 4096, 1.30-1.62 ms vs 0.17-0.19 at 1024. The per-head state
arrays and three `subgroupClusteredAdd`s per key serialize the loop; the current
one-head, four-cluster kernel is the right shape. Raw: `results/raw/m15/attn-fast3.txt`.

## M16: expert codebook profile and representation tests

Per-call codebook vs weight bytes, computed from the block formats and the kernel
lookup rates. gate/up = 2304 rows x 2304 values x 8 experts = 42.47M values; down =
2304 x 1152 x 8 = 21.23M values.

| type | block | weight B/value | weights/call | codebook per 8 values | codebook/call | ratio |
|---|---:|---:|---:|---:|---:|---:|
| IQ1_S (19) | 50 B/256 | 0.195 | 8.30 MB | 8 B (one u64) | 42.47 MB | 5.1x |
| IQ2_XXS (16) | 66 B/256 | 0.258 | 10.95 MB | 8 B grid + 1 B signs | 47.78 MB | 4.4x |
| IQ2_XS (17) | 74 B/256 | 0.289 | 12.28 MB | 8 B grid + 1 B signs | 47.78 MB | 3.9x |
| IQ2_S (22) | 82 B/256 | 0.320 | 13.60 MB | 8 B grid + 1 B signs | 47.78 MB | 3.5x |
| Q2_0 (42, down) | 18 B/64 | 0.281 | 5.97 MB | none | 0 | 0 |
| NVFP4 (40, down) | 36 B/64 | 0.563 | 11.94 MB | none (packed in registers) | 0 | 0 |

The codebook is 3.5-5.1x the weight bytes for the IQ types, but it is table data
(2-16 KiB) and should be L1-resident. Two measurements argue against "codebook-bound"
as the whole story: Q2_0 down has **no codebook at all** and runs at 100 GB/s, while
IQ2_XS gate/up with a 4 KiB codebook runs at 118 GB/s; IQ1_S with a 16 KiB codebook is
the slowest at 76 GB/s. Two tests follow: (A) stage the codebook in shared memory so it
cannot be evicted by the weight stream, and (B) an occupancy/tail test on gate/up,
which launches only 168 workgroups at 112 rows/WG.

Results (measured):

| variant | layer 11 ms | layer 17 ms | GB/s (l11) | verdict |
|---|---:|---:|---:|---|
| shipped, 112 rows/WG | 0.0724 | 0.0730 | 169.5 | reference |
| shared codebook + signs | 0.0791 | 0.0803 | 155.2 | **9% slower**, bit-identical (max_abs 0.0) |
| 56 rows/WG | 0.0867 | 0.0842 | 141.6 | **17% slower** |

Both hypotheses are refuted. The codebook is already L1-resident (staging it in
shared adds 4 KiB per workgroup and the copy, and is slower), and gate/up is not
tail-bound by its 168 workgroups (halving rows/WG makes it worse; the 112-row
workgroup amortises the x stage and launch overhead better).

The measurement also corrects the rate: in a dedicated window IQ2_XS gate/up is
**169-170 GB/s**, not the 118 GB/s recorded in the M14 table (that sample was taken in
a busier window). The M16-relative comparisons are back-to-back in one run, so they
are reliable; absolute rates move 20-40% between windows on this box.

**Experiment B (pre-dequantized hot-expert tile) is ruled out by arithmetic.** The
tile must store more bytes per value than IQ2: int8 = 1.0 B/value (3.4x), 4-bit with a
per-32 block scale = 0.56 B/value (1.9x). To break even it would have to run 3.4x
(int8) or 1.9x (4-bit) faster than the 169 GB/s IQ2 kernel, i.e. 570 or 320 GB/s. The
first exceeds the card; the second is at the DRAM ceiling the dense kernels reach only
with 8x larger rows. Since Experiment A also shows the codebook is not the limiter,
there is no byte budget in which the tile wins. It was not built.

M16 conclusion: the expert GEMVs are **not codebook-bound**. They run at 80 GB/s
(NVFP4 down, 4.5 bits/value plus a 4-scale decode) to 170 GB/s (IQ2_XS gate/up), which
is 60-75% of the dense warp kernels' 224-280 GB/s. The remaining MoE time is the GEMV
bytes plus an estimated 3-4 ms of routing, FFN norm/mix and barrier overhead (from the
per-kernel bench; a fresh `--skip moe` ablation could not be taken - every attempt hit
the allocation lottery on this contended card). If gate/up is 169 GB/s rather than 118,
the M14 MoE marginal is closer to ~11 ms than 12.6, unverified. Representation changes
that add bytes/value lose by arithmetic; the open directions are (a) cutting the
small-kernel/barrier overhead (router/route/situ/wsum fusion), or (b) a vectorized
block load (pad IQ2 76 B blocks to 80 B, five uvec4 loads instead of 25 scalar loads)
if a load-bound gate can be shown.

## M17: dependent-stage fusions and the real barrier cost

The no-barriers ablation (20.45 vs 25.96 ms) suggested ~5-7 ms of sync, which implies
~4.7 us per pipeline barrier across ~1100 barriers. M17 tested that model with two
bit-exact fusions:

1. **Control gain/forget/apply -> one kernel** (`control_gfa.comp`). One workgroup per
   row computes both 64-value dots and applies
   `cur - tanh(forget)*cur + tanh(gain)*msg`. Gain runs in warp 0 and forget in warp 1
   so the two dots issue concurrently (the old pair overlapped as separate dispatches),
   and the 16 vec4 partials are reduced in the same binary tree as `f32_gemv.comp`, so
   it is bit-exact (`ctrl-diff`: max_abs 0.0).
   It replaces 3 dispatches and 2 barriers with 1 and 1, for each of the 4 control
   directions per pass>0 visit: 8 dispatches and 4 barriers removed per visit.
2. **Attention mix writes its destinations directly** (`depth_mix3.comp`). The mix
   used to write a packed `mix3` and then copy to `attn_in`/`k_in`/`v_in` with another
   barrier; the direct-output variant removes the copy group and one barrier per visit.

Result: the graph is numerically identical (token 149877, top5 and all logits
unchanged) at **25.28 ms GPU / 26.03 total = 38.423 tok/s**, versus 25.39 / 26.21 =
38.148 before. That is a 0.1 ms sample difference, inside the +-0.3 ms run-to-run
variance. The barrier-cost model overestimates by ~4x here: the remaining ~1030
barriers cost ~1-2 us each, not 4.7, because most of the "sync" in the no-barriers run
was lost overlap rather than barrier instructions.

The other two requested fusions are rejected by arithmetic, not by measurement:

- **SiTU + down**: down launches 1320 workgroups per visit; recomputing SiTU in each
  would be 1320*1152 = 1.5M tanh/exp evaluations against 9K today (~0.7 ms of extra
  ALU) to save one ~5 us dispatch + barrier. Negative.
- **Router + route**: the router is 128 single-row workgroups, so route can only merge
  into `gu` by recomputing the top-8 in all 168 `gu` workgroups (~0.1 ms of redundant
  selection) to save one ~5 us dispatch + barrier. Negative.

Only fusions that remove a barrier without redundant work pay: the two above, plus the
not-built `ffn_in`-as-mix-input (0.2 ms) and mix+norm for pass 0 (0.12 ms). Real 4K
was not re-measured (no low-VRAM window; 41 attempts failed at 5.6-7.1 GB); neither
fusion touches the attention path, so the committed 31.732 stands.

## M18: down experts are latency-bound; two rows per thread is 2x

M17 left the down GEMVs as the slowest expert kernels (Q2_0 99-101 GB/s, NVFP4
82 GB/s). Four structural variants were built with the same dequant math and dynamic
expert base, all compared against the shipped kernel on the full layer output:

| variant | Q2_0 down | NVFP4 down | verdict |
|---|---:|---:|---|
| shipped (14 rows/WG, one row per thread) | 0.0698 ms / 99.9 GB/s | 0.1446 ms / 82.6 GB/s | reference |
| **ILP2: 28 rows/WG, two rows per thread** | **0.0337 ms / 206.8 GB/s** | 0.2020 ms / 59.1 GB/s | **Q2_0 2.07x, NVFP4 -40%** |
| **ILP4: 56 rows/WG, four rows per thread** | **0.0260 ms / 267.7 GB/s** | - | **Q2_0 2.68x vs M17, bit-identical** |
| shared 256-entry dequant LUT | 0.0839 ms / 83.0 GB/s | - | -22% |
| 128 threads / 7 rows (occupancy probe) | 0.0736 ms / 94.7 GB/s | - | -6% |

The ILP2 kernel is **bit-identical** to the shipped one (max_abs 0.0 over the full
2304 rows x 8 experts for both layers 0 and 20) because it keeps the per-row
accumulator split (a0..a3) and the same final combine. The win is instruction-level
parallelism: two independent 64-value chains per thread plus the sixteen x values of
a block loaded once for both rows. The 14-row *batch* variant (same one-row-per-thread
mapping, two serial batches) was neutral, and the LUT and 128-thread variants are
slower, so the limit is neither bytes, instructions, nor occupancy: it is the single
dependent chain per thread.

NVFP4 is the exception: the same ILP2 structure is 40% slower. Its inner loop carries
the ue4m3 scale decode and the codebook lookups, so doubling the rows per thread
doubles the live registers and the serialized per-row work; the shipped fast2 stays.

ILP4 extends the same idea to four rows per thread (56 rows/WG) and is another 1.30x
over ILP2: 0.0260 ms / 267.7 GB/s, bit-identical over the full output. Q2_0's inner
loop is simple enough that four live chains fit in registers; NVFP4's ue4m3 decode
does not, which is why the same structure loses there. Q2_0 is 17 of the 24 layers, so
this is the one that matters. ILP4 is wired into `build_layer_w` (56-row grid); the
End-to-end correctness is validated despite the card being owned: `--val-host-tail 3`
loads layers 3-23 in host-visible memory (heap 0) so the device footprint is ~1.5 GB.
That run gives token **149877**, top5 `[149877,272,1513,3282,916]`, **every logit
identical** to the M17 build, and final-norm **cos 0.999946347**. Its 646 ms is
PCIe-bound and is not a timing result.

The AMD timing is still unmeasured: M5's lock and back-to-back prefill jobs beat the
25 s weight load every attempt, and the Intel iGPU cannot hold the 8.56 GB graph (fails
at 7.58 GB). Arithmetic from the measured per-visit costs: ~36 Q2_0 down visits x
(0.0698 - 0.0260) = **~1.6 ms/token projected**, i.e. ~23.7 ms / ~42 tok/s, but that is
a projection and is not claimed as a measurement. The last measured full graph remains
25.28 ms / 38.423 tok/s (M17 build).

## M19: native multi-token verification — arithmetically capped at 1.28x

The task was to beat the llama.cpp spec result (0.136x, killed by 67 Vulkan graph
reallocations) with a native verify pass: one KV read for K+1 queries, batched
projections, prefix truncation, no reallocations. The engineering gate is real, but
the measured acceptance makes the targets unreachable before any of it is built.

**1. Acceptance caps the multiplier.** The 128K suffix oracle (spec-decode.md,
most-recent and frequency selectors, exact token repeats) gives:

| K | fire rate | accepted per verification pass | **tokens per step** |
|---:|---:|---:|---:|
| 2 | 57.5% | 1.466 | 1.268 |
| 4 | 57.5% | 1.490 | 1.282 |
| 8 | 57.7% | 1.497 | 1.286 |

Throughput is tokens per *step*, because 42.5% of steps find no match and are plain
decodes. A verification pass that costs one plain token therefore gives at most
**1.28x**; a free pass gives 1.28x, and any real pass cost multiplies by P0/Ps < 1.
The "cheating" selector with future knowledge reaches 1.443/step, still below 1.5. So
**1.5x is not reachable by any suffix drafter on this workload**, and 100 tok/s at
500K (which needs ~2.3x over the 43.6 tok/s no-spec projection) is further out.

**2. Projections do amortize.** `prefill-gemm` already benches M=1 vs M=8 on real
weights (`results/raw/prefill-gemm/run1.txt`). M=8 costs 1.006-1.025x M=1:

| matrix | M=1 | M=8 | ratio |
|---|---:|---:|---:|
| Q8_0 attn_output | 0.460 ms | 0.468 ms | 1.017 |
| Q6_K attn_output | 0.483 ms | 0.486 ms | 1.006 |
| Q4_K | 0.443 ms | 0.454 ms | 1.025 |
| IQ1_S expert | 0.284 ms | 0.290 ms | 1.021 |

So the weight read is fully shared across the verify batch. That is the part the
native engine would fix and it is already fast.

**3. Attention does not amortize at 500K.** The decode attention is already close to
compute-bound at M=1: 8 global visits x 24 heads x 500K x 128 x 2 = 24.6 GFLOP at the
measured 1.77 TFLOP/s is ~14 ms against an 18 ms read. At M=4 the dots are 4x while
the KV read is unchanged: the pass attention is ~55 ms versus 18 ms plain. Per
accepted token (1.28) that is worse than plain decode. Sparse KV moves the read down
but not the 4x dot cost.

**4. Consequence.** A native verify pass costs at least one plain token (projections
1.02x, attention/elementwise extra) and produces 1.28 tokens per step, so the realistic
multiplier is 1.0-1.2x at 4K and below 1.0 at 500K. The measured llama.cpp best-case
intrinsic was already 0.67-0.81x, consistent. The 100 tok/s path needs a better drafter
(the cheating suffix ceiling is 1.44x; mainline DSpark reports 1.1-1.2x), not more
verification engineering.

**5. What was built and left ready.** `prefill-chain --verify-bench --draft K` loads a
48-slot checkpoint and times `run_chunk(m)` for m = 1, K/2, K+1 with the chain sized
for K+1, reporting the pass-cost ratio. It was not run: the 500K prefill owned the card
for the whole window (0.62 tok/s streamed decode, chunk 14/30 at 58 tok/s). It is the
right instrument if the lever is revisited with a trained drafter or a shorter context.

**The projected 100 tok/s path, separately and not as a claim.** The no-spec 500K
component projection with sparse KV is 22.95 ms = 43.6 tok/s. Applying the maximum
suffix multiplier (1.28x, itself conditional on a free pass) gives **55.8 tok/s**. The
4 GiB expert cache and read-side sparse reduce the *base* cost, not the multiplier. To
reach 100 tok/s the multiplier would have to be **2.29x**, i.e. >=2.29 accepted tokens
per step on average; the suffix oracle reaches 1.29 and the future-knowledge ceiling
1.44. That requires a trained drafter (the doc measures mainline DSpark at 1.1-1.2x),
not a faster verify kernel. So the 100 path is not a verification-engineering problem.

No 50/100 claim is made, and the lever is not integrated: its arithmetic ceiling is
below the 1.15x keep gate once a pass costs more than a plain token.

## Reproduce

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin graph48 --bin head-test --bin dense-diff --bin attn4k-test
.\target\release\graph48.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --dump ..\results\raw\m14\q8warp-final
.\target\release\graph48.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --ctx 4096
.\target\release\graph48.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --skip moe      # ablation
.\target\release\graph48.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --bench-kernels --bench-layers 11 --bench-reps 200
.\target\release\dense-diff.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf            # warp Q8_0 vs exact
.\target\release\attn4k-test.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --keys 4096 --fast [--smem|--bias-table]
```

Scripts: `scripts/m14-gpu-batch.ps1` (full batch), `m14-small.ps1` (low-memory checks),
`m14-validate.ps1` (retry + VRAM gate), `m14-hunt.ps1` and `m14-ablations.ps1` (wait
for a free window). The full graph needs ~8.7 GB of the 10.7 GB card; with `dwm` holding
2-4 GB it only loads in a low-VRAM window, hence the retry loops. Uploads must keep the
256 MB staging buffer: shrinking it to 64 MB made large per-layer uploads allocate temp
host-visible buffers and exhausted that heap at 4.07 GB.

`--profile` is inert on this machine: the AMD Windows compute queue reports
`timestampValidBits = 0`, and a timestamp write + wait hangs. `gpu.rs` now detects
this and prints it instead of hanging; that is why the M12 `graph48 --profile` numbers
never appeared. All profile numbers here are isolated dispatches or ablations.

One GPU job at a time. All runs above were taken with no llama/prefill process
resident (checked against `GPU Adapter Memory\\Dedicated Usage` before each batch).

## 2026-11-29 - `--decode` all-NaN: the KV geometry, not the head

Symptom (reported): `prefill-chain --decode` gave `raw nan 200058 inf 0`,
`finaln nan 2304/2304` and `logits top5: 0:30.0000 1:30.0000 ... 4:30.0000` at
ctx 64, 256, 1024, 4096 and 499995, while `serve-500k` on the same module's
`HeadGpu` measured `nan=0/200058` (`results/raw/decode/e2e-nohash.err:23`).
The head was never the problem; it was being fed.

### Cause: the checkpoint fixes the KV width, `--decode` ignored it

The 48-slot checkpoint stores, per global (non-shared) layer,
`[kcache, vcache, hist_k, hist_v, hist_post, hist_ffn]` and records no
geometry. For `c30` the payload of `kv48-c30-s05.bin` is 640,728,832 B, which
fixes the cache at **500,507 keys** - 499,995 document positions plus the 512
spare that make room for decoding. `--max-keys 500507` was a *manual*
requirement, documented only in prose; the code sized the caches from
`--ctx` (`max_keys = max(--ctx, 2*--chunk)`), i.e. 32,768 for the small-ctx
sweep and 499,995 for the 500K one.

`load_parts` checks the payload FNV but not that the target buffers sum to the
payload length. With a narrower cache the six parts of a global layer land at
the wrong offsets: `kcache`/`vcache` take a prefix of q4 KV data (finite by
construction), while `hist_k`, `hist_v`, `hist_post` and `hist_ffn` are filled
from raw q4 bytes and read back as f32.

CPU-only measurement (`scripts/ckpt-nan-proof.py`,
`results/raw/prefill-chain/nanfix-hist-proof.txt`):

| geometry | load B | payload B | non-finite f32 words in the four history buffers |
|---|---:|---:|---:|
| checkpoint width 500,507 | 640,728,832 | 640,728,832 | **0** |
| `--ctx 499995`, no `--max-keys` (499,995) | 640,073,472 | 640,728,832 | **22** (3+5+8+6) |
| `--ctx 64/256/1024/4096` (2*chunk = 32,768) | 42,022,912 | 640,728,832 | **28** (8+3+11+6) |

One NaN in `hist_post` is enough: it enters the FFN depth mix, the softmax
score goes NaN, and the mixed row is NaN for all 2,304 dims. `outmix` and
`finaln` are then NaN, hence all 200,058 logits.

Why the capped top5 printed `30.0000` and not NaN: `softcap.comp` computes
`e = exp(2*min(abs(v/cap), 20))`, and on this driver `min(NaN, 20)` returns 20,
so `t -> 1`, `v < 0` is false, and `y = cap = 30.0` for every NaN. The sampler
then sees a flat 30.0 vector, which makes `exp(x-mx) = 1` everywhere: the
poisoned path is **uniform random over 200,058 ids**, not a constant token. It
cannot produce 256 tokens of prose, but a lucky single id can look like a word.

Why serve never saw it: serve has its own loader (`load_ckpt` /
`load_slot_resized` in `serve-500k.rs`) that reads the source stride from
`s05` and re-strides each KV head into its target, printing
`source stride 500507, target stride 500317` (`e2e-nohash.err:20`). The
`--decode` entry point had no equivalent.

This also explains why the 2K/16K probes looked fine: the `c1`/`unb16` tags are
exactly 32,768 keys wide, which is what `2*--chunk` produces, so those runs were
accidentally exact. Only a checkpoint with spare keys (the 500K tags, 500,507 or
500,846) or a `--ctx` above 32,768 hits the mismatch.

### Fix designed, not applied (file owned by the D1 track)

The decode entry point needs three things, all inside `fn main` so serve's
loader and the head stay byte-identical:

* read the saved width from the global-layer slot payload
  (`keys = ((total - 79872) / 2) / (NKV*80)`, cross-checked on slots 5 and 23)
  and allocate `Chain` to it instead of to `--ctx`;
* make an explicit `--max-keys` that disagrees a hard error, and bail when
  `--ctx + --decode` runs past the cache;
* load every decode part through an exact-length check, so a future drift is a
  message rather than NaN.

This is **not in the tree**: `--decode` still sizes from `--ctx` at HEAD. The
change is parked because the Q/K/V norm-aliasing fix (20 of 48 visits build K/V
from the Q-gated state) owns `prefill-chain.rs` and is the higher-priority
correctness bug. The NaN fix is a follow-up in the same function.

### What this says about the record

* The **0.218 tok/s 500K decode is real**, and its **War-and-Peace
  continuation is real**. `run71-decode256-500k-fixed.txt` at ctx 499995
  printed finite logits (`68014:27.2005 198:26.5228 220:25.5501 ...`), and its
  256 ids in `decode500-500k-ids.txt` detokenize (via
  `scripts/detok_inkling.py`) to `decode500-fixed.txt` ("CHAPTER XI / Princess
  Mary had gone out to the garden..."). It passed the matching geometry
  explicitly, so its top-8 was fed by real logits.
* The all-NaN sweep is the **flagless** invocation of the same binary. Its
  output is uniform random, not prose. The id 171838 that one such run wrote to
  `decode500-ids.txt` is not evidence of anything the model said.
* So neither historical number came from NaN. What was wrong was the *entry
  point*: a required flag the code did not enforce, with a silent misload as
  the failure mode.
