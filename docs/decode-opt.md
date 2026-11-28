# Decode optimization: 23.37 -> 35.0 tok/s at the M11 graph shape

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
| real 4K attention in-graph (timing graph, synthetic KV) | 0.83 | 32.24 | 33.07 | **30.24** | 105407 (timing only) |
| same 4K graph, second run | 1.02 | 32.53 | 33.55 | 29.81 | 105407 (timing only) |

The 4K row is the same 48-visit graph with `--ctx 4096`: per-layer q4 KV caches and
`attn_fast` + combine replace the one-key stub. The caches are zero-filled, so the
token is not meaningful; the *timing* is, because the kernels read the same bytes from
the same layout. It does not model the per-token q4 append (2 dispatches, ~3 us/visit,
~0.15 ms/token). The delta over the stub graph is **3.7 ms**, not the 9.6 ms the
isolated `attn4k-test` numbers suggest: those are best-of-5 around `queue_submit` +
`wait_idle`, and on this driver submit/teardown dominates a 0.2 ms kernel. Warm,
back-to-back inside one command buffer, the same attention costs ~77 us per visit
(8 global + 40 SWA).

Validated on the real GGUF, one token, the true 48-visit order (prelude 0-5, core
6-17 pass 0/1/2, postlude 18-23), output mix, norm, 201024-row IQ4_XS head, softcap,
argmax. `results/raw/m14/fused2.txt` is the run; `results/raw/m14/fused2/` has the
state dump.

Quality: the final norm vs the M11 corrected-host reference
(`results/raw/m11/final_norm_ref.bin`) is max_abs 0.186, rel 1.05%, **cos 0.9999463**
(M11 reported 0.9998108). The greedy token and the whole top-5 are identical:
149877, 272, 1513, 3282, 916; logits 19.603493 / 19.504265 / 19.288183 / 19.211372 /
19.069696. The per-visit state dumps fused1 and fused2 are byte-identical, so the
router rewrite did not change any expert id.

Caveat that must travel with these numbers: the validated token/top5 graph still uses
the **one-key token-0 attention stub** (`attn_t0_q4`). The `--ctx 4096` timing graph
has real per-layer 4K KV caches and real `attn_fast`, but zero-filled KV, so it measures
**30.2 tok/s** without validating a 4K token. That is the honest state: 30+ at 4K is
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

The control is more expensive than its kernel bytes (0.9 ms of kernels, 226/170 GB/s)
because 24 of the 48 visits run 22 barriers of control bookkeeping. That is the next
target: fuse the four control directions (q/k/v/ffn) into four dispatches instead of
16-24. An earlier 0.9 ms control reading came from a mislabeled raw file and is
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
| Q (Q6_K) | 0.0474 | 0.0436 | 158.7 | 0.142 |
| K (Q8_0) | 0.0198 | 0.0146 | 126.9 | 0.059 |
| V (Q8_0) | 0.0180 | 0.0144 | 138.9 | 0.054 |
| R (Q8_0, 384 rows) | 0.0076 | 0.0057 | 123.7 | 0.023 |
| sink (BF16, 24 rows) | 0.0077 | 0.0006 | - | 0.023 |
| attn gate (Q8_0) | 0.0469 | 0.0431 | 160.2 | 0.141 |
| O (Q8_0, gated+post+residual) | 0.0576 | 0.0582 | 130.5 | 0.173 |
| input norm (1 WG) | 0.0050 | 0.0007 | - | 0.015 |
| q4 K build | 0.0016 | 0.0007 | - | 0.005 |
| rel bias | 0.0023 | 0.0007 | - | 0.007 |
| attention stub (1 key) | 0.0024 | 0.0007 | - | 0.007 |
| router GEMV | 0.0034 | 0.0012 | 344.8 | 0.010 |
| route top-8 (old) | **0.0949** | 0.0012 | - | 0.285 |
| route top-8 (parallel) | **0.0078** | 0.0008 | - | 0.023 |
| gate/up (IQ2_XS) | 0.1055 | 0.0974 | 116.3 | 0.317 |
| SiTU | 0.0016 | 0.0008 | - | 0.005 |
| down (NVFP4) | 0.1420 | 0.1396 | 84.1 | 0.426 |
| wsum+post+add (fused) | 0.0032 | 0.0007 | - | 0.010 |
| ctrl rms / down / gain / apply | 0.0040 / 0.0052 / 0.0035 / 0.0014 | - | 226 / 170 | 0.028 total |

Layer 18 (Q4_K q, Q5_K k, Q6_K O): Q 0.0567, K 0.0181, V 0.0180, gate 0.0383,
O 0.0474, gate/up 0.0738 (148.3 GB/s), down 0.1431 (83.4 GB/s).
Layer 0 (IQ1_S gate/up, Q2_0 down): Q 0.0378 (153.4), K 0.0182, gate/up 0.1090
(76.1), down 0.0686 (99.0).

The head is not in this table because it is one 201024-row dispatch, not a per-layer
pipe. Its marginal in-graph cost is the `--skip head` difference: **1.0-1.9 ms** for
246 MB, i.e. 130-250 GB/s. The old 28-row kernel was ~6 ms of the 32 ms graph.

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
6. **Preserved** the M13 dense fast path and the M12 expert fast paths; the dense
   kernels are unchanged.

Rejected:

- **Compute-only ("lite") barrier**: wrong results (copies are transfer ops) and
  slower (32.31 ms vs 31.48), so the full compute+transfer barrier stays.
- **NVFP4 packed codebook** (`nvfp4_gemv_dyn_fast2.comp`): same 84 GB/s as the
  `const int[16]` version, no win. The NVFP4 down kernel is not codebook-bound; it
  is limited by something else (likely occupancy / the 1152-float shared stage per
  workgroup, 1320 workgroups per visit).
- **Barrier removal outright** (`--no-barriers`): 20.45 ms, but races; kept only as
  a lower-bound tool.

## Real 4K attention: measured in-graph 30.2 tok/s

The validated 1-key graph uses `attn_t0_q4`, which is exact only for a one-key cache.
`--ctx 4096` replaces it with per-layer q4 KV caches (4 global x 2.62 MB, 20 SWA x
0.66 MB) and `attn_fast` + `attn_fast_combine`: **32.24 ms = 30.24 tok/s** and
32.53 ms = 29.81 tok/s on two runs. The caches are zero-filled, so the token (105407)
is not a quality result; the timing is real because the same kernels read the same
bytes from the same layout. The path does not model the per-token q4 append
(2 dispatches, ~0.15 ms/token).

Isolated kernel numbers (`attn4k-test --fast`, best of 5, CPU-verified, around
`queue_submit` + `wait_idle`):

| case | ms | unique KV | GB/s |
|---|---:|---:|---:|
| 4096 keys, global, chunk 512 | 0.248-0.297 | 5.00 MiB | 17.7-21.1 |
| 1024 keys, window 1024, chunk 128 | 0.169-0.186 | 1.25 MiB | 7.0-7.8 |

Those overstate the in-graph cost ~3x: submit/teardown dominates a 0.2 ms kernel.
Warm and back-to-back in one command buffer the 48 attention visits add **3.7 ms**
(~77 us/visit), not 9.6 ms.

Two attention optimizations were built, validated against the CPU reference, and
rejected on speed:

- **Precomputed per-(head,distance) bias table** (`rel_bias_table.comp` +
  `attn_fast_b.comp`): correct (max_abs 1.25e-8) but 0.671 ms vs 0.440 ms at 4096. The
  16-term lane-0 bias dot is L1-resident; the table lookup is a worse access pattern.
- **64-key K/V tiles in shared memory** (`attn_fast_smem.comp`): correct; 0.227-0.304
  vs 0.248-0.297, within noise. It is retained in `attn4k-test --smem`, not wired into
  the graph.

Remaining attention ideas, not built: one workgroup per (KV head, chunk) computing all
3 Q heads from one K/V load (cuts issued K/V 3x), and reusing the prefill tile kernel
at M=1. Neither is needed to clear 30 at 4K; they are where the next 2-3 ms live.


## Reproduce

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin graph48 --bin head-test
.\target\release\graph48.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --dump ..\results\raw\m14\fused2
.\target\release\graph48.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --skip moe      # ablation
.\target\release\graph48.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --bench-kernels --bench-layers 11 --bench-reps 200
.\target\release\attn4k-test.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --keys 4096 --fast
```

`--profile` is inert on this machine: the AMD Windows compute queue reports
`timestampValidBits = 0`, and a timestamp write + wait hangs. `gpu.rs` now detects
this and prints it instead of hanging; that is why the M12 `graph48 --profile` numbers
never appeared. All profile numbers here are isolated dispatches or ablations.

One GPU job at a time. All runs above were taken with no llama/prefill process
resident (checked against `GPU Adapter Memory\\Dedicated Usage` before each batch).
