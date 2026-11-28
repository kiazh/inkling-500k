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

Caveat that must travel with this number: **the graph's attention is still the
one-key token-0 stub** (`attn_t0_q4`, 24 workgroups, one key). It is not 4K-context
attention. See "Real 4K attention" below. 35.0 is the validated graph; it is not yet a
validated 4K decode.

## What was actually slow

The graph is a chain of ~1400 tiny dispatches with a full pipeline barrier between
dependent steps. Ablation on the final graph (one flag removes a category and its
barriers; the token is garbage in those runs, only the time is used):

| ablation | GPU ms | marginal cost | share |
|---|---:|---:|---:|
| none | 27.48 | - | - |
| skip moe | 14.86 | **12.6 ms** | 46% |
| skip dense | 20.79 | **6.7 ms** | 24% |
| skip attn | 24.88 | 2.6 ms | 9% |
| skip head | 25.56 | 1.9 ms | 7% |
| skip ctrl | 26.56 | 0.9 ms | 3% |
| `--no-barriers` (timing only, races) | 20.45 | 7.0 ms sync | 25% |

`results/raw/m14/abl-base2.txt`, `abl-nomoe.txt`, `abl-nodense.txt` and `abl-nobar.txt`
are the saved runs; the attention/control/head rows were re-run after the router fix
(no GPU window to re-save them yet; they are reproducible with `--skip attn|ctrl|head`).
The single largest per-kernel finding
was not bandwidth: the router's top-8 selection was **one thread doing 8 x 128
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

## Real 4K attention (the honest gap)

The graph uses `attn_t0_q4`, which is exact only for a 1-key cache. Measured with
`attn4k-test --fast` on an idle GPU (best of 5, CPU-verified):

| case | ms | unique KV | GB/s |
|---|---:|---:|---:|
| 4096 keys, global, chunk 512 | **0.266** | 5.00 MiB | 19.7 |
| 1024 keys, window 1024, chunk 512 | **0.186** | 1.25 MiB | 7.0 |

Per token the real 4K graph would add 8 x 0.266 + 40 x 0.186 = **9.57 ms**, i.e.
27.5 + 9.6 = 37.1 ms = **27.0 tok/s projected**, not measured in-graph. So 30+ is
not yet met for a real 4K context; it is met only for the validated stub graph.

Why the attention kernel is at 20 GB/s: it issues 3x redundant K/V reads (24 Q heads
over 8 KV heads, no sharing between the 3 heads of a KV head) and each workgroup
advances one key per cluster with a serial online-softmax chain. The next experiment
is `attn_fast3.comp`: one workgroup per (KV head, chunk) computing all 3 Q heads from
a single K/V load, 8 clusters of 16 lanes (8 keys in flight, 8 dims/lane). That cuts
issued bytes 3x and doubles key-level parallelism; it needs ~0.12 ms global and
~0.08 ms SWA to keep the full 4K graph at 30+.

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
