# Chunked prefill M2: layer chain, 24-layer types, SWA window edge

Status: measured on the idle RX 6700, 2026-11-28. This is a **prefill
prototype**, not an end-to-end 500K run. It chains real physical layers with
real GGUF weights and the attention-input depth mix. FFN/MoE, the output
mix/head, and the 48-visit loop are **not included**. 40/50 tok/s is not
claimed.

## TL;DR

- **Four layers (0-3) are wired and validated at 16 tokens**: SWA vs global
  norms, Q6_K/Q5_K/Q8_0 projections, static/dynamic conv, Q/R clip, V RMS,
  per-query R/sink, the `attn_res_query` depth mix, residual joins and
  block-start resets. Same-input GPU-vs-f64 worst stage is **6.3e-5**; the
  attention self-check against the GPU's own q4 cache is **1.4-2.9e-6** on
  every layer; the q4 quantizer is exact.
- **24 physical layers (pass-0 order) are type/depth-mix wired** at 16 tokens:
  Q4_K, Q5_K, Q6_K, Q8_0 and IQ3_XXS GEMMs; 3-query global depth mix; dynamic
  conv taps with the true `[lag][head]` order; block states x0/l5/l11/l17.
  Attention self-checks pass on all 24 layers. A few layers show 1-2 q4 byte
  flips versus the CPU's pre-cache vectors, which compounds to 1e-3..2e-1 in
  the downstream stage compare.
- **16K chunk timing:** 4 layers, 10,764 ms = **1,522 tok/s** with the correct-intent
  per-query SWA kernel; the fast batched SWA variant runs the same 4 layers in
  **1,565 ms = 10,469 tok/s**. Both fail the SWA window check at 16K, so
  neither is a correct 16K model run.
- **Checkpoint:** 4 real layer slots, **21.02 MB each = 84.09 MB**, written in
  625.7 ms (0.13 GB/s; first-touch), reloaded in 207.1 ms. Chunk 1 continues on
  the reloaded buffers at 10,961 ms (1,495 tok/s).
- **Exact blocker:** SWA attention at positions >=1024. `q0=0` and `q0=512`
  pass (max_abs 1.4e-6 / 7.2e-6, cos 1.0); the first failure is **q0=1024**:
  GPU vs f64 1024-window **max_abs 8.17, cos 0.7819**, while the same GPU output
  matches full-prefix attention at **cos 0.9995**. The window is therefore not
  restricting the key set at 16K. Both the shared-staged batched kernel and the
  direct per-query SWA kernel produce this, and a compile-time 1024 constant
  did not change it. This is the first failing edge; the largest correct chunk
  prefix is **512 queries**.

## 1. What was built

`rust-engine/src/bin/prefill-chain.rs` runs a chain of physical layers over a
16K token chunk, with per-layer KV/conv slots and append-only checkpoints.

Per layer:

```
input = x0                         (layer 0)
      = mix([x0, blocks..., prev], attn_res_query)   (layers 1+)
norm  = attn_norm                  (SWA, one)
      = q/k/v input norms, one per depth-mix query (global)
Q/K/V/R/sink/gate = prefill GEMM with the layer's real type
Q/R clip, K/V conv (static SWA, dynamic global), K clip, V RMS
q4_append_rows at keys q0..q0+16K
attention (SWA window 1024; global window 0, tau)
gate sigmoid, O GEMM, attn_post_conv
res = post                        (layer % 6 == 0, block start)
    = prev + post                 (otherwise)
prev = res; at layers 5/11/17 res is saved as block state
```

New/changed kernels:

| File | Role |
|---|---|
| `prefill_gemm.comp` | new Q5_K, Q4_K and IQ3_XXS variants (plus the existing Q8/Q6_K/F32) |
| `depth_mix_rows.comp` | batched 2-5 state depth mix, 1 or 3 queries, plane-major output |
| `attn_swa_batch.comp` | per-query SWA attention over the last 1024 keys (correctness fallback) |
| `rms_rows_w.comp` | input row offset separated from output row (global 3-query planes) |
| `conv_rows.comp` | dynamic taps in the true model order `dyn[head*4 + lag]` |
| `attn_prefill.comp` | global path; window/`qblk0` ABI, shared-R staging |

The global 3-query depth mix was the main wiring bug: `rms_rows_w` originally
used the same row offset for the input and output, so K/V norm planes wrote out
of bounds. Fixed; layers 5/11/17/23 now pass their projection stages.

## 2. Validation

`run14-full4.txt` (4 layers), `run13-24-small.txt` (24 layers). Each layer is
compared to f64 **using the GPU's own previous-layer output as its input**, so
the comparison isolates type/depth-mix wiring from chain drift. 16 tokens,
zero conv history.

| Layers | Result |
|---|---|
| 0-3 | all stages <=6.3e-5; attention self-check 1.4-2.9e-6; q4 quantizer exact |
| 0-23 | all 24 types/depth-mix paths run; attention self-check 1.9-4.8e-6 |
| blk 1,2 | 1 q4 byte flipped vs the CPU pre-cache vectors -> attention 8.1e-4 / 8.6e-4 |
| blk 14,16,21,22 | 1-2 q4 byte flips -> attention 1.8e-2..2.1e-1, all cos >0.9999 |

The q4 flips are the expected consequence of f32 GPU vs f64 CPU pre-cache
vectors crossing a rounding boundary; the attention kernel itself matches f64
over the **GPU** cache at 2e-6, and the quantizer matches q4 of the GPU vectors
exactly. Chain-level output differences after 24 layers are quantization
sensitivity, not a type or depth-mix error.

## 3. 16K chunk results

`run14-full4.txt`, 4 layers 0-3, real token ids 1000..17383:

| | |
|---|---:|
| chunk 0, 4 layers (per-query SWA) | **10,764.0 ms = 1,522 tok/s** |
| chunk 0, 4 layers (fast batched SWA, run7) | 1,565.0 ms = 10,469 tok/s |
| chunk 1 after reload (per-query SWA) | 10,961.6 ms = 1,495 tok/s |
| checkpoint one slot | 21.02 MB |
| 4 slots | 84.09 MB |
| 4-slot write | 625.7 ms (0.13 GB/s) |
| 4-slot reload | 207.1 ms |

The per-query SWA kernel reads the window per query (64x more KV traffic than
the batched kernel); it is the slow path. The fast batched kernel shares K/V
across 64 queries but has the same window failure.

### SWA window edge (exact numbers)

Layer 0, 16K cache, 8 queries at each position, GPU vs f64:

| q0 | max_abs | cos | |
|---:|---:|---:|---|
| 0 | 1.43e-6 | 1.000000000 | PASS |
| 512 | 7.15e-6 | 1.000000000 | PASS |
| **1024** | **8.170** | **0.781898** | FAIL |
| 8192 | 9.912 | 0.475498 | FAIL |
| 16376 | 11.09 | 0.468972 | FAIL |

At q0=1024 the same GPU output matches **full-prefix** attention at max_abs
0.625, cos 0.999538, and does not match the 1023/1024/1025/2048 windows. The
first 1024 queries are correct; the window stops restricting after that. This
blocks a correct 16K run for the 20 SWA layers (and therefore the 24-layer
chain), but the global path is correct: with window=0, layer 0 at q0=16376
matches f64 global attention at **6.9e-5, cos 1.0**.

## 4. 24-layer pass-0 status

All 24 physical layers load and run in order; the type matrix is wired:
Q8_0/Q6_K/Q5_K/Q4_K/IQ3_XXS dense, BF16 sink/conv, F32 clips/conv, 3-query
global depth mix, block states x0/l5/l11/l17. The 16-token validation reaches
layer 23 with attention self-checks at 2-5e-6.

No 16K 24-layer run was made: 20 of the 24 layers are SWA and hit the q0=1024
window edge above. The per-query fallback would also be ~7x slower, and the
batched path is not correct.

## 5. Not included / next edges

1. **SWA window at 16K** (first failing edge, numbers above). The global path is
   correct; the window key set is not being applied for positions >=1024.
2. **FFN/MoE** (IQ1_S/IQ2_XXS/XS/S gate-up, Q2_0/NVFP4 down, router top-8,
   SiTU, route sum). Not implemented in this chain.
3. **Output mix/head, sampling.**
4. **48-visit order** (prelude 0-5, core 6-17 passes 0/1/2, postlude 18-23):
   needs per-input loop control (`loop_*_ctrl_*`, msg_query) and 48 per-visit
   KV/conv slots. Cross-pass global sharing (11/17) is not wired.
5. The fast batched SWA kernel is retained for timing only; do not use it for a
   correctness run until the window edge is fixed.

## 6. Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine

C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O -DWG=256 -DQPT=4 shaders\attn_prefill.comp -o shaders\attn_prefill_64.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\attn_swa_batch.comp -o shaders\attn_swa_batch.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_Q5K=1  -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_q5k.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_Q4K=1  -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_q4k.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_IQ3XXS=1 -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_iq3xxs.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\depth_mix_rows.comp -o shaders\depth_mix_rows.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\rms_rows_w.comp -o shaders\rms_rows_w.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\conv_rows.comp -o shaders\conv_rows.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\q4_append_rows.comp -o shaders\q4_append_rows.spv

cargo build --release --bin prefill-chain
.\target\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layers 4 --small
.\target\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layers 4
.\target\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layers 24 --small
```

Raw: `results/raw/prefill-chain/run14-full4.txt` (final 4-layer),
`run13-24-small.txt` (24-layer types), `run7-full4.txt` (fast batched SWA),
`run10-swa-batch.txt` (SWA fallback), `run12-24-small.txt` (before the CPU mix
layout fix). Host: `src/bin/prefill-chain.rs`.
