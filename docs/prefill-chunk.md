# Chunked prefill: 16K tokens through one real global layer

Status: measured on the idle RX 6700, 2026-11-28. This is a **prefill
feasibility prototype**, not an end-to-end 500K run and not a decode claim.
Only one real global layer (`blk.5`) runs, and only its attention sublayer:
FFN/MoE, depth mix, loop control, the output head and sampling are not included.
40/50 tok/s is not claimed.

M2 continuation: `docs/prefill-chain.md` chains real layers 0-3 and the 24
pass-0 layers with the depth mix. The SWA 1024 window is fixed: 4 layers at
16K run at 10,393 tok/s, 24 pass-0 layers at 1,389 tok/s, with the layer-0
boundary at 7e-6..1.2e-5. The original "window ignored" reading was a bug in
the f64 reference (V was indexed by the filtered score position, not the key);
the fast path also needed a compact per-block window cache and a per-query
`dd>=1024` trim.

**2026-11-28 correction (dynamic conv order).** `conv_rows.comp` and the f64
reference now use the true model layout `dyn[head*4 + lag]` from
`inkling2.cpp` (the M9 fix), not the earlier lag-major order. `run15-full-dynfix.txt`
revalidates the M1 chain: attention 1.764e-5, post conv 1.068e-4, q4 KV 0
mismatches, 954.3 ms / 17,169 tok/s, checkpoint 84.09 MB in 114.6 ms, reload
210.2 ms. The earlier `layer-seq --cpu-only` cross-check (run13) used the old
lag-major taps and is superseded for `blk.5`'s dynamic conv; the other stages
still match at 1e-5.

## TL;DR

- A 16K-token chunk through real `blk.5` weights takes **954.0 ms = 17,173
  tok/s** for the attention sublayer. Attention is **728.4 ms** (1.649 TFLOP at
  **2.265 TFLOP/s** with the KV in the 96 MiB Infinity Cache); dense prep
  (norms, Q/K/V/R/gate/sink/dyn GEMMs, Q/R clip, K/V conv, q4 append, gate, O,
  post conv) is **225.6 ms**.
- Correctness: the first 16 tokens match an f64 CPU reference at **1.3-2.6e-6
  relative** on every stage, and the q4 KV cache is **byte-identical** (0 of
  163,840 bytes differ vs the CPU q4 quantizer). The CPU reference also matches
  the existing decode/CPU path (`layer-seq --layer 5 --n 8 --cpu-only`) to
  **1e-5 absolute on the 2,304-value output sum**.
- Checkpoint: **21.02 MB per slot** (16K K+V q4 in the engine layout plus conv
  history), **84.09 MB for 4 shared global slots**, written in **120.4 ms**
  (0.70 GB/s). Four slots reload in **208.3 ms**. Chunk 1 then runs **directly
  on the reloaded device buffers** at 2,256.1 ms (7,262 tok/s for the second
  16K chunk), and its first 8 queries match f64 attention over the full
  32K-key cache at **1.249e-4 max_abs (1.68e-5 rel)**.
- 500K projection at the **500K-prefix rate of this kernel** (1.77 TFLOP/s,
  measured today): 8 global attention layers = **115.7 min**. The full measured
  component sum is **133.6 min = 1.02x the 131-min budget**. At the original
  constant-R kernel rate (1.82 TFLOP/s) it is 112.5 + 17.9 = **130.4 min
  (0.995x)**. The per-query R/sink support needed for a real prompt costs
  ~2.5%, which is the difference between 130 and 134 min.
- Two concrete engineering edges:
  1. **TDR / submission length.** A single attention dispatch covering all 256
     query blocks at 32K keys is ~4.9 TFLOP and exceeded the Windows TDR limit:
     the first chunk-1 attempt returned **device lost** (`run2-full.txt`). Split
     into 64-block submissions (~0.5 s each) it completes. A 500K chunk must be
     tiled the same way (the production shape remains M=256 per dispatch).
  2. **Per-query R lookup.** Putting the dynamic per-query `rq` read inside the
     key loop cost **2.6x at 500K** (0.69 vs 1.82 TFLOP/s): lane 0 stalls the
     16-lane clustered reduction on an L1 miss every key. Staging the
     workgroup's 64 R rows in 4 KiB of shared memory restores **1.77 TFLOP/s**
     at 500K, identical correctness (`run7-orig-kernel.txt`,
     `run8-shared-r.txt`).

## 1. What was built

`rust-engine/src/bin/prefill-chunk.rs` runs one 16K-token chunk through `blk.5`
with real GGUF weights:

```
x (real token embed + tok_norm, CPU) [16K, 2304]
  -> attn_q/k/v_inp_norm RMS                      rms_rows_w.comp
  -> Q6_K Q 3072x2304, Q8_0 K/V 1024x2304,
     Q6_K R 384x2304, Q8_0 gate 3072x2304        prefill_gemm_{q6k,q8}.spv
  -> BF16 sink 24x2304 and BF16 dyn conv 32x2304  prefill_gemm_f32.spv
  -> Q clip [128,24], R clip [16,24]              head_norm_rows.comp
  -> K/V 4-tap conv with dyn taps + chunk history conv_rows.comp
  -> K clip, V RMS                                head_norm_rows.comp
  -> batched q4_0 KV append at keys q0..q0+16K    q4_append_rows.comp
  -> causal attention over keys 0..chunk_end      attn_prefill_64.spv
  -> gate sigmoid                                 sigmoid_mul.spv
  -> Q8_0 O 2304x3072                             prefill_gemm_q8.spv
  -> attn_post_conv with history                  conv_rows.comp
```

Tensor types are the real `blk.5` ones: Q Q6_K, K/V/O Q8_0, R Q6_K, gate Q8_0,
sink and the two conv projections BF16, clips/conv F32. The only CPU work in the
timed path is none; the token embedding lookup/dequant and `token_embd_norm` are
done on the CPU before the layer (0.11 s for 16K tokens, outside the layer
timer) because the engine has no GPU IQ4_XS gather yet.

Kernel additions:

| File | Role |
|---|---|
| `rms_rows_w.comp` | weighted row RMS, one workgroup per token |
| `head_norm_rows.comp` | batched clip/RMS, grid (token, head) |
| `conv_rows.comp` | batched 4-tap conv with chunk history + dyn taps |
| `q4_append_rows.comp` | batched engine-layout q4 KV append |
| `prefill_gemm.comp` | new `TYPE_F32` variant (sink, dyn projections) |
| `attn_prefill.comp` | per-query R/sink (runtime strides), shared-R staging, `qblk0` for split submissions |

Layouts are unchanged from `q4_append.comp` / `attn_prefill.comp`:
`[kv_head][max_keys][4 blocks][5 u32]`, 80 B per key. The attention kernel still
uses BQ=64, 16-lane clusters, and the same bias/sink/tau contract.

## 2. Validation

`run1-small.txt` / `run3-small.txt` / `run9-small.txt` / `run12-small-crosscheck.txt`.
16 real tokens (ids 1000-1015), zero conv history, GPU batched path vs an f64
CPU reference that mirrors `layer-seq`:

| Stage | n | max_abs | rel (vs peak) | cos |
|---|---:|---:|---:|---:|
| Q raw | 49,152 | 1.717e-5 | 1.315e-6 | 1.000000000 |
| K raw | 16,384 | 9.537e-6 | 1.448e-6 | 1.000000000 |
| V raw | 16,384 | 1.812e-5 | 2.026e-6 | 1.000000000 |
| R raw | 6,144 | 1.144e-5 | 1.238e-6 | 1.000000000 |
| sink | 384 | 1.431e-5 | 1.061e-6 | 1.000000000 |
| gate raw | 49,152 | 1.144e-5 | 1.208e-6 | 1.000000000 |
| Q clip | 49,152 | 2.384e-5 | 1.230e-6 | 1.000000000 |
| R clip | 6,144 | 1.621e-5 | 2.051e-6 | 1.000000000 |
| dyn K / dyn V | 512 / 512 | 8.583e-6 / 4.768e-6 | 1.359e-6 / 1.596e-6 | 1.000000000 |
| K conv | 16,384 | 1.621e-5 | 9.595e-7 | 1.000000000 |
| V RMS | 16,384 | 1.001e-5 | 1.067e-6 | 1.000000000 |
| **attention** | 49,152 | **2.474e-5** | **2.634e-6** | 1.000000000 |
| gated | 49,152 | 2.146e-5 | 2.436e-6 | 1.000000000 |
| O raw | 36,864 | 5.960e-6 | 2.481e-6 | 1.000000000 |
| post conv | 36,864 | **1.984e-4** | **2.471e-6** | 1.000000000 |
| **q4 K/V bytes** | 163,840 | **0 mismatches** | - | - |

The q4 check has two independent comparisons: GPU bytes vs q4 of the GPU
pre-cache vectors (quantizer), and GPU bytes vs the CPU pipeline's q4 bytes
(end-to-end); both are 0 differences.

Pre-fix external check: our CPU reference's post-conv output for t=0..7 matched
`layer-seq --layer 5 --n 8 --cpu-only` to ~1e-5 on the 2,304-value sum
(`run13-layer-seq-cpu.txt`), e.g. t=0 `2.035174767e2` vs `2.035174660e2`.
After the dynamic-conv order correction both sides use different tap orders for
`blk.5`; the corrected GPU/CPU pair is the reference now (`run15-full-dynfix.txt`).

## 3. 16K chunk timing

`run14-final.txt`, one submit for prep, four 64-block attention submits, one
submit for the output. Timestamps are GPU clock; the wall is the sum of the
submit waits.

| Stage | ms |
|---|---:|
| q/k/v input norms | 3.70 |
| projections (Q, K, V, R, sink, dyn K/V, gate) | 156.56 |
| Q/R clip + K/V conv | 6.72 |
| K clip + V RMS | 2.88 |
| q4 append | 0.86 |
| **attention** | **728.43** |
| gate sigmoid | 2.07 |
| O projection | 50.64 |
| post conv | 1.06 |
| **total** | **954.0** |

- 16K / 0.954 s = **17,173 tok/s** for one layer.
- 8 global layers (same 16K shape) = 7,632 ms = 2,147 tok/s.
- 24 physical layers (same prep) = 22,897 ms = 716 tok/s.
- Attention is 2.265 TFLOP/s here because the 16K KV (21 MB) is cache-resident.

This chunk-local rate is **not** a 500K rate: at 500K the KV working set is
2.56 GB with 4 shared slots and streams past the 96 MiB Infinity Cache. The
same kernel measured **1.77 TFLOP/s at 500K** after the shared-R change; use
that for the budget.

Shape diagnostic (M=256, 4 blocks, one dispatch, timing only):

| Prefix | per-query R/sink | constant R/sink |
|---:|---:|---:|
| 16K | 27.2 ms, 1.879 TFLOP/s | 27.2 ms, 1.879 TFLOP/s |
| 32K | 52.7 ms, 1.947 TFLOP/s | 52.9 ms, 1.942 TFLOP/s |

Per-query R/sink costs nothing at this shape; the 500K regression was the
dynamic global R address inside the key loop, which the shared-R staging fixes.

## 4. Checkpoint and reload

`run14-final.txt`. One slot is K+V compacted to `[kv][n_keys][80]` plus the
three K/V/O conv-history rows; 16K x 8 heads x 160 B = 20.97 MB + 48 KiB.

| Item | Measured |
|---|---:|
| one slot | 20.05 MiB (21.02 MB) |
| 4 shared global slots | 80.2 MiB (84.09 MB) |
| 4-slot write | 120.4 ms (0.70 GB/s) |
| checkpoint total (GPU->host + compact + 4 writes) | 238.3 ms |
| 4-slot reload (read + expand + upload) | 208.3 ms |
| slot 0 K round-trip | byte-identical |

Slots 1-3 in this prototype are byte-identical copies of the `blk.5` KV: there
is only one real layer. They exist to measure the 84 MB four-slot I/O; a real
4-global-layer run would write `blk.5/11/17/23` there. The checkpoint is
append-only: chunk 0 writes keys 0..16383; chunk 1 appends 16384..32767.

Chunk 1 continues on the **reloaded buffers**, not a copy back into the old
cache. After chunk 1 the KV slot is 40.0 MiB (32K keys); growth is exactly one
20.0 MiB chunk.

Boundary correctness: the first 8 queries of chunk 1 (positions 16384..16391)
are compared to f64 attention over the actual 32K-key q4 bytes downloaded after
the run: **max_abs 1.249e-4, rel 1.677e-5, cos 1.000000000**. This exercises
the reloaded chunk-0 keys, the appended chunk-1 keys, per-query R/sink, tau
above the 8192 floor, the relative-bias table, and the conv history.

## 5. 500K projection vs the 131-min budget

Attention FLOPs are exact causal pairs (4 x 24 heads x 128 dims per pair).
The 500K rate is the same kernel at M=256, q0=499744: **1.77 TFLOP/s** with
per-query R/sink (1.82 before the shared-R change). Matmul 15.3, SWA 2.3 and KV
0.3 are the budgets from `docs/prefill-gemm.md` / `docs/prefill-attn.md`.

| Component | 500K |
|---|---:|
| global attention, 8 layers at 1.77 TFLOP/s | **115.7 min** |
| global-layer QKV/O/gate prep | 0.9 min (inside the matmul line) |
| dense+expert matmul | 15.3 min |
| SWA attention (estimate) | 2.3 min |
| KV build | 0.3 min |
| **sum** | **133.6 min = 1.02x 131** |

At the original 1.82 TFLOP/s rate the attention line is 112.5 min and the sum
is **130.4 min = 0.995x**. The 131-min gate is therefore at the edge, not
comfortably inside: the per-query R/sink support required by a real prompt
costs ~2.5% and moves 130.4 to 133.6.

The cache-resident 16K rate (2.265 TFLOP/s) would project 90.4 min, but that is
**not valid at 500K**; it is recorded only as a lower bound.

## 6. What this does not measure

- FFN/MoE, router, expert streaming, SiTU, down projections.
- Attention-input depth mix for layers 1+, output depth mix, loop control, the
  48-visit order (prelude / 3 core passes / postlude).
- The 24-layer chain: only `blk.5` weights are loaded. The kernels are
  layer-agnostic but the host bin reads the `blk.5` tensor set only.
- GPU IQ4_XS token-embedding gather; embeddings are dequantized on the CPU
  before the layer timer (0.11 s per 16K chunk).
- End-to-end prefill, logits/head/sampling, any 500K run.

Milestone 2 (4-layer chain) was not attempted in the remaining budget. The
exact next edge is host work, not a kernel: load each layer's tensor types
(`blk.4/5` etc.), apply the attention input depth mix before the norms, and
carry 48 per-visit KV/conv slots in the true pass order. The chunk/attention/KV
machinery here is already layer-indexed by `q0` and `max_keys`.

## 7. Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine

C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O -DWG=256 -DQPT=4 shaders\attn_prefill.comp -o shaders\attn_prefill_64.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O -DWG=256 -DQPT=8 shaders\attn_prefill.comp -o shaders\attn_prefill_128.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O -DWG=512 -DQPT=4 shaders\attn_prefill.comp -o shaders\attn_prefill_128w.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_Q8=1   -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_q8.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_Q6K=1  -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_q6k.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_F32=1  -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_f32.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\rms_rows_w.comp -o shaders\rms_rows_w.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\head_norm_rows.comp -o shaders\head_norm_rows.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\conv_rows.comp -o shaders\conv_rows.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\q4_append_rows.comp -o shaders\q4_append_rows.spv

cargo build --release --bin prefill-chunk
.\target\release\prefill-chunk.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --small
.\target\release\prefill-chunk.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
```

Raw: `results/raw/prefill-chunk/run14-final.txt` (full), `run12-small-crosscheck.txt`
(validation + CPU cross-check), `run13-layer-seq-cpu.txt` (existing path),
`run2-full.txt` (the TDR device-lost), `run7-orig-kernel.txt` and
`run8-shared-r.txt` (500K calibration before/after shared-R).

Kernel: `shaders/attn_prefill.comp`, `prefill_gemm.comp`, `rms_rows_w.comp`,
`head_norm_rows.comp`, `conv_rows.comp`, `q4_append_rows.comp`.
Host: `src/bin/prefill-chunk.rs` (`prefill-attn.rs` push layout updated for the
per-query strides).
