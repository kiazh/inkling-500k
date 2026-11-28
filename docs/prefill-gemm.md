# Prefill GEMM: weight-tile reuse across tokens

Status: measured on the idle RX 6700, 2026-11-28. This is a prefill feasibility
measurement of the **weight matmul only**, not an end-to-end 500K result and not a
decode claim. 40/50 tok/s is not claimed.

## TL;DR

- A tiled GEMM that dequantizes one weight tile into shared memory and reuses it
  across a 64-token tile reaches **4.1-4.9 TFLOP/s** on the RX 6700 (FP32 peak is
  ~10.6 TFLOP/s). At M=256 it beats the existing GEMV run M times by **9.3x**
  (Q8_0), **27.2x** (Q6_K), **7.0x** (q4_0-class) and **8.1x** (IQ1_S).
- Correctness matches the engine GEMV and an f64 CPU reference to **1.5-3.3e-6
  relative** at M=1, 8, 16 (all rows) and at every M up to 256 (all outputs).
- The projected full-model weight matmul is **1.80-1.88 ms/token** (48 visits,
  dense + 8 experts). That is **15.0-15.6 min for 500K tokens**, 115-120x inside
  the 1,800-minute budget. With a 12.5 PFLOP attention estimate at 4.5/2/1/0.5
  TFLOP/s the total is 63/121/225/434 min; all cases fit.
- **The weight matmul is not the 500K wall.** The observed ub128 prefill is
  138.3 ms/token; the measured matmul is **1.3-1.4% of that**. The remaining
  ~136 ms/token is attention, KV, routing, launch and host overhead. A faster
  GEMM cannot close the 30-37 h prefill by itself.
- Required GEMM speedup for the budget: **none**. The end-to-end gap (ub64 ~37 h
  = 2,220 min, 1.23x over; ub128 tail 1,943 min, 1.08x over) has to be recovered
  outside the weight matmul.

## What was built

`shaders/prefill_gemm.comp`, one SPIR-V variant per weight type:

| Variant | Type | Weight block | Bytes/block |
|---|---|---|---:|
| `prefill_gemm_q4.spv` | q4_0-class requant | 32 values, `[d][pad][qs:16]` | 20 |
| `prefill_gemm_q8.spv` | Q8_0 | 32 values, `[d][pad][qs:32]` | 36 |
| `prefill_gemm_q6k.spv` | Q6_K | 256 values, `[ql:128][qh:64][sc:16][d]` | 212 |
| `prefill_gemm_iq1s.spv` | IQ1_S | 256 values, `[d][pad][qs:32][qh:16]` | 52 |

Workgroup shape: **128 rows x 64 tokens**, 256 threads.

1. Two threads dequantize 16 values of each row into `ws[128][33]` (16.9 KiB).
2. The 64 x 32 input values for the current 32-wide k-group are staged into
   `xs[64][33]` (8.4 KiB).
3. One barrier, then each thread computes a 4-row x 8-token micro-tile
   (32 f32 accumulators) from shared memory. Weight global traffic is one
   dequantized weight tile per 64 tokens, not per token.
4. One barrier, next k-group. The 256-value types process 8 groups per block.

The 33-float strides remove LDS bank conflicts (row stride 32 would put every
row on the same bank). q4/q8/Q6_K are the dense path; IQ1_S is the expert
gate/up path. The q4_0 tensor is a **requantization of the real Q8_0
`blk.0.attn_output`** because this GGUF has no q4_0 weight tensor; Q8_0, Q6_K and
IQ1_S are the real GGUF bytes.

Source data:

| Path | Tensor | Type | Shape |
|---|---|---|---|
| dense q8 | `blk.0.attn_output.weight` | Q8_0 | 2304 rows x 3072 K |
| dense q6 | `blk.18.attn_output.weight` | Q6_K | 2304 rows x 3072 K |
| dense q4 | requant of `blk.0.attn_output` | q4_0-class | 2304 rows x 3072 K |
| expert | `blk.0.ffn_gate_up_exps.weight`, expert 0 | IQ1_S | 2304 rows x 2304 K |

## Correctness

- CPU f64 reference: dequantize each stored row, dot with the same f32 input, all
  rows, M = 1/8/16.
- GPU reference: the existing engine GEMV kernel (`q4_gemv`, `q8_0_gemv`,
  `q6_k_gemv`, `iq1s_gemv`), run once per token, compared to the full MxN GEMM
  output at every M up to 256.

| Type | CPU rel (worst of M=1/8/16) | GPU-vs-GEMV rel (M<=256) | cos |
|---|---:|---:|---:|
| Q8_0 | 1.78e-6 | 2.28e-6 | 1.000000000 |
| Q6_K | 2.35e-6 | 3.29e-6 | 1.000000000 |
| q4_0 | 2.22e-6 | 2.53e-6 | 1.000000000 |
| IQ1_S | 2.06e-6 | 2.06e-6 | 1.000000000 |

Absolute errors: dense 7.9e-6 to 1.3e-5; IQ1_S 0.25 (raw rows are O(1e5) because
the stored values are pre-divided by the per-expert scale). Relative to peak the
same 1e-6 class. No row/token indexing errors were found.

## M sweep (representative run; two full runs agree within 1%)

`M` tokens per weight tile, one GEMM dispatch vs the GEMV kernel dispatched once
per token with storage barriers. `w GB/s` is weight payload / time; `w-traffic`
counts the number of 64-token tiles (`ceil(M/64)`).

### Q8_0, 2304 x 3072, real `blk.0.attn_output`

| M | GEMM ms | tok/s | w GB/s | w-traffic GB/s | TFLOP/s | GEMV ms | GEMV GB/s | speedup | rel vs GEMV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.461 | 2,168 | 17.26 | 17.26 | 0.031 | 0.085 | 94.2 | 0.18x | 1.61e-6 |
| 8 | 0.469 | 17,069 | 16.99 | 16.99 | 0.242 | 0.279 | 228.0 | 0.60x | 1.73e-6 |
| 16 | 0.476 | 33,634 | 16.74 | 16.74 | 0.476 | 0.526 | 242.0 | 1.11x | 1.78e-6 |
| 32 | 0.501 | 63,879 | 15.90 | 15.90 | 0.904 | 0.988 | 258.0 | 1.97x | 1.99e-6 |
| 64 | 0.573 | 111,666 | 13.89 | 13.89 | 1.581 | 1.910 | 266.8 | 3.33x | 2.17e-6 |
| 128 | 0.590 | 216,992 | 13.50 | 27.00 | 3.072 | 3.748 | 271.9 | 6.35x | 2.08e-6 |
| **256** | **0.800** | **320,107** | **9.96** | **39.83** | **4.531** | **7.435** | **274.2** | **9.30x** | **2.28e-6** |

### Q6_K, 2304 x 3072, real `blk.18.attn_output`

| M | GEMM ms | tok/s | w GB/s | w-traffic GB/s | TFLOP/s | GEMV ms | GEMV GB/s | speedup | rel vs GEMV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.480 | 2,082 | 12.20 | 12.20 | 0.029 | 0.158 | 37.1 | 0.33x | 1.70e-6 |
| 8 | 0.487 | 16,412 | 12.02 | 12.02 | 0.232 | 0.790 | 59.4 | 1.62x | 1.87e-6 |
| 16 | 0.496 | 32,265 | 11.82 | 11.82 | 0.457 | 1.521 | 61.7 | 3.07x | 2.09e-6 |
| 32 | 0.528 | 60,652 | 11.11 | 11.11 | 0.859 | 3.019 | 62.1 | 5.72x | 2.57e-6 |
| 64 | 0.600 | 106,613 | 9.76 | 9.76 | 1.509 | 5.969 | 62.9 | 9.94x | 3.29e-6 |
| 128 | 0.612 | 209,028 | 9.57 | 19.14 | 2.959 | 11.874 | 63.2 | 19.39x | 3.29e-6 |
| **256** | **0.880** | **290,766** | **6.66** | **26.63** | **4.116** | **23.995** | **62.5** | **27.25x** | **3.29e-6** |

### q4_0-class requant, 2304 x 3072

| M | GEMM ms | tok/s | w GB/s | w-traffic GB/s | TFLOP/s | GEMV ms | GEMV GB/s | speedup | rel vs GEMV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.451 | 2,218 | 9.81 | 9.81 | 0.031 | 0.072 | 61.1 | 0.16x | 1.51e-6 |
| 8 | 0.452 | 17,690 | 9.78 | 9.78 | 0.250 | 0.217 | 163.1 | 0.48x | 1.73e-6 |
| 16 | 0.460 | 34,766 | 9.61 | 9.61 | 0.492 | 0.400 | 177.0 | 0.87x | 2.14e-6 |
| 32 | 0.492 | 65,076 | 9.00 | 9.00 | 0.921 | 0.732 | 193.5 | 1.49x | 2.03e-6 |
| 64 | 0.559 | 114,487 | 7.91 | 7.91 | 1.621 | 1.376 | 205.8 | 2.46x | 2.01e-6 |
| 128 | 0.572 | 223,753 | 7.73 | 15.47 | 3.167 | 2.696 | 210.1 | 4.71x | 2.61e-6 |
| **256** | **0.767** | **333,659** | **5.77** | **23.06** | **4.723** | **5.347** | **211.8** | **6.97x** | **2.53e-6** |

### IQ1_S, 2304 x 2304, real expert 0 gate/up

| M | GEMM ms | tok/s | w GB/s | w-traffic GB/s | TFLOP/s | GEMV ms | GEMV GB/s | speedup | rel vs GEMV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.285 | 3,505 | 3.78 | 3.78 | 0.037 | 0.066 | 16.2 | 0.23x | 2.06e-6 |
| 8 | 0.290 | 27,623 | 3.72 | 3.72 | 0.293 | 0.206 | 41.8 | 0.71x | 1.92e-6 |
| 16 | 0.301 | 53,139 | 3.58 | 3.58 | 0.564 | 0.329 | 52.4 | 1.09x | 1.68e-6 |
| 32 | 0.325 | 98,501 | 3.32 | 3.32 | 1.046 | 0.612 | 56.3 | 1.89x | 1.68e-6 |
| 64 | 0.385 | 166,214 | 2.80 | 2.80 | 1.765 | 1.171 | 58.9 | 3.04x | 2.10e-6 |
| 128 | 0.397 | 322,202 | 2.71 | 5.43 | 3.421 | 2.279 | 60.6 | 5.74x | 1.97e-6 |
| **256** | **0.552** | **463,376** | **1.95** | **7.81** | **4.920** | **4.479** | **61.6** | **8.11x** | **1.97e-6** |

Observations:

- The GEMM is compute-bound, not bandwidth-bound. At M=256 the q8 payload rate is
  only 10 GB/s while the GEMV baseline needs 273 GB/s. The same weight tile is
  reused 64 times per workgroup (4 token tiles at M=256).
- M=1..16 is mostly GEMV territory: the 64-token tile is mostly padding, so
  q8/q4/IQ1 lose (0.2-0.9x) until M=16-32. Q6_K is already 1.6x at M=8 because
  its GEMV only reaches 62 GB/s. A prefill engine should keep GEMV for M < 16.
- M=64 is 2.4-9.9x faster; M=256 is 7-27x. The speedup spread is dominated by
  the existing GEMV efficiency, not the GEMM: q8 GEMV is 274 GB/s, q6_K GEMV is
  62.5 GB/s, IQ1_S GEMV is 61.6 GB/s.
- M=128 has half the workgroups of M=256 (36 vs 72 for N=2304), so it runs at
  3.0-3.4 TFLOP/s vs 4.1-4.9 at M=256. The M=256 number is the steady state.
- The q4 result is a bound, not a real GGUF type: no q4_0 weight tensor exists in
  this model. It shows the 4-bit block cost, not a model weight type.

## Full-model projection

MAC accounting per physical-layer visit (one of the 48 visits):

| Component | MACs |
|---|---:|
| Q 3072x2304, K/V 1024x2304, O 2304x3072, gate 3072x2304, rel 384x2304, router 128x2304 | 27,131,904 |
| 8 experts gate/up 8 x 2304x2304 | 42,467,328 |
| 8 experts down 8 x 2304x1152 | 21,233,664 |
| **visit** | **90,832,896** |
| **48 visits / token** | **4.36 G MAC = 8.72 GFLOP** |

Scaling units: dense = 27.132M / 7.078M = **3.833** GEMM units; expert =
63.701M / 5.308M = **12.00** units. At M=256, the mean dense unit is 3.28 us/token
and the expert unit is 2.16 us/token (IQ1_S). Expert projection assumes
**4096-token chunks**, so each of the 128 experts sees ~256 tokens; dense weights
are also assumed to run in >=256-token tiles. Down experts are assumed to run at
the measured IQ1_S rate per MAC (Q2_0/NVFP4 GEMM not measured).

| Case | ms/token | 4K | 32K | 500K | 500K vs 1,800 min |
|---|---:|---:|---:|---:|---:|
| Q8_0 dense | 1.818 | 7.4 s | 59.6 s | **908.9 s = 15.1 min** | FITS, 118.8x margin |
| Q6_K dense | 1.876 | 7.7 s | 61.5 s | **937.9 s = 15.6 min** | FITS, 115.1x margin |
| q4_0 dense | 1.795 | 7.4 s | 58.8 s | **897.3 s = 15.0 min** | FITS, 120.4x margin |
| Q8_0+Q6_K mean | 1.847 | 7.6 s | 60.5 s | **923.4 s = 15.4 min** | FITS, 117.0x margin |

The weight matmul is context-independent: the same 15-16 min applies at 4K, 32K
and 500K because the weights are read once per 64-token tile, not per token.

### Sensitivity

| Extra | 500K total | Fits 1,800 min? |
|---|---:|---|
| base weight matmul | 15.4 min | yes, 117x |
| + loop control (+5% matmul) | 16.2 min | yes |
| + down experts 2x slower | 19.6 min | yes |
| + attention 12.5 PFLOP at 4.5 TFLOP/s | 62.6 min | yes, 29x |
| + attention at 2.0 TFLOP/s | 120.7 min | yes, 15x |
| + attention at 1.0 TFLOP/s | 225.2 min | yes, 8x |
| + attention at 0.5 TFLOP/s | 434.2 min | yes, 4.1x |

Attention FLOP estimate: 8 global visits x 24 heads x 128 dim x 4 FLOP/key-pair x
500K^2/2 = 12.3 PFLOP, plus 0.25 PFLOP for 40 SWA visits at window 1024. This is
an estimate, not a kernel. KV write is 4.608 GB / 255 GB/s = 0.02 s total. Even a
0.5 TFLOP/s prefill attention kernel leaves 4x budget margin.

## The 500K verdict

**On the weight matmul, 500K prefill fits the 1,800-minute budget with
115-120x margin; no GEMM speedup is required.** The measured matmul is
1.80-1.88 ms/token, versus 138.3 ms/token observed in the ub128 run. That is
**1.3-1.4%** of the observed per-token time.

So the current 500K wall is **not** weight-matmul throughput. The remaining
~136 ms/token is outside this kernel: prefill attention, KV build/writes, expert
routing/dispatch, graph/launch overhead, and host synchronization. The current
end-to-end projections confirm the gap:

| Path | 500K projection | Budget |
|---|---:|---|
| ub128 cumulative, 7.24 tok/s | 1,152.5 min | FITS (1.56x) |
| ub128 tail, 4.29 tok/s | 1,942.5 min | 1.08x over |
| ub64 projection, ~37 h | 2,220.0 min | 1.23x over |

If the next end-to-end attempt must fit 1,800 min, the required **end-to-end**
speedup from the ub64 projection is **1.23x** (from the ub128 tail 1.08x). The
weight GEMM already has 100x+ margin, so that speedup cannot come from making this
kernel faster; it has to come from the ~136 ms/token that this measurement does
not cover.

## What this does not measure

- Batched prefill attention (the 12.5 PFLOP estimate above is arithmetic only).
- Q2_0 and NVFP4 expert down GEMM (the projection assumes IQ1_S per-MAC rate).
- Router top-k, depth mix, loop control, norms, KV build, softcap, sampling.
- Full 48-visit graph, expert streaming from host, launch overhead.
- Any end-to-end 500K run. No 40/50 tok/s claim.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine

C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_Q4=1   -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_q4.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_Q8=1   -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_q8.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_Q6K=1  -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_q6k.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -DTYPE_IQ1S=1 -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_iq1s.spv

cargo build --release --bin prefill-gemm
.\target\release\prefill-gemm.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
```

Raw: `results/raw/prefill-gemm/run1.txt`, `run2.txt`. The two runs agree within 1%
on every headline time; at M=256 the ranges are q8 0.797-0.800 ms, q6_K
0.879-0.882, q4_0 0.766-0.768, IQ1_S 0.551-0.554.

Kernel: `shaders/prefill_gemm.comp`; host: `src/bin/prefill-gemm.rs`.
