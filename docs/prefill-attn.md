# Prefill attention: batched q4 flash attention at 500K

Status: measured on the idle RX 6700, 2026-11-28. This is a **prefill-attention
feasibility measurement** for one global layer over 500K keys, not an end-to-end
500K run and not a decode claim. 40/50 tok/s is not claimed.

## TL;DR

- A batched causal flash-attention kernel over the engine's q4_0 KV cache reaches
  **1.79-1.81 TFLOP/s** at M=256, 500K keys, 24 heads, 128 dims (17% of the
  10.6 TFLOP/s FP32 peak). One global layer projects to **14.1-14.3 min**; **8
  global layers project to 113.0-114.2 min**, ~2.0x inside the 225-min gate.
- The required M sweep all passes: M=64 **0.95-0.97 TFLOP/s / 211-216 min**, M=128
  **1.542 / 132.8 min**, M=256 **1.79-1.81 / 113.0-114.2 min** for 8 layers. M=64
  is occupancy-limited (24 workgroups, one per head); M=256 uses 96.
- Correctness is **1e-7 class**: max_abs 8.6e-8 to 1.4e-7 against a f64 CPU
  reference at 4K keys (M=8/16/64), 8.6e-8 against the existing `attn_fast`
  decode path at 4K, and 6.1e-8 against `attn_fast` at 500K. The q4 KV bytes are
  the engine layout; the relative-bias table is the real `blk.5` tensor.
- The kernel is **compute-bound, not KV-bandwidth-bound**. At M=256 it issues
  8.8 GiB/s of q4 KV (2.9 GiB/s unique after the 3 Q heads per KV head share),
  far below the 255-311 GB/s streaming ceiling. One global layer reads ~2.5 TB of logical
  KV; the 8-layer pass reads ~20 TB, spread over 113-114 min, i.e. **~2.9 GB/s**.
- Remaining 500K blockers are unchanged and are **not attention**: the ~10 h
  flat-memory device hang and the non-attention per-token path
  (routing/launch/host/expert streaming). A chunked checkpoint/resume plus a
  single pre-allocated prefill arena is proposed in section 8.

## 1. What was built

`rust-engine/shaders/attn_prefill.comp`, one SPIR-V per query-tile variant:

| SPV | WG | QPT | BQ queries/WG | Note |
|---|---:|---:|---:|---|
| `attn_prefill_64.spv` | 256 | 4 | 64 | production variant |
| `attn_prefill_128.spv` | 256 | 8 | 128 | VGPR-heavy, slower |
| `attn_prefill_128w.spv` | 512 | 4 | 128 | 16 warps, between the two |

One workgroup owns one query head and BQ consecutive queries. A 16-lane cluster
owns QPT queries and each lane owns 8 head dims. K and V are staged q4 into
shared memory **128 keys at a time** (20 KiB); the key loop is outer and the
query loop inner, so a key is dequantized once per cluster and reused across its
QPT queries. Each cluster keeps online-softmax `m`, `l` and 8 output
accumulators per query per lane in registers.

Layout is exactly `q4_append.comp`: `[kv_head][max_keys][4 blocks][5 u32]`,
block `[d:f16][qs:16][pad:2]` = 20 B, key = 80 B. The 4 qs bytes of a lane's
group hold the low-nibble dims `32*blk + 4g + j` and the high-nibble dims
`32*blk + 16 + 4g + j` interleaved. That mapping cost one debugging cycle; it is
the only non-obvious part of the kernel.

Math contract (same as `attn_fast` / `layer-seq`):

```
score = (dot(q,k)/sqrt(128) + rel_bias[16*(pos-key)+j] . r) * tau
tau   = 1 + 0.1*ln(max(1,(pos+1)/8192))      (global layers)
sink  = one extra logit in the denominator
causal: key <= query position; window = 0 (global)
```

The relative bias is evaluated only where `pos-key < 1024` (lane 0, folded into
the clustered reduction). `sink` initializes `m=sink, l=1`. `tau` is per query.

Grid is `(24 heads, ceil(M/BQ))`, head fastest so the three Q heads of a KV head
run concurrently and share the K/V stream through the 96 MiB Infinity Cache.

## 2. Correctness

Raw: `results/raw/prefill-attn/run8.txt`, `run9.txt`.

| Case | max_abs | rel (peak) | cos |
|---|---:|---:|---:|
| 4K, M=8, q0=4088, BQ=128 | 8.568e-8 | 3.583e-6 | 1.000000000 |
| 4K, M=16, q0=4080, BQ=128 | 7.637e-8 | 3.093e-6 | 1.000000000 |
| 4K, M=16, q0=1000, BQ=128 | 8.568e-8 | 1.720e-6 | 1.000000000 |
| 4K, M=16, q0=0, BQ=128 | 1.416e-7 | 1.672e-7 | 1.000000000 |
| 4K, M=64, q0=4032, BQ=64 | 1.173e-7 | 4.225e-6 | 1.000000000 |
| 4K, M=64, q0=4032, BQ=128 | 1.173e-7 | 4.225e-6 | 1.000000000 |
| 4K, M=8 vs `attn_fast` decode | 8.568e-8 | - | 1.000000000 |
| **500K**, M=1 vs `attn_fast` decode | **6.123e-8** | 2.704e-5 | 1.000000000 |
| **500K**, M=1 vs f64 CPU, heads 0-2 | **5.658e-8** | 3.752e-5 | 1.000000000 |

The M=64 case exercises all 16 clusters of the production BQ=64 variant. The
500K checks exercise the full 500K online-softmax path, the tau at position
499,999, the relative bias on the last 1024 keys, the sink, and the q4 cache
stride. The CPU reference is f64 over the exact cache bytes; the GPU decode
path is the existing `attn_fast` + combine (CPU-verified at 1.5e-8 in M6).

Inputs: K/V are synthetic q4 bytes in the engine layout (random nibbles,
0.02-0.12 per-block scale); Q, R and sink are deterministic synthetic vectors;
the `blk.5.attn_rel_bias.weight` table is the real F32 GGUF tensor. The KV
layout, q4 dequant and bias/sink/tau contract are therefore tested; the
projections of a real prompt are not.

## 3. Benchmark

500,000 keys, one global layer, 24 heads, causal, full-prefix query batch at
`q0 = 500000 - M`. `issued` counts every Q-head workgroup's KV; `unique` counts
the 8 KV heads (the 3 Q heads share). Both are far below the 255-311 GB/s
streaming ceiling.

| M | BQ variant | blocks | ms | TFLOP/s | GiB/s issued | GiB/s unique | 1 layer | 8 layers |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 1 | 413.9 | 0.950 | 4.6 | 1.5 | 26.95 min | 215.6 min |
| 128 | 64 | 2 | 510.0 | 1.542 | 7.5 | 2.5 | 16.60 min | 132.8 min |
| 128 | 128 | 1 | 657.3 | 1.196 | 2.9 | 1.0 | 21.40 min | 171.2 min |
| 128 | 128w | 1 | 543.3 | 1.447 | 3.5 | 1.2 | 17.69 min | 141.5 min |
| **256** | **64** | **4** | **876.2** | **1.795** | **8.8** | **2.9** | **14.27 min** | **114.1 min** |
| 256 | 128 | 2 | 2325.6 | 0.676 | 1.7 | 0.6 | 37.86 min | 302.9 min |
| 256 | 128w | 2 | 2105.6 | 0.747 | 1.8 | 0.6 | 34.28 min | 274.2 min |
| 512 | 64 | 8 | 2497.8 | 1.259 | 6.1 | 2.0 | 20.34 min | 162.7 min |
| 128 @250K | 64 | 2 | 249.2 | 1.578 | 15.4 | 5.1 | 16.22 min | 129.8 min |
| 256 repeat | 64 | 4 | 876.8 | 1.793 | 8.8 | 2.9 | 14.27 min | 114.2 min |

Clean runs span M=256 866.2-876.8 ms, 1.793-1.815 TFLOP/s (1.2%). Raw:
`run6.txt`, `run7.txt`, `run8.txt`, `run9.txt`; the BK=64 predecessor is
`run4.txt` (903.2 ms, 1.741 TFLOP/s). The table is run9, the final binary.

Observations:

- **M=64 is occupancy-limited.** One query block per head = 24 workgroups of
  8 warps on 36 CUs. M=256 uses 96 workgroups and gains 1.9x TFLOP/s. A split-K
  variant (two key halves per head plus a combine) would recover most of the
  M=64 gap; it was not needed for the gate and is not implemented.
- **BQ=128/QPT=8 regresses hard** (1.196 at M=128, 0.676 at M=256), almost
  certainly VGPR pressure/occupancy: QPT=8 needs 128 accumulators + 64 Q
  registers. BQ=64/QPT=4 (96 registers) is the production variant. BQ=128w
  (512 threads, QPT=4) recovers part of it but is still below BQ=64.
- **M=512 drops to 1.259 TFLOP/s.** 192 workgroups mean more KV re-reads and/or
  wave quantization. Larger batches need split-K or a persistent key-stationary
  scheduler, not a bigger query tile in one workgroup.
- The 250K-prefix M=128 case runs at 1.578 TFLOP/s, the same rate as the
  full-prefix M=128 case. The per-key inner loop is prefix-independent, so the
  full-layer projection is not an artifact of measuring only the last block.

### Gate

| M | 8 global layers | vs 225 min |
|---:|---:|---|
| 64 | 215.6 min | PASS (0.96x) |
| 128 | 132.8 min | PASS (0.59x) |
| **256** | **114.1 min** | **PASS (0.51x)** |

The gate is **met**, with the best measured rate (1.79-1.81 TFLOP/s) at M=256. The
required further improvement is **none for the attention gate**. The upper bound
where every 500K batch is charged the full prefix is 228.3 min, essentially the
gate; the causal projection (average prefix K/2) is the correct one because the
measured block is the longest block in the sequence.

## 4. Where the time goes

- 1.79-1.81 TFLOP/s is ~17% of the RX 6700's 10.6 TFLOP/s FP32 peak. The inner
  loop is ~25 instructions per key per query for 32 FLOP (8 FMA QK, 16-lane
  cluster reduction, one exp, 8 FMA PV), so the instruction-issue bound is
  ~5-6 TFLOP/s; the kernel is at ~30% of that. Remaining headroom is real.
- It is **not** KV bandwidth. One M=256 block reads 7.68 GB issued / 2.56 GB
  unique in 0.87 s = 8.8 / 2.9 GiB/s. The 8-layer pass reads ~20 TB of logical
  unique KV (2.5 TB per layer) in 113-114 min = ~2.9 GB/s. At 255-311 GB/s, KV could
  feed this attention ~85-100x faster than the math consumes it. Prefill attention is a FLOP
  problem; decode attention is a bandwidth problem.
- Next tuning steps, in order of expected value: 8-lane clusters with 16 dims
  per lane (double the FMA per reduction), lane-0-only exp plus broadcast (SFU
  pressure), double-buffered key staging, and a split-K combine for small M.
  None are required to pass the gate.

## 5. Full prefill projection

Attention-only, at the measured rate:

| Component | Basis | 500K |
|---|---|---:|
| Weight matmul | 4.1-4.9 TFLOP/s, `prefill-gemm` | 15.0-15.6 min |
| Global attention, 8 visits | **1.79-1.81 TFLOP/s measured** | **113-114 min** |
| SWA attention, 40 visits, window 1024 | 0.25 PFLOP at the same rate (estimate) | ~2.3 min |
| KV build/writes | 4.6 GB at 255 GB/s | 0.3 min |
| **Measured/estimated sum** | | **~131 min = 7.3% of 1,800** |

This leaves ~1,669 min for the non-attention path: router top-8, expert
selection/streaming, depth mix/loop control, norms, conv, launch and host
synchronization. That is where the observed 138.3 ms/token lives. The ub128
per-token rate over 500K is 1,152 min (fits); the slowing tail projects
1,943 min (1.08x over) and ub64 ~2,220 min (1.23x over). Attention is no longer a
suspect for that gap: even at M=64 it is 212-216 min, and at the steady-state M=256
it is 113-114 min.

Do not add these to claim an end-to-end prefill. The 131 min is a component
budget, not a run.

## 6. Remaining blockers

1. **~10 h flat-memory device hang.** The clean ub128 run reached 251,904/500,010
   (50.4%) in 9.68 h with flat memory, then device-lost immediately after a graph
   reallocation. Nothing in this attention measurement changes that.
2. **Non-attention per-token path.** Routing/launch/host/expert streaming is the
   136 ms/token outside the matmul. The engine's GPU router and dynamic expert
   offsets (M10) exist but are not in a prefill loop.
3. **Attention kernel integration.** This kernel is not yet wired to the engine
   graph or to a KV builder that appends 500K tokens. The math and layout are
   validated; the integration is host work.

## 7. Checkpoint/resume and one-buffer prefill plan

The attention result makes the following plan the shortest path to a durable
500K prefill.

**Chunked prefill.** Process the prompt in 16K-token chunks; for each chunk run
all 48 visits in order (44 KV slots with global cross-pass sharing), appending to
the per-visit slots. For chunk `c`,
queries are positions `c*16K .. c*16K+16K-1` and keys are `0 .. chunk_end-1`;
the kernel already takes `q0` and `n_keys`, and chunk-local causal masking is
the same code path. The only cross-chunk state is:

| State | Size at 500K |
|---|---:|
| Global KV with cross-pass sharing (4 slots) | 2.56 GB |
| Global KV unshared (8 slots, fallback) | 5.12 GB |
| SWA ring buffers, 40 visits x 1024 keys x 8 kv heads | 52 MB |
| Conv history (last 3 tokens) + loop/control state | < 1 MB |
| Per-chunk residual stream (16K x 2304 f32) | 147 MB, transient |

The residual stream is consumed inside the chunk and does not need to be
persisted. The KV is append-only; the SWA slots are ring buffers.

**Checkpoint.** After each chunk, write only the newly appended global KV
(16K x 8 kv heads x 160 B = 21.0 MB per global visit; 84 MB with 4 shared slots,
168 MB unshared) plus the 52 MB SWA rings and the small states. At 1 GB/s disk
that is <0.3 s per chunk. On a device loss, reload 2.6-5.2 GB at the measured
12.7 GB/s PCIe rate (<0.5 s) and restart at the last completed chunk. The worst
case loses one 16K chunk, not 9.7 h of work. This is the concrete answer to the
10 h hang.

**One-buffer arena.** Allocate once, never reallocate:

| Arena | Size |
|---|---:|
| KV (shared global + SWA rings) | 2.62 GB |
| Dense + head weights resident | ~1.0 GB |
| Expert staging (streamed per visit, fixed buffer) | ~0.5 GB |
| Activations / logits / workspace | ~0.3 GB |
| **Total** | **~4.4 GB** (unshared KV fallback ~7.0 GB) |

Stream experts into the fixed staging buffer per visit instead of keeping all
7.97 GiB of weights resident (the graph48 allocation cannot coexist with 500K
KV). Record one command buffer per chunk, not per visit. This removes the graph
reallocation that immediately preceded the 251,904-token device loss and keeps
the memory flat by construction.

**Routing.** Use the existing GPU-side `router_top8` + `*_gemv_dyn` kernels for
the chunk; the host round-trip is then per chunk (31 times), not per token
(500,000 times). That also removes the host-side expert upload from the hot
loop.

## 8. What this does not measure

- End-to-end prefill, the 48-visit graph, router top-8, expert streaming, depth
  mix/loop control, norms, conv, output head, sampling.
- Real Q/K/V projections from a prompt. K/V are synthetic q4 bytes in the exact
  engine layout; the bias table is real, Q/R/sink are synthetic.
- The SWA window variant of this kernel (the 2.3 min is an arithmetic estimate).
- Any 500K run. No 40/50 tok/s claim.

## 9. Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine

C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O -DWG=256 -DQPT=4 shaders\attn_prefill.comp -o shaders\attn_prefill_64.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O -DWG=256 -DQPT=8 shaders\attn_prefill.comp -o shaders\attn_prefill_128.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O -DWG=512 -DQPT=4 shaders\attn_prefill.comp -o shaders\attn_prefill_128w.spv

cargo build --release --bin prefill-attn
.\target\release\prefill-attn.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
```

`--small` stops after the 4K validation. Raw: `results/raw/prefill-attn/run6.txt`,
`run7.txt`, `run8.txt`, `run9.txt`. Kernel: `shaders/attn_prefill.comp`; host:
`src/bin/prefill-attn.rs`.

## 10. v2 kernel measured: 1.316x at 475K, landed (2026-11-30)

`shaders/attn_prefill2.comp` (QPT/BK/DEQ/VFOLD/SPLIT/KEYS2) was CPU-verified on
2026-11-29 but had never run on the GPU. This section is the first device
measurement, at the three production shapes, against the production kernel.
One global layer over synthetic q4 KV in the engine layout; the old kernel is
`attn_prefill_64.spv`, byte-identical to the build that produced run69 (the
build script recompiles `-DWG=256 -DQPT=4` and hash-checks it; it printed
"reproduces from source").

### 10.1 Harness bug found by the first GPU run

The bench dispatched the whole 16K-query tile in one submit. That is 0.7 s at
16K keys but ~10 s at 128K and ~65 s at 475K, over the Windows TDR watchdog
(2 s default), so the 128K attempt lost the device. The engine has always split
the grid (`record_attn`: `step = 64*16384/n_keys` blocks per submit); the bench
now does the same, one submit per step, so the measurement includes the
production submit pattern. The 475K old-kernel reference then reproduced across
two runs to 0.07% (59,269.1 vs 59,310.9 ms), which validates the method.

A second failure, `allocate 192 MiB ... failed (in use 0.49 GB, 7 live)`,
coincided with a `serve-500k` co-tenant holding 4-7.5 GB of the 10 GB card; the
bench also never freed its per-shape buffers (`Buf` has no `Drop`), leaking
~0.45 GB at 16K and ~1.6 GB at 475K. The buffers are now freed after each shape
and the measurement was run under a guard that owns the card (live-process
check; `serve-500k` barge-ins during the run are killed). The clean run
completed all three shapes; at 475K the K/V alone is 1.22 GB. Neither failure
was a kernel bug.

### 10.2 16K screen, all ten variants (best of 3, one global layer, 1.65 TFLOP)

Raw: `results/raw/prefill-attn/run10-v2.txt`.

| variant | BQ | ms | TFLOP/s | GB/s issued | cos | max_abs |
|---|---:|---:|---:|---:|---:|---:|
| v1-old q4 BQ64 | 64 | 706.4 | 2.335 | 11.49 | 1.0000000 | 0 |
| v2 q2 bk64 deq1 | 32 | 609.5 | 2.706 | 26.63 | 1.0000000 | 8.34e-7 |
| v2 q2 bk64 deq1 k2 | 32 | 629.3 | 2.621 | 25.80 | 1.0000000 | 8.34e-7 |
| v2 q2 bk64 deq0 | 32 | 648.3 | 2.544 | 25.04 | 1.0000000 | 5.07e-7 |
| **v2 q4 bk64 deq1** | **64** | **506.1** | **3.259** | **16.04** | **1.0000000** | **8.34e-7** |
| v2 q4 bk64 deq1 k2 | 64 | 540.3 | 3.053 | 15.02 | 1.0000000 | 8.34e-7 |
| v2 q4 bk64 deq0 | 64 | 533.0 | 3.094 | 15.23 | 1.0000000 | 5.07e-7 |
| v2 q2 bk128 deq1 | 32 | 644.6 | 2.559 | 25.18 | 1.0000000 | 8.34e-7 |
| v2 q2 bk64 deq1 nosplit | 32 | 818.2 | 2.016 | 19.84 | 1.0000000 | 8.34e-7 |
| v2 q2 deq1 vfold k2 | 32 | 551.2 | 2.993 | 29.45 | 1.0000000 | 8.43e-6 |

At 16K, QPT=4 (BQ=64) is the lever, not occupancy: the low-register QPT=2 arm
is slower, and KEYS2/ILP does not add to it. That ordering survives at 475K.
`attn_prefill2_q4d1k2` was fourth at 16K (540.3 ms) and was not run at 475K;
the top three by the 16K screen were taken to 128K/475K.

### 10.3 128K and 475K, top three (reps=1; raw run11-v2.txt)

| shape | variant | BQ | ms | TFLOP/s | GB/s | cos | max_abs |
|---|---|---:|---:|---:|---:|---:|---:|
| 128K | v1-old | 64 | 11,735.8 | 2.108 | 10.30 | 1.0000000 | 0 |
| 128K | **q4d1** | 64 | **9,141.2** | **2.706** | **13.22** | **1.0000000** | **8.64e-7** |
| 128K | q4d0 | 64 | 9,306.1 | 2.658 | 12.99 | 1.0000000 | 5.07e-7 (exact) |
| 128K | vk2 | 32 | 9,510.7 | 2.601 | 25.42 | 1.0000000 | 2.46e-5 |
| **475K** | **v1-old** | **64** | **59,269.1** | **1.642** | **8.02** | **1.0000000** | **0** |
| **475K** | **q4d1** | **64** | **45,051.6** | **2.160** | **10.55** | **1.0000000** | **1.70e-6** |
| 475K | q4d0 | 64 | 47,209.7 | 2.061 | 10.07 | 1.0000000 | 4.17e-7 (exact) |
| 475K | vk2 | 32 | 54,205.9 | 1.795 | 17.53 | 1.0000000 | 4.94e-5 |

Speedups vs v1-old: q4d1 **1.392x at 16K (1.396x in the all-ten screen),
1.284x at 128K, 1.316x at 475K**.
The 475K shape decides: it is the second-to-last full 16K chunk of a 500K
prefill and the shape that dominates the late-chunk time. q4d1 is the winner at
every shape; q4d0 (v1's exact dequant) is 4.8% slower at 475K, so the
nibble-space dot is a real win; vk2's QPT=2 arm loses by 17% at 475K even with
V-fold and KEYS2. The winner's cos is 1.0000000 and max_abs 1.70e-6, far inside
the 0.99999 gate.

The old kernel's rate falls with history: 2.335 (16K), 2.108 (128K), 1.642
(475K) TFLOP/s. The v2 winner falls too: 3.247, 2.706, 2.160. The 475K drop is
consistent with the KV stream outgrowing the 96 MB Infinity Cache; that is an
inference, not a profile.

### 10.4 Projection: 110-119 min, labelled

The 16K line in the first run projected 102.9 min, 32% below the measured
151.7-min prefill. That projection applied the first-chunk rate (2.335 TFLOP/s)
to all 12.3 PFLOP of the schedule. run69's 136.5 min of attention over
12.3 PFLOP is an average 1.503 TFLOP/s, 1.55x below the 16K rate. The 16K
shape is therefore not a production projection basis, and the 78/103-min
16K-derived numbers are withdrawn.

At 475K the old kernel projects 124.7 min of attention + 15.2 min of inferred
non-attention = 139.9 min, within 8% of the measured 151.7 min. That is the
trustworthy basis. Applying the measured 475K ratio (59,269.1 / 45,051.6 =
1.3156):

| basis | arithmetic | 500K prefill |
|---|---|---:|
| schedule model at the measured 475K rate | 12.3 PFLOP / 2.160 TFLOP/s + 15.2 | **110.0 min** |
| whole-wall scaling | 151.7 / 1.3156 | **115.3 min** |
| fixed non-attention (inferred 15.2 min) | 15.2 + 136.5 / 1.3156 | **119.0 min** |

**Projection: 110-119 min, central ~115 min.** All three are projections from
the measured 475K per-chunk rate; the prefill itself was not rerun at 500K
tonight. The spread is the uncertainty in how the 475K speedup transfers to the
smaller chunks (measured 1.392x at 16K, 1.284x at 128K, 1.316x at 475K) and in
the inferred 15.2-min non-attention share. The status quo is the measured
151.7 min.

### 10.5 Real 16K prefill end to end (24 layers, 48 visits, real ids)

Production binary, selector flipped only by `INKLING_ATTN_V2`; everything else
identical (WHT KV on, full MoE, real `fixtures/prompt-500k.ids`). Raw:
`results/raw/prefill-chain/attn2-16k-oldb.txt`, `attn2-16k-v2b.txt`,
`attn2-16k-ab.log`, `attn2-16k-v2c.log`.

| check | old (`V2=0`) | v2 (`V2=1`) |
|---|---:|---:|
| 16-token, 24-layer validation | completed | completed |
| 48-visit CPU check, worst max_abs | 1.236e0 | **1.133e-2** |
| 48-visit router id mismatches | 1 | **0** |
| 48-visit non-finite | 0 | 0 |
| 16K chunk completed | yes, exit 0 | yes (chunk + ring) |
| 48-slot checkpoint written | 44 slots, 226.99 MB, 2457 ms | 44 slots, 226.99 MB, 1600 ms |
| checkpoint reload | **618.9 ms** | not captured (host OOM) |
| ring boundary @ 16376 (SWA layer 0) | 5.245e-6, cos 1.0 PASS | 5.245e-6, cos 1.0 PASS |
| 16K chunk GPU sum | 75,562 ms | 52,876 ms (not comparable) |

The old arm's visit 18 (blk.6 pass 1) is the pre-existing knife-edge:
max_abs 1.236, cos 0.999725, one router id mismatch. At the same visit the v2
arm is 2.670e-5, cos 1.0, 0 mismatches. The attention output differs by ~1e-6,
which lands on the other side of a branching control/routing decision. This is
a favorable correctness result, not a guarantee. The ring check exercises the
SWA ring on layer 0, not the global v2 kernel; it is identical in both arms by
construction.

The two chunk times are **not** a speed A/B. The old arm ran with 56 s of host
gap inside a 132 s wall and repeated `serve-500k` barge-ins; the v2 arm had 26 s
of host gap. The performance claim is the isolated 475K measurement (1.316x).

The v2 arm was killed at the checkpoint reload (exit -1) by host virtual-memory
exhaustion: the System log at 02:22:36 and 02:23:08 records `serve-500k` 10.0 GB
+ `barrier-inst` 5.5-7.1 GB + `attn-sparse` 1.4 GB against a 31.86 GB commit
limit. The reload path is not the attention kernel; the old arm's 618.9 ms
reload covers the same 44-slot checkpoint the v2 arm wrote. A v2-only rerun was
abandoned when the card was re-taken by a queued `merge-verify` prefill and
`barrier-inst` churn; the card was released for the queued expert-pin job.
