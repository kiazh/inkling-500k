# Rust engine: design and gates

The user asked for a from-scratch Rust rewrite. Rust is the vehicle; the wins have to
come from the architecture, not the language. The measured blockers are the 10 GiB card
and the CPU miss path, and Rust does not add VRAM or bandwidth.

## What the engine must beat

| Measured anchor | Value |
|---|---:|
| llama.cpp all-GPU 4K decode | 37.4 tok/s |
| llama.cpp 128K decode | 19.76 tok/s |
| llama.cpp 500K | fails at 17.6% (13.5 GiB working set) |
| Strata RDNA2 500K | 8.2-8.7 tok/s |
| 4 GiB cache, all experts host, CPU share 0.95 | 12.58 tok/s at 4K |

## Required wins

1. **Kernel:** beat 37.4 tok/s at 4K with q4 KV and all experts on the GPU. This is a
   MoE GEMV/attention kernel problem. 4K decode is latency-bound at ~52 GB/s effective;
   the hardware peak is 320 GB/s, so a 2x kernel improvement is the goal.
2. **Capacity:** 500K q4 KV is 4.78 GB and non-expert weights are ~2.1 GB. The card
   cannot also hold 8.5 GiB of experts. The engine must run a 4 GiB hot-expert cache and
   stream the rest from host RAM.
3. **Overlap:** the CPU cold-expert path must run concurrently with GPU KV/attention and
   hot-expert work. The budget tool shows the 40 gate needs ~4 GiB cache, >=40 GB/s CPU
   misses, and >=85% overlap. Serial execution caps below 20.

## Gates

- **G1:** load GGUF and reproduce the architecture; no inference.
- **G2:** 4K decode > 40 tok/s, q4 KV, all experts GPU. If this fails, stop: the 500K
  target cannot be reached.
- **G3:** 128K decode > 30 tok/s with q4 KV and 6-10 CPU expert layers.
- **G4:** 500K fits with 4 GiB hot cache + q4 KV + non-expert weights, 0 page-file growth.
- **G5:** 500K cold decode > 40 tok/s with CPU/GPU overlap.

No gate is claimed until measured. The first code milestone is the GGUF parser and the
memory budget (this commit); the next is the Vulkan q4 KV + MoE kernel for G2.

## Layout

```
rust-engine/
  src/main.rs          GGUF parser / dump
  src/bin/budget.rs    cache/overlap budget for 500K
```

No external crates yet, so the parser builds on stable Rust with no network.

## Measured microbenchmarks (2026-11-27, RX 6700)

Rust + Vulkan, RX 6700, ash 0.38, glslc:

| Kernel | Effective bandwidth | Projected 500K cost |
|---|---:|---:|
| q4 MoE GEMV (180 MiB/dispatch x20) | **187.2 GB/s** | 1.2 GB active = 6.4 ms |
| q4 KV stream (256 MiB x16) | **311.5 GB/s** | 4.78 GB KV = 15.3 ms |

Serial projection: **46.0 tok/s**. Overlapped: **65.2 tok/s**. The target 40 tok/s needs the two reads under 25 ms; the measured serial total is 21.7 ms.

These are kernel microbenchmarks, not the full model:

- the GEMV uses q4 blocks, not the IQ2/IQ1 expert gather;
- the KV kernel is a streaming read, not softmax attention;
- it assumes active experts are device-resident, so the 3-4 GiB hot cache and CPU miss overlap still have to work.

The result changes the feasibility: the GPU side is fast enough. The next gate is the real IQ2 MoE + q4 attention graph, then the cache/overlap. No end-to-end 40 claim yet.

## Corrected expert bytes: 40 is feasible (2026-11-27 evening)

The expert tensors are **IQ1_S gate/up** (type 19) and **Q2_0 down** (type 42), not IQ2:

- gate/up: 24 layers x 128 experts x 2304 x 2304 at 1.5625 bpw = 3.19 GB
- down: 24 x 128 x 1152 x 2304 at 2.25 bpw = 2.29 GB
- total raw experts ~5.48 GB; active 8/128 = **0.34 GB/token**

The 8.5 GB "host experts" in the engine log was an expanded cache layout, not the raw GGUF.

Fit at 500K:

- 3.0 GB hot cache + 4.78 GB q4 KV + 2.1 GB non-expert = **9.88 GB**, fits.
- Cold experts: 0.34 x (1 - 3.0/5.5) = **0.154 GB/token**.

Cold path split across independent resources:

- CPU IQ1_S dequant: ~9 GB/s
- PCIe 3.0 upload: 12.5 GB/s
- aggregate: ~21.5 GB/s -> 0.154 GB = **7.2 ms**

GPU path:

- KV: 15.3 ms
- hot experts: 0.19 GB / 187 GB/s = 1.0 ms
- total: ~16.3 ms

Serial: 23.5 ms -> **42.5 tok/s**. Overlapped: 16.3 ms -> **61 tok/s**.

Without the cache, cold is 0.34 GB -> 15.8 ms, serial 31.4 ms -> 31.8 tok/s. The 3 GB cache is the key.

The earlier 4K cache result (12.58 tok/s) was engine overhead, not the cold bandwidth: it used an expanded host layout and a sequential miss path.

**Conclusion:** 40 tok/s at 500K is feasible on this box with a 3 GB hot cache and a split CPU/PCIe cold path. The remaining work is the IQ1_S/Q2_0 GEMV kernels and the split scheduler, then the end-to-end measurement. A 24 GB GPU would remove the cold path entirely, but it is no longer required for 40.

## IQ1_S GPU kernel (measured)

- IQ1_S dequant GEMV: 102.8 MiB/dispatch x20, 52.1 ms, **41.4 GB/s**; 0.34 GB hot = **8.2 ms**
- 500K q4 KV: 311.9 GB/s = **15.3 ms**
- hot + KV = **23.5 ms -> 42.5 tok/s**
- 3 GB cache cold 0.154 GB; PCIe 12.7 GB/s = **12.1 ms**, inside the 23.5 ms shadow
- fit: 3.0 GB cache + 4.78 KV + 2.1 non-expert = **9.88 GB**

This is the first measured configuration projecting above 40 tok/s at 500K. Caveats: the KV number is a stream, not full softmax attention; the IQ1_S kernel is v1 (q4 reaches 187 GB/s, so there is headroom); graph overhead is not included. The next gate is the end-to-end 500K run.

**Update (below): the KV stream has been replaced by a real q4_0 attention kernel. It reaches 253-267 GB/s and 18.0-18.9 ms at 500K, so the serial hot+KV projection drops from 42.5 to ~37-38 tok/s. The <19 ms KV target passes; the 40 tok/s serial gate is borderline and needs the overlap path.**

## Real q4 KV attention at 500K (measured)

`shaders/attn_q4.comp` + `shaders/attn_combine.comp`, hosted by `bench_attn` in
`src/bin/vk-bench.rs` (`vk-bench attn`). This replaces the streaming stand-in with
actual q4_0 softmax attention over 8 KV heads x 500,000 keys x 128 dims.

Design:

- K/V are `[kv_head][key][4 x 18-byte q4_0 block]`; a key is 72 B = 18 u32 words.
  The 18-byte stride is handled without padding: the fp16 scale of block 0/2 is the
  low half of its word, block 1/3 the high half, and the 16 quant bytes are read at
  the corresponding word/bit offset.
- One pass over K and V: 256 threads (4 waves) per workgroup; a workgroup owns 4096
  keys of one head. Each wave is split into two 32-lane clusters; a cluster owns one
  key at a time and each lane covers 4 dims, so a wave advances two keys per
  iteration and each key costs two load instructions instead of four. Every cluster
  keeps its own online-softmax state (m, l, acc[128]) and consumes a group of 10
  iterations (20 keys, 40 independent loads in flight per lane). The 4 waves x 2
  clusters merge in shared memory; a small combine kernel merges the 123 per-chunk
  partials per head. K and V are each read exactly once.
- Q is pre-scaled by log2(e), so scores and m are in log2 units and the update is
  `exp2(s - max)`. Cluster reduction uses `subgroupClusteredAdd(..., 32)`.
- No padded or expanded layout; the only extra traffic is 1 MiB of partials per
  layer (0.2%).

Measured (RX 6700, 10 repeats; raw: `results/raw/rust-vk-bench/attn-500k.txt`):

| Item | Value |
|---|---:|
| K+V per layer | 549.3 MiB (0.576 GB) |
| KV scan (read + softmax) | **2.15-2.21 ms/layer, 260-267 GB/s** |
| scan + combine (serial) | **2.17-2.28 ms/layer, 253-265 GB/s** |
| 8 full-attn layers (4.608 GB) | **17.4-18.2 ms** |
| projected to the doc's 4.78 GB | **18.0-18.9 ms** |
| target | **<19 ms: PASS** (0-5% margin) |
| run-to-run spread | 18.0-18.9 ms, median ~18.4 |
| hot IQ1_S 8.2 ms + KV 18.9 ms | 27.1 ms -> **36.9 tok/s serial** |
| overlapped GPU path | max(8.2, 18.9) = 18.9 ms -> **52.9 tok/s** |

Correctness: 1024-key case max |GPU-CPU| = 1.0e-6; full 500K, head 0, all 123
chunks = 2.0e-4. The 500K path was verified against a CPU reference over the same
bytes.

What this changes:

- The 311 GB/s KV stream was optimistic. Real attention reaches 253-267 GB/s, so
  the KV cost at 500K is **18.0-18.9 ms**, not 15.3 ms.
- hot+KV is **26.2-27.1 ms serial -> 36.9-38.1 tok/s**, below the 40 serial gate.
  With the overlap the design already assumes, the GPU path is 18.0-18.9 ms ->
  52.9-55.5 tok/s and the 12.2 ms cold path still fits in its shadow.
- A load-only probe with the same per-key pattern (no math) tops out at ~272 GB/s
  vs 312 GB/s for a fully coalesced stream, so roughly 7% of the remaining gap is
  the q4 key layout/instruction mix rather than softmax. The kernel is at ~95-98%
  of that pattern ceiling.
- To hit 40 tok/s serially, KV would need <=16.8 ms (~284 GB/s), above the
  measured pattern ceiling. The actual 8-layer layout (4.608 GB) gives 17.7-18.2
  ms, i.e. 25.9-26.4 ms with the 8.2 ms hot path -> 37.9-38.6 tok/s, so serial 40
  remains just out of reach. Overlap is the practical path.

## Expert types corrected (2026-11-27 late)

The model does not use IQ1_S gate/up and Q2_0 down uniformly. From the GGUF tensor offsets (esults/raw/gguf-tensors.txt):

| Path | Type | Layers | Total | Active 8/128 |
|---|---|---:|---:|---:|
| gate/up | IQ1_S (19) | 6 | 796.3 MB | 49.8 MB |
| gate/up | IQ2_XXS (16) | 7 | 1,226.2 MB | 76.6 MB |
| gate/up | IQ2_XS (17) | 6 | 1,178.5 MB | 73.7 MB |
| gate/up | IQ2_S (22) | 5 | 1,088.2 MB | 68.0 MB |
| down | Q2_0 (42) | 17 | 1,624.4 MB | 101.5 MB |
| down | NVFP4 (40) | 7 | 1,337.7 MB | 83.6 MB |
| all | | 24 | **7.251 GB** | **0.453 GB** |

Measured kernels:

| Kernel | Result |
|---|---:|
| IQ1_S v2 (7 rows/wg, 63 blocks, vec4 x, uvec2 grid) | **57.1 GB/s**, type-19 active 0.052 GB = **0.9 ms** |
| Q2_0 (3 rows/wg, 4 accumulators) | **83.9 GB/s**, type-42 active 0.102 GB = **1.2 ms** |
| IQ2_XXS/XS/S (2 rows/thread, 14 rows/wg) | **125.0 / 117.7 / 88.8 GB/s**, type active 0.218 GB = **2.0 ms** |
| q4 KV attention | **18.1 ms** for 4.608 GB (255 GB/s) |

All gate/up expert types now have kernels. NVFP4 down (7 layers) still has none. Dense weights are ~1.05 GB/token. Expert active total is 0.9 + 1.2 + 2.0 + ~0.7 NVFP4 estimate = **~4.8 ms**. Serial floor is 18.1 + 4.8 + 3.5 = **~26.4 ms = 37.9 tok/s**; 40 is still not reachable serially.

The 'overlapped GPU path max(8.2, 18.9)' line above is **not measured** and is not valid for bandwidth-bound kernels on one GPU. The bounded overlap budget is total bytes: (4.608 KV + 0.453 experts + 1.05 dense) / 255 GB/s = **24.0 ms = 41.7 tok/s**, conditional on expert work actually co-running with attention. That concurrency is the next gate.

**Correction (2026-11-27 late): `inkling2_loop` runs `n_passes=2`, so every expert
and dense per-token read in this document's one-pass sections is a 2x undercount.
The corrected two-pass measurement and the two-queue concurrency result are in
"Loop correction: n_passes=2 and measured overlap" at the end: experts 0.906 GB,
dense ~1.7 GB, serial ~34 ms (~29.4 tok/s), and two-queue concurrency gives no
overlap. The one-pass 26.4 ms / 37.9 tok/s and 24.0 ms / 41.7 tok/s numbers below
are superseded.**

## IQ2_XXS / IQ2_XS / IQ2_S GPU kernels (measured)

`shaders/iq2xxs_gemv.comp`, `shaders/iq2xs_gemv.comp`, `shaders/iq2s_gemv.comp`; host
`bench_iq2` in `src/bin/vk-bench.rs` (`vk-bench iq2`); grid/sign tables in
`src/bin/iq2_tables.rs`, generated from llama.cpp `ggml-common.h`.

Block layout read from `ggml-common.h`, repacked only by padding the fp16 scale to 4 B
(the same convention as the 52-byte IQ1_S block). All other fields keep GGUF order:

| Type | GGUF block | Useful | Repacked | Row (9 blocks) useful / packed |
|---|---|---:|---:|---:|
| IQ2_XXS (16) | d + qs[32] u16 | 66 B | 68 B | 594 / 612 B |
| IQ2_XS (17) | d + qs[32] u16 + scales[8] | 74 B | 76 B | 666 / 684 B |
| IQ2_S (22) | d + qs[64] + qh[8] + scales[8] | 82 B | 84 B | 738 / 756 B |

The super-block scale slot is `[d:2][pad:2]`; the grid index, sign index and per-32 scale
packing are taken directly from `dequantize_row_iq2_xxs`, `_xs` and `_s`. A row is 2304
values = 9 blocks of QK_K=256.

Kernel: one thread per 256-value block, 9 blocks per row. Each thread owns the same block
index for **two consecutive rows**; a 64-thread workgroup has 7 row pairs (63 active
threads) and produces 14 rows. The 2304-float x vector is loaded once per pair, so the
x re-read per weight byte is halved. Grid tables are 2/4/8 KiB and the 128-byte
`ksigns_iq2xs` table stays in L1; x is read as `vec4` and the 8 grid values are applied
with a sign-bit XOR.

Measured (RX 6700, 20 barriered dispatches, full 24-layer active row count 442,368 rows
per type so the buffer is DRAM-resident; raw: `results/raw/rust-vk-bench/iq2.txt`):

| Type | Useful/dispatch | Useful GB/s | Padded GB/s | Active bytes | ms | Active-size GB/s |
|---|---:|---:|---:|---:|---:|---:|
| IQ2_XXS | 250.6 MiB | **125.0** | 128.8 | 76.64 MB | **0.61** | 127.0 |
| IQ2_XS | 281.0 MiB | **117.7** | 120.9 | 73.65 MB | **0.63** | 122.5 |
| IQ2_S | 311.3 MiB | **88.8** | 91.0 | 68.01 MB | **0.77** | 99.2 |
| **total** | | **108.9** | 111.9 | **218.3 MB** | **2.01** | |

The active-size column is a separate dispatch over exactly the type's 8/128 active rows
(76.6/73.7/68.0 MB). It is close to the full-buffer number, so the projection uses the
DRAM-resident one. Repeat runs, including the full suite, span 124.5-125.0 / 117.1-118.1 /
87.5-88.8 GB/s and 2.00-2.02 ms total.

Correctness:

- GPU vs the CPU dequant reference, rows 0..6 of each type: max |diff| = 2.44e-4
  (XXS), 2.44e-4 (XS), 1.83e-4 (S); gate is 1e-3.
- The CPU reference was checked against llama.cpp's own `dequantize_row_iq2_*` on real
  GGUF row-0 bytes from `blk.5` (XXS), `blk.9` (XS), `blk.16` (S):
  -2997.80176 vs -2997.80182, 25573.0508 vs 25573.0540, 1866.8340 vs 1866.8343.
  The largest difference is 3.3e-3 absolute (1.3e-7 relative on XS), from f32
  accumulation order. Raw bytes and output:
  `results/raw/rust-vk-bench/gguf-row0-{16,17,22}.bin`, `iq2-gguf-ref.txt`.

Design result: a one-row/thread version measured 81.7 / 85.2 / 67.2 GB/s. Sharing x
across two rows raised that to 125.0 / 117.7 / 88.8 GB/s. Four rows per thread regressed
to 116.0 GB/s on XXS (register pressure/occupancy). The 1-row to 2-row gain with unchanged
weight bytes points to x-load/L1 pressure rather than DRAM: useful 125 GB/s against a
320 GB/s card.

What this changes:

- IQ2 expert cost is **2.0 ms**, not the 5.1 ms estimate for these three types.
- Expert total: IQ1_S 0.9 + Q2_0 1.2 + IQ2 2.0 + NVFP4 ~0.7 (still an estimate) =
  **~4.8 ms**. Serial floor 18.1 KV + 4.8 + 3.5 dense = **26.4 ms = 37.9 tok/s**.
- The overlap byte budget is unchanged: 6.11 GB / 255 GB/s = **24.0 ms = 41.7 tok/s**.

Caveats: the benchmark reads a contiguous synthetic weight buffer, not 8 scattered expert
slabs; NVFP4 has no kernel; no end-to-end run. This is kernel work only, not a 40 tok/s
claim.

## Loop correction: n_passes=2 and measured overlap (2026-11-27 late)

`inkling2_loop` has `n_passes=2` and `build_layer()` runs attention and the full FFN
for both visits; `post_arch_tensors` aliases the second visit to the same weight
tensors (`src/models/inkling2-loop.cpp`). Every one-pass expert and dense number
above is therefore a 2x undercount per token.

Corrected per token:

- experts: 2 x 0.453 = **0.906 GB active**. The five implemented types are
  2 x 0.373 = 0.739 GB; NVFP4 is 2 x 0.084 = 0.167 GB and still has no kernel.
- dense: **~1.7 GB** (2 x attention/router + the output head once).
- KV: 8 visits x 0.576 GB = **4.608 GB** (already eight visits, unchanged).

### Measured concurrency

`vk-bench overlap` (`bench_overlap` in `src/bin/vk-bench.rs`): two queues from
compute family 0 (8 queues exposed), two command buffers, two fences. Attention is
8 barriered attn_q4 + combine visits over 500K keys; experts are the five measured
kernels at the real per-type active row counts, run twice (`n_passes=2`). Seven
runs per configuration; raw: `results/raw/rust-vk-bench/overlap.txt`.

| Config | ms (mean) |
|---|---:|
| attention alone (8 visits, barriered) | **17.54** |
| experts alone, 5 kernels x 2 passes, barriered | **9.25** |
| concurrent: queue0 attention, queue1 experts | **27.07** |
| serial: one command buffer, barrier between | **27.01** |
| interleaved one queue: scan, expert slice, barrier, combine | **25.97** |
| one-pass upper bound, concurrent (invalid for n_passes=2) | 22.33 |
| small-kernel pair: IQ1_S on q0, Q2_0 on q1 | 2.59 concurrent / 2.48 serial (105%) |

- Two-queue overlap efficiency `(attn + exp - concurrent) / exp` = **-3.1%**: no
  overlap. The concurrent time equals serial. Aggregate bandwidth falls from
  **263 GB/s** (attention alone) to **199 GB/s** with both queues submitted.
- The small-kernel pair is **105% of its serial control** (2.59 vs 2.48 ms), so the
  queues serialize even for two independent expert kernels with disjoint buffers.
  This is a queue/driver limit, not attention monopolizing the CUs.
- The single-queue interleave is only **3.9%** faster than serial (25.97 vs 27.01);
  the gain is the dispatch tail, not hidden expert work.
- Outputs are bit-identical: attention and all five expert outputs have max
  |serial - concurrent| = 0.0 and max |serial - interleaved| = 0.0, all finite.
  The concurrency test does not corrupt data; it simply does not overlap.
- The RX 6700 exposes 8 queues, but the two submissions are effectively serialized
  (driver/hardware); no co-scheduling was observed. This is the blocker.

### Corrected projection (n_passes=2, per token)

- serial: attention 17.54 + experts 9.25 + NVFP4 1.39 est + dense 5.67 est =
  **33.84 ms -> 29.6 tok/s**.
- measured concurrent (5 kernels) + NVFP4 + dense = **34.13 ms -> 29.3 tok/s**.
- best interleaved + NVFP4 + dense = **33.03 ms -> 30.3 tok/s**.
- cold 0.19 GB at 12.5 GB/s = 15.2 ms is hidden under the ~34 ms GPU path; the GPU
  is the limit.
- The byte-overlap budget `(4.608 + 0.906 + 1.7) = 7.21 GB / 255 GB/s = 28.3 ms =
  35.3 tok/s` is arithmetically right but **not achievable**: concurrency does not
  happen. The one-pass upper bound of 28.00 ms -> 35.7 tok/s is invalid here.

This supersedes the one-pass serial floor (26.4 ms / 37.9 tok/s) and the one-pass
overlap budget (24.0 ms / 41.7 tok/s). The honest measured floor is **~34 ms /
~29.3-30.3 tok/s**, and no 40 tok/s path is demonstrated. Caveats: the expert
benchmark reads contiguous synthetic active slabs, not 8 scattered slabs per layer;
NVFP4 is an estimate; dense is an estimate; this is kernel-level, not an end-to-end
graph.


## Track E Milestone 1: real blk.0 MoE (2026-11-27 late)

`rust-engine/src/bin/layer-test.rs` runs the first real op chain from the GGUF:
token_embd row (IQ4_XS) -> tok_norm -> ffn_norm -> router F32 -> sigmoid+bias+top-8
-> IQ1_S gate_up (8 experts) -> per-expert scale -> SiTU -> Q2_0 down -> per-expert
scale + route -> weighted sum. CPU reference is built from the same bytes with f64
dots. Raw: `results/raw/layer-test/run6.txt`; op inventory: `docs/engine-graph.md`.

GPU vs CPU, one token (id 1000), blk.0:

| Stage | n | max_abs | rel peak |
|---|---:|---:|---:|
| ffn_norm | 2304 | 4.8e-7 | 1.4e-7 |
| router logits | 128 | 5.0e-7 | 1.8e-7 |
| gate_up raw | 18432 | 1.16e-2 | 1.0e-7 |
| situ + gu scale | 9216 | 3.0e-6 | 3.3e-7 |
| down raw | 18432 | 1.40e-2 | 4.7e-7 |
| moe out + scales | 2304 | 2.0e-6 | 4.0e-7 |
| q8_0 GEMV (attn_k, all rows) | 1024 | 4.2e-7 | 1.8e-7 |
| q6_k GEMV (attn_q, all rows) | 3072 | 8.6e-7 | 3.2e-7 |

The raw gate_up/down errors are large only because the stored expert values are
pre-scaled by 1/per-expert-scale (rows O(1e4-1e5)); in weight space the error is
6e-7 / 1e-6.

New pieces: `src/gguf.rs` (shared reader), `src/gpu.rs` (single-queue Vulkan),
`shaders/{rmsnorm_f32,f32_gemv,q8_0_gemv,q6_k_gemv,q2_0_gemv_off,situ,weighted_sum}.comp`,
`src/bin/iq1s_table.rs`, `tools/dequant-ref.c`.

Corrections found:

- The per-expert `ffn_{gate_up,down}_exps.scale` tensors are real and required.
  llama.cpp's `build_lora_mm_id` multiplies the matmul result by the scale.
  Layers 0-19 have them; layers 20-23 do not. Ignoring them makes the MoE output
  about 1e4x too large.
- `Gguf::open` was taking 41 s because tokenizer string arrays used `seek(Current)`
  per string, defeating the BufReader. `seek_relative` drops model open to 4.6 ms.
- `loop.count = 3`: core layers 6-17 run 3 times, total visits 6+3*12+6 = 48.
  Average visit multiplier is still 2x, so the byte correction stands.

All block layouts (IQ1_S, Q2_0, Q8_0, Q6_K, IQ4_XS) match b12810's own
`dequantize_row_*` on the exact GGUF rows (`results/raw/layer-test/llama-dequant-ref.txt`).

M1 does not run attention or the depth mix. Next: full blk.0 attention sublayer for
token 0 (one key, one conv tap, relative-bias row 0, zero sink), then the 2-state
FFN depth mix. Gap list and kernel priorities are in `docs/engine-graph.md`.

## Track E Milestone 2: full blk.0 attention sublayer (2026-11-27 late)

`rust-engine/src/bin/layer-attn.rs` runs attention for token 0 with real weights:
attn_norm -> Q6_K Q, Q8_0 K/V, Q8_0 R, BF16 sink -> Q/K/R clips, V RMS, K/V
token-0 conv (tap 3) -> relative bias row 0 minus sink -> q4_0 KV cache -> one-key
attention -> gate sigmoid mul -> Q8_0 O (3072-wide) -> attn_post_conv.

Every stage matches the CPU reference at 1e-6 or better; the worst is Q raw at
2.86e-6 and attn_norm at 1.91e-6. Raw: `results/raw/layer-test/attn-run5.txt`.

The q4_0 KV cache is byte-identical to llama.cpp's `quantize_row_q4_0_ref`
(0/640 differing bytes, K and V). One engine-level finding: this AMD driver's
`packHalf2x16` did not round d to nearest even (0x3360 vs RNE 0x3361), so
`q4_build.comp` now does the f16 RNE conversion explicitly. Without that, about
half the block scales were 1 ULP low vs llama.cpp.

Token 0 reduces softmax to a sigmoid (one real key + zero sink) and the 4-tap conv
to tap 3 (zero history). The general multi-key softmax, conv state, dynamic conv
taps, and attention depth mix are the next milestone.

Next: connect attention + FFN (ffn depth mix, MoE, ffn_post_conv, residual add) for
a complete blk.0 layer, then duplicate to 24 layers x 2 passes at 4K.

## Track E: complete blk.0 layer (2026-11-27 late)

`layer-attn --full` connects attention and FFN: attention sublayer -> depth mix
(norm(blk input), norm(attn out) with ffn_res_query) -> ffn_norm -> router ->
IQ1_S/SiTU/Q2_0 -> route+per-expert scale -> ffn_post_conv -> residual add.
Final layer output matches the f64 CPU reference at 1.43e-6 max abs; GPU top-8
matches the CPU selection. GPU chain 1.06 ms on the second run (first-use shader
JIT is 230 ms; not a speed claim). Raw: `results/raw/layer-test/full-run3.txt`.

Still missing for blk.1+: attention-input depth mix (`attn_res_query`), general
multi-key softmax with bias/sink, conv state/dynamic taps, loop control, the
remaining expert types, Q4_K/Q5_K/IQ3_XXS, IQ4_XS output head, sampling.

## Track E M3: multi-key attention and blk.0 -> blk.1 (2026-11-27 late)

`layer-seq` adds the decode path: per-token conv state, a growing q4_0 KV cache,
causal multi-key attention with the relative-bias table and per-head sink, and a
forced-window SWA test. Validated for 8 tokens on blk.0 (SWA) and blk.5 (global,
dynamic conv taps): attention 1.39e-6 / 4.77e-6, attn out 7.15e-7 / 2.29e-5
(relative <=3.4e-7). The q4 append is byte-exact and the conv state matches a
direct 4-token window at 0.0.

`layer-attn --layer 1 --prev-gpu/--prev-cpu` chains blk.0 -> blk.1 for one token,
including the attention-input depth mix. Final layer output 1.91e-6 max abs over
both layers; GPU top-8 matches CPU. Raw: `results/raw/layer-seq/`.

Cap: `attn_multikey` keeps scores in 1024 shared floats; the 4K graph needs a
chunked/online-softmax kernel. The 48-slot scheduler is next.

## Track E M3 type coverage (2026-11-27 late)

`type-test` validates engine GEMVs on real GGUF rows: IQ4_XS output head rows
0-255 (new kernel) 3.18e-7; IQ2_XXS/XS/S gate_up expert rows 0-255 (ported
vk-bench kernels) 2.93e-3 / 7.81e-3 / 1.47e-3, relative 1.3-2.2e-7. blk.1 is
fully covered by the existing types. Remaining: NVFP4 down, Q4_K/Q5_K, IQ3_XXS,
the full 201024-row head, sampling.

## Track E visit plan (2026-11-27 late)

`visit-plan` mirrors the loop loader and validates 48 visits / 48 unique slots /
8 global / 40 SWA, with core layers 6-17 visited 3 times. Padded q4 KV budget is
240 MiB at 4K and 4.82 GiB at 500K. The 4K 24-layer run is not attempted; it is
blocked by NVFP4, Q4_K/Q5_K, IQ3_XXS, the 1024-key attention cap, and the full
output head.

## Track E sampling stub (2026-11-27 late)

`sample-stub` covers greedy, temperature softmax, top-k, top-p, and a seeded LCG
draw; the fixed-logit self-test passes. It is CPU-only and not yet wired to the
IQ4_XS output head.

## Track E M4 (2026-11-27 late)

Missing types are in: NVFP4 (2.66e-3), Q4_K (4.50e-7), Q5_K (3.52e-7),
IQ3_XXS (3.37e-7), all on real GGUF rows with CPU refs matching llama.cpp.
`attn_online` does 4096-key online-softmax attention (7.75e-8 global, 3.665 ms;
1.07e-7 SWA-1024); 8-key online matches the reference kernel. `head-test` runs the
full 201024-row IQ4_XS head (7.75e-7) and the sampler. The 4-layer prefix (0-3)
runs end-to-end at 3.82e-6 with Q5_K and Q6_K rel. Still missing for 24 layers:
general depth mix, global-layer Q/K/V norms + dynamic conv, loop control, the
48-slot state manager, and a 4K prefill path.

## Track E M4 follow-up (2026-11-27 late)

NVFP4 down GEMV measures 45.3 GB/s on 49,152 real rows. The IQ4_XS output-head
kernel was reworked from one row per workgroup (9 active threads) to 7 rows x 9
blocks (63 threads): 0.259 s -> 0.006 s (40.0 GiB/s), all 201024 logits still at
7.75e-7. All type kernels revalidated after the dispatch change.

## Track E M5 increment 1 (2026-11-27 late)

General depth mix up to 8 states / 3 queries: 2.30e-6 on 5 real states and the
real 3-query attn_res_query. Loop control with real blk.6 weights: 2.08e-6 output
after rms -> ctrl_down -> gain/forget tanh. Both ops are CPU-vs-GPU validated.

## Track E M5 increment 2 (2026-11-27 late)

K=Q6_K is wired into the layer runner; blk.4 full passes at 5.72e-6, giving a
5-layer prefix (0-4) at 1.43/1.91/3.82/3.82/5.72e-6 with top-8 matches. Remaining
for 6 layers: blk.5 global attention and its IQ2_XXS/NVFP4 FFN.

## Track E M6 fast attention (2026-11-27 late)

`attn_fast` + `attn_fast_combine` use 32-lane clusters, 4 keys in flight, 4 dims
per lane, subgroupClusteredAdd, online softmax, 128-key chunks, bias in lane 0,
sink in combine. 4096 global 0.252 ms (1.53e-8), SWA 0.192 ms, 1024 0.164 ms,
8 0.095 ms; 13-19x faster than the 3.665 ms correctness kernel, still above
0.1 ms. Not yet wired to the layer runner.

## Track E M6 increment 2 (2026-11-27 late)

blk.5 global full passes at 5.72e-6 (3-query mix, separate q/k/v norms, dynamic
conv, IQ2_XXS gate/up, NVFP4 down). Layers 6-17 pass-0 pass with 2-4 state depth
mixes; layer17 final 1.91e-5, top-8 matches. 18-layer pass-0 chain runnable.
First edge: layer 18 dense type matrix (Q4_K/Q5_K/Q6_K variants).

## Track E M6 increment 3 (2026-11-27 late)

24 physical layers pass-0: all layers 0-23 validate one token, final 36.24e-6,
top-8 match, including all dense/expert type combinations and global layers
5/11/17/23. This is a depth validation, not the 48-visit model order. Remaining:
loop control passes 1-2, 48 per-visit slots, output mix/head, postlude order.

## Track E M8 increment 1 (2026-11-27 late)

Pass-1 message mix: bank [l5,l11,l17] + bank_out l23, 4 queries, real
blk.6.loop_msg_query: 2.50e-6 (1.74e-7 rel). The control op is 2.08e-6. The true
48-visit graph remains blocked on layer-runner control integration, 48 per-visit
slots, and the single-process output mix/head.

## Track E M9 status (2026-11-27 late)

Gate not reached: layer runner has no per-input control. Message mix 2.50e-6,
control op 2.08e-6, pass-0 layer23 36.24e-6. No controlled pass-1 layer number.

## Track E M9 (2026-11-27 late)

Control gate passed: blk.6 pass 1 messages 6.68e-6, ctrl Q/K/V 9.54e-6, FFN
control 9.54e-6, layer out 3.82e-6, top-8 exact. Three model-fidelity fixes:
non-block-start residual join, block-start FFN mix state list, and a
TRANSFER->COMPUTE barrier (the control/mix copies were racing). M7 pass-0
numbers for layers >= 6 are superseded; the 48-visit order is being re-run.

## Track E M9 result (2026-11-28)

48-visit order runs one token, all layer checks pass, GPU-chain sum 52.31 ms
across 48 submits. Output mix + full head: greedy 149877, top5 set matches
llama.cpp but order differs (llama.cpp greedy 1513, "tech" ahead by 0.0495).
Final norm cos 0.99059; prelude-only cos 0.99778, so the first divergence is in
layers 0-5, not the loop/postlude/output mix. No tok/s claim.

## Track E M9 dynamic tap fix (2026-11-28)

Global dynamic conv used dyn[head] instead of dyn[4*head]. Prelude cos vs
llama.cpp 0.99778 -> 0.99982, final norm cos 0.99059 -> 0.99737. All 48 visits
pass. Greedy 149877 vs llama.cpp 1513; top5 order still differs. The 305 ms
chain sum in m9r2 was under GPU contention, not a timing.

## Track E M9 bisection (2026-11-28)

Reference cos vs llama.cpp: prelude 0.99982, pass0 0.99978, pass1 0.99897,
final 0.99737. First drift beyond prelude is pass1 (control path). Greedy
149877 vs llama.cpp 1513. Clean GPU-chain sum 52.31 ms / 48 submits (m9r);
m9r2 timing contended. No single-process tok/s.

## Track E M10 routing (2026-11-28)

GPU router top-8 exact; dynamic IQ1_S/IQ2_XXS/XS/S and Q2_0/NVFP4 offset
kernels pass. Full 48 visits with --gpu-route: 48/48, final l23 2.29e-5 vs
host path. Chain sum 65.60 ms / 48 submits, not tok/s. One-command-buffer
needs ~8.75 GB resident weights (9.21 GiB budget) plus persistent buffers.

## Track E M11 (2026-11-28)

One command buffer: record 1.91 ms, GPU 40.89 ms, total 42.79 ms, 23.37 tok/s
(pre-fix plan, token 149877). l12 duplicate fixed; l12/l18 single visits match
corrected host at 9.54e-7. Corrected full re-run pending AMD idle (Track I/J
holds 8.51 GB). No final tok/s claim yet.

## Track E M12 (2026-11-28)

Timestamp queries + stage markers in graph48. Fast head 28r/256t (40.2 vs
35.5 GiB/s on AMD; 100+ not reached), fast IQ1_S/IQ2/Q2/NVFP4 kernels validated
(l0 exact, l5 7.6e-6). Full rerun blocked by 500K server at 9.14 GB local; no
new tok/s, 23.37 stands.
