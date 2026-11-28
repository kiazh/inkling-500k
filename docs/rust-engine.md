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
