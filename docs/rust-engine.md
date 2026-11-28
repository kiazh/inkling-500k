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

## PCIe cold-expert gate (final)

Pinned host-to-device upload, 512 MiB x 5, measured **12.5 GB/s** on this machine. The i7-8700 platform is PCIe 3.0; the RX 6700 trains down to it.

The 500K working set cannot hold all experts: 4.78 GB KV + 2.1 GB non-expert + 8.5 GB experts = 15.4 GB against 10 GB. A 3.4-4 GiB hot cache still leaves ~0.5 GB of cold active experts per token.

| Path | 0.5 GB cold cost | Overlap with KV (15.3 ms) |
|---|---:|---:|
| PCIe 3.0 upload | 40.0 ms | **25.0 tok/s** |
| CPU IQ1_S dequant (~7-14 GB/s) | 36-71 ms | 14-25 tok/s |

The 40 tok/s target needs the cold stream under 25 ms, i.e. at least 20 GB/s on the expert path. This platform has 12.5 GB/s PCIe and a CPU dequant path below that. The GPU kernels (187/311 GB/s) are not the limit; the link and the 10 GB capacity are.

**Conclusion:** 40 tok/s at 500K is not reachable on this RX 6700 10 GB + i7-8700 PCIe 3.0 machine with the IQ1_S/Q2_0 Inkling 2 Mini. A 24 GB GPU that holds all experts resident would remove the cold stream entirely; that is the hardware requirement. On this box, the verified best remains 128K at 19.76 tok/s (llama.cpp) and 500K at 8-10 tok/s (Strata).
