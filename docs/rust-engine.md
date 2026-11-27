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
