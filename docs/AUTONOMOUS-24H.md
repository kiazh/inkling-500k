# 24-hour autonomous program: less quantization, more context, more tok/s

Started: 2026-11-27 late. Operator is away for 24 hours. Do not ask questions. Do not stop
at a wall; change method, instrument, or pick another track. Every claim needs a measured
number and a committed raw artifact. If a path is physically impossible, prove it and
pivot.

## Mission

Move Inkling 2 Mini on this exact machine (RX 6700 10 GB, i7-8700, 16 GB RAM, PCIe 3.0)
toward:

1. **Higher context:** 500K now, 1M if sparse KV makes it fit.
2. **Higher tok/s:** target 50 tok/s decode; current honest floor is ~29-30.
3. **Less quantization:** do not further quantize the current 2-bit weights. Improve
   effective precision where bytes allow: q8/f16 KV for the attended sparse pages,
   higher-precision experts if a Q4/Q5 GGUF exists, mixed-precision hot cache.

## Physics we must respect

- 26.07B params; BF16 ~52 GB, Q4 ~13-15 GB, current 2-bit 8.49 GB.
- 500K q4 KV 4.608 GB; two-pass loop doubles expert/dense reads: 7.21 GB/token.
- Measured: attention 17.5 ms, experts 9.25 ms, dense ~5.7 ms, concurrent = serial.
- 50 tok/s = 20 ms/token. Need to remove ~14 ms. Only three levers can:
  - sparse KV (4.6 GB -> 1.0-2.0 GB),
  - speculative decode (>=2 tokens per weight pass),
  - loop-aware weight reuse (remove one pass of reads).

## Tracks (priority order)

### A. Sparse KV / Quest-style attention (biggest lever)

- Measure attention mass concentration at 128K using the working llama.cpp b12810 build
  (patch instrumentation if needed) or a Rust profiler. Gate: top 25% of keys >90% mass.
- Implement page-sparse attention: page metadata (min/max key per page), query-to-page
  upper bounds, top-k page selection, dense attention inside selected pages.
- Prefer Quest (training-free). If it fails quality, try DuoAttention (retrieval heads
  full KV, streaming heads windowed) or SeKV-style hierarchy.
- Precision-aware KV: store selected pages at q8/f16, the rest q4 or CPU/SSD. Same bytes,
  higher precision where attention actually goes.
- Target: attention 17.5 -> <=8 ms at 500K, <=16 ms at 1M. Validate quality at 128K
  against dense attention (perplexity/needle), not just speed.

### B. Speculative decoding that survives long context

- DSpark already failed (48% acceptance, slower). Do not repeat it.
- Test suffix/PLD/token-recycling and OWL-style length-generalized drafts at 128K.
- Gate: >=2 accepted tokens per verification pass. If <1.5, park it.
- Measure wall time, not just acceptance.

### C. Loop-aware weight reuse (novel, model-specific)

- Analyze `src/models/inkling2-loop.cpp` and `inkling2.cpp` dependency graph. Can pass 1
  layer i start before pass 0 finishes? What does `bank` require?
- If a wavefront schedule is legal, reuse the layer weights loaded for pass 0 in pass 1,
  or overlap the second pass with prefetch of the next layer.
- Deliverable: `docs/loop-reuse.md` with dependency proof, byte savings, and a prototype
  plan. If impossible, document exactly which edge forbids it.

### D. Higher-precision comparison (quality, shorter context)

- Search for a Q4_K_M / Q5_K_M / BF16 release of Inkling 2 Mini. If obtainable within disk
  (207 GB free), run llama.cpp at 32K-128K, measure quality (perplexity/needle) and speed
  against the 2-bit GGUF. This quantifies what "less quantization" buys.
- If no release exists, do not fabricate; document and skip.
- If a Q4/Q5 GGUF exists, prototype a mixed-precision expert cache: hot experts at Q4/Q5,
  cold at 2-bit, measure quality/bytes.

### E. Engine graph integration (the deliverable)

The kernel lab is not an inference engine yet. Build the graph in `rust-engine`:
- New `src/bin/engine.rs` / `layer-test.rs`; do not disturb `vk-bench.rs` (Track A uses it).
- Milestone 1: load one real physical layer (`blk.0` or `blk.5`) from the GGUF, run one
  token through attention + MoE with real weights, compare against a CPU reference.
  Inventory every missing op: q8_0/q6_k GEMV, RMSNorm, RoPE/NoPE, short convs, router,
  loop controls, sampling.
- Milestone 2: 24 layers x 2 passes at 4K, logits vs llama.cpp.
- Milestone 3: 128K, then 500K/1M with whichever sparse/spec levers survive.
- Track E runs alongside A-C because most of it is loading/validation code, not GPU
  benchmarking. One GPU job at a time.

### F. Prefill (only if A-E finish)

- 500K cold prefill is hours. Build chunked GEMM/flash prefill only after decode levers.

## Decision rules

- One GPU benchmark at a time; check for running `vk-bench` before launching.
- Every experiment: raw output under `results/raw/`, doc update, git commit.
- If a method fails, record the failure and immediately start the next method. Do not end
  the turn with only a plan.
- No 40/50 claim without an end-to-end measured run.
- Keep `docs/autonomous-log.md` current with: time, track, result, next.
- The operator is away. Never ask for permission. Commit local changes; do not push.

## 24h rough schedule

- 0-4h: A measurement + Quest prototype; C dependency analysis in parallel.
- 4-8h: A kernel tuning + quality check; B spec-decode measurement.
- 8-14h: integrate the best two levers into a 128K graph; measure end-to-end.
- 14-20h: 500K/1M sparse run; D quality comparison if available.
- 20-24h: consolidate, write `docs/AUTONOMOUS-REPORT.md`, final commits.

If 50 at 500K is proven impossible, pivot to the best achievable: 1M sparse context at
the highest measured tok/s, and Q4/Q5 at 128K for quality. The report must say which.
