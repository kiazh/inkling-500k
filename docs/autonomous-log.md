# Autonomous log

## 2026-11-27 start

State: 500K kernel floor ~33.8 ms / 29.6 tok/s. Attention 17.5 ms, experts 9.25 ms,
dense ~5.7 ms. Two-queue overlap negative. 40 not supported. 50 needs sparse KV,
spec decode, or loop reuse.

Running:
- Track A: sparse KV / Quest prototype.
- Track B: long-context speculative decoding.
- Track C: loop dependency analysis (done: 6 + 3x12 + 6; no cross-pass reuse).
- Track E: engine graph integration (single real layer first).
- Track G: llama.cpp controls from the RepoChad video (manual core pinning,
  `--cache-ram 0` for cold runs, newer Vulkan build check). See docs/video-triage.md.

Next gates: A sparsity measurement, C dependency proof, then B spec decode.
