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

## 2026-11-27 late - Track E Milestone 1

Result: `layer-test` runs a real blk.0 MoE path from the GGUF with a CPU-vs-GPU
check. ffn_norm 4.8e-7, router 5.0e-7, gate_up raw 1.16e-2 (1.0e-7 rel peak),
SiTU 3.0e-6, down raw 1.40e-2 (4.7e-7 rel), final MoE 2.0e-6. New Q8_0/Q6_K GEMV
validated on all 1024/3072 rows of blk.0.attn_k/attn_q (4.2e-7 / 8.6e-7).
All five dequant layouts match b12810's dequantize_row_* exactly.

Findings: per-expert `.scale` tensors are required (llama.cpp applies them after
each expert matmul; layers 0-19 only); GGUF open was 41 s from per-tokenizer-string
seeks, now 4.6 ms; loop.count=3 with 48 total visits (2x average byte multiplier
still holds).

Next: M2 full blk.0 attention sublayer for token 0 (q/k/v/o, clips, conv tap 3,
rel-bias row 0, zero sink), then the FFN depth mix; gap list in docs/engine-graph.md.
