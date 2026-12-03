# Methodology sweep 2: the 2025-26 papers that actually target our failures

Status: 2026-12-04. Source: `results/raw/research/fulltext-deep.jsonl` (29 full texts from
the 272-paper arXiv crawl) + `fulltext.jsonl` (13). This addendum ranks only methods that
touch a measured binding term; the closed list in `docs/methodology-sweep.md` still stands.

## The one that matters: attention-aware rotation for 2-bit KV

**OSCAR** (arXiv 2605.17757) and **WUSH-KV** (2609.38121) both start from the exact failure
we measured: a data-oblivious Hadamard rotation cuts MSE but ignores how attention consumes
the cache. Our WHT run is the proof: storage error 8.14% -> 5.44%, and the 16K QA fell 9/10
-> 6/10. OSCAR's claim is that an **offline, query-covariance-aware per-layer rotation plus
per-coordinate clipping** preserves attention fidelity at **2-bit**. WUSH-KV uses the
second-order statistics of both factors (key and query) to build the transform, with the key
transform applied at read time and the value transform folded into the weights.

Why this is the right next experiment:
- It attacks the measured cause of the WHT QA loss (basis chosen without the queries), not
  the bit width.
- It is offline: the dump already has 192 queries x 24 heads and 16,384 keys, so the rotation
  and the 2-bit error can be evaluated on CPU before any engine change.
- 2-bit KV is 2.56 GB, a **-2.56 GB** cut; at 241 GB/s that is -10.6 ms of attention. With the
  fast control (57 ms), the token projects to ~46 ms = 21.7 tok/s; with An and the 72 B cell,
  ~40 ms = 25 tok/s. It does not reach 50 alone, but it is the first path that moves the KV
  term since the selector failed.

First experiment (CPU, no GPU, no engine change):
1. On `results/raw/kv16-16k/dump`, per KV head, form `S_q = E[q q^T]` over the 192 queries x
   3 query heads and `S_k = E[k k^T]` over the keys; compute the eigendecomposition of
   `S_q^{1/2} S_k S_q^{1/2}`. The rotation `R` is its eigenvector matrix (this is the KLT of
   the key distribution under the attention metric).
2. Rotate q and k by `R` (scores invariant), quantize `R k` and `v` to 2-bit with
   per-coordinate clipping thresholds fitted on the same dump.
3. Score with the existing `attn-ports` metric (attention-output error / cos / p90 / p99 vs
   the q4 dense reference). Kill if the 2-bit error is not clearly below the current q4's
   8.14%, or if the p99 is worse than the selector's.
4. Only then build it: the engine applies `R` to the query (one 128x128 matvec per head),
   stores packed 2-bit K, and reads it fused (RotaryQuant's four-kernel packed-attention
   pipeline is the reference implementation shape).

**RotaryQuant** (2608.08081) is the systems companion: WHT + block-diagonal SO(4) rotations
for 3-bit scalar quantization, with a fused Metal pipeline that computes attention directly
on packed 3-bit tensors. It fits 30B-A3B MoE models in 16 GB. Its IsoQuant recipe is the
practical version of the same idea at 3-bit; our engine's rotated-basis path already exists
(`--wht`), so the delta is the SO(4) refinement and packed reads.

## The expert-offload pair: hide the PCIe term

Our router/lookup/gather is 5.12 ms/token and the cold expert traffic is 41.9 MB/token at
~12.6 GB/s. The bank hits 97-98%, so the remaining cost is the cold 2-3%.

**Specter** (2511.14102): a **quantized draft of the target MoE itself** (INT4) predicts the
next experts' routing several steps ahead; the runtime moves experts before the critical
path; the verification is lossless. This is directly applicable: the An model (2.116 GB,
+0.85% PPL) can serve as the draft predictor, and the bank already has a trace to train and
evaluate the predictor offline.
**SliceMoE** (2512.12990): bit-sliced expert caching with mixed precision per expert; under a
<5% miss-rate constraint, caching more low-bit experts beats fewer full-precision ones. Our
bank already stores mixed quant types (IQ2/IQ3/etc.), so the cache could hold more experts at
lower precision for the cold ones.

First experiment (CPU, no engine change): replay the existing bank trace and compute the
cold-byte count under (a) the current plan, (b) visit-aware pinning (the loop-reuse win),
(c) a one-token-lookahead predictor. The simplest exact win is (b); Specter's predictor is
the next step if the trace shows the lookahead is accurate.

## The MoE-specific KV selection: a new scoring signal

**MoEZip** (2610.30206) observes that in MoE models KV eviction changes the *expert routing*,
not just the attention output; it scores contexts by a Fisher-information sensitivity of the
routing distribution combined with attention weights. Our per-key selector failed at 4.4%
output error (QA 20/30), but its scoring is pure attention. A routing-sensitivity term is a
different signal and could reduce the quality loss at the same union. This is a research
build, not a flag; it ranks below OSCAR because it still requires a sparse-read kernel that
we measured as *slower* than dense at 20.8% union.

## Not applicable here

- **HCAttention** (2507.19823) / **A2ATS** (2502.12665): GPU-CPU heterogeneous attention.
  Our PCIe is ~12.6 GB/s; streaming the far KV to the CPU costs more than the GPU read.
- **ThinKV/Kara/DeferKV**: reasoning-model output caches; our workload is a single 500K
  document with a short answer, not long CoT.
- **QuantWM**: video world models.
- **FlashPrefill V2**: prefill-only; our prefill is 152 min but the 50 target is decode.
- **Adaptive DHiSparse** (2610.13708): hierarchical sparse KV with DFlash2/DSpark. This is
  the closest to our speculative branch, but it assumes DFlash2's draft and a host-memory
  KV tier; our exact 4-row pass is not yet a speedup, so it is a later composition.

## Ranked next experiments after this crawl

1. **OSCAR/WUSH 2-bit KV rotation on the 16K dump** (CPU): the only path that can cut the
   5.12 GB term without the selector's quality loss. Kill on the attention-output error.
2. **Visit-aware expert pinning** (CPU trace): exact, ~1.6-2 ms; then Specter's lookahead.
3. **MoEZip routing-aware scoring** (research): only if #1 does not pass.
4. **RotaryQuant packed 3-bit** (engine): if #1 shows the rotation is the missing piece,
   the 3-bit packed path is the lower-risk implementation.
