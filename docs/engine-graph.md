# Engine graph: Inkling 2 Mini, one layer to full model

Status: Milestones 1-2 and a complete blk.0 layer (attention + MoE) run from the
GGUF on the RX 6700 and match CPU references built from the same bytes
(2026-11-27, Track E).
This file is the per-op inventory and the exact gap list for Milestones 3+.

## What runs today

```
rust-engine/target/release/layer-test.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --token 1000
```

Chain (all weights from the GGUF, no synthetic matrices):

```
token_embd row 1000 (IQ4_XS, CPU dequant) -> tok_norm RMS (CPU) -> x0 [2304]
GPU: ffn_norm RMS -> router F32 GEMV [128] -> host sigmoid+bias+top-8
GPU: IQ1_S gate_up GEMV (8 experts, 18432 rows) -> x per-expert gate_up scale
GPU: SiTU -> Q2_0 down GEMV (8 experts, 18432 rows) -> x routing weight x down scale -> sum [2304]
```

Also validated in the same run: `q8_0_gemv` on all 1024 rows of `blk.0.attn_k`
and `q6_k_gemv` on all 3072 rows of `blk.0.attn_q`, against f64 CPU dots.

M1 caveats, explicit:

- The attention sublayer is not run. The MoE input is `ffn_norm(tok_norm(embd))`,
  not the model's real blk.0 FFN input (which is a depth mix of the block input and
  the attention output).
- Top-8 selection is host-side from the downloaded router logits. The router GEMV
  is validated; the GPU top-k is not implemented.
- This is a correctness test, not a speed result. GPU chain time was 0.84 ms for
  this one-token slice; no tok/s claim.

Raw output: `results/raw/layer-test/run6.txt`. GPU-vs-CPU checks from that run:

| Stage | n | max_abs | rel (vs peak) | tolerance |
|---|---:|---:|---:|---:|
| ffn_norm | 2304 | 4.77e-7 | 1.43e-7 | 3e-6 |
| router logits | 128 | 5.02e-7 | 1.79e-7 | 5e-3 |
| gate_up raw GEMV | 18432 | 1.16e-2 | 1.05e-7 | 3e-2 |
| situ + gate_up scale | 9216 | 3.03e-6 | 3.28e-7 | 2e-2 |
| down raw GEMV | 18432 | 1.40e-2 | 4.75e-7 | 5e-2 |
| weighted sum + scales | 2304 | 2.04e-6 | 4.01e-7 | 5e-2 |
| gate_up in weight space | 18432 | 5.96e-7 | 1.30e-7 | 2e-5 |
| down in weight space | 18432 | 9.97e-7 | 4.86e-7 | 1e-5 |
| q8_0 GEMV attn_k | 1024 | 4.25e-7 | 1.79e-7 | 1e-2 |
| q6_k GEMV attn_q | 3072 | 8.65e-7 | 3.18e-7 | 3e-2 |

The "raw" errors look large only because the stored IQ1_S/Q2_0 values are scaled
up by 1/per-expert-scale (rows are O(1e4-1e5)); in weight space the same error is
1e-6. CPU dots accumulate in f64, the GPU in f32.

## Dequant layout cross-check against llama.cpp

The engine's block layouts were checked against b12810's own
`dequantize_row_iq1_s`, `q2_0`, `q8_0`, `q6_K`, `iq4_xs` (not against another
copy of the Rust code). Tool: `rust-engine/tools/dequant-ref.c`, linked with
`build/llama-b12810/build-vulkan/ggml/src/ggml-base.a`, run on the exact GGUF
rows dumped by `layer-test --dump`.

| Type | Row | Engine | llama.cpp b12810 |
|---|---|---:|---:|
| IQ1_S | blk.0 gu expert 74 row 0 | dot -1.162023016e4, sum 1.273184375e4 | identical |
| Q2_0 | blk.0 down expert 74 row 0 | dot 3.246689904e3, sum -3.807000000e3 | identical |
| Q8_0 | blk.0 attn_k row 0 | dot -1.536479299e-1, sum -5.155227184e-1 | identical |
| Q6_K | blk.0 attn_q row 0 | dot 7.825012532e-1, sum 3.738163710e-1 | identical |
| IQ4_XS | token_embd token 1000 | sum -1.430352921e2, rms 1.000673817 | identical |

Raw: `results/raw/layer-test/llama-dequant-ref.txt`.

## Two findings that change the engine design

1. **Per-expert `.scale` tensors are required.** Layers 0-19 store
   `ffn_gate_up_exps.scale` and `ffn_down_exps.scale` [128] F32. llama.cpp applies
   them after the expert matmul (`build_lora_mm_id` -> `ggml_mul(res, s)`), not to
   the weights. They are O(4e-5 to 1.6e-4); the stored IQ1_S/Q2_0 values are
   pre-divided by that scale. Ignoring them makes the expert output ~1e4x too
   large. Layers 20-23 have no scale tensors (scale 1.0).
2. **`loop.count = 3`, not 2.** Metadata: `loop.start=6`, `loop.end=18`,
   `loop.count=3`, `gate_rank=64`, `loop.varying=false`. The core layers 6-17 run
   3 times total (pass 0, then two more with loop control), so visits =
   6 + 3*12 + 6 = **48**. The average visit multiplier is still 48/24 = 2x, so the
   handoff's 2x byte correction stands; the "n_passes=2" label in
   `MASTER-HANDOFF.md` is the average, not the metadata value. Flagged for the
   operator; the handoff is not edited here.

## Model constants (from GGUF metadata)

| Key | Value |
|---|---|
| architecture | inkling2_loop |
| block_count | 24 |
| embedding_length | 2304 |
| feed_forward_length | 1152 |
| expert_feed_forward_length | 1152 |
| expert_count / used | 128 / 8 |
| attention heads / kv | 24 / 8 |
| head dim (q,k,v) | 128 |
| context_length | 1,048,576 |
| sliding_window / pattern | 1024; 4 SWA + 1 global per 6-layer block (global at 5,11,17,23) |
| rope.dimension_count | 0 (no RoPE) |
| attention.relative_length / extent | 16 / 1024 |
| qk_clip / relative_clip | 22.627417 / 8.0 |
| log_scale_floor / alpha | 8192 / 0.1 |
| shortconv.l_cache | 4 |
| attn_res.block_size | 6 |
| situ_beta / linear_beta | 4.0 / 25.0 |
| expert_weights_scale | 8.0 |
| final_logit_softcapping | 30.0 |
| rms eps | 1e-6 |
| vocab padded / unpadded | 201024 / 200058 |

## Tensor inventory, blk.0 (the M1 layer)

| Tensor | Type | Dims (ne0,ne1,...) | Role | Engine status |
|---|---|---|---|---|
| token_embd.weight | IQ4_XS | 2304 x 201024 | row lookup, pre-norm | CPU row dequant done; GPU gather+dequant missing |
| token_embd_norm.weight | F32 | 2304 | RMS | CPU done; GPU rmsnorm exists |
| blk.0.attn_norm.weight | F32 | 2304 | RMS (SWA layer) | GPU rmsnorm exists, not wired |
| blk.0.attn_q.weight | Q6_K | 2304 x 3072 | Q proj | `q6_k_gemv` validated |
| blk.0.attn_k.weight | Q8_0 | 2304 x 1024 | K proj | `q8_0_gemv` validated |
| blk.0.attn_v.weight | Q8_0 | 2304 x 1024 | V proj | `q8_0_gemv` validated |
| blk.0.attn_output.weight | Q8_0 | 3072 x 2304 | O proj | kernel exists; 3072-wide input not tested |
| blk.0.attn_gate.weight | Q6_K | 2304 x 3072 | sigmoid gate | kernel exists; sigmoid+mul missing |
| blk.0.attn_rel.weight | Q8_0 | 2304 x 384 | relative-bias query R | kernel exists; clip missing |
| blk.0.attn_rel_bias.weight | F32 | 16 x 1024 | bias table basis | table matmul missing |
| blk.0.attn_rel_clip.weight | F32 | 16 x 24 | R per-head/channel cap | clip missing |
| blk.0.attn_q_clip.weight | F32 | 128 x 24 | Q per-head/channel cap | clip missing |
| blk.0.attn_k_conv.weight | F32 | 4 x 1024 | K 4-tap conv | conv missing |
| blk.0.attn_v_conv.weight | F32 | 4 x 1024 | V 4-tap conv | conv missing |
| blk.0.attn_post_conv.weight | F32 | 4 x 2304 | attn-out 4-tap conv | conv missing |
| blk.0.attn_sink_proj.weight | BF16 | 2304 x 24 | sink logit/head | BF16 GEMV missing |
| blk.0.ffn_norm.weight | F32 | 2304 | RMS | done |
| blk.0.ffn_gate_inp.weight | F32 | 2304 x 128 | router | `f32_gemv` done |
| blk.0.exp_probs_b.bias | F32 | 128 | selection bias | host done; GPU missing |
| blk.0.ffn_gate_up_exps.weight | IQ1_S | 2304 x 2304 x 128 | 8 experts gate+up | done |
| blk.0.ffn_gate_up_exps.scale | F32 | 128 | post-matmul expert scale | applied |
| blk.0.ffn_down_exps.weight | Q2_0 | 1152 x 2304 x 128 | 8 experts down | done |
| blk.0.ffn_down_exps.scale | F32 | 128 | post-matmul expert scale | applied (folded into sum weights) |
| blk.0.ffn_post_conv.weight | F32 | 4 x 2304 | FFN-out 4-tap conv | conv missing |
| blk.0.ffn_res_query.weight | F32 | 2304 | depth-mix query | depth mix missing |

blk.0 is SWA, so it has `attn_norm` and no `attn_res_query` (layer 0 starts the
residual stack), no Q/K/V input norms and no dynamic conv projections. The FFN
depth mix still runs: `mix([inpSA], attn_out, ffn_res_query)`.

## Cross-layer type matrix

Dense attention projections by layer (q, k, v, o, gate, rel). 8=Q8_0, 12=Q4_K,
13=Q5_K, 14=Q6_K, 18=IQ3_XXS. Expert gate/up: 19=IQ1_S, 16=IQ2_XXS, 17=IQ2_XS,
22=IQ2_S. Down: 42=Q2_0, 40=NVFP4.

| Layer | gu | down | q | k | v | o | gate | rel | extra |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 19 | 42 | 14 | 8 | 8 | 8 | 14 | 8 | - |
| 1 | 19 | 42 | 14 | 8 | 8 | 8 | 8 | 8 | resq |
| 2 | 19 | 42 | 14 | 8 | 8 | 8 | 8 | 14 | resq |
| 3 | 19 | 42 | 13 | 8 | 8 | 8 | 8 | 14 | resq |
| 4 | 19 | 42 | 14 | 14 | 8 | 8 | 8 | 8 | resq |
| 5 | 16 | 40 | 14 | 8 | 8 | 8 | 8 | 14 | global: q/k/v inp norms, 3 resq, conv proj |
| 6-10 | mixed | 42/40 | 8/13/14 | 8/14 | 8 | 8 | 8/14 | 8/14 | resq, loop ctrl |
| 11 | 17 | 40 | 8 | 8 | 8 | 8 | 8 | 8 | global + loop ctrl |
| 12-16 | mixed | 42/40 | 8/13/14 | 8/14 | 8 | 8 | 8/14 | 8/14 | resq, loop ctrl |
| 17 | 17 | 40 | 14 | 8 | 8 | 8 | 8 | 8 | global + loop ctrl |
| 18-19 | 16/22 | 40 | 12 | 13 | 8/14 | 13/14 | 12/13 | 14 | resq |
| 20-22 | 22/17 | 42 | 18 | 12 | 13 | 13 | 12 | 12/13 | resq |
| 23 | 22 | 42 | 12 | 13 | 13 | 13 | 12 | 12 | global: q/k/v inp norms, 3 resq, conv proj |

Dense attention type counts: Q8_0 85, Q6_K 26, Q5_K 16, Q4_K 14, IQ3_XXS 3
(144 matrices). Expert `.scale` exists for layers 0-19 only.

## Full-layer op graph and kernel status

Status codes: DONE (runs in layer-test), HAVE (kernel exists, not wired/tested),
MISS (no kernel).

| # | Op | Inputs | Output | Status / gap |
|---:|---|---|---|---|
| 1 | token embed row | token id, IQ4_XS table | x [2304] | CPU DONE; GPU gather+dequant MISS |
| 2 | tok RMS norm | x, tok_norm | x0 | CPU DONE; GPU HAVE (`rmsnorm_f32`) |
| 3 | attention input depth mix | blocks[], cur, attn_res_query | q/k/v inputs | MISS (blk.0 has no attention mix) |
| 4 | RMS norm | input, attn_norm or q/k/v inp norms | normed | HAVE |
| 5 | Q proj | Q6_K 2304x3072 | Q [24x128] | HAVE, validated on the matrix |
| 6 | K proj | Q8_0 2304x1024 | K [8x128] | HAVE, validated on the matrix |
| 7 | V proj | Q8_0 2304x1024 | V [8x128] | HAVE, validated on the matrix |
| 8 | Q clip | Q, attn_q_clip [128,24], cap 22.627 | Q | MISS: per-head per-channel mul + L2 normalize to cap |
| 9 | K clip | K, cap 22.627 | K | MISS: per-head L2 cap |
| 10 | V RMS | V, eps 1e-6 | V | MISS (per-head RMS, no weight) |
| 11 | K conv | K, k_conv [4,1024], state | K | MISS. Token 0: history=0, out=(K + w[3]*K)/sqrt(5) (last tap; ggml_ssm_conv window is [past, cur]) |
| 12 | V conv | V, v_conv, state | V | MISS, same as K |
| 13 | R proj | Q8_0 2304x384 | R [16x24] | HAVE |
| 14 | R clip | R, rel_clip [16,24], cap 8 | R | MISS |
| 15 | rel bias table | pad(rel_bias 16x1024 -> 16x1025), R | [1025 x 24] | MISS (small F32 matmul) |
| 16 | sink proj | BF16 2304x24 | [24] | MISS (BF16 GEMV) |
| 17 | bias fold | table - sink (broadcast) | table | MISS (can fold into table builder) |
| 18 | tau (global only) | pos, floor 8192, alpha 0.1 | tau | MISS; not needed for SWA layers or pos < 8192? tau=1+0.1*log(max(1,(pos+1)/8192)) |
| 19 | Q/R tau mul (global) | Q, R, tau | scaled | MISS |
| 20 | QK^T + bias + scale | Q, K cache, table, sink=0 | logits | partial: `attn_q4` does q4 KV softmax without bias/sink |
| 21 | softmax (zero sink) | logits (+1 zero sink) | probs | partial |
| 22 | PV | probs, V cache | attn out | partial |
| 23 | attn gate | gate GEMV Q6_K, sigmoid | gated out | HAVE GEMV; sigmoid+mul MISS |
| 24 | O proj | Q8_0 3072x2304 | [2304] | HAVE (3072-wide input untested) |
| 25 | attn post conv | O, post_conv [4,2304], state | [2304] | MISS. Token 0: (O + w[3]*O)/sqrt(5) |
| 26 | residual join | inpSA, attn out | cur | MISS (trivial add; block-start layers do not add) |
| 27 | FFN depth mix | blocks[], cur, ffn_res_query | ffn input | MISS (RMS + 2-way softmax mix for blk.0) |
| 28 | FFN RMS | ffn input, ffn_norm | xn | DONE |
| 29 | router | F32 2304x128 | logits [128] | DONE |
| 30 | sigmoid + bias + top-8 | logits, exp_probs_b | ids, weights | host DONE; GPU MISS |
| 31 | weight normalize | 8 sigmoid probs | w, sum=1, x8 | host DONE |
| 32 | gate_up experts | IQ1_S, ids | 8 x 2304 | DONE |
| 33 | expert scale (gu) | gate_up, gu_scale | scaled | DONE (folded into SiTU) |
| 34 | SiTU | gate, up, beta 4, lb 25 | act 8 x 1152 | DONE |
| 35 | down experts | Q2_0, act, ids | 8 x 2304 | DONE |
| 36 | expert scale (down) + route | down, down_scale, weights | sum [2304] | DONE (folded into sum weights) |
| 37 | FFN post conv | moe out, ffn_post_conv, state | [2304] | MISS |
| 38 | residual add | ffn_inp, ffn out | cur | MISS |
| 39 | loop control (visits 2-3 of blk.6-17) | cur, message, msg_query [2304,4], ctrl_down [4608,64], ctrl_gain/forget [64,2304] | mixed cur | MISS: all four control ops |
| 40 | output depth mix | blocks[], cur, output_res_query | [2304] | MISS |
| 41 | output RMS | output_norm | [2304] | HAVE |
| 42 | output head | IQ4_XS 2304x201024 | 200058 logits | MISS (IQ4_XS GEMV, 246 MB read) |
| 43 | logit softcap | logits, 30 | logits | MISS (elementwise) |
| 44 | sample | logits | token | MISS |

Kernel gaps, priority order. Items 1-4 were completed in Milestone 2; the M1
snapshot status column above is kept for history.

1. DONE: per-head L2 clip with channel scale, per-head RMS, sigmoid, BF16 GEMV.
2. DONE for token 0: conv tap 3. The general 4-tap conv with history/dynamic taps
   is still missing.
3. DONE: relative-bias row 0, sink fold, one-key attention, q4_0 KV cache build.
4. Remaining: general multi-key softmax/attention with the bias table, conv state,
   depth mix (2-state for blk.0 FFN), ffn_post_conv + residual add.
5. IQ4_XS GEMV for the output head (and a row gather for embeddings).
6. Top-k on GPU, sampling.

Milestone 3 additionally needs: Q4_K Q5_K IQ3_XXS GEMV, NVFP4 down, loop control,
the two extra core passes, 24 layers, and the 4K attention path with q4 KV.

## Milestone 2: full blk.0 attention sublayer (token 0)

Status: complete (2026-11-27 late). `layer-attn` runs the whole attention sublayer
from real GGUF weights and compares every stage to a CPU reference.

```
rust-engine/target/release/layer-attn.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --token 1000
```

Chain:

```
tok_norm(embd) -> attn_norm RMS -> Q6_K Q, Q8_0 K/V, Q8_0 R, BF16 sink
-> Q clip (channel scale + L2 cap 22.627), K clip, V RMS, R clip (cap 8)
-> K/V conv (token 0: tap 3 only), relative bias row 0 - sink
-> q4_0 KV cache (one key) -> attention (one key + zero sink = sigmoid)
-> attn gate sigmoid mul -> Q8_0 O (3072-wide) -> attn_post_conv (tap 3)
```

Raw: `results/raw/layer-test/attn-run5.txt`.

| Stage | n | max_abs | rel (vs peak) |
|---|---:|---:|---:|
| attn_norm RMS | 2304 | 1.91e-6 | 1.18e-7 |
| Q raw Q6_K | 3072 | 2.86e-6 | 7.23e-7 |
| Q clip | 3072 | 1.19e-6 | 3.43e-7 |
| K raw Q8_0 | 1024 | 6.34e-7 | 1.20e-7 |
| K conv tap 3 | 1024 | 4.77e-7 | 1.80e-7 |
| K clip | 1024 | 7.15e-7 | 2.70e-7 |
| V raw Q8_0 | 1024 | 8.45e-7 | 1.06e-7 |
| V conv tap 3 | 1024 | 1.91e-6 | 9.45e-8 |
| V RMS per head | 1024 | 9.54e-7 | 1.34e-7 |
| R clip | 384 | 9.54e-7 | 1.20e-7 |
| sink BF16 | 24 | 1.31e-6 | 1.50e-7 |
| rel bias row 0 - sink | 24 | 1.27e-6 | 9.88e-8 |
| attention (one key) | 3072 | 4.25e-7 | 6.19e-8 |
| gate Q6_K | 3072 | 3.09e-6 | 3.09e-7 |
| gated attention | 3072 | 4.13e-7 | 3.13e-7 |
| O projection Q8_0 (3072-wide) | 2304 | 1.04e-7 | 1.58e-7 |
| attn_post_conv tap 3 | 2304 | 4.77e-7 | 1.57e-7 |

q4 KV cache: GPU bytes vs a CPU q4_0 build from the downloaded pre-cache K/V are
**identical (0/640 differing bytes for K and V)**. The same bytes also match
llama.cpp's `quantize_row_q4_0_ref` exactly (0 differing d bytes, 0 differing qs
bytes; `results/raw/layer-test/llama-q4-ref.txt`, tool `tools/dequant-ref.c`).

Caveats, all deliberate for token 0:

- One real key plus the zero sink makes softmax a sigmoid. The general softmax
  over many keys is not written yet; the existing `attn_q4` benchmark kernel is
  the starting point for M3.
- The 4-tap conv reduces to tap 3 because history is zero at token 0
  (`ggml_ssm_conv` window = [past 3, current]). No conv state or dynamic taps yet.
- No attention depth mix for blk.0 (layer 0 has no `attn_res_query`). Layers 1+
  need it.
- Q head h uses KV head h/3 (24/8). Verified by the one-key attention match.
- The layer output here stops after `attn_post_conv`; the FFN depth mix, MoE,
  `ffn_post_conv`, and residual add are the next connection step.

New kernels: `head_norm` (clip/RMS per head), `conv_t0`, `q4_build`,
`attn_t0_q4`, `rel_bias_t0`, `bf16_gemv`, `sigmoid_mul`.

## Complete blk.0 layer (attention + MoE)

Status: complete for token 0. `layer-attn --full` connects the attention sublayer
to the FFN with the real depth mix:

```
attn_post_conv -> depth mix([norm(blk input), norm(attn out)], ffn_res_query)
-> ffn_norm RMS -> router F32 -> top-8 -> IQ1_S/SiTU/Q2_0 -> route+scale sum
-> ffn_post_conv (tap 3) -> add(ffn_inp = attn out) -> layer output
```

Raw: `results/raw/layer-test/full-run3.txt`.

| Stage | n | max_abs | rel (vs peak) |
|---|---:|---:|---:|
| ffn depth mix (2 states) | 2304 | 1.91e-6 | 1.46e-7 |
| ffn norm | 2304 | 3.58e-7 | 1.79e-7 |
| router logits | 128 | 4.20e-7 | 8.21e-8 |
| gate_up raw | 18432 | 1.12e-2 | 1.74e-7 |
| SiTU | 9216 | 2.41e-6 | 4.08e-7 |
| down raw | 18432 | 9.80e-3 | 4.61e-7 |
| MoE sum | 2304 | 2.51e-6 | 2.77e-7 |
| ffn_post_conv | 2304 | 1.43e-6 | 1.24e-7 |
| **layer output** | 2304 | **1.43e-6** | **1.22e-7** |

GPU top-8 from the FFN router logits matches the CPU selection exactly
(ids 63, 24, 99, 22, 29, 93, 69, 37 for token 1000; the M1 ids were different
because M1 fed `ffn_norm(x0)` instead of the real depth-mixed FFN input).

Timing: 1.06 ms for the complete layer on the second run (one submit, barriered).
The first run after pipeline creation was 230 ms, so this is shader JIT, not a
steady-state number. No tok/s claim.

Still missing before blk.1 and 24 layers:

- `attn_res_query` depth mix on the attention input for layers 1+ (blk.0 has none).
- General multi-key softmax with the relative-bias table and zero sink; token 0
  used the one-key sigmoid reduction.
- Conv state and the general 4-tap conv; token 0 used tap 3 with zero history.
- Loop control (blk.6-17, visits 2-3), other expert types (IQ2_XXS/XS/S, NVFP4),
  Q4_K/Q5_K/IQ3_XXS dense GEMV, IQ4_XS output head, sampling.

## M3 step 1: multi-key attention, 8 keys, SWA and global

`layer-seq` runs one real layer token by token with a recurrent conv state and a
growing q4_0 KV cache. For each token: norms -> Q/K/V/R/sink/gate -> clips ->
K/V conv with history -> V RMS -> append K/V to the q4 cache -> attention over
keys 0..t with causal mask, SWA window (or global), relative bias, and sink.

```
rust-engine/target/release/layer-seq.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layer 0 --n 8
rust-engine/target/release/layer-seq.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layer 5 --n 8
rust-engine/target/release/layer-seq.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layer 0 --n 8 --window 4
```

blk.0 (SWA, window 1024, 8 tokens), raw
`results/raw/layer-seq/swa-blk0-n8.txt`:

| Stage | n | max_abs | rel peak |
|---|---:|---:|---:|
| attn_norm | 18432 | 1.91e-6 | 9.2e-8 |
| Q raw / K raw / V raw | 24576 / 8192 / 8192 | 2.86e-6 / 1.10e-6 / 9.24e-7 | 4.8e-7 / 1.8e-7 / 1.0e-7 |
| R raw / sink | 3072 / 192 | 1.48e-6 / 1.31e-6 | 1.6e-7 / 1.5e-7 |
| Q clip / R clip | 24576 / 3072 | 1.19e-6 / 1.43e-6 | 2.3e-7 / 1.8e-7 |
| K conv / K clip / V conv / V rms | 8192 each | 7.15e-7 / 9.54e-7 / 3.82e-6 / 1.43e-6 | <=1.5e-7 |
| **attention (8 keys, bias+sink)** | 24576 | **1.39e-6** | **1.5e-7** |
| gate / gated / O | 24576 / 24576 / 18432 | 4.68e-6 / 6.87e-7 / 1.93e-7 | <=4.4e-7 |
| attn out (post conv) | 18432 | 7.15e-7 | 1.9e-7 |

blk.5 (global, window 0, 8 tokens), raw
`results/raw/layer-seq/global-blk5-n8.txt`:

| Stage | n | max_abs | rel peak |
|---|---:|---:|---:|
| q/k/v input norms | 18432 each | 3.82e-6 / 1.91e-6 / 9.54e-7 | <=6.1e-8 |
| Q raw / R raw | 24576 / 3072 | 7.72e-6 / 3.49e-6 | 5.9e-7 / 3.8e-7 |
| dynamic K / V taps | 256 each | 1.24e-6 / 4.13e-7 | 2.0e-7 / 1.4e-7 |
| **attention (8 keys, global)** | 24576 | **4.77e-6** | **5.1e-7** |
| attn out (post conv) | 18432 | 2.29e-5 | 3.4e-7 |

The global layer's larger absolute errors follow its larger activations; relative
to peak they are the same 1e-7..5e-7 class.

Forced-window test (`--window 4`, test only) also passes: attention 1.24e-6, attn
out 7.15e-7, and the output differs from the 1024 window (sum -10.28 vs -12.76),
so the SWA mask is exercised, not just the no-mask path.
Raw: `results/raw/layer-seq/swa-blk0-n8-window4.txt`.

The q4 cache append is byte-exact: every current-key block matches a CPU q4_0
build from the downloaded pre-cache K/V (0 block mismatches, K and V, all 8
tokens). The CPU conv state also matches a direct 4-token window at 0.0 max error
over all 8 tokens, for both the static SWA conv and the dynamic global conv.

Known cap: `attn_multikey` stores per-key scores in 1024 shared floats. A 4096
entry array made this driver fail pipeline creation (`ERROR_UNKNOWN`), so the 4K
graph needs a chunked or online-softmax kernel. 8-key/1024-key correctness is
unaffected.

## M3 step 2: blk.0 -> blk.1 full layer

blk.1 adds the attention-input depth mix. `layer-attn` now accepts `--layer 1`,
`--prev-gpu`, and `--prev-cpu`; the layer output is dumped for chaining.

```
layer-attn ... --full --dump results/raw/layer-seq/pair0
layer-attn ... --full --layer 1 \
  --prev-gpu results/raw/layer-seq/pair0/layer_out_gpu.bin \
  --prev-cpu results/raw/layer-seq/pair0/layer_out_cpu.bin \
  --dump results/raw/layer-seq/pair1
```

Chain per token: blk.0 full layer -> blk.1 attention input mix
`mix([x0, blk0_out], attn_res_query)` -> blk.1 attention -> blk.1 FFN depth mix
`mix([x0, attn_out], ffn_res_query)` -> MoE -> post conv -> residual.

Raw: `results/raw/layer-seq/pair0-layer0.txt`, `pair1-layer1.txt`.

| Stage (blk.1) | n | max_abs | rel peak |
|---|---:|---:|---:|
| attention (one key) | 3072 | 4.24e-7 | 4.9e-8 |
| gated / O / attn_post_conv | 3072 / 2304 / 2304 | 6.22e-7 / 2.47e-7 / 1.43e-6 | <=1.4e-7 |
| ffn depth mix / ffn norm | 2304 each | 1.19e-6 / 7.15e-7 | <=1.3e-7 |
| router logits | 128 | 8.48e-7 | 1.6e-7 |
| gate_up / SiTU / down / MoE | 18432 / 9216 / 18432 / 2304 | 1.42e-2 / 2.17e-6 / 8.96e-3 / 1.77e-6 | raw rel <=4.8e-7 |
| ffn post conv | 2304 | 1.19e-6 | 7.2e-8 |
| **blk.1 layer output** | 2304 | **1.91e-6** | **7.2e-8** |

GPU top-8 for blk.1 matches the CPU selection (111, 92, 45, 93, 47, 59, 115, 37).
The blk.0 layer output used as the GPU input is the committed 1.43e-6 run, so the
final number includes blk.0 error propagation. Conv history is zero at token 0;
the stateful path is the layer-seq test above.

## Visit accounting: 8 global and 40 SWA

Physical global layers are 5, 11, 17, 23. With visits 0-5 once, core 6-17 three
times, and 18-23 once:

- global: 5 (1) + 11 (3) + 17 (3) + 23 (1) = **8**
- SWA: 48 - 8 = **40**

Each visit has its own KV and conv state slot (48 slots); the weight tensors are
shared. The scheduler must set window=0 for the 8 global visits and window=1024
for the 40 SWA visits, and use the per-visit cache slot. `layer-seq --layer 0` and
`--layer 5` validate the two attention modes; the 48-slot scheduler is the next
step.

## M3 step 3: type coverage (partial)

`type-test` runs engine GEMV kernels on real GGUF rows and compares to CPU
dequant/dot references. Command:

```
rust-engine/target/release/type-test.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
```

256 rows per type, raw `results/raw/type-test/iq4xs-iq2.txt`:

| Type | Tensor | max_abs | rel peak | Kernel |
|---|---|---:|---:|---|
| IQ4_XS | output.weight rows 0-255 | 3.18e-7 | 1.67e-7 | new `iq4xs_gemv` |
| IQ2_XXS | blk.5 gate_up expert 0 rows 0-255 | 2.93e-3 | 1.47e-7 | ported vk-bench |
| IQ2_XS | blk.9 gate_up expert 0 rows 0-255 | 7.81e-3 | 2.17e-7 | ported vk-bench |
| IQ2_S | blk.16 gate_up expert 0 rows 0-255 | 1.47e-3 | 1.26e-7 | ported vk-bench |

The IQ2 kernels are the vk-bench shaders; this pass proves they run unchanged on
real GGUF expert slabs in the engine. The IQ4_XS kernel is new; its block layout
(`d`, `scales_h`, `scales_l[4]`, `qs[128]` = 136 B) was checked one-hot against
the CPU dequant before the row runs.

blk.1 needs none of the remaining types; it is fully covered by IQ1_S, Q2_0,
Q6_K, Q8_0, BF16, and F32. Remaining gaps for a 24-layer 4K graph:

- **NVFP4 down** (7 layers, type 40): no kernel. Needs the E4M3 block scales and
  FP4 codebook from `block_nvfp4`. Not attempted in this pass.
- **Q4_K / Q5_K** (layers 18-23 dense, types 12/13): no kernel. Block layouts are
  144 B / 176 B with 6-bit scales; not attempted.
- **IQ3_XXS** (3 q tensors, layers 20-22, type 18): no kernel; needs the
  `iq3xxs_grid` and sign table, not present in the engine tables.
- **Full output head**: only rows 0-255 were run. The full 201024x2304 tensor is
  246 MB; uploading it alongside the resident llama servers was not attempted.
- **Sampling / logit softcap**: not written.

These are exact gaps, not measured failures. The 4K 24-layer graph cannot run
until at least NVFP4 and Q4_K/Q5_K are implemented.

## 48-visit schedule (validated, not yet run)

`visit-plan` mirrors the b12810 `build_arch_graph` slot mapping and validates the
counts without touching the GPU. Raw: `results/raw/visit-plan.txt`.

```
prelude 0..5          slots 0..5          1 visit each
pass 0 core 6..17     slots 6..17         1 visit each
pass 1 core 6..17     slots 24..35        1 visit each
pass 2 core 6..17     slots 36..47        1 visit each
postlude 18..23       slots 18..23        1 visit each
```

Result: **48 visits, 48 unique slots, 8 global, 40 SWA**. Physical layer visit
counts: every core layer 6..17 is visited 3 times; every other layer once.
Weights are shared; each slot owns its KV and conv state, as in
`post_arch_tensors`.

Padded q4 KV budget (engine block = 20 B, K and V):
- 4K: 240.0 MiB across all 48 slots (1280 B/key).
- 500K: 4.82 GiB (8 global slots at 500K keys, 40 SWA slots at 1024 keys).
  The handoff's 4.608 GB uses compact 18-byte blocks; the engine's aligned
  20-byte blocks are 4.82 GiB, about 5% more. At 4K this is irrelevant.

The 4K 24-layer run is **not** attempted. Blockers, all documented above:
NVFP4 down (7 layers), Q4_K/Q5_K (layers 18-23 dense), IQ3_XXS (3 q tensors),
`attn_multikey` scores capped at 1024 keys (4K needs a chunked/online-softmax
kernel), and the full 246 MB output head. The schedule and slot budget are ready;
the graph cannot be correct across all 48 visits until those kernels exist.

## Sampling stub

`sample-stub` defines the logits contract: greedy, temperature softmax, top-k,
top-p, and a deterministic LCG draw. Raw: `results/raw/sample-stub.txt`.

Self-test on logits [1, 3, 2, 0.5, -1]: probs sum 1, greedy=1, top-2=[1,2],
top-p80=[1,2], draw=1. This is CPU-only and not yet connected to the output head;
the head kernel exists (IQ4_XS) but only 256 rows have been validated.

## M4: missing types, 4K attention, full head, 4-layer prefix

### Type kernels (real GGUF rows, 256 rows each)

Raw `results/raw/type-test/all-types.txt`; CPU row0 references match llama.cpp
`dequantize_row_*` exactly (`results/raw/type-test/llama-dequant-ref.txt`).

| Type | Tensor | max_abs | rel peak | Kernel |
|---|---|---:|---:|---|
| NVFP4 | blk.5 down expert 0 | 2.66e-3 | 1.31e-7 | new `nvfp4_gemv` |
| Q4_K | blk.23 attn_q | 4.50e-7 | 2.29e-7 | new `q4k_gemv` |
| Q5_K | blk.23 attn_k | 3.52e-7 | 1.99e-7 | new `q5k_gemv` |
| IQ3_XXS | blk.20 attn_q | 3.37e-7 | 1.87e-7 | new `iq3xxs_gemv` |
| IQ4_XS | output head rows 0-255 | 3.18e-7 | 1.67e-7 | existing |
| IQ2_XXS/XS/S | expert gate/up | 2.93e-3 / 7.81e-3 / 1.47e-3 | 1.3-2.2e-7 | existing |

NVFP4 bandwidth: 49,152 rows (30.4 MiB) per dispatch, 20 dispatches in 14.06 ms
= **45.3 GB/s** (`results/raw/nvfp4-bench.txt`). Q4_K/Q5_K use
the 6-bit scale/min layout; IQ3_XXS uses the 256-entry `iq3xxs_grid` and the
128-byte sign table. `gguf::type_layout` was corrected for types 40 (64/36) and
18 (256/98).

### 4K attention: online softmax

`attn_online` removes the 1024-score shared array. One workgroup per query head,
128 lanes, one barrier-reduction per key, online max/denominator, bias computed on
the fly, sink as an extra logit. Raw `results/raw/attn4k-global.txt`,
`results/raw/attn4k-swa.txt`.

| Case | max_abs | rel | GPU best of 5 |
|---|---:|---:|---:|
| 4096 keys, global | 7.75e-8 | 2.12e-6 | 3.665 ms (5.00 MiB KV) |
| 4096 keys, SWA window 1024 | 1.07e-7 | 1.24e-6 | 2.434 ms |
| 8 tokens, blk.0, online vs CPU | 1.35e-6 | 1.47e-7 | matches the shared kernel |

This is a correctness-grade kernel, not the optimized path: per-key barriers put
it at ~1-2 GB/s vs the 255 GB/s `attn_q4` benchmark. A 48-visit 4K decode needs
roughly 8x3.7 + 40x2.4 = ~125 ms of attention, acceptable for a correctness run,
not for a speed claim.

### Full output head and sampler

`head-test` runs all 201024 rows in 8192-row chunks (no 246 MB resident buffer),
then applies the final logit softcap and samples. Raw `results/raw/head-test.txt`.

- All logits GPU vs CPU: max_abs 7.75e-7, rel 2.84e-7.
- Kernel 0.006 s (40.0 GiB/s), wall 0.235 s including disk/upload/download. The
  first version used one 64-thread workgroup per row with 9 active threads and
  reached 0.9 GiB/s; the 7-rows x 9-blocks layout (63 threads) is 7x faster.
- Greedy 153973; top5 [153973, 76629, 91822, 101431, 182536].
- The input vector is deterministic, so the token id is not a model prediction;
  the head and sampler path are validated. The head kernel is one 64-thread
  workgroup per row with 9 active threads; 0.9 GiB/s is an optimization gap.

### 4-layer prefix (layers 0-3), full graph

`layer-attn` now supports Q5_K (+Q8) for Q, Q6_K rel, and layers 2-3 (SWA, static
conv, 2-state attention-input depth mix). Chained through dumped GPU/CPU layer
outputs. Raw `results/raw/prefix4/layer2.txt`, `layer3.txt`.

| Layer | final max_abs | rel peak | top8 |
|---|---:|---:|---|
| 0 | 1.43e-6 | 1.22e-7 | match |
| 1 | 1.91e-6 | 7.19e-8 | match |
| 2 | 3.82e-6 | 1.06e-7 | match |
| 3 | 3.82e-6 | 6.70e-8 | match |

Layer 3 uses Q5_K for Q; layers 2-3 use Q6_K for the relative-bias projection.
Each layer's GPU chain is 0.96 ms in its own submit; the 4-layer prefix is four
submits with host dumps between them (not yet one graph).

### Remaining 24-layer blockers (exact)

1. General depth mix over 3-5 states and 3 queries for layers 6+; current mix is
   2 states, 1 query.
2. Global layers 5/11/17/23: separate Q/K/V input norms, dynamic conv taps, tau
   (tau=1 below 8192), 3-query attention mix. Only SWA layers are wired.
3. Loop control for core visits 2-3: `msg_query`, `ctrl_down [4608,64]`,
   `ctrl_gain/forget [64,2304]`, concat/RMS/tanh gating. Not implemented.
4. 48-slot KV/conv state manager and a 4K prefill path. `layer-seq` is per-token
   decode; 4096 token loops per visit are not a practical prefill.
5. 24-layer output mix over all block states.

The type coverage, 4K attention kernel, output head, and 4-layer prefix are done.

## Next after M4

The shortest path to a 24-layer 4K run: implement the general depth mix (up to 5
states, 3 queries), the global-layer Q/K/V norm + dynamic conv + tau path, the
loop-control op for core visits 2-3, and a 48-slot KV/conv manager with a batched
4K prefill. The type kernels, 4K online attention, full head, and 4-layer prefix
are ready.

## M5 increment 1: general depth mix and loop control

### General depth mix (`depth_mix.comp`)

Up to 8 states and 3 queries: normalize each state, score against each query,
softmax over states, weighted sum. Validated with 5 real normalized token
embeddings and the real `blk.5.attn_res_query` (3 queries) and
`blk.23.ffn_res_query` (1 query). Raw `results/raw/depth-test.txt`.

| Case | max_abs | rel |
|---|---:|---:|
| 5 states x 3 queries | 2.30e-6 | 1.27e-7 |
| 5 states x 1 query | 2.62e-6 | 1.47e-7 |

### Loop control (`rms_rows.comp`, `control_apply.comp`)

Real `blk.6.loop_q_ctrl_down/gain/forget` weights, cur/message = normalized token
embeddings 1000/1001. Chain: rms_norm([cur;message]) -> ctrl_down [4608,64] ->
ctrl_gain/forget [64,2304] -> `cur - tanh(forget)*cur + tanh(gain)*message`.
Raw `results/raw/control-test.txt`.

| Stage | max_abs | rel |
|---|---:|---:|
| gate RMS | 1.91e-6 | 9.20e-8 |
| down | 4.21e-7 | 1.50e-7 |
| gain raw | 1.68e-6 | 2.05e-7 |
| forget raw | 7.28e-7 | 1.12e-7 |
| control output | 2.08e-6 | 2.32e-7 |

These remove two M5 graph blockers. Still open for M5: the global-layer branch
(separate Q/K/V norms, dynamic conv, 3-query attention mix), IQ2/NVFP4 expert
wiring in the layer runner, 48-slot state manager, batched 4K prefill, fast
attention, and the 24-layer output mix.

## M5 increment 2: K=Q6_K and a 5-layer prefix

`layer-attn` now handles Q6_K K projections (blk.4), in addition to Q8_0. Layer 4
full, chained from the committed layer-3 output:

```
layer-attn --layer 4 --full --prev-gpu prefix4/l3/layer_out_gpu.bin \
  --prev-cpu prefix4/l3/layer_out_cpu.bin
```

Raw `results/raw/prefix6/layer4.txt`.

| Stage | max_abs |
|---|---:|
| K raw (Q6_K, label in the raw log predates the label fix) | 1.08e-6 |
| layer 4 output | **5.72e-6** |

Layers 0-4 now run end-to-end: 1.43e-6, 1.91e-6, 3.82e-6, 3.82e-6, 5.72e-6.
Top-8 matches at every layer. The 5-layer prefix includes IQ1_S/Q2_0 experts and
Q5_K/Q6_K dense projections.

Next edge: blk.5 global attention (3-query mix, separate Q/K/V norms, dynamic
conv) and blk.5 FFN (IQ2_XXS gate/up, NVFP4 down). The general depth mix and loop
control ops are already validated; the remaining work is wiring them into the
layer runner and the 48-slot state manager.

## M6 increment: fast 4K attention with bias/sink

`attn_fast.comp` + `attn_fast_combine.comp`: 4 clusters of 32 lanes per
workgroup, 4 keys in flight, 4 dims per lane, `subgroupClusteredAdd` per key,
online softmax per cluster, bias folded into lane 0's dot, split into 128-key
chunks and combined with the sink. Same 20-byte q4 cache, causal mask, SWA
window, tau and bias table as the correctness kernel.

Raw `results/raw/attn4k-fast-{global,swa,1024,8}.txt`. CPU-vs-GPU:

| Keys / mode | max_abs | best of 5 |
|---|---:|---:|
| 4096 global | 1.53e-8 | **0.252 ms** (20.8 GB/s) |
| 4096 SWA 1024 | 1.87e-8 | **0.192 ms** |
| 1024 global | 2.30e-8 | 0.164 ms |
| 8 global | 1.83e-7 | 0.095 ms |

This is 13-19x faster than the correctness `attn_online` kernel (3.665 ms at
4096 global), but still above the 0.1 ms target (2-2.5x). The remaining cost is
the per-key 4-dim q4 dequant plus clustered reduction; next step is 8 dims per
lane / 16-lane clusters or vectorized q4 loads. The graph is not yet wired to
this kernel.

## Still open for M6

- blk.5 global layer full (attention + IQ2_XXS/NVFP4 FFN).
- 48-slot KV/conv state manager.
- Batched 4K prefill (per-token path only).
- 24-layer output mix and the 48-visit loop; first full-graph number.

## M6 increment 2: blk.5 global layer and an 18-layer pass-0 chain

`layer-attn` now supports:
- blk.5 global attention: 3-query depth mix, separate Q/K/V input norms, dynamic K/V conv taps (1/3 scale), global window, tau=1 below 8192.
- IQ2_XXS / IQ2_XS / IQ2_S gate/up and NVFP4 down in the full layer.
- General depth mix over 2-5 block states (x0 + block starts + cur).
- Q6_K K projections, Q5_K/Q8 Q, Q6_K/Q8 rel, Q8 gate, Q6/Q8/Q5/Q4/IQ3 kernels.

Validation, one token, chained through dumped layer outputs:

| Layer | Kind | layer-out max_abs |
|---|---|---|
| 0-4 | SWA | 1.43 / 1.91 / 3.82 / 3.82 / 5.72e-6 |
| 5 | global, IQ2_XXS+NVFP4 | **5.72e-6** |
| 6 | SWA (block start) | 8.58e-6 |
| 7 | SWA, 3-state mix | 2.86e-6 |
| 8 | SWA, NVFP4 down | 1.53e-5 |
| 9 | SWA, NVFP4 down | 1.81e-5 |
| 10 | SWA | 1.38e-5 |
| 11 | global | 1.91e-5 |
| 12 | SWA, Q6 gate | 1.43e-6 |
| 13 | SWA, 4-state mix | 1.91e-6 |
| 14 | SWA | 1.55e-6 |
| 15 | SWA, K Q6 | 5.72e-6 |
| 16 | SWA, Q Q5 | 1.38e-5 |
| 17 | global | **1.91e-5** |

Top-8 matches at every layer. Raw: `results/raw/prefix6/layer5.txt`,
`results/raw/prefix18/layer{6..17}.txt`. Per-layer GPU chain ~0.96 ms in its own
submit; 18 layers ~17 ms GPU, host/pipeline overhead ~7 s across the 18
processes. This is the **pass-0** path only; the model's loop control for passes
1-2 is not wired.

First failing edge: **layer 18**. Its dense matrix is Q4_K Q, Q5_K K, Q6_K O,
Q5_K gate, Q6_K rel. The kernels exist (Q4_K/Q5_K/Q6_K validated), but the layer
runner's Q/K/O/gate type branches stop at Q6_K/Q5_K/Q8. Layer 18 is the exact
next piece; layers 19-23 add more combinations (Q6_K V, Q5_K O, Q4_K gate/rel,
IQ3_XXS Q for 20-22).

Still open: per-slot KV/conv manager, loop control integration, output mix, and
the final 24-layer/48-visit number.

## M6 increment 3: 24-layer pass-0 depth graph

All 24 physical layers now run end-to-end for one token, in order 0..23, chained
through dumped layer outputs. This is a **depth validation**, not the model's
48-visit order: the true graph runs the core layers 6-17 three times with loop
control, then the postlude 18-23 after the last core pass.

| Layer range | Result |
|---|---|
| 0-4 | 1.43 / 1.91 / 3.82 / 3.82 / 5.72e-6 |
| 5 global | 5.72e-6 |
| 6-9 | 8.58 / 2.86 / 15.26 / 18.12e-6 |
| 10-13 | 13.83 / 19.07 / 1.43 / 1.91e-6 |
| 14-17 | 1.55 / 5.72 / 13.83 / 19.07e-6 |
| 18-19 | 2.86 / 2.56e-6 |
| 20-23 | 5.13 / 10.01 / 13.71 / **36.24e-6** |

Top-8 matches at every layer. Per-layer GPU chain 0.83-1.76 ms; 24 layers ~25 ms
GPU across 24 separate submits, host/pipeline overhead ~10 s across 24 processes.
Raw: `results/raw/prefix18/layer{6..23}.txt`, `results/raw/prefix6/layer5.txt`.

This run includes all dense/expert type combinations in layers 0-23: Q4_K/Q5_K/
Q6_K/Q8_0/IQ3_XXS projections, IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S gate/up, Q2_0/NVFP4
down, and global layers 5/11/17/23 with 3-query mixes and dynamic conv. Layers
20-23 correctly use unit expert scales (no `.scale` tensors).

The true-model edges that remain:

1. Loop control for core passes 1-2: `mix(bank, bank_out, msg_query)` and the
   per-visit control of Q/K/V/FFN inputs. The control op itself validates at
   2.08e-6, but is not wired into the 3-pass loop.
2. Per-visit KV/conv slots (48 slots; core layers 6-17 have 3 slots each).
3. Output mix over `[x0, blk5, blk11, blk17, cur]`, output_norm, head, softcap,
   sampler. The depth mix/head kernels exist; the pass-0 hidden state is ready.
4. The postlude layers 18-23 must run after the last core pass, not after pass 0.

## M8 increment: pass-1 message mix

`mix(bank, bank_out, msg_query)` with bank = [blk5, blk11, blk17] and
bank_out = blk23 pass-0 output, 4 queries. CPU-vs-GPU on the real vectors and the
real `blk.6.loop_msg_query`:

**4 states x 4 queries: max_abs 2.50e-6, rel 1.74e-7.**
Raw `results/raw/depth-msg-mix.txt`.

The control op for one Q message is already validated at 2.08e-6
(`results/raw/control-test.txt`). The remaining edge is not a kernel: the layer
runner does not yet apply control to all three Q/K/V inputs and the FFN input,
then run the 48 per-visit slots in the true pass order (prelude, pass0 core,
pass1 core, pass2 core, postlude) in one process. The 24 physical layers pass 0
at 36.24e-6, but that is not the model's 48-visit order.

## What remains for the true 48-visit graph

1. Per-input Q/K/V/FFN control in the layer runner (cur = depth-mixed input,
   message = one of the 4 msg_query outputs; rms/concat -> ctrl_down ->
   gain/forget -> `cur - tanh(f)cur + tanh(g)msg`).
2. 48 per-visit KV/conv slots (core 6-17 three slots each), one sequence.
3. Single-process 48-visit loop and output mix over
   `[x0, blk5, blk11, blk17, cur]`, output_norm, full head, softcap, sampler.
4. Then a real GPU chain ms/token and tok/s. No 40/50 claim yet.

## M9 status: blk.6 pass 1 gate not reached

The layer runner still has one attention input (or three from a single depth mix)
and one FFN input. It cannot apply the control op separately to Q, K, V and FFN,
which is required for pass 1 core layers.

Validated pieces:
- Pass-1 message mix (`bank=[l5,l11,l17]`, `bank_out=l23`, `msg_query`):
  **2.50e-6** max abs, 1.74e-7 rel. Raw `results/raw/depth-msg-mix.txt`.
- Control op with real blk.6 weights: **2.08e-6** output.
  Raw `results/raw/control-test.txt`.
- Deepest full-depth number remains pass-0 layer 23: **36.24e-6**
  (rel 1.34e-6), top-8 match. This is not the 48-visit order.

There is no blk.6 pass-1 layer number because the runner bails before executing a
controlled layer. The first failing edge is the per-input control path, not a
kernel: the message mix and control op both pass individually.

Still required for the true graph:
1. Apply control to Q, K, V and FFN inputs in the layer runner; validate blk.6
   pass 1 against CPU.
2. Extend to core 6-17 pass 1 and pass 2 with per-visit KV/conv slots.
3. Single-process order: prelude 0-5, pass 0/1/2 core, postlude 18-23.
4. Output mix/head/softcap/sampler, then a process-local tok/s.

No 40/50 claim and no 48-visit tok/s.

## M9 correctness fixes before the 48-visit run

Three model-fidelity fixes, all taken from `inkling2.cpp`:

1. **Ordinary residual join.** For non-block-start layers the reference sets
   `cur = inpSA + attn_out` before the FFN mix, and the layer output is
   `inpSA + attn_out + ffn_out`. The runner mixed and returned
   `attn_out + ffn_out` only. Fixed in both the CPU reference and the GPU path
   (`add.comp`); blk.1 with the residual passes at **3.82e-6**, top-8 exact.
2. **Block-start FFN mix.** At `ip % 6 == 0` (layers 6/12/18) the just-pushed
   `inpSA` is part of `blocks`, so the FFN mix is
   `[x0, prior block states, inpSA, cur]`, not `[x0, cur]`. Fixed; the old
   layer-6 output (8.58e-6 against the old reference) had the wrong top-8.
3. **Transfer barrier.** `Gpu::barrier` fenced only COMPUTE->COMPUTE. The
   buffer copies feeding the depth-mix and control kernels are TRANSFER ops,
   so the dependency was missing. The same blk.8 pass-1 run flipped between
   9.8e-6 and 1.2e-1 before the fix; two identical runs now give 9.775e-6.

The M7 pass-0 layer numbers >= 6 were measured against a CPU reference that
shared fixes 1 and 2, so they are superseded. The 48-visit order is being
re-run on the corrected stream.

## M9 control gate: blk.6 pass 1

`mix(bank=[p0 l17, p0 l11], msg_query)` -> 4 messages, then control on Q/K/V
and FFN with the real `blk.6.loop_*_ctrl_*` weights:

| stage | n | max_abs | rel |
|---|---:|---:|---:|
| messages (4) | 2304 each | 6.68e-6 | 4.3e-7 |
| ctrl q / k / v | 2304 each | 9.54e-6 | 9.6e-7 |
| ffn control | 2304 | 9.54e-6 | 3.8e-7 |
| **blk.6 pass-1 layer out** | 2304 | **3.82e-6** | **3.9e-7** |

Top-8 exact. Raw `results/raw/m9/p1/layer6.txt`. This validates the control
path; the layer number will be re-measured with the corrected prelude/bank.

## M9 result: 48-visit order runs, 52.31 ms GPU-chain sum

The true visit order now runs end to end for one token, one chained process per
visit: prelude 0-5, core 6-17 pass 0, core 6-17 pass 1, core 6-17 pass 2,
postlude 18-23. All 48 CPU-vs-GPU layer checks pass; top-8 matches at every
visit. Raw: `results/raw/m9r/visit_*.txt`.

| stage | visits | worst layer-out max_abs |
|---|---:|---:|
| prelude 0-5 | 6 | 3.05e-5 (l5) |
| pass 0 core 6-17 | 12 | 6.10e-5 (l11) |
| pass 1 core 6-17 | 12 | 3.05e-5 (l11) |
| pass 2 core 6-17 | 12 | 2.29e-5 (l11) |
| postlude 18-23 | 6 | 2.29e-5 (l23) |

The per-visit `gpu chain` times sum to **52.31 ms** across 48 submits. That is
GPU work, not a tok/s number: the visits are 48 processes and 48 submits, and
host/process overhead dominates. The true single-process command buffer is not
built yet.

## Output mix and head

`mix([x0, l5, p2_l11, p2_l17, post_l23], output_res_query)` -> output_norm ->
201024-row IQ4_XS head -> softcap 30:

- head CPU-vs-GPU: max_abs 6.68e-6 (2.76e-7 rel), 36.4 GiB/s kernel, 0.247 s wall
- greedy **149877** (" de"), top5 149877, 1513, 3282, 272, 1287
- logits 20.0516, 20.0276, 19.7489, 19.6926, 19.5949

Raw `results/raw/m9r/head.txt`, `results/raw/m9r/final_norm.bin`.

## First failing edge: prelude vs llama.cpp

llama.cpp on the same GGUF and the same token 1000 ("fin") gives greedy
**1513** ("tech"), top5 1513, 149877, 272, 3282, 1287, logprobs
-2.8397 / -2.8892 / -3.2017 / -3.4586 / -3.6252. The top-5 set matches; the
order does not (our top-2 gap is 0.024 logits in favor of " de", llama.cpp has
"tech" ahead by 0.0495).

The final norm output differs: max_abs 5.14, rel 0.144, cosine 0.99059.
Bisecting with `INKLING_PRELUDE_ONLY=1` (layers 0-5 only) still differs:
max_abs 6.19, rel 0.113, cosine 0.99778. So the first divergence is inside the
prelude, not the loop passes, the postlude, the output mix, or the head.

## M9 fix: global dynamic conv tap index

The dynamic K/V conv for global layers (5/11/17/23) indexed the per-head taps
as `dyn[head]`; the model reshapes the projection as `[n_conv, n_heads]`, so the
current-token tap is `dyn[4*head]`. Fixed in `conv_t0_dyn.comp` and the CPU
reference. This was the first prelude divergence.

| check | before fix | after fix |
|---|---:|---:|
| prelude output norm vs llama.cpp, max_abs | 6.19 | **0.704** |
| prelude cosine | 0.99778 | **0.99982** |
| final norm vs llama.cpp, max_abs | 5.14 | **1.14** |
| final cosine | 0.99059 | **0.99737** |

The 48 visits still all pass (worst layer-out 6.87e-5). Output head on the
corrected state: greedy 149877, top5 149877, 272, 1513, 257, 1287. llama.cpp
same token: greedy 1513, top5 1513, 149877, 272, 3282, 1287. Still a near-tie
ordering difference; top-1 is not matched.

Raw: `results/raw/m9r2/` (48 visits), `results/raw/m9r2/head.txt`,
`results/raw/m9r/ref-embedding.json` (llama.cpp reference). The m9r2 GPU-chain
sum is 305 ms, measured while another track was using the GPU; it is not a
valid timing.

## M9 reference bisection (llama.cpp, same GGUF, token 1000)

I added env-gated `INKLING_STOP_PASS` to the local llama.cpp loop graph and
compared the output-norm at each stage against the Rust graph:

| stage | states in the output mix | max_abs | cosine |
|---|---|---:|---:|
| prelude 0-5 | x0, l5 | 0.704 | 0.99982 |
| pass 0 core | x0, l5, p0_l11, p0_l17 | 0.392 | 0.99978 |
| pass 1 core | x0, l5, p1_l11, p1_l17 | 0.994 | 0.99897 |
| final 48 visits | x0, l5, p2_l11, p2_l17, post_l23 | 1.14 | 0.99737 |

The first measurable drift beyond the prelude is **pass 1** (the loop-control
path); pass 0 is essentially the prelude error plus a little. The final top-1
still differs:

| | greedy | top5 |
|---|---|---|
| Rust | **149877** (" de") | 149877, 272, 1513, 257, 1287 |
| llama.cpp | **1513** ("tech") | 1513, 149877, 272, 3282, 1287 |

Rust logits 19.6454 / 19.5406 / 19.3579 / 18.9224 / 18.8814; llama.cpp
logprobs -2.8397 / -2.8892 / -3.2017 / -3.4586 / -3.6252. The expert-selection
margins on the prelude/core are 1e-4..1e-2, so a 0.1% hidden-state difference
can flip the 8th expert and explain most of the remaining gap.

## Timing

The clean 48-visit GPU-chain sum from `results/raw/m9r` is **52.31 ms**
(48 submits, avg 1.09 ms, min 0.85, max 1.47). The dynamic-tap fix changes one
index only, so the kernel sequence cost is unchanged. The `m9r2` re-run was
contended by Track G and its 171-305 ms sums are not timings.

This is **not** a tok/s number: the visits are 48 processes and 48 submits.
The single-process command-buffer runner is not landed; the exact edge is the
one-layer-per-process layer runner, which needs the layer body extracted and
per-visit buffers/pipelines kept alive. No 40/50 claim.

## Why the 48 visits are still 48 submits

Each visit computes the router logits on the GPU, downloads 128 floats, selects
the top-8 experts on the host, and uploads those 8 experts' gate/up and down
rows before the FFN can run. That host round-trip and the per-visit weight
upload are why the runner cannot record all 48 visits into one command buffer.
The existing offset kernels (`nvfp4_gemv_off`, `q2_0_gemv_off`) take a fixed
expert offset; a single-command-buffer graph needs GPU-side top-8 and a dynamic
expert-offset GEMV (llama.cpp's `mul_mat_id` role). The measured 52.31 ms is
therefore the sum of 48 submits, not a tok/s.

## M10: GPU router and dynamic expert offsets

`router_top8.comp` reads the 128 router logits, the selection bias, and the full
per-expert gate_up/down scales, then writes ids, gate_up scales, and effective
down weights to device buffers. No logits download.

Dynamic expert kernels read the expert id from that buffer and compute the
offset into the full repacked expert tensor on device:

- `iq1s_gemv_dyn`, `iq2xxs_gemv_dyn`, `iq2xs_gemv_dyn`, `iq2s_gemv_dyn`
  (gate/up, grid y = 8 expert slots)
- `q2_0_gemv_dyn`, `nvfp4_gemv_dyn` (down, grid y = 8 expert slots)

CPU-vs-GPU with the real router output:

| layer | expert types | router ids | gate/up max_abs | down max_abs | layer out |
|---|---|---|---:|---:|---:|
| 0 | IQ1_S + Q2_0 | exact | 1.22e-2 | 1.09e-2 | **2.86e-6** |
| 5 | IQ2_XXS + NVFP4 | exact | 1.74e-2 | 9.46e-3 | **7.63e-6** |
| 11 | IQ2_XS + NVFP4 | exact | 8.31e-3 | 1.23e-2 | **1.53e-5** |
| 16 | IQ2_S + Q2_0 | exact | 1.60e-2 | 1.27e-2 | **7.63e-6** |
| 6 pass 1 | IQ1_S + Q2_0 + control | exact | 8.59e-3 | — | **4.77e-6** |

The full 48-visit chain with `--gpu-route` passes **48/48**; the final l23
output matches the host-routed path at **2.29e-5** max_abs (2.88e-7 rel).
The routed GPU-chain sum is **65.60 ms across 48 submits** — still not a tok/s.

## Remaining M10 edge: one command buffer

All 24 physical-layer weight sets must be resident to record 48 visits without
a host round-trip. Repacked sizes: gate/up 4.42 GB, down 3.14 GB, dense 0.75 GB,
output head 0.25 GB, **7.97 GiB total**. The device-local heap budget is
**9.21 GiB**, leaving about 1.2 GiB for activations, so residency fits. The
current runner still creates its buffers/pipelines per visit and submits once
per layer; a one-command-buffer runner needs a persistent weight cache keyed by
physical layer plus a reusable activation/barrier plan. That is the exact next
edge, not a memory or kernel failure.

## M11: one process, one command buffer

`graph48` builds all 24 physical layers (7.97 GiB repacked: gate/up 4.42 GB,
down 3.14 GB, dense 0.75 GB, head 0.25 GB), one reusable activation set, and
records the full order into one command buffer:

prelude 0-5 -> core 6-17 pass 0/1/2 -> postlude 18-23 -> output mix ->
output_norm -> 201024-row IQ4_XS head -> softcap -> argmax.

First process-local run:

| stage | ms |
|---|---:|
| record | 1.91 |
| GPU (submit + wait) | 40.89 |
| total | **42.79** |
| tok/s | **23.37** |

token 149877, top5 149877, 272, 1513, 3282, 916.

This run had a plan bug: at l12 the attention extras included `p0l11` **and**
the FFN block push added it again (duplicate state). Fixed: l12 attention extras
are `[prelude]` only; the FFN adds `prev`. Single-visit l12 now matches a
correctly-parameterized host l12 at **9.54e-7**.

The old host 48-visit reference had the mirror bug at l18: `p2l17` was passed
as an attention extra **and** as `prev`. The corrected l18 single visit matches
the corrected host at **9.54e-7**; the corrected postlude gives the same token
149877 and top5 149877, 272, 1513, 3282, 916 as the one-buffer run.

The 42.79 ms is therefore pre-fix. The corrected one-buffer re-run is pending an
idle AMD window: Track I/J holds 8.51 GB of the 10 GB card. No final tok/s claim
until that run lands.

## M11 timing breakdown

| | ms |
|---|---:|
| one-buffer record | 1.91 |
| one-buffer GPU (48 visits + output mix/norm/head/softcap/argmax) | 40.89 |
| one-buffer total | **42.79** |
| one-buffer tok/s | **23.37** |
| 48-submit GPU-routed layers only | 65.60 |

The one-buffer run removes about **22.8 ms** of process/submit overhead (35%)
versus the 48-submit chain, and the 40.89 ms GPU time includes the head that the
65.60 ms chain did not. This is the measured one-buffer number. It was taken
before the l12/l18 plan fix; those two plan fixes change only the depth-mix
state count (no extra dispatches) and are validated at 9.54e-7 each against
correctly-parameterized host layers. A full corrected-plan re-run is still
blocked by Track I/J's 8.51 GB resident server.
## M12: instrumentation and kernel occupancy

Vulkan timestamp queries are wired into `graph48` (`--profile`): 12 timestamps
per visit around depth/control, attention, FFN mix/control, gate/up+SiTU,
down+weighted sum, FFN post+add, plus output mix/norm and head/softcap/argmax.

Kernel changes (correctness validated against the host path):

| kernel | change | correctness |
|---|---|---|
| IQ4_XS head | 28 rows / 256 threads, x in shared memory | max_abs 7.7e-7 |
| IQ1_S gate/up | 28 rows / 256 threads, shared x | l0 exact |
| IQ2_XXS/XS/S gate/up | 112 rows (56 pairs) / 512 threads, shared x | l5 7.6e-6 |
| Q2_0 / NVFP4 down | 14 rows / 256 threads, shared x | l0 exact, l5 7.6e-6 |

The old NVFP4 down kernel used one row per 64-thread workgroup with only 18
active threads; the new one uses 14 rows per 256-thread workgroup.

Measured head ceiling on AMD (back-to-back, same conditions):

| kernel | GiB/s | ms/token |
|---|---:|---:|
| old 7-row/64-thread | 35.5 | 0.006 |
| fast 28-row/256-thread | **40.2** | 0.006 |
| fast2 56-row/512-thread + table | slower on Intel, rejected | — |

100+ GiB/s was not reached. The head is instruction-bound on the nibble
dequant, not bandwidth-bound; 40 GiB/s is the measured ceiling for this design.

## Blocker for the rerun

The 500K Track I server holds **9.14 GB local + 1.71 GB shared** of the 10 GB
card. The one-buffer graph needs **7.97 GiB** and cannot coexist. A single-layer
profile (one layer, ~0.3 GB) queued behind the server and returned no timestamp
results after 10 minutes, so it was stopped rather than disturbing the 500K run.
No new full-graph tok/s is measured; the M11 one-buffer number **23.37 tok/s**
stands, and no 30+ claim is made.
## M12 dense attempt and byte split

The dense projections are the largest traffic: per token, dense 1302 MB,
expert gate/up 544 MB, expert down 376 MB, head 246 MB (total 2468 MB, so dense
is 53%). I built Q4_K/Q5_K/Q6_K fast kernels (28 rows / 256 threads, shared x)
and Q8_0 variants (3 rows / 2 rows). They compiled but layer 0 came out
max_abs 1.317 (11.2% rel) against the host; the old dense path is exact. The
fast dense wiring was reverted. That is the first failing edge: dense fast
mapping, not a measured bandwidth ceiling. The fast head and expert kernels
remain in the graph and are validated.

Measured head ceiling: 40.2 GiB/s (28 rows / 256 threads) vs 35.5 GiB/s old,
back-to-back on AMD. 100+ GiB/s was not reached; the head is instruction-bound
on the nibble dequant. fast2 (56 rows/512 threads, table in storage) was slower
and rejected.
## M13: dense fast path fixed

Root cause of the 11.2% layer-0 error: the fast dense kernels staged only
`x[2304]` in shared memory, but the O projection input is **3072** wide. The
K-type O projection also has 12 blocks, so 28 rows overflow a 256-thread
workgroup; it needs 21 rows.

Fixes:
- shared x is 3072 and the load length is `n_blocks * 256` (K types) or
  `n_blocks * 32` (Q8_0).
- K-type O uses 21 rows / 256 threads; Q8_0 O uses 2 rows / 256 threads.

`dense-diff` on real GGUF rows, old vs fast:

| tensor | type | blocks | max_abs |
|---|---|---:|---:|
| blk.0.attn_q | Q6_K | 9 | 1.19e-7 |
| blk.0.attn_k | Q8_0 | 72 | 3.58e-7 |
| blk.0.attn_output | Q8_0 | 96 | 2.38e-7 |
| blk.0.attn_rel | Q8_0 | 72 | 4.77e-7 |
| blk.18.attn_q | Q4_K | 9 | 1.19e-7 |
| blk.18.attn_k | Q5_K | 9 | 1.19e-7 |
| blk.18.attn_output | Q6_K | 12 | 1.19e-7 |
| blk.19.attn_output | Q5_K | 12 | 1.19e-7 |

End-to-end with all fast dense + fast experts:
- layer 0: **1.67e-6** vs host
- layer 18 (21-row K-O): **1.91e-6** vs corrected host

Occupancy for the K dense projections goes from 9 active threads per 64-thread
workgroup to 252 of 256; Q8 k/v/r uses 3 rows, Q8 O 2 rows.

The full one-buffer rerun and timestamp profile are still blocked: Track I's
500K server holds 8.51 GB local of the 10 GB card and the graph needs 7.97 GiB.
No new tok/s is claimed.
## M13 dense timing under GPU contention

Single-layer old-vs-fast GPU times, back-to-back while the 500K server held the
card (minimum of 3):

| layer | old dense | fast dense | change |
|---|---:|---:|---:|
| 0 | 0.815 ms | 0.762 ms | -6.5% |
| 18 (Q6_K O) | 1.039 ms | 1.030 ms | ~0% |

The server time-slices the GPU, so individual samples ranged from <1 ms to
33 ms; these are the minima, not a clean benchmark. The dense fast path is
correct (8 shapes <=4.8e-7, layer 0 1.67e-6, layer 18 1.91e-6) but the isolated
layer gain is small/within noise. A full-graph rerun is still required to know
the real dense speedup.

The 500K server remains at 98,304 tokens and 8.51 GB local. The one-buffer
graph needs 7.97 GiB, so it cannot run concurrently. No new tok/s.
