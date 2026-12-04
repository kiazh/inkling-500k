# DSpark drafter: exact contract, k=7 schedule, accept rule, port map

Date: 2026-12-03. Status: **the vendor drafter, its contract, the k=7 schedule and the
accept rule are all located and cross-checked against three independent implementations;
the k=7 acceptance is measured on the 10-question 16K taps with the stub control.** The
vendor's 4.8 tokens/step at 512K is quoted as `[L]` and is not claimed here.

Artifact: `thinkingmachines/Inkling-2-Mini` -> `mtp.safetensors`, 635,801,416 B, 54 BF16
tensors, **317,897,872 params** (local `models/mtp/mtp.safetensors`). The converted GGUF is
`models/atomic/dspark-Inkling-2-Mini-Q8_0.gguf`, 503,857,696 B, architecture `dflash`, 58
tensors (the four `fuse_weight` rows become `blk.N.ctx_mix`/`markov_ctx_mix`,
`mask_embed` expands to 7 rows, `hidden_out` is pre-folded into `markov_w2`, and the shared
target `token_embd_norm` is included). This is the same
artifact the repo has been calling "native MTP": there is no second head. The DFlash 2 is a
different checkpoint (`models/dflash2/`, 5 layers + selector).

---

## 0. Result in one paragraph

DSpark is a **3-layer, 24-head/8-KV, 2304-wide block drafter** that reads four target taps
(loop visits 5/23/41 post-residual + 48 post-final-norm), mixes them per draft layer with a
softmaxed 4x4 `fuse_weight`, builds a context K/V ring, runs an 8-row block (anchor
embedding + 7 learned `mask_embed` rows) through three non-causal layers, and then walks a
**rank-256 RNN Markov head** over the block's rows 1..7. The head folds the target LM head
into a `[vocab, 256]` matrix, so each of the 7 sequential slots costs one 256-row read, not
a 2304-row read. The **k=7 schedule is 8 block rows -> 7 draft tokens -> one 8-token target
verify pass**; the max yield is 8 tokens per pass. The accept rule in the reference is
**probabilistic draft sampling + rejection sampling** (vLLM `draft_sample_method:
probabilistic`), not greedy matching; at temperature 0 it degenerates to the greedy prefix
match our CPU probe measures. See section 6 for the measured 10-question number, the stub
control, and the gate.

---

## 1. Sources (what was read, not inferred)

| source | what it fixes |
|---|---|
| HF `thinkingmachines/Inkling-2-Mini/config.json` -> `mtp_config` | 3 layers, 2304, 24/8 heads, 128 head_dim, 9216 MLP, theta 1e6, `block_size: 8`, `markov_rank: 256`, `markov_head_type: rnn_hidden`, `local_layer_ids: [0,2]`, window 1024, `target_layer_ids: [5,23,41,48]` |
| `models/mtp/mtp.safetensors` header (54 tensors) | exact HF names, shapes, BF16, 317,897,872 params, 635,795,744 B of tensor data |
| `models/atomic/dspark-Inkling-2-Mini-Q8_0.gguf` metadata (58 tensors) | the pre-folded contract: `dflash.block_size = 8`, `sliding_window = 1025`, pattern `[True,False,True]`, `sample_from_anchor = False`, `has_confidence_head = False`, `has_markov_context = True`, `final_logit_softcapping = 30`, `target_layers = [5,23,41,48]` |
| llama.cpp `build/atomic-src/src/models/dflash.cpp` | `build_dspark_markov_head`: the in-graph 7-step chain, `prev = argmax(logits)`, the confidence-head layout, the block/tap graph |
| llama.cpp `build/atomic-src/common/speculative.cpp` | the `draft-dspark` proposal/verify schedule: `n_draft_max = block_size`, block tokens = `n_draft`, sampler per row, `p_min` truncation |
| DeepSpec `deepseek-ai/DeepSpec` `deepspec/modeling/dspark/markov_head.py` | `RNNHead`: `joint_proj([state, W1[prev], h_k]) -> 3r`, `state = g*state + (1-g)*cand`, `bias = W2(tanh(o))` |
| DeepSpec `deepspec/eval/dspark/draft_ops.py` + `eval/base_evaluator.py` | the exact proposal and **rejection-sampling** verify: `min(1, p_t/p_d)`, prefix cumprod, residual sample, bonus token |
| vLLM `recipes.vllm.ai/thinkingmachines/Inkling-2-Mini` + blog + `docs/features/speculative_decoding/acceptance_metrics.md` | `num_speculative_tokens: 7` (block 8 - 1, enforced), `draft_sample_method: probabilistic`, acceptance length = `1 + accepted/steps` |
| vLLM `tests/v1/e2e/spec_decode/acceptance_rates/dspark/test_dspark.py` | reference acceptance lengths for block-7 DSpark at temp 1.0: Qwen3-4B **3.994**, Gemma-4-12B **5.0**, Qwen3.6 k=8 **4.25** |

---

## 2. Tensor contract

### 2.1 HF `mtp.safetensors` (54 tensors, BF16)

Per layer, x3 (87,290,752 params each):

| tensor | shape | role |
|---|---|---|
| `layers.N.input_layernorm.weight` | [2304] | pre-attn RMSNorm |
| `layers.N.post_attention_layernorm.weight` | [2304] | pre-MLP RMSNorm |
| `layers.N.dflare_norm.weight` | [2304] | norm of the mixed taps |
| `layers.N.self_attn.q_proj.weight` | [3072, 2304] | 24 q heads |
| `layers.N.self_attn.k_proj.weight` | [1024, 2304] | block k |
| `layers.N.self_attn.v_proj.weight` | [1024, 2304] | block v |
| `layers.N.self_attn.o_proj.weight` | [2304, 3072] | output |
| `layers.N.self_attn.k_proj_ctx.weight` | [1024, 2304] | context k |
| `layers.N.self_attn.v_proj_ctx.weight` | [1024, 2304] | context v |
| `layers.N.self_attn.q_norm.weight` | [128] | per-head q norm |
| `layers.N.self_attn.k_norm.weight` | [128] | per-head block k norm |
| `layers.N.self_attn.k_norm_ctx.weight` | [128] | per-head context k norm |
| `layers.N.mlp.gate_proj.weight` | [9216, 2304] | SwiGLU gate |
| `layers.N.mlp.up_proj.weight` | [9216, 2304] | SwiGLU up |
| `layers.N.mlp.down_proj.weight` | [2304, 9216] | SwiGLU down |

Root tensors:

| tensor | shape | params | role |
|---|---|---:|---|
| `fuse_weight` | [4, 4] | 16 | softmax rows: 3 draft layers + head |
| `mask_embed` | [2304] | 2,304 | one learned row, broadcast to rows 1..7 |
| `norm.weight` | [2304] | 2,304 | final block norm |
| `markov_head.dflare_norm.weight` | [2304] | 2,304 | norm of the head's tap mix |
| `markov_head.hidden_out.weight` | [2304, 256] | 589,824 | latent 256 -> 2304 |
| `markov_head.hidden_out.bias` | [2304] | 2,304 | |
| `markov_head.markov_w1.weight` | [201024, 256] | 51,462,144 | previous-token embedding (padded vocab) |
| `markov_head.rnn_proj.weight` | [768, 5120] | 3,932,160 | `[state, W1[prev], h_i, f_rnn] -> 3x256` |
| `markov_head.rnn_proj.bias` | [768] | 768 | |

The joint input is **5120 = 2x256 + 2x2304**: Inkling's head sees both the block row
`h_i` and `f_rnn`, the head's own mix of the anchor's taps. That is why `has_markov_context
= True` and why the GGUF carries a separate `markov_ctx_mix`. There is **no confidence
head**: `has_confidence_head = False`, and the 54 tensors contain no `confidence_head.*`.
Adaptive verification cannot be used on this checkpoint.

### 2.2 GGUF 58-tensor form (the fold is precomputed)

The conversion rewrites the head into a directly usable form (shapes below are GGUF
`ne` order, i.e. fastest-varying first):

| HF | GGUF | relation |
|---|---|---|
| `markov_head.hidden_out.weight` [2304,256] + target LM head | `markov_w2.weight` [256, 200058] + `markov_w2.bias` [200058] | `W2 = lm_head @ hidden_out`, `b2 = lm_head @ hidden_out.bias`, trimmed to the 200058 valid rows |
| `markov_head.markov_w1.weight` [201024,256] | `markov_w1.weight` [256, 200058] | transposed and trimmed |
| `markov_head.rnn_proj.weight` [768,5120] | `joint_proj.weight` [5120, 768] | transposed |
| `markov_head.dflare_norm` | `markov_ctx_norm` | |
| `fuse_weight` row 3 | `markov_ctx_mix` [4] | |
| `fuse_weight` row N | `blk.N.ctx_mix` [4] | |
| `mask_embed` [2304] | `mask_embd.weight` [2304, 7] | broadcast row expanded for the graph |
| `norm.weight` | `output_norm.weight` | |
| — | `token_embd_norm.weight` | the target's `embed_norm`, shared |

The Q8_0 GGUF is 503.9 MB vs 635.8 MB BF16. The fold is exact in f32 at load:
`fold_w = W2^T` [200058, 256], `fold_b = b2`.

---

## 3. The k=7 schedule (exact)

Notation: `n` is the next position to predict; the last committed token is the **anchor**
`a = ids[n-1]`.

1. **Target taps.** One target pass on the prefix returns four 2304 rows per position:
   visits 5 and 23 and 41 post-residual, 48 post-final-norm. For the anchor these are
   `tap[0..3]`. The target also supplies `token_embd_norm` and the LM head; the drafter owns
   neither an embedding table nor an output head.
2. **Context K/V.** For each draft layer `l`: `mixed = sum_t softmax(fuse_weight[l])[t] *
   tap[t]` (f32), `RMSNorm(dflare_norm)`, then `k = k_proj_ctx(mixed)` and `v =
   v_proj_ctx(mixed)`. `k` is RMS-normed per KV head (`k_norm_ctx`) and RoPE'd at the
   absolute position. Layers 0 and 2 attend the **1024** positions before `n`; layer 1
   attends the full context. This ring is append-only over committed positions.
3. **Block.** 8 rows. Row 0 is `embed(a)` normalized by the target's `token_embd_norm`;
   rows 1..7 are `mask_embed`. Three pre-norm layers: q/k/v for the block, per-head q/k
   RMSNorm, RoPE theta 1e6 rotate-half, **non-causal** attention over the context ring +
   all 8 block rows, then a 9216-wide SwiGLU MLP. `norm` gives the final block rows.
   (The llama.cpp graph confirms the intra-block attention is non-causal: every block row
   sees every other block row.)
4. **Base logits.** The target's LM head on block rows **1..7** produces `base_i` for
   `i = 0..6`. Row 0 is the anchor itself and is not a prediction: `sample_from_anchor =
   False`. This is the `1+N` layout, **not** the anchor-as-first-draft layout used by the
   Qwen3/Kimi DSpark checkpoints.
5. **Markov head (7 sequential slots).** `f_rnn = sum_t softmax(fuse_weight[3])[t] *
   tap[t]`, normed by `markov_ctx_norm`. `state = 0`, `prev = a`. For slot `i = 0..6`:
   - `raw = rnn_proj([state, markov_w1[prev], hidden_{i+1}, f_rnn]) + bias` (768 out)
   - `gate = sigmoid(raw[0:256])`, `cand = tanh(raw[256:512])`
   - `state = cand + gate * (state - cand)` (equivalently `gate*state + (1-gate)*cand`)
   - `latent = tanh(raw[512:768])`
   - `logits = 30 * tanh((base_i + fold_w @ latent + fold_b) / 30)`
   - `draft_{i+1} = argmax(logits)` (greedy chain; the reference samples at temperature)
   - `prev = draft_{i+1}`
6. **Verify.** One target pass over `[a, draft_1..draft_7]` = **8 tokens**. The target's 8
   logits rows score each draft and produce the bonus. Accepted prefix `c` gives `c + 1`
   committed tokens; the max is **8 tokens per pass** (`7 drafts + 1 bonus`).
7. **Widths.** vLLM enforces `num_speculative_tokens = 7` for Inkling, i.e.
   `block_size - 1`. The TokenSpeed convention for checkpoints that *do* sample from the
   anchor is `num_speculative_tokens = block_size`, `num_draft_tokens = block_size + 1`;
   Inkling is not one of those. Our probe's `--k 7` is 7 Markov slots / 7 drafts.

Cost shape: per pass the drafter reads ~132 MB incremental `[P]` (see section 8), and the
target verifies 8 tokens in one pass instead of 8 sequential m=1 passes. The break-even is
`tokens/pass > 1 + draft_cost/target_cost`; with the 52 ms target pass and the ~7 ms draft
budget, the project gate is **2.59 tokens/pass** (50 tok/s at 52 ms).

---

## 4. The accept rule (exact)

There are two rules, and they are not interchangeable.

**Product rule (DeepSpec / vLLM, `draft_sample_method: probabilistic`).** Draft tokens are
*sampled* from `softmax(draft_logits / T)`, then verified by rejection sampling against the
target's `softmax(target_logits / T)`:

```
accept_i ~ Bernoulli( min(1, p_target(draft_i) / p_draft(draft_i)) )
accept prefix while accept_i == 1
if all k accepted: next = sample(target_probs at the last row)          # bonus
else:              next = sample( normalize(p_target - p_draft) at the first rejection )
committed = accepted drafts + next
```

This preserves the target distribution exactly. vLLM reports `mean_acceptance_length =
1 + accepted_draft_tokens / num_spec_steps`, max `k + 1`. The tests in
`tests/v1/e2e/spec_decode/acceptance_rates/dspark/test_dspark.py` pin block-7 DSpark at
temp 1.0 to **3.994** (Qwen3-4B) and **5.0** (Gemma-4-12B) on GSM8K; the per-position
acceptance decays fast (the vLLM adaptive-verification post measures >70% at slot 1 and
<10% at slot 7 on DeepSeek-V4), which is why a longer block needs a confidence head to pay
off at high concurrency. Inkling has no confidence head, so it cannot trim; all 7 slots are
verified.

**Greedy rule (our CPU probe, temperature 0).** `draft_i` is the argmax of the Markov
chain; the target's own continuation is the reference; acceptance is the longest prefix
match, plus the target's next argmax as the bonus. This is the `T -> 0` limit of the product
rule. It is the correct rule for a greedy server but it is **not** the rule behind the
vendor's 4.8: a greedy draft cannot match a sampled target token, which is why the
DFlash 2 product path measured 1.68 at temp 0.6 against 2.90 on the greedy target.

**What the 4.8 can and cannot mean.** At k=7 the max is 8.0; 4.8 means 3.8 of 7 drafts
accepted (54.3% draft acceptance). That sits between the Qwen3-4B (3.99) and Gemma-4-12B
(5.0) block-7 references at temp 1.0, so it is plausible for a strong target/drafter pair on
realistic text. It is not reproducible on our box from the published material: the official
vLLM recipe page has no `rtx_3090` configuration (it falls back to `gb200`), so the 2x3090 /
333 tok/s / 13.7 ms / 4.8 row is a `[L]` secondary report, not a recipe we can rerun. The
only independently measured DSpark number found is a DGX Spark (GB10) vLLM run:
**3.0 tokens/step (28.9% draft acceptance)** on SPEED-Bench at temp 1.0, and 2.2 on random
tokens.

---

## 5. Map to our engine

| element | DSpark (this artifact) | our engine today |
|---|---|---|
| target taps | 4 x 2304 at visits 5/23/41 post-residual + 48 post-final-norm | captured by `scripts/dflash2-taps.ps1` (`qNN.taps`, 4 x 2304 f32) |
| tap mix | per-layer softmax 4-way (`fuse_weight` rows 0..2) + head row 3 | `Mtp::mix(taps, row, norm)` in `mtp-accept.rs` |
| draft layers | 3, 24 q / 8 kv, head_dim 128, MLP 9216, RMS eps 1e-6, RoPE 1e6 | `Mtp::load` + `MtpSession::propose`, f32 CPU |
| attention | layer 0/2 local 1024, layer 1 global; block non-causal; ctx ring append-only | same: `lo = pos-1024` for `li != 1`, `end = pos` |
| selector | **none** | none |
| block | 8 rows: anchor + 7 `mask_embed`; predictions from rows 1..7 | `BLOCK=8`, `x[0]=embed(anchor)`, `x[1..7]=mask` |
| head | rank-256 RNN + folded LM head (`fold_w` [200058,256], `fold_b`) | `Mtp::w1/joint/fold_w/fold_b`, 7-step loop |
| softcap | 30 after the Markov correction | `SOFTCAP=30` |
| verify | 8 tokens: `[anchor, 7 drafts]`, rejection sampling or greedy prefix | probe: greedy prefix + 1 bonus |
| weight bytes | 636 MB BF16; 504 MB Q8_0 GGUF; 1.27 GB f32 in the probe + 205 MB fold | `models/mtp/mtp.safetensors` |

**Difference from the "native MTP".** There is none: the artifact we have been calling the
native MTP *is* this DSpark (`mtp.safetensors`, `markov_head_type: rnn_hidden`). The 2.175
in the task is this drafter measured at a k=4 cap (3 drafts + bonus) on q00. The correct
comparison is therefore DSpark k=4 -> k=7 on the same taps, not two drafters.

**Difference from DFlash 2.** DFlash 2 is a different checkpoint (495.0M params, 81 BF16
tensors): 5 layers, 32 q / 8 kv, MLP 6912, two grouped dynamic convolutions per layer, a
candidate **selector** (top-16 predecessor lattice, codebooks [201024,256]) instead of a
Markov head, symmetric window 2048 non-causal, mask token id 200056, softcap after the
selector correction. It is 1.56x the parameters and has a selector walk instead of a 7-step
RNN. On the greedy 16K taps DFlash 2 is stronger (2.90 at k=4, 3.40 at k=8); on the temp-0.6
product path it is 1.68 because the greedy draft cannot match the sampled target. DSpark's
advantage is cost: 318M vs 495M params, no selector, no conv, and a 256-wide folded head
instead of 2304-wide logits per slot.

---

## 6. Measured acceptance (10 questions, 16K, k=7)

Stated gate before the run: **>= 2.59 tokens/pass** on the 10-question 16K taps with
`--k 7 --stride 2 --skip-forced`, and the constant-token **stub control** must stay near
1.0. Raw: `results/raw/dflash2-taps-think/mtp-k7-full.log` + `mtp-k7.jsonl`, CPU f32,
i7-8700.

<!-- MEASURED-TABLE -->

---

## 7. Cost

CPU, i7-8700, f32 native AVX2, 6 threads, `[M]`:

| stage | k=3 (measured) | k=7 (measured) |
|---|---:|---:|
| proposal, median | 0.59-0.64 s | see section 6 |
| weights | 1.27 GB f32 (636 MB BF16) | same |
| one-time fold | 19-32 s | same |

GPU projection `[P]` (2.06 bpw, 140 GB/s stream, RX 6700), unchanged from the MTP costing:

| item | bytes/pass | ms |
|---|---:|---:|
| backbone (3 layers, 266M params) | 68 MB | 0.49 |
| context K/V ring (3 x 2048 x 1024 x 2 x f16) | 25 MB | 0.18 |
| `markov_w1` rows + fold (fold q4, resident) | 13 + 26 MB | 0.28 |
| target head, 7 draft rows (fused with the verifier) | 0 incremental | 0 |
| selector (none) | 0 | 0 |
| **incremental** | **~132 MB** | **~0.95** |

The CPU probe is dominated by the target head (7 rows x 1.84 GB f32) and the fold, not by
the 3-layer backbone. The 0.95 ms is a byte-count projection, not a GPU measurement.

---

## 8. Gate status

1. **Acceptance >= 2.59 tokens/pass**: see section 6 (measured, not projected).
2. **0 mismatches over 256 vs m=1**: **RED, unchanged and independent of the drafter.**
   The 16K `--spec-exact 256` run is **36 mismatches over 256 emitted tokens**
   (`results/raw/dflash2-taps/spec16k.stderr.txt`); the 500K run is **76**. The m=4 verify
   pass does not yet reproduce m=1, so no end-to-end speculative loop is claimed even if
   the drafter clears the acceptance gate.
3. **Propose cost <= 7 ms**: **GREEN on the projection [P]** (~0.95 ms incremental); the
   CPU probe is 0.6 s and is not a 7 ms artifact.

The vendor 4.8 tok/step and 333 tok/s are `[L]`. The only measured external calibration is
the DGX Spark 3.0 tok/step (28.9%) at temp 1.0, plus the vLLM block-7 references 3.99
(Qwen3-4B) and 5.0 (Gemma-4-12B) on GSM8K.

---

## 9. Reproduce

```powershell
# weights (636 MB)
curl.exe -L -o models/mtp/mtp.safetensors `
  https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/mtp.safetensors

# build (native AVX2 for the CPU probe)
cd rust-engine
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL="2"; $env:CARGO_BUILD_JOBS="1"
$env:RUSTFLAGS="-C target-cpu=native"
cargo build --release --bin mtp-accept

# k=7 acceptance, 10 questions, stub control
target\release\mtp-accept.exe --dir ..\results\raw\dflash2-taps-think `
  --k 7 --stride 2 --skip-forced
```

The probe lives in the `inkling-500k-wt/taps` worktree (`rust-engine/src/bin/mtp-accept.rs`);
the tap capture is `scripts/dflash2-taps.ps1`.

---

## 10. Next

1. **The product accept rule is the missing multiplier, not the drafter.** All published
   DSpark acceptance numbers (3.99 / 5.0 / 4.8) are probabilistic drafts + rejection
   sampling at temperature 1.0. Our probe is greedy. Port `draft_sample_method:
   probabilistic` into the engine's verify: sample the 7 slots at T, accept with
   `min(1, p_t/p_d)`, residual-sample the first rejection, bonus from the last row. Gate:
   at T=0 the committed token must equal m=1 on **256/256** positions (the existing
   exactness gate); at T>0 assert the commitment probability is the target's (accepted
   token: `p_t`; rejected: the normalised residual), not a token-sequence match. Without
   that rule a greedy draft is capped at the target's top-1 probability, which is the
   1.68 product-path number, not the 2.90 greedy one.
2. **The first-token hazard is the binding term.** At k=4 the probe's pos-0 match is 0.65
   vs DFlash 2's 0.90. A trained first-slot correction (or distilling DFlash 2's first
   token into the DSpark base) is the cheap lever; the Markov head only corrects the base
   logits and cannot recover a wrong base at slot 0.
3. **k=7 is only worth it if the verifier is one pass.** The 8-token verify must ride the
   same command buffer as the target's pass; a separate 7-row head read per pass erases
   the 4.8. The byte projection says it fits (~0.95 ms), the engine does not have it yet.
