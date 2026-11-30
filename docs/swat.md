# SwaT (arXiv 2610.15095): the learned part is a translator, not a codec; the compaction part is training-free and beats us

Status: literature extraction + arithmetic, no GPU, 2026-11-30.
Sources read in full: arXiv 2610.15095v1 (HTML, incl. Appendices A-G) and its compaction
reference arXiv 2602.16284v2 (Attention Matching, "AM"), which the paper's own numbers
depend on. Section numbers below are SwaT's unless marked AM.

## Verdict

1. **The paper contains no evidence that a small learned map compresses KV.** SwaT's learned
   component emits one cache entry *per receiver token in every layer* (S3, "Cache outputs").
   It is a cross-family **translator** at full length; every byte of compression in their
   pipeline comes from AM, which is **training-free, per-context, closed-form**. The
   product is multi-agent; the method that touches our binding term is AM.
2. **AM is materially stronger than our selector**, and it is not learned: 5% of the cache
   keeps **93.7%** of full-context QASPER F1 and **91.3%** of LongBench-v2 accuracy
   (AM Tables 1-2). Our frontier is 11.34% union at 4.41% output error. Their operating
   point is ~2.3x more aggressive than ours at plausibly comparable quality. That is the
   useful result in this paper for us.
3. **Three AM mechanisms are missing from our codec, and one of them we have already
   half-discovered.** We fit a single global shrinkage `lambda=1.4` on the tail mean and
   measured it as the win (`docs/refinekv-port.md` S3, item 5). AM fits **one free scalar
   per retained key** (`beta`, NNLS) plus a **least-squares refit of V** (`C_v`) on the same
   selected keys. Our `lambda` is the 1-parameter degenerate case of their `beta`. That is
   independent corroboration that the fitted-value/fitted-bias family works on our data.
4. **No rank, width or depth sweep exists anywhere in the paper.** Table 18 is the only
   numeric ablation and it ablates *objectives and token alignment*, not capacity. Their
   adapter is ~300M params (600 MB bf16 = **23% of our 2.62 GB cache**) and nothing shows a
   smaller one would do. "A tiny adapter suffices" is *not* in this paper; it is neither
   shown nor excluded.
5. **The budget is not portable.** 24k of their 29k steps are next-token loss *through the
   frozen receiver*. We cannot backprop through a 26B MoE on a 10 GB card at all, so the
   only training signal available to us is reconstruction - which is the objective their
   Table 18 shows is insufficient for their task. Their "<1 GPU-day" assumes a resident
   receiver and a normal datacenter GPU.

**Answer to the question asked:** not as specified, and this paper is evidence *against*
spending the GPU-day. But it is strong evidence for a cheaper, non-learned port that attacks
the same bytes: fitted `beta` + refit `C_v` + attention-mass (OMP) selection at fixed union.

## 1. The compaction they combine with

**Attention Matching (AM)**, Zweiger, Fu, Guo, Kim, "Fast KV Compaction via Attention
Matching", arXiv:2602.16284 (v2, May 2026). SwaT cites it as `Zweiger et al. (2026)`, uses it
in S2.1 and Eq. 8, and every compression number in SwaT is `SwaT+AM`.

What it is (AM S2-S3): choose `t` keys `C_k` from the `T` original keys, then fit
- `beta in R^t`, a per-retained-key scalar added to the logit, by **NNLS** against the
  original attention mass `m_i = sum_j exp(q_i K_j^T)`;
- `C_v in R^{t x d}` by **ordinary least squares** against the original attention *outputs*,
  `C_v* = (X^T X)^{-1} X^T Y`.

So V is no longer a subset of the original V - it is refitted so the *weighted average*
matches. This is the mechanism, and it is the reason their ratios are large: they optimise
the functional (mass + output), not the vectors.

Compression and quality, measured:

| cache kept | ratio | QASPER F1 (Qwen3-4B) | LongBench v2 acc (Qwen3-4B) |
|---|---|---|---|
| 100% (full) | 1x | 0.444 | 72.3 |
| 20% | 5x | 0.435 (98.0%) | 68.1 (94.2%) |
| 10% | 10x | 0.428 (96.4%) | 70.2 (97.1%) |
| 5% | 20x | **0.416 (93.7%)** | **66.0 (91.3%)** |
| 2% | 50x | 0.373 (84.0%) | 59.6 (82.4%) |
| 1% | 100x | 0.338 (76.1%) | 61.7 (85.3%) |

(AM Tables 1 and 2. The 20% LongBench cell is non-monotone in the source; I report it as
printed.) AM's abstract claims "up to 50x compaction in seconds with little quality loss";
the tables say 50x costs 6-16 points on these two benchmarks, and 20x is the last cheap point.

In SwaT's own use the compression is milder, because the budget is *matched to a text
summary*, not maximised: **~2x to ~17x** depending on pair and budget (SwaT Table 3, the
"compression" column at each of five budgets). SwaT never reports a compression axis of its
own - AM is a black box with a budget `U` - so SwaT cannot tell us AM's quality cost as a
function of ratio. Only the AM paper can.

**Is it stronger than 45%-of-bytes at 4.4% error?** In ratio, yes, by roughly 4-10x
(20x at 91-94% of score vs our 8.8x at 4.4% output error). The metrics are not identical
(downstream score vs attention-output error; 8B-class GQA models; 5-60K contexts). Treat it
as "much stronger, exact comparison unmeasured", not as a like-for-like win.

## 2. The adapter architecture

S3, and the Figure 2 caption. ~**300M trainable parameters**, transformer, not linear.

- `B in {7,8,9}` blocks; hidden width `D = 1024`; `H = 16` heads; FFN width `F = 4096`
  (S4.1). Blocks are far fewer than layers: layer groups are contiguous, `B << min(L_S, L_R)`
  (S3, Eq. 9), so one block serves ~4-5 layers per side.
- **Input**: `h_0 = W_in * E_R(T_R)`, i.e. the *receiver's* embedding table applied to the
  document retokenised with the receiver's tokenizer. `W_in in R^{1024 x D_R}`.
- **Memory**: for block `b`, sender keys have RoPE removed, then K and V are **concatenated
  across all heads and all layers of the group** and projected
  `W_b^mem in R^{D x (2|S_b| H_S delta_S)}` -> `m_b in R^{D x S}`. This is the only place the
  sender's cache enters.
- **Block**: causal self-attention on `h_b` (integer receiver positions) -> causal
  cross-attention to `m_b` (character-span RoPE alignment, S3.2) -> GELU FFN, LN + residual
  each. Every projection is `D x D`.
- **Output**: `W_b^out in R^{(2|R_b| H_R delta_R) x D}`, then **per-layer, per-head RMS
  rescaling** to receiver statistics, then receiver RoPE on the keys. One cache entry per
  receiver token per receiver KV layer.
- **It maps both K and V, for all heads and all layers of a group, at full token count.**

What that means for us: the thing that is learned is a *token-aligned, full-length*
`(K,V)_sender -> (K,V)_receiver` map. There is no bottleneck, no code, no rate. Do not read
"300M params, <50M tokens" as "KV is low-dimensional" - the adapter never has to squeeze.

## 3. Training setup

S3.1, S4.1.

- **Data**: 44M unique tokens, English only. PG-19 + WikiText-103 + train splits of QASPER,
  QuALITY, HotpotQA, MuSiQue (for the cache loss); plus ARC-C, HellaSwag, WinoGrande,
  MMLU (auxiliary) and GSM8K with generated reasoning traces (for the NLL loss).
- **Schedule**: 5,000 steps of `L_KV` (cosine, peak 3e-4), then 24,000 steps of `L_NLL`
  (constant 3e-6). AdamW, weight decay 1e-3, grad clip 1.0, bf16. ~6 GPU-hours per figure;
  abstract says <1 GPU-day.
- **Losses**:
  - `L_KV` (Eq. 10) = MSE between predicted and native receiver cache, **RMS-normalised per
    layer-head**, keys compared **before RoPE**, values included.
  - `L_NLL` (Eq. 11) = next-token loss of the frozen receiver decoding the answer *through
    the predicted cache*. Gradients flow through the frozen receiver into the adapter.

The two-phase structure is the point: they did not trust reconstruction alone, and S4.1's
Appendix E says they were right (below).

## 4. What they measured about redundancy

### 4.1 SwaT's only numeric ablation (Table 18, Appendix E)

13 benchmarks, Qwen3-4B -> Llama-3-8B, delta in points vs the mean of two trained SwaTs:

| ablation | delta |
|---|---|
| SwaT | 0 |
| + c2c (Fu et al. 2026) token alignment | -3.20 |
| **Headwise MLP** instead of the transformer | **-14.71** |
| Phase 1 only (cache MSE) | -36.97 |
| Phase 2 only (NLL) | -36.96 |
| "Dense loss only" | -55.11 |

Three readings, in order of confidence:
- **A pointwise map is the weak form.** Replacing cross-token attention with a per-head MLP
  costs 14.7 points. Whatever the adapter is doing needs *across-token* structure. Every
  codec we have built (PQ, scalar quant, low-rank, chunk means) is pointwise in the key
  index; our one cross-token device (chunk mean + tail) was worth 2.9 points
  (`docs/refinekv-port.md`). Consistent story, different mechanism.
- **Reconstruction alone is not enough for translation.** -37 points for MSE-only. (Caveat:
  this is the *cross-family* task. It does not say a same-model reconstruction codec is
  doomed; AM's own objective is a reconstruction, just in output space and with many
  reference queries.)
- **"Dense loss only" is undefined in the paper.** No footnote, no appendix sentence. -55.11
  is printed and I cannot say what it ablates. Do not cite it.

**There is no width sweep, no depth sweep, no rank sweep, no `beta`/no-`beta` arm, no
bottleneck arm.** `B`, `D`, `H`, `F` are introduced in S3 as hyperparameters and then fixed
in S4.1. If the adapter could be 1M params, this paper does not know.

### 4.2 Same-family vs cross-family (Table 7) - the useful one for us

Mean over 17 benchmarks, 3 seeds:

| pair | Closed form (linear, Heo 2026) | Dense latent (trained, Chen 2026) | SwaT |
|---|---|---|---|
| Qwen3-4B -> Qwen3-8B (same family) | 59.9 | **73.5** | 72.3 |
| Qwen3-4B -> Qwen2-7B (cross-gen) | 41.0 | 47.3 | **68.1** |
| Qwen3-4B -> Llama3-8B (cross-family) | 30.5 | 43.5 | **63.5** |

This is the cleanest measurement of *where the learning is doing work*:
- **Same family**: a *linear closed form* already gets 59.9 of 73.5, and the simpler trained
  method beats the 300M transformer. The transformer's advantage is not capacity, it is
  alignment.
- **Cross family**: the linear map collapses (59.9 -> 30.5, -49%) while SwaT loses only
  9 points (72.3 -> 63.5). The learned nonlinearity is buying *family-specific geometry*,
  not compression.

We have no sender. The pair we would train (model -> itself) is the row where the
300M transformer is **not** the winner, and where the cheap map gets 81% of the trained
score. That is the single strongest argument in the paper that our GPU-day is misallocated.

### 4.3 Structure they found in the cache (AM, not SwaT)

- **Per-head budgets are the most important component** (AM S4.6, Fig. 5 leave-one-out:
  more important than fitted `beta`/`C_v`, self-study, or on-policy queries - the figure is
  log-perplexity with **no numbers printed**; I can quote the ranking, not a magnitude).
- **Head sensitivity is input-invariant** (AM S3.4, Fig. 3): the ranking of head importance
  is stable across contexts and datasets, so one schedule per model suffices. Some heads
  (their L0H0) gain almost nothing from more capacity; others (L15H2) gain a lot.
- **No bias / no value refit degrades** (AM S4.6 text, Fig. 5): "omitting attention biases
  and retaining the original values ... still yields a reasonable approximation" but is
  "consistently" worse. Again: ranking, no number.
- **Chunked compaction works** (AM S3.5): KV-based chunking is faithful. This is what makes
  any of it tractable at 500K.
- **Sliding-window hybrids need only slightly more conservative ratios** (AM S4.3) - they
  compact only the global layers.

## 5. Is the transfer lossy, and by how much

**Uncompressed SwaT, per-benchmark (Tables 2, 8, 9).** Retention = SwaT score / receiver's
own-context score, 17 benchmarks, 10 pairs, no AM.
- Mean retention ranges **92.2% to 108.5%** across the 10 pairs (lowest: Gemma3-4B ->
  Llama3-8B, 92.2%; Qwen3-4B -> Llama3-8B, 98.5%).
- Worst single cell: **70.4%** (MATH-500, Qwen3-4B -> Llama3-8B; the paper attributes this
  to LaTeX answer format vs GSM8K numeric training). Other weak cells: 82.0% MMLU
  (Gemma3-4B -> Llama3-8B), 84.5-84.9% MedQA.
- Everything long-context is 85-105%. So: **vector-level lossy, task-level near-lossless on
  average, with real per-benchmark losses at 70-85%.**

**vs text-to-text, matched budget (Table 3, 7 datasets, 5 budgets).** SwaT+AM beats T2T by
+12.8 to +21.4 points at every budget on every pair; overall +14.9, +19.0, +18.2. Note this
is T2T-relative, not receiver-relative: it shows the *summary* is the lossy channel, not
that the cache is lossless.

**Same-model control - there is only one, and it does not help us.** Table 20 (Appendix G)
is Gemma3-4B -> Gemma3-4B on VQA: SwaT 37.4 avg vs 41.6 for Gemma3-4B -> Granite3.3-8B and
39.6 for -> Llama3-8B. The self-pair is **worse** than both cross-family pairs. Confounded
(receiver capability differs, and this is the caption-mediated vision task), so it proves
nothing either way - but it is the paper's only self-pair and it is not evidence that
same-model transfer is easy.

**AM's cost on its own cache (Table 19, 28K HotpotQA, receiver's own cache, no transfer):**
Llama3-8B full 8K truncate F1 13.32; Llama3-8B `AM_20` at 5.6K F1 **34.95**; the 28K sender
itself 36.75; SwaT(28K Qwen -> AM20 -> Llama) **41.87**. So AM alone recovers **95%** of a
28K-context F1 from 5.6K tokens of the receiver's own cache. That is the cleanest
"intrinsic redundancy" number in the pair of papers, and it is training-free.

## 6. The arithmetic that decides it for us

**(a) The adapter is not small relative to our cache.** 300M params, bf16 = 600 MB. Our
500K cache is 2.62 GB. An encoder of that shape would be 23% of the bytes it is trying to
save, on a 10 GB card. Any learned codec for us must be <=~2M params, and this paper has
nothing to say about that regime.

**(b) AM's fit needs reference queries >> retained keys, and we are 3-4 orders short.**
AM uses "at most 50,000 reference queries per KV-head for each context/chunk" (AM S4).
Retention `t` at 5% of a 60K context = 3,000 keys, so their ratio is `n/t ~ 17`; at 1%
(600 keys) it is ~80. Now ours: the 128K dump has `nkv_t = 129,280` keys, 128 query tokens,
24 query heads over 8 KV heads = **384 queries per KV head** (`results/raw/sparse-128k-final/
dump/meta.txt`; `attn-refine.rs` L33-36). At our 11.34% union that is 14,660 retained keys
per head against 384 queries: **n/t = 0.026**. Least squares in that regime interpolates
(64 equations, 14k unknowns) and will not generalise. **We cannot test AM's fit on the
current dump at our operating point** - this is a hard precondition, not a quality question.
Getting into AM's regime at 500K needs ~1M+ reference queries per head, i.e. a reference
prefill pass we do not have.

**(c) Consequence: AM's "seconds" does not transfer to 500K.** AM Table 3, Gemma-3-12B,
60K context, one H200: context-prefill 7 s, repeat-prefill 8 s, self-study 139 s, highest-
attention 3 s, OMP-fast 104 s, OMP 565 s, NNLS 2.2 s, LS 1.8 s. Query generation dominates.
Scale to 500K = 8.3x the tokens: ~1.2 ks for OMP-fast alone on an H200, plus ~1.2 ks of
query generation, per *context*. On our CPU that is hours per 500K document, for a
compaction we would have to redo per document. That does not make it useless - 500K
documents are rare in our workload and compaction is one-shot - but it is not "seconds".

**(d) The bytes we would win are still the right bytes, but the 2.02 ms scan term does not
shrink.** At 5% union instead of 11.34%: exact B/key 18.1 -> 8.0, GB/token 0.581 -> 0.256,
attention `0.256*1000/233 + 2.02` = **3.12 ms** (from 4.51), token 44.11 -> 42.7 ms,
**+0.6 tok/s**. Real, but small - and it is the same ~1.4-2.4 ms ceiling
`docs/refinekv-port.md` S7 already identified: **zero KV caps the token at 25.3 tok/s;
58 tok/s lives in the 39.6 ms.** Do not let this track pretend to be the 58 tok/s lever.

## 7. Answer to the question

**Could a same-model learned KV codec, trained at <50M tokens / <1 GPU-day, beat our
hand-designed approach?**

Not supported by this paper, and the paper's own structure argues against it:

- The learned component does **zero** compression. All compression is AM, which is
  **training-free**. So the paper is a demonstration that the compression half of the
  problem does not need learning - at 20x, on 8B-class models.
- Where learning *does* win is **cross-family alignment** (Table 7: 72.3 vs 59.9 same-family;
  63.5 vs 30.5 cross-family). We have no sender, so that is precisely the part we would be
  paying for and not using.
- The best evidence for "learned beats linear" is Table 7's same-family gap (73.5 trained vs
  59.9 closed-form). That is a statement about the *cross-model map*, **not** about KV being
  compressible. Reading it as a compression result is the exact error this paper invites.
- Our hardware removes the training signal that made their adapter work (NLL through the
  frozen receiver). Reconstruction-only is the one arm they measured as insufficient.

**Is there evidence a small learned map captures structure rank-64/low-bit misses?** No
direct evidence. The nearest things, and what they actually say:

| evidence | shows | does not show |
|---|---|---|
| Table 18 headwise MLP -14.71 | pointwise maps are the weak form; across-token structure matters | that a sequence codec beats a good pointwise one at equal bytes |
| Table 7 same-family 73.5 vs 59.9 | a trained map finds 13.6 pts a linear map cannot, *across models* | anything about compression ratio |
| our rank-64 residual 35% | KV is high-rank *under a linear projection* | that a nonlinear encoder cannot beat it |
| AM 5% -> 93.7% QASPER | the cache is ~20x redundant *functionally*, training-free | that a learned codec would find more |

So: KV **is** far more redundant than a rank-64 view suggests - but the paper locates that
redundancy in the **attention functional** (mass + weighted average, refitted values), not in
a learned latent. That is a representation change, exactly the kind the charter asks for,
and it needs no gradients.

## 8. What to do, with gates

**P1 (do first; CPU only; no training).** Port AM's two closed forms onto our existing
selector at fixed union. Note our analyzer **already applies a per-key bias** to every logit
(`attn-refine.rs` L1065: `s = scale*dot(k,q) + bb[ib[j] + 1025*head]`, a distance-bucket bias
from `bias.bin`), so a fitted `beta` is a second additive term - **no kernel change, no new
silicon path, ~0.45 B/key at 11% union**.
1. Keep the pq88w selection exactly as is (selection is not the variable).
2. Fit `beta` per retained key by ridge-regularised NNLS on the mass target, and refit `C_v`
   by ridge LS on the output target. Fit on even query tokens, evaluate on odd, re-quantise
   the refitted V to the same 5 bits.
3. Gate A (quality): out_err <= 4.0% at 11.34% union, held-out. Gate A' (bytes): out_err
   <= 4.4% at <= 8.0% union (<= 12.8 B/key + 0.5 for `beta`).
4. Kill criterion: if ridge LS at `n/t = 0.026` overfits (held-out error *worse* than keeping
   original V), the dump is too query-poor - then the next step is a reference-query pass,
   not a learned codec. Record that as the result.

**P2 (only if P1 lands, and only with a rented GPU).** A *sequence* encoder - 1-D causal
conv or a 2-layer attention over key positions inside a 32-key chunk, 1-2M params, shared
across layers, per KV head - trained on **attention-output reconstruction through the frozen
model**, not KV MSE (Table 18 says MSE alone is the wrong signal; AM says output-space is
the right one). Budget: <=50M tokens, <=1 GPU-day. Gate: at <=8% union, held-out out_err at
least 1.0 point below P1's, with no p99 regression, and <=2M params (<=4 MB). Otherwise kill
and return to bytes.

**P3 (cheap, do in parallel).** Per-head budget allocation, AM S3.4: measure a per-head
sensitivity curve (vary one head's `f`, hold others), then greedy-exchange units of budget
until no swap improves. AM says this is their most important component; our `read-selector.md`
already has per-head q2 numbers and 18/24 heads non-sparse, so the curve is nearly free to
produce. Gate: at equal total union, out_err improves by >=0.3 points, or union falls >=1
point at equal error. This needs no model run and no new kernel.

**Do not do:** train a per-key autoencoder on KV reconstruction. The paper's only numeric
ablation says the reconstruction signal is the wrong one for a map, our hardware cannot give
us the right one, and AM gets 20x without any training at all.

## 9. What I did not verify

- SwaT's compression column (Table 3) is relative to a summary-matched budget, not to the
  full sender cache; I did not reconstruct its denominator. The 2x-17x range is as printed.
- `Dense loss only` (-55.11, Table 18) is undefined in the paper. Not used in any conclusion.
- AM Fig. 5 and SwaT Fig. 5 are figures without printed values; I cite their *rankings* only.
- AM's benchmarks are QuALITY (5-8K), LongHealth (60K), QASPER (562 contexts), LongBench v2
  (max 97K, avg 42K). **Nothing at 500K.** Our 500K extrapolations are arithmetic, marked.
- I did not run any model. `n/t = 0.026` and the P1 gates are computed from the dump's
  metadata and the project's own cost model, not from a new forward pass.
- AM S4.4 note: they use FP32 for compaction then cast to BF16, and **do not experiment with
  quantisation**. Combining AM's fit with our 5-bit store is untested by them; that is the
  part of P1 that is genuinely ours.
