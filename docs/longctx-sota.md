# Long-context SOTA at 500K: what actually beats full attention

Date: 2026-11-29. Web survey, no GPU, no engine change. This document answers one
question: **is there a route to 4x fewer KV reads at 500K at acceptable quality, or does
the literature say "only with retraining"?**

Short answer, updated for the 2026 retrofit literature: **there is a route, and it is not
retraining. It is a chunk-index retrofit plus a new selector kernel.** The 2025 answer was
"only with retraining"; the 2026 answer is "no gradient updates, but a 1-2 point quality
tax and a 2-3x wall-clock decode gain, not 8x." The rest of this document is the evidence,
including the two papers that actually measure a dense baseline at 512K.

## Bottom line first

1. **The 2025 native-sparse methods are trained, not drop-in.** NSA, MoBA, YOCO, Kimi
   Linear and Qwen3-Next all win by training the sparsity in. None can be applied to our
   q4 GGUF weights without changing the graph and the weights. Their speedup numbers are
   real but they are not options for this model.
2. **The 2026 retrofit methods are the options.** CISA (NVIDIA, arXiv:2611.03200) reports
   **8x fewer remote KV reads at 512K with RULER within 1.62-1.85 points of dense**, using
   **no gradient updates** — only a calibrated index-query projection and a chunk-indexed
   attention kernel. RTPurbo (arXiv:2605.16928) reports **>97% compute sparsity at 512K**
   after **~600 self-distillation steps (~1M label tokens)**, with 64K RULER within 0.74
   points of dense. These are the first papers that answer the 500K question with a dense
   baseline rather than a 32K proxy.
3. **The catch is the scan, not the selection.** CISA's own accounting: 8x fewer remote KV
   reads becomes **3.0x decode speedup including chunk scoring** at 1M, and **2.29x
   end-to-end** on four B300s. DeepSeek's DSA has the same shape: at 128K the lightning
   indexer is **two thirds of attention decode time** (arXiv:2611.03768). A selector that
   scans 500K keys per layer is the new wall. Our q2 scan is already 9.05 ms/8 visits,
   which is more than the KV read it is trying to save.
4. **Our own numbers say 4x is a 1-2% approximation, not a lossless one.** Exact per-head
   top-25% gives a 49.36% union (2.0x), not 4x. The 4x point is per-head ~10% / 23.06%
   union, q2 output error **4.44% mean, 24.4% worst pair**, captured mass 78.9%. The
   "not sparse / cos >= 0.99999" result rules out lossless top-k. It does not rule out a
   1-2% approximation, and CISA's 512K result is external evidence that such an
   approximation holds at 8x on a comparable hybrid model.
5. **4x KV is not enough for 50 tok/s, even if it were free.** At KV = 39% of a 64.9 ms
   token, deleting KV entirely caps the token at 39.6 ms = **25.3 tok/s**. A perfect 4x cut
   caps at **21.8 tok/s**; a realistic CISA-style 4x (6.3 ms read + ~2.5 ms chunk scan)
   lands near **22 tok/s**. The other 61% (39.6 ms) has to fall by ~2.9x *as well* to reach
   20 ms/token. The KV program is necessary, not sufficient. This is the most important
   number in the document.

## 1. Re-deriving our own budget

The prompt gives: 5.1 GB KV read per token, 25.3 ms at 233 GB/s, 39% of the token.

| Quantity | Value | Note |
|---|---:|---|
| KV read | 5.1 GB/token | 8 global visits, full 500K |
| KV time | 25.3 ms | measured |
| Implied token time | 25.3 / 0.39 = **64.87 ms** | 15.4 tok/s |
| Implied non-KV time | **39.57 ms** | weights + experts + SWA + head |
| Effective KV bandwidth | 5.1 / 0.0253 = **201.6 GB/s** | 25.3 ms at 233 GB/s would be 5.90 GB, so the 5.1 GB and 233 GB/s figures do not close exactly; the *time* is what matters |
| 4x cut | 25.3 / 4 = **6.33 ms** | saves 18.97 ms |
| 4x token | 39.57 + 6.33 = **45.90 ms** | **21.8 tok/s** |
| 8x cut | 3.16 ms | token 42.73 ms = **23.4 tok/s** |
| zero KV | 0 ms | token 39.57 ms = **25.3 tok/s** |
| 50 tok/s budget | 20.00 ms | needs non-KV <= 13.7 ms at 4x KV, i.e. **2.9x** off the other 61% |

Two honest caveats. First, this 64.9 ms token is much faster than the measured 500K decode
(0.22-0.24 tok/s, expert-streaming bound). Treat the 39% as the *steady-state attention
budget after expert paging is fixed*, not as an end-to-end claim. Second, `docs/cross-pass-kv.md`
uses a different model (5,161.9 MB/token, 20.24 ms at 255 GB/s, 33.8 ms kernel floor =
29.6 tok/s). The two models differ by ~2x on the non-KV term. The parent should reconcile
them before quoting either to an operator; this document uses the prompt's 25.3 ms / 39%
because that is the question.

## 2. The answer table

"KV read cut" is the reduction in bytes moved per decode step. "Quality delta" is the
paper's own measured long-context number, with the length at which it was measured.
"Training" means changes to model weights. "Drop-in" means applicable to a pretrained
dense-attention model without changing its weights.

| Method (arXiv) | KV read cut | Measured quality delta at long context | Measured at | Training required | Drop-in on our model? |
|---|---|---:|---|---|---|
| **NSA** 2502.11089 | 11.6x decode (5,632 vs 65,536 tok) | LongBench avg **+3.2 pts** vs full (0.469 vs 0.437); NIAH 64K 100% | **64K max** | Yes: 27B/3B-active, 270B tok at 8K + 32K continuation | **No** |
| **MoBA** 2502.13189 | 95.31% sparsity at 1M prefill; **generation uses full attention** | RULER 128K **-0.31 pt** (0.7818 vs 0.7849); LongBench 32K +0.07; NIAH to 1M | 128K benchmark, 1M NIAH | Yes: 100B tok MoBA activation on Llama-8B-1M | **No** |
| **YOCO** 2405.05254 | ~Lx; **9.4x** inference memory at 1M | No PPL table; "comparable" loss 160M-13B; 8-needle 128K **0.56** vs LWM 0.62 | 1M NIAH | Yes: from scratch, 3B/1.6T tok | **No** |
| **CLA** 2405.12981 | 2x | "nearly the same accuracy as unmodified MQA" at 1B/3B | short | Yes: from scratch | **No** |
| **MLKV** 2406.09297 | up to 6x vs MQA | "minimal performance loss", Pythia-160M | short | Yes: uptrain | **No** |
| **DuoAttention** 2410.10819 | **1.67x** GQA memory, 1.50x decode | LongBench ~full at 50% KV budget; NIAH to 1,048K | ≤100K, 1M NIAH | Light: 2,000 gate steps on 8x A100, weights frozen | **Yes**, with calibration |
| **RazorAttention** 2407.15891 | **3.125x** (70%) | LongBench avg -0.16 / -0.18 / -0.58 / +0.04 pts on 4 models | 8K-100K | None | **Yes** |
| **Quest** 2406.10774 | 2.23x self-attn, 7.03x latency | "negligible" on their tasks; **independent RULER 64K avg 70.6 vs 86.2 full** (RTPurbo table) | ~32K | None | **Yes**, but quality is task-dependent |
| **KIVI** 2402.02750 | 2.6x peak memory, 2-bit KV | "almost the same quality" | ≤32K | None | **Yes**, needs a 2-bit kernel |
| **Mamba-2** 2405.21060 | constant state | "matches or outperforms" Mamba/Pythia at 2.7B/300B (their claim) | short | Yes: from scratch | **No** |
| **Gated DeltaNet** 2412.06464 | constant state | beats Mamba2/DeltaNet on LM, retrieval, length extrap.; hybrid SWA | 16K-class | Yes: from scratch | **No** |
| **Qwen3-Next** (blog, no arXiv) | 75% of layers constant (3:1 GDN:attn) | RULER beats Qwen3-235B-A22B at 256K (blog, no matched delta) | 256K | Yes: 15T tok from scratch | **No** |
| **Kimi Linear** 2510.26692 | **75% KV** | RULER 128K **84.3 vs 81.3 MLA** (+3.0); MMLU-Pro 51.0 vs 47.2; RULER@1M 94.8 absolute | 128K matched, 1M absolute | Yes: 48B/3B, 5.7T tok from scratch | **No** |
| **MiniMax-01** 2501.08313 | 7:1 lightning attention | "matches GPT-4o"; no matched long-context delta | 1M train / 4M infer | Yes: from scratch, 456B/45.9B | **No** |
| **DSA / DeepSeek-V3.2** 2512.02556 | top-2,048 tokens | "no substantial degradation" vs V3.1-Terminus at 128K; cost 6-7x lower | 128K | Continued training from V3.1 | **No** |
| **CISA** 2611.03200 | **8x at 512K, 16x at 1M**; 3.0x decode incl. scoring | RULER 512K **-1.62** (Ultra 95.92→94.31), **-1.85** (Nano 91.37→89.52); 1M -1.07 / -0.74; all within 2.05 pts | **512K and 1M** | **None** (calibration of the index query only) | **Yes**, with a chunk-index kernel |
| **RTPurbo** 2605.16928 | >97% compute sparsity at 512K; 2.01x decode at 1M | RULER 64K avg **-0.74** (85.49 vs 86.23); LongBench **+0.44**; 512K figure only | 64K table, 512K figure | Light: ~600 self-distill steps, ~1M tok | **Yes**, with a top-p kernel |

Notes that matter:

- **MoBA is a prefill method in the paper.** It says explicitly: "across all evaluation
  tasks, MoBA is used for prefill only, while we switch to full attention during generation
  for better performance." Its 6.5x is prefill at 1M. It does **not** reduce the decode KV
  read that is our 39%. Do not port MoBA for decode.
- **NSA does not report a 128K result.** Training is 8K then 32K; the controlled long-context
  evaluation (LongBench, NIAH) stops at 64K. The 11.6x decode figure is at 64K. A 128K claim
  is an extrapolation of the fixed 5,632-token read set. DeepSeek's own 128K production
  follow-up is DSA, which is trained.
- **YOCO's quality evidence is loss curves, not a delta.** There is no number to compare
  with our +6.27%. Its 8-needle 128K result (0.56) is below LWM-1M-text (0.62), so it is
  not free at multi-needle.
- **Kimi Linear is the cleanest "hybrid beats full attention" result**, but it is a
  from-scratch 5.7T-token model. Its 1M RULER 94.8 has no dense 1M baseline in the matched
  table; the matched comparison is 128K.
- **RazorAttention's 70% is the best 2025 training-free number**, and its LongBench average
  deltas are small. But it is measured at 8K-100K, not 500K, and its GQA handling protects a
  whole KV-head group if any query head is a retrieval head. With our 8 KV heads, 70% means
  keeping ~2-3 of 8 groups.

## 3. What is actually measured at >=500K

This is the table the prompt asked for: separating "speedup at 32K" from "quality at 500K".

| Method | 500K-class quality measurement | Dense baseline | Result |
|---|---|---|---|
| **CISA** 2611.03200 | RULER at 512K, Nemotron 3 Nano/Ultra BF16 | Yes | 94.31 vs 95.92 (Ultra, -1.62); 89.52 vs 91.37 (Nano, -1.85) at 8x remote compression |
| **CISA** 2611.03200 | RULER at 1M, same models | Yes | 93.70 vs 94.76 (-1.07); 85.87 vs 86.60 (-0.74) at 16x |
| **CISA** 2611.03200 | RULER at 512K/1M, "Inkling-Small" (42 blocks, 7 global, 35 SWA, 8 KV heads) | Yes, but table/prose disagree | Table: 512K 81.33 vs 82.78 (-1.45) at 8x; 1M rows are internally inconsistent. Prose claims +1.93 above dense at 512K and +4.71 at 1M, which the table does not support. Treat the Inkling-Small positive claims as unverified. |
| **RTPurbo** 2605.16928 | 512K multi-hop, "accuracy vs sparsity" figure | Figure only | >97.1% average compute sparsity at 512K; "sustains robust accuracy"; no table number at 512K |
| **MoBA** 2502.13189 | 1M needle-in-a-haystack | NIAH only, not a dense quality delta | "satisfactory" to 1M; RULER only at 128K (0.7818 vs 0.7849) |
| **YOCO** 2405.05254 | 1M NIAH; multi-needle at 128K | NIAH only; no dense 1M benchmark | near-perfect 1M NIAH; 8-needle 128K 0.56 |
| **Kimi Linear** 2510.26692 | RULER@1M 94.8 | No dense 1M baseline in the matched table | absolute only |
| **NSA** 2502.11089 | **no 128K result; longest controlled eval 64K** | — | — |
| **DuoAttention** 2410.10819 | NIAH to 1,048K | NIAH only | retrieval intact; no 500K reasoning benchmark |
| **DuoAttention/Razor** | LongBench at ≤100K | Yes | small deltas, but the length is 5x short of target |

**Only two papers in this survey measure a dense-vs-sparse quality delta at 512K: CISA and
RTPurbo.** CISA is the only one with a clean table at both 512K and 1M, and its result is
1.6-1.9 points at 8x. Everything else either stops at 128K, uses NIAH as the 500K proxy, or
reports an absolute score with no matched dense baseline.

## 4. Method notes: what each mechanism actually does

### 4.1 Native Sparse Attention (NSA, 2502.11089)

Three branches per query: compressed coarse blocks (block 32, stride 16), selected fine
blocks (block 64, top-16 including 1 initial + 2 local), and a 512-token sliding window.
The branches are gated by a learned MLP. The selection score is the compression-branch
attention score, so the selector is nearly free and differentiable. Training: 27B total /
3B active, 30 layers, GQA 4 groups, 64 heads, 270B tokens at 8K then 32K YaRN.

Measured: LongBench average 0.469 vs full 0.437; general average 0.456 vs 0.443; NIAH 64K
perfect; decode memory access 5,632 tokens vs 65,536 at 64K = 11.6x. The 5,632 is
`compression tokens + 16*64 selected + 512 window`, roughly constant with length, so the
speedup grows linearly. That is the mechanism worth stealing: **a fixed read budget whose
selector is the compressed branch you already computed.**

It is not deployable on our model: the compression MLP and the branch gates are trained
weights. There is no published NSA retrofit.

### 4.2 MoBA (2502.13189)

Blocks of 512 (scaling) or 4,096 (1M model) tokens; gate score is `q · mean_pool(K_block)`;
top-k blocks per query, with the current block always included and causally masked. No new
parameters, so a full-attention model can switch to MoBA. That is the attractive part.

Measured: scaling-law loss within 1e-3 of full at 8K/75-81% sparsity; trailing loss at 32K
marginally higher but narrowing; Llama-8B-1M-MoBA RULER 128K 0.7818 vs 0.7849; LongBench
32K 0.4828 vs 0.4821; NIAH to 1M. Prefill 6.5x at 1M, 16x at 10M.

The catch for us: **the paper uses full attention during generation.** Its decode KV read
is unchanged. The "no new parameters" claim makes it sound drop-in, but the model was
still trained with MoBA for 100B tokens; the switch is a training curriculum, not a
post-hoc patch. And the top-k block selection at decode would still scan all block means
(500K/4096 = 122 means per layer, cheap) but then read 12 blocks × 4096 = 49K tokens per
layer, which is 10x less than dense — the same order as CISA. The mechanism is sound; the
paper just did not measure decode.

### 4.3 YOCO / cross-layer attention (2405.05254, 2405.12981, 2406.09297)

YOCO splits the stack: the lower half is a self-decoder with constant-memory attention
(gated retention or sliding window) that produces one global KV; the upper half is a
cross-decoder that reuses that KV. KV memory is O((N+L)D) instead of O(LND), roughly Lx
less. Measured: 9.4x less inference memory at 1M (12.4 GB vs 9.4x), 1M NIAH near-perfect,
multi-needle 128K 0.98/0.98/0.84/0.56, "comparable" scaling from 160M to 13B. There is no
PPL table and no dense 1M benchmark.

CLA is the same idea at 2x: share K/V heads between adjacent layers. Trained from scratch
at 1B/3B, "nearly the same accuracy as MQA." MLKV extends sharing across layers, up to 6x
vs MQA, but only Pythia-160M and requires uptraining.

**Comparison with our +6.27%:** not possible on the published numbers. YOCO never reports a
PPL delta against a matched Transformer; it reports loss curves that overlap. Our +6.27% is
a measured PPL delta at 16K. The honest statement is: **cross-layer sharing at 2x is
published as near-free, but at 8x (our 8 global visits -> 4 slots) our measured cost is
+6.27%, and no paper reports a comparable 8x cross-layer number at 24 layers.** Our number
is not contradicted; it is simply the only 8x data point in the room.

### 4.4 Hybrid linear attention (Mamba-2, Gated DeltaNet, Qwen3-Next, Kimi Linear, MiniMax, Jamba, Zamba)

All of these give constant-memory sequence mixing, and all of them are trained. The
quality evidence is now strong at scale:

- **Kimi Linear** (2510.26692): 3:1 KDA:MLA, 48B total / 3B active, 5.7T tokens. RULER
  128K 84.3 vs 81.3 for full MLA (+3.0); MMLU-Pro 51.0 vs 47.2; RULER@1M 94.8 absolute.
  75% KV reduction, 6.3x TPOT at 1M (theoretical; 2.3x measured at 1M batch 1). This is
  the strongest "hybrid beats full attention" result in the survey.
- **Qwen3-Next** (blog, 2025-09): 3:1 Gated DeltaNet:gated attention, 80B/3B, 15T tokens,
  262K native / 1.01M YaRN. The blog claims RULER beats Qwen3-235B-A22B at 256K; there is
  no arXiv tech report and no matched full-attention delta.
- **MiniMax-01** (2501.08313): 7:1 lightning attention:softmax, 456B/45.9B, 1M train / 4M
  inference, "matches GPT-4o." No matched long-context delta.
- **Jamba** (2403.19887): 1:7 Transformer:Mamba blocks, 52B/12B, 256K, MoE. **Zamba**
  (2405.16712): 7B, Mamba backbone + one shared global attention block, 1T tokens. Both are
  from-scratch; neither reports a matched 500K delta.
- **Mamba-2** (2405.21060): 2.7B/300B matches or beats Mamba-2.8B, Pythia-2.8B and even
  Pythia-6.9B on zero-shot; constant state. **Gated DeltaNet** (2412.06464) beats Mamba2
  and DeltaNet on LM, commonsense, retrieval and length extrapolation, and hybridizes with
  SWA. These are the right primitives, but they replace the attention weights.

**Constant memory, competitive quality: yes, at scale, after from-scratch training.** No
published result takes a pretrained softmax-attention model of our size and swaps in a
linear-attention layer at 500K without training. The distillation routes are the closest:
MOHAWK (2408.10189) distills Phi-1.5 into Mamba-2 with 3B tokens (<1% of from-scratch) and
a hybrid with 5B; "The Mamba in the Llama" (2408.15237) distills Llama-3-8B into a hybrid
with a quarter of the attention layers, matches chat benchmarks, and gets near-perfect NIAH
at 20x the distillation length. Both still change the weights and need new kernels; neither
is a q4 GGUF/Vulkan retrofit, and neither measures 500K.

### 4.5 The 2025-2026 retrofit wave: CISA and RTPurbo

This is the part that changes the answer.

**CISA (2611.03200, NVIDIA, Nov 2026).** Partition history into 16-token chunks. Store one
mean key per chunk (1/32 the elements of K+V). Score chunks with one index query per KV
group (not per query head), take top-k chunks, and run exact attention on the original K/V
of those chunks plus a 128-page recent window and the current-chunk tail. The index query
is initialized from the model's existing query heads by KL-matching the dense attention
distribution; no gradients. QShare reuses one chunk selection across 4 adjacent prefill
queries.

Measured on Nemotron 3 Nano 30B-A3B and Ultra 550B-A55B BF16:
- RULER 512K, 8x remote compression: Ultra 94.31 vs 95.92 (-1.62); Nano 89.52 vs 91.37
  (-1.85).
- RULER 1M, 16x: Ultra 93.70 vs 94.76 (-1.07); Nano 85.87 vs 86.60 (-0.74).
- Ultra NVFP4, MRCR 512K-ish: -0.70 / -0.38 at k=2,048 / 4,096; LongBench v2 +0.00 / +1.09;
  GraphWalks -3.59 / -1.49. At 256-512K, GraphWalks gap narrows from 7.24 to 1.79 points
  when k doubles.
- One-layer attention speedup at 1M: 11.7x prefill, 13.0x decode core; **8.6x / 3.0x
  including chunk scoring and selection**. End-to-end 2.29x on 4x B300 with 32 concurrent
  requests.
- It reduces **reads, not capacity**: the full KV is still stored so later queries can pick
  different chunks.

The "Inkling-Small" evaluation is the closest published analogue to our graph: 42 blocks,
7 global-attention layers, 35 SWA, 32 query heads / 8 KV heads, head dim 128. CISA replaces
only the 7 global layers. The table shows 512K 81.33 vs 82.78 (-1.45) at 8x; the 1M rows
and the prose ("+1.93 at 512K, +4.71 at 1M") disagree with the table. I am not using the
positive claim. Even the table's -1.45 at 8x is a useful external anchor: **on a hybrid with
our head geometry, 8x chunk selection at 512K costs ~1.5 RULER points.**

**RTPurbo (2605.16928, Alibaba, 2026).** Keep full KV only for a 15% set of retrieval
query heads; local heads use 8K sliding window + 4 sinks. For retrieval heads, score tokens
with a 16-dimensional pre-RoPE projection and select top-p (p=0.9), not top-k. Two-stage
training: (1) train the low-dim projections by KL to the dense attention distribution;
(2) ~600 steps of self-distillation on ~1M label tokens. Custom top-p decode kernel with a
256-bin histogram, no sort.

Measured: LongBench average 54.24 vs 53.80 (+0.44); RULER 64K average 85.49 vs 86.23
(-0.74); RULER 32K 90.06 vs 89.65 (+0.41); reasoning essentially matches dense (AIME24/25
86.67, MMLU-Pro subcategories within ~1 point). At 512K it reports >97.1% average compute
sparsity and "robust accuracy" in a figure, with no table. Decode 2.01x at 1M, prefill 9.36x.

The mechanism to steal: **dynamic top-p, not fixed top-k.** Their Table 1 shows top-4k
recovers 77.6% of attention mass, top-16k 93.8%, but top-p 0.9 recovers 90.0% with only
8,504 tokens. A fixed k is either too small for diffuse queries or too large for needles.
This matches our own finding that the hard head (t=25, h=0) needs a larger budget than the
easy heads; a per-head dynamic threshold is the natural next selector.

### 4.6 Training-free compression: DuoAttention, RazorAttention, Quest, KIVI

- **DuoAttention** is the best 2025 deployable result: 1.67x GQA memory and 1.50x decode at
  50% retrieval heads, LongBench ~full, NIAH to 1M. It needs 2,000 optimization steps for
  the gate values (weights frozen, 8x A100), so "training" is a calibration, not a
  pretrain. With our 8 KV heads, 50% means 4 heads full, 4 streaming: exactly 1.67x, not 4x.
- **RazorAttention** is training-free and gets 3.125x with LongBench averages within 0.6
  points. It protects all query heads in a GQA group if any one is a retrieval head. With
  our 8 KV heads, 70% compression means keeping ~2-3 groups; the per-group granularity is
  the limit. It is the best 2025 training-free number, but it is measured at 8K-100K.
- **Quest** gets 2.23x self-attention / 7.03x latency on its own tasks, but independent
  evaluation at 64K RULER shows 70.60 vs 86.23 full (RTPurbo Table 4), and the Sparse
  Frontier analysis (2504.17768) finds training-free sparse attention is task-dependent at
  high sparsity. Quest's page-min/max bound is cheap but coarse.
- **KIVI** is orthogonal: 2-bit KV, 2.6x peak memory including weights, "almost the same"
  quality. It cuts bytes per key, not the number of keys. It could stack with any selector,
  but at 500K the accumulated quantization error is unmeasured and our KV is already q4.

### 4.7 The 2026 scan-is-the-wall result

The Multi-layer Indexer paper (2611.03768, Nov 2026) analyzes DSA at 128K and finds the
lightning indexer scan is **two thirds of attention decode time** at 128K, and attention
waits for it at every layer. Their fix (share the selection across layers, MLI) has a
quality table showing retention changes of -0.0 to -4.7 points depending on the sharing
ratio and distillation. The important part for us is not the fix; it is the confirmation
that **a full-history selector scan becomes the dominant term once the KV read is sparse.**
Our q2 scan at 9.05 ms/8 visits is the same phenomenon at 500K.

This is why CISA's chunk-mean summary matters: one representative per 16 tokens is 1/32 the
K+V bytes, and one index query per KV group is 1/3 the query work. Our current q2 sketch is
36 B/key per KV head, which is **2.25x larger than a 16-token mean key** and is scanned per
query head, not per group. That is the single biggest kernel-side lever in this survey.

## 5. The honest counter-question

**Question:** is there published evidence that *any* method keeps near-full-attention
quality at 500K while cutting KV reads by 4x or more?

**2024-2025 answer: no, not without training.** Every method with >=4x and near-dense
quality at long context trained the mechanism: NSA (270B tokens), MoBA (100B activation
tokens), YOCO (1.6T), Kimi Linear (5.7T). The training-free methods topped out at 1.67x
(DuoAttention, GQA) to 3.125x (RazorAttention), and their long-context evidence stopped at
100K or was NIAH-only. The one 3.125x training-free result with small LongBench deltas
(RazorAttention) is the strongest 2025 counterexample, but 3.125x is not 4x and 100K is not
500K.

**2026 answer: yes, with two qualifications.** CISA reports 8x fewer remote KV reads at
512K with RULER -1.62/-1.85 points, no gradient updates. RTPurbo reports >97% sparsity at
512K after ~600 self-distillation steps, with 64K RULER -0.74 and LongBench +0.44. So the
literature no longer says "only with retraining." It says:

1. **The quality tax is real but small at 8x**: ~1.5-1.9 points on RULER at 512K, on models
   whose dense score is 90-96. That is a 1.6-2.0% relative loss. Whether that maps to our
   +3.5% remaining PPL budget is unmeasured, but it is the right order of magnitude.
2. **The wall-clock gain is 2-3x, not 8x.** CISA's own decode speedup is 3.0x including
   scoring and 2.29x end-to-end; RTPurbo's decode is 2.01x at 1M. The 8x is a *read-volume*
   number, not a token-rate number. The selector scan and the gather eat the difference.
3. **No paper measures PPL at 500K on a 26B MoE with a looped 48-visit graph.** The closest
   is CISA's Inkling-Small at 512K RULER. Our +6.27% cross-pass cost and the 4x selector
   cost have never been measured together. That combination is the actual open question.

So the blunt verdict is: **the literature's answer is not "only with retraining" anymore.
It is "no retraining, but a new chunk-index kernel and a 1-2 point quality tax; and the
end-to-end gain is ~2-3x, not 4x."** If the question is strictly "4x fewer KV *reads* at
acceptable quality," the answer is yes (CISA at 8x, RTPurbo at >97% sparsity). If the
question is "4x faster token," the answer is no: the scan is inside the critical path, and
our KV is only 39% of the token.

## 6. Translation to our box

### 6.1 What the mechanisms would cost here

All rows are projections from the measured 25.3 ms KV read and the measured selector rates
in `docs/read-sparse.md`; none is an end-to-end measurement.

| Design | KV read | Selector scan | Attention total | Token | tok/s |
|---|---:|---:|---:|---:|---:|
| Dense (today) | 25.3 ms | 0 | 25.3 ms | 64.9 ms | 15.4 |
| 4x read, free selector | 6.3 ms | 0 | 6.3 ms | 45.9 ms | **21.8** |
| 4x read, current q2 scan (9.05 ms) | 6.3 ms | 9.05 ms | 15.4 ms | 55.0 ms | **18.2** |
| 4x read, 16-token chunk means (~2.5 ms) | 6.3 ms | 2.5 ms | 8.8 ms | 48.4 ms | **20.7** |
| 8x read, chunk means | 3.2 ms | 2.5 ms | 5.7 ms | 45.3 ms | **22.1** |
| Zero KV | 0 | 0 | 0 | 39.6 ms | **25.3** |
| 50 tok/s target | <=6.3 ms at 4x | — | — | 20 ms | needs non-KV <=13.7 ms |

The current q2 scan is the difference between 21.8 and 18.2 tok/s. It is 9.05 ms because it
reads 1.152 GB/token (36 B/key x 500K x 8 KV heads x 8 layers at 127 GB/s). A 16-token
mean key is 512 MB/token, ~2.25x less, and at the same 127 GB/s is ~4.0 ms; at 202 GB/s it
is ~2.5 ms. That is the first thing to build, before any 4x selection quality work: **swap
the per-token q2 sketch for a per-chunk mean-key summary, one index query per KV group, and
measure the scan.**

### 6.2 Does 4x fit the quality budget?

Our gate is <=+10% PPL. The cross-pass global share already spends +6.27% at 16K (+6.39% at
28.7K), leaving **+3.5% relative**. The 4x selector point in our own data is per-head ~10%
/ 23.06% union, q2 output error **4.44% mean, 24.4% worst pair**, captured mass 78.9%. The
exact per-head 25% point is 49.36% union (2.0x), output error 1.22%, which is only a 2x read
cut.

There are three honest readings:

- **Pessimistic:** 4.44% per-layer output error over 8 global visits compounds past +3.5%
  PPL. The 24.4% worst pair is the hard head (t=25, h=0), and a single bad head can dominate
  the PPL tail. This is the risk the current data points to.
- **Neutral:** CISA's 8x at 512K costs 1.6-1.9 RULER points on a 90-96 baseline. If RULER
  relative loss maps roughly to PPL relative loss, 8x fits inside +3.5% and 4x has margin.
  This is a cross-model analogy, not a measurement.
- **Optimistic:** our 1.22% output error at 25% union (exact) is already within a plausible
  +3.5% budget; the q2 selector at 25% is 1.68%, and the 10% q2 point trades error for
  bytes. A chunk-level selector may beat both because it selects contiguous blocks, which
  is what the model's attention actually looks like.

The gate that decides this is not another literature review. It is **a 32K PPL run with the
4x selector on top of the existing +6.27% cross-pass share**. If that lands <=+10%, the
route is open; if it lands at +15%, the selector needs a learned indexer (RTPurbo-style) or
a larger recent window.

### 6.3 The mechanism harvest

Per the workspace methodology rule, take the abstraction, not the artifact:

| Source | What they measured | Mechanism that produced it | Our binding term it touches | What to port |
|---|---|---|---|---|
| CISA 2611.03200 | 8x reads, -1.6/-1.9 RULER at 512K, no gradients | 16-token mean-key chunks; one index query per KV group; top-k chunks + 128-page recent window; KL-initialized index query | 25.3 ms KV read + 9.05 ms q2 scan | Chunk-mean summary cache (512 MB vs 1.15 GB); one indexer per KV group; recent-window + current-chunk tail |
| RTPurbo 2605.16928 | >97% sparsity at 512K, -0.74 RULER at 64K | 15% retrieval query heads full; 85% local; 16-dim pre-RoPE indexer; dynamic top-p; 600 self-distill steps | per-head budget; hard head (t=25) | Dynamic top-p per head instead of fixed f; low-dim pre-RoPE scoring; 8K local window + 4 sinks |
| NSA 2502.11089 | 11.6x decode at 64K, LongBench +3.2 | compressed branch doubles as the selector; fixed read budget | selector cost | Use the compressed/mean branch score as the selection score; do not build a separate scan |
| MoBA 2502.13189 | 95.3% sparsity, RULER 128K -0.31 | block mean-pool scores; top-k blocks; current block always on | block granularity | Block-level, not token-level, selection; 4,096-token blocks at 500K give 122 candidates/layer |
| DuoAttention 2410.10819 | 1.67x GQA, LongBench ~full | retrieval vs streaming head split; constant streaming cache | 8 KV heads, 3 query heads each | Head-level split as the *coarse* pass; 4 of 8 KV heads full, 4 streaming, then chunk selection inside the 4 full |
| RazorAttention 2407.15891 | 3.125x, LongBench -0.16 to -0.58 | retrieval heads full; compensation token = mean of dropped K/V | 70% training-free | Compensation token for the dropped chunks; it is a mean, so it is cheap and it is exactly the chunk-mean we would store |
| DSA 2512.02556 + MLI 2611.03768 | top-2048 at 128K, no quality loss; indexer = 2/3 of decode | lightning indexer + top-k; layer-shared selection | scan cost | Share the chunk selection across the 3 passes and across adjacent global layers; one scan, three readers |
| Kimi Linear 2510.26692 | RULER 128K +3.0 over MLA | 3:1 KDA:MLA; 75% layers constant | long-term quality ceiling | Not deployable, but the 3:1 ratio is the target for any future retrain: 3 constant-memory layers per 1 global |

The single highest-value port is the **chunk-mean summary + one indexer per KV group +
shared selection across passes**. It attacks both terms at once: the 25.3 ms read (8x) and
the 9.05 ms scan (2.25x smaller summary, 3x fewer query heads). It is the CISA mechanism,
and it is the only 2026 mechanism with a 512K dense-baseline result.

## 7. Verdict

**Is there a route to 4x fewer KV reads at acceptable quality, or is the literature's
answer "only with retraining"?**

- **4x fewer KV reads: yes.** CISA demonstrates 8x at 512K with -1.62/-1.85 RULER points
  and no gradient updates. Our own 4x point (per-head ~10%, 23.06% union, q2 4.44% mean
  output error) is the same order of approximation. The old "not sparse / cos >= 0.99999"
  result rules out lossless top-k; it does not rule out a 1-2% approximation.
- **4x faster token: no.** CISA's decode is 3.0x including scoring; RTPurbo's is 2.01x at
  1M. Our q2 scan at 9.05 ms turns a 4x read cut into 15.4 ms attention, only 1.6x. A chunk
  mean scan at ~2.5 ms turns it into 8.8 ms, ~2.9x attention and ~1.34x end-to-end
  (15.4 -> 20.7 tok/s).
- **50 tok/s: not from KV at all.** KV is 39% of the token. Zero KV caps at 25.3 tok/s.
  Reaching 20 ms/token requires the 39.6 ms non-KV term to fall to <=13.7 ms as well. The
  next attack after the selector is the expert/weight path, not a smaller union.
- **"Only with retraining": no, that was the 2025 answer.** The 2026 answer is "no
  retraining, a calibrated chunk index, a new kernel, and a 1-2 point quality tax." The
  remaining unknown is whether our +6.27% cross-pass cost and the selector cost fit in the
  same +10% PPL gate. That is a 32K PPL run, not a literature question.

## 8. Next gates, ranked

1. **Chunk-mean selector scan (CPU/GPU kernel, no quality claim yet).** Build a 16-token
   mean-key cache for the 8 global layers at 500K (512 MB), one index query per KV group,
   and measure the scan at 500K on the real dump. Gate: <=4 ms/8 visits. If it is 9 ms,
   the CISA mechanism does not transfer and the 4x route is dead on this card.
2. **4x selector PPL at 32K on top of the existing cross-pass share.** Use the q2 10%
   per-head / 23.06% union point first (no new kernel needed for the quality estimate; the
   offline analyzer already produces the masks). Gate: <=+10% PPL total. This is the single
   decisive quality experiment.
3. **Dynamic top-p instead of fixed f.** RTPurbo's Table 1 says top-p 0.9 recovers 90% mass
   with 8.5K tokens where top-4k recovers 77.6%. Our hard head (t=25, h=0) is exactly the
   case a fixed f handles badly. Gate: worst-pair error <=12% at <=25% union.
4. **Share the selection across the 3 passes and the 4 global slots.** We already share KV
   across passes; sharing the *selection* is free quality-wise if the passes are correlated
   (they are the same layers). Gate: selection overlap >=80% across passes; if lower, keep
   per-pass selection.
5. **Only then, the kernel.** A chunk-indexed gather at 500K on Vulkan. Gate: >=150 GB/s
   effective on the selected chunks, otherwise the gather eats the read saving (the current
   one-workgroup gather is 34 GB/s, 12.6 ms/layer).
6. **Do not port MoBA for decode** (paper uses full attention at generation), **do not port
   NSA** (no retrofit, max 64K), **do not port YOCO/hybrids** (from-scratch weights). Port
   their mechanisms, not their artifacts.

## 9. Sources and verification status

Primary sources read in full or abstract+HTML tables:

- 2502.11089 Native Sparse Attention (DeepSeek-AI, Feb 2025). Tables 1-4, Sections 4-5.
- 2502.13189 MoBA (Moonshot AI, Feb 2025). Tables 1-2, Sections 3.1-3.4.
- 2405.05254 YOCO (Microsoft, May 2024). Tables 2-5, Sections 4.3-4.4.
- 2405.12981 Cross-Layer Attention (IBM/MIT, May 2024). Abstract.
- 2406.09297 MLKV (Jun 2024). Abstract.
- 2410.10819 DuoAttention (MIT/NVIDIA, Oct 2024). Sections 3.2-3.4, Figures 6-12.
- 2407.15891 RazorAttention (Huawei, Jul 2024). Tables 1-4, Sections 3-4.
- 2406.10774 Quest (ICML 2024). Abstract.
- 2402.02750 KIVI (ICML 2024). Abstract.
- 2405.21060 Mamba-2 (Dao & Gu, May 2024). Sections 1, 9.
- 2412.06464 Gated DeltaNet (Dec 2024). Abstract.
- 2403.19887 Jamba (Mar 2024). Abstract.
- 2405.16712 Zamba (May 2024). Abstract.
- 2501.08313 MiniMax-01 (Jan 2025). Abstract.
- 2510.26692 Kimi Linear (Oct 2025). Figure 1, Sections 1, 3, RULER@1M table.
- 2512.02556 DeepSeek-V3.2 tech report (Dec 2025). Abstract and Section 1.
- 2611.03200 CISA (NVIDIA, Nov 2026). Sections 1-4, Tables 1-5.
- 2605.16928 RTPurbo (Alibaba, 2026). Tables 1-6, Sections 3-4.
- 2611.03768 Multi-layer Indexer (Nov 2026). Section 1 and retention table.
- 2506.04761 Log-linear Attention (Jun 2025, ICLR 2026). Abstract, Section 5.
- 2504.17768 The Sparse Frontier (Apr 2025, ACL 2026 findings). Abstract, Section 1.
- 2404.06654 RULER (COLM 2024). Abstract.
- 2410.02694 HELMET (ICLR 2025). Abstract.
- 2412.15204 LongBench v2 (Dec 2024). Abstract.
- 2502.05167 NoLiMa (ICML 2025). Abstract.
- 2408.10189 MOHAWK (Aug 2024). Abstract.
- 2408.15237 The Mamba in the Llama (NeurIPS 2024). Abstract.
- Qwen3-Next: official blog 2025-09-10 and HF model card (no arXiv tech report found).
  Treated as a vendor claim, not a peer-reviewed number.

Verification caveats:

- **CISA's Inkling-Small table is internally inconsistent.** The prose claims +1.93 above
  dense at 512K and +4.71 at 1M; the table shows 81.33 vs 82.78 (-1.45) at 512K and a
  garbled 1M row. I used the table, not the prose, and only for the 512K 8x point. Treat the
  positive claims as unverified.
- **CISA's 8x/16x is a remote-read reduction, not a total-KV-read reduction.** The recent
  window (128 pages = 2,048 tokens) and the current-chunk tail are always read. At 512K the
  selected budget is 4,096 chunks x 16 = 65,536 tokens, so the total read is ~67.6K/512K =
  13.2%, i.e. 7.6x, close to the 8x claim. At shorter contexts the fixed window is a larger
  fraction.
- **RTPurbo's 512K result is a figure, not a table.** The 64K numbers are the verifiable
  ones. Its "97.1% sparsity" is average compute sparsity across query heads, not memory
  sparsity; at 64K its memory sparsity is 85.2% (multi-K) to 87.7% (niah).
- **MoBA's 1M model uses full attention at generation.** Its decode KV read is not reduced.
- **Kimi Linear's 1M RULER 94.8 has no matched dense 1M baseline** in the table; the
  matched comparison is 128K (84.3 vs 81.3).
- **No paper measures PPL at 500K.** All 500K-class numbers are RULER or task accuracy. Our
  gate is PPL, so the mapping is an analogy, not a measurement.
- The 64.9 ms token implied by 25.3 ms / 39% is faster than the measured 500K decode
  (0.22 tok/s). The 39% is a steady-state attention budget, not an end-to-end claim.

## 10. One-line answer for the handoff

**4x KV reads at 500K is now published and does not require retraining (CISA: 8x, -1.6 to
-1.9 RULER points, calibration only); 4x faster tokens is not, because the selector scan and
gather cap the decode gain at ~2-3x; and 50 tok/s is unreachable from KV alone because KV is
39% of the token, so a perfect 4x cut caps at 21.8 tok/s and zero KV caps at 25.3 tok/s.**
