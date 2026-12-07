# Qwen4-35B-A3B: getting past the 2-bit quality wall on a 10 GB RX 6700

Research report. Scope: is 40–50 tok/s single-stream at 250K context with 9/10 quality reachable on
RX 6700 (10 GB, 320 GB/s) + i7-8700 + 16 GB DDR4 + Windows + Vulkan, and which techniques other people
use to get there.

**Date:** 2026-12-07. **llama.cpp baseline:** 7a7142b (pushed 2026-12-04, i.e. *after* the MoE expert
cache landed — see §3.2; this matters a lot).

Legend used throughout:
- **[measured]** = a number someone published, with a URL.
- **[inferred]** = my arithmetic or reasoning from those numbers, not measured by anyone.
- **[local]** = our own measurements from the brief.

---

## 0. TL;DR — the premise is wrong, and that is good news

Your table says: 9.09 GiB of experts → 6.2 GiB of VRAM → therefore 1.5 bits/weight → therefore 0/10.

That chain has one false link. **6.2 GiB does not have to hold the expert *weights*; it can hold a
*cache* of the hot ones, with the full-precision-in-GGUF-terms 2-bit experts staying in system RAM and
streaming on demand.** That mechanism (`--moe-cache-mib`) landed in llama.cpp on 2026-10-07, is present
at your commit, and is the single technique that everybody on 8–12 GB cards is using for exactly this
model.

Evidence that it works on comparable hardware:

| Source | Hardware | Config | Result |
|---|---|---|---|
| [sonny.firetussin.com](https://sonny.firetussin.com/reports/llamacpp-vs-polystrata-12gb/) **[measured]** | RX 6700 XT 12 GB, 32 GB RAM, 26 GiB cgroup | Qwen3.6-35B-A3B UD-Q4_K_M, 32K, GPU expert cache 4096–6144 MiB | **50.8 tok/s** vs 28.1 tok/s with plain `-n-cpu-moe` (1.8×) |
| same **[measured]** | same | UD-Q3_K_M, 32K | **59.0 tok/s** vs 24.8 (2.4×) |
| [DoğukanUrker / moot.fyi](https://moot.fyi/p/yo8may6mwqphic2t4few8k22/qwen4-35b-a3b-runs-at-44-tokens-s-on-an-rtx-3060-with-12gb-vram-running-a-35b-mo) **[measured]** | RTX 3060 12 GB, **16 GB RAM** | Qwen4-35B-A3B UD-IQ4_XS, 262K, `--n-cpu-moe 25`, no cache | ~44 tok/s short context, **25–35 tok/s once 262K is filled** |
| [jeena / localusecases](https://localusecases.com/use-cases/qwen4-35b-a3b-as-a-daily-local-agent-model-on-a-12-gb-rtx/) **[measured]** | RTX 3060 12 GB, 32 GB RAM | UD-IQ2_XXS, `-cmoe --moe-cache-mib 2800` | 37 → ~60 (cache) → **~71** (+KV q8_0/q4_0 + MTP) |
| [Ar5en1c / AI Receipts](https://clipzag.com/watch?v=2yc9M6u6dXM) **[measured]** | RTX 5070 12 GB, 32 GB RAM | UD-IQ4_XS + `-cmoe --moe-cache-mib 8192` | 72.5 tok/s code @32K; at 256K they drop the cache to 4096 MiB and still pass 3/3 needles |
| [Unsloth docs](https://unsloth.ai/docs/models/qwen4) **[measured]** | "when the model does not fit in VRAM" | `--moe-cache-mib` vs normal | 24 GB: 131–138 vs 69–72. 16 GB: 127 vs 70. 8 GB: 95 vs 53 |

So: **40–50 tok/s at 250K is not a quantisation problem, it is a cache-sizing problem.** The quantisation
problem you actually have is different and smaller: your current 21.78 GiB file is roughly UD-IQ2_XS-class
quality, and it already scores 9/10. Keep it. Do not go to 1.5 bpw.

Three caveats up front, all covered below:
1. On **Vulkan**, `--moe-cache-mib` currently cannot allocate more than ~3.6–3.8 GiB in one buffer
   ([issue #33817](https://github.com/ggml-org/llama.cpp/issues/33817)) — so you get ~40% of the experts
   cached, not 68%, unless you use a build with the fallback PR or move to HIP.
2. Your 16 GB of RAM is *tighter than any published 10–12 GB report* (they all have 32 GB) except
   DoğukanUrker's, which is the one that shows 25–35 tok/s at filled 262K.
3. The CPU fallback on this box is **bandwidth**-bound at ~30 GB/s, not FLOP-bound. That is why 3.23 tok/s
   for all-CPU, and it sets a hard price on every layer you leave on the CPU (§4).

---

## 1. Does MoE tolerate low bit-width better or worse than dense?

**Answer: worse, for weight quantisation, and there is a clean mechanism for why.** The "8-of-256 routing
is redundant so experts can be crushed" intuition is a *pruning* intuition, not a *quantisation* one, and
conflating the two is the single most common mistake in this space.

### 1.1 The mechanism: routing flip

Three independent sources describe the same failure mode. When expert weights are perturbed, the router's
top-8 argmax over 256 candidates flips, the token is computed by a *different* expert, and the error is no
longer a small numerical perturbation but a substitution with entirely different weights.

- **GEMQ** ([arXiv 2605.23078](https://arxiv.org/html/2605.23078)) **[measured, Mixtral-8×7B]**: "over 40%
  of tokens are routed to different experts after 1.5-bit quantization."
- **"expert-shift"** ([arXiv 2604.06798](https://www.arxiv.org/pdf/2604.06798)) **[measured]**: binarization
  "fundamentally corrupts the discrete Top-k routing distributions… expert-shift completely shatters the
  pre-trained division of labor and exponentially amplifies quantization noise. Perplexity diverges sharply
  the moment expert-shift occurs."
- **EAQuant** ([arXiv 2506.13329](https://arxiv.org/html/2506.13329v1)) **[measured]**: "Even minor
  deviations in gate scores can disrupt the top-k expert assignment logic."

### 1.2 The direct measurement on *this exact model*

[dymoo/Qwen4-35B-A3B-Sensitivity](https://huggingface.co/dymoo/Qwen4-35B-A3B-Sensitivity) ran 900 BF16
single-layer perturbation probes at ctx=4096 on Qwen4-35B-A3B **[measured]**. The key result:

> Perturbing early layer `L00` in isolation yields `KL = 0.051` (**even at `Q6_K` = `0.0477`**), whereas
> perturbing `L39` yields `KL = 0.0008` (64× smaller). This occurs because tiny residual perturbations at
> `L00` cascade through 39 downstream discrete top-8 MoE routers, creating a **~0.045 routing-flip floor**.

Read that again: **even 6-bit cannot get below ~0.045 KLD on an early-layer probe**, because the floor is
set by router flips, not by weight error. That explains the quality wall we hit: it is architectural, not a
property of our tooling. It also means *there is no bit-width at which this model becomes bit-exact*, and it
explains why a q8_0 control layer "keeps 9/10" (one layer is within budget) while a global 1.5-bit grid
collapses. **The lever that follows is to stop spending bits on all 256 experts and instead delete experts
(§3.1) or cache them (§3.2).**

### 1.3 Actual bit-width ladder for Qwen4-35B-A3B

Two independent measurements of the same model, both vs BF16 on WikiText-2. Sizes are whole-file (they
include the 20B engram), so compare the *quality* columns, not the GB.

**[measured] [bartowski/Qwen4-35B-A3B-GGUF/perplexity.md](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/blob/main/perplexity.md)**,
base PPL 7.5358, 100 chunks, build b12969:

| Quant | PPL | PPL/base | Mean KLD | Same top-p |
|---|---|---|---|---|
| Q6_K | 7.531 | 1.0007 | 0.0310 | 93.0% |
| Q4_K_M | 7.519 | 0.999 | 0.0586 | 90.4% |
| Q3_K_M | 7.679 | 1.020 | 0.1291 | 85.9% |
| Q2_K | 7.974 | 1.060 | 0.2840 | 79.3% |
| IQ2_M | 8.256 | 1.097 | 0.2832 | 79.7% |
| IQ2_S | 8.403 | 1.116 | 0.3574 | 77.1% |
| IQ2_XS | 8.457 | 1.124 | 0.3960 | 76.1% |
| **IQ1_M** | **10.272** | **1.365** | **0.6980** | **68.0%** |

**[measured] [ngquocvinh/Qwen4-35B-A3B-GGUF](https://huggingface.co/ngquocvinh/Qwen4-35B-A3B-GGUF)** (independent
recipe + imatrix, 4 chunks × 2048, b12973) — note how much recipe matters at the same nominal bits:

| Quant | Mean KLD | Top-1 | ΔPPL |
|---|---|---|---|
| IQ4_XS | 0.1067 | 87.4% | +1.7% |
| IQ3_M | 0.2029 | 81.6% | +4.0% |
| Q2_K | **0.9000** | **64.1%** | **+87.8%** |
| IQ2_M | 0.4783 | 71.9% | +24.3% |
| IQ2_S | 0.5521 | 70.5% | +31.5% |
| IQ2_XS | 0.6328 | 67.8% | +41.7% |
| IQ2_XXS | 0.8248 | 63.2% | +67.2% |
| IQ1_M | 1.2864 | 56.1% | +160% |
| Q1_0 | 12.27 | 0.0% | — |

**[inferred]** Two things fall out:
- The **cliff is between IQ2 and IQ1**, and it is a cliff, not a slope. Going from ~2.3 bpw to ~1.6 bpw
  costs 3–6× the KLD, not 30% more. Your q1_0 0/10 result is the same phenomenon seen from the other side.
- **Recipe dominates nominal bits.** ngquocvinh's Q2_K (0.900 KLD) is *worse* than bartowski's IQ2_XS
  (0.396). A good 2-bit beats a bad 3-bit. Their IQ3_M at 0.203 beats bartowski's Q3_K_M at 0.129 only
  because bartowski's is also 3-bit — compare within a column, not across.

### 1.4 So is there a "documented floor" for 30–40B A3B?

**[measured]** Two community reference points say the practical floor is ~2 bpw on the experts:
- [ModelFit's Qwen3-30B quant survey](https://modelfit.io/quant-compare/qwen3-30b-a3b/) states plainly:
  > "Quants at 2 bits per weight or below … the quality collapse is steep and non-linear: perplexity spikes,
  > instruction-following degrades, and hallucinations rise… ModelFit lists these builds for completeness
  > but never ranks or recommends them."
- [ikawrakow's Qwen3-30B-A3B study](https://github.com/ikawrakow/ik_llama.cpp/discussions/359) **[measured]**:
  a `IQ2_KS` experts mix at 8.615 GiB scores PPL 9.952 vs BF16 9.066 (**+9.8%**), and he explicitly notes
  that at 1.5-bit-class sizes Unsloth's `UD-IQ1_S` (8.396 GiB) was *worse* than his 8.745 GiB mix — "one can
  get the same quantization quality with ~2 GiB smaller model". His lowest tested point, 8.6 GiB on a 30B,
  is ~2.3 bpw and already +9.8% PPL.

### 1.5 Why "MoE is redundant" is a pruning argument, not a quantisation argument

**[measured]** [REAP (Cerebras, ICLR 2026)](https://arxiv.org/abs/2510.13999) and
[cerebras/Qwen3-Coder-REAP-25B-A3B](https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B): dropping 25%
of experts from Qwen3-Coder-30B-A3B is **near-lossless** (HumanEval 94.5 vs 92.1, MBPP 87.3 vs 87.6,
LiveCodeBench 35.2 vs 35.2, BFCL-v3 overall 62.2 vs 63.2). At 50% on Qwen3-30B-A3B, code avg 0.541 vs 0.558
and math 0.857 vs 0.887 — i.e. **−2 to −3 points**, while MC QA drops much harder (0.503 vs 0.721).

**[inferred]** That is the asymmetry to exploit: **delete experts, don't crush them.** Removing a whole
expert is a *linear, honest* RAM saving with bounded error (the router just picks its 9th choice, which was
trained). Crushing all 256 experts to 1.5 bits is an unbounded error injected into every token's compute
path. §3.1 turns this into a concrete plan.

---

## 2. Is `UD-IQ1_S` usable on this model?

**Short answer: probably not, and the pending download is likely to confirm 0–4/10 rather than 9/10. But
`UD-IQ1_M` is measurably better than `UD-IQ1_S` and is the one worth 30 minutes if you test at all.**

### 2.1 Unsloth's own numbers for this model

**[measured]** [unsloth.ai/docs/models/qwen4](https://unsloth.ai/docs/models/qwen4), full quant table
(accuracy = GSM8K + MATH-500 + CRUXEval-O + MMLU-Pro composite, 300 questions × 4 samples, thinking on;
KLD over 11 eval sets):

| Quant | MoE total | Weights w/ engram on disk | Mean KLD | Top-1 | Accuracy | BFCL v3 vs Q8 |
|---|---|---|---|---|---|---|
| **UD-IQ1_S** | 7.6 GB | 9.8 GB | **0.3008** | **80.10%** | **89.6% (−5.8)** | 0.818 (**−5.2**, CI [−9.2,−1.8]) |
| **UD-IQ1_M** | 8.6 GB | 10.8 GB | **0.2458** | **81.99%** | **93.4% (−1.9)** | 0.840 (−3.0, CI [−6.5,+0.2]) |
| UD-IQ2_XXS | 9.5 GB | 11.9 GB | 0.1935 | 84.00% | 93.6% (−1.8) | 0.860 (−1.0) |
| UD-IQ2_XS | 10.4 GB | 13.0 GB | 0.1616 | 85.42% | 93.8% (−1.6) | 0.875 (+0.5) |
| UD-IQ3_XXS | 14.4 GB | 17.2 GB | 0.0760 | 89.96% | 94.8% (−0.5) | 0.868 (−0.2) |
| UD-IQ4_XS | 17.7 GB | 20.5 GB | 0.0532 | 91.83% | 95.2% (−0.1) | 0.868 (−0.2) |

Three things stand out:
- The **only** quant in the whole 21-row table whose tool-calling is significantly worse than Q8 is
  `UD-IQ1_S` (−5.2 points, CI excludes zero). Everything from `UD-IQ1_M` up is statistically
  indistinguishable from 8-bit on BFCL v3.
- On long context, "**Only `UD-IQ1_S` is clearly lower** when pooled over lengths (0.983, −1.7 points
  [−3.9, −0.1])." Every other quant tested scores 0.980–1.000 at 128K.
- Note the non-monotonicity: IQ1_S 89.6% vs IQ1_M 93.4% vs IQ2_XXS 93.6%. IQ1_M sits *4 points above*
  IQ1_S at +1 GB. That is a very steep local cliff between two adjacent 1-bit rungs.

### 2.2 Corroboration that the 1-bit cliff is real on Qwen-family MoE

- **[measured]** [Unsloth Dynamic 3.0 docs](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs): "there is a
  sharp drop off from `UD-Q2_K_XL` to `UD-IQ2_S` for 32 token prediction from around 25% accuracy to under
  8–10%. This sharp drop off means **tool calling and non thinking modes break down**… Do not use the model
  for tool calling — only general knowledge is retained when quantized heavily… **1-bit should not be used
  for agentic use-cases.**" Their recommended workarounds for 1-bit are `presence_penalty=1.5` and always
  thinking, which is an admission that the model loops.
- **[measured]** [Quesma benchmark of Qwen3.8-27B](https://www.hacker-news.news/post/49611128): GPQA Diamond
  xhigh — BF16 ~83–90%, `UD-Q2_K_XL` 85.4%, `UD-IQ1_M` **27.3%**, `UD-IQ1_S` **10.4%** (random = 25%). Their
  conclusion: "At 1 bit, the model performs around random chance… longer reasoning makes it worse: at xhigh,
  scores drop below low, as the model more often reasons until the token budget runs out and returns an empty
  answer."
- **[measured]** [Kris Krakowiak's quantisation tracker](https://krakowiak.eu/quantization/unsloth-dynamic)
  is blunt about the marketing metric: "'1-bit keeps 77% accuracy' means top-1 token agreement, not a
  benchmark score: Quesma measured the 1-bit Qwen3.8 27B files at 10–39% on GPQA Diamond against 83–90% for
  BF16, around random guessing."
- **[measured]** Counter-example, large-model regime: [Unsloth's own Qwen3.8-Flash-Next table](https://krakowiak.eu/quantization/unsloth-dynamic)
  has `UD-IQ1_S` at 97.6% of BF16 and `UD-IQ1_M` at 99.8%. That is a 2.4T-class MoE where 1-bit still works.
  It does **not** transfer down to 30–35B, and the reason is §1.2: the routing-flip floor is a fixed KLD
  budget that a bigger model can absorb.

### 2.3 Will it even fit?

**[inferred]** `UD-IQ1_S` has 7.6 GB of MoE weights (Unsloth) ≈ 7.1 GiB. Your VRAM budget for expert stacks
is 6.2 GiB. So `UD-IQ1_S` *still does not fit statically* — you would need `-n-cpu-moe 3` or a ~1 GiB cache
anyway. You would be trading 3.5 points of accuracy and a −5.2 tool-calling hit for about one layer of
offload. That is a bad trade.

**Recommendation:** cancel or deprioritise the `UD-IQ1_S` download; substitute **`UD-IQ1_M`** if you want the
1-bit data point, because it is the only 1-bit rung with defensible numbers and it is the honest test of
"how low can this model go". Keep `UD-IQ1_S` only as a negative control. Spend the download on
`UD-IQ2_XXS`/`UD-IQ2_XS` instead (§5, next steps).

### 2.4 Your "double error" conclusion is correct, and worth stating precisely

**[inferred]** Requantising IQ2_XXS → q1_0 is error *composition*: `E_total ≈ E_round1 + E_round2` where
`E_round2` is measured against an already-corrupted target, and the second grid is *unfitted* (a q1_0 grid
has no relationship to the IQ2 non-uniform grid the weights were originally snapped to). The control
(q8_0 on one layer) proves the tooling is sound but does *not* prove the 1.5-bit grid is sound — q8_0 is
near-lossless, so it can only show "no bug", not "no error". Your q8_0-control-plus-q1_0-global experiment
is already the correct isolation; the conclusion is right.

---

## 3. Expert-level techniques you have not tried

### 3.1 Expert pruning (REAP) — the best quality-per-byte lever, and it is now tooled

**Why it fits you exactly:** you need 9.09 GiB → ≤6.6 GiB, i.e. **−27%**. REAP's near-lossless point on
Qwen3-30B-A3B-class models is **−25%**. That is an almost exact match to your requirement, and unlike
re-quantisation it does not touch the bits of the survivors — your existing 2-bit grid, imatrix and 9/10
quality stay intact.

**Reported quality impact, Qwen-family MoE [measured]:**

| Source | Model | Cut | Result |
|---|---|---|---|
| [REAP paper](https://arxiv.org/abs/2510.13999) Table 2 | Qwen3-30B-A3B | 25% | code 0.551 vs 0.558, math 0.888 vs 0.887, creative 0.804 vs 0.811, MC 0.665 vs 0.721 |
| same | Qwen3-30B-A3B | 50% | code 0.541 vs 0.558, math 0.857 vs 0.887, MC 0.503 vs 0.721 |
| [cerebras/Qwen3-Coder-REAP-25B-A3B](https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B) | Qwen3-Coder-30B-A3B | 20% (128→103 experts) | HumanEval 94.5 vs 92.1, MBPP 87.3 vs 87.6, BFCL-v3 overall 62.2 vs 63.2 — "near-identical" |
| [filip-lebiecki Qwen3.5-35B-A3B pruning log](https://filip-lebiecki.github.io/qwen-moe-pruning/learn/README.html) | Qwen3.5-35B-A3B (256 exp) | 256→128 | PPL 5.92 (REAP) vs 6.47 (frequency) vs 7.93 (random); "routing mass kept" 65%; at K=48 (28%) "that model broke" |
| **[measured on Qwen4-35B-A3B]** [mchen04 REAP192 MLX](https://huggingface.co/mchen04/Qwen4-35B-A3B-REAP192-8bit-MLX) | **Qwen4-35B-A3B** | 256→192 (−25%) | held-out PPL 3.281, **held-out text QA 9/10**, vision 3/4. [REAP128 4-bit](https://huggingface.co/mchen04/Qwen4-35B-A3B-REAP128-4bit-MLX): **10/10** text QA but "failed an unseen factual prompt", marked experimental |

Note the last row: **someone has already REAP-pruned this exact model to 192 experts and scored 9/10 on a
10-question held-out set.** That is your acceptance criterion, met, on the exact architecture, with 25% less
expert weight. Their REAP128 (50%) build is unstable, which matches the paper's "50% costs 2–3 points".

**[inferred]** For you: 192 experts × the same 2.37 bpw = 6.82 GiB (0.6 GiB over budget) → go to **180
experts (30% cut) = 6.36 GiB** or **176 = 6.25 GiB**. Expect −1 to −2 points of quality, i.e. 7–8/10 rather
than 9/10, and *zero* per-token speed change (top-8 of 256 vs top-8 of 180 is the same compute; you only
save bytes).

**Tooling, with honest status:**

| Tool | What it does | Status / caveat |
|---|---|---|
| [llama.cpp PR #20454](https://github.com/ggml-org/llama.cpp/pull/20454) (srossitto79) | `llama-expert-profile` C++ REAP profiler + `gguf_prune.py` GGUF pruner that slices experts as raw bytes (no dequant) | Opened 2026-03-12, **closed 2026-09-24 without merging**, branch deleted. Not in master at 7a7142b. Code lives in forks, e.g. [AtomicBot-ai/atomic-llama-cpp-turboquant #62](https://github.com/AtomicBot-ai/atomic-llama-cpp-turboquant/pull/62) |
| [lucafulgenzi/moecut](https://github.com/lucafulgenzi/moecut) | single-binary C: `info` / `profile` / `prune` on quantised GGUFs directly | early-stage; **refuses group-limited routing**; requires `--keep >= top-k` |
| [mynah-org/poe](https://safaia.net/mynah-org/poe) | full pipeline `poe forge` = profile → plan → apply → verify, REAP + frequency + gate metrics, `.poequant` bitmaps | most complete; CUDA-accelerated profiler |
| [lucafulgenzi/moe-scalpel](https://github.com/lucafulgenzi/moe-scalpel) | imatrix-based profiler + F16 pruner, domain-aware; excellent measured writeup | **F16/BF16 input only**; refuses quantised tensors |
| [6block's imatrix method](https://huggingface.co/6block/Kimi-K3-GGUF) | no new profiler needed: llama.cpp's imatrix already stores per-expert `counts[]` and `in_sum2[]`; score = `counts[i] × mean(in_sum2_down[i]/counts[i])` | works on already-quantised files if row width divides the block size. **Caveat for you:** only 10/41 layers are attention; the imatrix profiler runs the model, so it will populate `counts` for all 41 MoE layers |

**Concrete recipe for your file [inferred, bookkeeping]:** the tools above assume the classic
`ffn_{gate,up,down}_exps.weight` 3-D stacked layout. Qwen4 uses `qwen4_moe`-family tensor names. Before
committing, run `poe experts model.gguf --layer 17` (or `moecut info`) and confirm the five families that
must be sliced together, per the 6block checklist: the three expert tensors, the router
(`ffn_gate_inp.weight`), and any router bias (Kimi has `exp_probs_b.bias`; Qwen4 has a shared-expert gate
`ffn_gate_inp_shexp.weight` that must **not** be sliced). Then patch `qwen4.expert_count`.

### 3.2 Hot-expert caching / dynamic offload — this is the one

**It already exists in your build.** [`docs/moe-cache.md`](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
describes it as a first-class feature:

> When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the
> most used ones in device memory for small batches (decode, speculative decoding). Large batches still
> upload the experts they use.
>
> `--moe-cache-mib N` — cache size in MiB, split among the GPUs like the layers (default: 0, disabled)
> `--moe-cache-cpu-share F` — share of the cache misses computed on the CPU from the host experts instead of
> uploaded, once the cache is full (default: 0)

History and details:

| Item | Source | Note |
|---|---|---|
| `--moe-cache-mib` | [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887), merged **2026-10-07**, first build **b11480**, merge commit `d6cf9ac` | You are on 7a7142b (2026-12-04) — **you have it** |
| SLRU eviction | PR #30637, 2026-10-19 | |
| **ClassLRU eviction** (CRF with 128-token half-life, 8 frequency classes) | PR #31233, 2026-11-06, build b12170 | [`src/llama-moe-cache.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-moe-cache.cpp). This is the "dynamic LRU" you asked for, and it is *smarter* than LRU: combined recency+frequency, retained across evictions |
| `--moe-cache-cpu-share` + tuning script | PR #30966, 2026-11-07, b12191 | Exactly the knob for a slow-PCIe/fast-RAM box |
| PR #27861 `--moe-expert-cache N` | alternative/fork proposal | superseded by the merged design |

**Measured speedups [measured]:**

- [Unsloth, Qwen4 on B200-ish VRAM tiers](https://unsloth.ai/docs/models/qwen4): 24 GB **131–138 vs 69–72**
  (2×), 16 GB **127 vs 70**, 8 GB **95 vs 53**.
- [cloudmash summary of PR #29887, Qwen3.8-Flash-Next Q4_0](https://cloudmash.blog/posts/moe-expert-offload-lru-cache-consumer-gpu/):
  RTX 4090 `--fit` 25.0 tok/s → `--fit --moe-cache-mib 6544` **39.4** (72% hit) → `-cmoe --moe-cache-mib 11000`
  **40.7** (77% hit). RTX 5090: 30.8 → 54.5 → **67.8** (89% hit). Critically: "zero whole expert layers on
  the GPU, a 10.7 GB cache instead, and it is the fastest. A cache beats static placement."
- [sonny.firetussin, RX 6700 XT 12 GB, Qwen3.6-35B-A3B](https://sonny.firetussin.com/reports/llamacpp-vs-polystrata-12gb/):
  UD-Q4_K_M 32K **50.8** (cache) vs 28.1 (`-n-cpu-moe`) — same card family as yours.

**Hit rates are much better than "fraction of bytes cached", and that is the key non-obvious fact.**
[engine-lab](https://github.com/dylanatl15/engine-lab) **[measured]**: "Routing has strong temporal locality
(consecutive tokens share about a third of their experts), so a cache holding roughly a quarter of all
experts hits about 75% of the time." The 4090 row above confirms it: 6.4 GB of cache against a 16.5 GB
expert set (39% of bytes) still hit **72%**. [6block](https://huggingface.co/6block/Kimi-K3-GGUF) gives the
reason routing is so skewed: "in layer 40 the coldest expert is routed 52 times against the hottest at
57,948 — a factor of 1114."

**Known problems, all of which hit you:**

1. **Vulkan allocation cap.** [Issue #33817](https://github.com/ggml-org/llama.cpp/issues/33817) (open,
   2026-12-05, Windows + Vulkan): `--moe-cache-mib 12000` fails with
   `Requested buffer size exceeds device buffer size limit` on a 3.6 GB allocation; `--moe-cache-mib 4000`
   works. **So on Vulkan/RDNA2 your effective cache ceiling is ~3.6–3.8 GiB, not 6.2 GiB.** Fallback PRs
   [#33327](https://github.com/ggml-org/llama.cpp/pull/33327) (fallback on OOM) and
   [#31139](https://github.com/ggml-org/llama.cpp/pull/31139) (correct allocation info) are the fix; not in
   your build.
2. **Earlier Vulkan crashes.** [#30697](https://github.com/ggml-org/llama.cpp/issues/30697) (RX 6900 XT,
   Windows) crashed at load, closed; [#31675](https://github.com/ggml-org/llama.cpp/issues/31675) aborted in
   `llama_moe_cache::impl::copy` on ROCm/gfx1030 and now "loads cleanly". Expect rough edges on your backend.
3. **Vulkan support is real but less exercised than CUDA.** [engine-lab](https://github.com/dylanatl15/engine-lab):
   "Only Vulkan on AMD has been tested", and on a Radeon VII / PCIe 3.0 / 76 GB model upstream gave
   **~11 tok/s** (vs 9 without) until they added a memcpy worker pool, a GPU-written mailbox, fused ops and
   deferred submits to reach 26.5. Read that as: **the upstream path is optimised for the CUDA case; on AMD
   + small cache + big model, upload overhead can eat the win.** For your case the misses are far fewer than
   theirs (you cache 40% of a 9 GiB set, they cached ~14% of a 76 GB set), so expect something between.
4. **Cache only helps decode** (micro-batches ≤32 tokens). Prompt processing touches nearly every expert and
   uses the normal path — so prefill stays at its current speed, and long-prompt workloads are unaffected.

**[inferred] Why this is the right answer for you specifically.** Your 9.09 GiB of experts, with 6.2 GiB
cached, at the measured 72%-hit-at-39%-of-bytes scaling, should hit ~85%+ of expert *traffic*. Misses then
cost ~15% × 9.76 GB = 1.46 GB/token of RAM→VRAM traffic. On PCIe 4.0 x16 (~20 GB/s pinned, real) that is
~3 ms/token → a ~300 tok/s ceiling from uploads alone, which is not your bottleneck. Your bottleneck
becomes GPU compute plus whatever the Vulkan cache path's per-miss overhead is. **The arithmetic supports
40–50 tok/s; the Vulkan allocation cap (§ above) is what will actually decide it.**

### 3.3 Per-expert / per-layer mixed precision — the encoding blocks one half, the router-flip floor blocks the other

- **Per-expert: blocked by the GGUF encoding, not by physics.** [moe-scalpel](https://github.com/lucafulgenzi/moe-scalpel)
  states it directly: "the GGUF format makes mixed precision *across* experts impossible: all experts of a layer
  live in a single 3D tensor, and a GGUF tensor has exactly one quantization type." The "8 most-used experts at
  higher precision" idea cannot be expressed without a fork that splits the tensor. **Three next approaches,
  cheapest first:** (a) the *equivalent* effect via pruning the cold ones (§3.1) — delete rather than
  downshift; (b) a container-side fix: emit 256 single-expert tensors per layer with the same name prefix and
  teach the loader to concatenate — a ~200-line `llama-model.cpp` change plus a GGUF writer, and the quantiser
  already supports per-tensor types; (c) an ik_llama.cpp-style `--custom-q` role split (below), which is
  per-tensor and available today.
- **Per-tensor-role: fully supported** via `llama-quantize --tensor-type <regex>=<type>`, and the exact
  priority order for *this model* has been measured. From
  [dymoo's end-to-end band calibration](https://huggingface.co/dymoo/Qwen4-35B-A3B-Sensitivity) **[measured]**:
  > `ffn_up_exps` from `Q4_K → IQ4_XS` over all 40 layers saves 335 MB at **−0.00009 c4096 ΔKLD**
  > (Top-1 91.35%), whereas `ffn_gate_exps` for the same 335 MB costs +20% higher c512 ΔKLD (+0.00394 vs
  > +0.00328) and −0.46 pp Top-1. Priority order: **`ffn_down_exps` ≫ `ffn_gate_exps` > `ffn_up_exps`.**

  **[inferred] Actionable:** if you prune to 192 experts and land at 6.82 GiB, you can recover the 0.6 GiB
  almost free by dropping `ffn_up_exps` one notch across all layers (335 MB at ~zero KLD) plus
  `ffn_down_exps` one notch on the *early* band only. That beats cutting another 8 experts.
- **Per-layer: yes, and there is a measured non-uniform curve.** dymoo **[measured]**, dropping each 10-layer
  band `Q4_K → IQ3_S` at identical size cost:
  `L00–09` ΔKLD 1.00× · `L30–39` 1.86× · `L10–19` 1.98× · **`L20–29` 2.53× (peak)**.
  So protect L20–29; crush L00–09 first. This inverts the usual "protect the first and last layers" folk
  rule, and their explanation is convincing (mid-late is where the residual has accumulated the most
  information, and the single-layer probe artifact at L00 is a router-flip artifact, not real sensitivity).
- **Non-expert tensors you must not touch** (dymoo **[measured]**, all on this model):
  `.*hc_.*` at Q8_0 (`ΔKLD/ΔGB = 0.01783`, **4.1× more sensitive than `output.weight`**, >1000× more than
  `token_embd`); `ffn_gate_inp`, `ffn_gate_inp_shexp`, `ssm_conv1d` at **F32**; `ple_key`/`ple_value` and QSA
  `indexer.(q|k)_proj` at **BF16**; `ssm_beta_alpha`, `attn_q/k/v/output`, `ssm_out` at **Q8_0** or better.
  Their long-context stress table shows that pinning this set preserves **100.0%** MK-NIAH, RULER 4-hop and
  agentic grounding all the way to 202,747 real tokens. **[measured]** — this is the strongest evidence
  available that your 250K target is quality-safe *if* those tensors stay high.

---

## 4. CPU-side speedups for the fallback path

### 4.1 First, a correction: `q2_K` is probably not giving you a repacked kernel on this CPU

**[measured, source code]** [`ggml/src/ggml-cpu/repack.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.cpp)
gates Q2_K repacking on **AVX-512**:

```cpp
} else if (cur->type == GGML_TYPE_Q2_K) {
    if (ggml_cpu_has_avx512()) {
        if (cur->ne[1] % 8 == 0) { return &q2_K_8x8_q8_K; }
    }
```

and the [original PR #14373](https://github.com/ggml-org/llama.cpp/pull/14373) commit message says
"Enable repacking only on AVX-512 machines". An independent writeup
([zero-to-llama, ch.6](https://zyaochen.github.io/zero-to-llama/10-cpu-tuning/)) confirms: "x86 上 Q4_0、
Q4_K、IQ4_NL、MXFP4 要 AVX2，**Q2_K 要 AVX512**".

**[inferred]** So your 160 vs 102 GFLOPS gap is almost certainly the **tiled** path, not repack. Tiled
supports `Q6_K Q5_K Q4_K Q3_K Q2_K IQ4_XS IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ1_S IQ1_M`, but "**at least 8
rows**" ([same writeup](https://zyaochen.github.io/zero-to-llama/10-cpu-tuning/)). In MoE decode each expert
is a separate 1-row matvec, so tiled never fires — **which means both q2_K and IQ2_XXS land on the slow
`vec_dot` path at decode, and the 160-vs-102 difference should disappear.** Worth 5 minutes to re-measure at
`-b 1` per expert before you build a strategy on it. If it does not disappear, tell me and I will dig.

### 4.2 The real CPU constraint is bandwidth, not FLOPs

**[local]** all experts on CPU = 3.23 tok/s, reading 9.76 GB of experts per token from DDR4
→ **~31.5 GB/s effective**. That is the DDR4-3200 dual-channel ceiling, i.e. the CPU path is 100% memory
bound and 0% compute bound. **[inferred]** the price of one layer on the CPU at 2.37 bpw is
`9.76 GB / 41 layers = 0.238 GB → ~7.7 ms`, i.e. **−7.7 ms/token per CPU layer, roughly 130 tok/s ÷ N_layers**.
At 13 CPU layers you cannot exceed ~10 tok/s no matter what kernel you use.

⚠️ **Your own table contradicts this and it matters.** q2_0 with 8 expert layers on CPU = 30.1 tok/s
implies 8 × 0.211 GB × 30.1 = **50.8 GB/s of DDR4 traffic**, which is not physically available. Either (a)
`--n-cpu-moe 8` did not actually put 8 layers' worth of bytes on the CPU, (b) part of the expert set was
still device-resident and overlapping, or (c) the tok/s was GPU-limited. **This is the single most important
number to re-measure**, because if 8 CPU layers really can coexist with 30 tok/s, the whole bandwidth model
is wrong and a static `-n-cpu-moe` split becomes viable. Re-run it with `llama-bench -p 0 -n 64 -r 3` at
`-ncmoe 4 / 8 / 12 / 16` and log `n_gpu_layers` + the "offloaded to CPU" byte counts.

### 4.3 What actually helps (ranked, with sources)

| Lever | Effect | Source |
|---|---|---|
| **Fewer CPU layers via `--moe-cache-mib`** | This is the only lever that changes the order of magnitude; see §3.2 | [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) |
| **`--moe-cache-cpu-share F`** | Computes a share of the misses on the CPU *while* the GPU computes hits; turns the 6 idle cores into overlap. "Faster when the CPU reads the host experts faster than the device can upload them… e.g. with fast RAM, a PCIe 4 link" — your exact situation (PCIe 4.0, ~30 GB/s DDR4). | [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md), PR #30966 |
| **Threads = physical cores, not SMT** | "Using all 16 SMT threads (-t 16) on the 8-core CPU **halved** MoE generation; 4 to 12 threads performed the same." **[measured]** → on your 6c/12t i7-8700 use `-t 6`. The RX 6700 XT user also found "6 threads was best out of 4, 8, and 12". | [localusecases 8 GB AMD](https://localusecases.com/use-cases/letting-a-coding-agent-tune-llama-cpp-on-an-8-gb-amd-gpu-3x/), [llamaperf RX 6700 XT](https://llamaperf.com/gpu/rx-6700-xt) |
| **`-ub 1024/2048` for prefill only** | "-ub 2048 nearly doubled prompt speed for the MoE with experts in RAM (328 → 599 t/s at 16K)". Does not change decode. | [localusecases](https://localusecases.com/use-cases/letting-a-coding-agent-tune-llama-cpp-on-an-8-gb-amd-gpu-3x/) |
| **MTP speculative decoding** | `--spec-type draft-mtp --spec-draft-n-max 2` → 1.3× decode, acceptance 0.89 @n=1, 0.68 @n=2, 0.48–0.51 @n=3. Sample: 123 → 158 tok/s on a 4090; Unsloth 174.9 → 224.0 on a 5090. **Depth 2 is the default recommendation; depth 3+ is slower.** | [unsloth.ai/docs/models/qwen4](https://unsloth.ai/docs/models/qwen4), [pasqualepillitteri](https://pasqualepillitteri.it/en/news/39173/qwen4-35b-a3b-local-speed-vram-pc-mac) |
| **`--repack 0`** if you ever run prefill-heavy on K-quants | "repack 过的 Q4_K、Q2_K 进不了 tiled，pp128 慢 23% 到 37%; decode 两档差不多". Decode-neutral, prefill-negative for K-quants on this CPU | [zero-to-llama ch.6](https://zyaochen.github.io/zero-to-llama/10-cpu-tuning/) |
| **`GGML_IQP_MIN_BATCH_ID`** (IQ panel, PR #27402) | AVX2 GEMM panel for IQ types: "For MoE it's more modest, more like 2x". **Only fires at ≥8 columns per expert**, so decode-only is unaffected; useful if you ever batch | [PR #27402](https://github.com/ggml-org/llama.cpp/pull/27402) |
| **KleidiAI** | ARM-only. Irrelevant to x86 | — |
| **llamafile sgemm** | Already default in your build; covers F32/BF16/F16/Q8_0/Q4_0/Q5_0/IQ4_NL only. Does **not** cover IQ2/Q2_K | [zero-to-llama ch.7](https://zyaochen.github.io/zero-to-llama/10-cpu-tuning/) |

### 4.4 "Has anyone hit 30+ tok/s for a 3B-active MoE on CPU alone?"

**No published report, and the bandwidth arithmetic explains why.** A 3B-active MoE at 2.37 bpw needs ~1 GB of weights per token
minimum (3B params ÷ 8 bits × 2.37 ≈ 0.89 GB); at DDR5-6000 dual-channel (~90 GB/s) that caps you around
50–90 tok/s *if every expert were dense and sequentially read*, but MoE expert reads are random across a
9 GiB working set, so effective bandwidth is a fraction of peak. **[measured]** the closest real numbers:
3.23 tok/s here, ~8.8 tok/s with `--fit` spilling on a 12 GB card
([Ar5en1c](https://clipzag.com/watch?v=2yc9M6u6dXM)), and 17 tok/s on a Radeon 780M iGPU with IQ4_XS at
94K ([pasqualepillitteri](https://pasqualepillitteri.it/en/news/39173/qwen4-35b-a3b-local-speed-vram-pc-mac)).
CPU-only is the configuration that failed; CPU-as-*helper* (`--moe-cache-cpu-share`) is the live variant.

---

## 5. Reality check from comparable hardware

### 5.1 Qwen4-35B-A3B on 8–12 GB GPUs — the actual reported numbers

All **[measured]** by individual users, from
[pasqualepillitteri's roundup](https://pasqualepillitteri.it/en/news/39173/qwen4-35b-a3b-local-speed-vram-pc-mac)
plus the primary posts:

| Hardware | RAM | Quant | Context | tok/s | Notes |
|---|---|---|---|---|---|
| RTX 2070 Super **8 GB** | 32 GB | IQ4_XS | 32K | **40** | Icy_Computer_9107 |
| RTX 3060 12 GB | 32 GB | IQ4_XS | 124K | 36 | BS_BlackScout |
| RTX 3060 12 GB | 32 GB | Q4_K_M | 200K | 44–57 | blackhawk74, ~15.8 GB total |
| RTX 3060 12 GB | **16 GB** | UD-IQ4_XS | 262K | **44 short / 25–35 filled** | DoğukanUrker, `--n-cpu-moe 25` |
| RTX 3060 12 GB | 32 GB | UD-IQ2_XXS | 256K | 37 → 60 (cache) → 71 (+KV+MTP) | jeena |
| RTX 5070 12 GB | 32 GB | UD-IQ4_XS | 32K | 72.5 code / 82.8 prose | Ar5en1c, `--moe-cache-mib 8192` |
| RTX 5070 12 GB | 32 GB | UD-IQ4_XS | 256K | (cache 4096 MiB) | 3/3 needles found |
| RX 6700 XT 12 GB | 32 GB | UD-Q4_K_M | 32K | **50.8** (cache) / 28.1 (`-ncmoe`) | sonny |
| RX 6700 XT 12 GB | 32 GB | UD-Q3_K_M | 32K | 59.0 (cache) | sonny |
| RX 9070 XT 16 GB | 32 GB | Q4_K_XL | 64K | 45–65 | elijah-atamas |
| RTX 3090 24 GB | 64 GB | Q4_K_XL | 256K | 33 → 54 (auto) → **98.5** (14 GB cache) | Cpt_Jacket_Hardness |
| RX 6700 XT 12 GB | 32 GB | Qwen3.6-35B Q4_K_XL | 100K | 30.0 | Loose_Doubt367: `-ncmoe 28`, q8_0 KV, MTP n=3, **6 threads best**; asking how to reach 40 "without changing the quant" |

### 5.2 What the consensus actually is

**Consensus: you can have both — but the mechanism is a VRAM expert cache, not a smaller quant.** Nobody in
the 8–12 GB cohort above is running 1.5 bpw. The lowest quant anyone reports using successfully is
`UD-IQ2_XXS` (jeena, at 256K, on 32 GB RAM), and the mode of the distribution is **IQ4_XS**. The people who
report 40–70 tok/s at 256K all do three things: `-cmoe`/`--n-cpu-moe`, a `--moe-cache-mib` sized per context,
and q4_0/q8_0 KV.

**The one honest "you cannot have both" signal** is your own 16 GB of RAM. Every 40+ tok/s report at 256K
except DoğukanUrker's has 32 GB. His is the only same-RAM datapoint and it shows **25–35 tok/s once the
context is filled**. That is the number to beat, and it is 25–50% below your target.

**Second honest signal:** "44 tok/s at 262K" in most posts means *short-context decode with a 262K-capable
config*, not decode at 262K of KV. DoğukanUrker says so explicitly when asked. Do not benchmark at 128
tokens of context and call it 250K.

### 5.3 Numbers that make 250K cheap on this model (good news)

- **KV is only on 10 of 40 layers** (QSA), so your 1.85 GiB at 250K is already near the floor.
  **[measured]** dymoo: "`q8_0` KV using only ~10 KB/token across Qwen4's 10 QSA × 2 KV-head layers — 2.68 GB
  at 256K". Their stress test found **q4_0 KV gives 100% MK-NIAH / RULER-4hop / grounding recall at 128K**
  with *faster* prefill than q8_0 (592 vs 572 t/s). **[measured]** So q4_0 KV is safe; do not spend VRAM
  upgrading it.
- **The 32 Gated-DeltaNet layers carry a constant-size recurrent state**, not a growing KV — that is why
  this model does 250K where Qwen3.6-35B-A3B did 150K at the same speed
  ([DoğukanUrker](https://moot.fyi/p/yo8may6mwqphic2t4few8k22/qwen4-35b-a3b-runs-at-44-tokens-s-on-an-rtx-3060-with-12gb-vram-running-a-35b-mo)).
- **The engram is effectively free in VRAM** (`-ot per_layer_token_embd=CPU`, `--lazy-mode on`,
  `--load-mode mmap`) — but it is **not free in RAM**: 41 random 72-byte row reads per token out of an
  11.5 GB file. **[inferred]** at 40 tok/s that is 1640 page-touches/s; with 4 KB pages and a cold page cache
  that is ~6.7 MB/s of random 4K reads plus ~41 fault latencies per token. On 16 GB of RAM the page cache
  cannot hold 11.5 GB, so **expect 1–3 ms/token of engram fault latency** — 4–12% of a 40 tok/s budget.
  This is the second reason to want a faster quant, and the reason `--cache-ram 0`/`--cache-ram 2048` in the
  published configs matters. Test with `--cache-ram 0` first; it frees RAM for the expert set.

### 5.4 The 250K → 500K squeeze (why this report stops at 250K)

**[inferred, from [local] 1.85 GiB @ 250K]** KV scales linearly on the 10 QSA layers only:
1.85 GiB at 250K → **~3.7 GiB at 500K**. On a 10 GB card that is the entire expert-cache budget, so past
roughly **280–320K** you must choose between cache size and KV size — they compete for the same bytes, and
the cache is the faster of the two to shrink (a smaller cache costs tok/s, a smaller KV costs recall).

That is the same conclusion the project's own 500K phase table reached from the other direction: at 500K the
binding term is **KV read (5.1 GB/token, 25.3 ms, 39% of the token)**, not expert weights. So the two
results are consistent and complementary: **§3.2's cache buys the 40–50 tok/s at 250K; a KV representation
change — rotation, per-channel axes, page metadata, cross-layer sharing, lower-rank codes — is what buys
500K.** Neither substitutes for the other; the ordering is: land the cache (this week,
zero quality risk), then attack KV bytes with the freed headroom.

**[measured]** supporting datapoint for KV-side headroom on this model: a 3090 user moved the *whole* KV cache
to host RAM and left only recently used blocks in VRAM, getting **98% of reads to hit the card**, going from
192K to **1,048,576 tokens** of context for a **3–4% decode cost** (118 → 115 tok/s at 32K, 115 → 110 at 64K;
a 983K-token prompt then generated at 55 tok/s). That is the `inference.rs` engine, not llama.cpp — porting
the *mechanism* (KV tiering with a VRAM block cache) is the natural follow-on once the expert cache is in
place. ([pasqualepillitteri roundup](https://pasqualepillitteri.it/en/news/39173/qwen4-35b-a3b-local-speed-vram-pc-mac))

---

## 6. Ranked table of techniques

Ranked by expected value for *your* exact box (10 GB RX 6700, 16 GB RAM, 250K, 9/10 target).

| # | Technique | Expected speed gain | Quality risk | Effort | Strongest source |
|---|---|---|---|---|---|
| **1** | **`-cmoe --moe-cache-mib N` on your existing 9/10 IQ2 file** (stop requantising) | **1.8–2.4× over static `-ncmoe`** [measured]; plausibly 2–3× over your current 13.7 tok/s | **none** — same weights, 9/10 preserved | **low**: one flag, plus sizing N per context | [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887) + [docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md); [sonny RX 6700 XT 50.8 tok/s](https://sonny.firetussin.com/reports/llamacpp-vs-polystrata-12gb/) |
| **2** | **`--moe-cache-cpu-share 0.2–0.5`** to overlap the 6 cores with uploads | unknown, targeted at exactly your asymmetry (fast DDR4 reads vs slow upload); docs claim "faster when the CPU reads the host experts faster than the device can upload them" | none | **low** | [docs/moe-cache.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md), PR #30966 |
| **3** | **MTP speculative decoding** `--spec-type draft-mtp --spec-draft-n-max 2` | **1.3×** [measured, repeatedly] | small (draft acceptance 0.68; verify on your 10Q set) | **low** | [unsloth.ai/docs/models/qwen4](https://unsloth.ai/docs/models/qwen4) |
| **4** | **Switch the file to `UD-IQ2_XXS`** (better recipe, same size, −2.3 GB of engram duplication) | indirect: frees RAM, improves hit rate | **positive**: KLD 0.1935 vs your file's ~IQ2_XS class | **low** (download) | [unsloth table](https://unsloth.ai/docs/models/qwen4), [ngquocvinh](https://huggingface.co/ngquocvinh/Qwen4-35B-A3B-GGUF) |
| **5** | **REAP prune to 180–192 experts, keep the 2-bit grid** | **zero** per-token gain (same top-8); saves 2.3–2.7 GiB → raises cache fraction from 40% to ~55% at the same VRAM | **−1 to −2 points**; REAP192 on this model already scored **9/10** on a 10Q set | **medium**: build a fork or use `poe`/`moecut`; ~1 day | [REAP paper](https://arxiv.org/abs/2510.13999), [cerebras REAP-25B](https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B), **[mchen04 REAP192 = 9/10](https://huggingface.co/mchen04/Qwen4-35B-A3B-REAP192-8bit-MLX)** |
| **6** | **Use a build with PR #33327 / #31139, or cap the Vulkan cache at ~3.7 GiB** | unlocks the rest of the cache (up to +40% hit rate) | none | **low**: rebuild | [issue #33817](https://github.com/ggml-org/llama.cpp/issues/33817) |
| **7** | **Try HIP/ROCm (`gfx1031`) instead of Vulkan** | the 6700 XT comparison used native HIP and reached 50.8 tok/s; the same author measured HIP 22–35% faster than Vulkan for MoE generation | none | **medium** on Windows; **low** on Linux | [sonny](https://sonny.firetussin.com/reports/llamacpp-vs-polystrata-12gb/), [localusecases 8 GB AMD](https://localusecases.com/use-cases/letting-a-coding-agent-tune-llama-cpp-on-an-8-gb-amd-gpu-3x/) |
| **8** | **`-t 6`, `-ub 1024`, `--cache-ram 0`** | `-t 6` avoids a measured 2× SMT penalty; `-ub` ~2× prefill; `--cache-ram 0` frees RAM | none | **trivial** | [localusecases](https://localusecases.com/use-cases/letting-a-coding-agent-tune-llama-cpp-on-an-8-gb-amd-gpu-3x/) |
| **9** | **`UD-IQ1_M`** (not IQ1_S) as a 6th data point | +0.9 GiB more room → slightly bigger cache | **−1.9 accuracy, top-1 82%, KLD 0.246**; still 3.4% worse than IQ1_S on nothing, 1.9 pts worse than BF16 | **low** | [unsloth table](https://unsloth.ai/docs/models/qwen4); but [Quesma](https://www.hacker-news.news/post/49611128) measured IQ1_M at 27.3% GPQA vs 25% random |
| **10** | **Per-tensor reallocation: `ffn_up_exps` one notch down, protect `L20–29`, `hc_*` Q8_0** | frees 0.3–0.6 GiB for the cache at ~0 KLD | **none if done as measured** | **medium**: requantise from BF16 with `--tensor-type` | [dymoo sensitivity](https://huggingface.co/dymoo/Qwen4-35B-A3B-Sensitivity) |
| **11** | **`UD-IQ1_S`** | +1.5 GiB room | **−5.8 accuracy, −5.2 BFCL, 0.983 RULER** — the only quant in Unsloth's table with significant tool-call damage | **low** | [unsloth table](https://unsloth.ai/docs/models/qwen4); dis-recommended by [Unsloth's own 1-bit postmortem](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs) |

### 6.1 Genuinely good fits for 10 GB / 16 GB, with the concrete first test

**Best fit: #1 + #2 + #3 (cache + cpu-share + MTP) on your existing file.** Nothing else changes quality,
and it is a one-line config change. Concretely:

```powershell
# Start with a conservative cache; Vulkan caps a single allocation near 3.7 GiB.
llama-server -m Qwen4-35B-A3B-IQ2_xxs.gguf `
  -ot "per_layer_token_embd=CPU" --load-mode mmap --lazy-mode on --cache-ram 0 `
  -ngl 99 -cmoe --moe-cache-mib 3584 --moe-cache-cpu-share 0.33 `
  --no-mmproj-offload `
  -c 262144 -fa on -ctk q4_0 -ctv q4_0 -b 2048 -ub 1024 `
  -t 6 --spec-type draft-mtp --spec-draft-n-max 2 `
  --jinja -np 1
```

Then sweep, in this order, logging tok/s at **8K, 64K and 200K of *filled* context** (not 128 tokens):

1. `--moe-cache-mib` ∈ {2048, 3072, 3584, 4000}. Stop at the first allocation failure; that is your Vulkan
   ceiling. If 4000 works you are on a RDNA2 card with a 4 GiB limit and the failure point tells you the cap.
2. `--moe-cache-cpu-share` ∈ {0, 0.2, 0.33, 0.5}. This is the highest-variance knob and the one nobody has
   published numbers for on a 6-core; you will be generating new data here.
3. `--spec-draft-n-max` ∈ {0, 1, 2}.
4. Then, and only then, compare against `UD-IQ2_XXS` as a drop-in replacement file.

**Second best fit: #5 (REAP to 192).** 25% fewer experts means 25% fewer bytes to cache, which directly
converts to a higher hit rate at the *same* `--moe-cache-mib`, and it is the only lever that buys quality
back rather than spending it. Someone already did it to this model and got 9/10. Next step: run
`poe inspect` / `moecut info` on your GGUF to confirm the tensor families, then `poe forge` with a
500k-token calibration set drawn from *your* workload (a pruned model is a domain model — off-domain PPL was
+78.7% in moe-scalpel's OLMoE test, which is the method working as designed, not a bug).

---

## 7. What already failed, and the next approach for each

This section replaces a "dead ends" list. Per the project charter, each entry is an *approach that failed at
measured bytes on this schedule*, plus the representation change that follows from it. Several were tested by
us, several by others on this exact model.

| Approach | Where it failed (measured) | Next approach, and its gate |
|---|---|---|
| **1.5 bits/weight everywhere** (q1_0 / q2_0 global requant) | 0/10 on our set; on Qwen4-35B-A3B IQ1_M is 0.698–1.286 KLD / 56–68% top-1 vs IQ2_XS 0.396 / 76% — a 2–3× quality step for a 20% size step **[measured]** | Don't lower the grid; **lower the expert count** (§3.1: REAP-192 already scored 9/10 on this model) and **cache the rest** (§3.2). Gate: ≥8/10 on the 10Q set at ≤6.6 GiB of expert *weights*. |
| **Requantising an IQ2 file to a second low-bit grid** | 0/10, verified numerically sound by `test-backend-ops` — so the tooling is fine and the *error composition* is the failure | Only BF16-sourced, imatrix-fitted quants. If a smaller file is needed, produce it **from BF16** with a role-split recipe (dymoo/ik `--custom-q`), never from a quant. Gate: KLD vs BF16 ≤ 0.25 on 100 WikiText chunks. |
| **CPU-only, or a large static `-ncmoe`, at 40 tok/s** | 3.23 tok/s measured; path binds at ~31 GB/s of DDR4 and each CPU layer costs ~7.7 ms/token **[local + inferred]** | Keep ≤4 CPU layers and let the cache carry the rest. Open sub-question: our `-ncmoe 8 @ 30.1 tok/s` implies 50.8 GB/s, which DDR4 cannot deliver — **re-measure at `-b 1` first** (§4.2). If it reproduces, a static split is back on the table and the bandwidth model needs rewriting. |
| **Repacked `q2_K` as a decode speed lever on AVX2** | Repack is gated on `ggml_cpu_has_avx512()` in `repack.cpp`; our 160 GFLOPS is the tiled path, which needs ≥8 rows and never fires for MoE decode **[measured, source]** | Re-measure per-expert batch 1 for q2_K vs IQ2_XXS. If the gap closes (predicted), stop spending quant quality on a kernel advantage that does not exist; if it persists, instrument `ggml_compute_forward_mul_mat` to find which path each type actually takes. |
| **Per-expert mixed precision inside one GGUF tensor** | Encoding: one tensor, one type **[measured, moe-scalpel]** | Three routes in §3.3 — prune (today), split into 256 tensors + loader concat (~200 LOC), or ik-style `--custom-q` role split (today). |
| **`--fit` as automatic placement** | 8.8 tok/s on a 12 GB card, spilling into shared memory **[measured, Ar5en1c]** | Set placement explicitly (`-ngl 99 -cmoe --moe-cache-mib N`). Gate: `llama-server` log must show 0 bytes in shared memory. |
| **`-ngl` alone on this model** | A 6700 XT user got 1–2 tok/s; the GPU was never used **[measured]** | Always verify Vulkan buffers are allocated before trusting a number. This is an instrumentation failure, not a hardware limit. |
| **KleidiAI (ARM-only) / llamafile sgemm for IQ2·Q2_K** | sgemm covers F32/BF16/F16/Q8_0/Q4_0/Q5_0/IQ4_NL only **[measured, source]** | The IQ panel (PR #27402) is the x86 equivalent and gives ~2× on MoE *at ≥8 columns per expert* — irrelevant to decode, useful if we ever batch or do speculative verification with n≥8. |
| **Approximate expert skipping (PolyStrata, `--tail-skip`)** | 77–80 tok/s on a 6700 XT vs llama.cpp 50.8–59.0, but it deliberately omits experts and its own author says the runs "do not establish equal output quality" **[measured]** | Treat as a *method* lead: it is the same abstraction as our §3.2 cache, taken one step further (skip instead of fetch). Gate: run it on our 10Q set. If skipping survives 9/10, the cache can be made lossier and faster. |

Note on framing: three of these (1, 2, 3) were our own experiments and are recorded as data about a
*representation*, not about the goal. Two of them (cache, prune) already have 9/10-class evidence on this
exact model from other people, which is why the ranked table puts them first.

---

## 8. Bottom line

**40–50 tok/s at 250K with 9/10 is achievable on this hardware, but not by shrinking the quant — by caching
the experts.** The evidence is a same-family card (RX 6700 XT) doing 50.8 tok/s with `--moe-cache-mib`, and
a same-RAM (16 GB) machine doing 25–35 tok/s at filled 262K with the *worse* static split. Expect the truth
to land between them: **~35–50 tok/s at 250K filled, 55–70 at short context**, once the Vulkan allocation
cap is worked around and `--moe-cache-cpu-share` is tuned.

The three things I would do this week, in order:
1. Add `-cmoe --moe-cache-mib 3584 --moe-cache-cpu-share 0.33 --spec-type draft-mtp --spec-draft-n-max 2`
   to the *existing* 9/10 file and re-benchmark at filled context. Zero quality risk, ~1 hour.
2. Re-measure `-ncmoe ∈ {4,8,12,16}` at `-b 1` to resolve the 30.1 tok/s contradiction in §4.2 — it decides
   whether a static split is also viable.
3. Kick off a REAP-192 prune of the existing GGUF in parallel (`poe` or `moecut`), because it is the only
   move that buys hit rate *and* keeps 9/10, and someone already demonstrated 9/10 at 192 experts on this
   exact model.

Cancel the `UD-IQ1_S` download or demote it to a negative control; if you want a 1-bit datapoint, `UD-IQ1_M`
is 4 accuracy points better for 1 GB more and is the only 1-bit rung with defensible numbers.

---

### Appendix: source list

llama.cpp / engine
- https://github.com/ggml-org/llama.cpp/pull/29887 (MoE GPU expert cache, merged 2026-10-07, b11480)
- https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md
- https://github.com/ggml-org/llama.cpp/blob/master/src/llama-moe-cache.cpp (ClassLRU, CRF half-life 128)
- https://github.com/ggml-org/llama.cpp/issues/33817 (Vulkan allocation cap) · /30697 · /31675
- https://github.com/ggml-org/llama.cpp/pull/33327 · /31139 (OOM fallback)
- https://github.com/ggml-org/llama.cpp/discussions/30913 (Radeon VII 16 GB: 11 → 26.5 tok/s)
- https://github.com/dylanatl15/engine-lab (Vulkan-only, upload-overhead analysis, locality ~1/3)
- https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.cpp (Q2_K needs AVX-512)
- https://github.com/ggml-org/llama.cpp/pull/14373 · /27402 (IQ AVX2 panel, MoE ~2× at ≥8 cols)
- https://zyaochen.github.io/zero-to-llama/10-cpu-tuning/ (repack vs tiled vs sgemm vs vec_dot)
- https://github.com/ggml-org/llama.cpp/pull/20454 (REAP tools PR — **closed unmerged**)

Pruning
- https://arxiv.org/abs/2510.13999 · https://www.cerebras.ai/blog/reap
- https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B
- https://huggingface.co/mchen04/Qwen4-35B-A3B-REAP192-8bit-MLX · /Qwen4-35B-A3B-REAP128-4bit-MLX
- https://github.com/lucafulgenzi/moecut · https://github.com/lucafulgenzi/moe-scalpel · https://safaia.net/mynah-org/poe
- https://huggingface.co/6block/Kimi-K3-GGUF (imatrix `counts[]` scoring)
- https://filip-lebiecki.github.io/qwen-moe-pruning/learn/README.html (Qwen3.5-35B-A3B, REAP vs freq vs random)

Quantisation quality
- https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/blob/main/perplexity.md
- https://huggingface.co/ngquocvinh/Qwen4-35B-A3B-GGUF
- https://huggingface.co/dymoo/Qwen4-35B-A3B-Sensitivity · https://huggingface.co/dymoo/Qwen4-35B-A3B-GGUF
- https://unsloth.ai/docs/models/qwen4 · https://unsloth.ai/docs/basics/dynamic-3.0-ggufs
- https://www.hacker-news.news/post/49611128 (Quesma: 1-bit ≈ random on GPQA)
- https://krakowiak.eu/quantization/unsloth-dynamic (top-1 ≠ benchmark score)
- https://github.com/ikawrakow/ik_llama.cpp/discussions/359 (Qwen3-30B-A3B at 8.6 GiB = +9.8% PPL)
- https://modelfit.io/quant-compare/qwen3-30b-a3b/ ("never ranks 2-bit")
- https://arxiv.org/html/2605.23078 (GEMQ: >40% rerouted at 1.5-bit)
- https://www.arxiv.org/pdf/2604.06798 (expert-shift) · https://arxiv.org/html/2506.13329v1 (EAQuant)
- https://arxiv.org/html/2604.13440 (KL Lens on SSM sensitivity)

Hardware / user reports
- https://sonny.firetussin.com/reports/llamacpp-vs-polystrata-12gb/ (RX 6700 XT, Q4_K_M 50.8 vs 28.1)
- https://localusecases.com/use-cases/qwen4-35b-a3b-as-a-daily-local-agent-model-on-a-12-gb-rtx/ (3060/16 GB, 37→60→71)
- https://localusecases.com/use-cases/letting-a-coding-agent-tune-llama-cpp-on-an-8-gb-amd-gpu-3x/ (SMT halves MoE, -ub 2048)
- https://moot.fyi/p/yo8may6mwqphic2t4few8k22/... (DoğukanUrker: 44 short / 25–35 filled, 16 GB RAM)
- https://clipzag.com/watch?v=2yc9M6u6dXM (Ar5en1c: 12 GB, `--fit` 8.8 tok/s trap, cache sizing per context)
- https://pasqualepillitteri.it/en/news/39173/qwen4-35b-a3b-local-speed-vram-pc-mac (roundup table)
- https://llamaperf.com/gpu/rx-6700-xt · https://www.lumeric.app/post/1aaff0da-9301-4c22-9e9f-95d86b43dc61 (6700 XT, 30 tok/s, 6 threads)
