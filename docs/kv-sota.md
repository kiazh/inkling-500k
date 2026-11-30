# KV-cache compression and selection: SOTA audit for the 500K read bottleneck

Status: web survey only, 2026-11-29. **No GPU run, no engine edit.** Every number below is
from the paper's own abstract, HTML table, or stated result; the table/section is named where
it matters. Our measured numbers are taken as given and are not re-derived.

The question: on a 10 GB RX 6700, Inkling-2-Mini reads **5.1 GB of KV per token at
233 GB/s = 25.3 ms**, 39% of a 65 ms token. 18 of 24 heads have 180K-500K keys above 1e-6
weight; top-64K holds only 17-73% of mass. Our query-whitened 8 B/key PQ selector reaches
4.82% output error at a 23% union for 2.02 ms. Which published techniques actually reduce the
read term, and what does their selector cost?

## Bottom line

1. **The read is bytes/key times keys/query, and the literature only has two multiplicative
   knobs.** Quantisation/low-rank/head-sharing cut bytes per key; selection cuts keys per
   query. A selector helps only when its own scan is much cheaper than the keys it removes.
   Our 8 B/key scan is 0.6% of the KV bytes (32 MB vs 5.1 GB); its 2.02 ms is ALU/latency, not
   bandwidth. That is why it is already near the right design point, and why further selector
   micro-optimisation buys at most ~2 ms while 2-bit KV buys ~15 ms.

2. **The strongest deployable lever is 2-3 bit KV, not a better selector.** KVQuant is the
   best quality-per-bit evidence: **+0.07 PPL at 3-bit, +0.33 PPL at 2-bit** (LLaMA-7B,
   WikiText-2, 4K; Table 1). KIVI's 2-bit is cheaper to implement but costs **0.76 GSM8K
   points on Llama-2-7B, 1.90 on 13B, 2.35 on Mistral-7B** (Table 3). Both are tuning-free.
   Applied to us: 5 bits/value -> 3 bits is 5.1 -> 3.06 GB, 25.3 -> 15.2 ms; 2 bits is
   2.04 GB, 25.3 -> 10.1 ms. At the existing 23% union: 3.71 ms (3-bit) or 2.47 ms (2-bit)
   plus the 2.02 ms selector.

3. **The strongest 2025-26 conceptual result is that a fixed subset cannot work; the fix is
   query-adaptive clusters plus approximation of the unselected tail.** RefineKV measures
   **17.6% of the KV per query at 10% output error, but the union over queries is 96.4%**
   (arXiv:2611.28171, Fig. 1). It gets **7.6x attention-phase and 1.66x decode speedup**, with
   selection included in a 15.68 vs 24.43 ms TPOT at 128K. Multipole Attention gets the same
   effect with semantic clusters: **40.4 vs 41.5** at a 512-token budget on LongBench-V2,
   **2.5x** attention at batch 1 (arXiv:2506.13059). This is the design our PQ selector should
   borrow from: keep exact top-k, but represent the dropped 77% with 32-token centroids instead
   of discarding it.

4. **Cross-layer sharing is a residency win, not a read-traffic win.** CLA says it explicitly:
   "CLA has no direct effect on the memory bandwidth consumed by the attention mechanism in
   each decoding step, because even shared KV cache layers must be separately re-read from
   main memory in each attention layer" (arXiv:2405.12981, Sec. 2). YOCO's cross-decoder has
   the same property: one cached KV, re-read by every cross-layer. Our 2.62 GB already fits in
   10 GB, so this family does not touch the 25.3 ms term. MLA is different only because it
   shrinks the per-token element count itself (4-14% of MHA), and it needs training.

5. **No paper reports a 500K, 2-bit, selector-cost-included result.** The longest quality
   evaluations here are KVzip at 170K, RefineKV at 128K, YOCO at 1M (retrieval only), and most
   quantisation papers at 4K-32K. Every 2-bit number below is a 128K gate, not a 500K
   guarantee. The 2026 audit (arXiv:2607.11942) also shows that query-aware benchmarks flatter
   static selectors; under query-agnostic reuse SnapKV **loses to "keep the start and the recent
   window" by 0.066** on RULER-8192. Our 48-visit loop is exactly the query-agnostic-reuse
   setting, except that we can re-select per visit, which is the one advantage we must keep.

## Cost model: where a selector is allowed to sit

At 500K the eight global visits read 4.04M key-visits; the 40 sliding visits read 40,960, i.e.
1% of the traffic. Each key is 8 KV heads x 128 dims x 2 (K,V) x 5 bits = 1.26 KB. Hence
4.04M x 1.26 KB = 5.1 GB. A selector that reads `b` bytes/key pays `4.04M x b` bytes and must
save `(1-u) x 5.1 GB`, where `u` is the union it keeps. At 8 B/key the scan is 32 MB, 0.63% of
the KV; even at 36 B/key (the old q2 scan) it is 2.8%, but the ALU cost was 9.05 ms because it
did 128 MACs/key. The selector's cost is therefore **ops/key and latency, not bytes/key**, once
it is under ~16 B/key.

All time projections below scale the **measured 25.3 ms**, not the nominal 5.1 GB / 233 GB/s =
21.9 ms; the measured term carries ~15% overhead above the pure byte floor. So "2 bits" means
`25.3 x 0.4 = 10.1 ms`, and its 2.04 GB is the byte-equivalent, not a second timing model.

This is the test the literature usually fails to report. Several papers report end-to-end
latency with selection folded in (RefineKV, Quest), or report only throughput at batch > 1
(KIVI, GEAR), or report only accuracy and no latency at all (QAQ, FastGen, InfLLM). We mark
those "not reported" rather than assuming they are free.

## Ranked table: deployable without retraining

"Compression" is storage or access relative to fp16/full, as the paper defines it. "Quality
cost" is the paper's own metric, not our output-error metric. "Selector/scan" is the cost of
choosing what to read, excluding the attention over what was chosen.

| # | Technique (arXiv) | Compression / access | Measured quality cost | Selector / scan cost | Retrain-free | Verdict for our case |
|---:|---|---|---|---|---|---|
| 1 | **KVQuant** 3-bit, per-channel pre-RoPE K + per-token V + 1% outliers (2401.18079) | 4.8x (13.3 vs 64.0 GB at 128K) | +0.07 PPL (5.75 vs 5.68), LLaMA-7B, WikiText-2 4K; 2-bit +0.33 | No selector. 4-bit LUT kernels 1.2-1.6x K, 1.3-1.7x V vs fp16 matvec; 3-bit kernel ms **not reported** | Yes (16x2K calibration) | **Safest byte cut.** 5.1 -> 3.06 GB, 25.3 -> 15.2 ms full union; 3.71 ms + 2.02 at 23%. Do first if 2-bit fails the gate. |
| 2 | **KIVI** 2-bit, per-channel K + per-token V, 128-token fp16 residual (2402.02750) | ~4x KV (2.6x peak incl. weights) | GSM8K 12.74 vs 13.50 (-0.76) Llama-2-7B; 20.77 vs 22.67 (-1.90) 13B; 36.01 vs 38.36 (-2.35) Mistral; LongBench 44.27 vs 44.52 | No selector; dequant fused in Triton; batch-1 ms **not reported** (2.35-3.47x throughput is batch-driven) | Yes | **Aggressive byte cut.** 5.1 -> 2.04 GB, 25.3 -> 10.1 ms; 2.47 ms + 2.02 at 23%. Gate at 128K; the 128-token residual is negligible at 500K, so the 4x is real. |
| 3 | **RefineKV** cluster risk + exact expansion (2611.28171) | 17.6% of KV per query at 90% mass | 10% attention-output error at 17.6%; union 96.4% across queries | Cluster score per 32 tokens; **included** in TPOT 15.68 vs 24.43 ms at 128K; 7.6x attention, 1.66x decode | Yes | **Best selection design.** Confirms our non-sparsity and gives the tail-approximation recipe; target 23% -> 14-16% union at 4.82% error. |
| 4 | **DuoAttention** retrieval/streaming head split (2410.10819) | 2.55x MHA, 1.67x GQA memory; 25% retrieval heads | LongBench at 50% budget; best trade-off vs H2O/SnapKV in Table 1 | **Zero at inference**; one-time gate optimisation, 2,000 steps, thousands of params, synthetic data | Partial (gate training only) | **Zero-selector byte cut.** If 4/8 global KV heads are streaming, 25.3 -> 12.6 ms; multiplicative with quantisation. Profile first. |
| 5 | **Multipole Attention** semantic clusters + centroid approximation (2506.13059) | 90-95% sparsity; 512-token budget | LongBench-V2 short: 40.4 vs 41.5 (-1.1) at 512; 38.1 vs 41.5 (-3.4) at 128; Quest 22.2 at 512 | Centroid lookup + cluster update **3-6%** of FlashDecoding runtime; 2.5x attention batch 1 | Yes | **Best alternative to RefineKV.** Semantic (not contiguous) clusters; approximates the tail instead of dropping it. Cluster build is the cost. |
| 6 | **PQCache** PQ codes for KV retrieval (2407.12820) | 1/10 tokens accessed | +4.60% over baselines on InfiniteBench; within 0.70% of oracle | PQ codes 1/128 of KV; search overlapped with GPU; **standalone selector ms not reported** | Yes (CPU k-means at prefill) | **Our selector's published ancestor.** Validates 8 B/key-style PQ; hides the cost we measured. Our whitened 8 B version is the improved, cost-transparent one. |
| 7 | **Q-Filters** query-SVD projection (2503.02812) | 32x (NIAH), 64x reported | RULER avg 56.1 vs SnapKV 42.8 at 32x; NIAH 99% at 32x, 91% at 64x (K-norm 63%) | One projection per key at compression; **zero per-token**; calibration 20x2048, 3k SVD | Yes | **Cheapest static filter.** Query-agnostic; at 500K 32x = 15.6K keys, below our measured mass floor. Use as a prefilter, not the answer. |
| 8 | **ZipCache** 4/2-bit mixed by saliency (2405.14256) | 4.98x (3.2 bits/value) | Mistral 41.24 vs 41.62 (-0.38); Llama-2-7B 13.50 vs 14.18 (-0.68); LLaMA3-8B 53.75 vs 55.88 (-2.13) at 4.69x | Probe attention on **10% of tokens**; 56.9% decode reduction at 4K vs MiKV; selector ms **not reported** | Yes | 5x at 3.2 bits is real, but the 10% probe is ~2.5 ms at our scale before any saving. Mixed evidence on Llama-3. |
| 9 | **GEAR** quant + low-rank + sparse residual (2403.05527) | 3.6x at "2-bit" (27.5% of fp16); 3.1x at 4-bit (32.4%) | GSM8K 12.63 vs 13.50 (-0.87) Llama-2-7B; 47.01 vs 49.89 (-2.88) Llama-3-8B; LongBench 27.90 vs 26.82 | No selector; fused dequant; low-rank SVD per batch; component ms **not reported** | Yes | **Residuals eat the ratio.** "2-bit" is 3.6x, not 8x; at that size KVQuant 3-bit is smaller and cleaner. Skip unless residual quality is needed. |
| 10 | **KVzip** query-agnostic reconstruction scoring (2505.23416) | 3-4x | Negligible on QA/retrieval/reasoning/code, up to 170K | Reconstruction scoring at compression; ~2x FlashAttention decode | Yes | **Reuse-oriented.** Good when one cache serves many questions; our loop re-selects per visit, so the one-time scoring cost buys less. |
| 11 | **Compactor** approximate leverage scores (2507.08143) | 68% memory reduction (3.1x) | Full LongBench at 68% reduction; 27 tasks | Leverage scores; Triton kernels; selector ms **not reported** | Yes | Query-agnostic; the 2026 audit says query visibility changes rankings. Good baseline, not a 500K per-query selector. |
| 12 | **ShadowKV** low-rank K + CPU V + sparse selection (2410.21465) | 1.56% sparse budget; low-rank K | Accuracy at 1.56%; 3.04x throughput at 122K | Selection fused; V offload; ~7 TB/s equivalent on A100 | Yes | Offload is unnecessary for our 2.62 GB; the low-rank-K idea could cut K bytes, but reconstruction + PCIe is the wrong trade on 10 GB. |
| 13 | **Quest** page min/max criticality (2406.10774) | Loads 1/page_size of KV + top-k pages | Passkey 100% at 1% budget; PG19/LongBench near full | 1/16 of KV metadata + top-k 5-10 us; 7.03x attention, 2.23x end-to-end | Yes | **Already rejected on our data.** At 128K, page min/max candidate recall 0.31-0.39 at 20-25% budget, 14.6-17.8% output error (docs/read-selector.md). |
| 14 | **SnapKV** observation-window voting (2404.14469) | 8.2x memory at 16K; 1024 prompt keys = 92% at 13K avg | Negligible on 16 datasets at 13K avg; NIAH -0.5% at 128K/32x | **Zero per-token**; one-shot prefill over a 32-token window | Yes | At 500K, 1024 keys = 0.2%; the 2026 audit has it losing to keep-start+recent under query-agnostic reuse. Not a sole mechanism. |
| 15 | **PyramidKV** layer-wise budget allocation (2406.02069) | 12% KV matches full; 0.7% (128) extreme | LongBench matches full at 12%; NIAH 100% with 128 entries on Llama-3-70B | SnapKV-style selection; **zero per-token**; layer budgets static | Yes | 12% of 500K = 60K keys; plausible, but no 500K evidence and our 8 global layers are already a fixed asymmetric budget. |
| 16 | **H2O** heavy-hitter eviction (2306.14048) | 5x (20% budget) | Near-full on OPT-30B short tasks (COPA 84 vs 85, etc.) | No separate selector: uses full attention scores each step; 1.9x latency at 7K | Yes | **Irreversible.** Early tokens are evicted before later queries; Quest authors note it blocks FlashAttention. Wrong for a 500K multi-pass loop. |
| 17 | **InfLLM** block representatives + local window (2402.04617) | 1-2 reps per 128-token unit; 12K local window | ∞-Bench avg 57.7 vs Mistral 25.2 (length extrapolation, not native 500K) | Query vs 1-2 reps/unit (~1/64 of keys); selector ms **not reported** | Yes | Solves 8K-model extrapolation, not a native 500K model; CPU offload of units. Not our bottleneck. |
| 18 | **FastGen** per-head adaptive policies (2310.01801) | 44.9% pruned at 45% win rate, 65B; 50% compressed beats 15% fixed | 512-token prompts only | Profiling at prefill; per-token ms **not reported** | Yes | Short-context evidence; per-head policy is interesting, but no 500K/LongBench-grade result. |
| 19 | **Palu** post-hoc low-rank KV (2407.21118) | 2x at 50%; 7.59x with 3-bit on Mistral/LongChat | Llama-2-7B PPL 5.62 vs 5.47 (+0.15) J-LRD, 6.01 (+0.54) fast G-LRD; Llama-3-8B 9.12 vs 8.28 (+0.84) / 10.11 (+1.83) | No selector; 1.89x attention at 50%, 2.91x with quant | Yes (calibration/SVD) | **Dominated for us.** Our 5-bit is already 3.2x; 2x more puts us at 2.5 bits, below KVQuant 3-bit quality. |
| 20 | **QAQ** quality-adaptive quantisation (2403.04643) | 7.5-9x at <1% drop; "10x remains high" | HellaSwag/PIQA/MathQA zero-shot, <1% drop at 7.5-9x | No selector; per-token CPU<->GPU requantisation; **latency not reported** | Yes | No kernel and a CPU copy of the unquantised cache; wrong for a 10 GB card. |

## Ranked separately: requires training or a different architecture

These are not failures; they are the wrong lever for a fixed 2.62 GB cache on a 10 GB card.
They are ranked by how much they would change the read if we could retrain.

| # | Technique (arXiv) | Compression | Measured quality cost | Selector / scan | Retrain? | Verdict |
|---:|---|---|---|---|---|---|
| T1 | **MLA** joint low-rank K/V (2405.04434) | 93.3% vs DeepSeek-67B; 4% of MHA elements at large scale, 14% small | Better than MHA: MMLU 59.0 vs 57.5, BBH 50.7 vs 46.6 | None | Yes, from scratch | The existence proof that low-rank KV can be lossless. Not retrofittable; Palu is the post-hoc shadow of it. |
| T2 | **CLA** cross-layer KV sharing (2405.12981) | 2x (CLA2) | 3B: 12.99 vs 12.94 (+0.05 PPL); CLA3/4 still Pareto-better than MQA but worse than CLA2 at equal bytes | None; **explicitly no bandwidth benefit** | Yes, from scratch | Residency only. Our 2.62 GB fits; CLA does not reduce the 5.1 GB stream. |
| T3 | **YOCO** decoder-decoder, cache once (2405.05254) | Lx (12x for 12 layers); 1M in 12.4 GB | On par with StableLM-3B-4E1T on the eval harness; 1M NIAH near-perfect | None; cross-decoder re-reads the global KV per layer | Yes, from scratch | Memory once, not bandwidth once. 43.1 vs 4.5 tok/s at 512K is prefill/batch, not our decode read. |
| T4 | **MLKV** multi-layer KV heads (2406.09297) | 6x vs MQA | Minimal on Pythia-160M (uptrained) | None | Yes (uptraining) | Shows 6 layers can share at small scale; no 26B evidence; same bandwidth caveat. |
| T5 | **LCKV** layer-condensed KV (2405.10637) | All layers share one layer's KV; 26x throughput | Competitive LM/downstream after training | None | Yes | Extreme cross-layer sharing; same re-read caveat; not a post-hoc fix. |
| T6 | **NSA** native sparse attention (2502.11089) | 11.6x decode, 9.0x forward, 6.0x backward at 64K | Maintains or exceeds full attention | Hardware-aligned, learned | Yes, pretraining | The strongest trainable sparse attention; out of scope for a fixed checkpoint. |
| T7 | **RecSA** recursive sparse attention (2611.07232) | O(log L) selection; 3.8x decode at 524K | RULER 60.5 vs 40.0 best baseline at 1M | O(log L) per query | Yes (distilled, 0.62B tokens on Qwen3-4B) | 2026 SOTA at 1M; proves hierarchical selection, but needs training and a tree. |
| T8 | **MoBA** mixture of block attention (2502.13189) | 1M context, learned block routing | Competitive long-context; deployed at Kimi | Learned router | Yes | Trainable; not a post-hoc selector. |

## What the 2025-26 work actually changes

**RefineKV (2611.28171)** is the paper to read twice. It measures the same phenomenon we did:
per-query subsets are small (17.6% at 10% error), but their union is 96.4% of the cache, and
removing the last 64 tokens (attention locality) does not close the gap. It then builds a
cluster-wise risk score from an upper bound on attention-output error, with two terms:
**importance** (cluster attention mass) and **distortion** (how tightly the cluster's logits
are packed). Important clusters get exact tokens; unimportant ones get a centroid. At 128K it
reports **7.6x attention speedup and 1.66x decode**, with selection inside a **15.68 vs 24.43
ms** TPOT. Cluster size 32 is the default; 16 and 64 are slightly worse in its Table 3.

**Multipole Attention (2506.13059)** reaches the same place from semantic k-means: centroids
select and also approximate the unselected. At a 512-token budget it is **40.4 vs 41.5**
baseline on LongBench-V2 short, while Quest collapses to **22.2**; at 128 tokens it is **38.1
vs 41.5**. Its fast cluster update costs **3-6%** of FlashDecoding runtime, and it gets **2.5x**
attention at batch 1 (4.5x at batch 16). This is the strongest evidence that *approximating*
the tail, not just dropping it, is what buys quality at aggressive sparsity.

**Q-Filters (2503.02812)** is the cheapest static option: a single query-SVD direction per
head, one projection per key at compression time, no per-token work. It gets **56.1 RULER avg
vs SnapKV 42.8 at 32x**, and **99% NIAH at 32x, 91% at 64x**. But it is query-agnostic: at
500K, 32x keeps 15.6K keys, and our measured mass is spread over 180K-500K keys in 18/24
heads. It is a good prefilter (score keys once, store 1 bit/key), not a replacement for the
per-query scan.

**DuoAttention (2410.10819)** is the only method here that cuts bytes with **zero per-token
selector cost**. It classifies heads as retrieval (full KV) or streaming (constant KV) using a
2,000-step optimisation over a few thousand gate parameters on synthetic data, then applies
full attention only to retrieval heads. It reports **2.55x memory / 2.18x decode for MHA,
1.67x / 1.50x for GQA**, and best LongBench trade-off at a 50% budget. For us the global
layers are the whole read; if half of their KV heads are streaming, the 25.3 ms halves. The
gate is a per-KV-head attention-mass profile on the existing 128K dump, no GPU training.

**The 2026 audit (2607.11942)** is the negative result that matters most. Under a matched
budget and a query-agnostic protocol (compress once, answer later), of five methods sharing an
attention backend only **KeyDiff** beats a best-of-3 trivial baseline consistently (31/36
cells); **SnapKV loses to "keep the start and the recent window" by 0.066**. The per-method
drop from query-aware to query-agnostic is ordered by how much of the question is visible in
the scoring signal, from **+0.198 for SnapKV** (the question sits in its 64-token observation
window) to **+0.011 for KeyDiff** (no query term). The lesson for our loop: a selector that
does not see the current query is not measuring importance, it is measuring question leakage.
Our per-visit PQ scan is on the right side of this line; SnapKV/PyramidKV static selection is
not.

**KVzip (2505.23416), Compactor (2507.08143), KV^2 (2610.03198), CompressKV (2606.24467)**
are the query-agnostic reuse line. KVzip gets 3-4x with ~2x decode to 170K; Compactor gets 68%
memory reduction at full LongBench; KV^2 gets +40 RULER points at a 2% budget on 16K;
CompressKV keeps 97% at 3% KV. They are strong when one document serves many questions, which
is not our per-token loop: we re-select 48 times per token and can afford a query-aware scan.

**Expected Attention (2510.00636)** predicts future attention in closed form from activation
distributions, training-free, and reports **50% compression with no NIAH loss** and strong
RULER/LongBench at high ratios. It is the best "score once, no query" method after Q-Filters,
but it still commits to a subset; the 2026 audit's warning applies.

**PQCache (2407.12820)** and **ShadowKV (2410.21465)** are the systems ancestors of our
selector. PQCache retrieves with PQ codes at **1/128 of the KV bytes**, gets **+4.60%** over
baselines at 1/10 tokens and within **0.70%** of oracle, but reports no standalone selector
milliseconds; the search is overlapped with GPU work. ShadowKV uses low-rank K + CPU-offloaded
V at a **1.56%** sparse budget and **3.04x** throughput at 122K. Neither is a drop-in for a
10 GB card with the KV already resident, but PQCache validates the 8 B/key direction.

## The top three worth implementing

### 1. 2-bit KV with per-channel K, per-token V, 1% outliers, fused dequant

**Why:** it is the only single change that gets the attention term under 5 ms without touching
selection. At 5 bits/value we read 5.1 GB; at 2 bits the same 4.04M key-visits read
**2.04 GB**, i.e. **25.3 -> 10.1 ms** at full union. At the existing 23% union the measured
6.18 ms attention becomes **2.47 ms**, plus the 2.02 ms selector = **4.49 ms**.

**Evidence:** KVQuant 2-bit with 1% outliers is **+0.33 PPL** (6.01 vs 5.68) on LLaMA-7B,
WikiText-2 4K; its 3-bit is **+0.07 PPL**. KIVI 2-bit costs **-0.76 GSM8K** on Llama-2-7B,
**-1.90** on 13B, **-2.35** on Mistral-7B, and **-0.25** on LongBench average; its 2.6x peak
memory includes weights, but the KV itself is 4x. These are the best 2-bit numbers published,
and they are still 4K-13K measurements.

**How:** keep the existing q4 attention kernel and add a fused 2-bit unpack in the K/V load
path; do not add a separate dequant pass. KVQuant's own 4-bit kernels are **1.2-1.6x (K)** and
**1.3-1.7x (V)** faster than fp16 matvec, so the dequant is hideable when it is fused. No
paper reports batch-1 2-bit latency; that is the measurement to make.

**Gate:** on the 128K dump, output error must stay <=4.82% at the 23% union. If 2-bit fails,
3-bit KVQuant ( **+0.07 PPL**, 5.1 -> 3.06 GB, 25.3 -> 15.2 ms, 3.71 ms + 2.02 at 23%) is the
fallback. Do not ship 2-bit on PPL evidence alone.

### 2. Cluster-risk selection with tail approximation, on top of the 8 B/key PQ

**Why:** our selector is already cheap (2.02 ms, 0.6% of KV bytes); the remaining quality cost
is the 77% of keys it drops. RefineKV shows that representing the unselected clusters with
centroids, instead of discarding them, keeps error at **10% while reading only 17.6% per
query**, and its union is **96.4%**. If we hold our 4.82% error and cut the union from 23% to
15%, the 2-bit attention term goes from 2.47 to **1.61 ms**, total **3.63 ms** with the
selector. That is the difference between "under 5 ms" and "near the 3.75 ms gate".

**Evidence:** RefineKV's **7.6x attention / 1.66x decode** and **15.68 vs 24.43 ms** TPOT at
128K, selection included; Multipole's **40.4 vs 41.5** at a 512-token budget and **3-6%**
cluster-update overhead. The risk score's two terms (importance x distortion) are exactly the
two failure modes we measured: dropping a high-mass cluster, and merging a cluster whose keys
disagree under the query.

**How:** keep the whitened PQ for the top 10-15%; build 32-token contiguous K/V centroids at
prefill (one K centroid + one V centroid per 32 keys = 16 B/key if stored fp16, i.e. 64 MB at
4M keys = 0.27 ms of extra read); score clusters with the same whitened query; expand the top
clusters to exact tokens, and add the centroid attention term for the rest in one softmax. Our
existing 8 B/key scan already gives the per-key ordering; the centroids only need to catch the
tail.

**Gate:** on the 128K dump, measure union at fixed 4.82% error. If it is <18%, ship; if it is
18-23%, the centroid read is not paying for itself and the 2-bit cut alone is the better trade.

### 3. DuoAttention-style retrieval/streaming split of the 8 global KV heads

**Why:** it is the only published method that removes bytes with **zero per-token selector
cost**. DuoAttention reports **1.67x memory and 1.50x decode for GQA** (2.55x/2.18x for MHA)
at a 25% retrieval-head ratio. Our read is almost entirely the eight global visits; if four of
the eight global KV heads are streaming, the 2-bit + 23% union attention falls from 2.47 to
**1.24 ms**, and the selector (if it only scans retrieval heads) from 2.02 to **1.01 ms**,
total **2.25 ms**.

**Evidence:** the 2,000-step gate optimisation uses only a few thousand parameters and
synthetic data; it is not weight retraining. The paper's 50%-budget LongBench result is the
best trade-off among H2O/SnapKV/FastGen baselines in its Table 1. The risk is model-specific:
if all eight global heads are retrieval heads, there is no win.

**How:** profile per-KV-head attention mass on the 128K dump. Define a head as streaming if
<5% of its mass falls outside the last 1024 tokens across the measured queries. Implement two
caches (full for retrieval heads, 1024-token ring for streaming) and one attention kernel that
dispatches per head. This is the same shape as the existing 8-global/40-sliding split, one
level down.

**Gate:** at least 50% of global KV heads must classify as streaming, or stop. If the split is
30%, the 1.5x decode number does not transfer and the engineering is better spent on #1/#2.

**Stack, not a claim:** 2-bit x 15% union x 50% heads = 5.1 GB x 0.4 x 0.15 x 0.5 = **0.153
GB**, about **0.66 ms** of read plus ~1.0 ms of selector = **1.7 ms** attention. That meets the
3.75 ms attention gate. It does **not** make the token 20 ms: the other 39.7 ms of the 65 ms
token is weights/experts and is untouched by any KV method here. Do not report 50 tok/s from a
KV-only change.

## What not to implement, and why

- **H2O-style online eviction.** It needs the full attention score vector each step to
  accumulate heavy hitters, and eviction is irreversible. Quest's authors note H2O "needs to
  compute the complete O(n^2) attention map and thus is unable to use FlashAttention". At 500K
  the early context is evicted before the later passes can query it.
- **SnapKV/PyramidKV as the sole selector.** Zero per-token cost is attractive, but 1024 keys
  at 500K is 0.2%, and the 2026 audit has SnapKV losing to keep-start+recent under
  query-agnostic reuse (-0.066). PyramidKV's 12% is layer budgeting, not a per-query selector;
  it is complementary to a query-aware scan, not a replacement.
- **Quest page min/max.** We already measured the failure at 128K: 0.31-0.39 candidate recall
  at 20-25% block budget and 14.6-17.8% output error (docs/read-selector.md). The paper's
  passkey result is real but does not transfer to a spread softmax.
- **GEAR/ZipCache/QAQ as the first move.** GEAR's 2-bit is 3.6x after residuals; ZipCache's
  10% probe is ~2.5 ms at our scale; QAQ has no kernel and copies the unquantised cache to
  CPU. KVQuant 3-bit is smaller and cleaner than GEAR at the same quality.
- **Retraining for CLA/YOCO/MLA/NSA.** CLA explicitly does not reduce per-step bandwidth;
  YOCO caches once but re-reads per cross-layer; MLA is the right architecture but needs
  pretraining. These would be correct if we were designing Inkling-3, not serving a fixed
  checkpoint.
- **Palu at 50%.** It is deployable, but +0.15 PPL (J-LRD) to +0.54 (fast G-LRD) on Llama-2-7B
  and +0.84 to +1.83 on Llama-3-8B is worse than KVQuant 3-bit at a comparable byte budget.
  Our cache is already 3.2x smaller than fp16; another 2x lands at 2.5 bits/value.
- **Trusting a 2-bit number at 500K.** No paper measures it. The longest evidence is 170K
  (KVzip, query-agnostic) and 128K (RefineKV, selection). The 2-bit quality numbers above are
  4K-13K. Gate at 128K, then 500K.

## Evidence gaps this survey could not close

1. **No selector-cost standard.** Quest reports 1/page_size metadata plus 5-10 us top-k;
   RefineKV reports TPOT with selection included; PQCache overlaps it; SnapKV/PyramidKV have
   zero per-token cost by construction. KIVI/GEAR/KVQuant/QAQ report no selector because they
   have none, but their dequant latency at batch 1 is also missing. Only KVQuant gives a
   kernel-level speedup (1.2-1.7x at 4-bit); 2/3-bit kernel ms is not reported.
2. **No 500K quantisation quality.** All 2-bit evidence is <=13K for KIVI/GEAR, 4K for
   KVQuant, 128K for KVzip/RefineKV. Error compounding over 500K is unmeasured.
3. **No per-KV-head retrieval ratio for Inkling.** DuoAttention's 25% is Llama-2-7B; our
   model's loop may have made all eight global heads retrieval heads.
4. **No apples-to-apples union metric.** RefineKV's 17.6%/96.4% is per-query/union on
   Llama-3.1-8B; ours is 4.82%/23% over 3,072 query-head pairs on the 128K dump. The
   qualitative conclusion (union >> per-query subset) matches; the absolute numbers do not
   transfer.

## Verification notes

- KIVI: Table 1 (2-bit configurations), Table 3 (KIVI-2 vs 16-bit across Llama-2-7B/13B,
  Falcon, Mistral; GSM8K 12.74 vs 13.50), Table 4 (LongBench 44.27 vs 44.52), Sec. 4.2.4
  (2.6x peak, 2.35-3.47x throughput, A100).
- GEAR: Table 2 (2-bit 27.5% KV, GSM8K 12.63 vs 13.50; Llama-3 47.01 vs 49.89; LongBench
  27.90 vs 26.82), Sec. 4.2 (fused dequant, low-rank/sparse time, V100 batch 18).
- ZipCache: Table 3 (4.98x, Mistral 41.24 vs 41.62; Llama-2 13.50 vs 14.18; LLaMA-3 53.75 vs
  55.88 at 4.69x), Sec. 5.3 (10% probe, 56.9% decode reduction at 4K).
- KVQuant: Table 1 (3-bit 5.75, 2-bit 6.01 vs 5.68; 128K KV sizes), Table 6 (4-bit kernel
  1.2-1.6x K / 1.3-1.7x V at 2K-16K, A6000).
- QAQ: Tables 1-3 (7.477-9.024x at <1% drop; 10x claim; CPU copy/requantisation in Sec. 3.6).
- Quest: Sec. 3.2 (page min/max, 1/page_size + top-k 5-10 us), Sec. 4.2 (7.03x attention,
  2.23x end-to-end), Table 1 (passkey 100% at 1% budget).
- H2O: Table 1 (20% budget, OPT-30B), Table 3 (1.9x latency at 7K+1K, A100), Sec. 3
  (accumulated attention scores).
- SnapKV: Table 1/2 (1024 keys, 92% at 13K avg; NIAH -0.5% at 128K/32x), Sec. 5.3 (3.6x,
  8.2x at 16K).
- PyramidKV: Table 1 (12% KV matches full), abstract (0.7%, 128 entries, Llama-3-70B NIAH).
- InfLLM: Sec. 3.2 (128-token units, representative tokens), Table 1 (∞-Bench 57.7 vs 25.2),
  Sec. 3.3 (CPU offload, 100K on 26 GB).
- FastGen: Table 1 (44.9% pruned at 45% win, 65B; 50% compressed beats 15% fixed), Sec. 5.1
  (512-token prompts).
- YOCO: Table 4 (quality on par), Sec. 4.2 (12.4 GB at 1M; 43.1 vs 4.5 tok/s at 512K), Sec. 2
  (Lx cache).
- CLA: Table 5/Table 7 (3B 12.94 -> 12.99 at 2x; H32-MQA 13.34 at same bytes), Sec. 2
  ("no direct effect on memory bandwidth").
- MLA: Table 1 (per-token elements), Table 9 (15.6K vs 110.6K small; 34.6K vs 860.2K large;
  MMLU 59.0 vs 57.5).
- Palu: Table 1 (50% compression, 5.62/6.01 vs 5.47; Llama-3 9.12/10.11 vs 8.28), Sec. 4.3
  (1.89x, 2.91x, RTX 4090).
- RefineKV: Fig. 1 (17.6% per query, 96.4% union), Sec. 5.2/Table 3 (15.68 vs 24.43 ms,
  1.56x; 7.6x attention, 1.66x decode), Sec. 5.3 (cluster size 32).
- Multipole: Table 1 (40.4 vs 41.5 at 512; 38.1 vs 41.5 at 128), Sec. 5.2 (2.5x at batch 1,
  3-6% cluster update).
- Q-Filters: Table 1 (RULER 56.1 vs 42.8 at 32x), Sec. 4.2 (NIAH 99% at 32x, 91% at 64x),
  Sec. 4.3 (no per-token cost; TTFT).
- DuoAttention: Table 1 (LongBench at 50% budget), Sec. 4.2 (2.55x/1.67x, 2.18x/1.50x),
  Sec. 3.2 (2,000 steps, gates).
- PQCache: Table 3 (1/10 tokens, +4.60%, within 0.70% of Oracle), Sec. 3.2 (PQ codes 1/128
  KV, overlapped search).
- ShadowKV: abstract/Table 1 (1.56% budget, 3.04x at 122K), Sec. 3 (low-rank K + CPU V).
- KVzip: abstract (3-4x, ~2x decode, 170K).
- Compactor: abstract (68% memory reduction, full LongBench, 27 tasks).
- Audit: abstract (144,300 paired evals; SnapKV -0.066; KeyDiff 31/36; Delta +0.198 to +0.011).
- NSA: Sec. 5.3 (11.6x decode, 9.0x forward, 6.0x backward at 64K).
- RecSA: abstract (60.5 vs 40.0 RULER at 1M; 3.8x decode at 524K; 0.62B tokens).

All URLs were fetched 2026-11-29; the HTML table numbers above were read from the linked
arXiv HTML/abstract, not from blog summaries.
