# KV bytes at 500K: 2024-2026 methods, ranked by ms saved per gate

Status: web survey only, 2026-11-30. **No GPU binary was launched, no engine edit.**
Every external number below is from the paper's abstract, HTML table, or a stated result;
the section/table is named where it matters. Our measured numbers are taken as given and
are not re-derived.

This doc is additive to `docs/kv-sota.md` (quantisation/selector survey),
`docs/longctx-sota.md` (retrain-vs-retrofit survey), `docs/read-selector.md` (our pq88w
selector), `docs/refinekv-port.md` (chunk tail), `docs/attn-matching.md` (closed negative),
and `docs/kv-wht.md` (rotation negative). It does not reopen any of those; it asks a
different question: **which 2024-2026 method reduces the bytes actually read per token, or
fixes the 4.13-7.0% selection error that makes our 11.34% sparse path fail QA?**

**Bottom line.** CISA (arXiv:2611.03200) is the only training-free method in this survey
with a 512K result on the closest published topology: 8x fewer KV reads at 512K on
Inkling-Small, -1.45 RULER points in the k=4096 table row (G=16 text summary +1.93), no
gradients. It is #1 for tomorrow's first GPU slot.
RazorAttention is the fallback; Squeezed is the control; RotateKV is the stack. The best
single KV method buys ~17.5 ms conservatively (37 ms at the current 114 GB/s); 50 tok/s
still needs the weight path and barriers to move.

---

## 0. The number we are attacking

Measured 2026-11-30: **68 ms p50 / 14.29 tok/s** at 500K.

| Term | ms | bytes | Note |
|---|---:|---:|---|
| Attention total | 45 | 5.12 GB KV | 8 global full-context visits + 40 SWA-1024 |
| KV read at the implied effective rate | 45 | 5.12 GB | 5.12 / 0.045 = **114 GB/s** |
| KV read at the measured stream ceiling | 22.6 | 5.12 GB | 227 GB/s microbenchmark |
| Kernel/latency/scan gap | 22.4 | — | the difference between the two rows above |
| Dense/loop weights | 11.94 | ~1.5 GB | at machine rate |
| Head | 2.02 | 0.25 GB | 32K candidate list saves 0.2 |
| Experts | 2.4 | ~0.92 GB | at machine rate |
| Other | ~6.6 | — | barriers/dispatch; the named terms sum to 61.4 ms |

The 45 ms row is treated as **read-bound** because the measured sparse path scales with
bytes. If part of it is irreducible compute, the ms saved below are upper bounds; the
conservative 227 GB/s column partially corrects for that. This is a bound, not a phase
decomposition. The measured dependent-read ceiling is **~140 GB/s**; the current 114 and
the pure stream 227 bracket it. At 140 GB/s a 4x cut is worth ~27 ms.

Two consequences drive the ranking:

1. **A bytes-only cut can save at most the KV-read line.** At the current 114 GB/s that
   line is 45 ms; at the 227 GB/s stream ceiling it is 22.6 ms. The truth for a better
   kernel is between. A 4x cut is worth **-34 ms at 114 GB/s** or **-17 ms at 227 GB/s**.
   I rank on the conservative 227 GB/s number; the current kernel gives roughly 2x that.
2. **Selection cuts both the read and the softmax/scan.** That is why a selector that
   passes quality is worth more than a quantiser that only shrinks bytes per key. Our
   current sparse path is already at 11.34% union and 11.1 ms, but 4.13-7.0% output error
   and QA 7/10. The failure is selection quality, not the gather. Short-context sparsity
   is not evidence: at 2K tokens the same selector is **25-49% error**, so every gate here
   is at 128K/500K, not 2K.

**Target arithmetic.** 20 ms at 3.8-4.07 GB total, 60-64% of 320 GB/s. Dense weights + experts + head are
already 2.67 GB, so the KV budget is **1.1-1.4 GB**, i.e. a **3.7-4.5x cut** from 5.12 GB.
A 2x method is a multiplier, not a solution. A 4x method with quality is the program.

The honest scope note: even zero KV read leaves weights 11.94 + head 2.02 + experts 2.4 +
other 6.6 = **23.0 ms before any attention compute**. The 20 ms target also needs the
weight path and barriers to move. KV is necessary, not sufficient. This doc ranks the KV
line only.

---

## 1. Coverage map

| Family | Methods covered | What they attack | Verdict |
|---|---|---|---|
| Cross-layer sharing / merging | YOCO, CLA, MLKV, LCKV, MiniCache, KVMerger, DMS, DMC | bytes per key and residency; only fused reads cut time | MiniCache is the only training-free cross-layer method; 1.53x alone is too small |
| Selection / retrieval heads | CISA, Squeezed Attention, RazorAttention, DuoAttention, RefineKV, Multipole, Q-Filters, SeerAttention, ClusterKV, CriticalKV, KeyDiff, PyramidKV, SnapKV, H2O, Quest, Attention Matching | keys per visit and compute; some also bytes | CISA is the only 512K result on the closest published Inkling topology, and it is training-free |
| Quantisation | RotateKV, PolarQuant, QJL, KVQuant, KIVI, WHT, plain 2/3-bit | bytes per key | 2-bit is plausible again, but only with outlier-aware rotation + sink protection |
| Hybrid / linear retrofit | LightTransfer, SUPRA, LoLCATs, Log-Linear, Mamba-2, Gated DeltaNet, Qwen3-Next, Kimi Linear, MLA | bytes + compute | only LightTransfer is training-free at inference; the rest need training we cannot do |
| Speculative decoding | Lookahead, REST, PLD, EAGLE-3, Medusa, LayerSkip, our suffix test | amortises the KV read over accepted tokens | exact, but acceptance at 500K is the risk; a multiplier, not a standalone |
| Regime-shift selection | 2026 audit, CISA, Q-Filters, Squeezed, CriticalKV, TidalDecode | selection under query shift | static selectors lose; query-visible chunk/cluster selection is the frontier |

---

## 2. Method tables

### 2.1 Selection, retrieval heads, and sparse access

All estimates assume 5.12 GB/token baseline, 227 GB/s stream, and a net saving after the
method's own scan. "Net ms" is conservative; at the current 114 GB/s it is roughly 2x.

| Method (URL) | What they measured | Mechanism | Term attacked | Est. net ms / GB on our table | Quality risk | Gate we can run in <=1 GPU-h | Training? |
|---|---|---|---:|---|---|---|---|
| **[CISA](https://arxiv.org/abs/2611.03200)** (2026) | Inkling-Small, 512K: G=16 text summary **+1.93 pts vs dense**; k=4096/8x **81.33 vs 82.78** (-1.45; text vs table, use the range); k=2048/16x **81.27 vs 80.85** (+0.42); 1M/16x **76.03 vs 78.52** (-2.49); 3.05x one-layer decode at 1M; 1.54x e2e unadjusted (1.12x verbosity-adjusted); paper uses NVFP4 weights | 16-token chunk means; **one index query per KV group**, calibrated by KL to the group-average attention; top-k chunks + recent window + current chunk tail | keys + bytes | 5.12 -> 0.64 GB; **-17.5 ms** (at 114 GB/s: -37 ms) | moderate: calibration may overfit; G=16 128K/256K are -2.94/-2.95; our 5-bit KV differs | CPU: build chunk means + calibrate index query on the 128K dump; 8x/16x; **<=4.0% mean at 12.5% union, margin loss <=2%**. Then 500K A/B | none (calibration only) |
| **[Squeezed Attention](https://arxiv.org/abs/2411.09688)** (2024/25) | **3.1x KV budget with no noticeable loss; 8x with 0.5 point gap** on LLaMA-2-7B-32K, LWM-Text-Chat-1M, Longchat-7B-32K; >4x prefill/generation speedup | offline k-means centroids of keys; query compared with centroids; exact attention only on selected keys | keys + bytes | 5.12 -> 1.65 GB; **-14.8 ms** | moderate: fixed-context assumption; 500K k-means cost; not 512K-tested | CPU: k-means on 128K dump; 3.1x/8x; **<=4.0% at <=12.5% union**; then engine A/B | none |
| **[RazorAttention](https://arxiv.org/abs/2407.15891)** (2024/25) | **>70% KV reduction** (3.125x), LongBench avg -0.16/-0.18/-0.58/+0.04 on four models, 8K-100K; training-free | retrieval heads keep full cache; non-retrieval heads keep local window + **compensation token** for dropped mass | bytes + compute, per head | 5.12 -> 1.54 GB; **-15.3 ms** | moderate: our global layers may be mostly retrieval; no 512K evidence | CPU: per-head remote attention mass on 128K dump; if >=50% heads are local, engine A/B with per-head KV lengths; **<=4.0% error, margin <=2%** | none |
| **[DuoAttention](https://arxiv.org/abs/2410.10819)** (2024) | **2.55x MHA / 1.67x GQA memory; 2.18x/1.50x decode**; 1.73x/1.63x prefill; LongBench/NIAH at 50% KV budget | learned retrieval/streaming head gates; full KV only for retrieval heads | bytes + compute | 5.12 -> 3.07 GB (GQA 1.67x); **-7.5 ms** | low-moderate: 2,000 gate steps; our head split unknown | CPU profile + 2k gate steps is not a 1-h gate; use RazorAttention first | partial (gate training) |
| **[RefineKV](https://arxiv.org/abs/2611.28171)** (2026) | **17.6% of KV per query at 10% output error** on 128K long-context benchmarks; union 96.4%; **7.6x attention, 1.66x decode**; TPOT 15.68 vs 24.43 ms at 128K | cluster importance + distortion from an attention-error bound; exact expansion for important clusters, centroid for the rest | keys + bytes | 5.12 -> 0.90 GB at 17.6% (1.02 GB at the 20% gate); **-17.1 ms** at the gate point | high: 10% error is far above our 4.4% gate; the 4% point needs a larger union | CPU: cluster-risk selector on 128K; target **<=4.0% at <=20% union**; margin <=2% | none |
| **[Multipole Attention](https://arxiv.org/abs/2506.13059)** (2025) | 512-token budget, LongBench-V2 short **40.4 vs 41.5**; 128-token **38.1 vs 41.5**; 2.5x attention batch 1 | semantic k-means clusters; centroids select and approximate the unselected tail | keys + bytes | 5.12 -> 0.64 GB at 8x; **-17.5 ms** | high: 512-token budget at 32K; no 500K | CPU: cluster tail on 128K; <=4.0% at 12.5%; margin <=2% | none |
| **[Q-Filters](https://arxiv.org/abs/2503.02812)** (2025) | **32x**, RULER avg **56.1 vs SnapKV 42.8**; NIAH 99% at 32x, 91% at 64x; zero per-token | one query-SVD direction per head; projection per key at compression time | keys (static prefilter) | 5.12 -> 0.16 GB at 32x; **-20 ms** | high: static; 500K/32x = 15.6K keys, below our mass floor | CPU: prefilter recall at 500K; require >=95% mass retained; use only as prefilter | none (calibration) |
| **[ClusterKV](https://arxiv.org/abs/2412.03213)** (2024/25) | 32K context on LongBench/ZeroScroll, **1k-2k KV budget**, negligible loss; 2x latency, 2.5x throughput | semantic clusters; recall clusters, not pages | keys | 5.12 -> ~0.8 GB at 16%; **-16 ms** | high: 32K only; cluster build at 500K | CPU: cluster recall on 128K; <=4.0% at 12.5% | none |
| **[SeerAttention](https://arxiv.org/abs/2410.13276)** (2024) | **90% sparsity at 32K on LM benchmarks**, minimal PPL loss; **5.67x over FlashAttention-2** | learnable block-level attention gate | keys + compute | 5.12 -> 0.51 GB at 10%; **-19 ms** | high: needs training; 32K only; no 500K | No gate; excluded (learned selector) | yes |
| **[CriticalKV](https://arxiv.org/abs/2502.03805)** (2025/26) | Reduces compression loss by **>half on average across 29 RULER/LongBench datasets**; plug-in | output perturbation includes V and the output projection, not only attention weight | selection quality | no direct byte cut; improves error at fixed union | moderate: eviction-style, needs recall | CPU: value-aware rerank of top-k on 128K; measure error at 11.34%; target -1 point | none |
| **[KeyDiff](https://arxiv.org/abs/2504.15364)** (2025) | 8K budget (~23% reduction), **<0.04% LongBench** drop; 30% lower latency; **31/36 cells** beat trivial baseline under query-agnostic audit | key similarity/diversity; no attention scores | keys (static) | 5.12 -> 3.94 GB; **-4 ms** | low at 23%, but not enough alone | CPU: diversity subset recall; use as a prefilter, not a selector | none |
| **[PyramidKV](https://arxiv.org/abs/2406.02069)** (2024) | **12% KV matches full** on LongBench; 0.7% extreme (+20.5 TREC); **128 entries = 100% NIAH on Llama-3-70B** | layer-wise budget: more cache in lower layers, less in higher | bytes (layer budget) | 5.12 -> 0.61 GB; **-17.9 ms** | high at 500K: static, mass spread; 12% is a 32K result | CPU: per-layer budget from 128K attention mass; <=4.0% at 12%; margin <=2% | none |
| **[SnapKV](https://arxiv.org/abs/2404.14469)** (2024) | 8.2x at 16K; 1024 prompt keys = 92% at 13K avg; NIAH -0.5% at 128K/32x; **query-agnostic audit loses to keep-start+recent by 0.066** | observation-window voting | keys (static) | 5.12 -> 0.64 GB at 8x; **-17.5 ms** | high: static; 2026 audit | Do not lead with it; use as a control arm | none |
| **[H2O](https://arxiv.org/abs/2306.14048)** (2023) | 5x at 20% budget on OPT-30B LM benchmarks; near-full; 1.9x at 7K | heavy-hitter eviction | keys (irreversible) | 5.12 -> 1.02 GB; **-17.1 ms** | high: irreversible; blocks FlashAttention | Not first; closed for our multi-pass loop | none |
| **[Quest](https://arxiv.org/abs/2406.10774)** (2024) | 7.03x attention, 2.23x e2e on LongBench/Passkey; **our data: 12.6% vs 4.6%** | page min/max criticality | keys | 5.12 -> 0.64 GB; -17.5 ms | measured fail | Closed; do not re-run | none |
| **[Attention Matching](https://arxiv.org/abs/2602.16284)** (2026) | 5% cache, 93.7% QASPER F1; **our data: 14-17% at 16% union** | per-key bias + C_v fit to reference queries | keys | 5.12 -> 0.82 GB at 16%; -16 ms | measured fail | Closed; do not re-run | none |
| **[TidalDecode](https://arxiv.org/abs/2410.05076)** (2024/25) | **2.1x decoding latency on LongBench**; selection reuse across consecutive layers; training-free | position-persistent sparse attention: a few full-attention selection layers choose tokens, all other layers reuse the set | scan overhead + cross-layer reuse, not a standalone byte cut | if sparse passes, one gather for 8 layers saves ~5.8 ms; standalone 0 | moderate: selection stability across layers | CPU: Jaccard of selected sets across the 8 global layers on 128K; if >=0.8, fuse the gather; then engine A/B | none |

### 2.2 Cross-layer sharing, merging, and synthesis

The critical distinction: **sharing KV across layers is a residency win, not a bandwidth
win, unless the kernel reads the shared KV once and computes both layers from it.**
CLA says this explicitly: "CLA has no direct effect on the memory bandwidth consumed by the
attention mechanism in each decoding step, because even shared KV cache layers must be
separately re-read from main memory in each attention layer" (arXiv:2405.12981, Sec. 2).
YOCO's cross-decoder has the same property. MiniCache is different because it merges the
two layers into **one direction vector plus per-layer magnitudes**, so a fused kernel can
read one tensor and restore both layers.

| Method (URL) | What they measured | Mechanism | Term attacked | Est. net ms / GB | Quality risk | Gate <=1 GPU-h | Training? |
|---|---|---|---:|---|---|---|---|
| **[MiniCache](https://arxiv.org/abs/2405.14366)** (2024) | **1.53x cross-layer merging alone**; 5.02x with 4-bit KIVI; 41% memory; ~5x throughput; LongBench 35.44 vs 36.41 at 5.02x; LLaMA-3-70B near-zero drop with 87.5% layers merged on COQA | SLERP merge adjacent layers' KV directions, keep per-layer magnitudes and outlier tokens; restore per layer | bytes | 5.12 -> 3.35 GB; **-7.3 ms** (2x on the global line: -11.3 ms) | moderate: adjacent global layers may not be similar; merge can flatten attention (WHT lesson) | CPU: per-token cosine similarity of adjacent global layers on 128K dump; simulate merged KV; **<=4.0% error, margin <=2%**; then fused 2-layer read | none |
| **[KVMerger](https://arxiv.org/abs/2407.08454)** (2024) | **50% and 35% KV budgets**, superior to H2O/CaM on LongBench and ZeroScroll | Gaussian-kernel weighted merging within a layer; merging sets from key similarity | keys | 5.12 -> 2.56 GB at 50%; **-10 ms** | moderate: 500K untested; merge may blur decision margin | CPU: merge tail on 128K; <=4.0% at 50% | none |
| **[DMS](https://arxiv.org/abs/2506.05345)** (2025) | **8x compression with 1K training steps**; Qwen3-8B 8x: GPQA **57.6 vs 58.8**, MMLU-Pro **73.5 vs 74.2**, AIME **73.0 vs 75.0**, MATH 95.5 vs 95.1 | learned delayed eviction: decide now, execute after a sliding window; learn which tokens to evict | bytes + compute | 5.12 -> 0.64 GB; **-17.5 ms** | low if trained; we cannot train on the GGUF | No gate; excluded. Steal **delayed eviction** as a training-free tail rule (see section 7) | yes |
| **[DMC](https://arxiv.org/abs/2403.09636)** (2024) | **8x compression on LLaMA-2-7B LM benchmarks; 44K training steps to CR8** (as reported in DMS) | learned merge/append policy | bytes | ~-17 ms | training | No gate; excluded | yes |
| **[YOCO](https://arxiv.org/abs/2405.05254)** (2024) | **9.4x inference memory at 1M**; 1M NIAH near-perfect; orders-of-magnitude prefill/throughput | one global KV, cross-decoder re-reads it per layer | residency, not bandwidth | 0 ms without fusion; -17.5 ms with fused multi-layer read | training | No gate; excluded. Steal "one cache, many layers"; fuse to get bytes | yes |
| **[CLA](https://arxiv.org/abs/2405.12981)** (2024) | **2x KV**, nearly same accuracy as MQA on 1B/3B LM benchmarks; CLA2 +0.05 PPL | adjacent layers share KV heads | residency | 0 ms without fusion; -8 ms with fused pair | training | No gate; excluded | yes |
| **[MLKV](https://arxiv.org/abs/2406.09297)** (2024) | **6x vs MQA**, Pythia-160M, minimal loss | multiple layers share KV heads | residency | 0 ms without fusion | training | No gate; excluded | yes |
| **[LCKV](https://arxiv.org/abs/2405.10637)** (2024) | All layers share one layer's KV; 26x throughput on LM benchmarks | layer-condensed KV | residency | 0 ms without fusion | training | No gate; excluded | yes |

### 2.3 Quantisation, rotation, and outlier-aware schemes

Our current KV is 5-bit-class; 5.12 GB/token. 2-bit is 2.05 GB (2.5x), 3-bit is 3.07 GB
(1.67x). **Plain 2-bit failed at 23.6% output error, plain 3-bit at 12.2%, and plain WHT
lost QA 6/10 vs 9/10 because it flattened the top1-top2 margin by 3.2%.** The new methods
below are not the same experiment: they change the rotation, the outlier handling, or the
sink protection.

| Method (URL) | What they measured | Mechanism | Est. net ms / GB | Quality risk | Gate <=1 GPU-h | Training? |
|---|---|---|---:|---|---|---|
| **[RotateKV](https://arxiv.org/abs/2501.16383)** (2025) | **2-bit, <0.3 PPL** on LLaMA-2-13B WikiText-2; **<1.7% GSM8K**; 3.97x peak memory; 2.32x decode | channel-reordered FWHT + **pre-RoPE grouped-head rotation** + attention-sink-aware protection | 5.12 -> 2.05 GB; **-12.6 ms** | moderate: 2-bit history is bad, but this is a different rotation; margin must be checked | CPU: 2-bit simulation on 128K; **<=4.4% at 11.34% union, margin <=2%**; then kernel | none (calibration) |
| **[PolarQuant](https://arxiv.org/abs/2502.02617)** (2025) | **>4.2x compression**, best quality vs SOTA on long-context benchmarks | random preconditioning + polar angles; no per-block scales | 5.12 -> 1.22 GB; **-15.6 ms** | moderate-high: 4.2x is ~3.8 bits, not 2-bit; no 500K | CPU: 4.2x simulation; <=4.4% at 12% union; margin <=2% | none |
| **[QJL](https://arxiv.org/abs/2406.03482)** (2024) | **3-bit, >5x memory reduction, no accuracy drop on LLM benchmarks** | JL transform + sign bit; zero overhead | 5.12 -> 1.02 GB; **-17.1 ms** | moderate-high: 3-bit; JL variance at 500K | CPU: 3-bit simulation; <=4.4% at 11.34%; margin <=2% | none |
| **[KVQuant](https://arxiv.org/abs/2401.18079)** (2024) | **3-bit +0.07 PPL; 2-bit +0.33 PPL** (LLaMA-7B WikiText-2 4K); 4.8x at 128K; 4-bit LUT 1.2-1.7x | per-channel pre-RoPE K, per-token V, 1% outliers | 5.12 -> 3.07 GB at 3-bit; **-9 ms** | low-moderate: 3-bit is the safe point; our 3-bit failure may have been a different axis | CPU: 3-bit simulation; <=4.4%; margin <=2% | none (calibration) |
| **[KIVI](https://arxiv.org/abs/2402.02750)** (2024) | 2-bit; GSM8K **-0.76 / -1.90 / -2.35** on Llama-2-7B/13B/Mistral; ~4x | per-channel K, per-token V, 128-token residual | 5.12 -> 2.05 GB; **-12.6 ms** | high: our per-channel arm was worse than per-block | CPU: 2-bit simulation; <=4.4% | none |
| **WHT** (ours) | **-33% storage error** on our 16K KV; QA **6/10 vs 9/10**; margin -3.2% | plain Hadamard rotation before quantisation | -12.6 ms if 2-bit | measured fail: flattens attention | Closed; do not re-run plain WHT | none |
| **Plain 2-bit** (ours) | **23.6% output error on our 16K QA** | RTN | -12.6 ms | measured fail | Closed | none |
| **Plain 3-bit** (ours) | **12.2% output error on our 16K QA** | RTN | -9 ms | measured fail | Closed | none |

### 2.4 Hybrid / linear-attention retrofit

The only training-free retrofit here is LightTransfer: it keeps the pretrained weights and
replaces *lazy* layers' full attention with streaming attention. SUPRA, LoLCATs, Log-Linear,
Mamba-2, Gated DeltaNet, Qwen3-Next, Kimi Linear, and MLA all require training or a
different architecture; they are excluded but their mechanisms are recorded in section 7.

| Method (URL) | What they measured | Mechanism | Est. net ms / GB | Quality risk | Gate <=1 GPU-h | Training? |
|---|---|---|---:|---|---|---|
| **[LightTransfer](https://arxiv.org/abs/2410.13846)** (2024/26; formerly SimLayerKV) | **2.17x throughput**, **<1.5% LongBench** loss with **half the layers lazy**; training-free for long-context understanding | identify lazy layers (recent/initial tokens); replace full attention with streaming attention | 5.12 -> 2.56 GB; **-11.3 ms** (compute also falls) | moderate: lazy count may be <4/8; reasoning needs minimal fine-tune | CPU: lazy score per global layer on 128K; if >=3/8 lazy, engine A/B; **QA >=9/10, margin <=2%** | none for understanding; minimal FT for reasoning |
| **[SUPRA](https://arxiv.org/abs/2405.06640)** (2024) | Linearises pretrained LLMs to RNNs at **5% of training cost**; competitive on LM benchmarks but long-context shortfalls | uptrain softmax attention into linear attention | -45 ms if perfect | high: still uptraining | No gate; excluded | yes |
| **[LoLCATs](https://arxiv.org/abs/2410.10254)** (2024/25) | **40M tokens, 0.2% of prior params**, +20 MMLU; first linearised 70B/405B; single 40GB GPU | attention transfer + LoRA | -45 ms if perfect | high: 40GB GPU, no PyTorch checkpoint | No gate; excluded | yes |
| **[Log-Linear Attention](https://arxiv.org/abs/2506.04761)** (2025/26) | O(T log T) training, **O(log T) decode**, hierarchical states on Mamba-2/Gated DeltaNet benchmarks | log-linear attention built on linear attention | -45 ms if perfect | high: trained architecture | No gate; excluded | yes |
| **[Mamba-2](https://arxiv.org/abs/2405.21060) / [Gated DeltaNet](https://arxiv.org/abs/2412.06464) / Qwen3-Next (blog) / [Kimi Linear](https://arxiv.org/abs/2510.26692)** | Trained from scratch; 75% KV in Kimi Linear, 3:1 GDN in Qwen3-Next; LM/long-context benchmarks | linear-attention hybrids | -45 ms if perfect | not applicable | No gate; excluded | yes |
| **[MLA](https://arxiv.org/abs/2405.04434)** (2024) | **93.3% KV reduction** vs DeepSeek-67B; MMLU **59.0 vs 57.5**, BBH **50.7 vs 46.6** | joint low-rank K/V | -45 ms if perfect | not applicable | No gate; excluded | yes |
| **[NSA](https://arxiv.org/abs/2502.11089) / [MoBA](https://arxiv.org/abs/2502.13189) / [DSA](https://arxiv.org/abs/2512.02556) / [RTPurbo](https://arxiv.org/abs/2605.16928)** | NSA 11.6x decode at 64K; MoBA 95.31% prefill sparsity at 1M, RULER 128K -0.31; DSA top-2048 at 128K, 6-7x cost; RTPurbo >97% at 512K | native/learned sparse attention | -45 ms if perfect | not applicable without training | No gate; excluded | yes (RTPurbo ~600 self-distill steps) |

### 2.5 Speculative decoding and KV reuse

Speculative decoding is the only **exact** lever here: verification preserves the target
distribution. It amortises the KV read over accepted tokens, so it is a multiplier after
sparsity, not a replacement for it. Our own 128K test measured **1.48-1.50 accepted
tokens/pass** and **<1.15x** wall-time at 4K; it was parked because the drafter overhead
ate the gain. At 500K the read dominates, so the same acceptance is worth more.

| Method (URL) | What they measured | Mechanism | Est. net ms / GB | Quality risk | Gate <=1 GPU-h | Training? |
|---|---|---|---:|---|---|---|
| **[Lookahead Decoding](https://arxiv.org/abs/2402.02057)** (2024) | **1.5x-2.3x** speedup on code/text benchmarks; exact; training-free | parallel candidate verification; one KV read for a batch of candidates | 68 -> 45 ms at 1.5x; **-22.7 ms** | moderate: acceptance at 500K | CPU: suffix oracle on 500K trace; if >=1.5 accepted, GPU batched verify; **>=1.25x wall** | none |
| **[REST](https://arxiv.org/abs/2311.08252)** (2023/24) | **1.62x-2.36x** on code/text, training-free | retrieval draft from context | -22.7 ms at 1.5x | moderate: retrieval quality | same as Lookahead | none |
| **[PLD / suffix](https://arxiv.org/abs/2304.04408)** (2023) | ~2.4x on code; training-free | n-gram/suffix lookup | -22.7 ms at 1.5x | low on code, low on prose | same; our 128K suffix measured 1.48-1.50 | none |
| **[EAGLE-3](https://arxiv.org/abs/2503.01840)** (2025) | **6.5x on five tasks**, 1.4x over EAGLE-2 | trained draft head | -45 ms at 3x | low if trained; cannot train | No gate; excluded | yes |
| **[Medusa](https://arxiv.org/abs/2401.10774)** (2024) | 2.2-3.6x on MT-Bench | trained heads | -22.7 ms | training | No gate; excluded | yes |
| **[LayerSkip](https://arxiv.org/abs/2404.16710)** (2024) | 1.8x on LM benchmarks | trained early-exit | -22.7 ms | training | No gate; excluded | yes |
| **Our suffix test** (2026) | **1.48-1.50 accepted/pass at 128K; <1.15x at 4K** | n-gram/suffix | -15 ms at 1.5x | measured; 500K unknown | CPU oracle; GPU verify | none |

---

## 3. Ranked shortlist (<=8)

Score = **conservative net ms saved x P(pass) / GPU-hours**. "Conservative" is the
227 GB/s stream rate; at the current 114 GB/s the ms column is roughly 2x. P(pass) is a
subjective probability that the method clears **<=4.0-4.4% output error at the stated
union, margin loss <=2%, QA >=9/10**, based on evidence distance (same model family, same
context length, same byte regime), not on optimism.

| Rank | Method | Net ms saved (conservative) | P(pass) | GPU-h | Score | Evidence distance | First gate |
|---:|---|---:|---:|---:|---:|---|---|
| **1** | **CISA chunk-index + calibrated group query** | **17.5** | **0.55** | 0.5 | **19.3** | **Inkling-Small, 512K, 7 global/35 SWA; 42 vs our 48 layers (closest topology, not same checkpoint)** | CPU 128K dump: 8x/16x, <=4.0% at 12.5%, margin <=2%; then 500K A/B |
| **2** | **RazorAttention head split** | **15.3** | **0.50** | 0.5 | **15.3** | 8K-100K LongBench, no 512K; training-free | CPU per-head remote mass; if >=50% local, engine A/B |
| **3** | **Squeezed Attention centroids** | **14.8** | **0.45** | 0.5 | **13.3** | 3.1x no loss, 8x 0.5 point at 32K-1M; fixed-context | CPU k-means on 128K; 3.1x/8x; <=4.0% at 12.5% |
| **4** | **LightTransfer lazy-layer streaming** | **11.3** | **0.50** | 0.5 | **11.3** | 2.17x, <1.5% LongBench, half layers; no 512K | CPU lazy score; if >=3/8 global lazy, engine A/B |
| **5** | **RotateKV 2-bit outlier-aware** | **12.6** | **0.35** | 0.5 | **8.8** | 2-bit <0.3 PPL, <1.7% GSM8K; not 500K | CPU 2-bit simulation; <=4.4% at 11.34%; margin <=2% |
| **6** | **RefineKV cluster risk + exact expansion** | **17.1** | **0.25** | 0.5 | **8.6** | 17.6% at 10% error, 128K; our gate is 4% | CPU cluster selector; <=4.0% at <=20% |
| **7** | **PyramidKV per-layer budget** | **17.9** | **0.22** | 0.5 | **7.9** | 12% KV at 32K; static; 500K mass spread | CPU per-layer budget; <=4.0% at 12% |
| **8** | **MiniCache cross-layer merge** | **7.3** | **0.45** | 0.5 | **6.6** | 1.53x cross-layer; deep-layer similarity; no 500K | CPU cosine + merged-KV error; <=4.0%; then fused 2-layer read |

**Just outside:** spec decoding (22.7 ms at 1.5x, P 0.28, 1.0 GPU-h -> 6.4; a multiplier,
not a standalone), TidalDecode (2.1x decode, selection reuse; an enabler after a selector
passes), DuoAttention (2.55x/1.67x, P 0.40, 1.0 GPU-h -> 6.1; needs 2k gate steps),
Q-Filters (32x static, P 0.15; 500K keeps 15.6K keys below the mass floor),
ClusterKV (32K only), CriticalKV (quality enabler, no byte cut), KeyDiff (23% only).

### Why this order

**1. CISA is first because it is the only method in this survey with a published 512K
result on the Inkling family, the closest published topology to ours.** The paper's Inkling-Small is
42 layers, 7 global + 35 SWA, 32 query heads, 8 KV heads, head dim 128; ours is 48 layers,
8 global + 40 SWA. It is not the same checkpoint. At 512K, the k=4096 row is RULER
81.33 vs 82.78 (-1.45), the k=2048/16x row is 81.27 vs 80.85 (+0.42), and the G=16 text
summary is +1.93; at 1M/16x it is -2.49. That is not a 4% output-error guarantee, but it is
the closest evidence we have, and
the mechanism directly addresses our measured failure: **one index query per KV group,
calibrated to the group-average attention**, instead of our per-query PQ score. The
calibration is the missing ingredient; the 16-token chunk mean is not exotic. It also cuts
compute (1/8 of keys), unlike quantisation. Expected net 17.5 ms conservative, 37 ms at the
current 114 GB/s.

**2. RazorAttention is the best zero-selector byte cut.** 70% KV reduction, training-free,
one compensation token, FlashAttention-compatible. If >=50% of our global KV heads are
local, it cuts both read and compute by ~half. The reason it is #2, not #1: the 70% is a
LongBench 8K-100K result, and our global layers may be exactly the retrieval layers. The
CPU gate is decisive and cheap: per-head remote attention mass on the 128K dump.

**3. Squeezed Attention is the strongest "no-loss at 3.1x" selection result.** 3.1x with no
noticeable loss, 8x with 0.5 point, >4x kernel speedup, training-free. It assumes a large
fixed context, which our 500K conversation is. The risk is the 500K k-means cost and the
fact that the 8x point is 32K-1M, not 512K. It is the natural control arm for CISA in the
same GPU slot.

**4. LightTransfer is the only training-free hybrid retrofit.** 2.17x throughput, <1.5%
LongBench, half the layers lazy. If 4 of our 8 global layers are lazy, replacing them with
streaming attention is a ~2x cut on the global line, and it cuts compute too. The risk is
that our 8 global layers are the retrieval layers and none are lazy; the CPU lazy score
settles it.

**5. RotateKV is the 2-bit method that is not our failed 2-bit.** Plain 2-bit was 23.6%
error; RotateKV adds channel-reordered FWHT, pre-RoPE grouped-head rotation, and
attention-sink protection, and reports <0.3 PPL at 2-bit on LLaMA-2-13B, <1.7% GSM8K,
3.97x peak memory. It is a bytes-only cut (compute unchanged), so it is a stack with
selection, not a standalone. If the margin gate passes, it jumps to #2 because it
multiplies with CISA/Razor.

**6. RefineKV has the best selection theory and the worst current number for us.** 17.6% KV
at 10% output error is not our gate; at 4% it will need a larger union, and the gain shrinks.
It is worth one CPU arm because its cluster-risk criterion is the principled version of our
chunk tail, but it should not take the first GPU slot.

**7. PyramidKV is the simplest layer-budget method.** 12% KV matches full on LongBench,
128 entries give 100% NIAH on Llama-3-70B. But it is static and 32K-tested; at 500K the mass
is spread over 180K-500K keys in 18/24 heads, and the 2026 audit says static budgets lose
under query shift. Low probability, high upside, cheap gate.

**8. MiniCache is the only training-free cross-layer method, but 1.53x alone is not enough.**
It becomes interesting when fused: one shared direction + per-layer magnitudes means one
read serves two layers. The quality risk is real (merge can flatten attention, the WHT
lesson), and our adjacent global layers may not be similar. The CPU cosine gate is cheap;
the fused kernel is the expensive part. Rank it #8 as a stack, not a solution.

---

## 4. The single best first GPU slot: CISA, with Squeezed as the control

**Run CISA's selector on the existing 128K dump, not a new kernel.** The first slot should
answer one question: *can a calibrated group index query + 16-token chunk means beat our
4.13-7.0% selection error at 8-16x compression?* If yes, the 500K engine A/B is a
formality. If no, we have learned that the error is not the query calibration, and we pivot
to RazorAttention in the same hour.

### 4.1 CPU pre-screen (before the slot, ~1-2 h)

Use the real 128K dump, layer 5, 128 queries, 129,152 keys, 3,072 query-head pairs, the
same evaluator as `docs/read-selector.md`.

1. Build 16-token chunk means `r_j = mean(k_u for u in chunk j)` per KV group.
2. Build candidate index queries from the query-head projections in each KV group plus their
   average (CISA's H+1 candidates).
3. For each candidate, compute the group-average dense attention distribution on a
   calibration split (even queries), and choose the candidate with the lowest KL to it
   (CISA Eq. 6-7). No gradients.
4. Select top-k chunks with a 128-page (2K-token) recent window and the current chunk tail.
5. Evaluate on odd queries at:
   - **8x**: k = 4096 chunks at 512K geometry (12.5% of tokens; 3906 at 500K),
   - **16x**: k = 2048 chunks (6.25% at 512K; 1953 at 500K).
6. Report mean/p90/p99 output error, top1-top2 margin, entropy, top-10 mass, union.

**Pass:** mean <=4.0% at <=12.5% union and <=4.4% at <=6.25%, margin loss <=2% vs dense.
**Fail:** >5% at 12.5%, or margin loss >2%. In that case run the Squeezed k-means arm on the
same split (k-means with 32-key clusters, query-vs-centroid selection) before touching the
GPU.

### 4.2 GPU slot (<=1 h, one job)

If the CPU gate passes, run the 500K decode A/B with the pre-built selector:

- dense arm: current 68 ms p50;
- CISA arm: chunk-index selector at 8x (and 16x if the CPU margin allows);
- same binary, same bank, same seed, 64 tokens, cold; one job on the card;
- measure p50, attention term, bytes/token, QA at 3 seeds.

**Pass:** attention <=28 ms, token <=51 ms, QA >=9/10 at 3 seeds, margin loss <=2%.
**Strong pass:** token <=45 ms (CISA at the current 114 GB/s has 37 ms of read saving, so
this is plausible if the selector's scan is 2-3 ms).
**Fail:** QA <9/10 or margin >2%; do not ship; go to RazorAttention.

### 4.3 Why not RazorAttention first

RazorAttention is simpler and could be a 30-minute CPU profile + one A/B. But its 70%
number is 8K-100K LongBench, and our global layers may be the retrieval layers, so the
upside could collapse to 1.2x. CISA has a 512K result on the closest published topology, and its failure
mode (calibration overfit) is measurable on the CPU before spending the GPU. The expected
information per GPU-hour is higher for CISA.

### 4.4 What would change the decision

- CISA CPU error >5% at 12.5% -> RazorAttention becomes #1; run its per-head profile.
- Razor profile <25% local heads -> drop Razor to #5; Squeezed becomes #2.
- RotateKV 2-bit passes <=4.4% and margin <=2% -> it jumps to #2 (stack with CISA).
- LightTransfer lazy count >=4/8 -> it jumps into the top 3 (cuts compute too).
- Spec decode acceptance >=2.0 at 500K -> it jumps into the top 3 (exact, multiplier).

---

## 5. What the 2024-2026 work actually changes

### 5.1 Static selection is dead; query-visible chunk/cluster selection is the frontier

The 2026 matched-budget audit (arXiv:2607.11942) is the negative result that matters:
under a query-agnostic protocol, only **KeyDiff** beats a best-of-3 trivial baseline
consistently (**31/36 cells**); **SnapKV loses to "keep the start and the recent window" by
0.066** on RULER-8192. The per-method drop from query-aware to query-agnostic is ordered by
how much of the question is visible in the scoring signal, from **+0.198 for SnapKV** to
**+0.011 for KeyDiff**. Our loop re-selects per visit, which is the one advantage we must
keep. A selector that does not see the current query is measuring question leakage.

CISA, Squeezed, RefineKV, and Multipole are all query-visible and chunk/cluster-level.
That is the design space that survives the audit. Quest's page min/max and Attention
Matching's fixed set are the counterexamples, and both failed on our data.

CISA is a **read-side** method: it keeps the full KV for later queries, so it does not
reduce capacity. That is the right target for us; the cache already fits, and the binding
term is bytes read. Do not confuse it with eviction.

**Query-conditioned covariance is already our best idea, and it has three published
descendants.** Our `Sigma_q` whitening cut 8 B/key error from 6.50% to 4.82% at f=10% on
the 128K dump (`docs/read-selector.md`). Q-Filters uses a query-SVD direction; Squeezed
compares the query with centroids; CISA calibrates one index query per KV group. The next
experiment is not a new codec: it is to refit `Sigma_q` **per visit** (or per KV group) and
test whether the held-out error at 11.34% union falls below 4.0%. A learned selector
(SeerAttention, DSA's lightning indexer) needs training; a tiny logistic reranker on CPU is
legal, but the linear PQ is already near the ceiling and the first slot should go to the
calibration/refit arm. Per-visit re-ranking is our advantage; TidalDecode's per-layer reuse
is the complement (reuse within a token, re-rank across tokens).

### 5.2 Cross-layer sharing is residency, not bandwidth, unless fused

CLA says it explicitly; YOCO's cross-decoder has the same re-read. The only way to turn
sharing into bytes is to **fuse the layers into one kernel**: read the shared/merged KV
once, compute each layer's Q against it, restore per-layer magnitudes. MiniCache's
direction+magnitude representation is the training-free way to make that legal; TidalDecode's
position-persistent selection is the token-level equivalent. Neither is a drop-in kernel
today. Rank them as stack enablers, not first moves.

**Training-free DMS port.** DMS's useful ingredient is not the learned gate; it is the
delay between the eviction decision and execution (**256-token window** in the paper). We
can test it without training: keep a 256-token shadow FIFO, merge/drop only tokens older
than the window, and measure output error at 11.34% union on the 128K dump. Gate: <=4.0%
mean, margin <=2%; expected -0.3 to -0.8 point at the same union. CPU-only, a stack, not a
first move.

### 5.3 2-bit is back, but only with outlier-aware rotation and sink protection

Plain 2-bit (23.6%), plain 3-bit (12.2%), and plain WHT (QA 6/10) are not the same
experiment as RotateKV. RotateKV's three ingredients are: channel reordering before FWHT,
pre-RoPE grouped-head rotation, and attention-sink protection. The first two target the
outlier channels that made our per-block codec fail; the third targets the massive
activations that carry the decision margin. If we re-enter 2-bit, it must be with all
three, and the gate must be margin-first, not MSE-first.

### 5.4 Linear hybrids are training; the only training-free retrofit is lazy-layer streaming

SUPRA (5% of training cost), LoLCATs (40M tokens, 40GB GPU), Log-Linear (O(T log T)
training), Mamba-2/Gated DeltaNet/Qwen3-Next/Kimi Linear (from scratch), and MLA (from
scratch) are all out of reach for a 2-bit GGUF on a 10 GB card. LightTransfer is the one
that keeps the weights and replaces only lazy layers with streaming attention; that is the
mechanism to port. It is also the only "hybrid" that can be tested in a CPU profile.

### 5.5 Speculative decoding is exact but acceptance-limited; it is a multiplier

EAGLE-3's 6.5x needs a trained draft head we cannot train. Lookahead (1.5-2.3x) and REST
(1.62-2.36x) are training-free and exact, but they need a batched verify kernel that reads
the KV once for K+1 candidates. Our own suffix test measured 1.48-1.50 accepted/pass at
128K and <1.15x at 4K; at 500K the read-dominated regime makes the same acceptance worth
more. Re-open it after a selector passes, not before.

### 5.6 The missing instrument is still margin, not MSE

The WHT result is the sharpest lesson in the repo: every reconstruction metric improved and
QA lost 3 points because the top1-top2 margin fell 3.2%. Every gate in this doc therefore
has a margin clause. A method that improves mean error but flattens the decision is a
regression, not a win. This is why CISA's calibrated index query and RotateKV's sink
protection are ranked above methods with better mean-error headlines.

---

## 6. Gate protocol (use this for every row)

### 6.1 CPU gate (128K dump; no GPU)

- Evaluator: union-softmax output error on 3,072 query-head pairs, same as
  `docs/read-selector.md`; report mean, p90, p99, worst pair.
- Decision metrics: top1-top2 relative margin, entropy, top-10 mass, maxprob, all vs dense.
- Acceptance: mean <=4.0% at <=12.5% union (8x) or <=4.4% at <=6.25% (16x);
  margin loss <=2%; p99 not worse than the current pq88w+tail by more than 2 points.
- Held-out split: fit on even queries, evaluate on odd. No fitting on the evaluation set.

### 6.2 GPU gate (500K; one job)

- Same binary, same bank, same seed, cold; 64 tokens; record device usage in the raw log.
- p50, attention term, bytes/token, QA at 3 seeds (not one 10-question run).
- Acceptance: QA >=9/10 at 3 seeds; margin loss <=2%; attention <=28 ms; token <=51 ms.
- If the method is a stack, A/B one layer at a time; do not compose two unmeasured changes.

### 6.3 Byte accounting

- Baseline: 5.12 GB/token, 45 ms attention, 114 GB/s implied.
- Stream ceiling: 227 GB/s; dependent-read 140 GB/s; gather 90 GB/s; scan 53.5 GB/s at
  true 500K geometry.
- Report both the conservative (227 GB/s) and the current-rate (114 GB/s) saving; never
  quote only the optimistic one.

### 6.4 Decision rule

Pre-register pass/fail before seeing the numbers. A 10-question QA cannot resolve two
points; use 3 seeds. A kernel A/B must run at m=1 and pass QA, not only cos. Isolated wins
do not compose; measure the composed token.

---

## 7. Excluded: requires training we cannot do

These are not failures of the method; they are the wrong lever for a fixed 2-bit GGUF on a
10 GB card. The "steal" column is the mechanism worth porting, per the repo's methodology
rule.

| Method | Measured number | Why excluded | Mechanism worth stealing |
|---|---|---|---|
| **YOCO** | 9.4x memory at 1M; 1M NIAH near-perfect | from-scratch decoder-decoder | one global KV, many layers; fuse the read |
| **CLA** | 2x KV; +0.05 PPL at 3B | from-scratch; explicit no bandwidth benefit | adjacent-layer sharing; MiniCache is the post-hoc version |
| **MLKV** | 6x vs MQA; Pythia-160M | uptraining | layer groups share KV heads; head-budget prior |
| **LCKV** | all layers one KV; 26x throughput | from-scratch | extreme sharing; only with fused attention |
| **DMS** | 8x, 1K steps; Qwen3-8B within 1.5 pts | needs logit-distill training; no PyTorch checkpoint | **delayed eviction**: decide now, evict after a window |
| **DMC** | 8x on LLaMA-2-7B LM benchmarks; 44K steps to CR8 | training | merge-vs-append policy; DMS says eviction is enough |
| **MLA** | 93.3% KV reduction | from-scratch | joint low-rank K/V; Palu (arXiv:2407.21118) is the post-hoc shadow and is dominated |
| **NSA** | 11.6x decode at 64K | pretraining | hierarchical block selection; not post-hoc |
| **MoBA** | 95.31% prefill sparsity; RULER -0.31 | pretraining; generation is full attention | block routing; prefill-only, not our decode read |
| **DSA** | top-2048; 6-7x cost | continued training | lightning indexer; the index query idea is in CISA |
| **RTPurbo** | >97% sparsity at 512K; 2.01x at 1M | ~600 self-distill steps; no checkpoint | top-p selection + distillation; not 1 GPU-hour |
| **Log-Linear** | O(T log T), O(log T) decode | trained architecture | hierarchical states; no post-hoc |
| **SUPRA** | 5% of training cost | uptraining | linearisation with a learned feature map |
| **LoLCATs** | 40M tokens, 0.2% params, 40GB GPU | 40GB GPU; no PyTorch | attention transfer + LoRA; not our card |
| **EAGLE-3** | 6.5x | trained draft head | multi-layer feature fusion; not training-free |
| **Medusa** | 2.2-3.6x | trained heads | parallel heads; not training-free |
| **LayerSkip** | 1.8x | trained early-exit | self-speculative; not training-free |
| **DuoAttention** | 2.55x/1.67x memory; 2.18x/1.50x decode | 2,000 gate steps; no PyTorch | retrieval/streaming split; RazorAttention is the training-free version |

---

## 8. References

- CISA, *Retrofitting Dense Attention Models with Chunk-Indexed Sparse Attention*, 2026.
  https://arxiv.org/abs/2611.03200
- Squeezed Attention, *Accelerating Long Context Length LLM Inference*, 2024/25.
  https://arxiv.org/abs/2411.09688
- RazorAttention, *Efficient KV Cache Compression Through Retrieval Heads*, 2024.
  https://arxiv.org/abs/2407.15891
- DuoAttention, *Efficient Long-Context LLM Inference with Retrieval and Streaming Heads*, 2024.
  https://arxiv.org/abs/2410.10819
- RefineKV, *Query-Adaptive KV Cache Compression via Attention-Error Bounds*, 2026.
  https://arxiv.org/abs/2611.28171
- Multipole Attention, 2025. https://arxiv.org/abs/2506.13059
- Q-Filters, *Query-Aware Compression for KV Cache*, 2025. https://arxiv.org/abs/2503.02812
- SeerAttention, *Learning Intrinsic Sparse Attention in Your LLMs*, 2024.
  https://arxiv.org/abs/2410.13276
- ClusterKV, *Manipulating LLM KV Cache in Semantic Space*, 2024/25.
  https://arxiv.org/abs/2412.03213
- CriticalKV, *Optimizing KV Cache Eviction from an Output Perturbation Perspective*, 2025/26.
  https://arxiv.org/abs/2502.03805
- KeyDiff, *Key Similarity-Based KV Cache Eviction*, 2025.
  https://arxiv.org/abs/2504.15364
- PyramidKV, *Dynamic KV Cache Compression based on Pyramidal Information Funneling*, 2024.
  https://arxiv.org/abs/2406.02069
- SnapKV, *LLM Knows What You Are Looking For Before Generation*, 2024.
  https://arxiv.org/abs/2404.14469
- H2O, *Heavy-Hitter Oracle for Efficient Generative Inference*, 2023.
  https://arxiv.org/abs/2306.14048
- Quest, *Query-Aware Sparsity for Efficient Long-Context LLM Inference*, 2024.
  https://arxiv.org/abs/2406.10774
- Attention Matching, *Fast KV Compaction via Attention Matching*, 2026.
  https://arxiv.org/abs/2602.16284
- SwaT, 2026. https://arxiv.org/abs/2610.15095
- MiniCache, *KV Cache Compression in Depth Dimension*, 2024.
  https://arxiv.org/abs/2405.14366
- KVMerger, *Model Tells You Where to Merge*, 2024. https://arxiv.org/abs/2407.08454
- DMS, *Inference-Time Hyper-Scaling with KV Cache Compression*, 2025.
  https://arxiv.org/abs/2506.05345
- DMC, *Dynamic Memory Compression*, 2024. https://arxiv.org/abs/2403.09636
- YOCO, *You Only Cache Once*, 2024. https://arxiv.org/abs/2405.05254
- CLA, *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention*, 2024.
  https://arxiv.org/abs/2405.12981
- MLKV, *Multi-Layer Key-Value Heads*, 2024. https://arxiv.org/abs/2406.09297
- LCKV, *Layer-Condensed KV Cache*, 2024. https://arxiv.org/abs/2405.10637
- RotateKV, *Accurate and Robust 2-Bit KV Cache Quantization via Outlier-Aware Adaptive Rotations*, 2025.
  https://arxiv.org/abs/2501.16383
- PolarQuant, *Quantizing KV Caches with Polar Transformation*, 2025.
  https://arxiv.org/abs/2502.02617
- QJL, *1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead*, 2024.
  https://arxiv.org/abs/2406.03482
- KVQuant, *Towards 10 Million Context Length LLM Inference with KV Cache Quantization*, 2024.
  https://arxiv.org/abs/2401.18079
- KIVI, *Plug-and-Play 2bit KV Cache Quantization with Streaming Asymmetric Quantization*, 2024.
  https://arxiv.org/abs/2402.02750
- LightTransfer (formerly SimLayerKV), *Your Long-Context LLM is Secretly a Hybrid Model*, 2024/26.
  https://arxiv.org/abs/2410.13846
- SUPRA, *Linearizing Large Language Models*, 2024. https://arxiv.org/abs/2405.06640
- LoLCATs, *On Low-Rank Linearizing of Large Language Models*, 2024/25.
  https://arxiv.org/abs/2410.10254
- Log-Linear Attention, 2025/26. https://arxiv.org/abs/2506.04761
- Mamba-2, 2024. https://arxiv.org/abs/2405.21060
- Gated DeltaNet, 2024. https://arxiv.org/abs/2412.06464
- Kimi Linear, 2025. https://arxiv.org/abs/2510.26692
- MLA, *DeepSeek-V2*, 2024. https://arxiv.org/abs/2405.04434
- NSA, *Native Sparse Attention*, 2025. https://arxiv.org/abs/2502.11089
- MoBA, *Mixture of Block Attention*, 2025. https://arxiv.org/abs/2502.13189
- DSA, *DeepSeek-V3.2*, 2025. https://arxiv.org/abs/2512.02556
- RTPurbo, 2026. https://arxiv.org/abs/2605.16928
- EAGLE-3, 2025. https://arxiv.org/abs/2503.01840
- Medusa, 2024. https://arxiv.org/abs/2401.10774
- LayerSkip, 2024. https://arxiv.org/abs/2404.16710
- Lookahead Decoding, 2024. https://arxiv.org/abs/2402.02057
- REST, *Retrieval-Based Speculative Decoding*, 2023/24. https://arxiv.org/abs/2311.08252
- PLD, *Prompt Lookup Decoding*, 2023. https://arxiv.org/abs/2304.04408
- 2026 audit, *How Query Visibility Changes KV-Cache Compression Rankings*, 2026.
  https://arxiv.org/abs/2607.11942
- TidalDecode, *Fast and Accurate LLM Decoding with Position Persistent Sparse Attention*, 2024/25.
  https://arxiv.org/abs/2410.05076

---

### One-line answer

**Run CISA's calibrated group-index selector on the existing 128K dump first; if it gets
<=4.0% at 12.5% union with margin intact, it is the only method that combines a 4x+ byte
cut, a compute cut, closest-topology 512K evidence, and no training. RazorAttention is the
fallback; Squeezed is the control; RotateKV is the stack.**
