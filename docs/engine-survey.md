# Engine survey: who has already run 500K, on what, and what we can take

Date 2026-11-29. Web research only; no GPU, no local engine work.
Question: has anyone demonstrated 500K context on a 10 GB consumer GPU at usable
speed, and if so, what did they do that we did not?

Method: searched engine docs, GitHub issues/PRs, Hugging Face discussion threads,
community benchmark repos and papers. Every row below is labelled **measured**
(someone reports running it and gives a number), **config** (the engine/model
allows it, nobody reports running it at that length), or **projected** (our
arithmetic). Marketing pages are cited only where no measured source exists, and
are marked as such.

Two definitions matter throughout:

- **Capacity**: the KV/weights fit and the run completes.
- **Usable**: capacity plus a measured decode rate, plus retrieval that still works.

A config flag is not a measurement. A load test is not a decode test.

---

## 0. The answer first

**500K on a single consumer GPU is not novel.** It has been measured at 16 GB and
24 GB, on the same model we run, at 16.9 to 122 tok/s:

| Where | Model | Context | Decode |
|---|---|---|---|
| RTX 4090 Laptop 16 GB, llama.cpp b12631 | Inkling-2-Mini IQ3_XXS | 499K filled | 16.9 tok/s |
| RTX 4090 24 GB, Flint | Inkling-2-Mini | 1,048,107 | 39.8 tok/s |
| RX 7900 XTX 24 GB, LexiEngine | Inkling-2-Mini | 523,264 | 39.5 tok/s |
| RTX 4090 24 GB, Strata | Qwen3.8-Flash-Next 125B | 476,820 prompt | 122.0 tok/s |

**500K on a 10 GB card is a different story.** We found no measured decode at
500K with a model larger than ~4B on 10 GB. The closest 10 GB results are:

- Qwen3.5-2B, 512K, RTX 3080 10 GB: **fits** with zero spill, but 3-needle recall
  is **0.333** and no decode rate is reported (Andrew Rose, E21).
- Qwen3.5-4B, 704K, RTX 3080 10 GB: one community run, prefill 662 tok/s, peak
  9,784 MiB, **no decode number** (llamaperf).
- Qwen3.5-4B, 512K, same card, stricter harness: **fails by ~808 MiB** of KV
  (Andrew Rose). The 4B result is therefore harness- and ubatch-dependent, not a
  clean fit.

So: **500K on 10 GB exists only as a capacity stunt with a small dense model.
500K on 10 GB with a 26B MoE at 13 tok/s has not been published.** That is the
claim our result can make. It is a *memory-floor* claim, not a context-length
claim and not a speed claim: at 499K we are 21% slower than the same model on a
16 GB laptop, and 1.6-7x slower than 24 GB engines.

Honesty caveat, from our own log: 499,995-key decode at 13.1-13.3 tok/s and
9.39 GB device is measured; 500K **answer quality is not yet passing** (thinking
loops, zero verified answers). Capacity and speed are ours; usable quality is
still an open gate.

---

## 1. The MoE expert-offload family (our closest relatives)

| System | Model | Hardware | Max context **measured** | Decode there | Prefill | Technique | Why it stops where it does |
|---|---|---|---|---|---|---|---|
| **ktransformers** (Tsinghua/KVCache.AI) | DeepSeek-V3/R1 671B FP8 | 1x RTX 4090 24 GB + **382 GB DRAM** | ~4K-25K | 8.7-11.3 tok/s (tutorial); 5.87 tok/s in SOSP'25 for V3-class | not the bottleneck | hot experts on GPU, cold experts on CPU, **MLA KV on GPU** | KV is sized for GPU; v0.2.2rc1 raised 24 GB from 8K to **25K** context |
| **ktransformers long-context path** | InternLM2.5-7B-Chat-1M | 1x RTX 4090D 24 GB + **145 GB DRAM** | **1M** | **16 tok/s at 1M**, 27.49 at 128K | chunked, layer-by-layer KV staging | CPU sparse attention, block selection (InfLLM/Quest/SnapKV style), KV in DRAM | needs 145 GB DRAM for 1M; 7B dense, not MoE |
| **PowerInfer** (SJTU) | OPT-175B / OPT-30B | 1x RTX 4090 24 GB + DRAM | **2K** (LLaMA-2 window) | 13.20 avg, 29.08 peak (quantized) | - | hot/cold **neurons**, activation-sparsity predictor | no long-context path at all |
| **PowerInfer-2** | TurboSparse-Mixtral-47B | OnePlus 12, 24 GB DRAM / 19 GB usable | **512-token prompts, 1K output** | 11.68 (19 GB), 2.13 (7 GB) | 404.6 at 50% offload | neuron clusters on NPU/CPU, flash paging | phone-scale context, no long context |
| **maya-ik2** (Project Maya) | Inkling-2-Mini 26B | 1x RTX 3090 24 GB | **344K** | 128 short, **104 at 64K** | 2,742 at 4K, 2,079 at 128K | all experts in VRAM, FP8 KV, 757 launches replayed as one CUDA graph | needs 24 GB for resident experts; 16 KB/token KV |
| **maya-ik2 8 GB fork** | Inkling-2-Mini 26B | RTX 4060 **8 GB**, 64 GB DDR4 | **131K** (with drafter) | 46.6 at 7.8K | 766 (124,943 tokens in 163 s) | **learnt expert cache + routing bias**, FP8 KV, CPU miss path | closest hardware to us; KV still 16 KB/token |
| **this work** | Inkling-2-Mini IQ2_XXS 8.35 GB | RX 6700 **10 GB**, **16 GB RAM** | **499,995 keys** | **13.1-13.3** | **55 tok/s (151.7 min)** | 3-pass loop-aware KV, cross-pass global sharing 8->4 slots (2.62 GB), expert bank 4-5 GiB at 98% hit, chunked prefill + resume | quality at 500K still failing |

### ktransformers, in detail

The design is the published analogue of ours: expert computation on CPU, hot
experts cached on GPU, attention and KV on GPU. That last clause is the
difference. Their MoE path never offloads KV, so at 24 GB the context ceiling is
KV-bound and small. The v0.2.2rc1 release note is explicit: "Under 24GB VRAM, the
supported context length has increased from 8K (v0.2.1) to up to 25K tokens."
Their leaderboard numbers (Qwen3-30B-A3B BF16, 1x 4090: 52.5 tok/s; Qwen3.5-35B-A3B
FP8, 1x 5090: 86.2 tok/s) are short-context decode, not 500K.

Their long-context work is a *separate* engine path for small dense models:
KVCache lives in DRAM, prefill stages one layer's KV onto the GPU at a time, and
decode runs a CPU sparse-attention operator that selects ~5% of blocks. It gets
1M tokens at 16 tok/s on a 24 GB card, which is a genuine 1M-on-one-GPU result -
but only because the host has 145.49 GB of DRAM for that KV. On our 16 GB box that
path is physically unavailable. The transferable part is the *selection*
mechanism, not the placement.

Sources:
- https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md
- https://github.com/kvcache-ai/ktransformers/releases/tag/v0.2.2rc1
- https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/long_context_introduction.md
- https://ktransformers.net/en/docs/inference/long-context-deployment
- https://ktransformers.net/en/benchmarks
- SOSP'25 paper: https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf

### PowerInfer / PowerInfer-2, in detail

PowerInfer is the origin of the hot/cold split, at *neuron* granularity rather
than expert granularity. On a 4090 with 24 GB it runs OPT-175B at 13.20 tok/s
average (29.08 peak) by keeping hot neurons on the GPU and computing cold ones on
the CPU. Context is the LLaMA-2 window, 2048; there is no long-context mechanism.
PowerInfer-2 moves the same idea to a phone, with neuron *clusters* and flash
paging: 11.68 tok/s for TurboSparse-Mixtral-47B at 19 GB, 2.13 tok/s at 7 GB.
Its evaluation uses 128/512-token prompts and up to 1,024 generated tokens.

Neither paper reports anything near 100K. They are relevant to us for the cache
policy and the predictor, not for context.

Sources:
- https://arxiv.org/abs/2312.12456
- https://arxiv.org/abs/2406.06282
- https://powerinfer.ai/v2/

### maya-ik2, in detail

The most direct competitor on our model. On one 3090 it keeps all 3,072 experts
(14.7 GiB) in VRAM and reaches 126-128 tok/s short-context, 104 tok/s at 64K,
with 344,064 tokens of FP8 KV. It is 2.2x faster than llama.cpp on the same card
because it replays the whole token as one CUDA graph (757 launches vs llama.cpp's
~7,350) and reads attention KV at up to 846 GB/s.

The 8 GB fork is more instructive for us: it keeps experts in pinned host RAM with
a **learnt expert cache and a routing bias that prefers VRAM-resident experts**,
and runs 131K context on an RTX 4060 8 GB at 46.6 tok/s (7.8K context), 766 tok/s
prefill on a 125K prompt. That is the same bet we make - expert bank in host RAM,
hot set in VRAM - but with a learned cache rather than a static 98% hit set, and
with 4x our RAM.

Sources:
- https://github.com/alesha-pro/maya-inkling-mini
- https://github.com/dlaszlo/maya-ik2-8gb
- https://github.com/mw00/project-maya

---

## 2. The long-context frontier on one consumer card

All rows measured unless marked. "Decode at depth" means decode with the context
actually filled, not an empty 500K allocation.

| System | Model | Hardware | Context | Decode | Prefill | KV technique | Source |
|---|---|---|---|---|---|---|---|
| **Strata 0.1.39** | Qwen3.8-Flash-Next 125B MoE, IQ2_XS | RTX 4090 24 GB + 32 GB RAM | **476,820** | **122.0** | 3,411 tok/s (135.5 s) | QSA sparse attention (~2K selected positions), q4_0 KV streamed, only 32K resident, 17.02 GiB experts VRAM + 17.28 GiB pinned RAM | [bench README](https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-10-04-community-4090-32gb-ram-512k/README.md) |
| **Flint** | Inkling-2-Mini 26B, 16 GB pack | RTX 4090 24 GB | **1,048,107** | **39.8** | 4,598 s (229 tok/s); 512K in 508 s | WHT-K4V4: 128-pt Walsh-Hadamard rotated 4-bit K and V, per-head BF16 scales, 8.25 GiB at 1M; 64-bit KV addressing; FLKV snapshots | [project page](https://web.stanford.edu/~kaicui/projects/flint) |
| Flint, 512K | same | same | 521,763 | **63.4** cold / **67.1** snapshot | 508 s cold; **1.97-2.91 s** reload | as above; 3/3 NIAH at 512K and 1M | same |
| **LexiEngine** (LexiSuite) | Inkling-2-Mini, NVFP4 experts + Q8 rest (17.62 GB) | RX 7900 XTX 24 GB | **523,264** | **39.5** (46.8 draft) | **765.7 tok/s** (11.4 min) | q4 KV 5.02 GB, all resident; 10/10 planted facts at 523K | [wiki](https://github.com/W61k3r/LexiSuite-Releases/wiki/Benchmarks) |
| **llama.cpp b12631** | Inkling-2-Mini IQ3_XXS | RTX 4090 Laptop 16 GB + 96 GB RAM | **499K filled** | **16.9** | 367 tok/s | q8_0 KV 8.3 GB; 15 expert layers in RAM; 4.1 MiB/1K-token work buffer | [HF #7](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7), [#20](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20) |
| llama.cpp b12649 | same | same | **999K filled** | **1.2** | 188 tok/s | all experts RAM, 4 of 8 KV parts in RAM | same |
| llama.cpp b12649 | same | same | 750K | 13.7 at 450K | 297 tok/s | all experts RAM, KV on GPU | same |
| **ExLlamaV3** | Qwen3.8-27B EXL3 4.00 bpw + DFlash2 | RTX 3090 24 GB | **262K validated** | **25.3** at 150K prefill | 594 tok/s | 23.13 GB total; draft speculation | [repo](https://github.com/r0b0tlab/qwen38-exl3-dflash2) |
| **vLLM** | Inkling-2-Mini NVFP4 + DSpark | RTX 3090 24 GB | **131,072** | 91 (base) / **112-147** (DSpark) | 1,870 tok/s at 126K | KV pool 207K tokens with 8 seqs; 224K with 2 | [HF discussion](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/20) |
| **vLLM + CPU offload** | Qwen3.6-27B | RTX 3090 24 GB | 128K, 2 GB offload | not reported | one 127,074-token prefill completed | escape hatch, not a tuned config | [repo](https://github.com/jasonherngwang/autoresearch-3090) |
| **MLC-LLM** | Qwen2.5 family | M2 Ultra **192 GB** unified | 100K | ~190 tok/s | ~500 tok/s | not a small-VRAM result; included for completeness | [paper](https://arxiv.org/abs/2511.05502) |
| **TensorRT-LLM** | DeepSeek-R1 / Kimi-K3 MLA | H100/H200/GB200 | 1M class | datacenter | datacenter | NVFP4 MLA: 20.5 GiB per 1M tokens vs 65.4 BF16 on R1 | [blog](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog33_NVFP4_MLA_Unified_4bit_KV_Cache_Storage_and_Attention_Compute_in_TensorRT-LLM.md) |
| **SGLang** | - | - | no single-consumer-GPU 500K report found | - | - | ktransformers' own 1M recipe uses **4x RTX 5090** | [doc](https://ktransformers.net/en/docs/inference/long-context-deployment) |

Notes that matter:

- **Strata is the speed leader at 500K** and the reason is not the expert cache; it
  is QSA. Decode at 240K is within 10% of decode at 120K because the attention
  reads ~2K selected positions regardless of context length. Prefill is 3.4k tok/s
  flat. Their 500K run is explicitly an on-demand config: on 32 GB of RAM the
  default headroom leaves 1.41 GiB `MemAvailable`, i.e. at the wall.
- **Flint is the capacity leader**: 1,048,107 tokens in 23.37 GiB on a 24 GB card,
  with 3/3 NIAH at 10/50/95% depth. Its unlock is architectural: only 8 of 48
  layer visits are global attention; the other 40 use a fixed 1,024-token window,
  so only 8 KV slabs grow with context. Our engine already exploits the same fact
  and goes further (cross-pass sharing), but Flint's 4-bit WHT representation and
  kernel work are ahead of ours.
- **LexiEngine proves 523K with quality**: 10 planted facts at 1-99% depth, 10/10
  answered at 523,264 tokens, plus KL 0.0037 against a reference. It also states
  plainly that 1M does not fit a 24 GB card, which is consistent with Flint
  needing 23.37 GiB for a leaner 16 GB pack.
- **llama.cpp's 500K is real but needs 16 GB**. At 10 GB on our box it died at
  251,904/500,010 (50.4%) after 9.68 h with a flat-memory device fault. The HF
  thread shows the mechanism: at 500K the b12649 build reserves a dense-bias
  compute buffer of **4,952 MiB**, growing ~10 MiB per 1K tokens, on top of 8.3 GB
  of q8 KV and the weights. That reservation alone is half our card. This is the
  single cleanest explanation of why the same model at 500K is a 16 GB job in
  llama.cpp and a 10 GB job in our engine.

---

## 3. The 10-12 GB ladder: what is actually achieved

| Card | Model | Context | Result | Source |
|---|---|---|---|---|
| RTX 3080 **10 GB** | Qwen3.5-2B Q4_K_M, q4_0 KV | **512K** | fits, zero spill; 3-needle recall **0.333**; decode not reported | [E21](https://andrewroseit.com/posts/e21-long-context-gpu-fit-3080) |
| RTX 3080 10 GB | Qwen3.5-4B Q4_K_M | 256K | fits, 7.1 GB; recall 0.667 | same |
| RTX 3080 10 GB | Qwen3.5-4B | 512K | **fails**: needs 3.42-3.71 bits/value, q4_0 is 4.5; ~808 MiB over | same |
| RTX 3080 10 GB | Qwen3.5-4B, YaRN x2.75 | 704K | prefill 662 tok/s, 18.4 min, peak 9,784 MiB; one run; decode not reported | [llamaperf](https://llamaperf.com/report/147b6788-7a71-4858-9386-fc3df67b0262) |
| RTX 3080 10 GB | Inkling-2-Mini UD-Q4_K_M | 32K | 22 tok/s, 10 expert layers on CPU | [HF #20](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20) |
| RTX 4070 **12 GB** | Ternary Bonsai 2 27B PTQ1_0, fa + q8 KV | 128K | 55.7 tok/s, 11,393 MiB | [Zenn](https://zenn.dev/localai_lab/articles/e99753d9876882) |
| RTX 3060 12 GB | Qwen3.6-35B-A3B APEX, q4 KV | 128K, 72K filled | 37 tok/s | [Reddit](https://www.reddit.com/r/LocalLLaMA/comments/1tq0h1p/qwen3635ba3bapex_128k_ctx_on_rtx_3060_12gb_37_ts/) |
| RTX 3090 capped to 12 GB | Qwen3.8-27B 2.4 bpw, q4 KV | 128K | 40 tok/s, 34-35 at 62K deep | [tweet](https://teapawt.net/superalesha/status/2103870691451830584) (vendor claim) |
| RTX 4090 24 GB | Inkling-2-Mini IQ3_XXS | **499K** | **16.9 tok/s** | [HF #7](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7) |

The ladder is clear: 128K is routine at 12 GB; 256K is reachable at 10 GB only for
a 2-4B dense model; 500K at 10 GB has been *fitted* once with a 2B and *prefilled*
once with a 4B, never decoded at a reported rate, and never with a model of our
class.

---

## 4. Mechanism harvest

For each external system: what they measured, the mechanism that produced it, the
binding term it touches in our engine, and the gate we would run before adopting.
Our decode budget at 500K is 65 ms/token: attention 25.3, projections 9.0, FFN 8.1,
copies 3.3, head 6, O 1.9. Prefill is 151.7 min and 90% of it is global attention
running at ~35% of its issue ceiling.

| # | Mechanism | Source / measured effect | Our binding term | Portability to RX 6700 / Vulkan / 16 GB | Gate |
|---|---|---|---|---|---|
| 1 | **Block-sparse KV selection** (QSA / Quest min-max / InfLLM representative tokens) | Strata: 122 tok/s decode at 477K, flat from 120K to 480K; ktransformers: 27.5 tok/s at 128K vs 4.86 for llama.cpp | Attention read (4.6 GB/token across 8 global visits) and prefill FLOPs | High: selection is a small GEMV + top-k; can run on GPU, no new memory | NIAH 3/3 at 500K at top-k = 2K/4K/8K; selection time < 2 ms; PPL delta at 32K |
| 2 | **WHT-rotated 4-bit KV, per-head BF16 scales** | Flint: PPL 2.0993 vs BF16 2.0715 on Qwen2.5; cos 0.9908 on Inkling; 8.25 GiB at 1M | KV bytes and attention read; also quality headroom to go below 4 bits | High: a 128-point Hadamard is 7 butterfly stages in LDS; orthonormal so Q can be rotated once | 3-bit WHT K/V vs q4_0: NIAH at 500K, PPL at 32K, attention kernel time |
| 3 | **INT8 K + 4-bit WHT V (WHT-K8V4)** | Flint: cos 0.9917, max_diff 3.36; keeps needle retrieval sharp, halves V bytes | KV read with better quality per byte than q4_0 | High: dp4a exists on gfx1030 (int8 dot) | Same bytes as q4_0, compare recall and PPL; adopt if quality wins at equal time |
| 4 | **KV snapshot / reload (FLKV)** | Flint: 521,724-token snapshot saves in 1.30 s, reloads in 0.74-1.62 s, 1.97-2.91 s TTFT, 3/3 NIAH | TTFT and prefill recompute; crash recovery | High: we already have a 2.62 GB checkpoint and 5.7 s resident TTFT; the gap is double-buffered pinned DMA and a post-reload NIAH check | Reload 500K checkpoint, verify 3/3 NIAH, measure reload time on PCIe 3.0 |
| 5 | **Learnt expert cache + routing bias** | maya 8 GB fork: 131K context, 46.6 tok/s on RTX 4060 8 GB; cache bias steers routing to resident experts | Expert miss bytes (11-16 MB/token cold) and 98% hit -> 99%+ | Medium-high: needs a profile pass and a soft bias in the router; quality risk | Hit rate and tok/s at 500K; KL vs unbiased router at 32K; reject if KL > 0.01 |
| 6 | **128x64 register-resident FA2 prefill tiles** | Flint: 128x64 beats 64x64 by 1.18x and 48x64 by 1.38x at 256K; 512K prefill 750 -> 508 s | Prefill attention (90% of 152 min at 35% of issue ceiling) | Medium: we are on Vulkan compute, not PTX mma; the *tile shape and online-softmax-in-registers* idea ports, the instruction does not | Prefill 128K chunk time with 128x64 vs current; occupancy and LDS bank conflicts |
| 7 | **64-bit KV addressing** | Flint: 1 GiB per global visit at 1M overflows 32-bit offsets | Correctness at >500K | High and cheap: audit our index type now; 2.62 GB total is under 4 GB, but per-visit strides and byte offsets can still overflow | Static audit + 1M dry run with a poisoned high slot |
| 8 | **Layer-by-layer prefill KV staging** | ktransformers: 1M context on 24 GB with KV in DRAM; prefill loads one layer at a time | VRAM during prefill; enables KV larger than VRAM | Low for us at 500K (KV already fits); relevant only for 1M with 16 GB RAM, where 5.2 GB of KV would need host streaming | Only if we attempt 1M: measure PCIe 3.0 staging cost per layer |
| 9 | **Speculative decoding at depth** | LexiEngine: 39.5 -> 46.8 tok/s at 523K (+18%); Flint 63.4 -> 67.1 (+6%); maya 128 -> 212 on edits | Decode, if acceptance covers the extra KV read | Medium: we have a draft path; at 500K each verify pass re-reads KV, so the win is bounded | Acceptance rate x extra KV bytes; net tok/s at 499K, not at 4K |
| 10 | **Per-pass active-byte accounting** | Flint found a 1.09 GB embedding table inflating reported bandwidth above 100% of peak; fixed by counting only bytes read per target pass | Measurement honesty: our 7.466 GB/token and 34.2 tok/s ceiling | High and free | Re-derive our bytes/token from the command buffer, not tensor sizes; publish the audit |
| 11 | **One-graph replay of the full token** | maya: 757 launches -> 1 CUDA graph; 126-128 tok/s vs llama.cpp 57 on a 3090 | Launch overhead and host syncs | Already done in our engine (48-visit graph); the remaining delta is per-pass control, not launches | No new work; keep as a sanity check |
| 12 | **Expert cache in pinned host RAM with a streamed KV window** | Strata: 17.28 GiB experts pinned, 3.38 GiB KV streamed, only 32K KV resident | VRAM partitioning between experts and KV | Low: we have 16 GB RAM total; pinning 17 GiB is impossible. The *partitioning* question (how much VRAM to experts vs KV) is the transferable part | Sweep expert-bank size 3/4/5 GiB at fixed 500K KV; measure hit rate and tok/s |

Ranked by expected effect on our two binding terms:

1. **#1 sparse selection** - attacks both decode attention (25.3 of 65 ms) and
   prefill (90% of 152 min). Strata's flat decode to 480K is the existence proof.
2. **#6 prefill tiles** - attacks the same prefill term with no quality risk.
3. **#5 routing bias** - attacks the 2% cold-expert tail, the only part of decode
   that is not already at the memory floor.
4. **#2/#3 WHT KV** - buys quality headroom at equal bytes, or ~25% fewer bytes at
   equal quality; second-order on time but first-order on the 1M question.
5. **#4 snapshots** - does not raise tok/s; it makes the result re-usable and
   crash-safe, which is what a 152-minute prefill needs to be a product.

---

## 5. What we have that they do not

1. **5.24 KB/token of KV at 500K (2.62 GB).** Flint is at 8.25 KB/token (8.25 GiB
   at 1M), LexiEngine at ~9.6 KB/token (5.02 GB at 524K). Our cross-pass sharing
   of the global KV (8 -> 4 slots across the 3 loop passes) is not in either
   engine: both cache per layer visit. This is the representation advantage that
   makes 10 GB possible, and it is worth stating as the primary contribution.
2. **The lowest total memory floor for a 26B MoE at 500K: 9.39 GB device + a
   4-5 GiB host expert bank, on a 16 GB RAM box.** Every other 500K result
   assumes 32-128 GB of system RAM. Strata is explicit that 32 GB is at the wall;
   the HF laptop has 96 GB; Rose's 10 GB rig has 128 GB.
3. **8.35 GB of weights at ~2.5 bpw.** Flint's own conclusion is that 12 GB or
   8 GB needs "lossy 2-3 bit quantization or PCIe CPU offloading". We did both,
   and kept the KV dense. That is the combination nobody else published.

## 6. What they have that we do not

1. **Sparse attention.** Strata decodes 477K at 122 tok/s because it reads ~2K
   positions, not 477K. We read every global KV byte and pay 25.3 ms of 65 ms for
   it. This is the largest single gap and it is a representation gap, not a
   hardware gap.
2. **Prefill throughput.** 55 tok/s vs 765 (LexiEngine), 1,027 (Flint at 512K),
   3,411 (Strata). Our 152 min is 14-62x slower. Even a 1.5x tile win (#6) leaves
   us an order of magnitude behind; sparse prefill (#1) is the only path to
   minutes.
3. **Quality proof at 500K.** LexiEngine has 10/10 planted facts at 523K; Flint
   has 3/3 NIAH at 1M; Strata has recall at all four sizes. We have zero verified
   answers at 499K so far. Until that gate passes, "500K" is a capacity number.
4. **KV representation quality at 4 bits.** WHT + per-head scales beats q4_0 at
   the same bytes. We should test it before going to 3 bits.
5. **A re-usable snapshot.** Their 500K answer is 2-3 s away after a reload; ours
   is 152 minutes away after a cold start.

## 7. Falsifiers

This survey's conclusion would be wrong if any of these exist and we did not find
them:

- A 10 GB (or smaller) run at >=500K with a model >=10B active, decode >=10 tok/s,
  and a retrieval check. Search terms that would surface it: "500k 10gb",
  "512k 3080", "500k 6700 xt", "500K single 10GB", plus the engine issue trackers.
- A llama.cpp issue/PR showing 500K on a 10-12 GB card with `-n-cpu-moe` or an
  expert cache, not just a load. The HF #20 thread is the best index and has no
  such row; its 10 GB entry stops at 32K.
- A ktransformers or PowerInfer release that moves KV off GPU for MoE (that would
  collapse our differentiation on the capacity axis).
- A published 500K result on 16 GB or less that is *faster* than 16.9 tok/s with
  a comparable model. Flint's 1M at 39.8 is 24 GB; if a 16 GB card reached that,
  our 10 GB claim would still stand on capacity but not on efficiency.

## 8. Sources

Primary measured reports:

- Flint (Stanford, Kai Wen Cui), 1M on RTX 4090: https://web.stanford.edu/~kaicui/projects/flint
- Flint source and benchmark receipts: https://github.com/kaiwencui/flint
- LexiEngine benchmarks (Inkling 523K, Qwythos 524K, Flash-Next 500K): https://github.com/W61k3r/LexiSuite-Releases/wiki/Benchmarks
- Strata 4090 512K community benchmark: https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-10-04-community-4090-32gb-ram-512k/README.md
- Strata dual-GPU 512K cookbook (4080 Laptop 12 GB + 2080 Ti): https://github.com/an94-code/strata-dual-gpu-cookbook
- llama.cpp Inkling 500K/750K/1M, RTX 4090 Laptop 16 GB: https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/7 and https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20
- Andrew Rose E21, 10 GB 3080, 128K-1M: https://andrewroseit.com/posts/e21-long-context-gpu-fit-3080
- llamaperf Qwen3.5-4B 704K on 3080 10 GB: https://llamaperf.com/report/147b6788-7a71-4858-9386-fc3df67b0262
- maya-ik2 3090 344K: https://github.com/alesha-pro/maya-inkling-mini
- maya-ik2 8 GB fork: https://github.com/dlaszlo/maya-ik2-8gb
- ExLlamaV3 262K on 3090: https://github.com/r0b0tlab/qwen38-exl3-dflash2
- vLLM Inkling 128K on 3090: https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/20
- vLLM 128K + CPU offload on 3090: https://github.com/jasonherngwang/autoresearch-3090
- Ternary Bonsai 2 27B at 128K on RTX 4070 12 GB: https://zenn.dev/localai_lab/articles/e99753d9876882

Engine docs and papers:

- ktransformers DeepSeek R1/V3 tutorial: https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md
- ktransformers long-context introduction (1M on 24 GB, 145 GB DRAM): https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/long_context_introduction.md
- ktransformers 1M on 4x5090 recipe: https://ktransformers.net/en/docs/inference/long-context-deployment
- ktransformers 24 GB context 8K -> 25K: https://github.com/kvcache-ai/ktransformers/releases/tag/v0.2.2rc1
- ktransformers benchmark leaderboard: https://ktransformers.net/en/benchmarks
- ktransformers SOSP'25: https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
- PowerInfer: https://arxiv.org/abs/2312.12456
- PowerInfer-2: https://arxiv.org/abs/2406.06282
- MLC-LLM Apple Silicon long-context study: https://arxiv.org/abs/2511.05502
- TensorRT-LLM NVFP4 MLA 4-bit KV: https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog33_NVFP4_MLA_Unified_4bit_KV_Cache_Storage_and_Attention_Compute_in_TensorRT-LLM.md
- GLM-5.3-Flash 500K-1M on one 48 GB (DSA, ~13 KB/token): https://github.com/kislayom/NTransformer
- KVMem, 1M workspace on a 24 GB 5090 Laptop: https://arxiv.org/html/2609.04852v1
