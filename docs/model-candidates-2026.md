# Model candidates for 500K on the RX 6700 box (December 2026)

Scope: web research current to 2026-12-03, no GPU binaries, no builds. Every number below is
labelled **measured** (our box or a published raw artifact), **vendor** (model card), or
**projected** (arithmetic from bytes and the measured 140 GB/s dependent plateau). Nothing here
is an end-to-end result for a new model; it is a candidate screen and one exact gate.

## Bottom line

The operator's two clues resolve to:

1. **The huge sparse model that barely activates but matches Opus**:
   **Qwen3.8-2.4T-A95B** (Qwen3.8-Max), released 2026-08-12: **2.4T total / 95B active (4.0%)**,
   benchmarks at or near Claude Opus 4.8 (Terminal-Bench 2.1 86.6 vs 84.6; GPQA 92.6 vs 92.0;
   PaperBench 93.0 vs 80.3; SWE-bench Pro 67.7 vs 69.2; HLE 43.6 vs 45.7). The MIT-licensed
   alternative with the same shape is **DeepSeek V4-Pro** (1.6T / 49B, 3.1%, 2026-04-24).
2. **NVIDIA made Qwen smaller**: **Qwen3.8-27B-NVFP4-QAD** (NVIDIA Model Optimizer, 2026-10-26;
   HF 2026-11-04), a quantization-aware-distilled 4-bit Qwen3.8-27B that is **2.8x smaller**
   with a **maximum 0.56-point** drop across GPQA, IFBench, MMMU-Pro, SciCode, Terminal-Bench
   2.1 and AA-LCR. It is Blackwell/vLLM-only and has no GGUF.

Neither of those is a candidate for this box. The model that is, and the only one that clears
the Inkling 2 Mini quality bar, is the **Qwen3.8-27B** itself (the BF16/GGUF parent of NVIDIA's
compressed checkpoint).

**Strict verdict (published evidence).** Only **Qwen3.8-27B** meets all three conditions on the
evidence available: it fits 500K on 10 GB + 16 GB (with q4 KV in host RAM), it has a runnable
GGUF, and its independent quality evidence is an exact tie with Inkling 2 Mini (AA Intelligence
Index v5: **20.1 vs 20.1**). That tie is measured at BF16/4-bit; the box forces 2 bits, so the
gate below, not the index, decides. It does so at a projected **~1.3 tok/s** decode, not 50.
The fastest model that fits 500K is **Qwen3.6-35B-A3B** at a projected **~15 tok/s**, but it is
**1.9 AA points below** Inkling. The giants and the NVIDIA 4-bit Qwen do not fit; their hardware
requirements are recorded in section 8 rather than hand-waved.

## 1. The bar: what Inkling 2 Mini actually is and what it measured

| Item | Value | Source |
|---|---|---|
| Total / active | 26.4B / 3.4B physical, 5.4B effective (middle 12 layers looped 3x) | model card |
| Experts / layout | 128 experts, top-8 per layer, 24 physical layers | model card |
| Context | 1,048,576 native | model card |
| License | Apache 2.0 | model card |
| GGUF used here | `unsloth/Inkling-2-Mini-GGUF` UD-IQ2_XXS, **8,486,237,632 bytes** (2.0625 bpw) | `results/manifest.json` |
| Measured 128K | 129,434 prompt tokens, 24.63 tok/s prefill, **19.76 tok/s decode** | `SUMMARY.md` |
| Measured 500K | **failed at 88,064 / 500,010 tokens**, Vulkan device lost, 4.12 GiB shared, 155 MiB free RAM | `SUMMARY.md` |
| AA Intelligence Index v5 | **20.1** | Artificial Analysis |
| Terminal-Bench 2.1 | 71.6% | vendor/third-party |
| SWE-bench Pro v2 Hard | 77.9% | vendor/third-party |
| `qa-gt16k.json` | **10/10** (fixed-seed gate 9/10) | `docs/plan-50.md` |

Two consequences:

- The quality bar is **AAII v5 = 20.1**, not "roughly Opus". Any candidate below it is a
  downgrade, however fast.
- There is **no 500K decode number for Inkling**. It never completed 500K on this box. Any model
  that completes the 500K gate is already ahead operationally, but that does not excuse a
  quality regression.

## 2. The box, and the arithmetic used

| Constant | Value | Basis |
|---|---|---|
| VRAM | 10 GB nameplate, **9.4 GB usable** | measured desktop overhead |
| Host RAM | 16 GB, **~10 GB free** with apps closed | measured |
| Page file | 16 GB, already 1.5-1.8 GB used | measured |
| VRAM dependent bandwidth | **140 GB/s** | our measured plateau (320 GB/s theoretical) |
| PCIe effective | **~11 GB/s** | i7-8700 is PCIe 3.0 x16; 16 GB/s theoretical, ~11 real |
| DDR4-2666 dual channel | ~25 GB/s real | platform spec |

Formulas:

```
active weight bytes/token = active_params x bpw / 8
KV bytes/token            = 2 (K,V) x KV_layers x kv_heads x head_dim x bytes_per_elem
KV @ 500K                 = KV bytes/token x 500,000
decode ms/token           = VRAM-resident bytes / 140 GB/s
                          + host-resident bytes / 11 GB/s
```

"Active" means the bytes actually read for one token. For a dense model that is every weight.
For a fine-grained MoE it is the routed experts plus the shared/attention path, **not** the
total checkpoint. That distinction is the whole reason Qwen3.6 can fit where Qwen3.5-122B
cannot.

## 3. The huge sparse cohort (record, do not download)

These are the models the operator is referring to. They are extraordinary and completely out of
reach for a 10 GB card; the point of listing them is to record the exact hardware they need.

| Model | Date | Total / active | Active share | Context | License | Quality evidence vs Opus |
|---|---|---:|---:|---|---|---|
| **Qwen3.8-2.4T-A95B** (Qwen3.8-Max) | 2026-08-12 | **2.4T / 95B** | 4.0% | 256K tested (MRCR v2 256K 92.9); 1M not verified here | Qwen3.8-Max licence (`other`) | TB 2.1 **86.6 vs Opus 4.8 84.6**; GPQA **92.6 vs 92.0** (AA 92.7); PaperBench **93.0 vs 80.3**; SWE-bench Pro 67.7 vs 69.2; HLE 43.6 vs 45.7. Mixed vendor/independent. |
| **DeepSeek V4-Pro** | 2026-04-24 | **1.6T / 49B** | 3.1% | 1M | MIT | SWE-bench Verified 80.6 vs Opus 4.7 87.6; GPQA 90.1 vs 94.2; TB 2.0 67.9 vs 69.4. The 0813 GA build claims TB 2.1 87.9 vs Opus 4.8 85.0 (vendor). |
| **DeepSeek V4-Flash** | 2026-07-31 | **284B / 13B** | 4.6% | 1M | MIT | The practical sibling; still 73 GB at 2.06 bpw. |
| **Kimi K2.6** | 2026-04-20 | **1T / 32B** | 3.2% | 256K | Modified MIT | SWE-bench 80.2 vs Opus 87.6; TB 2.1 66.7 vs 69.4 (vendor). |
| **GLM-5.3-Flash** | 2026-08-26 | **320B / 18B** | 5.6% | 1M | MIT | SWE-bench 79.1; TB 2.1 82.7; BrowseComp 86.6; GPQA 91.2 (vendor). |
| **MiniMax M2.1** | 2025-12-23 | **230B / 10B** | 4.3% | 200K native / 1M ext | MIT | SWE-bench 69.4 (M2), M2.1 stronger; Sonnet-class, not Opus-class. |

Architecture notes (what is actually disclosed):

- **Qwen3.8-2.4T-A95B**: Qwen3.5-lineage sparse MoE, 95B active. Expert count and shared-expert
  layout are not disclosed in the sources reviewed; the 4% activation ratio is the only
  architectural fact that matters for fit. No sparse/linear attention claim was found.
- **DeepSeek V4-Pro / V4-Flash**: sparse MoE, 49B / 13B active, native FP4+FP8 weights. The
  V3-lineage MLA attention is the likely base, but the V4 card does not confirm the exact
  attention variant. No GGUF at a usable size.
- **Kimi K2.6**: sparse MoE, **384 experts, 8 selected per token**, **MLA** attention, 32B
  active. This is the same fine-grained MoE + MLA recipe as K2.5.
- **GLM-5.3-Flash**: 45 layers, **288 routed experts, 8 active + 1 shared**, **hybrid sparse +
  linear attention**, 18B active. This is the closest giant to our box in architecture, and
  still 82 GB at Q2.
- **MiniMax M2.1**: sparse MoE, 230B / 10B, **hybrid linear + softmax attention**, 23:1
  sparsity. 59 GB at Q2.

The common mechanism is the one to port: **fine-grained experts (many small experts, few
active) plus a linear/hybrid attention stack**. That is exactly what Qwen3.6 and Qwen3.8 use at
a size that fits.

Fit arithmetic at the cheapest usable precision:

| Model | Weights @ 2.06 bpw | Weights @ 1.58 bpw | Minimum hardware |
|---|---:|---:|---|
| Qwen3.8-2.4T-A95B | **618 GB** | 474 GB | 8x H200 141 GB (1.13 TB) or 4x B200 192 GB (768 GB) |
| DeepSeek V4-Pro | **412 GB** | 316 GB | 8x H200 141 GB |
| DeepSeek V4-Flash | **73 GB** | 56 GB | 1x H200 141 GB, or 2x A100 80 GB |
| Kimi K2.6 | **258 GB** | 198 GB | 2x H200 141 GB |
| GLM-5.3-Flash | **82 GB** | 63 GB | 1x H200 141 GB |
| MiniMax M2.1 | **59 GB** | 45 GB | 1x H100 80 GB, or 4x RTX 4090 24 GB |

At 500K context these models also need tens of GB of KV. None has a GGUF at a size that fits
16 GB of RAM; a Q1 build of V4-Flash is still ~50 GB. **They are not candidates.** The useful
abstraction to steal is the one they prove: a 3-6% activation ratio plus a linear/hybrid
attention stack is how a frontier model gets a small per-token read. That is the design pressure
that produced the two models in section 4.

## 4. The models that can actually fit

### 4.1 Qwen3.8-27B (the quality match)

| Item | Value |
|---|---|
| Release | 2026-08 (HF 2026-08-05; public mid-August) |
| Total / active | 27.8B / 27.8B (dense) |
| Architecture | 64 layers: 48 **Gated DeltaNet** linear-attention + 16 full **GQA** (`full_attention_interval=4`); 24 Q heads, **4 KV heads**, head_dim **256**, hidden 5120 |
| KV geometry | `2 x 16 x 4 x 256 x 2 B = 65,536 B/token` f16 = **64 KiB/token** |
| Context | **262,144 native**; **1,048,576 with YaRN factor 4** |
| License | Apache 2.0 |
| GGUF | Yes: `unsloth/Qwen3.8-27B-GGUF`, `UD-IQ2_XXS` **7,206,043,648 B (7.21 GB)**, SHA-256 `f51f7340110329e897623338c9458544a88a76bfbc360808c847b8d8d0277a6c`; `UD-Q2_K_XL` 9,948,666,784 B |
| Quality | **AAII v5 20.1 (exact tie with Inkling 2 Mini)**; TB 2.1 **73.0 vs 71.6** (Qwen wins); SWE-bench Pro v2 Hard 73.8 vs 77.9 (Inkling wins); AA-LCR 78.63; RULER 128K 95.8; MRCR 83.4 (third-party NVFP4 shootout) |
| Long-context evidence | Independent: **10/10 needles at 652,955 and 1,045,955 tokens**, distinct books, plus a novel needle returned verbatim at 1,045,956 tokens (Wael Mansour, 2026-08-29), on 4-bit/FP8 builds, **not IQ2**. A DGX Spark playbook reports **5/5 at 512K and 1M**, decode 6.19 tok/s at 512K, 3.93 at 1M on 273 GB/s unified memory (NVFP4 weights). |

Fit on our box at 500K:

- Weights `IQ2_XXS` = **7.21 GB**, read every token (dense).
- KV at 500K: f16 **32.8 GB** (impossible), q8 **17.4 GB** (impossible), **q4 8.2 GB**.
- Placement: 7.21 GB weights + ~0.8 GB compute in VRAM = 8.0 GB. llama.cpp has no partial-KV
  split, so with `--no-kv-offload` **all 8.2 GB of KV is in host RAM**. Host total 8.2 + ~3 GB
  OS = **11.2 GB**, about **1.2 GB over the 10 GB free budget**; the 16 GB page file absorbs it,
  but hard faults are the risk. If a `turbo3` KV build loads for the `qwen35` arch, KV drops to
  ~6.15 GB and host total to ~9.2 GB, which fits cleanly.
- Projected decode: `7206/140 = 51.5 ms` + `8192/11 = 744.7 ms` = **~796 ms/token ->
  ~1.26 tok/s**. With `turbo3` KV: ~610 ms -> ~1.64 tok/s.
- Projected prefill: 27.8B dense over 500K = `2.8e16` FLOPs for the MLP plus `~4.1e16` for the
  16 full-attention layers; at 8-12 TFLOPS effective that is **2-4 hours**.

**The catch.** 500K is **YaRN x2**, not native. Two independent groups verified 653K and 1.05M
retrieval, so the rope is not broken, but one llama.cpp CUDA report has a silent crash at
~520K prefill with YaRN x4 (issue #27090, closed stale). The 2-bit tax is the bigger risk:
Unsloth measures **84.1% retention** on a 14-benchmark thinking average for `IQ2_XXS`; the
recommended floor is `UD-Q2_K_XL`, which is 9.95 GB and does not fit together with 8.2 GB of KV.
At 2 bits the expected quality is **~17 AA-equivalent**, i.e. probably below Inkling, not at it.

### 4.2 Qwen3.6-35B-A3B (the fit-and-speed play)

| Item | Value |
|---|---|
| Release | 2026-04 (HF 2026-04-16) |
| Total / active | 35B / **3.5B** (~10%) |
| Architecture | 40 layers: 30 Gated DeltaNet + **10 full GQA** (`interval=4`); 16 Q heads, **2 KV heads**, head_dim **256**, hidden 2048; **256 experts, top-8 + 1 shared** |
| KV geometry | `2 x 10 x 2 x 256 x 2 B = 20,480 B/token` f16 = **20 KiB/token** |
| Context | **262,144 native**; **1,048,576 with YaRN factor 4** |
| License | Apache 2.0 |
| GGUF | Yes: `unsloth/Qwen3.6-35B-A3B-GGUF`, `UD-IQ2_XXS` **10.76 GB**, `UD-IQ1_M` 10.05 GB, `UD-Q2_K_XL` 12.29 GB |
| Quality | **AAII v5 18.2** (1.9 below Inkling); SWE-bench Verified 70.12 (NVIDIA's own comparison table) / 73.4 (vendor); TB 2.1 44.38; GPQA 83.40; MMLU-Pro 85.63 |
| Long-context evidence | **70/70 needles, 64K to 1M, 10 depths per rung, f16 KV, at Q4_K_M** on a community 1M build (an uncensored fine-tune, not the official checkpoint; base capability carries over modulo quantization). Official model card supports 1M via YaRN. The 2-bit IQ2 build is **not** what was certified. |

Fit on our box at 500K:

- Weights `IQ2_XXS` = **10.76 GB** (2.46 bpw); VRAM 9.4 - 0.6 compute - 2.56 KV = **6.24 GB of
  weights in VRAM**, **4.52 GB in host** (42%).
- KV at 500K: f16 10.24 GB, q8 5.44 GB, **q4 2.56 GB** (fits VRAM).
- Active bytes/token = `3.5e9 x 2.46/8` = **1.08 GB**, of which ~42% crosses PCIe.
- Projected decode: `(1.08 x 0.42)/11 = 41.1 ms` + `(1.08 x 0.58)/140 = 4.5 ms` +
  `2560/140 = 18.3 ms` = **~64 ms/token -> ~15.6 tok/s**.
- Projected prefill: 3.5B active over 500K = `3.5e15` FLOPs for the MLP plus `~1.0e16` for the
  10 full-attention layers; at 8 TFLOPS ~**30-60 minutes**.

**The catch.** 500K is inside a **YaRN x4 envelope** from 262K (factor 2 already reaches 524K), and the 70/70 certification is on a community
build, not the official checkpoint. Vulkan GDN has a documented RDNA4 decode collapse
(issue #26795: ~3.5 tok/s on an R9700, fixed/closed but a warning); RDNA2 passes the GDN
correctness suite 36/36, and the chunked GDN Vulkan kernel merged 2026-11-20, but no one has
published a 500K Vulkan run on an RX 6700. Quality is 1.9 points below Inkling; at 2.46 bpw the
quant tax will take more.

### 4.3 Nemotron 3.5 Lightning 30B-A3B (fits, fast, not good enough)

| Item | Value |
|---|---|
| Release | 2026-08-11 |
| Total / active | 30B / 3B |
| Architecture | 52 layers: **24 Mamba-2 + 22 MoE + only 6 attention**; 32 Q heads, **2 KV heads**, head_dim 128; 128 routed experts, top-6 + 1 shared |
| KV geometry | `2 x 6 x 2 x 128 x 2 B = 6,144 B/token` f16 = **6 KiB/token** |
| Context | config `max_position_embeddings=262,144`; marketing says "up to 1M" (extension, not native) |
| License | OpenMDW-1.1 |
| GGUF | Yes, but the public Unsloth quants are **19.43 GB minimum** (`UD-IQ1_M`/`UD-IQ2_XXS`); a custom 2.47-bpw Q2/Q4 mix is 9.76 GB |
| Quality | **AAII 6** on OpenRouter's comparison (index version differs from the v5 20.1 scale used above; the sibling Super VL is 13.6 on v5). Either way it is far below 20.1. SWE-bench Verified 51.56; TB 2.1 24.58; GPQA 75.44; HLE 11.72. NVIDIA's own table loses to Qwen3.6-35B-A3B on every row. |

Fit: with the 9.76 GB mix + 0.77 GB q4 KV + 0.5 GB compute = 11.0 GB, so ~1.6 GB of experts
must live in host RAM. Projected decode `(0.93 x 0.17)/11 + (0.93 x 0.83)/140 + 768/140`
= **~25 ms/token -> ~40 tok/s**; prefill ~25 minutes. It fits and it is fast. It is **7-14
AA points below Inkling**, so it is a control, not a candidate.

### 4.4 The rest of the near-misses

| Model | Why it is not a candidate |
|---|---|
| **Qwen3.8-Flash-Next** (2026-08-24) | ~200B total (BF16 GGUF 410 GB), 512 experts top-10, 48 layers, indexer sparse attention, 262K native. Smallest GGUF is 68 GB (`IQ1_M`). |
| **Qwen3.5-122B-A10B** | 122B / 10B, 1M, Apache 2.0, GGUF Q2 ~40 GB. 31.4 GB at 2.06 bpw. Needs 32 GB VRAM or 64 GB RAM. This is the best quality-per-byte MoE that does **not** fit; it is the natural upgrade on a 32 GB card. |
| **Nemotron 3 Nano 30B-A3B** (2025-12-15) | 30B / 3B, 1M, 6 attention layers, 3.26 GB KV at 1M q8. Quality below Qwen3.6 (SWE 34.08). |
| **Nemotron 3 Super 120B-A12B** | 120B / 12B, 1M, ~31 GB at 2.06 bpw. Does not fit 16 GB RAM. |
| **Qwen3.5-9B** | 9B dense, 1M-class; quality below the bar, but it is the only thing that would run at 500K with lots of headroom. Not a quality match. |

## 5. NVIDIA's compressed Qwen, and why it is not the answer

### 5.1 Qwen3.8-27B-NVFP4-QAD (the literal "NVIDIA made Qwen smaller")

| Item | Value |
|---|---|
| Release | announced 2026-10-26; HF 2026-11-04 |
| Base | Qwen3.8-27B |
| Method | **Quantization-aware distillation (QAD)**: frozen BF16 teacher, KL-divergence student, NVFP4 weights/activations |
| Size | **2.8x smaller** than BF16; checkpoint **~21 GB** in the third-party 5090 comparison (NVIDIA's own build) |
| Context | 262,144 |
| Runtime | vLLM / SGLang, **NVIDIA Blackwell only** (GB300 test hardware), Linux |
| GGUF | **None** |
| Quality | Vendor table: GPQA 88.19 -> 87.94 (-0.25), IFBench 79.25 -> 79.04 (-0.21), MMMU-Pro 75.78 -> 75.61 (-0.17), SciCode 48.34 -> 48.82 (+0.48), TB 2.1 77.25 -> 76.69 (-0.56), AA-LCR 78.63 -> 79.13 (+0.50). Third-party NVFP4 shootout: NVIDIA 78.7%, QUASAR 80.2%, "ours" 79.0% on 328 items; all AA-LCR 55/100. Statistical tie. |

**Catch:** it needs **BF16/FP4-class NVIDIA hardware**, not an AMD Vulkan card; 21 GB does not
fit 10 GB; and there is no GGUF. It is excellent evidence that **4-bit Qwen3.8-27B keeps its
quality and its long-context recall**, which is exactly the evidence that makes the 4-bit
Qwen3.8 a quality reference. It does not make the 2-bit GGUF safe.

### 5.2 Qwen3.5-122B-A10B-NVFP4 / Less-is-MoE 50% prune

NVIDIA also ships `nvidia/Qwen3.5-122B-A10B-NVFP4` (2026-06-01) and a structurally pruned
variant that removes **50% of routed-expert FFN neurons** using 64 GPQA calibration samples
("Less-is-MoE" mean-absolute-gradient), **no optimizer step**. File size drops from 250 GB BF16
to **82.9 GB** NVFP4 (66.8% smaller). Quality after a training-free 50% neuron prune is not
independently established, and 82.9 GB still needs an H200. Not a candidate; the abstraction
(structural expert pruning to cut total bytes while keeping active bytes constant) is worth
remembering for a future 32 GB card.

### 5.3 Nemotron 3.5 Lightning is NVIDIA's *own* smaller model, not a smaller Qwen

NVIDIA positions the 30B-A3B Lightning directly against Qwen3.6-35B-A3B. Its own card loses on
MMLU-Pro (81.94 vs 85.63), GPQA (75.44 vs 83.40), HLE (11.72 vs 19.56), SWE-bench (51.56 vs
70.12) and TB 2.1 (24.58 vs 44.38). If the operator's phrase meant "NVIDIA's small Qwen
competitor", this is it, and it fails the quality bar.

## 6. Fit arithmetic, all candidates in one table

Assumptions: 9.4 GB usable VRAM, 10 GB free host RAM, 140 GB/s VRAM dependent, 11 GB/s PCIe.
Weights are the actual GGUF file, not the nominal parameter count.

| Model | Total / active | GGUF used | Weights | KV/token f16 (q4) | KV @500K q4 | VRAM weights / host bytes | Active B/token | Projected decode | Fits? |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3.8-27B** | 27.8B dense | UD-IQ2_XXS 7.21 GB | 7.21 GB | 64 KiB (16 KiB) | **8.2 GB** | 7.21 / 8.2 GB KV | 7.21 GB | **~796 ms, 1.26 tok/s** | **yes, with ~1.2 GB paging** |
| **Qwen3.6-35B-A3B** | 35B / 3.5B | UD-IQ2_XXS 10.76 GB | 10.76 GB | 20 KiB (5 KiB) | **2.56 GB** | 6.24 / 4.52 GB | 1.08 GB | **~64 ms, 15.6 tok/s** | **yes** |
| Nemotron 3.5 Lightning | 30B / 3B | custom 2.47 bpw 9.76 GB | 9.76 GB | 6 KiB (1.5 KiB) | **0.77 GB** | 8.13 / 1.63 GB | 0.93 GB | **~25 ms, 40 tok/s** | yes, quality fails |
| Qwen3.5-122B-A10B | 122B / 10B | Q2 ~40 GB | 31.4 GB @2.06 | ~24 KiB | ~3.1 GB | n/a | 2.58 GB | n/a | **no** (needs 32 GB+) |
| Qwen3.8-2.4T-A95B | 2.4T / 95B | none usable | 618 GB @2.06 | n/a | n/a | n/a | 24.5 GB | n/a | **no** (8x H200) |
| DeepSeek V4-Pro | 1.6T / 49B | none usable | 412 GB @2.06 | n/a | n/a | n/a | 12.6 GB | n/a | **no** (8x H200) |
| DeepSeek V4-Flash | 284B / 13B | Q2 ~73 GB | 73 GB @2.06 | n/a | n/a | n/a | 3.35 GB | n/a | **no** (1x H200) |
| Kimi K2.6 | 1T / 32B | Q2 ~258 GB | 258 GB @2.06 | n/a | n/a | n/a | 8.2 GB | n/a | **no** (2x H200) |
| GLM-5.3-Flash | 320B / 18B | Q2 ~82 GB | 82 GB @2.06 | n/a | n/a | n/a | 4.6 GB | n/a | **no** (1x H200) |
| MiniMax M2.1 | 230B / 10B | Q2 ~59 GB | 59 GB @2.06 | n/a | n/a | n/a | 2.6 GB | n/a | **no** (1x H100) |
| Qwen3.8-Flash-Next | ~200B / 10 active | IQ1_M 68 GB | 68 GB | n/a | n/a | n/a | n/a | n/a | **no** (1x H100) |

Notes on the three that fit:

- Qwen3.8's 8.2 GB KV is the entire reason decode is 1.3 tok/s. It is a **dense** model: all
  7.21 GB of weights are read every token, and 16 full-attention layers read 8.2 GB of KV from
  host. There is no expert sparsity to exploit.
- Qwen3.6's 2.56 GB KV and 1.08 GB active read are why it is 10x faster. The 4.52 GB of host
  weights are inactive experts; only ~42% of the active 1.08 GB crosses PCIe. This is the
  correct architecture for the box, at a 1.9-point quality cost.
- Nemotron's 6 KiB/token KV is why it is the fastest of the three (~40 tok/s), but its 51.56
  SWE-bench Verified is 18.6 points below Qwen3.6's 70.12 on the same benchmark. It is a speed
  control, not a quality candidate.

## 7. Ranking

Criteria in order: **fits the box at 500K**, **has a runnable GGUF**, **quality evidence at
least matching Inkling 2 Mini (AAII v5 20.1)**.

| Rank | Model | Fit | GGUF | Quality | Verdict |
|---:|---|---|---|---|---|
| **1** | **Qwen3.8-27B** | 7.21 GB weights + 8.2 GB q4 KV (all KV in host) | yes, 7.21 GB | **20.1, exact tie at BF16/4-bit**; TB 2.1 +1.4; SWE Pro -4.1 | **The only candidate whose published quality clears the bar.** The 2-bit quant is the risk; the gate decides. Decode ~1.3 tok/s. |
| **2** | **Qwen3.6-35B-A3B** | 10.76 GB weights (6.24 VRAM / 4.52 host) + 2.56 GB q4 KV | yes, 10.76 GB | 18.2, **-1.9** | Best fit and speed (~15 tok/s), 70/70 certified to 1M, but below the quality bar. Immediate fallback. |
| **3** | Nemotron 3.5 Lightning | 9.76 GB custom + 0.77 GB KV | yes, but 19.4 GB public; 9.76 GB custom | 6 on a different index version; far below 20.1 | Fits and is fast (~40 tok/s), but not a quality candidate. Control only. |
| **4** | Qwen3.5-122B-A10B | 31.4 GB weights | yes, ~40 GB Q2 | ~Opus-adjacent MoE | Does not fit 16 GB RAM. Needs 32 GB VRAM / 64 GB RAM. |
| **5** | Qwen3.8-2.4T-A95B | 618 GB | no usable | ≈ Opus 4.8 | Not a candidate. 8x H200. |
| **6** | DeepSeek V4-Pro | 412 GB | no usable | ≈ Opus 4.7 | Not a candidate. 8x H200. |
| **7** | DeepSeek V4-Flash | 73 GB | Q2 ~73 GB | strong 13B-active | Not a candidate. 1x H200. |
| **8** | Kimi K2.6 | 258 GB | Q2 ~258 GB | SWE 80.2 | Not a candidate. 2x H200. |
| **9** | GLM-5.3-Flash | 82 GB | Q2 ~82 GB | TB 82.7 | Not a candidate. 1x H200. |
| **10** | MiniMax M2.1 | 59 GB | Q2 ~59 GB | Sonnet-class | Not a candidate. 1x H100. |

The ranking is deliberately strict. Qwen3.6 is the more *useful* model on this box, but it is a
quality downgrade; recommending it as the top candidate would violate the operator's own bar.
The honest recommendation is: **test Qwen3.8 first**; if the 2-bit gate fails, Qwen3.6 is the
fallback and the quality question becomes "is 18.2 minus the 2-bit tax better than no 500K at
all?"

## 8. What it would take for the models that do not fit

| Model | Minimum viable box | Why |
|---|---|---|
| Qwen3.8-27B at Q4_K_M (16.56 GB) + 500K q4 KV (8.2 GB) | 24 GB VRAM + 32 GB RAM | Weights + KV = 24.8 GB. An RX 7900 XTX 24 GB / RTX 4090 24 GB is the entry point; this is the "quality-first" 500K build. |
| Qwen3.6-35B-A3B at Q4_K_M (22.13 GB) + 500K q4 KV (2.56 GB) | 24 GB VRAM + 32 GB RAM | 24.7 GB total; the 7900 XTX runs it with headroom. |
| Qwen3.5-122B-A10B at Q2 (~40 GB) + 500K q4 KV (~3.1 GB) | 48 GB VRAM or 64 GB unified | One RTX 6000 Ada 48 GB, or a 64 GB Mac Studio / DGX Spark. |
| DeepSeek V4-Flash at Q2 (~73 GB) | 1x H200 141 GB or 2x A100 80 GB | 73 GB weights + KV. |
| GLM-5.3-Flash at Q2 (~82 GB) | 1x H200 141 GB | 82 GB weights + 1M KV. |
| Kimi K2.6 at Q2 (~258 GB) | 2x H200 141 GB | 258 GB weights. |
| DeepSeek V4-Pro at Q2 (~412 GB) | 8x H200 141 GB | 412 GB weights + 1M KV. |
| Qwen3.8-2.4T-A95B at Q2 (~618 GB) | 8x H200 141 GB or 4x B200 192 GB | 618 GB weights + KV. |
| NVIDIA Qwen3.8-27B-NVFP4-QAD | 1x RTX 5090 32 GB (Blackwell), Linux, vLLM/SGLang | 21 GB checkpoint, 262K max, no GGUF. |

The project's measured conclusion stands: on the RX 6700, the verified maximum for **Inkling**
is 128K at 19.76 tok/s; the 500K graph needs ~13.5 GiB and a >=16 GiB, >=528 GB/s GPU. The new
hybrid models change the KV term, not the weight term. Qwen3.8's 8.2 GB KV is *smaller* than
Inkling's 13.5 GiB total, which is why it can complete 500K where Inkling could not; but it
still needs host KV and pays PCIe latency.

## 9. The exact gate for the top candidate

### 9.1 Download

| Artifact | Size | SHA-256 |
|---|---:|---|
| `Qwen3.8-27B-UD-IQ2_XXS.gguf` | **7,206,043,648 B (7.21 GB)** | `f51f7340110329e897623338c9458544a88a76bfbc360808c847b8d8d0277a6c` |
| `Qwen3.8-27B-UD-Q2_K_XL.gguf` (quality fallback) | 9,948,666,784 B (9.95 GB) | `18f1187f38e7994b05c08cb45c674b90b7f17523687c83a4614fe493f7ea739d` |
| `mmproj-F16.gguf` (only if vision is needed) | ~0.93 GB | from the same repo |
| llama.cpp | **b12810 if its commit is at/after `16f80bd` (2026-11-20, PR #30207); otherwise a newer build.** b8317 is the floor for GDN, but the chunked Vulkan kernel is what makes 500K prefill viable. |

Download command:

```powershell
huggingface-cli download unsloth/Qwen3.8-27B-GGUF `
  Qwen3.8-27B-UD-IQ2_XXS.gguf --local-dir models\qwen38
```

### 9.2 Serve

```powershell
.\build\llama-b12810-xkv\build-vulkan\bin\llama-server.exe `
  -m models\qwen38\Qwen3.8-27B-UD-IQ2_XXS.gguf `
  -ngl 99 -c 524288 -fa on `
  --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144 `
  --override-kv qwen35.context_length=int:524288 `
  -ctk q4_0 -ctv q4_0 --no-kv-offload `
  -b 512 -ub 256 -np 1 --jinja `
  --host 127.0.0.1 --port 8080
```

Why these flags:

- `-c 524288` = 2 x 262,144. Qwen's own guidance for ~524K is **factor 2.0**, not 4.0.
- `--no-kv-offload` puts all 8.2 GB of q4 KV in host RAM; the weights stay in VRAM.
- `-b 512 -ub 256` keeps the compute arena small; with `--no-kv-offload` the VRAM budget is
  just the 7.21 GB of weights plus the arena, which is why the weights fit.
- `-fa on` is required; without it the 16 full-attention layers at 500K are not viable.

### 9.3 Gate 1: 16K quality (must pass before the 500K run)

- Fixture: `fixtures/qa-gt16k.json` (10 questions, k01-k10), served from
  `fixtures/qa-gt16k-serve.tsv`.
- Protocol: fixed seed, `--think-budget 32`, decode 320, temp 0.6, one cold server.
- Score:

```powershell
python scripts\qa-groundtruth.py `
  --fixture fixtures\qa-gt16k.json `
  --transcript results\raw\qwen38\qa-gt16k.md `
  --gate 9
```

- **Pass: >= 9/10.** Inkling 2 Mini's reference is **10/10**; 9/10 is the fixed-seed gate in
  `docs/plan-50.md`.
- Also record: no repetition loop, finish reason `stop`, tokens/s, and the four low-risk
  questions (k02, k05, k06, k09) at >= 3/4.
- **If it scores <= 8/10:** retry with `UD-Q2_K_XL` (9.95 GB) and 1.5 GB of host weight spill.
  If that also fails, Qwen3.8 at this box's 2-bit budget is disqualified and Qwen3.6-35B-A3B
  becomes the test.

### 9.4 Gate 2: the 500K run

- Prompt: `fixtures/prompt-500k.txt`, **499,995 document tokens**; rendered with the instruction
  block it is **500,010 tokens**, the project's verified 500K prompt (`SUMMARY.md`).
- Questions: `fixtures/qa-500k-gate.json` (10 questions, n01-n10) at depths 5-95%. If a deeper
  gate is wanted, use the 20-question `fixtures/qa-groundtruth-500k.json` and require >= 10/20.
- Protocol: one cold request, `cache_prompt=false`, 256 generated tokens, temp 0, fixed seed.
- Score:

```powershell
python scripts\qa-groundtruth.py `
  --fixture fixtures\qa-500k-gate.json `
  --transcript results\raw\qwen38\qa-500k.md `
  --gate 6
```

- **Pass: >= 6/10**, with no category at zero (at least one named-action, one place, one
  numeric, one relationship). The summary questions are a rubric, not proof of reading.
- **Evidence checks (all mandatory):**

| Check | Pass condition |
|---|---|
| `cache_n` | 0 on the first request |
| `prompt_n` | >= 500,000 (500,010 rendered; 499,995 document) |
| `truncated` | false |
| Context shift | no `context shift` line |
| Page-file delta | < 1.5 GiB (this candidate needs ~1.2 GB of paging for the 8.2 GB host KV; < 512 MiB is the normal target) |
| Peak dedicated VRAM | < 9.4 GB |
| Peak shared GPU memory | < 1.0 GB (if it exceeds 2 GB, kill and record) |
| Hard faults | < 20,000/s sustained for 5 min |
| Device loss | none |
| Prefill | < 6 h (projected 2-4 h) |
| Decode | > 1.0 tok/s (projected 1.2-1.3) |

- **Kill criteria:** `vk::Queue::submit: ErrorDeviceLost`, hard faults > 20k/s for > 5 min,
  page-file delta > 1.5 GiB, or prefill > 6 h. Record the exact token count at failure, as the
  Inkling 500K run did.
- **What success proves:** Qwen3.8-27B completed 500K on 10 GB + 16 GB, at >= 6/10 ground-truth
  retrieval, with no swap and no device loss. It does not prove 50 tok/s; it proves the quality
  bar is reachable at 500K on this box for the first time.

### 9.5 Cost and time

| Phase | Projected |
|---|---|
| Download | 7.21 GB |
| Load | ~30-60 s (7.21 GB from disk) |
| 16K gate | ~10-20 min (prefill + 320 tokens) |
| 500K prefill | **2-4 h** |
| 500K decode (256 tokens) | ~3.3 min at 1.3 tok/s |
| 500K total | **< 5 h**, inside the 30 h approval |

### 9.6 If the operator wants speed instead of the exact quality tie

Run the same gate on **Qwen3.6-35B-A3B** (`UD-IQ2_XXS`, 10.76 GB) with
`--n-cpu-moe` tuned so 6.2 GB of weights stay in VRAM and `-ctk q4_0 -ctv q4_0` (2.56 GB KV).
Projected 15 tok/s, 30-60 min prefill, 70/70 retrieval certified to 1M on a community build.
The gate thresholds are the same, but Gate 1 needs >= 8/10 because the BF16 starting point is
18.2, not 20.1. If it passes at 8/10, it is the better daily driver; it is not the better
quality claim.

## 10. The catch list, stated plainly

1. **No candidate has native 500K.** Qwen3.8 and Qwen3.6 are 262K native + YaRN. Qwen3.8 has
   independent 653K/1.05M needle evidence; Qwen3.6 has a 70/70 community certification to 1M.
   Inkling is native 1M but cannot run 500K on this box. Native 500K at this quality does not
   exist in the open-weight set reviewed.
2. **No candidate has a 4-bit GGUF that fits at 500K.** Qwen3.8 Q4_K_M is 16.56 GB; Qwen3.6
   Q4_K_M is 22.13 GB. The box forces 2-2.5 bits, and Unsloth's own data says `IQ2_XXS` retains
   **84.1%** of thinking quality and that 1-bit should not be used for agentic work. The gate
   measures the real loss; the projection is ~17 AA-equivalent for Qwen3.8 at IQ2.
3. **NVIDIA's 4-bit Qwen is not a GGUF and not AMD.** NVFP4-QAD requires Blackwell + vLLM/
   SGLang, 21 GB, 262K max. It is quality evidence, not a runtime.
4. **Vulkan GDN is correct on RDNA2 but not benchmarked at 500K.** The op passes 36/36
   correctness tests on an RX 6700 XT; the chunked kernel merged 2026-11-20. RDNA4 has a
   documented decode collapse. Our b12810 build must include the chunked kernel; verify with
   `test-backend-ops -o GATED_DELTA_NET` before the run.
5. **Qwen3.8's 500K KV is 8.2 GB in host RAM.** That is the difference between 1.3 tok/s and
   the 50 tok/s mission. The PCIe read is the binding term, not the GPU. If a future build can
   put the KV in VRAM (needs ~16 GB VRAM at q4, or 2-bit KV), the same model jumps to ~9 tok/s
   at 140 GB/s.
6. **The huge sparse models are hardware, not software.** Qwen3.8-2.4T-A95B at 2.06 bpw is
   618 GB; V4-Pro is 412 GB. No quantization trick makes them fit 16 GB. Record the requirement
   and move on.

## 11. One-line answer

**Qwen3.8-27B** is the only model that can run 500K on the RX 6700 + 16 GB and match Inkling 2
Mini's published quality: 7.21 GB IQ2_XXS weights in VRAM, 8.2 GB q4 KV in host RAM, ~1.3 tok/s
decode, 2-4 h prefill, and an independent 20.1 AA tie at BF16/4-bit. The IQ2 gate decides
whether that tie survives the box's 2-bit budget. **Qwen3.6-35B-A3B** is the model to test if the
operator will accept 18.2 and wants ~15 tok/s. The huge sparse model is **Qwen3.8-2.4T-A95B**
(2.4T/95B, ~Opus 4.8); NVIDIA's smaller Qwen is **Qwen3.8-27B-NVFP4-QAD** (2.8x smaller, 0.56 pt
max drop, Blackwell-only); neither fits this box.

## 12. Sources

Primary pages reviewed (all accessed 2026-12-03):

- Qwen3.8-27B model card and config: https://huggingface.co/Qwen/Qwen3.8-27B
- Qwen3.8-27B GGUF (sizes, SHA-256): https://huggingface.co/unsloth/Qwen3.8-27B-GGUF
- Qwen3.8-27B 1M YaRN guide: https://www.alibabacloud.com/blog/603509
- Independent 1M needle test: https://waelmansour.com/blog/one-million-token-context-on-two-rtx-5090s/
- DGX Spark 512K/1M needle + throughput: https://github.com/tsarihan/qwen3.8-27b-dgx-spark-gb10-playbook
- Dual-3090 524K YaRN run: https://github.com/elsung/qwen38-27b-dual-3090-bench/blob/master/docs/LONG_CONTEXT.md
- llama.cpp 520K YaRN crash report: https://github.com/ggml-org/llama.cpp/issues/27090
- Qwen3.6-35B-A3B model card and config: https://huggingface.co/Qwen/Qwen3.6-35B-A3B
- Qwen3.6 1M needle certification: https://huggingface.co/satgeze/Qwen3.6-35B-Uncensored-HauhauCS-1M-GGUF
- Qwen3.6-35B-A3B GGUF sizes: https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF
- Nemotron 3.5 Lightning card (benchmark table vs Qwen3.6): https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Nemotron 3.5 Lightning config: same repo `config.json`
- Nemotron 3.5 Lightning GGUF: https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF
- NVIDIA Qwen3.8-27B-NVFP4-QAD: https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD
- Independent NVFP4 shootout: https://jared-hpc.com/posts/nvfp4-qwen38-27b-rtx5090/
- Qwen3.8-2.4T-A95B card: https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B
- Qwen3.8-2.4T-A95B benchmark table: https://oneinfer.ai/models/Qwen/Qwen3.8-2.4T-A95B/benchmarks
- DeepSeek V4 comparison: https://www.datacamp.com/blog/deepseek-v4-vs-claude-opus-4-7
- DeepSeek V4 0813 GA: https://www.contextstudios.ai/blog/deepseek-v4-pro-0813-ga-open-weight-frontier-beats-opus-4-8-on-terminal
- Kimi K2.5/K2.6 specs: https://bestcodes.dev/blog/kimi-k2-5-benchmarks
- GLM-5.3-Flash: https://www.edenai.co/post/glm-5-3-flash-benchmark-vs-gemini-deepseek-gpt-5-6
- MiniMax M2.1: https://aicybr.com/blog/minimax-m2-1-complete-guide
- Qwen3.5-122B-A10B NVFP4: https://huggingface.co/nvidia/Qwen3.5-122B-A10B-NVFP4
- Less-is-MoE prune description: https://savrn.com/models/qwen3-5-122b-a10b-nvfp4
- Qwen3.8-Flash-Next config and GGUF: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- GDN Vulkan correctness on RX 6700 XT: https://github.com/ggml-org/llama.cpp/discussions/27369
- GDN Vulkan chunked kernel PR: https://github.com/ggml-org/llama.cpp/pull/30207
- RDNA4 GDN decode collapse: https://github.com/ggml-org/llama.cpp/issues/26795
- Unsloth Dynamic 3.x quant retention (84.1% for IQ2_XXS): https://unsloth.ai/docs/basics/dynamic-3.0-ggufs
- Qwen3.8 quant/thinking discussion: https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/discussions/135
- Inkling 2 Mini project baseline: `SUMMARY.md`, `docs/plan-50.md`, `fixtures/qa-500k-gate.json`

Raw artifacts for the gate already exist in the repo: `fixtures/prompt-500k.txt` (499,995
tokens), `fixtures/qa-gt16k.json` (10 questions, 10/10 baseline), `fixtures/qa-500k-gate.json`
(10 questions, 5-95% depth), and `scripts/qa-groundtruth.py` (scorer).
