# Bonsai 2.5 27B as a vehicle for 500K document QA — evaluation

Date: 2026-11-29. CPU/web only; no GPU run. Every number below is either quoted from a
PrismML artifact (config, GGUF header, model card, whitepaper) or derived from those values by
arithmetic shown in the text.

## Verdict

**(c) Not viable for this project.** The binding constraint is KV, not weights.

- Bonsai keeps KV on **16 full-attention layers** with **4 KV heads × head_dim 256**, i.e.
  **32,768 values per token** — exactly **4.00×** Inkling-2-Mini's measured 8,192.
- At 500K that is **9.22 GB at q4_0 (4.5 bpv)**, **8.19 GB at a pure 4 bits**, **32.77 GB at f16**,
  against a measured device budget of 9.39 GB that must also hold 5.99 GB of dense weights.
- Weights + 500K KV + GDN state + compute = **15.96 GB**. That exceeds the 10 GB card *and*
  the 16 GB of system RAM (15.2 GB of payload with Windows resident).
- Its **native context is 262,144**, so 500K is already a 2× YaRN extrapolation that PrismML
  never evaluated.

Reduced-context envelope, if the 500K target is abandoned: **~144K** with PTQ1_0 and our q4 KV
scheme; **~52K** on the Vulkan-only Q2_0 file. Both are set out in §3.

**"Lossless" is refuted.** PrismML never claims it — the word does not appear on prismml.com, in
the model card, or in the whitepaper. Their own numbers are 82.12 vs 84.32 (general, 16
benchmarks) and 76.0 vs 78.0 on AA-LCR, the one long-document benchmark. Details in §4.

---

## 1. Architecture — dense, hybrid attention, 262K native

From `Qwen/Qwen3.8-27B/config.json` → `text_config` (the base model Bonsai is quantised from),
cross-checked against the GGUF header (`"architecture":"qwen35"`,
`"context_length":262144`, `total` = 26,895,998,464 parameters):

| Field | Value |
| :--- | :--- |
| `num_hidden_layers` | **64** |
| `layer_types` | 48 × `linear_attention`, **16 × `full_attention`**, period 4 (`full_attention_interval: 4`) |
| `num_attention_heads` | 24 |
| `num_key_value_heads` | **4** |
| `head_dim` | **256** |
| `hidden_size` | 5120 |
| `intermediate_size` | 17408 (SwiGLU, dense MLP) |
| `max_position_embeddings` | **262144** |
| `partial_rotary_factor` | 0.25 (64 of 256 dims rotated) |
| `rope_theta` | 10,000,000 |
| linear-attn state | `linear_num_value_heads` 48 × `linear_value_head_dim` 128, `linear_key_head_dim` 128, conv kernel 4 |

- **Dense, not MoE.** Arch string is `qwen35`, not `qwen35moe`; `llama-model.cpp` dispatches it to
  `llama_model_qwen35`. 24.35B language params are all active on every token.
- **Hybrid, not sliding-window.** 48 Gated-DeltaNet (linear/recurrent) layers + 16 full-attention
  layers. There is no SWA. `llama-model.cpp` builds two memories and filters
  `filter_attn = !hparams.is_recr(il)`, so **only the 16 full-attention layers allocate KV**; the
  other 48 hold a context-independent recurrent state of
  `48 × (6144 × 128) × 4 B = 0.151 GB`.
- Native context **262,144**. Qwen's card: "262,144 natively and extensible up to 1,000,000", via
  YaRN `factor: 4.0`. 500K would be `factor ≈ 2.0` extrapolation — never benchmarked by PrismML.

This is the crux: 48/64 layers are cheap, but the 16 that are not have **256-dim heads with only 4
KV heads**, which is a wide, expensive KV footprint per layer.

## 2. KV cost at 500K — the arithmetic

```
values/token = 16 layers × 4 kv_heads × 256 head_dim × 2 (K and V) = 32,768
```

| KV precision | B/token | @262,144 (native) | **@500,000 (target)** |
| :--- | ---: | ---: | ---: |
| f16 (16 bpv) | 65,536 | 17.18 GB | **32.77 GB** |
| q8_0 (8.5 bpv) | 34,816 | 9.13 GB | **17.41 GB** |
| q5_1 (6.0 bpv) | 24,576 | 6.44 GB | **12.29 GB** |
| q4_0 (4.5 bpv) | 18,432 | 4.83 GB | **9.22 GB** |
| 4-bit, no scales | 16,384 | 4.29 GB | **8.19 GB** |

**KV alone at 500K is 9.22 GB at q4_0 — it exceeds the ~3.5 GB bar on its own, before any weights.**

Full budget at 500K, using our measured device ceiling (`docs/autonomous-log.md`: "device 9.39 GB"
at 500K, 13.3 tok/s) and the smallest published file:

| Item | GB |
| :--- | ---: |
| PTQ1_0 weights (5.994 GB file, 1.76 bpw, dense — all resident, cannot be paged) | 5.99 |
| 500K KV @ q4_0 | 9.22 |
| GDN recurrent state (48 layers, f32) | 0.15 |
| Vulkan compute buffers / graph | ~0.60 |
| **Total** | **15.96** |

Against 10 GB VRAM: over by **~6.6 GB**. Against 16 GB RAM (if KV were host-resident instead):
15.96 GB of payload plus Windows — also does not fit. **There is no placement of this model at
500K on this machine.**

Why Bonsai is 4× worse than what we already run, per token:

- Inkling-2-Mini measured: `18.00 MiB / 4096 tokens` at q4_0 base = **4,608 B/token**
  (`docs/kv-precision.md`) → 2.15 GiB at 500K.
- Bonsai at the same q4_0: `32,768 × 4.5/8` = **18,432 B/token** → exactly **4.00×**.

Our cross-pass sharing and q4 storage do not help here: they are per-value savings, and Bonsai has
4× as many values per token. Porting the scheme unchanged gives `4 × 2.62 GB ≈ 10.2 GB` at 500K.
To reach 500K inside a 2.65 GB KV budget we would need `2.65e9 / 500000 × 8 / 32768 = 1.29` bits per
value — below any KV quantisation that preserves retrieval. That is the wall, expressed as a number.

## 3. Deployment

**llama.cpp support: yes, architecture and rotation.** Stock llama.cpp has `LLM_ARCH_QWEN35`,
Gated-DeltaNet kernels including `gated_delta_net_f32_d128` (matches `linear_value_head_dim` 128),
and an explicit `prism.hadamard` GGUF key with an arch whitelist in `llama-model.cpp` that throws
`"prism.hadamard: arch ... is not verified to apply the activation transform"` for anything else.
`llama_mul_mat_hadamard` rotates q/k/v and stores K/V in the rotated basis, so the rotation is
also a KV-cache design choice.

**But not on Vulkan at the small size.** Grepping the PrismML fork's
`ggml/src/ggml-vulkan/ggml-vulkan.cpp`: `TQ1_0` → **0 hits**; `TQ2_0` and `Q2_0` → present with
`CREATE_MM2` matmul pipelines. The 5.994 GB PTQ1_0 file is the 1.76 bpw ternary packing that needs
TQ1_0 kernels, and the card scopes those to "CUDA + Metal" (plus SYCL). RX 6700 is gfx1031, which
has no official ROCm support, so **Vulkan is our only path** — and on Vulkan the smallest runnable
file is Q2_0 at **7.673 GB**.

| File | Size | Vulkan? | KV budget @9.39 GB device | Max context @ q4_0 |
| :--- | ---: | :--- | ---: | ---: |
| PTQ1_0 (1.76 bpw) | 5.994 GB | **no** (no TQ1_0 kernels) | 2.65 GB | **~144K** |
| PQ2_0 | 7.253 GB | TQ2_0 present | 1.39 GB | ~75K |
| Q2_0 (stock) | 7.673 GB | yes | 0.97 GB | **~52K** |

So as shipped on this hardware, Bonsai gives **~52K** of context, not 144K. Reaching 144K requires
writing TQ1_0 matmul kernels for Vulkan ourselves first.

**Our engine would need new kernels regardless.** It currently carries Inkling-specific ones
(MoE routing, expert prefetch, SWA, cross-pass KV). Bonsai needs, from scratch: fast Walsh–Hadamard
transform on activations per layer, Gated-DeltaNet scan with conv-4 state (48 layers), ternary
TQ1_0 dequant-matmul for Vulkan, and a 256-dim-head full-attention path. That is a larger kernel
programme than the one that just got the Inkling forward pass to match llama.cpp at 4,096 tokens —
and it buys a model that holds 52–144K, not 500K.

## 4. Quality — the measured gap, and where it was measured

From the model card and whitepaper (Table 8), thinking mode, `xhigh`, pass@1:

| Benchmark | Qwen3.8 FP16 | Bonsai 2.5 | Gap |
| :--- | ---: | ---: | ---: |
| **AA-LCR** (document QA, 72–115K tokens) | 78.0 | **76.0** | **−2.0** |
| MMLU-Redux | 91.5 | 89.1 | −2.4 |
| GPQA Diamond | 90.5 | 87.7 | −2.8 |
| AIME26 | 94.6 | 94.2 | −0.4 |
| HMMT26 | 91.7 | 86.0 | −5.7 |
| LiveCodeBench v6 | 87.6 | 83.0 | −4.6 |
| IFEval | 91.3 | 90.8 | −0.5 |
| **General average (5 categories, 16 benchmarks)** | **84.32** | **82.12** | **−2.20** |
| Agentic coding avg (3) | 60.5 | 54.2 | −6.3 (89.6% retained) |
| Tool calling avg (5) | 77.7 | 77.2 | −0.5 |

- **Not lossless.** 82.12 vs 84.32 is a 2.20-point gap, 97.4% retention. The whitepaper's summary
  says "82.3 against 84.4"; the per-benchmark table averages to 82.12/84.32 exactly, so the card's
  figure is the arithmetically correct one and the whitepaper's is a rounding slip. Either way it
  is a gap, and Terminal-Bench 2.1 is −10.7 points (60.1 vs 70.8).
- **Long-context document QA was evaluated — once, at ~100K.** AA-LCR is 100 questions over
  72K–115K-token document sets, multi-document, no tools. That is a genuine proxy for our use case,
  and the gap there is **−2.0 points**, the mildest in the table. Credit where due: this is the
  number that matters most for us and it is the one they hold best.
- **Nothing above 115K was measured.** No RULER, no needle-in-haystack at depth, no multi-needle,
  no evaluation at 200K, 262K, or 500K. The whitepaper's Limitations section discusses
  long-horizon *agentic* episodes and lists "sub-4-bit KV caches" as roadmap — it does not report
  long-context retrieval at all beyond AA-LCR. For a 500K claim there is **zero** supporting
  evidence, and the model would additionally be running 2× beyond its native window under YaRN.
- **Speed claims.** "9× less memory" checks out exactly: 53.8 / 5.93 = 9.07. "8× faster" appears
  in none of the artifacts; the fastest decode they publish is 189–192 tok/s on H200/B200. A
  27.36B FP16 model is bandwidth-bound at ~146 tok/s on B200's 8 TB/s, so the real speedup over
  FP16 on the same GPU is **~1.3–2.1×**, not 8×. The 8× figure only makes sense against an FP16
  build that does not fit and swaps.

## 5. What would have to be true (the one open path, unmeasured)

500K needs KV residency cut from 9.22 GB to ≤2.65 GB, i.e. to **29%**. Quantisation cannot do it
(that is 1.29 bpw). The only remaining lever is **sparse key selection on the 16 full-attention
layers** — the same family of trick as `docs/read-sparse.md` and `docs/sparse-kv.md`, but applied to
a dense-attention model with 256-dim heads rather than Inkling's SWA layers.

That is a research project with no measurements behind it, it would not transfer our existing
kernel work, and the payoff is a model that is 2.20 points behind its own FP16 parent on general
capability and 2.0 behind on AA-LCR. It is not a reason to switch; it is the only thing that would
make switching possible, and it should be costed as such before any port begins.

## Bottom line

| Question | Answer |
| :--- | :--- |
| Lossless? | **No.** 82.12 vs 84.32 general, 76.0 vs 78.0 AA-LCR. PrismML never claimed it. |
| Dense or MoE? | Dense, 24.35B active. No expert paging possible — all 5.99 GB touched per token. |
| Fits 500K on 10 GB? | **No.** 9.22 GB of KV alone at q4_0; 15.96 GB total. |
| Fits 262K native? | No at f16 (17.18 GB), no at q4_0 (4.83 GB + 5.99 GB weights = 10.8 GB). |
| Max context on this box | **~52K as shipped (Vulkan/Q2_0)**, ~144K only after writing TQ1_0 Vulkan kernels. |
| Engine work to adopt | Hadamard transform, GDN scan, ternary Vulkan matmul, 256-dim-head attention — all new. |
| Recommendation | **Stay on Inkling.** 500K at 13.3 tok/s with a forward pass proven at 4,096 already beats a 52K model that needs a new kernel stack. |

## Sources

- `Qwen/Qwen3.8-27B/config.json` — architecture fields quoted in §1.
- `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` — README (benchmarks, packings, speed tables), file tree
  (5.994 / 7.253 / 7.673 GB), GGUF header (`qwen35`, 262144, 26.9B params).
- `bonsai-2-5-27b-whitepaper.pdf` — Tables 1 and 8, §7 Limitations, §A methodology (AA-LCR is the
  only long-context benchmark; 262,144-token context used for agentic scaffolds).
- `ArtificialAnalysis/AA-LCR` card — 72K–115K tokens per document set, single call, no tools.
- `ggml-org/llama.cpp` `src/llama-model.cpp`, `src/llama-graph.cpp`, `src/llama-hparams.cpp`,
  `ggml/src/ggml-vulkan/ggml-vulkan.cpp` — arch dispatch, `filter_attn`, `llama_mul_mat_hadamard`,
  `prism.hadamard`, `gated_delta_net_f32_d128`, TQ1_0 absence on Vulkan.
- `PrismML-Eng/llama.cpp` + `PrismML-Eng/Bonsai-demo` — fork scope, Windows x64 Vulkan binaries.
- Internal: `docs/kv-precision.md` (18.00 MiB / 4096 tok @ q4_0), `docs/autonomous-log.md`
  (device 9.39 GB at 500K, 13.3 tok/s).
