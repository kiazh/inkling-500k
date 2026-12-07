# Sources 1-50: running large MoE models on small GPUs

Compiled 2026-12-07. Target box: RX 6700 10 GB (Navi 22, gfx1031, 320 GB/s), i7-8700 (6c/12t, AVX2, no AMX), 16 GB DDR4, PCIe 3.0/4.0 x16. Every URL below was fetched and returned HTTP 200 on 2026-12-07. Numbers are quoted as the source reports them; hardware is named where the source names it. `[L]` marks a vendor/project claim about its own system. Buckets are 10 sources each.

---

## Bucket 1 - MoE expert offload / residency

### 1. Fast Inference of Mixture-of-Experts Language Models with Offloading
- URL: https://arxiv.org/abs/2312.17238
- Type: paper
- Measured: Mixtral-8x7B-Instruct on T4 (Colab), RTX 3060, RTX 3080 Mobile and A100. Table 2, 2-bit experts: 2.092 tok/s T4, 2.278 RTX 3060, 2.655 RTX 3080 Mobile, 3.061 A100. 3-bit experts: 1.603 / 2.038 / 2.475 / 2.845. The paper's summary is "2-3 tokens per second depending on the hardware."
- Mechanism: mixed HQQ quantization of experts plus an LRU expert cache split between host and GPU, with speculative expert pre-loading (router look-ahead) to overlap the next layer's misses with the current layer's compute.
- Applies to us: partly. It is the canonical LRU + prefetch template, and its 2-3 tok/s on 6-10 GB cards is what happens when PCIe misses dominate. Our 320 GB/s VRAM helps only the resident part; PCIe is still ~32 GB/s.
- Take: router-lookahead prefetch into the LRU cache, not the specific quantization mix.

### 2. MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache
- URL: https://arxiv.org/abs/2401.14361
- Type: paper
- Measured: single NVIDIA A5000 24 GB over PCIe 4.0 at 24 GB/s; 3.1-16.7x per-token latency improvement over vLLM, Ollama, DeepSpeed and BrainStorm on DeepSeek and Mixtral models.
- Mechanism: records sparse expert-activation traces, selects a representative trace, and uses it to drive both cache replacement and prefetch instead of recency alone.
- Applies to us: yes. Batch-1 single-user locality is exactly our regime; the 24 GB A5000 is bigger than our 10 GB, but the trace-driven policy does not need the capacity.
- Take: trace-driven prefetch/replacement, not plain LRU.

### 3. Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models
- URL: https://arxiv.org/abs/2402.07033
- Type: paper
- Measured: Quadro RTX 6000 24 GB and RTX 6000 Ada 49 GB, with 56/256 or 125/256 experts resident. 1.26x single-batch inference, 1.30x long-prefill, 11.57x beam-search over baselines; TTFT 1.13x and ITL 1.43x average.
- Mechanism: decides per expert whether to run it on the CPU or copy it to the GPU, using measured copy and compute costs, while attention stays on the GPU.
- Applies to us: yes. The i7-8700 has AVX2 and 6 cores; for small batches, computing a miss on the CPU can beat uploading it. This is the idea behind `--moe-cache-cpu-share`.
- Take: cost-based CPU-versus-upload decision, re-measured on our box.

### 4. PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU
- URL: https://arxiv.org/abs/2312.12456
- Type: paper
- Measured: single RTX 4090 24 GB; 13.20 tok/s average for quantized models and 8.32 tok/s for FP16, peak 29.08 tok/s; up to 8.00x (quantized) and 11.69x (FP16) over llama.cpp; OPT-30B reaches 82% of an A100's token rate.
- Mechanism: exploits power-law neuron activation. Hot neurons are preloaded on the GPU, cold neurons are computed on the CPU, with an adaptive predictor and neuron-aware sparse kernels.
- Applies to us: partly. It is neuron-level rather than expert-level, but the locality measurement and the CPU compute path transfer directly to routed experts.
- Take: profile the per-expert hot set and pin it; do not pay for a predictor until the hot set is measured.

### 5. KTransformers DeepSeek-R1/V3 tutorial
- URL: https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md
- Type: docs
- Measured: Xeon Gold 6454S, 2x32 cores, 4090D 24 GB, 382 GB DRAM (single socket), DeepSeek-V3 Q4_K_M. Prefill 54.21 tok/s (32 cores) -> 286.55 tok/s with the AMX MoE kernel and 6 experts; decode 8.73 -> 13.69 tok/s. llama.cpp on the same 2x32-core host: 10.31 tok/s prefill, 4.51 tok/s decode; claimed up to 27.79x. Minimum 14 GB VRAM, 382 GB DRAM. [L]
- Mechanism: keeps routed experts in host DRAM and computes them on the CPU with AMX kernels; attention, MLA/KV and shared experts stay on the GPU, so experts are never uploaded per token.
- Applies to us: partly/no. The i7-8700 has no AMX, only 6 cores, and 16 GB RAM cannot hold the 382 GB expert set. The architectural rule still holds: compute the expert where it lives when the link is the bottleneck.
- Take: an AVX2 CPU expert-FFN path for the layers that actually fit in 16 GB, not the full KTransformers stack.

### 6. llama.cpp PR #29887 - add a GPU cache for MoE experts kept in host memory
- URL: https://github.com/ggml-org/llama.cpp/pull/29887
- Type: repo
- Measured: Qwen3.8-Flash-Next Q4_0, 93.7 GiB total / 65.4 GiB experts, EPYC 7742 16 cores, PCIe 4.0 x16. RTX 4090 24 GB: 25.0 -> 40.7 tok/s (1.62x) with a 10.7 GB cache, 77% hit. RTX 5090 32 GB: 30.8 -> 67.8 tok/s (2.20x) with an 18.6 GiB cache, 89% hit. 10% of expert bytes is the author's starting point.
- Mechanism: an LRU cache of host-resident experts in VRAM. `MUL_MAT_ID` hits run on the GPU; only misses are uploaded. The fast path is limited to batches of 32 tokens or fewer.
- Applies to us: yes. Our 10 GB card can give roughly 2-4 GB to experts after weights and KV, so hit rate, not cache size, is the gate.
- Take: `--moe-cache-mib`, sized from measured hit rate rather than from free VRAM.

### 7. llama.cpp PR #30112 - support MoE cache over multiple GPUs
- URL: https://github.com/ggml-org/llama.cpp/pull/30112
- Type: repo
- Measured: 2x RTX 4090 layer split, Qwen3.8-Flash-Next Q4_0 (93.7 GiB, 65 GiB experts), EPYC 7742. Master `--fit`: 34.78 tok/s. `--fit --moe-cache-mib 6544`: 60.38 tok/s (1.74x), 85.9% hit. `-cmoe --moe-cache-mib 15000`: 64.39 tok/s (1.85x), 95.8% hit. Prompt throughput falls from 440.7 to 402.0 / 321.5 tok/s.
- Mechanism: one expert-cache bank per GPU, with each bank sized and filled independently; layers with host experts are split across the cards.
- Applies to us: partly. We have one GPU, so the multi-GPU gain does not apply; the per-bank hit accounting does.
- Take: per-bank hit-rate logging and the observation that prompt throughput pays for decode cache.

### 8. llama.cpp's MoE cache nearly doubled 30B decode speed on a free T4
- URL: https://inferprice.pages.dev/articles/llama-cpp-moe-expert-cache
- Type: blog
- Measured: Tesla T4 16 GB, Qwen3-30B-A3B Q4_K_M (18.6 GB), one Kaggle VM with 4 vCPUs and 31 GB RAM. Default placement 22.6 tok/s; `--cpu-moe` 9.6 tok/s; `--cpu-moe --moe-cache-mib 10000` 43.2 tok/s, 95.7% hit, prompt 382 tok/s. Four concurrent requests: 37.0 tok/s total, 92.3% hit.
- Mechanism: LRU expert cache in VRAM with hit/miss logging; misses uploaded over PCIe; only batches <=32 tokens use the cache.
- Applies to us: yes. A 16 GB T4 is the closest published analogue to our 10 GB card; the 2x only appears at 95.7% hit, and it collapses to 9.6 tok/s without the cache.
- Take: hit-rate instrumentation first; expect much less than 2x below 90% hit.

### 9. The expert cache: a 3x win on one model, a 3x loss on another
- URL: https://github.com/AbhayXplor/moe-expert-cache-study/blob/main/experiments/EXPERT_CACHE_AND_REAP.md
- Type: repo
- Measured: RTX 4060 Laptop 8 GB, 32 GB RAM, 32K context, llama.cpp b11537. Full Qwen3.6-35B-A3B: 22.02 -> 8.03 tok/s (-64%) with a 2048 MiB cache; 11.91 tok/s with 4096 MiB. REAP-48 (9.43 GB, 133 experts): 12.6 -> 39.6 tok/s (3.2x) at 5,120 MiB, best single run 45.6 at 4,608 MiB. Cache holds 11-22% of expert bytes on the full model vs 43-71% on REAP.
- Mechanism: the cache only pays when the pool holds roughly a third or more of the expert bytes. Below that, every token pays lookup and eviction overhead and hits too rarely to recover it.
- Applies to us: yes, as a kill rule. With ~20 GB of 4-bit experts and ~4 GB of cache we are near 20%, the losing side of their curve.
- Take: enforce `pool / expert_bytes >= 1/3` before enabling the cache; otherwise use static `--n-cpu-moe`.

### 10. RTX 4070 + --cpu-moe: 2.8x on Qwen 35B MoE
- URL: https://kenimoto.dev/blog/rtx-4070-cpu-moe-flag-2-8x-tokens
- Type: blog
- Measured: RTX 4070 12 GB, Qwen3.5-35B-A3B. All experts on CPU: 34.60 tok/s. 4 expert layers back on GPU: 27.19; 8: 16.88; 12: 15.29; 16: 14.06; 20: 12.85; 24: 11.71. VRAM 11.7 GB at the all-CPU setting; 2.8x over Ollama's 12.2 tok/s.
- Mechanism: `-ngl 99 --cpu-moe` keeps the sparse expert matrices in system RAM and puts attention, KV and dense/shared weights on the GPU, so no expert crosses PCIe per token.
- Applies to us: yes/partly. Same 12 GB class and the same counter-intuitive curve, but 16 GB RAM is tight for a 4-bit 35B expert set; an IQ2/IQ3 file or a pruned model is required.
- Take: sweep `--n-cpu-moe` in both directions; the fastest point may be all experts on the CPU.

---

## Bucket 2 - QSA / selective attention

### 11. Qwen4-35B-A3B on vLLM: Day-0 Support
- URL: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b
- Type: blog
- Measured: [L] One B300, FP8 checkpoint (39.7 GB model + 20.5 GB N-gram table in host memory). 1M-token context uses 8 GiB of NVFP4 KV; BF16 full attention in all 40 layers would need 80 GiB. Single request 514 tok/s, P50 TPOT 1.91 ms, TTFT 46 ms; 4 requests 336 tok/s each. MTP-3 accepts 2.25 tokens/step.
- Mechanism: 30 Gated DeltaNet layers keep a fixed-size state; only 10 QSA layers keep a growing KV. QSA's indexer scores 4-token blocks and each query reads its top 512 blocks (2,048 tokens) plus the current partial block.
- Applies to us: partly. The 35B + 20B model does not fit 10 GB, but the QSA geometry is the target: ~2,050 attended positions at any depth. 8 GiB per 1M tokens is 8 KB/token; 250K would be ~2 GB.
- Take: the 2,051-token attention budget and NVFP4/q8 KV, not the full model.

### 12. Qwen3.8-Flash-Next: Day-0 Support in SGLang
- URL: https://www.lmsys.org/blog/2026-08-26-qwen-flash-next
- Type: blog
- Measured: [L] TP4 on B200 with the NVFP4 checkpoint: 540 tok/s at batch 1 with MTP, acceptance length 3.3 including the bonus token. The indexer scans roughly L/4 small keys; sparse attention reads at most 2,051 positions. One BF16 compressed index key per four tokens, with the raw tail in a 4-slot ring; index-cache overhead reduced by 80%.
- Mechanism: four 128-d index query heads and one shared key head; every four raw index keys are averaged in FP32, normalized and RoPE'd at the block's first position. Top-512 blocks are expanded back to 2,048 token positions; the final softmax and V aggregation use the original uncompressed K/V.
- Applies to us: yes. The index cache at 250K is about 62.5K keys x 128 dims x 2 B = 16 MB per layer, which fits; the gather is the lever.
- Take: one compressed index key per four tokens plus top-512 block gather over the original K/V.

### 13. llama.cpp PR #28130 - gather-based sparse attention for QSA decode
- URL: https://github.com/ggml-org/llama.cpp/pull/28130
- Type: repo
- Measured: Qwen3.8-Flash-Next UD-IQ4_XS, 2x RTX A6000 (sm_86), q8_0 KV, single stream. 129.6K depth: 16.9-17.0 -> 23.8-24.7 tok/s (+41-45%). 61.8K: 25.4-26.9 -> 27.6-34.3. 30.8K: 36.4 -> 39.3-42.4. With the companion PRs #28128/#28129, 129.6K reaches 29.8 tok/s (+75%). The dense path spends ~15 ms per QSA layer per token at 141K; the compact mask removes ~18 MB/token of host-to-device traffic.
- Mechanism: at decode, block-level top-k on indexer scores is mapped to cell indices, and the selected K/V rows plus mask values are gathered with `ggml_get_rows`; attention then runs densely over ~2K cells instead of the whole cache with a mask.
- Applies to us: yes. This is exactly the QSA gather we need, expressed as a graph change rather than a new kernel, so it is portable to Vulkan.
- Take: gather selected K/V rows plus a compact per-cell mask; gate +40% decode at 128K.

### 14. Qwen4-35B-A3B long context: sparse prefill FlashAttention (D151)
- URL: https://github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/docs/LONG_CONTEXT_QWEN4.md
- Type: repo
- Measured: two RX 9070 XT 16 GB, layer split, Qwen4-35B-A3B UD-Q4_K_M, KV f8_e4m3, batch 8192 / ubatch 1024, cold prompt, no speculation. 94.2K: Vulkan prefill 2,617 -> 4,234-4,275 tok/s, decode 80.3 -> 80; ROCm D151 4,533 / 75.3. 189K: 1,345 -> 3,711 prefill, decode 68.4 -> 70.7. Per-ubatch prefill time before: 204 ms at the start, 669 ms at 94K, 1,426 ms at 180K. Indexer cache 960 -> 255 MiB at 98K, 2.6 -> 0.7 GiB at 256K.
- Mechanism: the decode-only sparse FA is extended to prefill batches, one workgroup per (token, KV head), gathering each token's own selected cells; the f8 cache is read directly instead of converted to f16; the indexer cache becomes K-only and q8_0 when the KV cache is f8.
- Applies to us: yes. Closest published hardware/model/backend to our box; 1.62x prefill at 94K and 2.76x at 189K, with decode flat.
- Take: sparse prefill gather + direct f8 read + K-only q8_0 indexer cache; gate 1.5x prefill at 94K and 2.5x at 189K.

### 15. Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference
- URL: https://arxiv.org/abs/2406.10774
- Type: paper
- Measured: RTX 4090 24 GB, 32K context, Llama-7B, 4-bit weights. Up to 7.03x self-attention speedup and 2.23x end-to-end latency reduction versus FlashInfer, with negligible accuracy loss on PG19, passkey and LongBench.
- Mechanism: keeps the min and max key value in each KV page; a query estimates each page's criticality from those bounds and only the top pages are loaded and attended.
- Applies to us: partly. The page metadata is tiny and cheap to maintain, but our own Quest test measured 12.6% error at 4.6% budget, so it is a prefilter, not a sole selector.
- Take: min/max page criticality as a cheap prefilter in front of a better selector.

### 16. SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs
- URL: https://arxiv.org/abs/2410.13276
- Type: paper
- Measured: Llama-3.1-8B-Instruct, 128K sequences, 90% block sparsity: 7.3x kernel speedup and 1.41x average end-to-end prefill speedup; average accuracy 0.41% below dense on long-context tasks. Gate training uses 0.5B tokens, about 40 A100 GPU-hours.
- Mechanism: a learnable gate pools Q and K along the sequence, predicts which blocks matter, and feeds a block-sparse FlashAttention kernel.
- Applies to us: no/partly. It needs gate training, and our GGUF path has no training loop. A small gate trained offline on a 128K dump is the only version that could apply.
- Take: nothing directly; the block-gate is only worth it if we train a selector.

### 17. RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval
- URL: https://arxiv.org/abs/2409.10516
- Type: paper
- Measured: one RTX 4090 24 GB and an i9-10900X, Llama-3-8B-262K, Yi-6B-200K, Yi-9B-200K. Serves 128K tokens on a single 4090 at 0.188 s/token, accessing only 1-3% of the KV data, with near-full-attention accuracy; top-1000 critical tokens recover ~89% of attention scores on average.
- Mechanism: builds an ANNS index over KV vectors in CPU memory and retrieves the most relevant keys per query, correcting for the query/key distribution shift that breaks off-the-shelf indexes.
- Applies to us: partly. A CPU ANNS query per token at 500K may cost more than the bytes it saves, but it is a viable cold tier behind a GPU-resident hot set.
- Take: CPU-side ANNS for cold KV, not for the hot decode path.

### 18. Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention
- URL: https://arxiv.org/abs/2502.11089
- Type: paper
- Measured: 27B-parameter backbone, 260B training tokens, A100. Decode memory access per attention op falls from 65,536 equivalent tokens to 5,632 at 64K, an expected 11.6x speedup; 9.1x at 32K, 6.4x at 16K, 4x at 8K. Quality matches or exceeds full attention on general, long-context and reasoning benchmarks.
- Mechanism: a dynamic hierarchy of compressed coarse tokens, selected fine-grained blocks and a sliding window, with a kernel designed to balance arithmetic intensity and avoid redundant KV transfers.
- Applies to us: no. It requires pretraining with the sparse pattern. QSA is the inference-time analogue already in our model.
- Take: the coarse-compression plus fine-selection hierarchy as a design template, not a port.

### 19. TidalDecode: Fast and Accurate LLM Decoding with Position Persistent Sparse Attention
- URL: https://arxiv.org/abs/2410.05076
- Type: paper
- Measured: one A100 80 GB, Llama-2-7B, 10K/32K/100K contexts. Up to 2.1x lower end-to-end latency than full attention and 1.2x lower than the best sparse baseline, with better LongBench/NIAH accuracy than Quest at small budgets.
- Mechanism: a few full-attention "selection" layers choose the important token positions; the remaining layers reuse the same position set instead of re-selecting, which removes most selection overhead.
- Applies to us: partly. Our 10 QSA layers could share one selection across adjacent layers, but only if the selected sets are stable across layers.
- Take: share one selection across adjacent QSA layers; gate Jaccard >= 0.8 first.

### 20. MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention
- URL: https://arxiv.org/abs/2407.02490
- Type: paper
- Measured: single A100, 8B model. Prefill speedups 1.8x at 100K, 4.1x at 300K, 6.8x at 500K and 10x at 1M; 1M prefill drops from 30 minutes to 3 minutes (22 s on 8x A100). Attention weights are up to 96.8% sparse at 128K.
- Mechanism: classifies each head offline into an A-shape, vertical-slash or block-sparse pattern, builds sparse indices dynamically at inference, and runs pattern-specific GPU kernels.
- Applies to us: partly. It is prefill-only, but our 500K prefill is 51.8 tok/s and a 6.8x cut at 500K would change the product; per-head pattern classification is offline work.
- Take: per-head pattern classification plus dynamic sparse prefill; gate 2x prefill at 250K.

---

## Bucket 3 - KV compression and paging

### 21. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache
- URL: https://arxiv.org/abs/2402.02750
- Type: paper
- Measured: single A100 80 GB, Llama-2-7B, 2-bit KV. 2.6x lower peak memory, up to 4x larger batch, 2.35-3.47x higher throughput than FP16. Quality: GSM8K drops by about 2% across models; LongBench average 42.43 vs 43.54.
- Mechanism: keys are quantized per channel, values per token, with a 128-token FP16 residual window so recent tokens stay exact.
- Applies to us: yes. A 500K KV of 5.1 GB would fall to ~1.3 GB at 2-bit, which is the difference between fitting and not. Our own per-channel arm was worse than per-block, so the residual window is the part to keep.
- Take: per-channel K + per-token V + 128-token FP16 residual; gate <=4.4% error at 2-bit.

### 22. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization
- URL: https://arxiv.org/abs/2401.18079
- Type: paper
- Measured: LLaMA-7B on A100-80GB. 3-bit KV gives <0.1 perplexity degradation on WikiText-2 and C4, 4.8x compression; 1M context on one A100, 10M on an 8-GPU system; custom kernels up to ~1.7x faster than FP16 matrix-vector.
- Mechanism: per-channel key quantization before RoPE, per-token value quantization, 1% outlier isolation, and per-layer sensitivity-weighted non-uniform datatypes, with the first token kept in FP16.
- Applies to us: partly. Pre-RoPE key quantization requires a kernel change; 3-bit is the safe point, and the outlier/first-token protections are portable.
- Take: pre-RoPE per-channel K plus 1% outliers; do not go below 3-bit without a quality gate.

### 23. The State of FP8 KV-Cache and Attention Quantization in vLLM
- URL: https://blog.vllm.ai/blog/2026-04-22-fp8-kvcache
- Type: blog
- Measured: [L] H100. On a 128K needle-in-a-haystack task, FP8 accuracy fell from 91% (BF16) to 13% before the two-level accumulation fix. FP8 ITL slope is 54% of BF16 and FP8 beats BF16 on ITL from about 7K tokens; under 150 requests at concurrency 8, output throughput rose 14.9%.
- Mechanism: `--kv-cache-dtype fp8` stores K/V in e4m3 and runs the QK and score-V matmuls in FP8; the fix adds a second accumulation level so long contractions do not lose precision.
- Applies to us: yes, with a caveat. Our GPU has no FP8 tensor cores, so we would store q8_0 and dequantize on load; the 128K accuracy collapse is the warning.
- Take: two-level/FP32 accumulation in the attention kernel; test q8_0 NIAH at 128K before trusting it.

### 24. llama.cpp KV Cache Quantization, Measured on One A100
- URL: https://sotaaz.com/post/llamacpp-kv-cache-quantization-bench-en
- Type: blog
- Measured: one A100 80 GB, Qwen3-8B Q4_K_M, llama.cpp b10753/b11390. At 32K the cache is 4.50 GiB (f16), 2.39 GiB (q8_0), 1.27 GiB (q4_0). Perplexity vs f16: q8_0 +0.0-0.1%, q4_0 +0.5-1.1%. 64K-depth decode: 79.6 tok/s f16, 44.3 q8_0 (56%), 42.4 q4_0 (53%). Prefill falls only 3-4%.
- Mechanism: llama.cpp's block-quantized KV types; K is much more sensitive than V, and the decode cost is proportional to cache bytes read per token.
- Applies to us: yes. These are the exact `-ctk/-ctv` flags. On Vulkan the quantized-KV kernels may be slower than CUDA, so the ratio must be re-measured.
- Take: q8_0 K+V for capacity, not speed; gate perplexity +<=0.1% and decode >=50% of f16 at 64K.

### 25. SGLang: Efficient Execution of Structured Language Model Programs
- URL: https://arxiv.org/abs/2312.07104
- Type: paper
- Measured: A10G and A100, Llama-7B/70B, Mistral-8x7B, LLaVA. Up to 6.4x higher throughput than existing systems across agent, logical-reasoning, JSON, RAG, multi-turn and multimodal workloads.
- Mechanism: RadixAttention keeps KV prefixes in a radix tree and reuses them across calls with LRU eviction; compressed finite-state machines accelerate structured output.
- Applies to us: yes. Multi-turn agent sessions with a 100K+ shared prefix are exactly where a radix cache removes TTFT; llama.cpp's slot cache is linear, not a radix tree.
- Take: radix-tree prefix matching with LRU, not a single linear slot cache.

### 26. Efficient Memory Management for Large Language Model Serving with PagedAttention
- URL: https://arxiv.org/abs/2309.06180
- Type: paper
- Measured: NVIDIA A100, 13B-parameter model. vLLM improves throughput 2-4x at the same latency versus the state of the art, with near-zero KV fragmentation and flexible sharing within and across requests.
- Mechanism: KV cache is stored in fixed-size blocks with a per-sequence block table, like virtual-memory paging; blocks can be shared copy-on-write.
- Applies to us: yes, but it is already the design of our bank/engine. For llama.cpp it is not available; for our engine the lesson is block sharing, not paging itself.
- Take: nothing new; confirms paged KV plus copy-on-write sharing.

### 27. ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference
- URL: https://arxiv.org/abs/2410.21465
- Type: paper
- Measured: A100, Llama-3.1-8B, Llama-3-8B-1M, GLM-4-9B-1M, Yi-9B-200K, Phi-3-Mini-128K, Qwen2-7B-128K. Up to 6x larger batch and 3.04x higher throughput without accuracy loss on RULER, LongBench and NIAH.
- Mechanism: a low-rank key cache stays on the GPU, the value cache is offloaded to the host, and an accurate sparse selection reconstructs only the minimal KV pairs needed per query on the fly.
- Applies to us: partly. The low-rank K is cheap and fits; host V reads at PCIe ~32 GB/s are the risk, so the sparse selection must keep the miss bytes small.
- Take: low-rank K on GPU plus V offload; gate on PCIe bytes per token, not on batch size.

### 28. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference
- URL: https://arxiv.org/abs/2510.09665
- Type: paper
- Measured: vLLM and SGLang, multi-round QA and document analysis. Up to 15x throughput improvement; 400 Gbps KV loading from CPU versus 88 Gbps for vLLM's native CPU offload; 1.5-1.8x lower mean TTFT and 1.1-1.7x lower ITL versus native PD disaggregation; 1.46x end-to-end delay reduction from overlapping load with compute.
- Mechanism: a KV cache layer outside the engine that moves chunks (not pages) across GPU, CPU, disk and network, with asynchronous prefetch and a connector API.
- Applies to us: partly. The distributed tiers are irrelevant, but chunked pinned-memory transfer and async prefetch are exactly what a 16 GB RAM / 10 GB VRAM box needs.
- Take: chunked asynchronous KV transfer, not the remote storage tier.

### 29. Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving
- URL: https://arxiv.org/abs/2407.00079
- Type: paper
- Measured: Kimi production deployment. Up to 525% throughput increase in simulated long-context overload while meeting SLOs; handles 75% more requests under real workloads.
- Mechanism: separates prefill and decode clusters and uses idle CPU, DRAM and SSD as a disaggregated KV cache, with a KVCache-centric scheduler and early rejection.
- Applies to us: no. Single-box inference has no prefill/decode cluster to disaggregate, and the win comes from cluster scheduling.
- Take: nothing.

### 30. A First Comprehensive Study of TurboQuant: Accuracy and Performance
- URL: https://vllm.ai/blog/2026-05-11-turboquant
- Type: blog
- Measured: [L] Qwen3-30B-A3B-Instruct-2507 on 2xH100 and Llama-3.3-70B on 4xH100. FP8 gives 2x KV capacity with negligible accuracy loss and matches BF16 throughput; TurboQuant variants extend capacity 2.3-3.7x but cost 40-52% throughput. TurboQuant k8v4 gives only 2.4x versus FP8's 2x and is not worth it.
- Mechanism: compares FP8 (quantized storage and quantized attention compute) with 4-bit/3-bit storage-only TurboQuant variants.
- Applies to us: yes. It says the safe point is 8-bit KV, and below that the capacity gain is eaten by kernel cost. On our bandwidth-bound card the trade may differ, but the quality warning holds.
- Take: q8_0 first; q4_0 only when capacity is the binding constraint, never 3-bit by default.

---

## Bucket 4 - Speculative decoding for MoE

### 31. DFlash 2: Keep Drafting Parallel
- URL: https://inco.ai/blog/dflash2
- Type: blog
- Measured: [L] Qwen3.8-27B and Muse Glimmer, block size 16. Mean acceptance length 5.70 for DFlash2 versus 4.44 (DFlash) and 4.48 (DSpark). 2.7-3.4x throughput over autoregressive on Qwen3.8-27B and 3.1-4.6x on Muse Glimmer; +16-25% over DFlash at ~1% added cycle latency, output unchanged.
- Mechanism: a block-diffusion drafter with local dynamic convolutions and a low-rank candidate selector that reranks the unary top-K per position, all in one parallel draft pass.
- Applies to us: partly. The drafter is another multi-GB checkpoint and we have no spare VRAM; but block-parallel drafting is the right shape for MoE because one verify pass amortizes expert reads across the block.
- Take: block-parallel draft plus selector; gate acceptance >=2.5 and drafter VRAM <=1.5 GB.

### 32. DFlash: Block Diffusion for Flash Speculative Decoding
- URL: https://proceedings.mlr.press/v306/chen26bv.html
- Type: paper
- Measured: over 6x lossless acceleration across models and tasks, and up to 2.5x higher speedup than EAGLE-3.
- Mechanism: a lightweight block-diffusion model drafts a whole block in one forward pass, conditioned on context features extracted from the target model, so the draft is both parallel and target-aligned.
- Applies to us: partly. Same VRAM problem as DFlash2; the transferable idea is conditioning the drafter on target hidden states rather than a separate tokenizer/model.
- Take: condition the drafter on target hidden states; one forward pass per block.

### 33. DeepSeek-V3 Technical Report (MTP)
- URL: https://arxiv.org/abs/2412.19437
- Type: paper
- Measured: 671B total / 37B active parameters. The second-token prediction acceptance rate is 85-90% across topics, giving 1.8x tokens per second.
- Mechanism: one MTP layer predicts the next two tokens; the main model verifies them with speculative decoding, so the extra head is trained jointly with the target.
- Applies to us: yes. Qwen4 ships a 2B MTP head; the catch is that each verified token may touch a different expert set, so the gain depends on cache hit rate.
- Take: MTP with 1-2 drafts, not 3+; gate end-to-end >=1.3x at 128K.

### 34. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test
- URL: https://arxiv.org/abs/2503.01840
- Type: paper
- Measured: up to 6.5x speedup, about 1.4x over EAGLE-2; 1.38x throughput at batch 64 in SGLang. Evaluated on Llama-3.1-8B and 70B, chat and reasoning models.
- Mechanism: abandons feature prediction for direct token prediction and fuses multi-layer target features, with a training-time test that simulates multi-step drafting.
- Applies to us: no. It needs a trained draft model and extra VRAM, and the MoE evidence is negative.
- Take: nothing for our MoE path.

### 35. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads
- URL: https://arxiv.org/abs/2401.10774
- Type: paper
- Measured: Vicuna-7B/13B/33B and Zephyr-7B on A100. Medusa-1 over 2.2x with the backbone frozen; Medusa-2 2.3-2.8x; extraction tasks up to 3.62x.
- Mechanism: extra decoding heads predict several future tokens, and tree attention verifies multiple candidate continuations in one target pass.
- Applies to us: partly. The heads are small, but they need training, and MoE verification still pays the expert-union cost.
- Take: tree-attention verification only; the heads are not trained for Qwen4.

### 36. Bantam: Qwen4-35B-A3B on a 6 GB GTX 1660 SUPER
- URL: https://github.com/mohamed-rabee3/bantam
- Type: repo
- Measured: GTX 1660 SUPER 6 GB, PCIe 3.0 x16, 16 GB RAM, 6 CPU threads. Qwen4-35B-A3B UD-IQ2_XXS: 40 tok/s decode, 445-500 tok/s prefill, 256K usable context, MMLU-Pro 77.1% (BF16 78.9%). 512K: 125 tok/s prefill, 59 min for 444K tokens, 16.2 tok/s decode. A 2 GB LRU expert cache gives 87% hit and is ~15% faster than layer offload. MTP speculative decoding is 20-30% slower because draft and verification touch uncached experts; n-gram speculation is within +-2%.
- Mechanism: six patches to llama.cpp 7a7142b: `01-ot-host-buffer-types` (pinned `=CUDA_Host` placement), `02-fit-params-server-outputs` (accurate compute-buffer reservation), `03-moe-cache-prefetch` (router look-ahead into the upstream LRU cache), `04-qsa-gather-attention` (gather K/V rows), `05-nkvo-keep-recurrent-on-gpu`, plus `00-router-dump-tool` for research; a launcher sizes the layout to the host.
- Applies to us: yes. Closest hardware in the survey: 6 GB, no tensor cores, 336 GB/s (we have 320 GB/s), same 16 GB RAM.
- Take: the patch list and the MTP negative; at 16 GB RAM, 256K is the usable ceiling.

### 37. Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length
- URL: https://arxiv.org/abs/2610.34440
- Type: paper
- Measured: Apple M4 Max (546 GB/s) and RTX 4070 Ti SUPER (672 GB/s), llama.cpp Metal and CUDA, Qwen3-30B-A3B Q4_K_M drafted by Qwen3-0.6B Q8_0. Over 37 held-out prompts, plain decoding was fastest on 33; median speedup 0.877 at k=1 and 0.517 at k=8. The per-slot expert kernel had higher effective bandwidth than the deduplicating kernel on every engine/model measured.
- Mechanism: models a speculative step as bytes over effective bandwidth plus fixed time. Deduplication saves bytes but lowers achieved bandwidth, so it only wins when the unique-expert byte share `u(n)` is below the bandwidth ratio `r(n)`.
- Applies to us: yes. This is the quantitative prior against speculation on an offloaded MoE; llama.cpp's expert path is per-slot, so each extra draft token adds expert bytes.
- Take: measure `u(n)` and `r(n)` before enabling speculation; disable when `u(n) > r(n)`.

### 38. Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models
- URL: https://arxiv.org/abs/2610.38981
- Type: paper
- Measured: 10 sparse MoE models, 30B-1T, 8-512 experts, vLLM v1 on H100, K=3. Adjacent verification positions share 20-45% of activated experts versus 4-12% under an independence baseline; temporal overlap cuts unique experts by 21-34%. On Qwen3-30B FP8, MoE kernels reach 45-49% of peak HBM bandwidth versus 22-25% for attention, so MoE is 33% of forward time despite 67% of weights. SD is most efficient at batch 1 for many fine-grained models.
- Mechanism: temporal routing overlap and L2 reuse make verification cheaper than the activated-expert-bytes model predicts, especially for fine-grained experts that fit in L2.
- Applies to us: yes, as the counter-case. It says speculation can win when experts are resident; with CPU offload the union still crosses PCIe, which is Bantam's negative.
- Take: measure expert overlap across draft tokens; if >30%, verification is cheaper than the byte model says.

### 39. Qwen4-35B-A3B on RX 9070 XT 16 GB: MoE Offload and Speed
- URL: https://oinf.org/notes/running-qwen4-35b-a3b-on-rx-9070-xt
- Type: blog
- Measured: RX 9070 XT 16 GB, 32 GB RAM, ROCm 7.1.1, Qwen4 UD-Q4_K_XL, 9 GB expert cache, 64K context. No MTP: 40.1 / 38.8 / 42.0 tok/s (code / prose / math). MTP-1: 50.5 / 41.8 / 51.8. MTP-2: 52.3 / 40.8 / 54.1. MTP-3: 45.2 / 32.9 / 50.1. DFlash2 3 drafts: 48.6 / 25.6 / 60.3; 5 drafts: 50.1 / 25.1 / 57.3. 128K context: 93 s prefill at 1,357 tok/s, then 31.2 tok/s decode. 512K q8_0: 498 tok/s prefill, 31-41 tok/s decode.
- Mechanism: all experts in RAM plus a 9 GB GPU cache; MTP/DFlash2 draft and verify over that cache, so rejected drafts still read uncached experts.
- Applies to us: yes. Nearly our box (16 GB AMD GPU, same model family), though it has 32 GB RAM where we have 16 GB.
- Take: cap drafts at 2; DFlash2 only pays on math; at 16 GB RAM, target 250K rather than 512K.

### 40. AMD Ryzen 7840U baseline: speculative decoding on MoE
- URL: https://github.com/cyberpuffin-digital/amd-ryzen-inference-testing/blob/main/analysis/2026-10-31-fw13-7840u-baseline.md
- Type: repo
- Measured: Radeon 780M iGPU, 8 threads, llama.cpp upstream. Qwen3-30B-A3B-2507 with a Qwen3-0.6B draft: 35.0 -> 26.3 tok/s (0.75x). gpt-oss-20b with its EAGLE3 head: 28.6 -> 22.0 tok/s (0.77x). Dense targets gain: Qwen3-8B 16.6 -> 30.4 (1.83x), Gemma 4 E4B 23.6 -> 58.4 (2.47x). Gemma 4 26B-A4B with MTP: 25.2 -> 40.6 (1.61x).
- Mechanism: checking several drafted tokens at once activates more experts than generating one, which erodes the reason the MoE is fast on this hardware; the draft's own cost also matters more than its accuracy.
- Applies to us: yes. Same failure mode on a small AMD GPU with CPU-assisted MoE; the dense/MoE split is the cleanest evidence that the target architecture, not speculation, decides the sign.
- Take: negative prior for speculation on offloaded MoE; only retest after cache hit >90%.

---

## Bucket 5 - llama.cpp internals

### 41. llama.cpp PR #11397 - add option to override model tensor buffers (`-ot`)
- URL: https://github.com/ggml-org/llama.cpp/pull/11397
- Type: repo
- Measured: none (flag introduction). The PR demonstrates `-ngl 99 -ot exps=CPU` and a regex form `-ot "[2-9][0-9]\.ffn_.*_exps\.=CPU"`.
- Mechanism: `--override-tensor pattern=buffer` reallocates any tensor whose name matches a C++ regex into a chosen buffer type (CPU, CUDA0, ...); comma-separated rules apply in order.
- Applies to us: yes. It is the general mechanism behind every expert-placement trick, including keeping the Qwen4 PLE table on CPU while the experts are placed separately.
- Take: `-ot` for exceptions (PLE, indexer, specific layers); `--n-cpu-moe` only for the uniform sweep.

### 42. llama.cpp PR #15077 - add `--n-cpu-moe`
- URL: https://github.com/ggml-org/llama.cpp/pull/15077
- Type: repo
- Measured: none (flag introduction).
- Mechanism: `--cpu-moe` keeps all routed-expert tensors on the CPU; `--n-cpu-moe N` keeps the experts of the first N layers on the CPU. Both are implemented as tensor overrides, and earlier `-ot` rules take priority.
- Applies to us: yes. It removes the hand-written regex from the placement sweep and makes the all-CPU endpoint one flag.
- Take: use `--n-cpu-moe` for the sweep and `-ot` for the exceptions.

### 43. llama.cpp docs: MoE cache
- URL: https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md
- Type: docs
- Measured: none in the doc; it defines `--moe-cache-mib N` (default 0, split across GPUs) and `--moe-cache-cpu-share F` (default 0), and ships `scripts/moe-cache-tune.py`, which starts the server six times at two sizes and three shares and fits upload/CPU speeds.
- Mechanism: hits run on the device; with a CPU share F, the CPU computes F of the misses from host experts while the device computes hits and uploads the rest. Host experts are pinned by `-lm none`, `-lm mlock` or `-lm dio`, unless mmap is used.
- Applies to us: yes. The CPU-share path is the Fiddler idea in one flag, and the tuner is the correct way to size the cache on our box.
- Take: run `moe-cache-tune.py` with `-lm none`; test share 0, 0.5 and 0.95.

### 44. llama.cpp PR #5049 - run all KQV ops on the CPU with no KV offload (`-nkvo`)
- URL: https://github.com/ggml-org/llama.cpp/pull/5049
- Type: repo
- Measured: none in the PR text; it states that large contexts should improve because far less data crosses PCIe, while small-context prompt/batch performance may get worse.
- Mechanism: with `--no-kv-offload`, the KV cache stays in host memory and all KQV operations run on the CPU, so attention does not shuttle KV slices to the GPU every layer.
- Applies to us: partly. It frees VRAM for experts at long context, but CPU attention on 6 cores is slow; Vulkan support must be verified before relying on it.
- Take: test `-nkvo` only above 250K; gate decode >=0.7x of the GPU-KV arm.

### 45. llama.cpp docs: multi-GPU (`-fa`)
- URL: https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md
- Type: docs
- Measured: none (behavioral documentation). `-fa` takes `on|off|auto`, defaults to `auto`; it is required when using tensor split and/or a quantized V cache, and `-fa off` with a quantized V cache is a hard error.
- Mechanism: FlashAttention runs attention in tiles and avoids materializing the full score matrix; the backend selects a supported kernel or errors out.
- Applies to us: yes. Qwen4's QSA path and any q8_0 V cache require FA; it is a precondition, not a tuning knob.
- Take: always `-fa on`; check the startup log for the selected FA kernel.

### 46. Don't e-waste that GTX 1660 SUPER: measured fixes for local AI
- URL: https://gist.github.com/Cavemanmining/b1ccb2d1d0e3b414eaab595346566731
- Type: blog
- Measured: GTX 1660 SUPER 6 GB, 336 GB/s, no tensor cores, llama.cpp b12900. `-DCMAKE_CUDA_ARCHITECTURES=72 -DGGML_CUDA_FORCE_MMQ=ON` versus a stock arch-75 build: Qwen3 8B Q4_K_M prompt 139 -> 441 tok/s (3.2x); Mistral 7B Q4_0 144 -> 746 tok/s (5.2x); 32 parallel streams 130.5 -> 449.9 tok/s; generation +10-11% at 3K context. 8B Q4_K_M all-on-GPU: 46.5 tok/s decode, 372 tok/s prompt. With `-fa off`, the 8B OOMs at 3,000 tokens.
- Mechanism: MMQ uses the card's integer dot units instead of FP16 cuBLAS, which is much faster on cards with no tensor cores; FA keeps the KV/compute footprint small enough to fit.
- Applies to us: yes. RDNA2 also has no matrix cores, so the analogue is Vulkan's integer-dot quantized matmul path; the FA lesson is identical.
- Take: prefer the backend's integer-dot kernels for quantized matmul, and keep FA on.

### 47. Performance of llama.cpp with Vulkan (discussion #10879)
- URL: https://github.com/ggml-org/llama.cpp/discussions/10879
- Type: issue
- Measured: AMD Radeon RX 6700 XT 12 GB (RDNA2, gfx1031, Navi 22), Llama-2-7B Q4_0, Vulkan: 1,247.24 +- 0.45 tok/s pp512 and 84.21 +- 0.01 tok/s tg128 with FA off; 1,304.95 / 88.43 with FA on (both in the same detailed post at b1b770d). A separate scoreboard row reports 1,051.20 / 83.88 at 6d75883.
- Mechanism: community Vulkan scoreboard; the same model and quant across GPUs and commits.
- Applies to us: yes, but scale it. Our RX 6700 has 10 GB and 320 GB/s versus the XT's 12 GB and 432 GB/s, so ~74% of the bandwidth-bound decode is the expected ceiling, roughly 62 tok/s on 7B Q4_0.
- Take: use 84 tok/s (XT) as the sanity check; if our 7B Q4_0 lands near 60-65, the backend is healthy.

### 48. llama.cpp issue #26702 - ROCm gfx1031 build report (ROCm vs Vulkan on RX 6700 XT)
- URL: https://github.com/ggml-org/llama.cpp/issues/26702
- Type: issue
- Measured: RX 6700 XT (gfx1031, RDNA2), i5-11400F, 16 GB DDR4, Ubuntu 26.04, llama.cpp 0a50d9909, Gemma-4-12B IQ4_NL (6.24 GiB), q8_0 KV, FA on. ROCm: 653.9 tok/s pp8192, 34.60 tok/s tg512. Vulkan: 354.4 pp8192, 40.92 tg512. ROCm +84.5% prefill, -15.4% decode; net wall-clock +23% for an 8K-prefill + 512-decode cycle; crossover near 1,760 prompt tokens. ROCm needs `HSA_OVERRIDE_GFX_VERSION=10.3.0` and a flash-attention assert patch.
- Mechanism: HIP has a faster prefill path on gfx1031 but a slower decode path; Vulkan wins below ~1.8K prompt tokens and loses above.
- Applies to us: yes. Same GPU architecture and same 16 GB RAM; our card is the 10 GB/320 GB/s variant, so absolute numbers will be lower, but the crossover shape should hold.
- Take: build a HIP path for prefill-heavy 250K work; gate net wall-clock >=1.15x at 128K.

### 49. AMD RX 6700 XT local LLM performance: Qwen3.6 35B-A3B at 100K
- URL: https://llamaperf.com/gpu/rx-6700-xt
- Type: blog
- Measured: RX 6700 XT 12 GB, llama.cpp Vulkan on Windows 11, Qwen3.6-35B-A3B Tiel-Coder Q4_K_XL, 100,000 context, q8_0 KV, FA on, 28 MoE layers on CPU, 6 threads, MTP draft-n-max 3: 30.0 tok/s generation. The same page reports Gemma 4 12B IQ4_NL: ROCm 653.9 prefill / 34.60 decode vs Vulkan 354.4 / 40.92.
- Mechanism: Vulkan decode plus CPU expert offload, with MTP; the 6-thread setting beat 4, 8 and 12.
- Applies to us: yes. It is a direct existence proof that a 35B-A3B at 100K runs at 30 tok/s on our GPU class, though the 12 GB card and likely 32 GB RAM are more generous than our 10 GB / 16 GB.
- Take: target >=30 tok/s at 100K with 6 threads; treat 40 tok/s as the next gate.

### 50. llama.cpp issue #5323 - Vulkan backend performance is relatively slower at certain quants
- URL: https://github.com/ggml-org/llama.cpp/issues/5323
- Type: issue
- Measured: RX 6700 XT, Ryzen 5700X, Mistral-7B-Instruct-v0.2 fully offloaded, ROCm 6.0 vs Vulkan, build 3c0d25c4. Q4_0: pp 1,023.16 vs 309.84 (0.30x), tg 59.07 vs 23.22 (0.39x). Q4_K_S: pp 839.04 vs 357.55 (0.43x), tg 49.43 vs 50.41 (1.02x). Q8_0: pp 1,029.19 vs 307.54 (0.30x), tg 37.19 vs 22.85 (0.61x). IQ2_XXS/IQ2_XS/IQ3_XXS crash on Vulkan.
- Mechanism: Vulkan's kernels for the older/simpler quant formats lag ROCm's, while the K-quants reach decode parity; some IQ formats were unimplemented.
- Applies to us: yes. On Vulkan, pick K-quants (Q4_K/Q5_K) rather than Q4_0/Q8_0, and avoid IQ2/IQ3 unless the build is known good.
- Take: Q4_K/Q5_K on Vulkan; re-test any IQ quant before committing to it.

---

## Top 10 to port

Ordered by expected milliseconds on our box, not by paper prestige. Each gate is a stop/go for the next experiment.

| # | Port | Source | Gate before the next step |
|---|---|---|---|
| 1 | QSA gather: selected K/V rows plus compact per-cell mask, decode and prefill | 13, 14 | Decode at 128K >=1.4x the dense-mask arm; retrieval output md5-identical at 128K; prefill >=1.5x at 94K and >=2.5x at 189K. |
| 2 | `--moe-cache-mib` with hit-rate sizing and `-lm none` pinned host experts | 6, 8, 43 | Hit >=90% at 128K and decode >=1.3x the static `-ncmoe` arm; otherwise keep static placement. |
| 3 | `--moe-cache-cpu-share` (Fiddler-style CPU misses) | 3, 43 | At the same hit rate, CPU share beats upload by >=10% on our i7-8700; if not, share 0. |
| 4 | Full `--n-cpu-moe` / `-ot` placement sweep, including all-CPU experts | 10, 36, 42 | Best point >=30 tok/s at 100K and >=1 GB VRAM headroom; record the curve, not one point. |
| 5 | q8_0 K+V KV cache for long context | 23, 24 | Perplexity +<=0.1% vs f16; decode >=50% of f16 at 64K; 128K NIAH >=90%. |
| 6 | Bantam patch set: pinned `=CUDA_Host`, fit-params, router prefetch, QSA gather, `-nkvo` with recurrent/indexer state on GPU | 36 | 250K fits with >=1 GB free VRAM and >=25 tok/s decode; 512K only if 16 GB RAM allows. |
| 7 | MTP at 1-2 drafts only, never 3+ | 33, 36, 39 | Acceptance >=2.5 tokens/pass and end-to-end >=1.3x over no-draft at 128K; otherwise MTP off. |
| 8 | HIP/ROCm path for prefill-heavy long context | 48 | Net wall-clock >=1.15x at 128K versus Vulkan, including the gfx1031 override and FA patch; decode may lose 15%. |
| 9 | Radix-tree prefix cache for multi-turn agent sessions | 25 | Warm TTFT <=2 s at 100K with a reused prefix; no drop in 10Q QA. |
| 10 | Compressed QSA index cache: one key per 4 tokens, K-only q8_0 | 12, 14 | <=16 MB per QSA layer at 250K and no retrieval or QA loss; measure the indexer bytes before building the kernel. |

Two explicit non-ports for now: 4-bit or 3-bit KV (30: capacity gain is eaten by kernel cost and the 128K accuracy risk) and medusa/EAGLE-style trained drafters (34, 35: training cost and VRAM, with the MoE negative results in 36, 37, 40). Revisit both only after the q8_0 and MTP-2 gates are measured.

