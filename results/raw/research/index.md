# Research corpus (200 records)

Generated 2026-12-03 04:27; queries: 12 arXiv/S2, 4 HF, 5 GitHub.

1. **[arxiv]** [ExpertFlow: Efficient Mixture-of-Experts Inference via Predictive Expert Caching and Token Scheduling](http://arxiv.org/abs/2410.17954v2) (score 21, 2024)
   Sparse Mixture-of-Experts (MoE) models can outperform dense large language models at similar computation by activating only a small set of experts per token. However, stacking many expert modules introduces substantial parameter memory, which makes MoE models difficult to deploy in memory-constraine

2. **[github]** [tonbistudio/turboquant-pytorch](https://github.com/tonbistudio/turboquant-pytorch) (score 15, )
   From-scratch PyTorch implementation of Google's TurboQuant (ICLR 2026) for LLM KV cache compression. 5x compression at 3-bit with 99.5% attention fidelity.

3. **[github]** [quantumaikr/quant.cpp](https://github.com/quantumaikr/quant.cpp) (score 15, )
   LLM inference with 7x longer context. Pure C, zero dependencies. Lossless KV cache compression + single-header library.

4. **[github]** [WeianMao/triattention](https://github.com/WeianMao/triattention) (score 14, )
   TriAttention — Efficient long reasoning with trigonometric KV cache compression. Enables OpenClaw local deployment on memory-constrained GPUs.

5. **[github]** [SharpAI/SwiftLM](https://github.com/SharpAI/SwiftLM) (score 14, )
   ⚡ Native MLX Swift LLM inference server for Apple Silicon. OpenAI-compatible API, SSD streaming for 100B+ MoE models, TurboQuant KV cache compression, MACOS + iOS iPhone app.

6. **[github]** [SqueezeAILab/KVQuant](https://github.com/SqueezeAILab/KVQuant) (score 14, )
   [NeurIPS 2024] KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization

7. **[github]** [e1n00r/tinyserve](https://github.com/e1n00r/tinyserve) (score 14, )
   30 tok/s for 20B MoE on 8 GB VRAM. Flat throughput to 32K context. Native MXFP4 + GGUF Q4_K/Q5_K/Q6_K via ggml CUDA kernels — zero dequant. Expert offloading for models that don't fit in GPU memory.

8. **[github]** [AlexChen31337/qwen35-moe-offload](https://github.com/AlexChen31337/qwen35-moe-offload) (score 14, )
   Qwen3.5-35B-A3B on RTX 3070 8GB: Apple flash offloading (arXiv:2312.11514) + Google TurboQuant KV compression (arXiv:2504.19874). 10.2 tok/s via autonomous Opus 4.6 autoresearch.

9. **[github]** [HugoZHL/PQCache](https://github.com/HugoZHL/PQCache) (score 14, )
   [SIGMOD 2025] PQCache: Product Quantization-based KVCache for Long Context LLM Inference

10. **[github]** [PacifAIst/Quansloth](https://github.com/PacifAIst/Quansloth) (score 13, )
   Based on the implementation of Google's TurboQuant (ICLR 2026) — Quansloth brings elite KV cache compression to local LLM inference.  Quansloth is a fully private, air-gapped AI server that runs massive context models natively on consumer hardware with ease

11. **[github]** [NVlabs/RocketKV](https://github.com/NVlabs/RocketKV) (score 13, )
   [ICML 2025] RocketKV: Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression

12. **[arxiv]** [Exploiting Sparsity for Long Context Inference: Million Token Contexts on Commodity GPUs](http://arxiv.org/abs/2502.06766v2) (score 12, 2025)
   There is growing demand for performing inference with hundreds of thousands of input tokens on trained transformer models. Inference at this extreme scale demands significant computational resources, hindering the application of transformers at long contexts on commodity (i.e not data center scale) 

13. **[hf]** [EntityDeletr/Nemotron-Cascade2-30B-A3B-Eagle3-Long-Context-GGUF](https://huggingface.co/EntityDeletr/Nemotron-Cascade2-30B-A3B-Eagle3-Long-Context-GGUF) (score 12, )
   specforge safetensors gguf llama eagle3 speculative-decoding draft-model sliding-window-attention long-context nemotron mamba hybrid-state-space text-generation en arxiv:2503.01840 base_model:chankhavu/Nemotron-Cascade2-30B-A3B-Eagle3-Long-Context base_model:quantized:chankhavu/Nemotron-Cascade2-30B

14. **[github]** [AmesianX/TurboQuant](https://github.com/AmesianX/TurboQuant) (score 12, )
   TurboQuant KV Cache Compression for llama.cpp — 5.2x memory reduction with near-lossless quality |   Implementation of Google DeepMind's TurboQuant (ICLR 2026)

15. **[github]** [sybil-solutions/inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) (score 12, )
   Agent skill for hill-climbing local LLM serving speed (decode, speculative decoding, prefill, KV, startup, TTFT) on any hardware and quantization

16. **[github]** [pdscomp/llama-docker](https://github.com/pdscomp/llama-docker) (score 12, )
   🦙 Docker template for running llama.cpp llama-server in router mode with NVIDIA CUDA and AMD Vulkan GPU acceleration. Features TurboQuant KV cache optimization, long context support (up to 256K tokens), and optimized configurations for 24GB+ VRAM cards.

17. **[github]** [wwwwwf/specter_asplos](https://github.com/wwwwwf/specter_asplos) (score 11, )
   Specter AE release: speculative decoding with expert offloading for MoE inference.

18. **[github]** [microsoft/MInference](https://github.com/microsoft/MInference) (score 11, )
   [NeurIPS'24 Spotlight, ICLR'25, ICML'25] To speed up Long-context LLMs' inference, approximate and dynamic sparse calculate the attention, which reduces inference latency by up to 10x for pre-filling on an A100 while maintaining accuracy.

19. **[github]** [xiongsiheng/DHSA](https://github.com/xiongsiheng/DHSA) (score 11, )
   [ICML 26 Spotlight, NeurIPS 25 @ ER] Long-Context Modeling with Dynamic Hierarchical Sparse Attention for Memory-Constrained LLM Inference

20. **[arxiv]** [WANSpec: Leveraging Global Compute Capacity for LLM Inference](http://arxiv.org/abs/2602.18931v1) (score 10, 2026)
   Data centers capable of running large language models (LLMs) are spread across the globe. Some have high end GPUs for running the most advanced models (100B+ parameters), and others are only suitable for smaller models (1B parameters). The most capable GPUs are under high demand thanks to the rapidl

21. **[hf]** [chankhavu/Nemotron-Cascade2-30B-A3B-Eagle3-Long-Context](https://huggingface.co/chankhavu/Nemotron-Cascade2-30B-A3B-Eagle3-Long-Context) (score 10, )
   specforge safetensors llama eagle3 speculative-decoding draft-model sliding-window-attention long-context nemotron mamba hybrid-state-space text-generation en arxiv:2503.01840 base_model:nvidia/Nemotron-Cascade-2-30B-A3B base_model:finetune:nvidia/Nemotron-Cascade-2-30B-A3B license:apache-2.0 region

22. **[hf]** [inference-optimization/TinyQwen3-KV-Cache-Only](https://huggingface.co/inference-optimization/TinyQwen3-KV-Cache-Only) (score 10, )
   transformers safetensors qwen3 text-generation compressed-tensors kv-cache quantization conversational base_model:nm-testing/tinysmokeqwen3 base_model:quantized:nm-testing/tinysmokeqwen3 text-generation-inference endpoints_compatible region:us

23. **[hf]** [soundsgoodai/GLM-4.5-Air-NVFP4-KV-cache-FP8](https://huggingface.co/soundsgoodai/GLM-4.5-Air-NVFP4-KV-cache-FP8) (score 10, )
   safetensors glm4_moe text-generation conversational base_model:zai-org/GLM-4.5-Air base_model:quantized:zai-org/GLM-4.5-Air license:apache-2.0 8-bit modelopt region:us

24. **[hf]** [soundsgoodai/GLM-4.7-NVFP4-KV-cache-FP8](https://huggingface.co/soundsgoodai/GLM-4.7-NVFP4-KV-cache-FP8) (score 10, )
   safetensors glm4_moe text-generation conversational base_model:zai-org/GLM-4.7 base_model:quantized:zai-org/GLM-4.7 license:apache-2.0 8-bit modelopt region:us

25. **[hf]** [soundsgoodai/GLM-4.5-Air-NVFP4-KV-cache-NVFP4](https://huggingface.co/soundsgoodai/GLM-4.5-Air-NVFP4-KV-cache-NVFP4) (score 10, )
   safetensors glm4_moe text-generation conversational base_model:zai-org/GLM-4.5-Air base_model:quantized:zai-org/GLM-4.5-Air license:apache-2.0 8-bit modelopt region:us

26. **[hf]** [drowzeys/keys-Qwen3.8-27B-NVFP4-DFlash2-Ablit-Cybersecurity-Unlock-1M-Context-YARN-Single-DGXSpark](https://huggingface.co/drowzeys/keys-Qwen3.8-27B-NVFP4-DFlash2-Ablit-Cybersecurity-Unlock-1M-Context-YARN-Single-DGXSpark) (score 10, )
   vllm qwen38 qwen3_5 nvfp4 dflash2 speculative-decoding abliterated uncensored cybersecurity yarn long-context dgx-spark gb10 aeon-7 community-compile text-generation en arxiv:2309.00071 arxiv:2406.11717 base_model:Qwen/Qwen3.8-27B base_model:quantized:Qwen/Qwen3.8-27B license:apache-2.0 region:us

27. **[github]** [scrya-com/rotorquant](https://github.com/scrya-com/rotorquant) (score 10, )
   KV cache compression via block-diagonal rotation. Beats TurboQuant: better PPL (6.91 vs 7.07), 28% faster decode, 5.3x faster prefill, 44x fewer params. Drop-in llama.cpp integration.

28. **[github]** [Dynamis-Labs/spectralquant](https://github.com/Dynamis-Labs/spectralquant) (score 10, )
   SpectralQuant: Calibrated Eigenbasis Rotation and Water-Filled Bit Allocation for KV-Cache Compression

29. **[github]** [arozanov/turboquant-mlx](https://github.com/arozanov/turboquant-mlx) (score 10, )
   TurboQuant KV cache compression for MLX with fused Metal kernels. 4.6x compression at 98% FP16 speed.

30. **[github]** [manjunathshiva/turboquant-mlx](https://github.com/manjunathshiva/turboquant-mlx) (score 10, )
   Extreme weight + KV cache compression for LLMs on Apple Silicon (MLX implementation of Google's TurboQuant)

31. **[github]** [bemlerlabs/qwen3.8-flash-next-dgx-spark-sglang](https://github.com/bemlerlabs/qwen3.8-flash-next-dgx-spark-sglang) (score 10, )
   Production recipe for serving Qwen3.8-Flash-Next (180B Hybrid MoE) on a single 128GB NVIDIA DGX Spark with SGLang, NVMe PLE offloading & MTP speculative decoding.

32. **[github]** [Yozam-87/Pascals-Power](https://github.com/Yozam-87/Pascals-Power) (score 10, )
   A specialized web-based management tool and launcher for llama.cpp, optimized for Mixture-of-Experts (MoE) offloading on mixed-generation NVIDIA GPU setups.

33. **[github]** [ljcleo/moe-lrc](https://github.com/ljcleo/moe-lrc) (score 10, )
   Not All Models Suit Expert Offloading: On Local Routing Consistency of Mixture-of-Expert Models

34. **[github]** [yepapa-nest/eke-hive](https://github.com/yepapa-nest/eke-hive) (score 10, )
   Engine for two MoE models only - DeepSeek-V4.1-Flash (main) and GLM-5.3-Flash - on one 96 GB GPU, experts offloaded to CPU RAM, 262K context. Pieced together from what we had (DDR4, PCIe 4); DDR5 would do better. Sleeps/wakes in seconds to share the GPU. OpenAI/Anthropic API, works behind LiteLLM.

35. **[github]** [Chlience/SpecFit](https://github.com/Chlience/SpecFit) (score 10, )
   SpecFit: expert-aware verification subtree selection for speculative decoding of offloaded MoE models. Experimental code, frozen configurations, and results.

36. **[github]** [JigSawPT/moe-autopilot](https://github.com/JigSawPT/moe-autopilot) (score 10, )
   Adaptive hot/cold MoE expert cache for llama.cpp: keep the hottest experts in VRAM to speed up decode when offloading to RAM on a consumer GPU. Measured +26% (Qwen3-Coder-Next 80B) and +31.6% (gpt-oss-120B) on one RTX 5090.

37. **[github]** [patchy631/time-to-first-token](https://github.com/patchy631/time-to-first-token) (score 10, )
   A 10-week, 30-minutes-a-day roadmap for LLM inference serving and optimization. vLLM, SGLang, quantization, speculative decoding, benchmarking.

38. **[github]** [kvmem/kvmem](https://github.com/kvmem/kvmem) (score 10, )
   KVMem virtualizes KV memory across inference backends to make ultra-long-context local AI accessible on limited hardware.

39. **[github]** [ByteDance-Seed/ShadowKV](https://github.com/ByteDance-Seed/ShadowKV) (score 10, )
   [ICML 2025 Spotlight] ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference

40. **[github]** [SUSTechBruce/LOOK-M](https://github.com/SUSTechBruce/LOOK-M) (score 10, )
   [EMNLP 2024 Findings🔥] Official implementation of ": LOOK-M: Look-Once Optimization in KV Cache for Efficient Multimodal Long-Context Inference"

41. **[hf]** [BardoAI/Qwen3-Omni-30B-A3B-Instruct-LongContext](https://huggingface.co/BardoAI/Qwen3-Omni-30B-A3B-Instruct-LongContext) (score 9, )
   safetensors qwen3_omni_moe long-context rope dual-chunk-attention weight-space training-free any-to-any en de base_model:Qwen/Qwen3-Omni-30B-A3B-Instruct base_model:finetune:Qwen/Qwen3-Omni-30B-A3B-Instruct license:other region:us

42. **[github]** [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua) (score 9, )
   [EMNLP'23, ACL'24] To speed up LLMs' inference and enhance LLM's perceive of key information, compress the prompt and KV-Cache, which achieves up to 20x compression with minimal performance loss. 

43. **[github]** [opengear-project/GEAR](https://github.com/opengear-project/GEAR) (score 9, )
   GEAR: An Efficient KV Cache Compression Recipefor Near-Lossless Generative Inference of LLM

44. **[github]** [IsaacRe/vllm-kvcompress](https://github.com/IsaacRe/vllm-kvcompress) (score 9, )
   KV cache compression for high-throughput LLM inference

45. **[github]** [Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl) (score 9, )
   Xolotl: run DeepSeek-V4.1-Flash, all 552B, as a local coding agent on one gaming PC (RTX 4090 + 110 GB RAM): ~33 tok/s agent, ~41 fast, 512K context. Plus Inkling-2-Mini (own engine: 512K on 24 GB, vision, MTP drafter), GLM-5.3-Flash, Qwen3.8, LFM3-Omni. MoE experts tiered across VRAM, RAM and NVMe 

46. **[github]** [flashserve/OLED-MoE](https://github.com/flashserve/OLED-MoE) (score 9, )
   Accelerating MoE-Based dLLM Inference via Inter-Iteration Locality-Aware Expert Offloading

47. **[github]** [jklincn/llama.moe](https://github.com/jklincn/llama.moe) (score 9, )
   Optimized inference of MoE models based on llama.cpp, with dynamic expert offloading

48. **[github]** [bradlishman/awesome-inference-engines](https://github.com/bradlishman/awesome-inference-engines) (score 9, )
   Curated LLM inference engines, from specialized local runtimes and MoE offloading to production model serving.

49. **[github]** [NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer) (score 9, )
   A unified library of SOTA model optimization techniques like quantization, distillation, pruning, neural architecture search, speculative decoding, etc. It compresses deep learning models for downstream deployment frameworks like TensorRT-LLM, TensorRT, vLLM, etc. to optimize inference speed.

50. **[github]** [zengxiao-he/tessera](https://github.com/zengxiao-he/tessera) (score 9, )
   From teacher to tiles — a from-scratch LLM distillation & serving engine: custom Triton/CUDA kernels, FSDP distillation, paged-KV continuous batching, speculative decoding, a Rust gateway, a JAX oracle, and interpretability tooling.

51. **[github]** [ByteDance-Seed/FlexPrefill](https://github.com/ByteDance-Seed/FlexPrefill) (score 9, )
   Code for paper: [ICLR2025 Oral] FlexPrefill: A Context-Aware Sparse Attention Mechanism for Efficient Long-Sequence Inference

52. **[github]** [NVlabs/SparDA](https://github.com/NVlabs/SparDA) (score 9, )
   [NeurIPS 2026] Sparse Decoupled Attention for Efficient Long-Context LLM Inference

53. **[github]** [santosardr/riskernel](https://github.com/santosardr/riskernel) (score 9, )
   RIS-Kernel: A Model-Agnostic Architecture for Long-Context LLM Inference via Sparse Attention

54. **[arxiv]** [Accelerating Production LLMs with Combined Token/Embedding Speculators](http://arxiv.org/abs/2404.19124v2) (score 8, 2024)
   This technical report describes the design and training of novel speculative decoding draft models, for accelerating the inference speeds of large language models in a production environment. By conditioning draft predictions on both context vectors and sampled tokens, we can train our speculators t

55. **[hf]** [Mahmoud22/Ouroboros-1MContext-Gemma-270m](https://huggingface.co/Mahmoud22/Ouroboros-1MContext-Gemma-270m) (score 8, )
   transformers safetensors gemma3_text text-generation gemma-3 long-context 1M-tokens egypt-ai merge peft conversational ar en base_model:google/gemma-3-270m-it base_model:finetune:google/gemma-3-270m-it license:gemma text-generation-inference endpoints_compatible region:us

56. **[hf]** [neutroon/Ouroboros-1MContext-Gemma-270m](https://huggingface.co/neutroon/Ouroboros-1MContext-Gemma-270m) (score 8, )
   transformers safetensors gemma3_text text-generation gemma-3 long-context 1M-tokens egypt-ai merge peft conversational ar en base_model:google/gemma-3-270m-it base_model:finetune:google/gemma-3-270m-it license:gemma text-generation-inference endpoints_compatible region:us

57. **[hf]** [loaiabdalslam/Ouroboros-1MContext-Gemma-270m](https://huggingface.co/loaiabdalslam/Ouroboros-1MContext-Gemma-270m) (score 8, )
   transformers safetensors gemma3_text text-generation gemma-3 long-context 1M-tokens egypt-ai merge peft conversational ar en base_model:google/gemma-3-270m-it base_model:finetune:google/gemma-3-270m-it license:gemma text-generation-inference endpoints_compatible region:us

58. **[github]** [Zefan-Cai/KVCache-Factory](https://github.com/Zefan-Cai/KVCache-Factory) (score 8, )
   Unified KV Cache Compression Methods for Auto-Regressive Models

59. **[github]** [NVIDIA/kvpress](https://github.com/NVIDIA/kvpress) (score 8, )
   LLM KV cache compression made easy

60. **[github]** [Zefan-Cai/R-KV](https://github.com/Zefan-Cai/R-KV) (score 8, )
   [Neurips 2025] R-KV: Redundancy-aware KV Cache Compression for Reasoning Models

61. **[github]** [October2001/Awesome-KV-Cache-Compression](https://github.com/October2001/Awesome-KV-Cache-Compression) (score 8, )
   📰 Must-read papers on KV Cache Compression (constantly updating 🤗).

62. **[github]** [zju-jiyicheng/Forcing-KV](https://github.com/zju-jiyicheng/Forcing-KV) (score 8, )
   Implementation for paper "Forcing-KV: Hybrid KV Cache Compression for Efficient Autoregressive Video Diffusion Models".

63. **[github]** [Maverick720/Focus-KV-Head-wise-KV-Cache-Compression-Focus-on-Reasoning-Heads](https://github.com/Maverick720/Focus-KV-Head-wise-KV-Cache-Compression-Focus-on-Reasoning-Heads) (score 8, )
   Code for Focus-KV: Head-wise KV Cache Compression Focus on Reasoning Heads

64. **[github]** [yuuki-net/FreeToken-Kai](https://github.com/yuuki-net/FreeToken-Kai) (score 8, )
   Unofficial FreeToken fork: Flash-Next 125B at 38 tok/s on two RTX 3060s with 2-bit experts, gpt-oss-120b on one; a benchmark tunes your settings. Qwen3.8-Flash-Next, 12 GB, MTP, 250k context, image input, WSL2. Runs on Turing: RTX 2060, RTX 20 series, sm_75.

65. **[github]** [kizuna-intelligence/Command-A-Plus-Lite](https://github.com/kizuna-intelligence/Command-A-Plus-Lite) (score 8, )
   Run the 218B Command-A-Plus MoE on a single 24GB GPU — int2 CPU-offloaded experts + int4 resident weights.

66. **[github]** [Etelis/sluice](https://github.com/Etelis/sluice) (score 8, )
   Routing-aware MoE expert offloading for vLLM — run DeepSeek-V4 and other huge MoEs on GPUs that can't hold all the experts (plugin, no fork).

67. **[github]** [AEON-7/Qwen3.6-27B-AEON-Ultimate-Uncensored-DFlash](https://github.com/AEON-7/Qwen3.6-27B-AEON-Ultimate-Uncensored-DFlash) (score 8, )
   Fully uncensored, capability-enhanced abliteration of Qwen3.6-27B. NVFP4 + z-lab DFlash speculative decoding (n=12) on the unified ghcr.io/aeon-7/aeon-vllm-ultimate:latest container, tuned for long-context draft acceptance on DGX Spark. 6 HF variants (BF16/NVFP4/MTP/MTP-XS), docker-compose, and Quic

68. **[hf]** [jgalamba/manga-ocr-kvcache-tflite](https://huggingface.co/jgalamba/manga-ocr-kvcache-tflite) (score 7, )
   litert tflite vision-encoder-decoder ocr manga japanese kv-cache manga-ocr image-to-text ja base_model:kha-white/manga-ocr-base base_model:quantized:kha-white/manga-ocr-base license:apache-2.0 region:us

69. **[hf]** [KVCache-ai/Kimi-K2-Instruct-GGUF](https://huggingface.co/KVCache-ai/Kimi-K2-Instruct-GGUF) (score 7, )
   transformers gguf base_model:moonshotai/Kimi-K2-Instruct base_model:quantized:moonshotai/Kimi-K2-Instruct license:other endpoints_compatible region:us

70. **[hf]** [nintwentydo/pixtral-12b-FP8-dynamic-FP8-KV-cache](https://huggingface.co/nintwentydo/pixtral-12b-FP8-dynamic-FP8-KV-cache) (score 7, )
   vllm safetensors llava fp8 image-text-to-text conversational en de fr it pt hi es th dataset:HuggingFaceH4/ultrachat_200k base_model:mistral-experimental/pixtral-12b base_model:quantized:mistral-experimental/pixtral-12b license:apache-2.0 compressed-tensors region:us

71. **[hf]** [nm-testing/Llama-3.1-8B-Instruct-KV-Cache-FP8](https://huggingface.co/nm-testing/Llama-3.1-8B-Instruct-KV-Cache-FP8) (score 7, )
   safetensors llama base_model:meta-llama/Llama-3.1-8B-Instruct base_model:quantized:meta-llama/Llama-3.1-8B-Instruct license:apache-2.0 compressed-tensors region:us

72. **[hf]** [aoiandroid/llama32-1b-kvcache-coreml](https://huggingface.co/aoiandroid/llama32-1b-kvcache-coreml) (score 7, )
   coreml llama kv-cache stateful base_model:meta-llama/Llama-3.2-1B-Instruct base_model:quantized:meta-llama/Llama-3.2-1B-Instruct license:llama3.2 region:us

73. **[hf]** [mradermacher/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-v2-GGUF](https://huggingface.co/mradermacher/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-v2-GGUF) (score 7, )
   transformers gguf text-generation-inference unsloth qwen2 trl grpo en base_model:dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-v2 base_model:quantized:dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-v2 license:apache-2.0 endpoints_compatible region:us conversational

74. **[hf]** [dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-quant-GGUF](https://huggingface.co/dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-quant-GGUF) (score 7, )
   transformers gguf qwen2 text-generation-inference unsloth en base_model:Qwen/Qwen2.5-7B-Instruct-1M base_model:quantized:Qwen/Qwen2.5-7B-Instruct-1M license:apache-2.0 endpoints_compatible region:us conversational

75. **[hf]** [mradermacher/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-GGUF](https://huggingface.co/mradermacher/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-GGUF) (score 7, )
   transformers gguf text-generation-inference unsloth qwen2 trl grpo en base_model:dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16 base_model:quantized:dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16 license:apache-2.0 endpoints_compatible region:us conversational

76. **[hf]** [dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-quant-GGUF-v2](https://huggingface.co/dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-quant-GGUF-v2) (score 7, )
   transformers gguf qwen2 text-generation-inference unsloth en base_model:Qwen/Qwen2.5-7B-Instruct-1M base_model:quantized:Qwen/Qwen2.5-7B-Instruct-1M license:apache-2.0 endpoints_compatible region:us conversational

77. **[hf]** [dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-GGUF-v2](https://huggingface.co/dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-GGUF-v2) (score 7, )
   transformers gguf qwen2 text-generation-inference unsloth en base_model:Qwen/Qwen2.5-7B-Instruct-1M base_model:quantized:Qwen/Qwen2.5-7B-Instruct-1M license:apache-2.0 endpoints_compatible region:us conversational

78. **[hf]** [dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-GGUF](https://huggingface.co/dumbequation/Qwen2.5-7B-GRPO-1M-Context-Medical-Reasoning-f16-GGUF) (score 7, )
   transformers gguf qwen2 text-generation-inference unsloth en base_model:Qwen/Qwen2.5-7B-Instruct-1M base_model:quantized:Qwen/Qwen2.5-7B-Instruct-1M license:apache-2.0 endpoints_compatible region:us conversational

79. **[hf]** [MonumentalSystems/Ouroboros-1MContext-Gemma-270m](https://huggingface.co/MonumentalSystems/Ouroboros-1MContext-Gemma-270m) (score 7, )
   transformers safetensors gemma3_text text-generation gemma3 causal-lm 1m-context symbiogenesis episodic-memory conversational en base_model:google/gemma-3-270m base_model:finetune:google/gemma-3-270m license:gemma text-generation-inference endpoints_compatible region:us

80. **[github]** [ecolab-nus/DAOP](https://github.com/ecolab-nus/DAOP) (score 7, )
   DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference

81. **[github]** [feifeibear/long-context-attention](https://github.com/feifeibear/long-context-attention) (score 7, )
   USP: Unified (a.k.a. Hybrid, 2D) Sequence Parallel Attention for Long Context Transformers Model Training and Inference

82. **[github]** [mit-han-lab/duo-attention](https://github.com/mit-han-lab/duo-attention) (score 7, )
   [ICLR 2025] DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads

83. **[github]** [enwove/flyx](https://github.com/enwove/flyx) (score 7, )
   FLYX is a Zero-dependency local LLM inference engine in a ~50 MB binary — native long context, tuned per GPU, built-in speculative decoding and web dashboard.

84. **[github]** [EfficientContext/ContextPilot](https://github.com/EfficientContext/ContextPilot) (score 7, )
   Accelerating Long Context LLM Inference with Accuracy-Preserving Context Optimization in SGLang, vLLM, llama.cpp, OpenClaw, RAG, and Agentic AI.

85. **[github]** [Robot2050/Awesome-Speculative-Inference](https://github.com/Robot2050/Awesome-Speculative-Inference) (score 7, )
   A curated collection of papers and resources on speculative inference, with a focus on long contexts and long-horizon agents.

86. **[github]** [supElement/ComfyUI_MinimaxH3_AutoContext](https://github.com/supElement/ComfyUI_MinimaxH3_AutoContext) (score 7, )
   A long video generation solution that breaks through the memory barrier: automatic segmented inference + inter-segment Latent anchoring, allowing MiniMax H3 to generate infinitely continuous long videos with limited video memory.

87. **[hf]** [sinhal/SageV2-8B-LongContext-NSFW-RP](https://huggingface.co/sinhal/SageV2-8B-LongContext-NSFW-RP) (score 6, )
   llama.cpp safetensors gguf roleplay llama-3.1 unsloth uncensored abliterated trl sft not-for-all-audiences text-generation en base_model:mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated base_model:quantized:mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated license:llama3.1 endpoints_compatible region:u

88. **[hf]** [reaperdoesntknow/GPT-X2-125M-CIx-Long-Context](https://huggingface.co/reaperdoesntknow/GPT-X2-125M-CIx-Long-Context) (score 6, )
   transformers safetensors gptx2 text-generation causal-lm custom-code gpt-x2 long-context grouped-query-attention gqa rope yarn symplectic-rope metric-rope cixopt swiglu rmsnorm custom_code en base_model:AxiomicLabs/GPT-X2-125M base_model:finetune:AxiomicLabs/GPT-X2-125M license:apache-2.0 region:us

89. **[hf]** [nvidia/gpt-oss-120b-Eagle3-long-context](https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-long-context) (score 6, )
   Model Optimizer safetensors llama nvidia ModelOpt gpt-oss-120b quantized Eagle3 text-generation base_model:openai/gpt-oss-120b base_model:finetune:openai/gpt-oss-120b license:other region:us

90. **[hf]** [mradermacher/Fett-uccine-Long-Noodle-7B-120k-Context-i1-GGUF](https://huggingface.co/mradermacher/Fett-uccine-Long-Noodle-7B-120k-Context-i1-GGUF) (score 6, )
   transformers gguf mergekit merge en base_model:Epiculous/Fett-uccine-Long-Noodle-7B-120k-Context base_model:quantized:Epiculous/Fett-uccine-Long-Noodle-7B-120k-Context endpoints_compatible region:us imatrix conversational

91. **[hf]** [mradermacher/Fett-uccine-Long-Noodle-7B-120k-Context-GGUF](https://huggingface.co/mradermacher/Fett-uccine-Long-Noodle-7B-120k-Context-GGUF) (score 6, )
   transformers gguf mergekit merge en base_model:Epiculous/Fett-uccine-Long-Noodle-7B-120k-Context base_model:quantized:Epiculous/Fett-uccine-Long-Noodle-7B-120k-Context endpoints_compatible region:us conversational

92. **[hf]** [FunnyPunch/LLAMA-3_8B_Unaligned_BETA_Long_Context](https://huggingface.co/FunnyPunch/LLAMA-3_8B_Unaligned_BETA_Long_Context) (score 6, )
   gguf base_model:SicariusSicariiStuff/LLAMA-3_8B_Unaligned_BETA base_model:quantized:SicariusSicariiStuff/LLAMA-3_8B_Unaligned_BETA license:llama3.1 endpoints_compatible region:us conversational

93. **[hf]** [mradermacher/ZOZ-Function-Master-3B-LongContext-i1-GGUF](https://huggingface.co/mradermacher/ZOZ-Function-Master-3B-LongContext-i1-GGUF) (score 6, )
   transformers gguf en base_model:z51722369/ZOZ-Function-Master-3B-LongContext base_model:quantized:z51722369/ZOZ-Function-Master-3B-LongContext endpoints_compatible region:us imatrix conversational

94. **[hf]** [mradermacher/German-RAG-PHI-3.5-MINI-4B-MERGED-Long-Context-QA-HESSIAN-AI-GGUF](https://huggingface.co/mradermacher/German-RAG-PHI-3.5-MINI-4B-MERGED-Long-Context-QA-HESSIAN-AI-GGUF) (score 6, )
   transformers gguf llama-factory en base_model:avemio/German-RAG-PHI-3.5-MINI-4B-MERGED-Long-Context-QA-HESSIAN-AI base_model:quantized:avemio/German-RAG-PHI-3.5-MINI-4B-MERGED-Long-Context-QA-HESSIAN-AI endpoints_compatible region:us conversational

95. **[hf]** [mradermacher/ZOZ-Function-Master-3B-LongContext-GGUF](https://huggingface.co/mradermacher/ZOZ-Function-Master-3B-LongContext-GGUF) (score 6, )
   transformers gguf en base_model:z51722369/ZOZ-Function-Master-3B-LongContext base_model:quantized:z51722369/ZOZ-Function-Master-3B-LongContext endpoints_compatible region:us conversational

96. **[hf]** [almernzh/Gemma-4-12B-it-AWQ-INT4-Multimodal-LongContext](https://huggingface.co/almernzh/Gemma-4-12B-it-AWQ-INT4-Multimodal-LongContext) (score 6, )
   transformers safetensors gemma4_unified image-text-to-text gemma4 awq int4 w4a16 multimodal long-context compressed-tensors conversational base_model:google/gemma-4-12B-it base_model:quantized:google/gemma-4-12B-it license:apache-2.0 endpoints_compatible region:us

97. **[hf]** [nm-testing/TinyLlama-1.1B-compressed-tensors-kv-cache-scheme](https://huggingface.co/nm-testing/TinyLlama-1.1B-compressed-tensors-kv-cache-scheme) (score 6, )
   transformers safetensors llama text-generation text-generation-inference endpoints_compatible compressed-tensors region:us deploy:azure

98. **[hf]** [xformAI/opt-125m-gqa-ub-6-best-for-KV-cache](https://huggingface.co/xformAI/opt-125m-gqa-ub-6-best-for-KV-cache) (score 6, )
   transformers pytorch opt text-generation en license:mit text-generation-inference endpoints_compatible region:us

99. **[hf]** [xformAI/facebook-opt-125m-qcqa-ub-6-best-for-KV-cache](https://huggingface.co/xformAI/facebook-opt-125m-qcqa-ub-6-best-for-KV-cache) (score 6, )
   transformers pytorch opt text-generation en license:mit text-generation-inference endpoints_compatible region:us

100. **[hf]** [saarvajanik/facebook-opt-6.7b-gqa-ub-16-best-for-KV-cache](https://huggingface.co/saarvajanik/facebook-opt-6.7b-gqa-ub-16-best-for-KV-cache) (score 6, )
   transformers pytorch opt text-generation en license:mit text-generation-inference endpoints_compatible region:us

101. **[hf]** [saarvajanik/facebook-opt-6.7b-qcqa-ub-16-best-for-KV-cache](https://huggingface.co/saarvajanik/facebook-opt-6.7b-qcqa-ub-16-best-for-KV-cache) (score 6, )
   transformers pytorch opt text-generation en license:mit text-generation-inference endpoints_compatible region:us

102. **[hf]** [drowzeys/keys-Qwen3.8-27B-DSpark-vLLM-YaRN-1M-Context](https://huggingface.co/drowzeys/keys-Qwen3.8-27B-DSpark-vLLM-YaRN-1M-Context) (score 6, )
   safetensors qwen3 speculative-decoding dspark vllm yarn dgx-spark custom_code base_model:RadixArk/Qwen3.8-27B-DSpark base_model:finetune:RadixArk/Qwen3.8-27B-DSpark license:other region:us

103. **[hf]** [Disya/Qwen2.5-1M-RP-Context-Merge-Q4_K_M-GGUF](https://huggingface.co/Disya/Qwen2.5-1M-RP-Context-Merge-Q4_K_M-GGUF) (score 6, )
   transformers gguf mergekit merge llama-cpp gguf-my-repo base_model:Disya/Qwen2.5-1M-RP-Context-Merge base_model:quantized:Disya/Qwen2.5-1M-RP-Context-Merge endpoints_compatible region:us conversational

104. **[hf]** [Disya/Qwen2.5-1M-RP-Context-Merge-Q8_0-GGUF](https://huggingface.co/Disya/Qwen2.5-1M-RP-Context-Merge-Q8_0-GGUF) (score 6, )
   transformers gguf mergekit merge llama-cpp gguf-my-repo base_model:Disya/Qwen2.5-1M-RP-Context-Merge base_model:quantized:Disya/Qwen2.5-1M-RP-Context-Merge endpoints_compatible region:us conversational

105. **[hf]** [0xdfi/GLM-5.2-1M-context-NVFP4-4x-DGX-Spark](https://huggingface.co/0xdfi/GLM-5.2-1M-context-NVFP4-4x-DGX-Spark) (score 6, )
   vllm glm glm-5.2 dgx-spark gb10 sm_121a nvfp4 long-context 1m-context text-generation base_model:zai-org/GLM-5.2 base_model:finetune:zai-org/GLM-5.2 license:apache-2.0 region:us

106. **[hf]** [pierre-tassel/longcontext-xlm-roberta-large-4096-tokens](https://huggingface.co/pierre-tassel/longcontext-xlm-roberta-large-4096-tokens) (score 5, )
   safetensors xlm-roberta roberta long-context 4096-tokens masked-language-modeling bf16 fill-mask multilingual dataset:cc100 base_model:FacebookAI/xlm-roberta-large base_model:finetune:FacebookAI/xlm-roberta-large license:mit region:us

107. **[hf]** [Epiculous/Fett-uccine-Long-Noodle-7B-120k-Context](https://huggingface.co/Epiculous/Fett-uccine-Long-Noodle-7B-120k-Context) (score 5, )
   transformers safetensors mistral text-generation mergekit merge conversational custom_code text-generation-inference endpoints_compatible region:us

108. **[hf]** [Emeritus-21/yoruba-codeswitch-diacritics-long-context](https://huggingface.co/Emeritus-21/yoruba-codeswitch-diacritics-long-context) (score 5, )
   transformers safetensors t5 text2text-generation yoruba code-switching diacritic-restoration byt5 low-resource-nlp african-nlp yo en base_model:google/byt5-small base_model:finetune:google/byt5-small license:mit text-generation-inference endpoints_compatible region:us

109. **[hf]** [nm-testing/TinyLlama-1.1B-Chat-v1.0-kvcache-fp8-tensor](https://huggingface.co/nm-testing/TinyLlama-1.1B-Chat-v1.0-kvcache-fp8-tensor) (score 5, )
   safetensors llama compressed-tensors region:us

110. **[hf]** [p1atdev/MOSS-Image-SFT-KV-Cache-LoRA](https://huggingface.co/p1atdev/MOSS-Image-SFT-KV-Cache-LoRA) (score 5, )
   diffusion-single-file comfyui lora moss-image kv-cache text-to-image dataset:Photoroom/midjourney-v6-recap dataset:jaddai/openbrush dataset:terminusresearch/pseudo-camera-10k-structured-json base_model:OpenMOSS-Team/MOSS-Image-SFT base_model:adapter:OpenMOSS-Team/MOSS-Image-SFT license:apache-2.0 re

111. **[hf]** [nm-testing/kv_cache_fp8-e2e](https://huggingface.co/nm-testing/kv_cache_fp8-e2e) (score 5, )
   safetensors llama compressed-tensors region:us

112. **[hf]** [nm-testing/kv_cache_gptq_tinyllama-e2e](https://huggingface.co/nm-testing/kv_cache_gptq_tinyllama-e2e) (score 5, )
   safetensors llama compressed-tensors region:us

113. **[hf]** [nm-testing/TinyLlama-1.1B-Chat-v1.0-kvcache-fp8-attn_head](https://huggingface.co/nm-testing/TinyLlama-1.1B-Chat-v1.0-kvcache-fp8-attn_head) (score 5, )
   safetensors llama compressed-tensors region:us

114. **[hf]** [nm-testing/Phi-3-mini-4k-instruct-kv_cache_default_phi3-e2e](https://huggingface.co/nm-testing/Phi-3-mini-4k-instruct-kv_cache_default_phi3-e2e) (score 5, )
   safetensors phi3 custom_code compressed-tensors region:us

115. **[hf]** [nm-testing/TinyLlama-1.1B-Chat-v1.0-kv_cache_default_tinyllama-e2e](https://huggingface.co/nm-testing/TinyLlama-1.1B-Chat-v1.0-kv_cache_default_tinyllama-e2e) (score 5, )
   safetensors llama compressed-tensors region:us

116. **[hf]** [nm-testing/TinyLlama-1.1B-Chat-v1.0-kv_cache_default_gptq_tinyllama-e2e](https://huggingface.co/nm-testing/TinyLlama-1.1B-Chat-v1.0-kv_cache_default_gptq_tinyllama-e2e) (score 5, )
   safetensors llama compressed-tensors region:us

117. **[hf]** [KVCache-ai/Kimi-K2-Thinking-CPU-weight](https://huggingface.co/KVCache-ai/Kimi-K2-Thinking-CPU-weight) (score 5, )
   kimi_k2 custom_code license:apache-2.0 compressed-tensors region:us

118. **[hf]** [KVCache-ai/Qwen3-30BA3B-GGUF](https://huggingface.co/KVCache-ai/Qwen3-30BA3B-GGUF) (score 5, )
   gguf license:mit endpoints_compatible region:us

119. **[hf]** [KVCache-ai/Kimi-K2-Instruct-0905-GGUF](https://huggingface.co/KVCache-ai/Kimi-K2-Instruct-0905-GGUF) (score 5, )
   gguf endpoints_compatible region:us conversational

120. **[hf]** [Disya/Qwen2.5-1M-RP-Context-Merge](https://huggingface.co/Disya/Qwen2.5-1M-RP-Context-Merge) (score 5, )
   transformers safetensors qwen2 text-generation mergekit merge conversational arxiv:2311.03099 base_model:ReadyArt/Omega-Darker_The-Final-Directive-14B base_model:merge:ReadyArt/Omega-Darker_The-Final-Directive-14B base_model:SicariusSicariiStuff/Impish_QWEN_14B-1M base_model:merge:SicariusSicariiStu

