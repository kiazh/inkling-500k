# Low-VRAM methods 2024-2026: what makes a model larger than VRAM fast

Status: methodology harvest, 2026-12-03. **CPU/web only. No GPU binary was launched,
no cargo build was run** (the box is fragile; no `-O3`). Tags: **[M]** measured on this
box or read from a committed raw artifact; **[L]** literature (paper/abstract/table);
**[P]** projection from a measured term; **[A]** arithmetic on measured bytes/rates.

Inputs: `docs/plan-50.md`, `docs/spec-verify.md`, `docs/loop-reuse.md`,
`docs/weight-bytes-2026.md`, `docs/lit-kv-2026.md`, `docs/attn-bytes-audit.md`, and the
2024-2026 systems cited inline.

---

## 0. The answer, in one page

The m=4 pass is **442.8 ms p50** at 499,995 [M, `spec-verify` `d945c69`], but it is
**incorrect** (206 argmax mismatches) and it is **6.7x a 66 ms token**. The design's
73 ms assumed one weight read per distinct expert; the rows4 path reads 4x the expert
bytes and launches 384 GEMVs [M, `autonomous-log.md` 00:40].

The only method family that attacks that 6.7x is **batch/expert union**: process the
four rows through each of the 48 visits once, read each dense weight once, read each
distinct expert once, and read the KV once. That is the grouped-GEMM schedule every
MoE serving system uses, applied to a 4-row verify pass. It is not a new model and it
is exact if each row keeps its own router and gate weights.

Projection: **443 -> ~73 ms [P]** for the full m=4 schedule. The remaining 21 ms to 52
is not in that method; it is the QA-blocked control fast path (-8.6 ms), barrier cuts
(~-4 ms), the head list (-1.4 ms), gather consolidation (-2 ms), and the 4-query
attention hitting its 22.7 ms KV-bound floor (-5 ms). The fused-attention -4.6 ms is
already inside the 73's attention row; do not subtract it twice. **No single method
reaches 52 ms on the current term table.** The union schedule is the one method that
makes 52 addressable; the rest is a stack.

### Ranked list

Gate score = `ms_saved x P(pass) / gate_days`; ship score uses ship days. P values are
[P], not measurements. The top row is the whole m=4 schedule; the second row is a
component of it and is **not additive**.

| rank | method | family | term attacked | ms saved on 443 pass [P] | P(pass) | gate d | ship d | gate score | ship score | verdict |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **m=4 batched verify: expert union + 4-query attention + 4-row dense/head** | batch/union | 4x weight and KV re-read; 384 GEMVs | **370** | 0.55 | 2 | 6 | **101.8** | **33.9** | build first; only method that removes the 6.7x |
| 2 | 4-query split-K fused attention | batch/union | 4x KV read in the pass | 70 | 0.55 | 1 | 3 | 38.5 | 12.8 | component of #1; not additive |
| 3 | Expert prefetch / hot-expert cache (MoE-Infinity, llama.cpp hot cache) | MoE offload | cold expert gather, ~4-10 ms/pass | 6 | 0.65 | 0.5 | 2 | 7.8 | 2.0 | exact; overlap the gather |
| 4 | Verification-time expert budgeting (MoE-Spec, AcceptMoE, EcoSpec) | batch/union | expert union 19.29 -> 15 | 4 | 0.55 | 0.5 | 2 | 4.4 | 1.1 | training-free; quality-gated |
| 5 | Expert folding (ExFold) | batch/union | expert union 2.07 -> ~1.0 GB | 7 | 0.45 | 1 | 3 | 3.2 | 1.1 | 99% quality at 2.45x TPOT; our 2-bit model is the risk |
| 6 | Expert tail skip K=6 | weight pruning | 1-2 of 8 experts per visit | 3.3 | 0.30 | 0.25 | 1 | 4.0 | 1.0 | real router tail is 80-93% mass; test on core |
| 7 | TENP gate/up neuron prune 25% | weight pruning | expert gate/up rows | 2.3 | 0.30 | 0.5 | 5 | 1.4 | 0.14 | block-clean row delete; CPU gate |
| 8 | WINA/TEAL 5% block sparsity | weight pruning | dense+expert+head blocks | 0.6 | 0.20 | 0.25 | 10 | 0.5 | 0.01 | 5.4x block penalty measured |
| 9 | LoopCD / 2-pass contrastive depth | loop | one loop pass (2.85 GB/pass) | 12.4 gross | 0.05 | 1 | 2 | 0.6 | 0.3 | project measured +11%; quality-only |
| 10 | 1.5-1.8-bit PTQ | quantization | weight bytes 2.81 -> 2.1 GB | 7 | 0.02 | 0.25 | 5 | 0.6 | 0.03 | **no method without BF16 originals/QAT** |
| 11 | KV offload/compression (ShadowKV, InfiniGen, CacheGen) | KV | KV bytes/capacity | -10 to 0 | 0.05 | 1 | 3 | negative | negative | host KV is 18x slower than VRAM |
| 12 | Layer/weight streaming (AirLLM, llama.cpp -ngl) | streaming | capacity, not speed | -150 | 0.01 | 0 | 0 | negative | negative | 2.81 GB/token over PCIe = 223 ms |
| 13 | CPU expert compute (KTransformers, Fiddler) | MoE offload | GPU expert bytes | -100 | 0.05 | 1 | 2 | negative | negative | i7-8700 is ~0.4 TFLOP/s; 64 GFLOP/pass = 160 ms |
| 14 | PowerInfer hot/cold neurons | sparsity | neuron activation | 0 | 0.05 | 0.5 | 2 | 0 | 0 | SiLU MoE; block granularity kills it |
| 15 | PrismML/Bonsai 1.76-bit representation | quantization | 15% fewer bytes vs 2.06 bits; 2.3x vs 4-bit | 0 available | 0.00 | - | - | 0 | 0 | QAT; not a streaming system |

**Bottom line.** The 2024-2026 literature contains one mechanism that matters for the
443 ms pass: **grouped GEMM / expert union**, which reads each weight once for all rows.
Everything else either attacks capacity (offload, streaming, KV in host), attacks a
different precision (1.5-1.8-bit PTQ, which needs originals we do not have), or is a
quality method mislabeled as a speed method (LoopCD in the shipped runtime).

---

## 1. The arithmetic we are solving

### 1.1 Baseline

| quantity | value | tag |
|---|---:|---|
| m=1 decode, srv30, 499,995 ctx, greedy | 67 ms p50, 8.35 GB/token | [M] |
| weights per m=1 token | 2.81 GB (dense/loop 1.70 + experts 0.86 + head 0.25) | [M] |
| KV q4 at 500K per m=1 token | 4.66 GB | [M] |
| cold dependent-read plateau | 140-142 GB/s | [M] |
| KV stream rate | 227-247 GB/s | [M] |
| m=4 pass, current rows4 path | 442.8 ms p50, 206 mismatches | [M] |
| m=4 pass, design with union | 73 ms (69-78) | [P] |
| k=4 expert union | 19.29 of 32 possible per visit, 0.603 of 4x8 | [M] |
| k=4 union bytes | 2.07 GB/pass (2.41x one token's 0.86 GB) | [M] |
| k=4 bank fit | 97.5% of visits fit the 26-slot tail | [M] |
| tokens/pass at the measured drafter | 1.46 (QA), 1.20 (prose) | [M] |
| DFlash 2 vendor claim | 2.59x stock / 1.90x plain speedup | [L] |
| tokens/pass used in the 52 ms arithmetic | 2.59 (projection, not a vendor tok/pass) | [P] |

### 1.2 Why 443 is 6.7x, not 4x

Four independent rows would be 4 x 66 = 264 ms. The measured 443 is 179 ms more.
That extra is not model math; it is four copies of the 1,900-dispatch command buffer,
four score-plane/attention passes, and 384 expert GEMVs instead of 96. The rows4 path
was designed to be bit-identical on the GEMVs, but it still pays the launch and sync
cost four times [M, `autonomous-log.md` 00:40].

So the pass has two independent problems:

1. **Bytes**: 4x the weights (dense 6.8 GB + experts 3.4 GB + head 1.0 GB) and 4x the
   KV (18.6 GB) = ~30 GB/pass, 3.2x the 9.25 GB a correctly amortized pass needs (and
   6.4x the KV alone).
2. **Dispatch**: 4x the command buffer and 4x the barriers, ~180 ms of the 443.

Grouped GEMM fixes both at once: one kernel launch per expert group, one weight read
per expert, one dense GEMV per weight row with four accumulators. That is why it is
the top method and why the 73 ms design is not reachable by a kernel tweak on the
rows4 path.

### 1.3 The 52 ms target

A correct m=4 pass reading weights and KV once:

| term | bytes | rate | ms |
|---|---:|---:|---:|
| dense/loop | 1.70 GB | 140 GB/s | 12.1 |
| experts (union) | 2.07 GB | 140 GB/s | 14.8 |
| head | 0.246 GB | 122 GB/s | 2.0 |
| KV (fused, 4 queries) | 5.23 GB | 230 GB/s | 22.7 |
| FFN control | - | - | 12.0 |
| copies/norms/residual | - | - | 6.4 |
| **total** | **9.25 GB** | - | **70.0** |

The design's 73 ms is this table with 13-16 ms experts and 23-28 ms attention. The 70.0
table already assumes the 22.7 ms KV-bound attention floor. From 70.0, the named
quality-safe levers are control -8.6, head -1.4, gather -2, barriers -4: 70.0 - 16 =
54.0. The last 2 ms needs a smaller union (15-16 experts) or the control path to beat
-8.6. Equivalently, start from the 73 central case (27.7 ms attention) and subtract the
5 ms attention floor plus the same levers. **52 is a stack of four to five levers, not
a single kernel.**

---

## 2. MoE offload and serving

The common shape: non-expert weights and attention/KV stay on the GPU; routed experts
live in CPU DRAM or on disk; a cache decides which experts are resident. The systems
differ in what they do on a miss: copy the expert to the GPU (PCIe-bound), or compute
the expert on the CPU (CPU-bound). The measured bottleneck is almost never PCIe alone;
it is whichever of those two is slower for the current input size.

### 2.1 KTransformers (SOSP 2025)

**Mechanism.** Attention, MLA and KV cache on the GPU; routed experts in CPU DRAM;
Intel AMX INT4/INT8 kernels compute experts on the CPU; "Expert Deferral" overlaps CPU
expert computation with GPU work. The GPU is not asked to read the expert weights at all
on a CPU-computed expert.

**Measured.** DeepSeek-V3/R1 Q4_K_M on one 4090D 24 GB + dual Xeon Gold 6454S (32
cores/socket, 1 TB DDR5-4800, 382 GB minimum DRAM): **13.69 tok/s decode** (6-expert
selection), **286.55 tok/s prefill**; 8-expert decode is 11.26; llama.cpp same box is
4.51 tok/s, so 3.03x decode [L, KTransformers docs]. The 13.69 row is a **6-expert
selection**, a model change the authors quality-gate; the exact 8-expert row is 11.26
tok/s. Isolated MoE-only decode on the same shape: AMX INT4 **12.4 tok/s**, AMX INT8
6.0, AMX BF16 3.2, AVX2 BF16 2.9 — the INT4 kernel is 3.9x BF16 [L, Thaki 2026
reproduction]. The SOSP paper's own baseline is 4.68 tok/s with <30% GPU utilization
[L].

**Bottleneck.** CPU compute and CPU DRAM bandwidth; PCIe utilization is low because the
experts are computed on the CPU, not streamed. The paper's contribution is making the
CPU side fast enough (AMX, cache-friendly layout, deferral) that it stops being the
bottleneck.

**Our term.** It does not attack the GPU's 2.81 GB resident read; it attacks capacity
and cold expert traffic. On our box the CPU is an i7-8700 (6 cores, AVX2, no AMX). A
4-row expert pass is ~64 GFLOP (2.07 GB at 2.06 bits, 2 FLOP/weight, 4 rows); at
~0.4 TFLOP/s that is **~160 ms**, before memory. Negative for the 443 pass.

**Projection.** 0 ms, or negative if experts move to CPU. **Gate:** none; the CPU
arithmetic closes it. Keep the mechanism (compute cold experts on the CPU while the
GPU does attention) only for a future box with AMX.

### 2.2 PowerInfer (SOSP 2024)

**Mechanism.** Hot neurons (consistently activated) preloaded on the GPU; cold neurons
computed on the CPU; an online predictor decides which neurons are active, so only the
predicted rows/columns are touched.

**Measured.** RTX 4090 24 GB, i9-13900K, 192 GB DDR5-4800, PCIe 4.0: **8.32 tok/s
average, 16.06 peak** across FP16 LLMs; **7.23x average / 11.69x peak vs llama.cpp**
[L, SOSP'24]. INT4: **13.20 tok/s average, 29.08 peak**, 2.89x average vs llama.cpp.
For SiLU models the speedup falls to **1.5-1.7x** (Yi-34B 1.7, LLaMA-2-13B 1.5) because
SiLU sparsity is ~40-50%, not the 90%+ of ReLU [L, Table 8].

**Bottleneck.** CPU compute for cold neurons; the GPU is idle when the predictor sends
too much work to the CPU. It is a sparsity method, not a bandwidth method.

**Our term.** Our model is SiLU MoE, and the measured block-granularity gate says
dropping the lowest 25% of *blocks* costs 16-39% per-matrix error, 5.4x the element-wise
cost [M, `weight-bytes-2026.md` 3.1]. PowerInfer's win does not port to our format.

**Projection.** 0 ms. **Gate:** closed by the block-granularity measurement; no new run.

### 2.3 MoE-Infinity (2024)

**Mechanism.** A request-level expert activation matrix (EAM) traced over the request;
the trace predicts the next layer's experts and prefetches them into an LRU GPU cache;
on-demand fetch is the fallback. The key is that the prediction is request-specific, not
a global frequency table.

**Measured.** **3.1-16.7x per-token latency** over vLLM, Ollama, DeepSpeed and
BrainStorm on DeepSeek and Mixtral models [L, arXiv 2401.14361]. DeepSeek-V2-Lite on
one A5000 24 GB over PCIe 4.0 (24 GB/s): **155 ms/token vs 485 ms for vLLM**, 3.1x
[L, Table 1]. The 16.7x figure is on the most cache-friendly trace.

**Bottleneck.** PCIe expert fetch; prefetch hides it when the trace is right. The paper
explicitly notes that uniform routing (Mixtral) benefits less (1.5-2.5x) than skewed
routing (Switch, 20x).

**Our term.** The cold expert gather is ~49 MB/token at m=1, ~4.1 ms at 12.6 GB/s
[M, `plan-50.md`]. At m=4 the union is 2.41x, so the gather is ~118 MB/pass, ~9.4 ms.
A correct prefetch can hide most of it behind attention.

**Projection.** **2-6 ms/pass**, central 4 ms. **Quality:** exact; only the schedule
changes. **Gate:** instrument cold bytes/pass and p50 with and without prefetch on the
same bank; target <=2 ms exposed.

### 2.4 Fiddler (ICLR 2025)

**Mechanism.** Non-expert weights always on the GPU; for each expert, choose between
(a) copy the expert weights to the GPU and compute there, or (b) copy the activations to
the CPU and compute there. The choice uses the number of input rows: GPU latency is
roughly flat in rows (bandwidth-bound), CPU latency grows linearly (compute-bound).
For small row counts, CPU compute wins because the activation is tiny; for large row
counts, the weight copy wins.

**Measured.** Mixtral-8x7B 16-bit on a Quadro RTX 6000 24 GB / RTX 6000 Ada 48 GB,
PCIe 3.0/4.0: **1.26x single-batch**, **1.30x long prefill**, **11.57x beam search** vs
the best baseline; **8.2-10.1x vs Mixtral-offloading**, 19.4-22.5x vs DeepSpeed-MII;
**>3 tok/s** for a 16-bit 8x7B on 24 GB [L, arXiv 2402.07033].

**Bottleneck.** The CPU-vs-GPU crossover. For m=4, each expert gets 1-4 rows; the CPU
side is compute-bound and our CPU is weak. The GPU side is already where our experts
live. The useful abstraction is the **crossover rule**, not the CPU path.

**Projection.** 0 ms for us; negative if used. **Gate:** none.

### 2.5 ExpertFlow (2024 and 2025)

Two different systems share the name.

- **2024** (arXiv 2410.17954, DAC 2026): a T5-style routing-path predictor predicts all
  layers' expert choices in one pass, a token scheduler groups tokens by predicted expert,
  and a predictive expert cache prefetches. On a single **A40 48 GB + Xeon Gold 6338**:
  **up to 10x throughput** and **93.72% peak memory reduction** vs strong offloading
  baselines across Switch, Mixtral, Qwen1.5 and DeepSeek-MoE; the token scheduler alone
  is 1.03-1.17x, and the predictor is 7.21 MB at ~95% accuracy [L].
- **2025** (arXiv 2510.26730): adaptive prefetch horizon from runtime transfer
  bandwidth/parameter size/feedback, hybrid pre-gate + intermediate-state prediction,
  two-tier LRU. **98.5% reduction in waiting/cache-miss latency**, **99.9% of stall
  time eliminated**, >30% prediction accuracy [L].

**Bottleneck.** Expert swap-in latency; the predictor's horizon. The 2025 system is
explicit that fixed-step cross-layer prediction is the failure mode.

**Our term.** Same as MoE-Infinity: cold expert fetch. The 2024 token scheduler is also
the right idea for the m=4 pass: group the 4 rows by expert before dispatch, not after.

**Projection.** 2-4 ms/pass. **Gate:** trace the real 4-row routes, measure predictor
hit rate at the 26-slot tail; target >=90% of union prefetched before the visit.

### 2.6 Mixtral-offloading (2023/2024)

**Mechanism.** HQQ mixed quantization (2-3-bit experts, 4-bit attention), per-expert
LRU cache, speculative prefetch of the 1-2 most likely next experts, contiguous pinned
host buffers, 4 async copy buffers.

**Measured.** Mixtral-8x7B on T4 16 GB, RTX 3060 12 GB, RTX 3080 Mobile 16 GB, A100
80 GB: **2.09-3.06 tok/s** with 2-bit experts; 1.60-2.85 tok/s with 3-bit; naive
offload is 0.58-1.39 tok/s [L, arXiv 2312.17238, Table 2]. The bottleneck is PCIe; the
paper says the 3060 and 3080 Mobile perform nearly equally because both are
host-to-device bound.

**Our term.** The LRU + speculative prefetch is the same mechanism as 2.3; the
quantization is already done (2.06 bits). **Projection:** 2-4 ms/pass from prefetch,
0 from the quantization. **Gate:** same as 2.3.

### 2.7 DeepSpeed-Inference / DeepSpeed-MoE

**Mechanism.** ZeRO-Inference offloads parameters to CPU/NVMe and prefetches them;
DeepSpeed-MoE adds expert parallelism, tensor-slicing of non-expert weights, hierarchical
all-to-all, and grouped GEMM for the expert FFN. The grouped GEMM processes all tokens
assigned to an expert as one matrix multiply.

**Measured.** Up to **7.3x lower latency and 7.3x higher throughput** than PyTorch at
scale; a trillion-parameter MoE under **25 ms** on 128-256 A100s [L, arXiv 2201.05596,
2207.00032]. This is a multi-GPU result; the single-GPU lesson is the grouped GEMM and
the critical-path minimization, not the all-to-all.

**Our term.** The grouped GEMM is the mechanism in section 3. The offload is not: our
experts are already resident. **Projection:** 0 ms from offload; the grouped-GEMM
schedule is counted in section 3.

### 2.8 What the offload family actually says

| system | what stays on GPU | what goes to CPU | measured | bottleneck | our projection |
|---|---|---|---|---|---|
| KTransformers | attention, MLA, KV | routed experts (computed) | 13.69 tok/s, 4090D + 2x Xeon | CPU compute/DRAM | negative (no AMX) |
| PowerInfer | hot neurons | cold neurons (computed) | 7.23x avg vs llama.cpp | CPU compute | 0 (SiLU, block penalty) |
| MoE-Infinity | hot experts, KV | cold experts (copied) | 3.1-16.7x, 155 ms vs 485 ms | PCIe fetch | 2-6 ms/pass |
| Fiddler | non-experts, KV | selected experts (computed or copied) | 1.26x single batch, >3 tok/s | CPU/PCIe crossover | 0 |
| ExpertFlow | hot experts, KV | cold experts (prefetched) | 10x throughput; 98.5% less stall | swap-in latency | 2-4 ms/pass |
| Mixtral-offloading | hot experts, KV | cold experts (copied) | 2.09-3.06 tok/s | PCIe | 2-4 ms/pass |
| DeepSpeed-MoE | sharded experts | offloaded params | 7.3x; <25 ms at 1T | all-to-all | 0 (multi-GPU) |

The one-line lesson: **offload buys capacity, not bytes.** It cannot make the 2.81 GB
of active weights cheaper; it can only move where they are read and hide the cold part.
For our pass, the only offload mechanism worth porting is the **prefetch of the 4-row
expert union**, worth 2-6 ms.

---

## 3. Layer and weight streaming

All of these keep only a slice of the model in VRAM and stream the rest. The measured
rate is the storage or PCIe rate, not the GPU's 140 GB/s.

### 3.1 AirLLM

**Mechanism.** One transformer layer at a time on the GPU; safetensors split per layer;
a background thread prefetches the next layer while the current one computes; the
previous layer is freed. No quantization required.

**Measured.** Llama-2-72B bf16 under a 4 GB cap: **63.9 s/token, 0.0156 tok/s**, 136 GB
read per token at ~2.1 GB/s effective [L/M, Rocky Tested 2026]. Kimi K3 on an RTX 6000
Ada: **292 s/token**, disk-bound [L, AirLLM release note]. The maintainer publishes no
70B tok/s. The floor is 140 GB / 7 GB/s = 20 s/token on a fast NVMe; 4-bit drops it to
~5.7 s/token [L, 2026 review].

**Our arithmetic.** 2.81 GB/token of active weights. At PCIe 12.6 GB/s that is
**223 ms**; at NVMe 7 GB/s it is **401 ms**; at SATA 0.55 GB/s it is 5.1 s. All are
worse than the measured 67 ms token. **Projection:** -150 to -350 ms. **Gate:** none;
the arithmetic closes it.

### 3.2 FlexGen (ICML 2023, still the reference schedule)

**Mechanism.** A zig-zag block schedule over a computation graph of (layer, batch block)
squares: traverse a column (same layer, many batches) so the weights stay resident,
then zig-zag when activations/KV fill the CPU/disk budget. Overlap six I/O and compute
streams; solve an LP for weight/activation/KV placement; 4-bit compression; CPU
attention delegation when the KV is in host memory.

**Measured.** OPT-175B on one 16 GB T4, 208 GB DRAM, 1.5 TB SSD: **1 tok/s** with an
effective batch of 144, **69x** over baselines, **112x** with 4-bit compression [L,
arXiv 2303.06865]. This is throughput, not latency; the batch is 144, not 4.

**Our term.** The mechanism we need is the **column traversal**: read a weight once and
apply it to all rows in the block. Our m=4 pass is the smallest version of that (block
size 4). FlexGen says the speedup is bounded by how many rows share the read; at 4 rows
it is 4x on dense, not 144x. It does not add a second mechanism beyond section 3.

**Projection:** 0 ms beyond the union schedule. **Gate:** none.

### 3.3 llama.cpp `-ngl` layer offload

**Mechanism.** Keep the first N layers on the GPU and the rest on the CPU; the boundary
transfers activations, not weights. `-ngl 99` is full GPU; lower values are partial.

**Measured.** RTX 4060 8 GB, Qwen-class model: full GPU **40.58 tok/s**; 70% GPU /
30% CPU **10-15 tok/s**; manual partial offload **8.62 tok/s**, 4.7x slower [L, Ollama
2026 guide]. The exact numbers are model-dependent; the direction is not.

**Our term.** Our model already fits its 5.10 GB bank; there is no layer to offload
without making the token slower. **Projection:** 0 ms; negative if used. **Gate:** none.

### 3.4 PrismML / Bonsai: a representation, not a streamer

**Mechanism.** Ternary {-1, 0, +1} weights with FP16 group-wise scaling, **1.76
effective bits/weight**, 5.9 GB for a 27B model; custom low-bit kernels. The model fits
an 8 GB card, so there is no streaming.

**Measured.** **98.2%** of the full-precision Qwen3.8 27B aggregate benchmark; **143
tok/s on RTX 5090**, **46.8 tok/s on M5 Max**; 0.714 mWh/token on 4090 [L, PrismML
2026]. This is QAT; the model is trained ternary, not post-hoc quantized.

**Our term.** It attacks bytes (1.76 vs 2.06 bits is only 15%, but vs 4-bit it is 2.3x).
The useful ingredients are the rotation before quantization and the group scales; the
rotation was already tested on our KV and lost QA (`docs/plan-50.md`, WHT 6/10). The
1.76-bit model itself is not available without training.

**Projection:** 0 available. **Gate:** none for the pretrained model; the rotation gate
is already closed on our data.

### 3.5 The streaming verdict

| system | what is streamed | measured | our arithmetic | verdict |
|---|---|---|---|---|
| AirLLM | one layer at a time from disk | 63.9 s/token for 72B bf16 | 2.81 GB/token / 12.6 GB/s = 223 ms | negative |
| FlexGen | weights per block, zig-zag | 1 tok/s OPT-175B on 16 GB, batch 144 | column traversal is our m=4 pass | 0 beyond union |
| llama.cpp -ngl | layers to CPU | 8.62 vs 40.58 tok/s | already resident | negative |
| Bonsai | nothing; 5.9 GB fits | 143 tok/s on 5090 | QAT, 1.76 bpw | 0 available |

**No 2024-2026 streaming system makes a single-stream token faster when the active
weights already fit in VRAM.** Streaming is a capacity mechanism. The only portable
piece is prefetch overlap, which is section 2.3.

**Quality risk:** zero for the streaming itself (the weights are exact); the risk is
that a partial-offload policy silently changes which layers run on which precision.
**Gate:** arithmetic, not a GPU run: `active_bytes / 12.6 GB/s > 67 ms` means the
stream loses before any kernel; it is 223 ms for our 2.81 GB/token.

---

## 4. Batch and expert union: the mechanism the m=4 pass needs

This is the highest-value section. The question is not "can MoE serving batch tokens?"
(it can) but "what is the exact kernel and schedule, and what amortization did it
measure at 4 rows?"

### 4.1 Grouped GEMM: the exact schedule

The standard MoE decode kernel:

1. Router produces top-k per row. For m=4, top-8 gives 32 (row, expert) pairs.
2. Sort/permute the rows by expert. Compute per-expert counts `M_e` and exclusive
   prefix sums `s_e`; the packed activation is contiguous.
3. One grouped GEMM launch over a ragged list of problems: for each expert `e`, a
   matrix multiply of shape `[M_e, K] x [K, N]` with its own weight matrix. The kernel
   grid is over row tiles times output-column tiles; each program reads its expert ID
   and row interval.
4. SwiGLU between gate/up and down; scatter back with the inverse permutation and the
   router gate weights.

This is the same math as a loop over experts, but one launch and one weight read per
expert. DeepSpeed-MoE, MegaBlocks, vLLM, TensorRT-LLM and Transformer Engine all
implement it [L]. MegaBlocks' block-sparse variant reaches **98.6% of cuBLAS** and
**1.38-4.35x** training speedups over padding-based Tutel [L, arXiv 2211.15841].
DeepSpeed-MoE reports 7.3x at scale [L]. vLLM's Triton grouped GEMM is the inference
reference.

**Continuous batching is the same mechanism at the request level.** A new request joins
an in-flight batch so its tokens share the weight read; vLLM reports 23x over naive
HuggingFace serving on an A100 and 220 tok/s vs 104 tok/s static batching in a
variable-output benchmark [L, vLLM/Anyscale 2024]. That is a throughput win, not a
single-stream latency win. Our m=4 pass is continuous batching with a fixed batch of
four drafts and a per-visit expert union; the 4-row grouped GEMM is the decode-time
version of the same idea.

**Measured amortization at small batch.** A 2026 kernel study on a 248.7 GB/s card
(Qwen3-MoE shape, 128 experts, top-8, 9.44 MB/expert) reports:

| tokens | distinct experts | Triton grouped GEMM | in a CUDA graph | memory floor |
|---:|---:|---:|---:|---:|
| 1 | 8 | 0.98 ms | 0.46 ms | 0.30 ms |
| 4 | 30 | 1.76 ms | **1.29 ms** | 1.14 ms |
| 16 | 83 | 3.79 ms | 3.31 ms | 3.15 ms |
| 64 | 127 | 5.53 ms | 5.06 ms | 4.82 ms |
| 512 | 128 | 6.00 ms | - | 4.87 ms |

[L, VidyalAI 2026]. Read the 4-token row: 1.29 ms for 4 tokens vs 4 x 0.46 = 1.84 ms
for four independent tokens, a **1.43x** per-token saving. The saving is sublinear
because the union grows from 8 to 30 experts; the bytes per token fall only 1.06x while
the launch/sync overhead falls 4x. At 64 tokens the same row is 5.06 ms vs 29.4 ms,
a 5.8x saving, because the union saturates at 127 experts and the weight read is
amortized over 64 rows.

**What this means for us.** At k=4 our union is **19.29**, not 30 (our router is more
concentrated), so the expert bytes per token are **0.603 x 0.86 = 0.52 GB**, a 1.65x
saving; dense/head are a full 4x saving. The kernel is worth much more to us than the
generic 4-token row because our union is smaller and our dense term is larger.

### 4.2 Expert union in speculative decoding: the 2026 papers

These are the closest published mechanisms to our pass. They all start from the same
observation: a draft tree activates the union of all its nodes' experts, so verification
cost can grow faster than acceptance.

- **MoE-Spec** (arXiv 2602.16052, Feb 2026): training-free verification-time expert
  budgeting. Enforce a fixed expert capacity per layer, load only the experts that
  contribute most to verification, drop the long tail. **10-30% higher throughput than
  EAGLE-3 at comparable quality**, with a tunable accuracy/latency budget [L].
- **AcceptMoE** (arXiv 2608.02989, Aug 2026): verifier-side selector combining target
  router scores with offline commitment probabilities; automatically sizes the eligible
  expert set per verification block. **1.29x throughput with all experts resident,
  2.06x under physical offloading, -0.27 pp accuracy, 73.6-77.1% less host traffic**
  [L]. The paper explicitly separates token count, union size and weight traffic.
- **EcoSpec** (arXiv 2607.12696, Jul 2026): cost-aware draft-tree selection. Add the
  predicted marginal expert activation cost to the draft score, so the tree favors
  paths that reuse experts already in the verification set. **Up to 1.62x** on
  DeepSeek-V3.1, Qwen3-235B-A22B and GPT-OSS-120B [L].
- **ExFold** (arXiv 2608.24938, Aug 2026): training-free expert folding. Execute a
  constrained expert set and project the excluded experts' contribution onto the
  retained ones with calibrated scalar projectors (many expert outputs are directionally
  aligned, differing mainly in magnitude). **1.41x TTFT, 2.45x TPOT, ~99% of original
  average quality** in vLLM [L].

The mechanism to port is not "drop experts" (quality risk) but **cap the union before
the weight read**. MoE-Spec and AcceptMoE are the safest: they keep the target router
and only change which experts are eligible to be loaded, with a measured accuracy delta.
ExFold is the most aggressive: it recovers the dropped contribution, so it can use a
much smaller union.

### 4.3 The exact schedule for our m=4 pass

```
for visit in 0..47:
    # 4 rows are the committed token + 3 drafts
    router: top8 per row -> 32 pairs
    dedup -> union U (19.29 avg, 26 slot cap)
    for expert e in U:
        read gate/up/down weights once
        gather rows assigned to e (1-4)
        small GEMM [M_e, 2304] x [2304, 2304]
        scatter + gate weight
    dense/loop weights: 4-accumulator GEMV (one read, four dots)
    head: 4 rows per 246 MB read
attention:
    split-K over 2,048-key chunks
    each chunk loads K,V once
    QK for 4 queries, online softmax, AV for 4 queries
```

The two hard kernels are the **expert union GEMV/GEMM** and the **4-query split-K
attention**. The dense 4-accumulator GEMV is mechanical (the m=1 GEMV already has the
right workgroup shape; add four accumulators). The head is four argmax rows per read.
The router is 4 queries of the existing top-8.

**Why it is exact.** The union is only a scheduling set. Each row still uses its own 8
experts and its own 8 gate weights; the union decides which expert weight tiles are
touched. The per-query causal bound in `attn_prefill2.comp` already gives each row its
own key range, and `conv_rows.comp` already carries the within-batch causal history.
The log's diagnosis is a wiring bug (split-K four-query bound/tau/rel-bias or history
repair), not an approximation [M, `autonomous-log.md` 00:40].

**Projected pass cost.**

| term | bytes | rate | ms |
|---|---:|---:|---:|
| dense/loop | 1.70 GB | 140 GB/s | 12.1 |
| experts (union 19.29) | 2.07 GB | 140 GB/s | 14.8 |
| head | 0.246 GB | 122 GB/s | 2.0 |
| KV (fused, 4 queries) | 5.23 GB | 230 GB/s | 22.7 |
| FFN control | - | - | 12.0 |
| copies/norms/residual | - | - | 6.4 |
| **total** | **9.25 GB** | - | **70.0** |

The earlier 73 ms is this table with 13-16 ms experts and 23-28 ms attention. The
443 -> 73 saving is **370 ms**. The pass log recorded only the total, so I do not
allocate it to bytes vs dispatch. An arithmetic lower bound from the m=1 term table is
~196 ms from eliminating the 4x re-reads (attention 73, control 36, dense 35.5, experts
27, head 6, copies 10, norms 2, residual 7). The remaining ~174 ms is the 4x
command-buffer/barrier overhead (443 - 4 x 67 = 175 ms) that the single-command-buffer
union schedule also removes. Both are the same method.

**Quality risk.** Low once exact: the union does not change the math. The risk is
correctness (the current 206 mismatches), not approximation. **Gate:** G1 bit-exact
64-token ids; G2 p50 <=60 ms; G3 e2e >=20 tok/s. These are already in
`docs/spec-verify.md` section 4.

### 4.4 Expert budgeting on top of the union

If the union kernel lands at 73 ms, 4-8 ms of the next 21 ms can come from a smaller
union; the rest must come from control/attention/barriers:

| method | union | expert bytes | ms/pass at 140 | quality evidence |
|---|---:|---:|---:|---|
| no cap | 19.29 | 2.07 GB | 14.8 | exact |
| MoE-Spec/AcceptMoE cap 15 | 15 | 1.61 GB | 11.5 | -0.27 pp (AcceptMoE) |
| ExFold fold to 10 | 10 | 1.07 GB | 7.7 | ~99% (ExFold) |
| cap 8 (one per row, no overlap) | 8 | 0.86 GB | 6.1 | not measured at k=4; high risk |

The safest is a cap at 15-16; it saves 3-4 ms and has a published accuracy delta. ExFold
at 10 saves ~7 ms but needs calibration on our 2-bit model, and the 99% number is on
16-bit MoE models. Gate either with the 16K QA at three seeds, not a single run.

---

## 5. Loop and recursive-depth models

### 5.1 The dependency is real

Our model is `6 prelude + 12 core x 3 + 6 postlude = 48 visits` [M, GGUF metadata].
Pass p+1 layer 6 cannot start before pass p layer 17 completes: every looped layer's
Q/K/V/FFN inputs are gated by `mix(bank, bank_out, msg_query)`, and `bank_out` is the
output of layer 17. The proof is in `docs/loop-reuse.md` section 2. One core pass is
**690 MB of weights + 1.15 GB of KV** [M/A].

**Cross-token pipeline.** For a frozen model, token t+1 does not exist until token t's
head produces it; there is no legal overlap of pass p+1 of t+1 with pass p of t in
ordinary decode. With speculative drafts, all 4 rows are known, so the legal schedule is
to batch them through pass p, then pass p+1 — that is the m=4 verify, not a new pipeline.
The "cross-token pipeline" is real only as **batching**, and it is already the top
method.

**State reuse.** Every pass starts from the same prelude output `X6`; the per-visit KV
differs because the control changes the layer inputs. There is no cross-token state to
carry and no KV to share between passes [M, `loop-reuse.md` 5.6].

### 5.2 What the 2025-2026 loop literature actually does

- **Parallel Loop Transformer (PLT)** (arXiv 2510.24824): Cross-Loop Parallelism computes
  different loops for different tokens in one pass; shared first-loop KV + Gated
  Sliding-Window Attention keeps memory flat. This is a **trained architecture**; it
  requires the model to be trained with the cross-loop objective. It reports "almost no
  extra latency or memory vs a standard transformer" [L]. It does not apply to a frozen
  3-pass GGUF.
- **LoopFold** (arXiv 2610.35556): a lightweight predictor estimates later-loop inputs so
  they can start early; a corrector refines them with earlier-loop results; all trained
  jointly. At 1.4B, **46% lower decoding latency** than a nine-loop vanilla model, with
  higher zero-shot accuracy [L]. The predictor/corrector are trained; not applicable.
- **Loop-PP** (arXiv 2611.30581): pipeline parallelism for depth-recurrent models across
  GPUs; rebuilds the 1F1B timetable for the cyclic stage graph, bit-identical to a
  single-stage reference. **12.7% higher throughput, 32.8% lower peak memory** on
  8B-60B MoE [L]. It is a multi-GPU system; on one GPU there is no second stage to
  overlap with.
- **LoopCD** (arXiv 2610.02185): training-free contrastive decoding. Contrast the final
  prediction with an earlier recurrent pass, in logit or hidden space; this lets you
  halve the number of loops while matching full-depth accuracy. Ouro-1.4B: 4 loops
  87.2 ms/token -> 2 loops 44.0 ms/token (0.51x), FLOPs -22.5% to -48.2% [L].
  **But the shipped oMLX 0.8.4 implementation is not a speedup**: it runs the normal 48
  visits, then rewinds to the prelude output and replays the 6 coda layers + head with
  `loop_pass=0`, adding ~6 visits (~0.19 GB dense + 0.64 GB KV + a head read = ~7.6 ms,
  +11%) [M, `autonomous-log.md` 00:43]. It is a quality method.
- **Universal Transformer** (arXiv 1807.03819): adaptive computation time per position;
  a 2019 architecture, no inference speed result at our scale [L]. Not a lever.

### 5.3 Projection and gate

| method | mechanism | legal on frozen GGUF? | measured | our projection |
|---|---|---|---|---|
| PLT | cross-loop parallel, shared KV, G-SWA | no (trained) | ~no extra latency vs standard | 0 |
| LoopFold | trained predictor + corrector | no (trained) | -46% latency at 9 loops | 0 |
| Loop-PP | multi-GPU cyclic pipeline | no (multi-GPU) | +12.7% throughput, -32.8% memory | 0 |
| LoopCD | contrast final vs earlier pass | yes, but quality-only | 2 loops 44 ms vs 4 loops 87 ms; shipped runtime +11% | 0 to -7.6 ms |

**The only legal gate** is a 2-pass + LoopCD-Hidden run on the 16K QA: does the
contrastive decode recover the +72.8% PPL of our measured 2-pass? The prior is bad
(our model is a trained 3-pass fixed point), so P(pass) ~0.05. If it passes, the saving
is one pass = 2.85 GB/pass = ~12.4 ms at 230 GB/s or ~17 ms at the measured mixed
rates; if it fails, close the family.

**No legal cross-token loop pipeline exists for this frozen model beyond the m=4 batch.**
That is the strict answer to the highest-value question.

---

## 6. KV at 500K on small VRAM

The measured KV is 4.66 GB/token at q4, read at 227-247 GB/s from VRAM. Host memory is
12.6 GB/s PCIe (measured), 18x slower. Any system that moves the KV to host and reads it
per token is therefore a capacity system, not a speed system.

### 6.1 ShadowKV (ICML 2025)

**Mechanism.** Store a low-rank key cache on the GPU; offload the value cache to the CPU;
use landmarks and outliers to select a small set of KV pairs and reconstruct them
on-the-fly for attention. The selection is accurate enough that the sparse KV approximates
full attention.

**Measured.** Up to **6x larger batch** and **3.04x throughput** over full attention on
an A100 for Llama-3.1-8B at **122K** context; no accuracy loss on RULER, LongBench and
NIAH [L, arXiv 2410.21465]. It is a throughput/batch result, not a single-stream 500K
latency result.

**Our term.** If the selected set is 2% of 4.66 GB = 93 MB, the host fetch is 7.4 ms;
if it is 10%, 37 ms; if it is full, 370 ms. The quality of the selection at 500K on our
model is unmeasured. Our own sparse selector is at 5.5% output error and QA 20/30
[M, `plan-50.md`], so the prior is bad.

### 6.2 InfiniGen (OSDI 2024)

**Mechanism.** Before layer l+1, run a partial rehearsal with the current layer's input
and part of the next layer's query weight/key cache to speculate which KV entries will
matter; prefetch only those from host memory. Skewing the weights offline makes the
speculation cheaper and more accurate.

**Measured.** **3.00x** over prior KV cache management methods, with substantially better
accuracy than eviction baselines [L, arXiv 2406.19707]. The baseline is an offloading
system; the KV is in host memory.

**Our term.** Same arithmetic as 6.1. If the speculation is perfect and selects 2%, the
fetch is 7.4 ms; but our KV is already in VRAM, so the only gain would be freeing VRAM
for weights. We have no weight-capacity problem at 5.10 GB. **Projection:** 0 ms; negative
if the KV actually moves.

### 6.3 CacheGen (SIGCOMM 2024)

**Mechanism.** Compress the KV cache into a compact bitstream with a learned encoder;
stream it over the network; adapt the encoding level to the available bandwidth.

**Measured.** **3.5-4.3x smaller KV**, **3.1-4.7x lower TTFT** including network and
compute, across four datasets and three models [L, arXiv 2310.07240]. It is a
context-loading/TTFT system, not a decode-loop system.

**Our term.** 0 ms; the KV is local and already read at VRAM speed.

### 6.4 KVSwap and paged KV

**KVSwap** (arXiv 2511.11907): disk-aware KV offloading for on-device inference;
**1.2x faster** at 16K/bs16 while using **11x less KV memory** [L]. **PagedAttention /
vLLM**: paged KV reduces fragmentation to <4% and enables 2-4x serving throughput, but
does not reduce the bytes read per token [L]. Both are capacity/throughput mechanisms.

### 6.5 The KV verdict

| system | mechanism | measured | our projection | verdict |
|---|---|---|---|---|
| ShadowKV | low-rank keys + value offload + sparse reconstruction | 6x batch, 3.04x throughput at 122K | 0; negative if host | capacity only |
| InfiniGen | next-layer KV speculation + prefetch | 3.00x over prior KV management | 0; negative if host | capacity only |
| CacheGen | KV compression/streaming | 3.5-4.3x smaller, 3.1-4.7x TTFT | 0 | TTFT only |
| KVSwap | disk-aware KV offload | 1.2x at 16K, 11x less memory | 0 | capacity only |
| PagedAttention | paged KV | <4% waste, 2-4x throughput | 0 | no byte cut |

**The useful KV mechanism at 500K is selection/compression in VRAM, not offload.** That
is already the sparse-KV track; it is quality-blocked at 5.5% error. No 2024-2026
offload system changes the 18x PCIe-vs-VRAM ratio. **Projection: 0 to -20 ms; P(pass)
0.05.** Do not spend a GPU slot on a full KV offload.

**Quality risk:** low if the full KV is kept (the offload is exact); high if a selector
is used, because the 500K selection error is the failure mode we already measured.
**Gate:** instrument host-read bytes/pass and p50. If host bytes exceed 5% of 4.66 GB,
the PCIe fetch is >18 ms and loses to the resident path; the gate is failed before QA.

---

## 7. Quantization: 1.5-1.8 bits on MoE without QAT and without BF16 originals

The constraint is strict: we have a **2.06-bit GGUF**, no BF16/FP16 originals, and no
training. The question is whether any 2025-2026 PTQ reaches 1.5-1.8 bits under those
conditions.

### 7.1 What exists

| method | bits | measured | needs originals? | needs training/calibration? | verdict for us |
|---|---:|---|---|---|---|
| **QTIP** (NeurIPS 2024) | 2.0-2.5 | Llama-2-7B 2.00 bpw **6.82-7.05 PPL vs 5.12** (+33-38%); Llama-3.2-1B 2.02 bpw **18.8 vs 10.0** | yes, FP16/BF16 | incoherence rotation + trellis fit | no originals; 2-bit already worse |
| **VPTQ** (EMNLP 2024) | 1.6-2.2 | 2-bit ~95% accuracy; 1.6-1.8x inference throughput | yes | calibration | no originals |
| **ScaleQ-1.58** (2026) | 1.58 | ternary PTQ with CAT-Q/AYOT; MoE 1.7B-235B; strong reasoning retention | yes | learned group scales/thresholds (PTQ optimization) | no originals; not QAT-free in the strict sense |
| **IQ1_S / IQ1_M** (llama.cpp) | 1.56 / 1.75 | the low-bit GGUF formats; quality is model-dependent and degrades at 1.5 bits | yes, from FP16 | no | re-quantizing a 2.06-bit GGUF is a second lossy pass |
| **Bonsai 2** (PrismML 2026) | 1.76 | 98.2% of Qwen3.8 27B; 143 tok/s on 5090 | yes | **QAT** | excluded |
| **BitNet b1.58** | 1.58 | trained ternary from scratch | yes | **QAT** | excluded |

### 7.2 The answer

**No published method reaches 1.5-1.8 bits on MoE without QAT and without BF16/FP16
originals.** Every method above needs the full-precision weights to fit its rotation,
codebook, trellis or calibration; the 2.06-bit GGUF has already discarded the
information they would use. Re-quantizing the dequantized 2.06-bit weights to IQ1_S is a
cascade of two lossy maps; there is no paper claiming it passes a +2% PPL gate, and the
one local data point we have (2-bit KV -> 23.6% output error) is the same failure mode
[M, `plan-50.md`].

If a 1.5-bit format did exist, the saving is **0.7 GB per m=1 token** (2.81 -> 2.1 GB)
= 5 ms at 140 GB/s. At m=4 the pass reads 4.02 GB of weights, so a 25% cut is 1.0 GB =
7.1 ms at 140 GB/s. That is 10% of the 73 ms pass, not the 21 ms needed for 52.
**Projection: 7 ms, P(pass) 0.02.** The gate is a 1-hour CPU PPL on dequantized
IQ2 -> IQ1_S; expect fail, but it is cheap enough to close with a number.

---

## 8. Ranked list and why the order is what it is

The ranking uses the 443 ms pass as the baseline and the gate-day score
`ms x P / gate_days`. The top method is the only one that changes the 4x re-read; the
next full method is 17x smaller on the ship score. That gap is the finding.

| rank | method | ms saved | P | gate d | ship d | gate score | ship score | why |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | m=4 union batched verify | 370 | 0.55 | 2 | 6 | 101.8 | 33.9 | removes 4x weights, 4x KV, 384 GEMVs |
| 2 | 4-query split-K attention | 70 | 0.55 | 1 | 3 | 38.5 | 12.8 | component of #1; KV read once |
| 3 | Expert prefetch/hot cache | 6 | 0.65 | 0.5 | 2 | 7.8 | 2.0 | hides the 9-16 ms cold gather |
| 4 | MoE-Spec/AcceptMoE/EcoSpec | 4 | 0.55 | 0.5 | 2 | 4.4 | 1.1 | caps the 19.29 union at 15 |
| 5 | ExFold | 7 | 0.45 | 1 | 3 | 3.2 | 1.1 | folds to ~10 experts at 99% quality |
| 6 | Expert tail skip K=6 | 3.3 | 0.30 | 0.25 | 1 | 4.0 | 1.0 | real router tail, one CPU gate |
| 7 | TENP gate/up 25% | 2.3 | 0.30 | 0.5 | 5 | 1.4 | 0.14 | row deletion, CPU gate |
| 8 | WINA 5% blocks | 0.6 | 0.20 | 0.25 | 10 | 0.5 | 0.01 | 5.4x block penalty already measured |
| 9 | LoopCD 2-pass | 12.4 gross | 0.05 | 1 | 2 | 0.6 | 0.3 | shipped runtime +11%; 2-pass PPL +72.8% |
| 10 | 1.5-1.8-bit PTQ | 7 | 0.02 | 0.25 | 5 | 0.6 | 0.03 | no method without originals/QAT |
| 11 | KV offload/compression | -10 to 0 | 0.05 | 1 | 3 | negative | negative | 18x PCIe gap |
| 12 | Layer/weight streaming | -150 | 0.01 | 0 | 0 | negative | negative | 2.81 GB/token over PCIe = 223 ms |
| 13 | CPU expert compute | -100 | 0.05 | 1 | 2 | negative | negative | 64 GFLOP/pass at 0.4 TFLOP/s |
| 14 | PowerInfer | 0 | 0.05 | 0.5 | 2 | 0 | 0 | SiLU + block penalty |
| 15 | Bonsai 1.76-bit | 0 available | 0.00 | - | - | 0 | 0 | QAT |

**Do not sum ranks 1 and 2.** Rank 2 is a kernel inside rank 1. Rank 3-5 compose with
rank 1 but are small; rank 6-8 compose with everything.

### 8.1 The component ladder for rank 1

The rows4 total is measured. The per-term split is arithmetic from the m=1 term table,
not a phase capture of the 443 ms run, so treat it as [A]/[P].

| term | m=1 [M] | 4x rows [A] | union pass [P] | saving [A] |
|---|---:|---:|---:|---:|
| attention | 24.5 | 98.0 | 25.0 | 73.0 |
| FFN control | 12.0 | 48.0 | 12.0 | 36.0 |
| dense/loop | 11.9 | 47.6 | 12.1 | 35.5 |
| experts | 10.4 | 41.6 | 14.8 | 26.8 |
| head | 2.0 | 8.0 | 2.0 | 6.0 |
| copies | 3.3 | 13.2 | 3.3 | 9.9 |
| norms | 0.7 | 2.8 | 0.9 | 1.9 |
| residual | 2.2 | 8.8 | 2.2 | 6.6 |
| **term subtotal** | **67.0** | **268.0** | **72.3** | **195.7** |
| 4x dispatch extra | - | 175.0 | 0 | 175.0 |
| **total** | - | **443.0 [M]** | **72.3 [P]** | **370.7** |

The first four rows are the method (read once, four rows); the dispatch row is the
single-command-buffer effect. The stack after this table (control -8.6, barriers -4,
head -1.4, gather -2, attention floor -5) takes 72.3 to ~52. The fused-attention -4.6
is already inside the attention row; do not subtract it twice.

---

## 9. The single method for 443 -> 52

**The single method is the m=4 batched verify with expert union and 4-query attention.**
It is the only method in the survey that removes the 4x weight and KV re-read and the
384 GEMVs. It projects **443 -> ~73 ms [P]**, not 52. The last 21 ms is the already
measured/queued stack:

```
73 ms  union + 4-query pass [P]
-8.6   control fast path [M, QA 9/10]
-4.0   barriers 1,915 -> ~800 [M/A]
-1.4   head candidate list [P]
-2.0   expert gather consolidation [P]
=57.0
-5.0   attention hits the 22.7 ms KV-bound floor, not 27.7 [P]
=52.0  before the drafter
```

The fused-attention -4.6 ms is **already inside** the 73's attention row (5.23 GB read
once vs 6.08 GB two-pass); do not subtract it twice. The 5 ms attention row is the
difference between the 27.7 ms used in the 73's central case and the 22.7 ms pure KV
read at 230 GB/s.

At 52.0 ms and 2.59 tokens/pass, that is **49.8 tok/s**. So even the full stack is at the
edge; the drafter's acceptance is the other multiplier. The measured copy drafter is
1.46 tokens/pass, which gives 28.1 tok/s at 52.0 ms; the 2.59 tokens/pass is the
parent's projection, not a vendor tokens/pass. The DFlash 2 vendor claim is a **2.59x
speedup** (1.90x plain), so the acceptance has to be measured on this model at 500K.
**The 50 tok/s claim is as much a drafter claim as a kernel claim.**

**Strict answer:** no single method takes 443 to <=52. The union schedule takes 443 to
~73 and is necessary; 52 is a stack of the union plus the control fast path plus the
attention floor. If only one thing is built next, build the union; it is the only one
that changes the 6.7x.

---

## 10. Negative results and what not to port

| family | why it does not help the 443 pass | what is still useful |
|---|---|---|
| Layer/weight streaming (AirLLM, -ngl) | 2.81 GB/token over PCIe = 223 ms; disk = 401 ms | prefetch overlap only |
| Full KV offload (ShadowKV, InfiniGen) | 4.66 GB over PCIe = 370 ms; 18x slower than VRAM | selection metadata, not the offload |
| CPU expert compute (KTransformers, Fiddler) | i7-8700 ~0.4 TFLOP/s; 64 GFLOP/pass = 160 ms | crossover rule for a future AMX box |
| PowerInfer hot/cold neurons | SiLU MoE; block granularity 5.4x penalty | none at 2.06 bits |
| 1.5-1.8-bit PTQ | no method without BF16 originals/QAT | rotation/group scales as representation ideas |
| LoopCD as a speed method | shipped runtime adds 6 visits, +11%; 2-pass PPL +72.8% | contrastive quality if a 2-pass student is ever trained |
| Cross-token loop pipeline | frozen model has no token t+1 before token t's head | batching the 4 drafts (rank 1) |
| Bonsai 1.76-bit | QAT; not a post-hoc format | target representation, not a port |

**What to port from the survey, in order:** grouped GEMM / expert union; 4-query
split-K attention; 4-accumulator dense GEMV; 4-row head; expert prefetch; a union cap
(MoE-Spec/AcceptMoE) or folding (ExFold) only after the union is exact.

---

## 11. Gates, in the order they should run

1. **G1 exactness (1 GPU run, ~5 s decode).** Run the m=4 path greedy on 64 tokens at
   srv30 and diff the ids against `results/raw/serve-500k/run.jsonl`. Pass: 64/64
   identical. This catches the split-K per-query bound, tau/rel-bias and conv history
   repair. No approximation is allowed here.
2. **G2 pass cost (1 GPU run, 64 passes).** p50 <=60 ms; record the four term slopes
   (attention, control, experts, dense) so the next decision has a table, not a total.
3. **G3 e2e (1 GPU run).** >=20 tok/s at the measured 1.46 tokens/pass; if G2 passes and
   G3 misses, the loss is the loop machinery, not the kernel.
4. **G4 union cap (CPU + 1 GPU QA).** MoE-Spec/AcceptMoE cap at 15; 16K QA three seeds
   >=9/10 and not below dense on any seed. Only then ship.
5. **G5 ExFold (CPU calibration + GPU QA).** Fold to 10 experts; 16K QA; require >=99%
   of dense average and no seed below 9/10. High risk on 2-bit.
6. **G6 prefetch (instrumented run).** Cold bytes/pass and exposed gather time; target
   <=2 ms.
7. **G7 tail/neuron/block (CPU PPL, ~1 hour each).** Top-6 router, 25% gate/up rows,
   5% blocks; only ship at <=+2% PPL.
8. **G8 LoopCD (CPU/GPU logits).** 2-pass + LoopCD-Hidden; if 16K QA <9/10, close.

---

## 12. Sources

**MoE offload/serving**
- KTransformers, SOSP 2025, DOI 10.1145/3731569.3764843; docs:
  https://github.com/kvcache-ai/ktransformers/blob/main/doc%2Fen%2FDeepseekR1_V3_tutorial.md
- KTransformers reproduction: https://thakicloud.com/tech-blog/en/llmops/ktransformers-moe-offload-28x-validation/
- PowerInfer, SOSP 2024, arXiv:2312.12456, https://arxiv.org/html/2312.12456
- MoE-Infinity, arXiv:2401.14361, https://arxiv.org/html/2401.14361v2
- Fiddler, ICLR 2025, arXiv:2402.07033, https://arxiv.org/abs/2402.07033
- ExpertFlow 2024, arXiv:2410.17954; ExpertFlow 2025, arXiv:2510.26730
- Mixtral-offloading, arXiv:2312.17238, https://arxiv.org/html/2312.17238
- DeepSpeed-Inference, arXiv:2207.00032; DeepSpeed-MoE, arXiv:2201.05596

**Layer/weight streaming**
- AirLLM, https://github.com/lyogavin/airllm and
  https://huggingface.co/blog/lyogavin/airllm; measured:
  https://rockytested.com/reviews/lyogavin-airllm/
- FlexGen, ICML 2023, arXiv:2303.06865, https://arxiv.org/html/2303.06865
- llama.cpp -ngl partial offload: https://localllm.in/blog/ollama-vram-requirements-for-local-llms
- PrismML Bonsai 2 27B, https://prismml.com/news/bonsai-2-27b

**Batch/expert union**
- MegaBlocks, MLSys 2023, arXiv:2211.15841
- DeepSpeed-MoE, arXiv:2201.05596
- Grouped GEMM kernel study, 2026, https://vidyal.ai/blog/moe-kernels/
- MoE-Spec, arXiv:2602.16052, https://arxiv.org/abs/2602.16052
- AcceptMoE, arXiv:2608.02989, https://arxiv.org/abs/2608.02989
- EcoSpec, arXiv:2607.12696, https://arxiv.org/abs/2607.12696
- ExFold, arXiv:2608.24938, https://arxiv.org/abs/2608.24938

**Loop/recursive depth**
- Loop-reuse proof, `docs/loop-reuse.md`
- PLT, arXiv:2510.24824, https://arxiv.org/abs/2510.24824
- LoopFold, arXiv:2610.35556, https://arxiv.org/abs/2610.35556
- Loop-PP, arXiv:2611.30581, https://arxiv.org/abs/2611.30581
- LoopCD, arXiv:2610.02185, https://arxiv.org/abs/2610.02185
- Universal Transformer, arXiv:1807.03819

**KV at 500K**
- ShadowKV, ICML 2025, arXiv:2410.21465, https://arxiv.org/abs/2410.21465
- InfiniGen, OSDI 2024, arXiv:2406.19707, https://arxiv.org/abs/2406.19707
- CacheGen, SIGCOMM 2024, arXiv:2310.07240
- KVSwap, arXiv:2511.11907
- Existing KV survey: `docs/lit-kv-2026.md`

**Quantization**
- QTIP, NeurIPS 2024, arXiv:2406.11235, https://arxiv.org/html/2406.11235v1
- VPTQ, EMNLP 2024, https://aclanthology.org/2024.emnlp-main.467.pdf
- ScaleQ-1.58, arXiv:2608.01078, https://arxiv.org/html/2608.01078v1
- IQ1_S/IQ1_M, llama.cpp quant types; Bonsai 2, https://prismml.com/news/bonsai-2-27b

**Our measured artifacts**
- `docs/spec-verify.md` (443 ms pass, 73 ms design, union 19.29, 26-slot fit)
- `docs/plan-50.md` (8.35 GB/token, 2.81 weights, 4.66 KV, 140-142 GB/s)
- `docs/loop-reuse.md` (pass barrier, 690 MB/pass, KV 1.15 GB/pass)
- `docs/weight-bytes-2026.md` (K=6, WINA, TENP, head, quantization screen)
- `docs/autonomous-log.md` 00:40 and 00:43 (443 ms, 206 mismatches, LoopCD +11%)

---

## 13. Honesty notes

- The 443 ms pass is **measured but incorrect**. It is used as a cost baseline, not as
  evidence that the path works. The 73 ms is a **projection** from the term table, not a
  measurement.
- The 370 ms saving is the difference of two numbers with different uncertainty: 443 [M]
  and 73 [P]. The component ladder in 8.1 is the honest decomposition; the total is
  robust to the exact split because the rows4 path is 6.7x a plain token by measurement.
- The literature numbers are on 16-bit or 4-bit MoE models, A100/H100/4090 hardware, and
  batch sizes from 1 to 144. None is a 2.06-bit 26B looped model at 500K on a 10 GB
  RX 6700. The mechanisms port; the ratios do not.
- The P(pass) values are **[P]**, not measurements. The gates in section 11 are designed
  to replace them with numbers.
- No GPU binary was launched, no cargo build was run, and no `-O3` was used. This is a
  web/methodology survey, not an engine result.
