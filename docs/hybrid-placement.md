# Hybrid placement and MoE expert residency for single-request decode

Date: 2026-12-04. Literature/repository synthesis only; **no GPU run**. Labels:
[L] external reported result, [M] repository measurement, [A] arithmetic/inference,
[P] projection. External results are not RX 6700 predictions.

## Decision in one page

The target is single-request, 500K decode on an RX 6700 10 GB, DDR4 16 GB,
i7-8700 (AVX2, no AMX). The current evidence is split across configurations:
the project’s 500K route trace measured **8.70 GB/token at 57 ms, 17.0 tok/s**
[M, `docs/plan-50.md` Wake 11], while the later controlled context sweep reports
a **101 ms base** and 118 ms at 500K [M, autonomous-log 2026-12-03 23:00].
Use 57 ms as the named historical reference, not as the current binary’s
baseline. A separate supplied early baseline was 7.9 GB and 26B total/5.4B
active; those figures are not interchangeable with the later 8.70 GB row.

The binding deployment question is which bytes must be read from VRAM each
token. Moving a weight to host RAM is not itself a speedup: if every token must
copy it over PCIe, it replaces a 140–152 GB/s VRAM read with a much slower link.
MoE experts are the exception because only selected experts are needed per
token. Keep dense/shared/attention/KV resident; put cold routed experts in
system RAM; retain a trace-ranked GPU expert cache; prefetch only likely
near-future misses and measure exposed transfer time. This changes *where*
weights are resident, not active bytes/token, unless routes hit the cache and
avoid host transfers. The project already has the foundation: 5.0 GiB expert
bank, 26-slot/layer tail, 3.73 GB host expert store, and host-heap correction
(`docs/expert-pin.md`).

### Ranked ports

Rank uses direct applicability and low-cost falsifiability, not vendor speedup.

| Rank | Port | Why it fits | Expected effect on bytes/token | Pre-registered gate |
|---:|---|---|---|---|
| 1 | Refit the resident expert pin using marginal tail-miss value on the actual served sampler; keep the 26-slot LRU tail. | Local trace/simulator already match measured hit/cold bytes within 0.15 pp; no router or quality change. | Does not lower model’s active bytes; lowers *host/PCIe* bytes from 27.34 to 9.95 MB/token in the measured A/B (17.39 MB less, 1.38 ms at measured 12.6 GB/s) [M]. | Replay held-out prompts first: <=15 MB cold/token. Then GPU A/B: same ids, p50 improvement >=1.0 ms, no allocation spill, record current binary hash. Command: `python scripts/expert-pin.py --trace results/raw/expert-pin/baseline-sampled.trace --per-bytes-log results/raw/expert-pin/baseline-sampled.err --old-plan fixtures/serve-500k-expert-plan.txt --bank-gib 5.0 --tail 26 --holdout-q 2 --mode marginal --order raw --out-plan fixtures/serve-500k-sampled-expert-plan.txt --out-json results/raw/expert-pin/manifest.json --sweep --sweep-holdout`; GPU arms: `powershell -ExecutionPolicy Bypass -File scripts/expert-pin-run.ps1 -Stage baseline -BankGiB 5.0` then `... -Stage new -BankGiB 5.0`. |
| 2 | Rebalance the same VRAM budget by borrowing memory from non-critical temporary allocations for a larger shared expert cache, rather than uniformly adding pinned experts. Retain host copy as miss path. | Cache hits avoid PCIe fetch; project data shows 5.25 GiB instead of 5.0 buys only 3.3 MB/token (0.26 ms), so first target is *allocation efficiency*, not blindly growing cache. | Host-transfer bytes fall on hits; model’s active weight bytes do not. Only gains if cache miss coverage increases and cache stays on the device heap. | Sweep 4.75/5.0/5.25 GiB under fixed model/context; require >=1.0 ms p50 gain per added GiB, exact ids, and >=1.5 GiB device headroom. Reject any cell with host spill or paging. Use `scripts/serve-500k-run.ps1` with each plan/config; report bank, device/host heap, cache hit, cold MB/token, p50/p95. |
| 3 | Asynchronous, request-conditioned prefetch into a bounded staging ring; schedule by marginal miss probability × expert bytes and overlap only with independent GPU work. Do not prefetch the union indiscriminately. | MoE-Infinity/ExpertFlow show prediction and cache policy can matter, but the project’s own predictors had only 24–30% recall on cache misses; its tested 16 MiB staging is already bounded. | Same bytes if transfer still occurs; reduces *exposed* transfer latency, not traffic. Over-prefetch can increase bytes. | On the held-out 500K route trace, require >=80% recall among misses with <=10% extra bytes; then instrument one GPU A/B and require exposed gather <=2 ms/pass with no p50 regression. CPU gate command: `python scripts/expert_prefetch_sim.py --help`; use the documented CLI in `docs/expert-prefetch.md` for trace/cache replay. GPU follow-up uses `scripts/serve-500k-run.ps1`. |

**Cheapest experiment:** CPU-only rerun of the expert pin’s held-out replay and
cache-size sweep (rank 1). It costs no GPU slot and has an existing simulator,
real measured hit-rate validation, and a concrete 15 MB/token gate. The current
bank already reaches 98.51% held-out hit rate at 5 GiB; the realistic upside at
that size is ~1–2 ms, not the old multi-ms assumption. Larger gains require a
different representation/schedule, not claiming a capacity result as speed.

## CPU-only held-out residency replay (2026-12-04)

**Pre-registered gate, before observing this replay:** cold traffic <=15 MB per
decode token at a cache size that fits alongside the 2.62 GB 500K KV on the
10 GB card, with no device-heap spill. This is a residency/traffic gate, not an
end-to-end speed claim.

**Data and method [M].** Replayed the real 500K top-8 route trace
`results/raw/expert-pin/baseline-sampled.trace` (checkpoint c30, sampled
temperature 0.6): 1,273 forwards, 1,032 decode forwards, 48 visits × 8 routes
per decode token. Fit questions 0–5 (774 decode tokens); held out whole
questions 6–7 (258 decode tokens). LRU is byte-capacity, global over
(physical-layer, expert), warmed by fit routes in order. Static pin ranks those
same fit routes by total selected mass, then pins entries until the same byte
capacity; no LRU tail. Each miss is charged the exact per-layer expert bytes in
`baseline-sampled.err`. Trace SHA-256:
`133c2cad1dcb871d01f3099b4b5f6cbdb08240e7cb06bf73c5ba9a42721e2129`.
Reproduction: `python scripts/expert_residency_replay.py --trace
results/raw/expert-pin/baseline-sampled.trace --per-bytes-log
results/raw/expert-pin/baseline-sampled.err --holdout-questions 2 --out
results/raw/expert-residency/replay.json`.

| Cache capacity | Policy | Held-out hit rate | Cold MB/decode token | Gate |
|---:|---|---:|---:|---|
| 2 GiB | Global LRU, warmed on fit | 83.21% | 154.451 | Fail |
| 2 GiB | Highest-mass static pin | 79.31% | 189.692 | Fail |
| 3 GiB | Global LRU, warmed on fit | 90.80% | 84.221 | Fail |
| 3 GiB | Highest-mass static pin | 89.51% | 97.538 | Fail |
| 4 GiB | Global LRU, warmed on fit | 95.90% | 37.801 | Fail |
| 4 GiB | Highest-mass static pin | 95.51% | 42.412 | Fail |
| 5 GiB | Global LRU, warmed on fit | **98.80%** | **11.245** | **Pass** |
| 5 GiB | Highest-mass static pin | 98.40% | 15.633 | Fail |

The static-mass-only policy is 4.388 MB/token worse than LRU at 5 GiB;
retain an LRU tail instead of pinning the entire capacity by popularity.
For context, the project’s measured cold traffic in the context sweep is about
10.2–16.0 MB/token [M, supplied project comparison], and the 4-row expert-union
reference is 88.7 MB/pass [M, supplied project comparison]. They have different
forward shapes/units; the latter is 22.175 MB per row if evenly attributed,
not a single-token baseline. The held-out 5 GiB LRU result meets the 15 MB gate
and is within the context-sweep range.

**Fit / spill verdict [M/A].** The current 5.0 GiB expert bank is 5.363 GB
device-local; the measured 500K chain is 3.69 GB (including 2.62 GB KV) and the
score plane is about 0.05 GB. Estimated device-local total is therefore about
9.10 GB against approximately 9.4 GB usable, leaving roughly 0.30 GB. The
5.0-GiB/26-tail configuration was built and ran at 500K, with the 3.73 GB
unpinned expert store on system RAM (`docs/expert-pin.md`). **It fits; no heap
spill was reported at this configuration.** The 5 GiB replay capacity is the
closest tested point and passes under LRU. Keep the 5 GiB bank and LRU tail;
do not add a larger pin or prefetch. This closes the current hybrid-residency
track at 11.245 MB/token, without claiming that CPU replay proves GPU speed.

Only the sampled 500K route trace has the full top-8/48-visit format needed for
this exact replay. The old 32K MCT1 trace and logits/taps are not substituted:
they do not represent the 500K served routing sequence.

## Evidence ledger (15 distinct systems/sources)

Rates below retain the source metric and workload. “Capacity” means VRAM use
falls but no same-workload decode-byte reduction is established. “Traffic” means
some repeated host transfer is avoided; it still does not reduce mathematical
active bytes. [L] values are system-reported.

| # | Source and evidence | Mechanism / measured result / regime | Bytes/token: lower or capacity only? | Port implication |
|---:|---|---|---|---|
| 1 | [Paged Experts / SGLang, 2026-12-02](https://www.lmsys.org/blog/2026-12-02-paged-experts) | [L] RTX 5070 Ti 16 GB, 62 GB DDR5, Qwen3-30B GPTQ: 241.5 tok/s, one request, 91/128 experts resident; Qwen3-Next-80B NVFP4: 116.2 tok/s, one request, 99/512 resident. GPU page fault copies a missing expert; GPU computes all experts. | Avoids transfers for resident experts; active model bytes/math unchanged. | Closest modern analogue for residency planning; model and GPU are substantially different. |
| 2 | [llama.cpp PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887) | [L] Qwen3.8-Flash-Next, RTX 4090/5090: 25.0→39.4 / 30.8→54.5 tok/s with mixed layer+cache config; cache-only 40.7 / 67.8 tok/s; one slot. | Traffic falls via GPU cache; 72–89% hit rates reported. | Cache model and cross-layer pooling; local hit/bytes counters are better gate than raw t/s. |
| 3 | [llama.cpp PR #27861](https://github.com/ggml-org/llama.cpp/pull/27861) | [L] RTX 4090: 8.2 tok/s cache off→12–13 at 128 slots, 17.4–17.8 at 256, 18.9–19.1 at 280; host-offloaded Qwen3.8-Flash-Next, one slot. | Avoids repeated H2D transfers on hits; no reduction in selected expert math. | Direct evidence cache capacity can speed batch-1 decode when PCIe misses are binding; cache spill reverses it. |
| 4 | [Independent T4 MoE-cache run](https://inferprice.pages.dev/articles/llama-cpp-moe-expert-cache) | [L] 16 GB Tesla T4, Qwen3-30B-A3B: 22.6→43.2 tok/s with 10,000 MiB cache, one request. | Transfer bytes reduced by hit residency; not active bytes. | Validate the hit-rate/VRAM cliff locally, not the advertised multiplier. |
| 5 | [llama.cpp cache test, GLM-5.3-Flash](https://kimono-oyaji.com/en/llama-cpp-moe-cache-glm53-flash-rtx5060ti-en/) | [L] RTX 5060 Ti 16 GB, 122 GiB host RAM, PCIe 4 x4: cache-off 17.846 tok/s; cache 2.2/4.4/6.6 GB: 2.774/3.943/4.428 tok/s. | Cache increases resident bytes, but measured speed falls vs baseline; occupancy/cpu-execution path differs. | Negative control: cache can be slower; demand path and baseline placement matter. |
| 6 | [Project expert pin](docs/expert-pin.md) | [M] RX 6700, 5 GiB/26-tail bank: 96.95% hit, 27.34 MB cold/token, 85.8 ms; marginal pin 98.99%, 9.95 MB, 84.0 ms. Answer IDs match on 8 prompts. | Host-transfer bytes fall 17.39 MB/token; mathematical bytes unchanged. | Rank-1 port; clean baseline remains caveated because baseline had trace instrumentation. |
| 7 | [Project expert prefetch/cache replay](docs/expert-prefetch.md) | [M] CPU trace replay: 3.5 GiB static pin + 0.44 GiB LRU + 64 MiB staging → 16.4 MB/token; pure static 4 GiB 32.0 MB; pure LRU 22.6 MB. | Predicted cold traffic falls; this is replay, not end-to-end decode. | Prefer marginal-value pin plus tail; predictors miss 70%+ of actual cache misses. |
| 8 | [MoE-Infinity](https://arxiv.org/html/2401.14361v3) | [L] A5000 24 GB / PCIe 4, DeepSeek-V2-Lite: 155 ms TPOT vs vLLM 485 ms; single-request decode; request-level activation maps guide prefetch/replacement. | Avoids incorrect/redundant transfers; active expert bytes unchanged. | Request-specific prediction may complement our static pin; not global popularity alone. |
| 9 | [ExpertFlow 2024](https://arxiv.org/html/2410.17954) | [L] Single-GPU tests report up to 10× throughput and up to 93.72% lower GPU memory; routing predictor + token scheduling + cache. Best results include batches up to 16. | Mostly capacity and batching; throughput result not a pure single-request decode claim. | Borrow cross-layer route prediction only after single-stream trace gate. |
| 10 | [ExpertFlow 2025](https://arxiv.org/html/2510.26730) | [L] Adaptive prefetch horizon and two-tier cache; reports <0.1% of baseline stall time / ~98.5% reduction across evaluated workloads. | Hides misses; does not claim lower model active bytes. | Adaptive horizon is a candidate, but project predictor recall must first improve. |
| 11 | [FineMoE, EuroSys 2026](https://dl.acm.org/doi/10.1145/3767295.3769319) | [L] Six-GPU testbed; 47% lower latency and 39% higher expert hit rate than state of art, prompt semantic hints + fine-grained prefetch/cache. | Avoids host transfer on hits; mult-GPU result, no directly transferable tok/s. | Semantic hints may inform prompt-conditioned initial pin, but likely overkill for this single-request gate. |
| 12 | [PRED-MoE, SIGCOMM 2026 poster](https://dl.acm.org/doi/10.1145/3789240.3830285) | [L] Qwen3-30B-A3B/MMLU-Pro; up to 3.02× TPOT improvement vs HuggingFace and vLLM via prediction and eviction. | Reduces exposed/extra transfers, not active bytes; max result is workload-specific. | Include near-future activation likelihood in eviction score, not just LRU. |
| 13 | [PSR, arXiv 2610.34721](https://arxiv.org/html/2610.34721) | [L] OLMoE-1B-7B, RTX 4090, 50%/25% resident: 2.2–2.3× faster than exact routing+LRU in teacher-forced batch-1 decode; quality shifts +0.1/+0.5 average points, greedy lead workload-dependent. | Changes routing; potentially fewer cold bytes, but not exact target-model execution. | Do not port routing bias to this frozen model; useful for future model/router architecture only. |
| 14 | [FluxMoE, 2026](https://arxiv.org/html/2604.02715) | [L] Up to 7.2× vLLM throughput / 79% lower TPOT for GLM-4.5, and 4.3× KTransformers throughput for Mixtral when vLLM cannot fit; compressed GPU backend + paging. Workloads include batch/configuration sweeps. | Compression changes stored bytes; paging moves cold experts. Speed combines representation and residency. | Consider only if lossless compression+decompression beats PCIe and maintains exact outputs. |
| 15 | [HeteroMoE, 2026](https://arxiv.org/html/2611.40668v1) | [L] DeepSeek-R1: 1.45–4.40× over strongest baseline on H100 and 1.16–3.86× on A6000; online activation-aware CPU/GPU partition, AVX-512 VNNI. | Residency/execution assignment; no universal byte/token reduction. | CPU split depends on strong AVX-512 and calibrated path costs; not a port to i7-8700 AVX2. |
| 16 | [KTransformers, SOSP 2025](https://dl.acm.org/doi/10.1145/3731569.3764843) | [L] RTX 4090D + dual Xeon Gold 6454S/1 TB DDR5, DeepSeek-V3/R1: 13.69 tok/s (selective 6 experts) vs 4.51 baseline; exact 8-expert 11.26 tok/s. AMX INT4 and expert deferral. | Host-executed experts avoid GPU expert weight traffic; active bytes are not lower; 6-expert result changes computation. | AMX-only/CPU-heavy result: do not project onto AVX2 i7-8700. |
| 17 | [Fiddler, ICLR 2025](https://arxiv.org/abs/2402.07033) | [L] RTX 6000/L4 with Xeon, uncompressed Mixtral-8x7B: 1.26× single-batch, 1.30× long-prefill, 11.57× beam-search vs differing baselines; CPU computes some experts, GPU holds popular experts. | Avoids copying cold expert weights by copying activations instead; arithmetic unchanged. | Useful CPU/GPU crossover abstraction, but CPU kernels require AVX-512 and do not fit our CPU. |
| 18 | [Mixtral-Offloading](https://arxiv.org/abs/2312.17238) | [L] T4 16 GB / RTX 3060 12 GB / 3080 Mobile / A100: 2.09–3.06 tok/s with 2-bit experts; LRU + speculative prefetch, single-request/mixed setup. | Lower precision reduces bytes; paging/cache avoids some uploads. | Prefetch only the trace-supported miss subset; beware precision confound. |
| 19 | [MoE-Balance, DAC 2026](https://repository.essex.ac.uk/43157/1/MoEBalance-Tiantian_Lin-DAC26.pdf) | [L] Hybrid scheduling reports 33.5× over MoE-Infinity, 2.3× AdapMoE, 3.7× Fiddler, 1.6× HybriMoE; large server testbed and throughput includes generation workload. | Better placement/scheduling; does not establish per-token active-byte reduction. | Evidence for online route-aware CPU/GPU choice; hardware mismatch is large. |
| 20 | [FlexGen, ICML 2023](https://proceedings.mlr.press/v202/sheng23a.html) | [L] OPT-175B on T4 16 GB + 208 GB RAM + SSD: 0.69 tok/s at batch 1 and 1 tok/s at effective batch 144 (paper’s optimized result). Zig-zag scheduling and joint memory placement. | Batching amortizes weight reads; not a single-request speedup from offload. | Explicitly batch-throughput evidence; apply its placement cost model, not its headline tok/s. |
| 21 | [AirLLM measured review](https://rockytested.com/reviews/lyogavin-airllm/) | [L] Llama-2-72B BF16 under 4 GB cap: 63.9 seconds/token, ~136 GB read/token. Layer stream + prefetch. | Reads essentially full model each token; capacity only and very slow decode. | Reject layer-wise streaming for the hot path; use only async overlap concept. |
| 22 | [llama.cpp -ngl partial offload field comparison](https://localllm.in/blog/ollama-vram-requirements-for-local-llms) | [L] RTX 4060 Qwen-class: full GPU 40.58 tok/s vs 70/30 GPU/CPU 10–15 tok/s, manual partial 8.62 tok/s. Not an MoE cache control. | Moves weights to a slower execution path; bytes/token do not fall. | Capacity-only baseline; keep per-token weights on GPU when possible. |
| 23 | [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) | [L] Up to 7.3× reported over PyTorch in distributed MoE settings; grouped GEMM, expert parallelism and all-to-all. Not single-request RX-class hardware. | Grouping amortizes reads for multiple rows; no single-row active-byte saving. | Relevant to m>1/speculative union only, not m=1 residency. |
| 24 | [PowerInfer, SOSP 2024](https://arxiv.org/html/2312.12456) | [L] RTX 4090/i9-13900K: 8.32 tok/s average, 16.06 peak FP16; INT4 13.20 average, 29.08 peak. Hot neurons GPU/cold CPU; SiLU speedup only 1.5–1.7×. | Skips inactive neuron bytes if sparsity is exploitable; differs from complete expert routing. | Project block-granularity penalty makes this a different sparsity representation, not an immediate cache port. |
| 25 | [MoE-CORE, 2026](https://arxiv.org/pdf/2610.01950) | [L] Expert hit/prefetch and approximate expert substitution; DeepSeek-V4-Flash/GLM-5.2 W4A8C8 tables report TPOT differences, with effective expert availability 92.43%→99.972% under substitution. Specialized NPU. | Substitution reduces demand-transfer stalls but changes expert math. | No approximate substitution in this exactness-sensitive runtime; borrow miss-path accounting only. |

## Interpretation and controls

- **Bytes/token vs capacity:** Cache hits reduce slow-tier bytes transferred, but
  do not reduce the model’s active expert bytes. Full-model streaming/offload is
  capacity-only and can worsen latency. Batching can reduce bytes *per row*,
  but batch throughput must not be reported as single-request decode.
- **AMX-only:** KTransformers’ strongest CPU-expert results depend on AMX-class
  Xeons; they are not applicable to the i7-8700. Fiddler/HeteroMoE likewise
  assume AVX-512-class CPU kernels in reported configurations.
- **Batch-throughput:** FlexGen, ExpertFlow’s high-batch results, DeepSpeed-MoE
  and several multi-GPU works do not establish single-stream decode gains.
- **Do not transfer headline multipliers:** cited systems vary model, quant,
  context, PCIe generation, RAM bandwidth, cache size, batch, and baseline.
- Project’s expert cache already has measured end-to-end evidence, while the
  500K controlled sweep shows a separate 101 ms current-binary base. The pin’s
  1.75 ms A/B cannot be claimed to fix that larger discrepancy.

## Sources not already enumerated in the project’s low-VRAM survey

The recent additions here are Paged Experts (2026-12-02), llama.cpp PR #29887
(2026), the independent T4 cache run, FineMoE EuroSys 2026, PRED-MoE SIGCOMM
2026, PSR (2026), FluxMoE (2026), HeteroMoE (2026), MoE-Balance DAC 2026,
MoE-CORE (2026), and the project’s own expert-pin A/B. They supplement rather
than overwrite `docs/lowvram-methods-2026.md`.
