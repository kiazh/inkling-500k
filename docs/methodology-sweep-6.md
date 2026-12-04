# Methodology sweep 6 — state-correct verify, cheap accepted drafts, output-fitted KV

Date: 2026-12-04. Source records: `results/raw/research/sweep6.jsonl`.
Forty distinct sources remain after normalized-URL/arXiv-base deduplication against sweeps 1–5
(972 prior identifiers checked). No GPU was used. Source-system claims are **[L]**, project
inputs below are **[M]**, proposed experiments are **[A]**; none of the external rates or
speedups are projected onto the RX 6700.

## Binding terms and evidence discipline

Project numbers supplied for this sweep [M]: verify 329.9 ms, 2,504 dispatches, 76
mismatches in rows 1–3 of intra-batch 3-tap convolution history (target 52 ms); draft target
mean accepted length >=2.59 with proposal <=7 ms; native MTP k4 2.175 at 586 ms, sampled
top-1 acceptance about 0.39; V block-mean error 44–52%, sparse V requires 83% blocks for
7.17% output error; near-cancellation means removing 0.094% mass changes output 7.17%;
500K QA 6/10 with flat softmax; m=1 traffic 8.70 GB/token, including 5.1 GB KV, 2.811 GB
weights and 12 ms control. These are not remeasured here.

## Highest-value ports

### 1. Correct state lineage, then fuse the verify schedule

**Port [A]:** treat every candidate row as a path-local state transition. Save each
intermediate convolution window; perform accept/reject; publish only the selected prefix's
history, KV and recurrent state. The direct implementation lead is the batched `set_rows`
conv-snapshot pattern in llama.cpp PR #31660; the higher-level abstractions are LumoTree's
shared tree descriptor and TreeWY's accepted-state reconstruction. SGLang #25587 explains
why shifting the final nonlinear-conv state cannot undo rejected rows. The all-reject
invariant in #63593 is an especially useful test oracle. These mechanisms address
correctness first; #32776 and #68081 warn that host state copies and verify cost can erase
acceptance gains.

**G1, pre-registered [A]:** for fixed captured inputs, test each accepted prefix 0–3 and
forced-reject, comparing row-local conv output/history, appended KV and target argmax to
serial m=1 for 256 positions. Require zero mismatches and exact history for rows 0–3 before
timing. Then require <=52 ms and <=800 dispatches. Candidate command:
`cargo run --release --bin spec-verify -- --batched-conv-snapshots --force-accept-prefix 0 1 2 3 --force-reject --check-serial --positions 256 --bench --rows 4`

### 2. Train the head against accepted length; keep proposal cheaper than 7 ms

**Port [A]:** test LK / expected-acceptance-length objectives and HSM/HSGD-style exposure
of the autoregressive draft tail; use target activation injection, shared KV, and clustered
vocabulary projection as architectural leads from G-MTP. LiLiCorr and AngelSpec suggest
correlated proposals and workload-conditioned drafting, but must beat the local cost budget.
The energy-accounting paper and llama.cpp regression issues show that acceptance alone is
not the objective. Sampling must retain exact accept/residual correction; greedy parity is
checked separately.

**G2, pre-registered [A]:** 32 fixed prompts × 256 positions, exact sampled correction and
100k seeded draws per selected context. Require greedy mode zero mismatches, sampled TV
<=0.01, mean accepted prefix >=2.59 at k=4, proposal p50 <=7 ms, and verify <=52 ms.
First CPU command:
`python scripts/spec-accept.py --mode exact-sampled --prompts 32 --positions 256 --draws 100000 --seed 20261204 --json results/raw/research/sweep6-g2.jsonl`
Training/ablation variants must use the same held-out split and report phase timings.

### 3. Fit V codes to the attended output, not cache MSE or mass

**Port [A]:** derive per-key/per-channel rate from attention-weighted output distortion
(AATC, attention-weighted projection); test query-progressive reads (ReadKV), output-space
residual correction (HeadQ/KVLinC), and signed residuals only when they help after W_O.
Keep K and V error isolated and include margin, worst-head and task metrics. AATC's
attention-aware decomposition and ReadKV's query-conditioned refinement are useful
starting points, not evidence that the local cancellation case is solved. HeadQ's score
correction is primarily a key-side method; do not mislabel it as a V codec.

**G3, pre-registered [A]:** fit on even-token calibration and evaluate odd-token queries
and held-out prompts, with equal total bytes. Require post-W_O output error <=1% mean,
<=3% p99, <=5% worst head; top-1/top-10 margin loss <=2%; and no lower score than q4 on
the fixed 3-seed QA. Initial CPU gate:
`python scripts/kv-output-fit.py --split even-odd --objective post-wo --codec per-key-residual --heldout odd --report-margin --seed 20261204 --json results/raw/research/sweep6-g3.jsonl`

### 4. Challenge flat-softmax quality and attack KV bytes as separate tracks

**Port [A]:** compare length-aware logit scaling / entmax against learned hierarchical or
headwise sparse selection on captured 500K queries. Use exact output and QA checks; retain
full K/V for fallback or evidence reread. For bytes, test query-support reuse, cross-layer
sharing, selector-key/value separation, direct compressed attention, and bounded scratch.
The selective systems are promising but their published contexts, architectures and
hardware differ substantially; none establish local 500K quality or RX 6700 speed.

**G4, pre-registered [A]:** fixed 10-question 500K QA split plus short-context control.
Require >=7/10 at <=25% dense KV reads (including index/scratch bytes), no short-control
regression, and report selection time and exact-output deviation. Gate command:
`python scripts/longctx-quality.py --selector compare --methods length-scale,entmax,hils,rtpurbo,retopk --budget 0.25 --heldout 500k --short-control --json results/raw/research/sweep6-g4.jsonl`
For the m=1 bandwidth track, require estimated total reads <=5.45 GB/token (25% below
8.70) before any GPU kernel work; [P] that byte reduction is the objective, not a speed
claim. Audit direct compressed reads and scratch scaling separately.

## Source ledger (40 new distinct records)

Each raw JSONL row contains the per-source **[L] measured evidence**, mechanism, binding
term, pre-registered **[A] gate and command**, and dedupe key.

| # | Source | Term / useful method |
|---:|---|---|
| 1 | [LumoTree](https://arxiv.org/abs/2609.23900) | Verify: shared path descriptor and accepted-path commit |
| 2 | [TreeWY](https://arxiv.org/abs/2608.20961) | Verify: factorized state reconstruction |
| 3 | [LK Losses](https://arxiv.org/abs/2602.23881) | Draft: train acceptance objective |
| 4 | [AngelSpec](https://arxiv.org/abs/2607.25852) | Draft: workload-specialized proposals |
| 5 | [LiLiCorr](https://arxiv.org/abs/2608.20530) | Draft: correlated parallel candidates |
| 6 | [Only Accepted Tokens Count](https://arxiv.org/abs/2610.40287) | Draft: latency/energy cost per accepted token |
| 7 | [Attention-Weighted Value Projection](https://arxiv.org/abs/2604.11501) | V: attention-weighted rank objective |
| 8 | [KV Compression Through Transform Coding](https://arxiv.org/abs/2608.14191) | V/K: attention-aware rate-distortion |
| 9 | [Read What Matters / ReadKV](https://arxiv.org/abs/2610.11245) | KV: query-progressive precision |
| 10 | [HeadQ](https://arxiv.org/abs/2605.03562) | KV: score-visible K correction; A²-weighted V metric |
| 11 | [KVLinC](https://arxiv.org/abs/2510.05373) | KV: rotated codes plus learned correction |
| 12 | [Ablation and Validation for KV Compression](https://arxiv.org/abs/2607.09683) | V: paired RNG / isolated error validation |
| 13 | [Joint Subspace Sparse Attention](https://arxiv.org/abs/2610.19026) | Quality/bytes: gather-free sparse retrieval |
| 14 | [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) | Quality/bytes: learned block indexer |
| 15 | [Long-Context Generalization with Sparse Attention](https://arxiv.org/abs/2506.16640) | Quality: adaptive entmax sparsity |
| 16 | [Million-Token Retrieval / Attention Dilution](https://arxiv.org/abs/2607.01538) | Quality: length-aware scaling and document sparsity |
| 17 | [Self-Indexing Attention](https://arxiv.org/abs/2609.13205) | Bytes: compressed key signs as retrieval index |
| 18 | [ReTopK](https://arxiv.org/abs/2607.27692) | Bytes: reuse prior query supports |
| 19 | [Make Each Token Count](https://arxiv.org/abs/2605.09649) | Quality: learned future-utility eviction |
| 20 | [xKV](https://arxiv.org/abs/2503.18893) | Bytes: aligned cross-layer subspaces |
| 21 | [PoD](https://arxiv.org/abs/2412.02252) | Bytes: share distant keys across layers |
| 22 | [KVCompose](https://arxiv.org/abs/2509.05165) | Bytes/quality: aligned composite tokens |
| 23 | [REFORM](https://arxiv.org/abs/2506.01215) | Quality/bytes: compress, retrieve, selectively recompute |
| 24 | [FlashMemory-DeepSeek-V4](https://arxiv.org/abs/2606.09079) | Bytes: lookahead-fetch query-critical chunks |
| 25 | [llama.cpp #30638](https://github.com/ggml-org/llama.cpp/issues/30638) | Draft: phase timing and cache-reuse acceptance instability |
| 26 | [llama.cpp #33126](https://github.com/ggml-org/llama.cpp/issues/33126) | Draft: separate proposal regression from target parity |
| 27 | [llama.cpp #29168](https://github.com/ggml-org/llama.cpp/issues/29168) | Verify/draft: fused MoE reduction numerical sensitivity |
| 28 | [llama.cpp PR #30141](https://github.com/ggml-org/llama.cpp/pull/30141) | Draft: hidden-state checkpoint/restore |
| 29 | [llama.cpp PR #31660](https://github.com/ggml-org/llama.cpp/pull/31660) | Verify: batched recurrent convolution snapshots |
| 30 | [SGLang #25587](https://github.com/sgl-project/sglang/issues/25587) | Verify: nonlinear conv requires intermediate windows |
| 31 | [vLLM #68081](https://github.com/vllm-project/vllm/issues/68081) | Draft: hybrid MTP cost can exceed acceptance benefit |
| 32 | [llama.cpp #32776](https://github.com/ggml-org/llama.cpp/issues/32776) | Verify: host checkpoint traffic on hybrid paths |
| 33 | [vLLM #63593](https://github.com/vllm-project/vllm/issues/63593) | Verify: forced-reject equivalence invariant |
| 34 | [Basalt #282](https://github.com/goodmai/basalt/issues/282) | Quality: head ablation can outperform attention-mass rank |
| 35 | [llama.cpp #30790](https://github.com/ggml-org/llama.cpp/issues/30790) | Bytes: native compressed KV in batch-1 TILE path |
| 36 | [llama.cpp #29371](https://github.com/ggml-org/llama.cpp/issues/29371) | Bytes: bound/eliminate context-sized dequant scratch |
| 37 | [vLLM #68778](https://github.com/vllm-project/vllm/issues/68778) | Bytes: store shared K/V row once when architecture permits |
| 38 | [BasinKV port report](https://airelien.dev/en/posts/kv-select-qwen38-27b-242k/) | Bytes: key shortlist, value fetch and hot-row LRU |
| 39 | [Junie Local](https://blog.jetbrains.com/junie/2026/12/inkling-2-mini-junie-local/) | Bytes: K2V1 separation of selector keys and fetched values |
| 40 | [QSA offload](https://minamism.com/posts/qsa-kv-offload) | Bytes: bounded architecture-native index and KV reads |

## Closures and interpretation

- No GPU work or local result was produced. [L] source measurements remain source-system
  data. The four gates above are proposed experiments, not completed passes.
- Best first port: conv-window snapshots and `set_rows`; correctness precedes all speed
  claims. Then count dispatches and remove host copies before increasing speculative depth.
- Best drafter port: acceptance-targeted loss / tail exposure, but measured against both
  accepted length and proposal p50. If it cannot reach >=2.59 under 7 ms, try a smaller,
  shared head and clustered vocabulary projection rather than a larger model.
- Best KV port: output-weighted per-key codec with held-out query fitting; the second
  independent path is shortlist keys + fetch V selectively. Attention mass, V MSE and source
  speedups alone do not satisfy the cancellation-sensitive gate.
- Quality is not assumed to be solved by sparsity. Compare sparse selectors and length-aware
  softmax against the current 6/10 baseline on identical prompts, including a dense reference
  and short-context regression control.

## Next queries

1. `site:github.com convolution snapshots set_rows MTP recurrent verify dispatch fuse ROCm`
2. `speculative decoding acceptance length loss cheap MTP head output vocabulary projection`
3. `attention weighted value quantization per query cancellation output projection held-out`
4. `500K long context softmax dilution length-aware scaling retrieval sparse attention`
5. `direct quantized KV attention no scratch batch one GQA kernel AMD Vulkan`
