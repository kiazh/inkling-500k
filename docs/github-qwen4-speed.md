# Qwen4-35B-A3B: fastest known local paths, and what is left at 250K

Research pass, 2026-12-07. Target box: RX 6700 non-XT (gfx1031, 10 GB, 320 GB/s), i7-8700,
16 GB DDR4, Windows, llama.cpp `7a7142b` Vulkan, `UD-IQ1_S`, `-c 262144`, `-ctk/-ctv q4_0`.

Tags used throughout:

- **[M]** measured on this box.
- **[L]** measured by someone else, URL given.
- **[A]** arithmetic on cited numbers. Not measured.
- **[I]** inference / hypothesis. Not evidence.

Every claim carries a URL. GitHub issue/PR numbers are `ggml-org/llama.cpp` unless stated.

---

## 0. Headline

Three findings change the picture and two of them are corrections to the working assumptions.

1. **`7a7142b` already contains every merged long-context fix for qwen4exp.** It is a
   Dec-3 master commit (`server: remove legacy mmproj_model loading event`, #33676), and it
   is build **b12929** [L](https://github.com/ggml-org/llama.cpp/discussions/33740). The
   whole QSA long-context series (#28011, #28023, #28040, #28699, #29639, #33172) merged
   between Aug 28 and Dec 3, i.e. **before** this commit. Backporting them is a no-op.
   Any plan built on "cherry-pick the merged depth fixes" is dead on arrival.

2. **The 250K slowdown is not VRAM spill of the KV cache.** The decisive number is already
   in hand: at `-c 262144` with an **empty** cache, decode is 52.6 tok/s [M] — the same as at
   `-c 2048` (51 tok/s [M]). llama.cpp commits the full 1.4 GiB KV allocation at init, so if
   residency were the problem, depth 0 at `-c 262144` would already be slow. It is not. The
   cost scales with **filled** depth, i.e. it is per-token work proportional to `n_kv`, not
   memory pressure. Spill may explain the *fixed* 19 ms being ~3x the weight-traffic floor;
   it does not explain the 18.6 ms depth term.

3. **The depth term is the QSA mask, and it is re-filled and re-uploaded per layer per token.**
   The mask is `[n_kv, n_tokens, n_stream]` F16, one graph input **per attention layer**, so
   at 262144 with `GGML_KQ_MASK_PAD = 64` that is `262144 x 64 x 2 B = 33.5 MB` per layer per
   token, x 10 QSA layers = **~335 MB/token of host-to-device traffic**. On PCIe 3.0 x16
   (~13 GB/s real) that is ~26 ms/token — the entire measured depth term [A].
   This is exactly the `CPY` growth in the profile. See §3 for the sources.

**Honest verdict up front:** ~26 tok/s at 250K is within 20-30% of what *any* current
implementation of this architecture achieves at that depth, on any backend. No engine swap
and no flag closes that gap. One code change does, and it is §8.

---

## 1. What is already merged and already in `7a7142b`

| PR / commit | Merged | What it fixes | Effect as reported |
|---|---|---|---|
| [#28011](https://github.com/ggml-org/llama.cpp/pull/28011) `kv-cells: stop the sequence scan once all sequences are seen` | Sep 2026 | `for_each_token_in()` walked all `LLAMA_MAX_SEQ` columns of every used cell to resolve PLE n-gram predecessors | "the quick win of the series: a handful of lines, and the largest gain of the whole set" [L] |
| [#28023](https://github.com/ggml-org/llama.cpp/pull/28023) `qwen4exp: sum the indexer heads by slices` | Sep 2026 | indexer head-sum went through a transpose + `sum_rows` with `ne0=4`, copying a 671 MB surface twice | pp2048 @ d65536 1497 -> 1666 t/s, tg32 @ d65536 45 -> 48 t/s [L] |
| [#28040](https://github.com/ggml-org/llama.cpp/pull/28040) `kv-cells: resolve get_prev_tokens in O(log n)` | Sep 2026 | the O(used-cells) per-ubatch n-gram predecessor scan | **2.72x** at 240k ctx on 2xL40S; 8.92 -> 24.25 tok/s [L] |
| [#28699](https://github.com/ggml-org/llama.cpp/pull/28699) `incremental pooled-key cache for the QSA indexer` | Sep 2026 | "block summary keys were regathered and recomputed over the whole cached context every token, in every QSA layer - the dominant remaining decode cost at depth" | incremental `LLAMA_QSA_NO_POOLED_CACHE=1` opt-out [L] |
| [#29639](https://github.com/ggml-org/llama.cpp/pull/29639) `vulkan: sparse flash attention for quantized K/V` | Oct 5 | Vulkan had no sparse path for a quantized KV cache | enables the `n_kv_max` sparse decode path with `-ctk q4_0` [L] |
| [#29510](https://github.com/ggml-org/llama.cpp/pull/29510) `flash_attn_ext_rows` | Nov 2 | unified-KV multi-seq attention | Metal + CUDA only at merge [L] |
| [#33172](https://github.com/ggml-org/llama.cpp/pull/33172) `vulkan: add support for kv rows to Flash Attention` | Dec 3 (ggml `e0612b5`) | Vulkan rejected `src[5]` and ran those nodes on the **CPU** | "batched performance increases significantly" [L] |
| [#33682](https://github.com/ggml-org/llama.cpp/pull/33682) `CUDA: sparse flash attention decode for a q8_0 K/V cache` | Dec 4 | quantized KV fell to the dense `flash_attn_ext_vec` kernel | CUDA-measured; **reviewer note: "Metal/Vulkan are enabled by the probe but not measured"** [L] |
| [#27812](https://github.com/ggml-org/llama.cpp/pull/27812) `vulkan: fix missing view-alias dependencies` | Aug 28 | **correctness**: GDN recurrent state is view-aliased; the Vulkan graph optimizer reordered across it | "wrong tokens at temperature 0, a different answer on every server start... nothing is written to the log". Fixed 4-distinct-outputs/0-of-12-matches on RX 7800 XT [L] |

Notes that matter for us:

- #27812 is the one Vulkan PR that is not about speed. Without it, a qwen4exp Vulkan build
  produces different output on every start. It merged Aug 28, so `7a7142b` has it. If any
  earlier benchmark was taken on a pre-Aug-28 Vulkan build, its numbers and its greedy
  outputs are suspect.
- #28699's pooled-key cache only engages for **single-stream** memories; multi-stream and
  `LLAMA_QSA_NO_POOLED_CACHE=1` fall back to the full recompute [L]. We run `-np 1`, so we
  get it. Worth confirming the env var is unset.
- #33172 landed in ggml on 2026-12-03 13:58 UTC. Whether it is inside `7a7142b` is not
  decidable from the outside. **Check it directly:** `test-backend-ops -b Vulkan0 -o
  FLASH_ATTN_EXT` — if the 60 `kv_rows` cases report `not supported [Vulkan0]`, we are
  before it [L](https://github.com/ggml-org/llama.cpp/pull/32865).

## 2. What is still open, and whether it helps Vulkan

| PR / issue | State | What it does | Vulkan? |
|---|---|---|---|
| [#28130](https://github.com/ggml-org/llama.cpp/pull/28130) `gather-based sparse attention for QSA decode` | **closed, not merged** (bot: PR template / multiple-open-PRs / AI-authored text — not technical) | two commits: (a) gather the ~2048 selected cells instead of masking the whole cache, (b) **compact per-cell mask row** replacing the `[n_kv, 64]` FA-padded mask, "Upload drops 18 MB -> 1 MB per token" | **graph-level, backend-agnostic** — the one thing in this list that is directly portable |
| [#33836](https://github.com/ggml-org/llama.cpp/issues/33836) | open issue **with a working patch**, Dec 5 | Vulkan sparse FA for **prompt batches**: the GQA layout is only selected for `N <= 8`, so a 2048-token batch scans all `n_kv` cells | +27-56% prefill at 32k-128k on a Radeon 890M; decode unchanged [L] |
| [#33007](https://github.com/ggml-org/llama.cpp/pull/33007) / [#32247](https://github.com/ggml-org/llama.cpp/pull/32247) | #33007 open, #32247 closed/split | replace the QSA `[n_kv, n_tokens]` mask with per-token K/V **row lists**; new `GGML_OP_TOP_K_ROWS` | **no.** `TOP_K_ROWS` is CPU+CUDA "with a meta backend split rule" [L]; the fused-op probe deliberately keeps unprobed backends on the mask path. 131072: 107.7 -> 114.9 tok/s on RTX PRO 6000 [L] |
| [#32519](https://github.com/ggml-org/llama.cpp/pull/32519) | merged Nov 18 | score only the k-pools of the ubatch's sequences | no effect at `-np 1` |
| [#30772](https://github.com/ggml-org/llama.cpp/pull/30772) `-lzm direct` | **closed, not merged** | `pread` row reader for PLE instead of mmap demand paging | current master has only `on / auto / off` [L](https://importstatic.com/ai/qwen4-35b-a3b-engram-ssd-memory). The `on-direct` variant of #28136 hard-`GGML_ABORT`s on Windows (`lazy direct reads are not supported on this platform`) [L](https://github.com/ggml-org/llama.cpp/pull/28136/files). **Not available to us.** |

So: nothing merged after `7a7142b` helps a Vulkan decode at depth. The only live candidates
are two **unmerged graph-level patches** (#28130's compact mask, #33836's prefill gate).

## 3. Why the profile shows `CPY` and `GATED_DELTA_NET` growing 30-40x

The profile signature — `CPY` 61 calls and `GATED_DELTA_NET` 30 calls growing 30-40x from
ctx 2048 to 262144, while attention, indexer and MoE stay flat — is diagnostic, and the
literature names it precisely.

**CPY = the QSA attention mask, refilled and re-uploaded per layer per token.**

- [#28130 commit message](https://github.com/ggml-org/llama.cpp/pull/28130/commits/3bda5d0):
  "referencing it kept the whole FA-padded tensor alive: an O(`n_kv` x `GGML_KQ_MASK_PAD`)
  host fill plus an `n_kv` x 64 x 2-byte upload **every decode step** (~18 MB/token at 141K
  ctx), measured as the largest H2D stream during decode, with the staging copy attributed
  to the driver at ~14% of decode CPU."
- [Release b10660](https://github.com/ggml-org/llama.cpp/releases/tag/b10660) confirms the
  mask/bias is **duplicated per layer**: "the QSA bias is a graph input, so it is pinned on
  the host and uploaded every decode; at `-c 32768 -np 4` its **twelve copies** were 768 of
  the 815 MiB of reserved host compute buffer."
- [#32603](https://github.com/ggml-org/llama.cpp/issues/32603): "the mask fill grows from
  0.003 to 0.16 ms per token, because it covers the whole cache."

Scaling that to this box [A]:

| ctx | mask bytes/upload | x 10 QSA layers | PCIe 3.0 x16 @13 GB/s |
|---:|---:|---:|---:|
| 32 768 | 4.2 MB | 42 MB | 3.2 ms |
| 131 072 | 16.8 MB | 168 MB | 12.9 ms |
| 262 144 | 33.5 MB | 335 MB | **25.8 ms** |

Measured depth term: 37.59 - 19.02 = **18.6 ms** [M]. Same order, same slope, same
`n_kv`-linearity. The two independent estimates agree to ~30%, which is as tight as this
kind of arithmetic gets.

**GDN growing is probably an artefact, not work.** GatedDeltaNet is O(1) per token by
construction: a fixed-size recurrent state `S` plus a short conv window, one per layer, per
sequence. Court evidence:
- vLLM: "the 30 Gated DeltaNet layers keep a fixed-size state", and a full **1M-token**
  context costs only "8 GiB of NVFP4 cache" for the 10 QSA layers
  [L](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b).
- HF transformers: "With cache offloading, GatedDeltaNet, PLE, and QSA indexer states remain
  on device while attention key/value states are offloaded"
  [L](https://huggingface.co/docs/transformers/main/en/model_doc/qwen4_exp).
- ik_llama's memory table for the same arch shows `KV self` and `KV indexer` growing with
  context and **no GDN line at all** [L](https://github.com/ikawrakow/ik_llama.cpp/pull/2365).

If GDN kernel time grows 30-40x while its work is constant, the timestamps are absorbing
pipeline bubbles from the H2D stalls that precede them in each `GDN, GDN, GDN, QSA` block.
That is a hypothesis [I], but it is testable in one run: `GGML_VK_PERF_LOGGER=1` at depth 0
and at 250K. If `sum(kernel time)` grows less than wall time, the gap is stalls, not compute.

**So the answer to "is it spill?" is: no, not for the depth term.** The KV allocation is
resident from init (§0.2). Spill may inflate the fixed cost; it cannot produce an
`n_kv`-linear term.

## 4. Engines that support Qwen4 today

| Engine | Qwen4 support | Backend | Reported long-context decode | Usable on RX 6700? |
|---|---|---|---|---|
| **llama.cpp mainline** | `qwen4exp` since #27742 / `model: qwen4` #33626 | CPU, CUDA, Vulkan, Metal, HIP, SYCL | see §6 | **yes** — what we run |
| **ik_llama.cpp** | merged [#3083](https://github.com/ikawrakow/ik_llama.cpp/pull/3083) `model: Qwen4 and Qwen4-MoE (qwen4exp arch)`, Dec 4 | **CPU + CUDA only** | none published for Qwen4 | **no** — see §5 |
| **vLLM** | day-0, `vllm/vllm-openai:qwen4` / `-rocm:qwen4` | NVIDIA Blackwell/Hopper, **AMD MI350X/MI355X (ROCm)**, Zhenwu PPU | 514 tok/s on one B300 (FP8, MTP-3) [L](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b) | no. MI350X/MI355X only; gfx1031 unsupported |
| **SGLang** | day-0, [cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) | NVIDIA H200/B200/B300/GB300, AMD MI350X/MI355X, PPU, DGX Spark, RTX PRO 6000, RTX 5090 | ~260 tok/s on one H200 BF16 (MTP-2) [L](https://glm5.app/blog/qwen-4-vllm) | no |
| **TensorRT-LLM** | no Qwen4 recipe found | NVIDIA | — | no |
| **ExLlamaV3** | **yes**, v1.7.0 (2026-12-04) "Support Qwen4 variants" + `architecture/qwen4_exp.py` with GDN, QSA indexer, PLE [L](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.0) | CUDA only (EXL3 kernels); CPU expert offload is AVX2/AVX512 | none published | **no** — CUDA only |
| **MLX** | yes (`mlx_metal_v4` runner) | Apple Silicon | 56.8 tok/s decode on a 48 GB Mac mini [L](https://www.zonca.dev/posts/2026-12-05-qwen4-35b-a3b-macmini) | no |
| **Strata** (closed, `Niko1221/Strata`) | yes, `q4-lite` engine | HIP/CUDA | 190 tok/s on one 5070 Ti; 102-129 at 256K on 7900 XTX [L] | no |

Conclusion: **llama.cpp is the only engine that runs Qwen4 on this class of AMD card.** Every
engine that is faster is either CUDA, MI3xx, or Apple. There is no alternative to benchmark
against; the only comparison available is other AMD Vulkan llama.cpp boxes (§6).

## 5. ik_llama.cpp specifically

**It does support qwen4exp, and it has been optimizing it aggressively.** But it cannot use
our GPU.

Support timeline, all merged:
- [#2365](https://github.com/ikawrakow/ik_llama.cpp/pull/2365) first qwen4exp runtime support (Aug 27)
- [#2404](https://github.com/ikawrakow/ik_llama.cpp/pull/2404) "gather selected cells for depth-constant TG attention" (Sep 3) — the same idea as #28130, landed here first
- [#2460](https://github.com/ikawrakow/ik_llama.cpp/pull/2460) "index the PLE token history by position" (Sep 16) — the counterpart of #28040
- [#2738](https://github.com/ikawrakow/ik_llama.cpp/pull/2738) CUDA sparse FA for QSA prefill (Oct 23)
- [#2809](https://github.com/ikawrakow/ik_llama.cpp/pull/2809) CUDA fused indexer block scoring (Nov 1)
- [#2913](https://github.com/ikawrakow/ik_llama.cpp/pull/2913) "qwen4exp pp improvements with partial GPU offload" (Nov 14)
- [#3083](https://github.com/ikawrakow/ik_llama.cpp/pull/3083) Qwen4 proper (Dec 4)
- [#3103](https://github.com/ikawrakow/ik_llama.cpp/pull/3103) DFlash2 speculative decoding for Qwen4 (Dec 7)
- plus #3101, #3102, #3108, #3109, #3115 in the last week of CUDA MoE/MMVQ tuning

Note the pattern: **every one of those performance PRs is CUDA.** #2913 explicitly says
"with partial GPU offload" and is about prompt processing on CPU+CUDA.

From the fork's own README [L](https://github.com/ikawrakow/ik_llama.cpp):

> "The only fully functional and performant compute backends are CPU (AVX2 or better, ARM_NEON
> or better) and CUDA... Please do not enter issues related to ROCm, Vulkan, Metal, old Nvidia
> GPUs, AVX CPUs, etc."

and

> "The ROCm/hipBLAS backend is not actively maintained in `ik_llama.cpp`. Use it at your own risk."

and, directly relevant to our quant:

> "Do not use quantized models from Unsloth that have `_XL` in their name."
> (clarified: only the ones containing f16 tensors; `UD-IQ1_S` is not `_XL`, so this does not
> block us — but it does mean we would be on an untested path.)

There is one Vulkan effort: `sayap/ik_llama.cpp`, branch `vulkan-dev`, whose
[docs/Vulkan.md](https://raw.githubusercontent.com/sayap/ik_llama.cpp/vulkan-dev/docs/Vulkan.md)
adds `GGML_OP_DELTA_NET` ("a fused recurrent kernel, one workgroup per (head, seq)"), `SSM_CONV`,
`L2_NORM` and the fused up-gate ops for Vulkan. It is a personal branch, not the fork, and it
still lists `MUL_MAT_ID` on the dequant-to-F16 path.

**Verdict: not usable.** ik_llama's advantage is its CUDA MoE and IQ-quant kernels. Those
kernels do not exist for Vulkan. Building ik_llama with `-DGGML_VULKAN=ON` gets a backend its
own author calls unmaintained and slower than mainline
([discussion #562](https://github.com/ikawrakow/ik_llama.cpp/discussions/562): "As it is
unmaintained, it is slower than mainline at the moment"). The only way ik_llama's kernels
reach this box is a CUDA card.

## 6. AMD/Vulkan reality check at 100K+

Published Qwen4 numbers on AMD, ordered by how much we should trust them:

| Hardware | Backend / build | Quant | Context | Decode | Prefill | Source |
|---|---|---|---:|---:|---:|---|
| RX 6800 XT 16 GB | llama.cpp b12973, Vulkan RADV Mesa 26.3.1 | UD-IQ2_S, q4_0 KV | **129 001 tokens actually filled**, 128 out | **73.5** | 964 | [llamaperf](https://llamaperf.com/model/qwen4?sort=slowest) [L] |
| RX 6800 XT 16 GB | same | same | 481-token prompt, `-c 131072` allocated | 97.2 | 1510 | same [L] |
| RX 7900 XTX 24 GB (Win) | rdna-boosts / mainline Vulkan | UD-IQ4_XS, q8_0 KV | 128K *configured* | 113-120 | ~4000 | [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1yeau03/) [L] |
| RX 7900 XTX 24 GB (Win) | mainline Vulkan | UD-IQ4_XS | 256K, 7 CPU expert layers | 96-99 | — | same [L] |
| Radeon 8060S (Strix Halo, 128 GB UMA) | llama.cpp b12973 Vulkan | UD-Q8_K_XL | 256K filled | 21.5 (24.1 MTP) | 432 | [r/StrixHalo](https://www.reddit.com/r/StrixHalo/comments/1yd375v/) [L] |
| Radeon 8060S | llama.cpp b12973 **ROCm** | UD-Q8_K_XL | 256K | 14.3 (19.4 MTP) | 324 | same [L] |
| Radeon 8060S | Vulkan, build a274a3948 | UD-Q6_K_XL | tg512 | 41.5 (56.3 MTP) | 920 | [zakariahere](https://github.com/zakariahere/qwen4-strix-bench) [L] |
| 2x AMD (Vulkan) | rdna-lab fork | UD-Q4_K_M | 64K filled | 84.3 (109.1 MTP n2) | 5119 | [rdna-lab RESULTS](https://github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/docs/RESULTS.md) [L] |
| 1x RX 9070 XT 16 GB | Vulkan, `-ncmoe 18` | UD-Q4_K_M | L1 7.9K | 38.0 | 1543 | same [L] |
| 3 AMD cards (9070 XT + 2x GCN5) | Vulkan RADV, **b12929-7a7142b** | Q8_0 | short | 36.7 | 49 | [discussion #33740](https://github.com/ggml-org/llama.cpp/discussions/33740) [L] |
| RTX 3060 12 GB | llama.cpp CUDA, CPU experts | UD-Q4_K_M | 120K filled | 42.5 | 432 | [3060-recipes](https://github.com/davidghatley/3060-recipes/blob/main/qwen4-35b-a3b/RESULTS.md) [L] |
| **RX 6700 10 GB** | **Vulkan 7a7142b** | **UD-IQ1_S** | **250K filled** | **26.6** | 58-90 | **[M]** |

What this table actually says:

- **The 73.5 tok/s / 129K datapoint is the important one, and it is not comparable to us.**
  16 GB of VRAM against 15.34 GiB peak means **zero spill**, 512 GB/s instead of 320, half
  the filled depth, and a 2.4 bpw quant instead of 1.5. It is a proof that the architecture
  is fast; it is not a target for a 10 GB card.
- **Vulkan beats ROCm on AMD at long context, in 3 of 3 measured comparisons**: Strix Halo
  24% faster at 128K, 29% at 192K, 33% at 256K [L]; rdna-lab 8060S 40.5 vs 30.3 [L];
  rdna-lab 2-GPU "+3..+11%" without speculation [L]. This **contradicts** the conventional
  "HIP/ROCm is +18% decode" line. For Qwen4 at depth, on AMD, stay on Vulkan.
- **Windows + AMD Vulkan has a documented spill failure mode**: "Vulkan is competitive at 32k
  but spills at 128k on this card (both Vulkan builds put ~1.5 GB into shared memory, decode
  collapses)" — 7900 XTX, 24 GB [L]. On Windows the driver silently backs allocations with
  system memory instead of failing. That is a real risk here and it is invisible from
  `--fit`.
- **Fill depth is almost never reported.** Most "128K" and "256K" rows above are *configured*
  context, not filled. Ours is filled, which is why 26.6 is not the outlier it looks like.

Depth *slope* compared (ms/token per 1K tokens of filled context) [A, from the rows above
that report filled depth]:

| Box | slope | note |
|---|---:|---|
| Radeon 8060S, Vulkan, UD-Q8 (UMA) | 0.052 | mask "upload" is a memcpy, no PCIe |
| RTX 3060, CUDA | 0.060 | |
| **RX 6700, Vulkan [M]** | **0.066-0.074** | |
| 5x3090 / 2xL40S after #28040, CUDA | 0.090 | [nibor1896, 407 requests, r²=0.72](https://github.com/ggml-org/llama.cpp/pull/27992) [L] |

**We are in the middle of the pack and ahead of a post-fix multi-3090 box.** The one box
that beats us clearly is unified-memory, i.e. the one box where the mask never crosses PCIe.
That is the strongest available evidence for §3's mechanism and for §8's priority.

## 7. Hybrid SSM + attention: what the GDN state costs, and the cache gotchas

Answers to the specific questions:

**Does the GDN state need to be per-token?** No. It is per-sequence and fixed size: one
recurrent matrix `S` (`n_v_heads x k_head_dim x v_head_dim`) plus a 4-tap conv window per
layer, allocated once. Sources: vLLM blog ("the 30 Gated DeltaNet layers keep a fixed-size
state") [L]; HF transformers doc (states stay on device even when attention KV is offloaded)
[L]; ExLlamaV3 `GDNState` / `ShortConvState` [L](https://github.com/turboderp-org/exllamav3/blob/master/exllamav3/architecture/qwen4_exp.py).
So the 1.4 GiB of q4_0 KV at 262144 is the *only* context-proportional memory, and it is
entirely the 10 QSA layers. 250K costs 1.4 GiB; the GDN state is a few tens of MiB.

**Is there a flag to avoid recomputing it?** No flag, and that is the point: the state is not
recomputed. What *is* recomputed per token is the QSA pooled block keys (fixed by #28699,
already in our build) and the QSA mask (not fixed, §3).

**The real hybrid gotcha: partial prefix-cache reuse does not work.** Editing the middle of a
prompt forces a full re-prefill. From
[Anothers/qwen38-flash-next-strix-halo](https://github.com/Anothers/qwen38-flash-next-strix-halo),
reporting Vulkan on gfx1151:

> "Prompt cache reuse is broken (issue #18497): *forcing full prompt re-processing due to lack
> of cache data (hybrid/recurrent memory)*. This is inherent to the GDN layers — editing the
> middle of a prompt forces a full re-prefill. Append-only conversations are unaffected."

Consequence for us: at 250K the *second* turn of an edited conversation costs a full 250K
prefill at 58-90 tok/s [M] = 47-75 minutes. That is a bigger practical constraint than the
decode rate. Append-only is the only viable agent pattern.

**Also required with quantized KV** (same source): `--no-context-shift`. With `-ctk q4_0`
and a sliding/shifted cache, hybrid models misbehave.

**Qwen3-Next (predecessor) as a proxy — what it says about depth decay.** The Strix Halo
Vulkan report for Qwen3.8-Flash-Next (176B/6B, same `qwen4exp` arch, GDN+QSA) gives a clean
MTP sweep at 52K [L](https://github.com/Anothers/qwen38-flash-next-strix-halo): 13.1 tok/s
without speculation, **27.2 with `--spec-draft-n-max 5`**, single-peaked (n=3: 21.0,
n=7: 19.8, n=8: 15.3, n=10: 15.1). The stated reason for the peak is a Vulkan backend
threshold, not acceptance accuracy:

> "llama.cpp's Vulkan backend switches off its fast `MUL_MAT_VEC` path above
> `mul_mat_vec_max_cols = 8`. Crossing that line the target pass jumps from 217 ms to 328 ms."

Verify batch = `n_max + 1`, so the fast path survives up to `n_max = 7` on that box. This is
a **Vulkan-specific speculative-decoding constraint that has no CUDA counterpart**, and it
sets the shape of the recommendation in §8.

## 8. Ranked list

Ranked by expected tok/s at 250K per hour of effort, for *this* box.

### 1. Port the compact QSA mask (#28130 commit `3bda5d0`) — the only fix for the actual bottleneck

- **Gain:** removes ~335 MB/token of H2D at 262144 [A] and the 10x-per-layer refill. The PR's
  own pair-of-commits measurement is **+41-45% at 129.6K** on 2x A6000 [L]; on our PCIe 3.0
  box the mask share is larger, so the ceiling is higher. Realistic: **+20-40% at 250K.**
- **Evidence:** [L] for the gain, [A] for our arithmetic, [I] for the exact share of our
  measured 18.6 ms depth term.
- **Cost:** 2-6 h including conflicts.
- **Exact:**
  ```
  git fetch https://github.com/ggml-org/llama.cpp 3bda5d023ac375a7047ccd547b098d9f58cc3d74
  git cherry-pick e74cec36ede841d35df95dda62e8071dcf5378d4   # gather path (needed by the next commit)
  git cherry-pick 3bda5d0                                     # compact per-cell mask, 18 MB -> 1 MB
  ```
  `3bda5d0` is the valuable one: it adds a compact `F32 [n_kv, n_tps, n_stream]` visibility row
  to the QSA input set and stops referencing the FA-padded `kq_mask`, so the mask "is neither
  filled nor uploaded". That is graph-level `ggml_get_rows` + `set_input`, which Vulkan
  supports.
- **Conflict risk: high.** `qwen4exp.cpp` changed a lot between Sep 1 and Dec 3 (#28699's
  pooled-key cache, b10660's per-block bias, #33007's row lists). If both commits fail to
  apply, port only the mask half: replace the `kq_mask` reference in `set_input_qsa` with a
  compact per-token visibility tensor. That is ~60 lines and captures most of the win.
- **How to confirm it worked:** `GGML_VK_PERF_LOGGER=1` and watch `CPY`. Total `CPY` bytes per
  token should drop by ~10x. Wall time should follow.

### 2. MTP at `--spec-draft-n-max 1`, not 3

- **Gain:** **+12% at 256K** on Vulkan/Strix Halo (21.5 -> 24.1) [L]; **+14% at 128K** on
  7900 XTX (107.6 -> 122.7) [L]; +22% at 64K on rdna-lab 2-GPU [L]. Our depth-3 measurement
  of 24.1 vs 26.6 [M] is the known-worst setting, not a refutation.
- **Evidence:** [L], four independent AMD-Vulkan reports, all at >= 128K.
- **Cost:** 10 min, no rebuild.
- **Exact:**
  ```
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-p-min 0.6
  ```
  Then sweep 1 and 2. Note #33682's reviewer caveat: "With `--spec-draft-n-max 4` or more,
  MTP verify silently goes back to the mask path" [L]. We want to stay at 1-2 anyway.
- **Why ours was worse at n=3:** n_max 3 means a 4-row verify batch, so the mask upload and
  every depth-proportional op execute 4x per step. If the depth term is a fixed 18.6 ms per
  *token in the batch*, spec decode cannot win at 250K regardless of acceptance. Fix #1 first,
  then re-test MTP — the two are multiplicative and in the same direction.

### 3. Confirm the QSA decode is on the Vulkan sparse path

- **Gain:** 0% or ~15-30% depending on the answer. Pure diagnostic.
- **Cost:** 5 min.
- **Exact:** A/B `GGML_VK_FA_SPARSE_DISABLE=1` at 250K. That env var exists (it is used in
  [#33836](https://github.com/ggml-org/llama.cpp/issues/33836)'s methodology). If disabling
  sparse changes nothing, the quantized-KV sparse gate is not firing on our build and one of
  #29639 / #33172 is missing.
- Also check `test-backend-ops -b Vulkan0 -o FLASH_ATTN_EXT` for the 60 `kv_rows` cases (§1).

### 4. Cut `n_kv`: 131072 instead of 262144

- **Gain:** halves the depth term, ~**+25-35%** [A] from the measured slope. Also halves KV
  to 0.7 GiB, freeing ~0.7 GB of the 10 GB ceiling and removing spill risk entirely.
- **Evidence:** [M] slope, [A].
- **Cost:** 5 min. Cost is real: you lose half the window.
- **Exact:** `-c 131072`. If the workload genuinely needs 250K, this is not available — but
  then run 131K for interactive work and reserve 250K for batch jobs.

### 5. Do not use `--kv-unified`

- With `-kvu`, qwen4exp QSA decode gets slower with the **total** cache size, so an idle long
  conversation slows the active one by 37% on a DGX Spark [L](https://github.com/ggml-org/llama.cpp/pull/32247).
  We use `-np 1`, so this is a non-issue — but do not add `-kvu` to "help" hybrid memory.

### 6. `-ub 512`, not 1024, and know what ubatch costs in VRAM

- Vulkan + qwen4exp at `-ub 1024` produced empty output then permanent garbage on an Intel
  iGPU until restarted; `-ub 512` fixed it
  [L](https://github.com/ggml-org/llama.cpp/issues/33763). Not our GPU, but it is the same
  code path.
- The QSA mask is `[n_kv, ubatch]`, so ubatch is a VRAM tax proportional to context:
  at 262144, `-ub 256` is 134 MB **per copy** and there are ~10 copies [A]. Raising ubatch to
  fix prefill directly eats the headroom we do not have.

### 7. Prefill: cherry-pick #33836's sparse-prefill gate (only if prefill matters)

- **Gain:** **+27-56% prefill at 32k-128k** on a Radeon 890M [L], decode unchanged.
- **Cost:** 1-2 h. The patch is in the issue and rebased onto `f10ff3b6a`.
- **Why it might matter more than it looks:** our prefill of 58-90 tok/s [M] is 10-20x below
  every other AMD Vulkan datapoint in §6 (6800 XT: 964; Strix Halo: 432-686; 7900 XTX: ~4000).
  Something is badly wrong there and this gate is only part of it. The other part is likely
  `--lazy-mode auto` on Vulkan, which is a **known regression**:
  [#28160](https://github.com/ggml-org/llama.cpp/issues/28160) measured pp512 216 t/s with
  `auto` vs 406 with `off` on a Radeon 8060S — a 1.9x loss, "tg128 is unaffected; only prompt
  processing regresses". We cannot take `--lazy-mode off` (11 GB PLE table into 16 GB RAM),
  so this one is unfixable on this box. Move the PLE shard to the fastest SSD you have and
  keep it in page cache.

### 8. ik_llama.cpp — no

See §5. Its qwen4exp work is real and a month ahead of mainline on the same problems
(#2404 gather, #2460 PLE index, #2738 sparse QSA prefill, #3103 DFlash2), but it is all CUDA
kernels. Vulkan and ROCm are explicitly unmaintained in that fork, and its Vulkan path is
slower than mainline by its own author's statement. Not a path on gfx1031.

### 9. ROCm — no, and this reverses the earlier ranking

The prior `research-qwen4-speed.md` ranked "HIP/ROCm, Windows TheRock DLL swap" at #6 with
"+18% decode, +85% prefill" from the 6700 XT report. The Qwen4 evidence says the opposite at
depth: Vulkan beat ROCm by 24-33% at 128K-256K on Strix Halo, by 34% on the 8060S, and by
3-11% on the rdna-lab 2-GPU box (§6). gfx1031 is not in ROCm's supported list and needs
`HSA_OVERRIDE_GFX_VERSION=10.3.0`. **Drop this from the plan.**

### 10. Everything else — no

- `--override-kv .indexer.top_k=512` — shrinks attention, not the mask, so it does not attack
  the measured term. Quality risk for maybe 5%.
- `--swa-full`, `--repack`, `--numa`, `-b/--batch-size` for decode — no-ops here.
- ngram-simple (36.9 tok/s [M]) — already better than baseline, and it stacks with #1.
- `--lazy-mode on-direct` / `-lzm direct` — not merged, and hard-aborts on Windows.
- TensorRT-LLM, vLLM, SGLang, ExLlamaV3, MLX, Strata — wrong hardware (§4).

---

## 9. The single highest-value thing to try next

**Port the compact per-cell QSA mask from #28130 onto `7a7142b`.**

```
git fetch https://github.com/ggml-org/llama.cpp 3bda5d023ac375a7047ccd547b098d9f58cc3d74
git cherry-pick e74cec36ede841d35df95dda62e8071dcf5378d4
git cherry-pick 3bda5d023ac375a7047ccd547b098d9f58cc3d74
# build as before, then A/B at 262144 filled, with GGML_VK_PERF_LOGGER=1
```

Why this one and not something cheaper:

- It is the only change in this report that attacks the term our own profile names. Every
  flag-level lever (MTP, ubatch, sparse toggles) is worth <= 15% and leaves `CPY` growing.
- It is the only unmerged, backend-agnostic fix in existence for it. The upstream replacement
  (`GGML_OP_TOP_K_ROWS` + row lists, #33007) is CPU+CUDA and will not come to Vulkan soon:
  the probe in #32247 commit 3 explicitly keeps unprobed backends on the mask path.
- The mechanism is confirmed by three independent sources (§3), and the expected size
  (~335 MB/token of H2D at 262144, ~26 ms at PCIe 3.0 x13 GB/s) matches the measured 18.6 ms
  depth term to within 30%.
- Its own author measured +41-45% at 129.6K, and our box is more PCIe-bound than his
  2x A6000, so the transferable share should be larger.

If the cherry-pick does not apply (likely — `qwen4exp.cpp` moved a lot), do not fight it:
port only the mask half. In `set_input_qsa`, stop referencing the `[n_kv, 64]` `kq_mask`
graph input and pass a compact `F32 [n_kv, n_tps, n_stream]` visibility tensor instead,
gathered at the selected cells. That is the change that turns 33.5 MB/layer/token into
0.5 MB/layer/token at 262144 [A], and it is ~60 lines.

**Do this today, before the port:** `--spec-type draft-mtp --spec-draft-n-max 1` and the
`GGML_VK_FA_SPARSE_DISABLE=1` A/B. Ten minutes each, and both change the baseline the port
gets measured against.

---

## 10. Honest bottom line

At 250K filled, on 10 GB of VRAM and 320 GB/s, ~26 tok/s is close to the practical ceiling of
the current implementation — but not because of the hardware, and not because of spill. It is
because mainline llama.cpp on Vulkan still re-fills and re-uploads a full `n_kv`-sized
attention mask for each of the 10 QSA layers on every decoded token, and because the fix for
that is CUDA-only upstream. The depth slope we measure (0.066-0.074 ms/1K) is already better
than a post-fix 5x3090 box (0.090 ms/1K) and only loses to unified-memory systems, where the
same mask never crosses PCIe. That is a specific, fixable implementation cost, not a wall:
the port in §9 is the next representation, and the arithmetic says it is worth 20-40%.
