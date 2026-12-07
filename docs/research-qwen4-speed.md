# Making the working Qwen4 config faster — research report

Target box: RX 6700 (gfx1031, 10 GB, 320 GB/s, no matrix cores), i7-8700, 16 GB DDR4, Windows.
Working config: Qwen4-35B-A3B `UD-IQ1_S`, 41 blocks (31 GDN/SSM + 10 QSA full-attention),
experts 6.89 GiB in VRAM, other weights 1.69 GiB, `per_layer_token_embd` 11.00 GiB as a CPU
file mapping, llama.cpp `7a7142b` Vulkan, `-ngl 99 -fa on -ub 256 -b 1024 -t 6 -np 1`,
`-ctk q4_0 -ctv q4_0 -c 262144`, `--fit off`.

Tags used throughout:

- **[M]** measured on this box (from the brief or from `docs/*.md` artifacts).
- **[L]** measured by someone else; URL given.
- **[A]** arithmetic on measured numbers; the inputs are cited, the result is not measured.
- **[I]** inference / hypothesis. Not evidence. Must be tested.

A note on source quality: GitHub issues that include `GGML_VK_PERF_LOGGER=1` dumps or
`llama-bench` tables are the strongest evidence here. Blog/aggregator pages are marked
as such and are only used for order-of-magnitude or for Qwen4-specific numbers.

---

## 0. Ranked table (details in §7)

| # | Technique | Expected gain at 250K | Evidence strength | Test cost | Command delta |
|---|---|---|---|---|---|
| 1 | `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` + read actual VRAM residency | 0–11% documented, **up to 2× if the spill is large on this card** | medium (mechanism documented on Windows [L]; magnitude unknown here) | 5 min | one env var |
| 2 | `--spec-type ngram-mod`, n_max 8, n_min 2 | **1.2–1.5×** | medium-strong (1.55× at 16K, 1.43× at 65K on a 35B-A3B GDN hybrid [L]) | 10 min | add 3 flags, no VRAM |
| 3 | 128K + `-ctk q8_0 -ctv q8_0` instead of 250K + q4_0 | **1.25–1.4×** at equal VRAM | medium (two independent mechanisms, both sourced) | 10 min | `-c 131072 -ctk q8_0 -ctv q8_0` |
| 4 | Stack `--spec-type draft-mtp` on top of #2, n_max 2 | +10–30% over #2 (1.4–1.8× total) | medium (Qwen4-specific 1.05–1.30× [L]) | 15 min | add `draft-mtp`, watch VRAM |
| 5 | Residency A/B: same depth-0 decode at `-c 32768` vs `-c 262144` | diagnostic; **1.2–2×** if positive | weak (arithmetic only) | 10 min | change `-c` only |
| 6 | HIP/ROCm (Windows TheRock DLL swap, or Linux) | decode **+18%** on 6700 XT [L]; prefill +85% [L] | medium (one Windows pair, one Linux pair, neither on this exact card/model) | 1–3 h Windows, 3–6 h Linux | swap 3 DLLs or new OS |
| 7 | `GGML_VK_PERF_LOGGER` + `GGML_VK_MAX_NODES_PER_SUBMIT=1000` | 0–5% + the profile we need | medium | 10 min | env only |
| 8 | `--override-kv …indexer.top_k=1024` | 3–8%, quality risk | weak (arithmetic only) | 15 min | one flag |
| 9 | `--repack`, `--numa`, `--no-mmap`, `--swa-full`, `-ub`/`-b` for decode | ~0 | strong (source-level: no-ops here) | 5 min each | — |

---

## 1. Where the 37.6 ms actually goes

### 1.1 The three measured points define a line

| context | tok/s | ms/token | source |
|---|---:|---:|---|
| depth 0, `-c 262144` | 52.57 | 19.02 | [M] brief |
| 16K filled | ~45 | 22.2 | [M] brief |
| 250K filled | 26.6 | 37.59 | [M] brief |

Fit: **19.0 ms fixed + 0.066–0.074 ms per 1K tokens of context**. At 250K the context term is
**16.5–18.6 ms**, i.e. 44–49% of the token. Half the token is context-independent and half is
not. Any theory that only explains one of the two halves is wrong.

### 1.2 The fixed 19 ms is ~3× the weight-traffic floor

Per token the GPU must read:

- routed experts: 6.89 GiB × 8/256 = **0.215 GiB** [M geometry]
- everything else resident: **1.69 GiB** [M]
- total **1.905 GiB ≈ 2.05 GB**

At the 320 GB/s peak (and the 315 GB/s this box measured decode-free, `docs/plan-qwen.md`)
that is **6.4–6.5 ms** [A]. Measured fixed cost is 19.0 ms. **12.5 ms is unaccounted for.**

Two candidate explanations, and they are distinguishable in one run:

**(a) Vulkan MoE dispatch granularity.** On this backend `MUL_MAT_ID` is issued as one small
dispatch per (token, expert, matrix). Issue #33270 measures a fully-VRAM-resident MoE on RDNA4
at ~50–67 tok/s against a 260–280 tok/s bandwidth roofline, GPU engine busy 92% of the time,
"~576 kernels of ~1.4 MB each per token" — i.e. only **~25% of memory bandwidth** with high
utilisation. That is the exact signature we have: bytes say 0.7 ms for experts, reality says
much more. https://github.com/ggml-org/llama.cpp/issues/33270
Corroborating: #21948 shows `MUL_MAT_ID` at ~1050 ms *independent of context*, 20–66% of a
prefill step, and notes patched ROCm is 18–32% faster on prefill while Vulkan wins decode by
11% on gfx1151. https://github.com/ggml-org/llama.cpp/issues/21948
And #15163 states the mechanism for our card class directly: GPUs without
`VK_KHR_cooperative_matrix` (RDNA2) run `MAT_MUL_ID` "very slow", with
`GGML_VK_PERF_LOGGER=1` timings from an RX 6800.
https://github.com/ggml-org/llama.cpp/pull/15163

For us: 41 layers × 8 experts × 3 matrices (gate/up/down) ≈ **984 dispatches/token**, each
~0.2 MB of weights at IQ1_S. At ~10 µs of dispatch+barrier each that is ~10 ms. That lands
almost exactly on the missing 12.5 ms [A/I].

**(b) Windows WDDM may be spilling part of the model to system RAM — even with VRAM free.**
This is the more interesting branch, because it is documented and user-fixable.
llama.cpp issue #33498: on Windows 11 with a 12 GB RTX 3060, ggml-vulkan allocates device
buffers host-visible, WDDM then places part of large allocations in system memory **while VRAM
is reported free**, and only 7.5–8.5 GB of the 12 GB stays resident with 1 GiB blocks; decode is
up to 11% slower, and `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` avoids it.
https://github.com/ggml-org/llama.cpp/issues/33498
Our card has **ReBAR off**, so the BAR is ~256 MB and host-visible allocations have even less
reason to sit in VRAM. If even 0.25 GB/token of the expert read is being serviced over PCIe 3.0
(~13–14 GB/s), that is ~18 ms — the whole floor [A].
The arithmetic in §1.2 does not close either way: 6.89 + 1.69 GiB of weights + ~1.7 GiB of q4_0
KV at 250K ≈ **10.3 GiB against a ~9.3 GiB budget**, so something has to give, and on Windows it
gives silently.

Distinguishing test: run with `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` and read actual residency
(Task Manager "Dedicated GPU memory" during decode, plus the `-lv 4` startup log), then the
residency A/B in §7.5 (`-c 32768` vs `-c 262144` at depth 0). At depth 0 the indexer scans
~nothing in both arms, so any difference is residency, not attention.

### 1.3 The context term is the QSA indexer chain, not attention

Read from `build/llama-qwen4/src/models/qwen4exp.cpp` and `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
(this exact commit, `7a7142b`):

- QSA pools keys by `compress_ratio = 4`, so at 250K the selector scores
  **n_pool = n_kv/4 = 65536 pooled keys per full-attention layer, per token** (`build_qsa_sel`,
  `score = ggml_lightning_indexer(q, pooled, …)`, qwen4exp.cpp:882), for **10 layers**.
- `ggml_top_k(score, n_top_pool)` with `n_top_pool = top_k/kpool = 512`, over 65 536 columns
  (qwen4exp.cpp:885-886). On Vulkan `TOP_K` is a multi-pass tournament/radix reduction
  (ggml-vulkan.cpp:13411-13540), i.e. several dependent dispatches per layer.
- The fused mask path is active (`TOP_K_MASK` is supported by the Vulkan backend,
  ggml-vulkan.cpp:18184, and probed on at context creation, `llama-context.cpp:157/315`) and it
  materialises an **n_kv-wide f16 mask (512 KiB per layer, 5 MiB/token)** plus a scan of it.
- Only then does attention run, and it really is O(2048): the Vulkan FA has a sparse path that
  compacts the ≤`n_kv_max` finite positions and gathers them
  (`use_sparse`, ggml-vulkan.cpp:9605-9622). So "attention over 2048 keys" is *not* the cost.

Byte arithmetic for the indexer is tiny: 65 536 pooled keys × 128 dims × ~0.56 B ≈ 4.7 MB per
layer, 47 MB/token ≈ 0.15 ms at 320 GB/s [A]. So the 16–18 ms is **kernel time in the
score → top-k(512 of 65536) → mask chain**, not bandwidth. 10 layers → ~1.7 ms per layer.
That is a lot for 0.067 GFLOP of scoring per layer, which again points at dispatch count and
the 65K-wide multi-pass selection rather than FLOPs [A/I].

Independent confirmation of the shape (and of the fix direction) is issue #28012, filed on
qwen4exp: decode decays ~linearly with context "even though QSA is supposed to bound attention
work to `indexer_top_k`", with the same diagnosis (top-k applied as a dense mask; the indexer
re-pools the whole cache each step) and the same suggestion to cache pooled keys.
https://github.com/ggml-org/llama.cpp/issues/28012
A later comment in that thread reports the nightly improving decay by 30% but not removing it.
The reporter's absolute numbers are much worse than ours (0.5× per ~50K tokens on 3×CMP 170HX),
so **do not port their magnitudes** — only the mechanism.

### 1.4 Three things that are NOT the cost (ruled out from source)

- **PLE n-gram predecessor scan.** PR #27992 reported `get_prev_tokens()` as an O(used-cells)
  scan costing ~46 ms/token at ~170K on 2×L40S (65% of wall time), fixed by #28040.
  https://github.com/ggml-org/llama.cpp/pull/27992
  Our tree already has the O(log n) fix: `seq_pos_tok_le()` does an `upper_bound` on a per-seq
  sorted set (`src/llama-kv-cells.h:399-411`). Do not spend time here.
- **KV bytes.** The sparse FA gathers ≤2048 cells × 10 layers; at q4_0 that is ~5 MB/token [A].
- **The `per_layer_token_embd` mapping.** 72 B/token by design (`docs/qwen4-layout.md`); it does
  force one host op plus a ~21 KB H2D copy per token, which is a sync point but not 10 ms [I].

### 1.5 The instrument that settles §1.2 vs §1.3 in one run

This build has a per-op GPU timer: `GGML_VK_PERF_LOGGER=1` prints, per op name, count × mean µs
and total µs, plus GFLOPS where known (`vk_perf_logger::print_timings`, ggml-vulkan.cpp:18758;
enabled at 6288; `GGML_VK_PERF_LOGGER_FREQUENCY` controls how often it dumps).
It timestamps each node, so the numbers include dispatch gaps — exactly what we want.

How to read the output:

| what you see | conclusion |
|---|---|
| `MUL_MAT_ID` total ≈ 10–14 ms, many thousands of calls | hypothesis (a): dispatch granularity → chase batch/dispatch fixes, not bytes |
| `TOP_K` + `LIGHTNING_INDEXER` + `TOP_K_MASK` ≈ 12–18 ms at 250K, ~0 at depth 0 | §1.3 confirmed → attack the indexer (share it across layers, §9) |
| total well below 37 ms | the missing time is host-side sync/upload → chase `-ot`, op-offload, submits |
| `total` ≈ wall time and `MUL_MAT_ID` small | VRAM paging (b) — bytes are moving twice |

---

## 2. HIP/ROCm vs Vulkan on gfx1031

**Best measured comparison on the closest card** (RX 6700 XT, Linux, same commit, same flags,
Gemma-4-12B IQ4_NL, `llama-bench -p 8192 -n 512`, 3 runs each):

| backend | pp8192 | tg512 | full cycle (8K prefill + 512 gen) |
|---|---:|---:|---:|
| ROCm (TheRock 7.14, gfx1030 target) | 653.9 t/s | 34.60 t/s | 27.3 s |
| Vulkan | 354.4 t/s | 40.92 t/s | 35.6 s |
| delta | **+84.5%** | **−15.4%** | **ROCm −23% wall** |

https://github.com/ggml-org/llama.cpp/issues/26702

So: **ROCm wins prefill by a lot and loses decode by ~15%** on a dense 12B. There is no measured
MoE/Qwen4 comparison on RDNA2. #21948 reports patched ROCm 18–32% faster on *prefill* for a
122B-A10B MoE on gfx1151, and Vulkan 11% faster on decode — same direction.
https://github.com/ggml-org/llama.cpp/issues/21948

**But there is a second, opposite data point on Windows and on an RX 6700 XT.** A three-layer
patch — TheRock's `amdhip64_7.dll` + llama.cpp's `ggml-hip.dll` (ships gfx1030–gfx1036 code
objects) + TheRock's rocBLAS/hipBLASLt gfx103X kernels — makes Windows HIP work for gfx1031
even though official HIP fails to enumerate the card. Measured there (LM Studio 0.4.26,
Qwen3.5-9B Q4_K_M, same prompt, Windows 10, RX 6700 XT 12 GB): **ROCm 48.13 tok/s vs Vulkan
40.77 tok/s (+18%)**, 43.4 tok/s at 32K context. That is the project's own benchmark and the
only Windows 10 gfx1031 ROCm-vs-Vulkan decode pair found in the source audit
(`docs/sources-51-100.md` §66). It is a 12 GB XT, not our 10 GB non-XT, and a 9B dense model,
so the +18% is a prior, not a forecast.

Setup cost, revised:

- **Windows (1–3 h, no OS change):** install the HIP SDK, then replace the runtime, the llama.cpp
  HIP backend DLL and rocBLAS/hipBLASLt with TheRock's gfx103X builds. `HSA_OVERRIDE_GFX_VERSION`
  is not supported on Windows and is not needed with these DLLs.
- **Linux (3–6 h):** TheRock ships a `gfx103X-all` tarball whose kernels include gfx1031 natively
  (no override), and reporters confirm it fixes the FA assert that used to require a source patch.
  https://repo.amd.com/rocm/tarball-multi-arch/ (link and confirmation in #26702 comments)
- **Model risk, both routes:** QSA on the HIP path is suspected of falling back or syncing per
  token — #27856 shows a severe context cliff on gfx1151 that persists with `-fa off` and with
  `GGML_HIP_GRAPHS=OFF`, i.e. in the indexer/top-k/gather chain, not in FA.
  https://github.com/ggml-org/llama.cpp/issues/27856
  CUDA on the same model only decays mildly (18.5 → 15.7 tok/s at 30K). If HIP has the same
  weakness, our 250K decode could regress badly even while short-context decode and prefill win.

**Verdict:** two independent measurements disagree on decode (Linux XT: −15%; Windows XT: +18%),
so the only honest statement is "unknown on our card until measured". Prefill is consistently
much better (+85% / +18%). Given that a 250K prefill at 51–93 tok/s [M] costs 45–85 minutes,
this is the only lever in the report that attacks that wall — but it is a 1–3 hour Windows
experiment, not a 10-minute one, and it should be gated on the cheap residency check first.

---

## 3. Speculative decoding, now that the GPU does the expert work

### 3.1 The economics on this box are unusually favourable — up to a point

At 250K a verification pass costs:

```
fixed (weights + dispatch)      19.0 ms   [M] §1.1, nearly independent of draft count
indexer chain (per pass)        16.5 ms   [M] §1.1 — NOT per token
extra expert traffic            ~0.85 MB per extra distinct expert per layer
                                (6.75 MiB/layer for 8 experts, docs/qwen4-layout.md)
dense weights                   1.69 GiB per pass, shared by all draft tokens
```

So the marginal cost of drafting k tokens is mostly *more distinct experts*, and the revenue is
that one indexer chain serves k+1 tokens. Rough break-even [A]:

| accepted tokens per pass | ms/token | tok/s | vs 26.6 baseline |
|---|---:|---:|---:|
| 1.0 (no speculation) | 37.6 | 26.6 | 1.00× |
| 1.5 | 25.1 | 39.9 | 1.50× |
| 2.0 | 18.8 | 53.2 | 2.00× |
| 2.8 | 13.4 | 74.5 | 2.80× |

(Assumes 3 verify tokens, ~24 distinct experts/layer → +0.5 GiB/pass → +1.6 ms, pass cost
≈ 37.6 + 1.6 = 39.2 ms.) These are projections, not measurements.

Two constraints on k that come from this build's Vulkan code:

- `ggml_vk_use_mul_mat_vec_id()` uses the fast per-token path only when `ids->ne[1] <= 8`,
  i.e. **≤8 tokens in the ubatch** (ggml-vulkan.cpp:9278). Beyond that the expert matmuls grow
  super-linearly: issue #25356 measures `MUL_MAT_ID` going 166 → 440 µs (2.65×) crossing
  batch 8 → 12 on a many-expert MoE. https://github.com/ggml-org/llama.cpp/issues/25356
- 8 tokens × 8 experts already touches ~62 of 256 experts per layer (coupon collector) [A], so
  beyond k≈8 you approach "read all experts" = 6.89 GiB/pass.

**Therefore: cap total verify tokens at 8.** That single constraint rules out the stock ngram-mod
defaults.

### 3.2 Qwen4-specific MTP results (measured by others)

| setup | result | source |
|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL, M5 Max, `draft-mtp`, depth 1 | 91.2 → **118.5 tok/s** (1.30×) on code, 1.05× on prose | https://getrigbase.com/builds/mac-m5-max-128gb-qwen4-35b-a3b-unsloth-ud-q4-k-xl-llamacpp-mtp |
| Qwen4-35B-A3B Q4_K_M, RTX 4090, 1 draft | 157.9 → **177.7 tok/s** (+13%), **77% drafts accepted** | https://computingforgeeks.com/run-qwen4-35b-a3b-locally |
| same, 262 144 ctx, q8_0 KV, 1 draft | 42.9–45.2 → **48.4–49.3 tok/s** | same page |
| Qwen4-35B-A3B UD-IQ4_XS, 256K, `n-max 2` | "~1.3× decode" | https://zeljic.com/blog/running-qwen4-35b-a3b-locally-llama-cpp-vs-litert-lm |
| Qwen3.6-35B-A3B (same GDN/MoE family), MTP | 90% accepted, mean accepted length **2.80**, 45.8 tok/s | https://stridenote.net/ollama-mtp-speculative-decoding |
| Qwen3.8-27B, RTX 4090, MTP | 43.06 → **84.51 tok/s** (1.96×); prefill 428 → 299 t/s | https://llm-speed.com/blog/mtp-speculative-decoding-rtx-4090 |

Read this as: **MTP on Qwen4 is worth ~1.05–1.30×, not 2×.** The 2×+ MTP reports are on
dense Qwen3.x or on 4-draft configurations that our VRAM will not hold.

Caveat specific to us: enabling `draft-mtp` creates a *second* KV cache for the 1-layer draft
head, and issue #30005 documents the indexer cache "appearing twice (target + draft)" with
`--spec-type draft-mtp`, at ~400 MiB per device at 250K.
https://github.com/ggml-org/llama.cpp/issues/30005
On a box that is already ~1 GiB over budget (§1.2b), that may turn a 1.2× into an OOM or a
paging regression. **Check the startup log for two "creating indexer KV cache" lines and the
total VRAM before believing any MTP number.**

### 3.3 n-gram / prompt-lookup (no model, no extra VRAM)

| setup | depth | result | source |
|---|---|---:|---|
| Qwen3.6-35B-A3B IQ2_M, RTX 5060 Ti 16GB (CUDA) | 0 | 1.15× | https://www.reddit.com/r/LocalLLM/comments/1t8t0dx/ |
| same | 16K | **1.55×** | same |
| same | 32K | 1.55× | same |
| same | 65K | 1.43× | same |
| Qwen3.6-35B-A3B, RTX 3090, HackMD sweep of all spec modes | — | "none of them beat the baseline" | https://startupfortune.com/a-free-42x-speedup-for-llamacpp-reveals-the-real-2026-ai-cost-lever |

The two contradict each other and both are secondhand. The difference is workload: n-gram
drafting only pays when the output re-uses text that is already in context (quotes, refactors,
summaries, structured output). The 42×/140× prompt-lookup claims in circulation are measured on
repetition-heavy tasks and are explicitly called out as artifacts of `ignore_eos` in the 5060Ti
thread. **Do not expect a general-speedup number; expect a document-QA number.**

That said, verbatim document QA is the *best* case for prompt lookup: the answer tokens are
literally in the prompt, so a 24-token match is usually available. This is the one technique in
this report that is guaranteed output-identical (verification is exact, not approximate).

### 3.4 Draft model

A separate small draft model needs its own VRAM and its own prefill; the best measured Qwen-family
result (0.8B draft on a 5090, 1.78–2.50×) assumes 24 GB and a 0.8B model resident alongside.
https://zolotukhin.ai/blog/2026-05-08-why-mtp-heads-are-the-speculative-decode-draft-qwen3-a3b-deserves
On 10 GB with ~1 GiB negative headroom this is not testable. Skip.

### 3.5 What our build actually accepts, and the defaults to override

`--spec-type` is a **comma-separated list and accumulates** (`common/arg.cpp:4356-4365`), so
`--spec-type draft-mtp,ngram-mod` is valid. Types available in this tree: `none, draft-simple,
draft-eagle3, draft-mtp, draft-dflash, draft-dspark, draft-dflash2, draft-lilicorr, ngram-simple,
ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache`
(`tools/server/README.md:282`).

Defaults for ngram-mod in this tree are aggressive and wrong for a bandwidth-bound box:
`n_match = 24, n_max = 64, n_min = 48` (`common/common.h:376-380`) — it will only draft when it
has ≥48 matching tokens and will then verify up to 64 at once, which blows past the 8-token
vec-id limit and reads most of the expert table. Use `n_min 2..4`, `n_max 8`.

Rollback: `need_n_rs_seq()` sets `n_rs_seq = draft.n_max` **only for MTP/EAGLE3/DFlash/DSpark/
DFlash2/LiliCorr** (`common/common.h:418-429`), i.e. MTP gets the cheap bounded recurrent
rollback. Pure n-gram types do not, so on a GDN hybrid they rely on the generic state
stash/replay path. The 5060Ti result is on Qwen3.6-35B-A3B, also a GDN hybrid, which suggests it
works — but this specific build + model is **unverified** and is the first thing to sanity-check
(compare a 200-token continuation against the non-speculative run token by token).

---

## 4. KV cache at 250K

### 4.1 The memory model, from this tree

- The indexer cache is a second `llama_kv_cache` built with **the same `type_k`/`type_v`** as the
  attention cache and a single key head (`src/llama-kv-cache-msa.cpp:34-49`), with
  `kpool_row = 2` (raw key | pooled key) set in `src/models/qwen4exp.cpp:81`.
  **Consequence: there is no flag that shrinks the indexer cache independently of `-ctk/-ctv`.**
- It must track the attention cache cell for cell; there is an assert for it
  (`src/models/qwen4exp.cpp:475`), so you cannot shrink it by moving only the attention cache off
  the device.
- Measured sizes at 262 144 cells with q8_0: main 2720 MiB, indexer 680 MiB (2.72 KB/cell)
  — `docs/gpu-tdr-and-prefill.md`. At q4_0 both halve: **~1360 + ~340 MiB ≈ 1.7 GiB**.
- The doubling of the indexer row (raw+pooled) is a known, recent, deliberate change:
  issue #30005 tracks it (and its cost under `-sm tensor`).
  https://github.com/ggml-org/llama.cpp/issues/30005

### 4.2 Why "f16 KV was 33% faster per token" is probably a sparse-threshold artifact

In this build the Vulkan FA chooses its sparse (gather-2048) path only when
`KV >= max(4096, min_ratio * n_kv_max)` with `n_kv_max = n_sel ≈ 2048` (the top-k plus the
3-cell tail) and `min_ratio = 16` for **quantized** K/V, `2` for **f16** K/V
(ggml-vulkan.cpp:9605-9622, `kv_f16` and `min_ratio` at 9608-9611).

| KV type | sparse FA active from | at 16K context | at 250K |
|---|---|---:|---:|
| q4_0 / q8_0 | 32 768 tokens | **dense over all 16K keys** | sparse |
| f16 | 4 096 tokens | sparse | sparse |

So an f16-vs-q4_0 comparison at 16K is really **sparse-vs-dense**, not precision-vs-precision.
At 250K both are sparse and the f16 advantage should collapse to the dequant cost inside the
gather kernel [I — one 10-minute A/B settles it, and it needs `-c 32768` to fit f16 anyway].
Note also that **mixed `-ctk f16 -ctv q4_0` does not get the f16 threshold** (`kv_f16` requires
both), so mixed precision buys nothing here except bytes.

### 4.3 External KV-quant speed data (all on other backends)

| source | setup | f16 | q8_0 | q4_0 |
|---|---|---:|---:|---:|
| secondhand 2×3090 256K table: https://vramcalculator.com/llama-cpp-performance-flags | 256K decode | 22.3 | 15.2 | 14.0 |
| RDNA4 R9700, as quoted there from llama.cpp #27796 (not read directly) | 16K | 23.44 | 22.43 | 18.56 |
| DGX Spark: https://runtimereview.co/posts/llama-cpp-kv-cache-quantization-and-memory-tradeoffs | 110K | 38.0 | 25.0 | 24.0 |

The spread (0% to 60%) is backend- and depth-dependent, but the direction is consistent:
**quantized KV costs decode throughput, and the cost grows with depth.** Our 26.6 tok/s at 250K
with q4_0 may therefore be paying a dequant tax that a *shorter* context with a *better* KV type
would not pay.

### 4.4 The lever that follows: trade context for KV precision at constant VRAM

At 128K with q8_0: main 1360 + indexer 340 ≈ **1.7 GiB** — the same VRAM as 250K with q4_0 —
while the indexer scan is halved (n_pool 32 768 instead of 65 536) and the FA gather reads q8_0
instead of q4_0 [A]. Predicted: fixed 19.0 + indexer ~8.3 = **~27.3 ms = 36.6 tok/s (+38%)**.
That is the single cheapest structural win available without touching code, *if* 128K is an
acceptable window.

f16 at 128K (2.7 + 1.4 = 4.1 GiB) does **not** fit; do not bother.

### 4.5 Flags that do nothing for the indexer

- `--swa-full`: qwen4exp never sets an SWA pattern (`is_swa()` is false for every layer —
  no `set_swa_pattern` call in `qwen4exp.cpp`), so this is a no-op.
- `--no-kv-offload` / `-nkvo`: moves K/V to host memory. FA then reads over PCIe; catastrophic
  at 250K. Do not test.
- `-ctk q8_0` alone (K better, V q4_0): costs ~+0.85 GiB at 250K (K doubles, and the indexer K
  with it). Does not fit alongside 250K.

---

## 5. Flag inventory — what plausibly matters for a GPU-resident-expert decode loop

Descriptions verified against `build/llama-qwen4/common/arg.cpp` in this tree.

| flag | what it actually does | matters here? |
|---|---|---|
| `--repack` / `-nr` | enables extra CPU buffer types so quantized weights are **repacked for AVX2/AVX512 CPU matmul** (arg.cpp:2418-2424) | **No.** All matmuls that matter are on the GPU. Zero effect, 0 min to confirm. |
| `--no-op-offload` | stops the scheduler from running host-tensor ops on the device (arg.cpp, "whether to offload host tensor operations to device", default true) | **Maybe.** The PLE `GET_ROWS` is a host op; if the scheduler is uploading/copying around it each token this could shave a sync. 5-min A/B, expected 0–3%. |
| `-cram, --cache-ram N` | server-side **prompt cache in host RAM** (arg.cpp:1707) | **No effect on decode.** With 16 GB RAM and an 11 GiB file mapping, cap it (`-cram 2048`) so the cache does not evict the PLE pages. Indirect, small. |
| `--numa` | NUMA placement strategies (arg.cpp:2710) | **No.** Single socket. |
| `--prio N` | process/thread priority (arg.cpp:1555) | Marginal. `--prio 2` is free; only helps if something else on the box competes. |
| `--no-host` | "bypass host buffer allowing extra buffers to be used" | Unclear; changes small-tensor placement. Not worth testing before the profile. |
| `--cpu-mask` / `--cpu-range` | CPU affinity for the compute threads | Tiny. With `-t 6` on 6c/12t, pinning to physical cores (0,2,4,6,8,10) avoids SMT siblings; only affects the PLE lookup + sampling path. |
| `--no-mmap` / `-lm none` | loads everything into anonymous RAM | **Harmful.** The 11 GiB PLE table would become resident RAM on a 16 GB box. Keep mmap. |
| `-ub` / `-b` | ubatch/batch for **prompt processing** | **No decode effect**: at decode the ubatch is 1 token (or 1+k drafts). Only tune for prefill, and note that `-ub 512/2048` previously wedged this box (`docs/gpu-tdr-and-prefill.md`); `TdrDelay=60` is now set but unproven. |
| `--fit off` | already used; without it llama.cpp silently shrinks `-c` | Keep. |
| `-t 6` | CPU threads | Only the PLE path + sampling; 2–4 threads is probably enough, but the difference is microseconds. |
| `--override-kv qwen4exp.attention.indexer.top_k=int:1024` | halves `top_k` at load time | Changes model behaviour (fewer attended cells) and only shrinks the *selection/gather*, not the 65K-way scoring. 3–8% at best [A], with a quality gate required. |

---

## 6. Vulkan-specific tuning

Environment variables that exist in this tree (extracted from `ggml-vulkan.cpp`), with the ones
that can matter for a batch-1 MoE decode:

| env var | effect | verdict |
|---|---|---|
| `GGML_VK_PERF_LOGGER=1` (+`_FREQUENCY`, `_CONCURRENT`) | per-op µs/count/GFLOPS dump (ggml-vulkan.cpp:6288, 18758) | **Run this first.** Diagnostic, no perf cost beyond timestamps. |
| `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` | stops using host-visible VRAM for buffers | **Test first.** Measured 11% on a Windows RTX 3060 (#33498) where WDDM had spilled 3.5–4.5 GB of a 12 GB card into system memory. Not yet measured on this box. |
| `GGML_VK_MAX_NODES_PER_SUBMIT` | nodes per submit; **default 100** (ggml-vulkan.cpp:5155-5159) | Untested lever. A decode step is ~800+ nodes → 8+ submits and timeline waits. Try 1000. 5 min, unknown payoff. |
| `GGML_VK_FORCE_MMVQ` / `GGML_VK_DISABLE_MMVQ` | force/disable the quantized mat-vec path | Worth one A/B if the profile shows `MUL_MAT` (non-ID) time. For batch 1, mmvq should already win. |
| `GGML_VK_DISABLE_FUSION=1` | disables op fusion | Diagnostic only — fusions are a win; expect it to be slower. |
| `GGML_VK_FA_SPARSE_DISABLE=1` | forces dense FA even above the sparse threshold | **Diagnostic**: proves how much of the 250K token is the gather vs the mask. |
| `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` | turns off int-dot | Diagnostic; our card reports `int dot: 1`, so this should be a regression. |
| `GGML_VK_DISABLE_COOPMAT` | disables KHR cooperative matrix | **Moot.** RDNA2 does not expose `VK_KHR_cooperative_matrix`; the device line prints `matrix cores: none` (see the RX 6700 XT Vulkan log in #26702). There is no matrix-core path to win here. |
| `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` | disables the graph optimiser | Diagnostic only. |
| `GGML_VK_GDN_CM`, `GGML_VK_SSM_CM`, `GGML_VK_DISABLE_GDN_CHUNKED` | chunked-prefill paths for the GDN/SSM layers | Relevant to the 31 recurrent layers at **prefill**, not at decode. |

Build options: nothing RDNA2-specific helps. There is no coopmat path, `-march=native` only
affects the CPU side, and the shaders are already compiled with the subgroup size the driver
reports (32). Upstream work that *would* help (`vulkan: MOE aware mul_mat_id tile selection`,
PR #29182, RDNA2-measured; `mul_mat_id` duplicate handling, PR #29998) is about prefill tile
selection, not batch-1 decode, and #29182's own numbers are prefill.
https://github.com/ggml-org/llama.cpp/pull/29182 · https://github.com/ggml-org/llama.cpp/pull/29998

---

## 7. Ranked experiments, with exact commands

Baseline for all of these:
`llama-server -m <model> -ngl 99 -ot per_layer_token_embd=CPU --fit off -fa on -ctk q4_0 -ctv q4_0 -c 262144 -ub 256 -b 1024 -t 6 -np 1`
Measure decode only, same prompt, prompt cache warm, 2 runs, report `predicted_per_second`
and (when speculating) `draft_n` / `draft_n_accepted`.

### 7.1 (1) Residency / WDDM spill check — 5 min, the highest-value measurement

```
set GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
llama-server ... (unchanged flags, add -lv 4 once to read buffer sizes)
```

Compare against the same run without the variable, and watch Task Manager → Performance →
GPU → "Dedicated GPU memory" during decode in both. Also check that the *sum* of the model
buffers + KV buffers reported at load is ≤ ~9.3 GB; if it is ~10.3 GB, part of it is in system
RAM by definition. Gate: any decode gain ≥5%, or a visible residency improvement, keeps the
variable set permanently.

### 7.2 (2) n-gram prompt-lookup — 10 min, expected 1.2–1.5×

```
--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 8
```

Why these numbers: `n_max 8` keeps the verify ubatch at ≤8 tokens, which is the
`use_mul_mat_vec_id` boundary in this build (ggml-vulkan.cpp:9278) and roughly the point where
the union of experts stops being cheap; `n_min 2` overrides a default of 48 that would make it
almost never draft. Test on the real workload (a 250K document with quoted answers), not on
prose. Gate: ≥1.2× or drop it.

### 7.3 (3) 128K + q8_0 KV — 10 min, expected 1.25–1.4×

```
-c 131072 -ctk q8_0 -ctv q8_0
```

Same VRAM as today, half the indexer scan, no q4_0 dequant in the gather, and it stays above the
32K sparse-FA threshold. This is the honest answer to "is a smaller window with better KV faster
than 250K with q4_0": yes for q8_0, and f16 still does not fit. Gate: ≥1.2× at 128K accepted as
a real trade only if the workload tolerates the smaller window.

### 7.4 (4) MTP on top — 15 min, +10–30% over (2)

```
--spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-ngram-mod-n-max 8 --spec-ngram-mod-n-min 2
```

Watch the log for a **second** "creating indexer KV cache" line and for total VRAM (#30005).
If residency is already marginal, MTP will make things worse; run (1) first. Note `--spec-type`
takes a comma list in this build, so stacking is legal.

### 7.5 (5) Residency A/B at constant depth — 10 min, diagnostic

Run the *same* depth-0 decode twice, only `-c` changes:

```
-c 32768   (KV ≈ 0.22 GiB)
-c 262144  (KV ≈ 1.7 GiB)
```

At depth 0 the indexer scans ~nothing in both arms, so a difference is residency, not attention.
If 32K is materially faster, ~1 GiB is being paged over PCIe every token. Fixes are then cheap
(`-c 131072`, or `--n-cpu-moe 2` to move two expert stacks to RAM: costs ~13 MB/token over PCIe
≈ 1 ms, frees ~0.4 GiB). Gate: ≥15% difference means residency is in play.

### 7.6 (6) HIP/ROCm — 1–3 h (Windows DLL swap) or 3–6 h (Linux)

Only worth it if prefill is the binding term, or if (1)–(5) fail and decode needs a different
backend. Windows route: HIP SDK + TheRock `amdhip64_7.dll` + `ggml-hip.dll` + TheRock
rocBLAS/hipBLASLt gfx103X (`docs/sources-51-100.md` §66, measured +18% decode on a 6700 XT).
Linux route: TheRock `gfx103X-all` tarball. Validate QSA decode at depth first (#27856).

### 7.7 (7) Vulkan env / submit tuning — 10 min, 0–5% plus the profile

```
GGML_VK_PERF_LOGGER=1 GGML_VK_MAX_NODES_PER_SUBMIT=1000
```

Then a second run with `MAX_NODES_PER_SUBMIT` unset, and read the perf-logger table (§1.5).

### 7.8 (8) indexer `top_k` override — 15 min, 3–8%, quality risk

```
--override-kv qwen4exp.attention.indexer.top_k=int:1024
```

Halves the gather and the top-k output; does **not** reduce the 65K-way scoring, which §1.3 says
is the expensive part. Expect little. Requires a recall check before use.

---

## 8. The one experiment to run first

**Force device-local allocations and read the real residency.** It is five minutes, one
environment variable, cannot change model output, and it is the only cheap test of the largest
unexplained number in the whole cost model: 12.5 ms of the 19.0 ms fixed floor (§1.2). The
mechanism is documented on Windows (llama.cpp #33498: WDDM puts part of the model in system
memory while reporting VRAM as free, up to 11% decode on a 12 GB card — and that card had ReBAR
*on*, while ours is off), and if even 0.25 GB/token is crossing PCIe, that alone accounts for the
missing time.

```
set GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1

llama-server -m <model> -ngl 99 -ot per_layer_token_embd=CPU --fit off -fa on \
  -ctk q4_0 -ctv q4_0 -c 262144 -ub 256 -b 1024 -t 6 -np 1
```

Protocol: same 250K document, prompt cache warm, 256 output tokens, temperature 0, two runs with
the variable and two without, interleaved. While decoding, read Task Manager → GPU → "Dedicated
GPU memory"; at load time read the `-lv 4` buffer report and check the sum is ≤ ~9.3 GB.
Record `predicted_per_second` and the residency figure for each arm.

Kill criterion: no change in tok/s **and** no change in residency → residency is not the problem,
unset it and go straight to §7.2 (n-gram), which is the highest expected *throughput* gain in
the table.

If it does move, the follow-ups in order are §7.5 (find how much is being paged), §7.3 (128K +
q8_0, which also gives back ~0.9 GiB of KV), and only then §7.2.

---

## 9. Beyond flags: the one structural idea worth costing out

The indexer chain is **per pass, per layer, O(n_kv/4)**, and all 10 full-attention layers run
their own selector on the same hidden state. If the ten selections agree well (they should: same
input, adjacent depth, near-identical queries), computing the selection **once per token and
reusing it for all 10 layers** cuts the context term by up to 10×, i.e. 16.5 ms → 1.7 ms, which
would take 250K decode from 26.6 to ~45–48 tok/s with no quality change beyond the selection
approximation [I].

Order of work: (1) dump the per-layer `top_k` indices for a few hundred tokens at 64K and compute
pairwise Jaccard; (2) if the mean is >0.8, implement a "selection sharing" patch (compute at
layer 3, reuse for 7…39, refresh every other token); (3) gate on the same 10-question recall set
used elsewhere in this repo. That is a patch, not a flag, so it is out of scope for this report —
but it is the only idea here that attacks the term that dominates at 250K.

---

## 10. Explicitly unverified / conflicting

1. **The 19 ms floor's cause.** §1.2(a) and (b) both fit the data. No measurement yet separates
   them. The residency test (§7.1) plus `GGML_VK_PERF_LOGGER` plus the `-c` A/B does.
2. **Resident VRAM arithmetic does not close.** 6.89 + 1.69 GiB of weights + ~1.7 GiB of q4_0 KV
   at 250K ≈ 10.3 GiB on a ~9.3 GiB budget. Either one of the quoted sizes is measured at a
   smaller context, or Windows is spilling. This is the single most important number to
   re-measure (`-lv 4` startup log + Task Manager "Dedicated GPU memory" during decode).
3. **The 11% WDDM figure is from an RTX 3060 with ReBAR on** (#33498), not from this card. The
   direction is documented; the magnitude on a 250 MB BAR with a 6.89 GiB expert stack is
   unknown and could be much larger or zero.
4. **"f16 KV is 33% faster per token" is not a precision result.** §4.2 gives a source-level
   mechanism (sparse threshold 4K vs 32K) that explains it as a dense-vs-sparse artifact at 16K.
   Not measured; the A/B is cheap but f16 does not fit at 250K, so it can only be tested at ≤32K.
5. **No published MoE benchmark exists for gfx1031 + Qwen4 + Vulkan.** Every MoE number in §1.5
   is RDNA3/RDNA4 or gfx1151. The dispatch-granularity mechanism is architecture-independent in
   principle, but the magnitude on 36 CUs is not established.
6. **Qwen4 MTP gains are 1.05–1.30×**, not the 2× that circulates for Qwen3.x dense models. The
   ngram-mod 1.55× is CUDA, 16K, secondhand, and contradicted by a 3090 sweep that found no gain
   at all. Treat both as priors to test, not as expected values.
7. **ngram-mod on a GDN hybrid in this exact build** may use the generic state-stash rollback
   instead of the bounded `n_rs_seq` path (§3.5). Unverified; check output identity, not just speed.
8. **HIP prefill numbers are from Gemma-4-12B dense**, not a 35B MoE with QSA. The +85% may not
   transfer, and #27856 suggests the QSA chain is specifically weak on HIP.
9. **The "42×/140×" prompt-lookup claims** are real measurements of a degenerate workload
   (`ignore_eos` forcing loops). They are not a forecast for document QA.

---

## Sources

Primary (measured, with artifacts):

- llama.cpp #33270 — Vulkan MoE decode, RDNA4, ~25% of bandwidth, dispatch granularity: https://github.com/ggml-org/llama.cpp/issues/33270
- llama.cpp #21948 — `MUL_MAT_ID` dominant on Vulkan, context-independent, Vulkan vs patched ROCm: https://github.com/ggml-org/llama.cpp/issues/21948
- llama.cpp #15163 — RDNA2 lacks `VK_KHR_cooperative_matrix`, `MAT_MUL_ID` slow, RX 6800 perf-logger dumps: https://github.com/ggml-org/llama.cpp/pull/15163
- llama.cpp #25356 — decode cliff at 8→12 tokens, `use_mul_mat_vec_id` threshold: https://github.com/ggml-org/llama.cpp/issues/25356
- llama.cpp #26702 — ROCm gfx1031 build report, pp/tg table, TheRock 7.14: https://github.com/ggml-org/llama.cpp/issues/26702
- llama.cpp #27856 — qwen4exp context cliff on HIP/gfx1151, QSA suspicion: https://github.com/ggml-org/llama.cpp/issues/27856
- llama.cpp #28012 — qwen4exp decode grows with context, indexer re-pools, top-k as mask: https://github.com/ggml-org/llama.cpp/issues/28012
- llama.cpp #27992 — `get_prev_tokens` O(used) scan, 46 ms/token at 170K (fixed upstream): https://github.com/ggml-org/llama.cpp/pull/27992
- llama.cpp #30005 — QSA indexer cache doubled by kpool row, second cache under `draft-mtp`: https://github.com/ggml-org/llama.cpp/issues/30005
- llama.cpp #27796 — RDNA4 KV-type decode table (quoted secondhand): https://github.com/ggml-org/llama.cpp/issues/27796
- llama.cpp #33498 — Windows WDDM spills host-visible Vulkan buffers to system memory: https://github.com/ggml-org/llama.cpp/issues/33498
- llama.cpp #29182, #29998 — MoE `mul_mat_id` tile selection / duplicate handling (prefill): https://github.com/ggml-org/llama.cpp/pull/29182 · https://github.com/ggml-org/llama.cpp/pull/29998

Qwen4-specific speed reports (secondary):

- Qwen4 MTP on M5 Max, 1.30×/1.05×: https://getrigbase.com/builds/mac-m5-max-128gb-qwen4-35b-a3b-unsloth-ud-q4-k-xl-llamacpp-mtp
- Qwen4 at 262 144 ctx, KV sizes, 4090 MTP +13%: https://computingforgeeks.com/run-qwen4-35b-a3b-locally
- Qwen4 256K, MTP n-max 2 ≈1.3×: https://zeljic.com/blog/running-qwen4-35b-a3b-locally-llama-cpp-vs-litert-lm
- Qwen4 on RX 9070 XT Vulkan + MTP + `--n-cpu-moe`: https://runitlocal.site/test/qwen4-35b-a3b

Speculation and KV background (secondary, use with care):

- ngram-mod 1.15/1.55/1.43× on Qwen3.6-35B-A3B IQ2_M: https://www.reddit.com/r/LocalLLM/comments/1t8t0dx/
- Counter-result: no spec mode beat baseline on a 3090 sweep: https://startupfortune.com/a-free-42x-speedup-for-llamacpp-reveals-the-real-2026-ai-cost-lever
- MTP acceptance 2.80 tokens, 90%: https://stridenote.net/ollama-mtp-speculative-decoding
- MTP 1.96× on 4090 (Qwen3.8-27B): https://llm-speed.com/blog/mtp-speculative-decoding-rtx-4090
- MTP vs draft model, SSM rewind tax: https://zolotukhin.ai/blog/2026-05-08-why-mtp-heads-are-the-speculative-decode-draft-qwen3-a3b-deserves
- KV quant decode cost, 2×3090 256K: https://vramcalculator.com/llama-cpp-performance-flags
- KV quant decode cost, DGX Spark 110K: https://runtimereview.co/posts/llama-cpp-kv-cache-quantization-and-memory-tradeoffs
- Windows HIP SDK gfx1031 support table: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/shared/hipsdk/reference/system-requirements.html
- gfx1031 has no prebuilt HIP math libraries: https://github.com/ROCm/ROCm/issues/2770

Local (this tree, commit `7a7142b`) — the only place the QSA/indexer model is authoritative:

- `src/models/qwen4exp.cpp` — `build_qsa_sel` (819-956), `build_attn_qsa` (959-1016), PLE n-gram (1320-1364)
- `src/llama-kv-cache-msa.cpp:34-49` — indexer cache shares `type_k`/`type_v`, one head, 128 dims
- `src/llama-kv-cells.h:399-411` — `seq_pos_tok_le` is O(log n) (the #28040 fix is present)
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp:9605-9622` — sparse FA gate and `min_ratio` 16 vs 2
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp:9278` — `use_mul_mat_vec_id` at `ids->ne[1] <= 8`
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp:13411-13540` — Vulkan `TOP_K` multi-pass reduction
- `ggml/src/ggml-vulkan/ggml-vulkan.cpp:18758` — `GGML_VK_PERF_LOGGER` output format
- `common/common.h:376-380, 418-429` — ngram-mod defaults; `n_rs_seq` only for MTP-family
- `common/arg.cpp:2418-2424, 4356-4365` — `--repack` is a CPU repack; `--spec-type` is a list
