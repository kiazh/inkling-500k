# Inference-engine survey: what actually moves our two binding terms

Compiled 2026-12-10. Target: Qwen4-35B-A3B (40 Main banks + 1 MTP, 256 routed experts top-8,
30 gated-delta-net + 10 QSA layers with a top-2048 indexer) at a 250,112-token window on a
10,224 MiB RX 6700 / i7-11700KF / 32 GB DDR4 box.

Every engine below is tagged **[measured here]**, **[reported by them]**, or **[method only]** -
the method is the harvest, the product is not.

## Our own ledger, so the survey has a reference point

From llama.cpp's `-v` buffer accounting at 250,112 cells, 208 experts, MTP d4, q4_0 KV:

| term | MiB | O(n_ctx)? | removable by |
|---|---:|---|---|
| model weights on GPU | 7,597.62 | no | `-ncmoe N`, `-ot` |
| main KV (10 QSA layers) | 1,374 | **yes** | KV dtype, paging |
| indexer KV | 343 | **yes** | KV dtype |
| recurrent state (30 GDN layers) | 71.49 | **no** | dtype |
| main compute | 475.52 | no | `-ub` |
| MTP draft KV + indexer KV | 610 | **yes** | window, dtype |
| **MTP draft compute** | **405.13** | no | `--spec-draft-n-ubatch` |
| h_nextn | 32.03 | no | - |
| **total** | **~10,909** | | ceiling 8,500 -> remove 2,409 |

Measured trade for whole-layer offload, 250K, GPU KV, MTP d4 **[measured here]**:

| ncmoe | VRAM | code tok/s |
|---:|---:|---:|
| 8 | 9,452 | 81.7 |
| 10 | 9,181 | 74.0 |
| 12 | 8,911 | 71.7 |
| 8, host-visible **off** | 9,452 | **11.8** |

So one offloaded layer costs **135 MiB and ~2.5 tok/s**. The binding question is not "how much
can we offload" but "why does offload cost anything at all".

## 1. Where the offload cost actually comes from

**Correction to the ledger above:** `token_embd` (272.81 MiB) is `iq4_nl`, cannot use `Vulkan_Host`,
and already sits in `CPU_Mapped` in every run, so the 7,597.62 MiB `Vulkan0 model buffer` never
contained it and `-ot token_embd=CPU` is a no-op here. That removes one of the three "free" trims
from every earlier estimate.

### llama.cpp #25859 - serial H2D expert copies keep the GPU idle **[method only]**

Title: *"Offloaded-MoE prefill leaves the GPU idle waiting on serial expert H2D copies
(single-GPU -ncmoe)"*. The author's own diagnosis, which matches our numbers:

- the selective copy path must **read routing ids back D2H** before it knows what to upload, and
  that readback is a hard sync point: compute produces ids, pipeline stalls, then uploads begin;
- at prefill batch sizes the selection is pointless - *"at pp2048 the union of experts selected
  across the batch is essentially all of them (256/256 for Qwen3.6-35B-A3B on nearly every
  layer). You pay the sync to learn 'upload everything.'"*;
- the fix that lets a second stream overlap: **past a batch-size threshold, skip the ids readback
  and stream the layer's full expert tensors**.

This is the published version of the effect we measured as 11.8 tok/s (host-visible off) versus
81.7 (host-visible on) at identical VRAM.

### llama.cpp #21590 - Vulkan staging buffer is synchronous per copy **[method only + numbers]**

`ggml_vk_buffer_write_2d_async` checks whether the **source** is pinned, never whether the
**destination** is host-visible. With Resizable BAR / SAM the device buffer is already
`eDeviceLocal | eHostVisible | eHostCoherent` and mapped (`buf->ptr`), but the mapped pointer is
never used:

```
current:  CPU memcpy -> staging buffer -> vkCmdCopyBuffer -> fence wait (blocking)
with SAM: CPU memcpy -> device-local via BAR (no submission, no wait)
```

Reported on an RX 9070 XT, Gemma 4 26B-A4B, all experts on CPU **[reported by them]**:

| setup | pp128 | tg128 |
|---|---:|---:|
| mmap (default) | 116 | 27.0 |
| `-mmp 0` / `--load-mode none` | **291** | 26.4 |

Maintainer's confirmation is the useful part: *"without mmap it will already allocate the weights
to device-mapped host memory, so copies to the GPU avoid the staging copy. The mmap default is
not ideal."* Note their **tg128 did not move** - this fixes transfers, not idle-waiting compute.

Kernel-side caveat for a real patch: the mapped write needs a host->shader barrier and must be
ordered against prior commands on the same queue, which is why upstream syncs every staging
copy (one shared staging buffer, so it must wait before reuse).

### Ostinato (arXiv 2611.11533) - the execution model that removes the cost **[method only]**

A llama.cpp-derived CPU-GPU MoE engine for local agents. Its measurement of the trade:

| path for one cold expert (MXFP4, 13.4 MB) | cost |
|---|---:|
| read from host RAM at 87 GB/s | 0.154 ms |
| + CPU execution per routed token | +0.046 ms |
| **copy over PCIe 4.0 at 25 GB/s** | **0.535 ms** |
| GPU compute of a resident route | ~0.02 ms |

So **CPU execution is ~2.7x cheaper than copying** until an expert is reused by ~11 tokens in
one pass. Consequences they measure:

- whole-layer placement (our `-ncmoe`): DeepSeek-V4-Flash **47.4 ms/token**;
  llama.cpp's expert cache: **31.4 ms/token**;
- **cross-layer per-expert residency leaves 2.2-8.5x fewer cold decode routes than whole-layer
  placement at matched GPU bytes** - i.e. our `-ncmoe` is the *worst* use of a byte of VRAM;
- a serial CPU||GPU split costs **+4.9 ms/step**; the gain only exists when the branches overlap;
- one CUDA graph per GPU with *zero slots* (all-zero expert slots that absorb cold positions so
  kernel shapes stay fixed): decode 29.36 -> **27.43 ms/step**;
- end to end: median tool-turn waits 2.5-6.6x lower, sessions 1.36-3.83x faster.

**This is the port that makes offload nearly free, and it is per-expert, not per-layer.**

### ik_llama.cpp `-fmoe` **[reported by them]**

The fork the community calls the reference for hybrid CPU/GPU offload. In Ostinato's comparison
table, ik_llama.cpp with a 1,152-token upload threshold reaches **111.8** and **98.3 tok/s**
decode versus **47.1** and **46.7** for upstream llama.cpp's cache, on the same models and GPUs.
Its distinguishing feature is `-fmoe`, which runs part of the MoE on CPU and part on GPU
concurrently rather than choosing one path per pass.

## 2. Where the KV cost actually comes from

Our KV is 1,374 + 343 (main + indexer) and the draft's 610. Several published methods attack it:

| method | mechanism | status |
|---|---|---|
| **PagedAttention** (vLLM) | KV in fixed-size blocks + block table, no contiguous per-request allocation | method only |
| **NInfer `context_capacity`** | startup-sized **byte pool**, separate from logical `max_context`; KV allocated on demand inside it; **8 GiB pinned-host** backing default on RTX 5090; pressure reclaims prefixes or pauses/replays a request | method only |
| **KIVI** | 2-bit KV with per-channel quantisation for keys, per-token for values | method only |
| **Quest** | page-level criticality metadata so attention reads the pages that matter | method only |
| **StreamingLLM** | attention sinks + sliding window | method only |
| **NInfer `k8v4` / `nvfp4` KV** | 8-bit K with 4-bit V; 4-bit with block scales | method only |

The important structural fact for this box: **only 10 of our 40 layers carry an O(n_ctx) cache**;
the other 30 are gated-delta-net with a fixed recurrent state (71.49 MiB, independent of n_ctx).
So every KV idea should be applied to those 10 QSA layers and to the indexer, and to nothing else.

NInfer's Qwen4 numbers, for scale **[reported by them]**: FP8 KV, 260,107-token prompt, MTP0
decode **320.8 tok/s at 3.1 ms/step** versus 3.0 ms at 8K - context is almost free for them
because the card has ~1.8 TB/s and the pool is sized before the window is granted.

## 3. Speculation: where our 3x on code comes from, and what it costs

| engine | drafter | cost | acceptance |
|---|---|---|---|
| ours (MTP d4) | nextn bank in the same GGUF | **610 KV + 405 compute** | high on code |
| NInfer (DFlash2 K=7) | **5-layer, sliding_window=2048**, Q8/BF16 + full-vocab Q4 A16 head | O(2048) | 92.1% structured / 55.5% copy-edit |
| GreenBoost | MTP d2 | - | 54 -> 104-115 tok/s on 12 GB |
| ours (ngram-simple) | none | ~3 MiB | 33.2 -> 45.7 on host KV |

The drafter being **windowed** is the whole reason NInfer can afford DFlash2 while we cannot:
their draft KV does not scale with the request. Their `--spec-length-policy adaptive` also
shortens or bypasses verification per step, which is what a fixed depth cannot do.

## 4. CPU-side execution of low-bit experts

Our experts are IQ1_S (~1.56 bits). Two projects target exactly this on CPU:

- **T-MAC** (Microsoft): lookup-table kernels for low-bit weights on CPU, reported several-fold
  over llama.cpp's CPU path at 1-2 bits.
- **bitnet.cpp** (Microsoft): ternary/1-bit LUT kernels.
- **KTransformers**: keeps every routed expert on the CPU with AVX-512/AMX/BF16 compute, GPU
  attention, and host callbacks into a single CUDA graph; 13.6 tok/s generation on a 671B model.
- gpuwerk's bandwidth table **[reported]**: Qwen3.6-35B-A3B at Q4 with ~1.01B active expert
  params reads **0.63 GB/token**, giving a 143 tok/s ceiling at 89.6 GB/s DDR5, with real runs at
  40-60% of ceiling.

At IQ1_S our active expert bytes are ~0.20 GB/token, so the DDR4 ceiling (~51 GB/s) is ~250 tok/s
and the binding cost on CPU is compute and small-GEMV latency, not bandwidth. That is why the
measured all-experts-on-CPU path here is **25.8 tok/s**, not 100.

## 5. Ranked conclusions for this box

1. **The one genuine path to 100 tok/s at 250K under 8,500 MiB is demand-paged KV.** With 250K
   *configured* but only ~40K *used*, KV drops from 1,717 to ~275 MiB, which removes 1,442 MiB -
   more than the entire deficit - with the KV and the speculation still fully on the GPU. NInfer
   ships exactly this; vLLM's PagedAttention is the same idea. Nothing else on this list closes
   the gap without giving up speed.
2. **Second best: 2-bit KV on the 10 QSA layers** (KIVI-style), which halves 1,374 to ~687 and
   buys back ~5 layers of residency.
3. **For an immediately usable improvement: per-expert residency (Ostinato/Fiddler) instead of
   whole-layer `-ncmoe`, plus overlapped split execution.** Same bytes, 2.2-8.5x fewer cold
   routes, and it is the difference between paying 2.5 tok/s per offloaded layer and paying ~0.
4. **Free/cheap levers measured here and not yet spent:** MTP draft compute (`--spec-draft-n-ubatch`)
   and main compute (`-ub 128`). Corrections from measurement:
   - **`--spec-draft-n-ubatch 16` is not free**: it frees ~170 MiB and collapses code decode from
     72 to 12 tok/s, because a draft batch that small starves the draft context.
   - **`token_embd` was never on the GPU.** It is `iq4_nl`, cannot use `Vulkan_Host`, and already
     lands in `CPU_Mapped` (272.81 MiB) in every run, so `-ot token_embd=CPU` changes nothing.
   - `-ub 128` saves **87 MiB** (compute 530.27 -> 442.94 at 250K), real but small.
   - So the honest lever total is ~87-250 MiB, not the ~873 I estimated, and whole-layer offload
     remains the only large knob.
5. **Do not** pursue: whole-layer offload without overlap (#1 above says it is the worst
   placement), larger `--moe-cache-mib` on Vulkan (measured 20.7 at 5500 vs 25.8 at 3000),
   host KV without the indexer pinned (3.9 tok/s), or `--fit on` (aborts with explicit `-ngl`).

## Sources

- Ostinato: <https://arxiv.org/abs/2611.11533>
- llama.cpp #25859 serial H2D stalls: <https://github.com/ggml-org/llama.cpp/issues/25859>
- llama.cpp #21590 Vulkan SAM/staging bypass: <https://github.com/ggml-org/llama.cpp/issues/21590>
- llama.cpp #20757 two-tier expert cache (Vulkan POC, RX 9070 XT):
  <https://github.com/ggml-org/llama.cpp/issues/20757>
- NInfer (Qwen4-35B-A3B): <https://github.com/Neroued/ninfer>
- ik_llama.cpp: <https://github.com/ikawrakow/ik_llama.cpp>
- KTransformers: <https://github.com/kvcache-ai/ktransformers>
- gpuwerk `--n-cpu-moe` bandwidth math: <https://gpuwerk.com/blog/moe-cpu-offload-llama-cpp/>
- T-MAC: <https://github.com/microsoft/T-MAC>; bitnet.cpp: <https://github.com/microsoft/BitNet>
- vLLM PagedAttention: <https://arxiv.org/abs/2309.06180>; KIVI: <https://arxiv.org/abs/2402.02750>
