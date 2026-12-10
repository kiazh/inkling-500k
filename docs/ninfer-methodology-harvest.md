# NInfer methodology harvest (Neroued/ninfer)

Read 2026-12-10. Source: <https://github.com/Neroued/ninfer>.

**Product status on our box: unusable.** Linux only, CUDA `sm_120a` (RTX 5090) / `sm_121a`
(DGX Spark), C++20 + CUDA 13.4, gfx1031 has no rocBLAS path on Windows. None of that matters
here - this is the closest published system to our target, and the method is what we take.

It matters *because it ships Qwen4-35B-A3B as a first-class target*: the same architecture,
the same 40 Main banks + 1 MTP bank, the same PLE table, the same GDN linear state, the same
QSA attention with an indexer, and the same DFlash2/MTP speculation family. Where our numbers
disagree with theirs, the disagreement is about *layout and scheduling*, not about the model.

## What they measured (their box, quoted)

RTX 5090, 32 GiB, 2026-12-05:

- artifact `31.86 GiB` v3: **calibrated W4A4 NVFP4 routed MoE experts**, row-scaled **FP8**
  projections / shared experts / embedding / output head, **paged NF4 PLE table ~10.73 GiB**,
  **full-vocabulary Q4 proposal head**, and a
  **5-layer causal sliding-window DFlash2 draft model (`block_size=8`, `sliding_window=2048`,
  Q8/BF16 mixed precision)**.
- device weights **19.56 GiB** (MTP0) to **19.96 GiB** (DFlash2 K=7); PLE in Host RAM.
- KV **FP8 E4M3FN**, linear state **FP32**, context pool **8.67-8.11 GiB** auto-sized after
  weights with a **1 GiB headroom**.
- decode at C=1: **1,288.6 tok/s** structured, **860.3 tok/s** copy-edit C++; DFlash2
  acceptance **92.1%** structured / **55.5%** copy-edit.
- at 260,107 tokens: MTP0 **320.8 tok/s, 3.1 ms step**; DFlash2 K=7 **518.1 tok/s** (1.62x).

Two of those numbers are the interesting ones. **MTP0 step latency is 3.1 ms at 260K versus
3.0 ms at 8K** - context is essentially free for them. And **DFlash2 still pays 1.62x at 260K**
even though its draft model has a 2,048-token window.

## Mechanisms, and which of our constraints each touches

### 1. The drafter is windowed, not proportional to the request

`sliding_window = 2048`, 5 layers, `block_size = 8`. The draft KV is bounded by the window,
so draft residency is O(2048) and does not grow with `max_context`. Their Q4 proposal head is
a *full-vocabulary Q4 A16* head, selected at conversion time.

Our blocker, recorded earlier: "DFlash2 needs ~0.8 GB drafter against ~670 MiB headroom", which
is why speculation here is MTP-only at depth 2-4. This explains where that 0.8 GB is going and
gives the exact shape of the fix.

Our source agrees, and already contemplates the mechanism
(`build/llama-qwen4/common/speculative.cpp`):

- L1222: *"an M-RoPE image pins all its rows to one position, so a **windowed draft cache**
  cannot free cells for it - skip it, the draft can jump over the gap"*
- L3250-3251: *"the draft context holds as many tokens per sequence as the target context"*
  -> `cparams.n_ctx = llama_n_ctx(ctx_tgt);`

So we allocate the draft cache for 250,112 cells when the windowed path only needs a ring.
Measured cost: **MTP draft KV 268.00 MiB at 137,216 cells** (= 0.001953 MiB/cell, so ~488 MiB
at 250K). That is the single largest removable term in the 9,935 MiB ledger.

**Gate:** patch the draft context to a window, prove byte-identical greedy output, measure the
VRAM drop. Success = draft KV <= 32 MiB at 250K with identical hashes.

### 2. Logical context is not physical KV

`engine.max_context` is a logical limit. `engine.context_capacity` is a separate, startup-sized
**byte pool**; "KV and State allocations within it follow demand", and prefixes "share history
where possible". Pressure "can reclaim retained prefixes or pause requests for snapshot/replay
recovery". `context_cache.host_capacity` defaults to **8 GiB of pinned Host memory** plus eight
native StateImages on RTX 5090.

This is the paged-KV design we kept describing as future work, and it is real in a shipping
system aimed at the same model. The reusable idea is the split: *the window you ask for* and
*the bytes you reserve* are different numbers, and the reserved bytes are demand-committed
with a pinned-host backing store.

**Gate:** in llama.cpp terms this is a page table in `llama_kv_cache` plus a spill path. Before
that, an approximation is free: since 30 of our 40 layers are linear-attention with a **fixed**
recurrent state (63 MiB measured, not O(n_ctx)), the O(n_ctx) component is only the 10 QSA
layers. Any effort should be spent there and nowhere else.

### 3. Expert offload is pipelined, not serial

`docs/maintainer/expert-weight-cache.md` (translated key points):

- after deducting weights, context, workspace, bridge and index, the remaining expert capacity
  is jointly planned as a **fixed region** (per-layer priority, stable addresses) and a
  **streaming window**;
- **large T**: the current window completes one whole layer and computes it entirely on the GPU
  while **the other window prefetches the next layer** - two windows alternate;
- **small T**: window space is merged into extra cache, the GPU computes the ready subset and
  **the CPU computes the complement from the same routing**, with "no renormalization";
- CPU and GPU consume one global routing and raw coefficients; the CPU returns FP32 partials
  overlapped with the GPU's routed/shared work;
- uploads are merged by contiguity, with bounded in-flight descriptors and pinned staging;
- `NINFER_CUDA_SYNC=spin` prioritises host wakeup latency.

Our `-ncmoe` results are the mirror image of this: offloading layers is correct but **serial**,
so each layer's host->device stage is exposed. Measured at 250,112 with GPU KV and MTP d4:

| ncmoe | VRAM | code tok/s | prose tok/s |
|---:|---:|---:|---:|
| 8 | 9,452 | 81.7-81.9 | 42.5-44.4 |
| 10 | 9,181 | 74.0-77.7 | 35.3-37.2 |
| 12 | 8,911 | 71.7-73.9 | 34.7-48.9 |

That is ~**135 MiB freed per layer for ~1.25 tok/s of code throughput**. Their mechanism says
that price is a scheduling artifact, not a bandwidth wall: with a prefetch window the transfer
for layer L+1 overlaps the compute of layer L.

**Gate:** a two-buffer prefetch in the Vulkan MoE path. Success = ncmoe 12 keeping >=85 tok/s
on code, which puts 250K at ~8,911 MiB *and* the speed requirement together.

### 4. Speculative length is adaptive

`speculative.length_policy = adaptive` (the Serve default) "calibrates execution cost at
startup ... and can shorten or bypass verification". Their acceptance swings 25% (story
generation) to 92% (structured JSONL) on the same model, so a fixed depth is always wrong on
one side.

We measured exactly that: MTP d2 beat d4 at 250K on host KV (44-47 vs 42-48 with a wider
spread), and `--spec-draft-p-min 0.5` was worse (57-59). A *bypass* when drafts are being
rejected is the part we never tried.

**Gate:** stop drafting when the rolling acceptance estimate falls below the measured
break-even, rather than drafting at a fixed depth.

### 5. Representation knobs we do not expose

| theirs | values | our closest | note |
|---|---|---|---|
| `--kv-dtype` | `bf16/int8/fp8/nvfp4/k8v4` | `f16/q8_0/q4_0` | `nvfp4` is 4-bit with block scales - same bytes as q4_0, better error |
| `--linear-state-dtype` | `fp32/bf16` | none | our RS buffer is 63-71 MiB; bf16 would halve it |
| `--prefill-chunk` | 4,096 for Qwen4 | `-b 1024 -ub 256` | theirs is 16x larger; ours "wedged the Vulkan device" at defaults |
| `--memory-headroom` | 512 MiB-1 GiB planning allowance | implicit | our adaptive-ctx hand-rolls this |
| `NINFER_VRAM_BUDGET_MIB` | explicit device cap | none | ours adapts the window instead of the budget |

`k8v4` (K 8-bit, V 4-bit) is worth noting for a *quality* reason, not a size one: for a given
byte budget, spending bits on K and not V is usually the better error trade.

## What this changes about the 8,500 MiB target

The earlier arithmetic - "8,500 at 250K needs 2.48 bits per element, q4_0 is 4.5, therefore
excluded" - was correct *for the configuration it described*, and that configuration had two
avoidable terms:

```
250K ledger (measured, 208 experts, MTP d4, q4_0 KV, GPU-resident):
  model        7,214.75
  KV           1,717.39
  compute        475.52   (276.03 without the draft context)
  RS              63.09
  draft KV       464.00   <- O(n_ctx), should be O(window)
  ----------------------
               9,935        vs an 8,500 ceiling  ->  1,435 to remove
```

Two terms are removable without touching KV density:
the **draft cache** (~464 MiB, mechanism 1) and **expert placement** (~135 MiB/layer,
mechanism 3). 464 + 7 layers x 135 = 1,409 MiB, which is the whole deficit - at q4_0, with
the KV and the speculation both still on the GPU.

So the target is not excluded by the KV allocator; it is excluded by a draft cache sized to
the request and an offload path without a prefetch window. Both have a published reference
implementation on the same model.

## Queue

1. Window the draft context. Prove identical greedy output, measure the VRAM drop. (In progress
   next; cheapest, largest single term.)
2. Re-run the ncmoe ladder with `GGML_VK_DISABLE_HOST_VISIBLE_VMEM` set, to separate staging
   overhead from the offload itself. (Running.)
3. Prefetch window in the Vulkan MoE path if (2) confirms the cost is serialisation.
4. Adaptive/bypass speculation once the window is free.
5. Only then revisit KV density.

## Honesty notes

- Nothing in this document is a measurement of NInfer on our hardware; it cannot run there.
  Their figures are quoted as their figures, with hardware and date attached.
- Our ncmoe table is measured on this box and is reproduced in `results/raw/qwen/ncmoe-sweep.log`.
- The 9,935 MiB ledger is llama.cpp's own `-v` buffer accounting at 137,216 and 250,112 cells,
  not the driver counter, which was shown to swing by hundreds of MiB between runs.
