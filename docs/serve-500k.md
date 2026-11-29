# serve-500k: persistent 500K Q&A with a 4 GiB GPU expert bank

Status: 2026-11-29. **Code and one-shot runner ready; the measured run is pending
the M6 prefill owner releasing the card.** This document describes what was built
and the gate. The measured numbers are appended in
[the run section](#run) when the job lands. No 50 tok/s claim; the gate is
`>=25 tok/s`, `<=9.5 GB` device-local, `<=25 MB` cold/token at 499,995 context
(see `docs/integration-plan.md`).

## Why

The 500K decode was 0.22 tok/s because every token streamed the whole 7.56 GB
FFN from host memory and recorded ~300 separate command buffers. Two measured
levers fix that without changing the model or the quantization:

1. **4 GiB hot-expert cache** (`docs/expert-prefetch.md`): a 3.5 GiB static pin
   plus an LRU tail covers 96-98% of expert requests; the cold tail is
   16-32 MB/token (1.3-2.5 ms at 12.7 GB/s) instead of 920 MB.
2. **GPU-side slot lookup and gather**: the router ids never leave the GPU, so
   no host round-trip per layer. The whole token (48 visits + head) is one
   command buffer and one submit.

Split-K q4 attention (`attn_fast` + `attn_fast_combine`, already used by the
`graph48` timing graph) replaces the 2.5 s/token one-query global attention.

## Engine

`rust-engine/src/bin/serve-500k.rs` `include!()`s `prefill-chain.rs` unchanged,
so the validated 48-visit graph, the 48-slot checkpoint layout, the control
path, and the IQ4_XS head are the same code. The new parts:

### Expert bank

- Per layer: `n_pin` pinned slots + 16 LRU tail slots. The 4 GiB budget is
  allocated by the measured frequency plan
  (`fixtures/serve-500k-expert-plan.txt`, emitted by
  `scripts/serve-500k-plan.py` from the MCT1 trace; the plan is the same
  transplanted 48-visit stream as `docs/expert-prefetch.md`).
- Pinned weights are packed and uploaded once. Unpinned experts are packed into
  a **host-visible store** (about 4.3 GB at this pin size; the packed expert
  total is 7.56 GB).
- Offline replay of exactly this policy (3.15 GiB pin + 16-slot per-layer LRU,
  held-out 158 tokens of the MCT1 trace): **95.9% hit, 18.4 MB/token, p95
  57 MB**. That is a replay, not the 500K run; the run's counters are read from
  the GPU and reported below.
- `slot_lookup.comp` (one thread, per visit): reads the 8 router ids, maps them
  through `map[128]`, updates the per-layer LRU age, evicts the oldest tail slot,
  writes `slots[8]`, the miss list, and the counters
  (hits, misses, evictions, cold words). A slot is never assigned twice in one
  dispatch, so the parallel gather copies cannot race.
- `expert_gather.comp`: for each miss, copies the packed expert from the host
  store to the slot bank. One 16-byte unit per thread, 8 miss lanes.
- The dynamic GEMV kernels (`iq1s/iq2xxs/iq2xs/iq2s_gemv_dyn_fast`,
  `q2_0_gemv_dyn_ilp4`, `nvfp4_gemv_dyn_fast2`) read `slots[e]` as the expert
  base. The expert byte layout and the M18 ILP4 down kernel are unchanged.
- `router_top8_par.comp` writes the per-slot gate/up scale and the route weight;
  `situ.comp` applies the per-slot scale; `weighted_sum.comp` + the existing
  `conv_rows`/`add` stages keep the exact FFN post-conv and history.

### One command buffer per token

`record_token()` records: reset prev/blocks, copy the token embedding, all 48
visits, the output mix/norm/IQ4 head/softcap/argmax, and the copies of the token
id and cache counters to host-visible buffers. The descriptor sets are static:

- mix and FFN mix use `depth_mix.comp` over a per-visit contiguous state buffer
  (no per-visit rebinding);
- the extra core slots get their own append/window-copy pipes;
- the expert pipes are per layer; the fast-attention pipe is per global layer.

Push constants carry `q0`, so the command is re-recorded once per token. The
recording time is measured separately from the GPU wait (`rec_ms` / `gpu_ms`).

### Fast attention

`attn_fast` is a split-K q4 kernel: one workgroup per (head, 2048-key chunk),
4 clusters, online softmax, sink added in `attn_fast_combine`. It reads the same
80-byte q4 cache layout as the prefill chain. It is A/B checked on the real 16K
`c0` checkpoint before the 500K checkpoint is loaded: the same token is run
three times (slow, slow, fast) and the final logits must agree (cos
`>=0.9999`). A mismatch falls back to `attn_prefill_1`.

### Questions

`fixtures/serve-500k-questions.tsv` is built by
`scripts/serve-500k-questions.py` with the same `llama-tokenize` binary as the
quality harness. Each question is appended as `\n\nQuestion: ...\nAnswer:`.
Question tokens go through the same m=1 token batch as decode, so the KV/conv
state is only ever appended; the document prefill is not re-run. The first
answer token is the head output after the last question token; TTFT is measured
from the first question token to that output.

## Gate and honesty

The first document prefill is the measured 148.4 min `c30` checkpoint
(2,619 MB); it is loaded, not re-run. The server measures:

- TTFT per question (question tokens + first answer),
- decode tok/s, p50/p95 per-token wall,
- hit rate, evictions, cold MB/token from the GPU counters,
- logical KV growth per question,
- device-local bytes (Vulkan allocation total minus the host-visible store).

The gate is `>=25 tok/s` at 499,995 context, 256 coherent tokens, `<=9.5 GB`
device-local, `<=25 MB` cold/token. If the measured miss rate makes cold bytes
or speed miss the gate, the raw numbers are reported as the result; no speed is
claimed from the projection.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
powershell -File ..\scripts\serve-500k-run.ps1
```

Standalone shader test (Intel iGPU, the AMD card stays free):

```powershell
$env:INKLING_GPU='Intel'
.\target-serve\release\serve-500k.exe --test-cache
```

It checks the slot map, LRU eviction, host gather bytes, and counters on a 1 KiB
expert. The measured result at 5:57 AM was `PASS`.

A second offline check runs the already-validated prefill_gemm/scatter FFN path
through the 16K `c0` checkpoint on the Intel iGPU (`--ref-16k`), saving the
logits to `results/raw/serve-500k/ref16k.f32`. The AMD run's dynamic-FFN slow
path is compared against that file. The Intel reference used 28.9 s for one
48-visit token and gave top5 `[220, 11, 175663, 163588, 155827]` at token
120383 (q0 16384).

## Run

(measured numbers appended after the one-shot job)
