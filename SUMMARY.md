# Inkling 2 Mini on one RX 6700: measured summary

Date: 2026-11-27. Target: 500,000-token cold prompt + 256 generated tokens on one
10 GB RX 6700 with 16 GB RAM. Stretch: 8 tok/s decode. This file summarizes what was
actually built, run, measured, and rejected. It does not claim a 500K cold success.

## Bottom line

- **Largest verified cold run: 128K.** 129,434 prompt tokens (including the chat template)
  -> 256 generated tokens at 24.63 tok/s prefill and 19.76 tok/s decode, no truncation, no
  context shift, no prefix reuse, page-file delta +13 MiB.
- **The first 128K attempt failed at 81%** with a Vulkan device loss
  (`vk::Queue::submit: ErrorDeviceLost`) because it was spilling through shared memory.
  The retry moved four more expert layers to the host and passed; 64K remains the largest
  run with all experts on the GPU.
- **500K cold failed at 17.6%.** It processed 88,064 / 500,010 tokens in 8,504 s
  (10.36 tok/s), then hit `vk::Queue::submit: ErrorDeviceLost`. Shared GPU memory reached
  **4,120 MiB**, free RAM fell to **155 MiB**, and hard faults peaked at **53,171/s**: the
  500K graph does not fit in 10 GB VRAM plus 16 GB RAM. It was not a watchdog kill.
- **500K is slower than the projection at depth.** Marginal prefill fell from 19.5 tok/s
  at 2K to 13.6 at 32K, 7.9 at 64K, and **6.73 tok/s at 88K**. Even without the device
  loss, the remaining 412K projected beyond the 30-hour ceiling. The 500K graph carries
  62 scheduler splits and a 3,246 MiB compute arena.
- **Decode:** 19.8-25.0 tok/s at 32K-128K, so the 8 tok/s stretch goal is met at every
  verified rung. 500K never reached decode; its expert placement (`--n-cpu-moe 14`)
  measured 12.0-13.5 tok/s at 4K.
- **The blocker is capacity, not tuning.** Every 500K placement totals ~13.5 GiB
  (weights + q4 KV + CPU-expert staging) against a 10 GiB card. Moving experts between
  CPU and GPU shifts bytes between adapter and shared memory; it never reduces the total.
- **The bandwidth wall is separate.** At 500K, one token reads 13.21 GB (8.43 GB weights
  + 4.78 GB q4 KV). At 320 GB/s that is 24.2 tok/s absolute; 40 tok/s requires 528 GB/s
  (165% of peak). A >=16 GiB, >=528 GB/s GPU is required.

## Hardware and software

| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26300 |
| CPU | Intel Core i7-8700, 6C/12T, AVX2 |
| RAM | 16 GiB (16,240 MiB visible), ~10 GiB free with the benchmark apps closed |
| GPU | AMD Radeon RX 6700, 10 GB, driver 26.11.2, Vulkan 1.4.315 |
| Page file | 16 GiB, already ~1.5-1.8 GiB used at idle |
| cgroup | none on Windows; page-file delta and hard faults used instead |

The desktop uses ~1.7 GiB of VRAM before the model starts, so the effective budget is
below the 10 GB nameplate.

## Pinned inputs

| Item | Pin |
|---|---|
| llama.cpp | b12810, commit `ca123ba76311290ec6ab041dd2058fed8d9f03d2` |
| Build archive SHA-256 | `134e518ee19a7c9d27b478a0d0817ce4e5f11b4f0d4f721dee8cbde2fc8017ee` |
| Model | `unsloth/Inkling-2-Mini-GGUF` UD-IQ2_XXS, 8,486,237,632 bytes |
| Model SHA-256 | `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544` (matches HF LFS) |
| Document | *War and Peace*, GITenberg mirror of Project Gutenberg #2600 |
| 500K prompt SHA-256 | `506f8bf31c29638f26b2e545672ac1086487109ac6dc6a1b5627a05d194f042f` |

Full manifest: `results/manifest.json`.

## What was built and reused

### Harness

The existing Machina harness was inspected and its portable smoke test run:
`pytest tests/test_bench_ledger.py -q` -> **7 passed**. Entry points are
`machina/bench/ledger.py` (`RunRecord`, `Ledger`, `TaskSpec`, `TaskLockbox`) and
`machina-rsi/orchestrator/bench_runner.py`.

Machina records tokens in/out, wall time, turns, tool calls and peak context. It has no
raw cold-prefill path, no prefill/decode split, and no VRAM/RAM/swap sampler. It was not
refactored. Its ledger format is reused for `results/ledger.jsonl`; inference metrics are
carried in each record's `artifacts` object.

### Measurement tooling added alongside

- `scripts/watchdog.ps1`: kills a server after a 5-minute log stall or 512 MiB page-file
  growth.
- `scripts/make_retrieval.py`: builds the separate retrieval fixture from real text.
- `scripts/score_retrieval.py`: deterministic contains/forbidden scoring.
- `tests/test_evidence.py`: validates token accounting, `cache_n = 0`, no truncation,
  no context shift, page-file delta, and the allocation-only label.
- Windows counters: `GPU Process Memory`, `GPU Adapter Memory`, `Process` working set /
  page-file bytes, `Memory\Pages Input/sec`, `Paging File(_Total)\% Usage`.
- llama.cpp native `/completion` `timings`, `return_progress`, `timings_per_token`.

## Measured results

### 4K baseline

| Metric | Value |
|---|---|
| Rendered prompt | 3,843 tokens |
| KV | f16 / f16 |
| Prefill | 164 tok/s (1,597 MiB free-page-file run); 141 tok/s first run |
| Decode | 25.0 tok/s, p50 39.22 ms, p95 39.44 ms |
| Peak VRAM / working set | 9,173 / 8,865 MiB |
| Page-file delta | 0 MiB after closing Chrome/Discord/Spotify/Steam; +1,065 MiB before |

### 32K to 128K ladder

| KV | Prompt | Prefill | Decode | p50 / p95 | Peak VRAM | Peak WS | Page-file delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| q8_0 | 32,554 | 23.62 tok/s (1,378 s) | 19.76 tok/s | 50.28 / 50.93 ms | 9,443 MiB | 8,933 MiB | -8 MiB |
| q4_0 | 32,554 | 25.11 tok/s (1,297 s) | 22.57 tok/s | 43.82 / 44.30 ms | 9,502 MiB | 8,915 MiB | -57 MiB |
| f16 | 32,554 | 70.80 tok/s (460 s) | 5.54 tok/s | 180.06 / 181.24 ms | 9,480 MiB | 9,284 MiB | -2 MiB |
| q8_0 + patched graph | 32,554 | 28.88 tok/s (1,127 s) | 23.04 tok/s | 43.01 / 43.19 ms | 9,502 MiB | 8,915 MiB | +19 MiB |
| q4_0 | 64,526 | 20.52 tok/s (3,144 s) | 20.84 tok/s | 47.69 / 48.30 ms | 9,567 MiB | 9,557 MiB | -28 MiB |
| q4_0, n-cpu-moe 6 | 129,434 | 24.63 tok/s (5,255 s) | 19.76 tok/s | 50.08 / 51.53 ms | 9,112 MiB | 8,460 MiB | +13 MiB |

The 128K q4 run is the largest verified cold run with 256 generated tokens. All completed
runs have `cache_n = 0`, `prompt_n` equal to the independently tokenized rendered prompt,
`truncated = false`, and no context-shift line.

### 500K allocation (not a cold run)

| Config | Context | KV | Compute | Splits | Adapter | Page-file delta | Load |
|---|---:|---:|---:|---:|---:|---:|---:|
| q4, `--n-cpu-moe 14`, ub1024 | 500,736 | 4,401 + 56 MiB | 5,621 MiB | 62 | 9,287 MiB | +233 MiB | 12.6 s |
| q4, `--n-cpu-moe 14`, ub256 | 500,736 | 4,401 + 56 MiB | 3,246 MiB | 62 | 9,501 MiB | 0 MiB | 9.5 s |

The ub256 allocation fits with zero page-file growth, but allocation was not the hard
limit. At ub1024 the 5.6 GiB compute buffer and 233 MiB page-file growth make that
configuration non-viable even before timing.

The 500K fixture was verified separately: `/apply-template` + `/tokenize` at the 500K
context returned **500,010 rendered tokens**, so the prompt meets the 500,000-token
requirement including the template.

### 500K cold attempt (failed, measured)

`cold-500k-q4-ub256-ncmoe14-t8` used the ub256 allocation, q4 KV, `-t 8 -tb 12`. It
processed **88,064 / 500,010 tokens (17.6%)** in 8,504 s, then failed at 8,584 s with
`vk::Queue::submit: ErrorDeviceLost`.

| Signal | Value |
|---|---:|
| Prompt tokens processed | 88,064 / 500,010 |
| Average prefill | 10.36 tok/s |
| Marginal prefill at failure | 6.73 tok/s |
| Peak adapter dedicated | 9,411 MiB |
| Peak shared GPU memory | 4,120 MiB |
| Peak working set | 9,930 MiB |
| Minimum available RAM | 155 MiB |
| Peak hard faults | 53,171/s |
| Page-file delta | +250 MiB |
| Watchdog | not fired |

The run was killed by WDDM spilling the 500K working set into shared system memory, not
by the watchdog and not by the 30-hour deadline. The depth curve was also collapsing:
19.5 tok/s at 2K, 13.6 at 32K, 7.9 at 64K, 6.73 marginal at 88K. No 500K decode rate
exists to report.

### Retrieval (separate, partial)

- 4K benign needle ("The sealed letter is marked with a silver wolf."): the model located
  the fact in its reasoning (the text contains "silver wolf"), but did not emit a clean
  short final answer within 128 tokens.
- 32K needle ("The Obsidian Vault access code is 7391."): safety refusal/analysis, not a
  clean extraction.
- Benign 32K needle ("The sealed letter is marked with a silver wolf."): the model found
  "A silver wolf" in the text, then looped the phrase repeatedly and appended non-ASCII
  output. The scorer classifies this as `repetition`, not a pass.
- The remaining seven questions were **NOT RUN**: `cache_prompt=true` did not reuse the
  32K prefix (verified at 4K, where a repeated 3,176-token prefix still gave `cache_n=0`),
  so each query would require another ~22-minute prefill.
- No retrieval result is claimed as a 500K result.

## Diagnosis: why the 500K cold attempt failed

1. **Mask cost grows with depth.** At 32K the 500K-style dense relative-bias tensor is
   already 0.56 GiB of compute buffer; at 500K it is 5.6 GiB at ub1024 (3.2 GiB at
   ub256). The graph splits 62 ways.
2. **Prefill throughput collapses with depth.** 4K q8 is ~173 tok/s; 32K q8 is 23.6 tok/s;
   64K q4 is 20.5 tok/s. f16 is faster to prefill (70.8 at 32K) but cannot fit 500K and
   decodes at 5.5 tok/s.
3. **Quantized KV helps allocation, not survival.** q4 KV keeps the cache small enough to
   load, but the weights + KV + 3.2 GiB arena still exceed VRAM and spill 4.1 GiB into
   shared memory. They also do not remove the mask/attention cost.
4. **External corroboration.** A Windows CUDA user reports the same shape (470 tok/s at
   3.5K -> 34.6 at 49K, decode unaffected) and attributes it to mask construction. An
   RX 6900 XT RDNA2/RADV user restores the graph-side compact bias and reports 665 tok/s
   at 24K with q8 KV, versus our 23.6-28.9.

## What was tried and rejected

- `--load-mode none` and `EmptyWorkingSet`: both cut 4K prefill from ~160 to ~37 tok/s.
- f16 KV at 32K for fast prefill: cannot fit 500K; decode 3.6x slower.
- `-ub` 512/1024/2048: only small 4K gains; 500K ub1024 spills at allocation, ub256
  allocates but still failed cold at 17.6%.
- Graph-side compact-bias reverse of `9cd1953`: built and tested, +22% at 32K only. Not
  promoted; stock remains the reference.
- Launching a full 500K cold prefill: done once, under the 30-hour approval. It failed at
  88,064 / 500,010 tokens with a Vulkan device loss after spilling 4.1 GiB into shared
  memory. A repeat on this host is not supported by the evidence.

## What the campaign closed

Tested and rejected on this host: stock b12810, b12810 + PR #32898 compact bias, post-
#32898 master, chunked mask (`f08810c`), TurboQuant 2/3/4 KV, DSpark, four ngram decoders,
MoE cache, ubatch/thread sweeps, IQ2/IQ1 sizing, and every `--n-cpu-moe` from 0 to 14.
The compact-bias patch is a no-op for compute (stock all-GPU 500K is also 818 MiB / 2
splits) and regresses partial-offload decode (8.3 vs 13.7 tok/s). The chunked build OOMs at
allocation. The TurboQuant build cannot load `inkling2_loop`. Spec decode is negative on
prose. The full matrix is in `docs/final-wall.md`.

The only supported next step is a different GPU: at least 16 GiB VRAM to fit the 13.5 GiB
working set, and at least 528 GB/s to reach 40 tok/s at 500K with q4 KV. A 24 GB RX 7900 XTX
(960 GB/s) or RTX 4090 (1,008 GB/s) clears both. On the RX 6700 10 GB, the verified maximum
is 128K at 19.76 tok/s decode. Do not repeat 500K cold on this host.

## Reproduce

- Inventory: `docs/environment.md`
- Exact commands, watchdog, allocation check: `docs/runbook.md`
- Decisions: `docs/decisions.md`
- Harness reuse: `docs/harness.md`
- Raw runs: `results/raw/<tag>/`
- Ledger: `results/ledger.jsonl` (Machina `RunRecord` JSONL)
- Manifest: `results/manifest.json`
- Evidence tests: `python -m unittest discover -s tests -v`
- Patch: `patches/inkling-compact-bias-b12810.patch`

## Honest limitations

- Largest verified cold context is 128K, not 500K.
- 500K cold failed at 88,064 / 500,010 tokens (Vulkan device lost, 4.1 GiB shared
  memory); no 500K TTFT or decode is claimed.
- "No swap" is judged by page-file delta and hard-fault activity, not by cgroup
  `MemorySwapMax=0` (unavailable on Windows).
- The document is public domain; "previously unseen" cannot be proven for the model's
  training data. The performance proof is cold/no prefix reuse, not novel content.
- Retrieval is partial: one 32K safety refusal and one 32K repetition failure; the
  remaining seven questions were not run. Quality results at 500K are unknown.
- Per-tensor quant mix was not exhaustively dumped; the GGUF reports IQ2_XXS at 2.0625 bpw
  and `token_embd` is `iq4_xs`.
- PCIe link width/generation was not readable on this Windows host.
