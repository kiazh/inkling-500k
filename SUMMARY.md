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
- **500K: allocation-only.** The context loads at q4_0 KV with `--n-cpu-moe 14` and
  `-ub 256`, using 9,501 MiB of adapter memory and 0 MiB page-file growth. It was not
  prefetched.
- **Why not:** measured 64K q4 prefill is 20.5 tok/s; the 32K q8/q4 values are 23.6/25.1.
  A quadratic fit to the 64K depth bins projects 2.45 h for 128K and 24.1 h for 500K. The
  500K graph also carries a 3.2 GiB compute arena and 62 scheduler splits; mask/bias is the
  suspected major component, but every byte is not yet attributed.
- **Decode:** 19.8-25.0 tok/s at 32K-128K, so the 8 tok/s stretch goal is met at every
  verified rung. It is not demonstrated at 500K; the 500K expert placement
  (`--n-cpu-moe 14`) measured 12.6 tok/s decode at 4K.
- **The blocker is compute/mask cost, not just VRAM.** Quantized KV made 500K fit; it did
  not make 500K fast.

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

The ub256 allocation fits with zero page-file growth. It is explicitly **allocation-only**:
no 500K prompt was evaluated. At ub1024 the 5.6 GiB compute buffer and 233 MiB page-file
growth make the configuration non-viable even before timing.

The 500K fixture itself was verified separately: `/apply-template` + `/tokenize` at the
500K context returned **500,010 rendered tokens**, so the prompt meets the 500,000-token
requirement including the template. No prefill was performed for that check.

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

## Diagnosis: why 500K is blocked

1. **Mask cost grows with depth.** At 32K the 500K-style dense relative-bias tensor is
   already 0.56 GiB of compute buffer; at 500K it is 5.6 GiB at ub1024 (3.2 GiB at
   ub256). The graph splits 62 ways.
2. **Prefill throughput collapses with depth.** 4K q8 is ~173 tok/s; 32K q8 is 23.6 tok/s;
   64K q4 is 20.5 tok/s. f16 is faster to prefill (70.8 at 32K) but cannot fit 500K and
   decodes at 5.5 tok/s.
3. **Quantized KV fixes capacity, not time.** q4/q8 fit and decode well; they do not
   remove the mask/attention cost.
4. **External corroboration.** A Windows CUDA user reports the same shape (470 tok/s at
   3.5K -> 34.6 at 49K, decode unaffected) and attributes it to mask construction. An
   RX 6900 XT RDNA2/RADV user restores the graph-side compact bias and reports 665 tok/s
   at 24K with q8 KV, versus our 23.6-28.9.

## What was tried and rejected

- `--load-mode none` and `EmptyWorkingSet`: both cut 4K prefill from ~160 to ~37 tok/s.
- f16 KV at 32K for fast prefill: cannot fit 500K; decode 3.6x slower.
- `-ub` 512/1024/2048: only small 4K gains; 500K ub1024 spills, ub256 fits but is slower.
- Graph-side compact-bias reverse of `9cd1953`: built and tested, +22% at 32K only. Not
  promoted; stock remains the reference.
- Launching a full 500K cold prefill: not done. The measured timing gate does not justify
  a ~24 hour run.

## Smallest next change supported by the measurements

1. **Memory:** apply the closed upstream `#32752` "build mask in chunks" graph patch or
   equivalent exact tiling. It cuts the 500K mask buffer from ~3.2 GiB to a few hundred
   MiB. It is a graph-side change, not a new engine, and does not by itself fix the
   20-hour timing.
2. **Time:** use the Linux/RADV path (external RDNA2 report: 665 tok/s at 24K vs our
   23.6-28.9) or implement sparse global prefill (guide Task 4B). Both are larger than a
   patch; the Linux path is an OS/system change and was not attempted here.
3. **Do not** run 500K cold on this Windows/Vulkan path without accepting ~24 hours.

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
- 500K is allocation-only; no cold TTFT or decode is claimed at 500K.
- "No swap" is judged by page-file delta and hard-fault activity, not by cgroup
  `MemorySwapMax=0` (unavailable on Windows).
- The document is public domain; "previously unseen" cannot be proven for the model's
  training data. The performance proof is cold/no prefix reuse, not novel content.
- Retrieval is partial: one 32K safety refusal and one 32K repetition failure; the
  remaining seven questions were not run. Quality results at 500K are unknown.
- Per-tensor quant mix was not exhaustively dumped; the GGUF reports IQ2_XXS at 2.0625 bpw
  and `token_embd` is `iq4_xs`.
- PCIe link width/generation was not readable on this Windows host.
