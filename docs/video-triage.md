# Video claims triage for RX 6700 10 GB / i7-8700 / 16 GB

Source: "Every Way to Make Inkling 2 Mini Faster (8GB to 32GB GPUs)" by RepoChad.
Verdicts are for this exact machine, not the video's Nvidia/Apple systems.

| Claim | Verdict here | Action |
|---|---|---|
| Update engine: loop-scale, CPU-MoE, AMD Vulkan fixes | Checked 2026-11-27: b12810 (`ca123ba76`) is 16 commits behind master. Three touch Vulkan: empty-conv3d validation (#33106), coopmat2 GDN (#32860), and generic fp8/nvfp4 scales (#28898). None is an RDNA2 attention/MoE fix. The Inkling nvfp4 commit is converter-only; the moe-cache fix (#33133) only matters with `--moe-cache-mib`, which we do not use. b12810 includes #32704. Model SHA-256 matches the mainline file. | No rebuild; no relevant newer Vulkan fix. |
| Redownload Nov 23 repack | Our GGUF downloaded 2026-11-27, after the repack. | None. |
| Force one parallel slot | Measured: `--parallel 1` is the same option as `-np 1`; 28.24 vs 28.12 tok/s at 4K (+0.4%, noise). `n_slots = 1` already. | Keep one explicit form; no speed gain. |
| Disable/offload vision projector | No mmproj in `models/`; not loaded. | None. |
| Lower reasoning effort / cap output | Reduces total wait, not tok/s. | Optional for interactive use. |
| Hot/cold expert pinning | Yes; core layers 6-17 are read 3x. | Track C: visit-aware placement. |
| Manual pin layers 6-17 | Measured negative: keeping core 6-17 on Vulkan0 and moving prelude/postlude experts to CPU gives 22.42 vs 28.12 tok/s at 4K (-20.3%) and 21.03 vs 26.09 at 32K (-19.4%). It frees ~1.9 GiB GPU memory, but adds CPU work. With `ncmoe6` the 3x core is already on the GPU; `ncmoe` offloads the 1x prelude. | Rejected for 128K/500K; no 128K rerun. |
| FA + small ubatch + q4 KV + single slot | Already: `-fa on`, `-ub 256`, K/V q4_0, 1 slot. | Confirm and keep. |
| DSpark draft head | Already tested: 48.4% acceptance, slower on prose. Video agrees it hurts 12-16 GB/AMD. | Retest only on structured output; not general prose. |
| PolyStrata 8 GB + 48 GB RAM | Not applicable: we have 16 GB RAM, 10 GB VRAM. | Skip. |
| RustingStrata 12 GB | 10 GB card; original Strata measured 8-10 tok/s at 500K. | Low priority. |
| ik_llama CPU fork | Possible prefill/CPU-expert win; not a Vulkan engine. | Consider for CPU cold path later. |
| 3.46-bit trellis 10.5 GB | 10.5 GB weights + q4 KV does not fit 10 GB; custom engine. Better quality at 32K only. | Not for 500K/50 tok/s. |
| HyperInkling, NInfer, Basalt | Nvidia/Linux-specific. | Not applicable. |
| Radeon R9700 Vulkan fix 19->54 | No matching R9700/RDNA4 fix in the 16 commits after b12810; the three Vulkan commits are unrelated. | Do not rebuild; nothing to port on this evidence. |
| Strata high numbers are self-reported | Matches our measured 8-10 tok/s at 500K. | Keep the measurement. |

## Model file verification (Mainline_Support)

We already have the correct mainline file. The `Mainline_Support/Inkling-2-Mini-UD-IQ2_XXS.gguf_file`
is 8,486,237,632 bytes, LFS SHA-256 `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544`.
Our `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` has exactly that size and hash (verified with
`Get-FileHash`). No re-download needed.

The README confirms:
- Mainline needs llama.cpp **b12611 or newer** (#32704 merged); our b12810 is newer.
- Older builds lose NVFP4 per-expert scales on passes 2-3 and produce perplexity ~130.
- The root/Unsloth GGUFs use a different layout; ours is the mainline layout.
- Recommended sampling is **temp 1.0, top-p 1.0, top-k 0, min-p 0**. Our benchmark runs
  use temp 0 (greedy), which is fine for timing but can loop on small quants; quality runs
  should use temp 1.0.
- DSpark drafting on mainline needs PR #32218 at e4b1cb531 and the **mainline drafter**
  (`Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file`, 503,889,952 B). Our
  `models/atomic/dspark-Inkling-2-Mini-Q8_0.gguf` is the old root format (503,857,696 B)
  and is not the mainline drafter. The earlier 48.4% acceptance was not on the mainline
  drafter path.
- Mainline README reports only ~1.1-1.2x for the drafter on mainline (#32218), and 2-token
  drafts can be slower. This matches our negative prose result.

## Measured correction: prompt cache is not the 500K problem

The 128K and 500K logs both show `cache state: 0 prompts, 0.000 MiB` at task start. In a
single cold completion the idle-slot save runs only when the next task starts; there is
no next task, so the 8192 MiB limit is never used. `--cache-ram 0` measured **27.89 vs
28.12 tok/s at 4K (-0.8%)** and **26.07 vs 26.09 tok/s at 32K (-0.1%)**, with identical
GPU/host memory and page-file delta. It does not explain the 500K device loss, which was
a capacity/shared-memory failure (4,120 MiB shared GPU memory, 155 MiB free RAM). Keep
`--cache-ram 0` only as a no-cost guard for multi-request servers; do not count it as a
500K fix.

## Measured controls, 2026-11-27 (b12810, q4 KV, FA, ub 256)

All rows are one cold request, 128 generated tokens, `contended=False` (no second
llama-server or vk-bench overlapped). Full raw data:
`results/raw/g-controls/summary.md`.

| Config | 4K decode | 32K decode | 32K GPU proc / adapter | 32K free min |
|---|---:|---:|---:|---:|
| all-GPU (`ncmoe 0`) | 38.39 | 31.86 | 8,564 / 9,394 MiB | 416 MiB |
| `ncmoe 6` (baseline) | 28.12 | 26.09 | 7,319 / 8,148 MiB | 926 MiB |
| baseline + `--cache-ram 0` | 27.89 | 26.07 | 7,319 / 8,148 MiB | same GPU; host noise |
| baseline + `--parallel 1` | 28.24 | 26.04 | 7,319 / 8,148 MiB | same GPU |
| manual outer experts CPU (`-ot`) | 22.42 | 21.03 | 5,420 / 6,249 MiB | 2,468 MiB |

Verdicts:

- `--cache-ram 0`: neutral in speed and memory. See the correction above.
- `--parallel 1`: same option as `-np 1`; +0.4% at 4K and -0.2% at 32K are noise.
- Manual core pinning: loses ~20% decode at both contexts despite freeing ~1.9 GiB.
- All-GPU: fastest at 4K/32K but 32K is the last context where it fits. A 128K
  allocation probe projected 9,381 MiB vs 9,426 free and failed the 1,024 MiB fit
  target by 979 MiB (`n_gpu_layers` already 99; fit aborted). It loaded with ~50 MiB
  free, so no full 128K run. Raw: `results/raw/g128k-allgpu-alloc/`.
- Page-file delta was <= 36 MiB in every run; no config showed page-file growth at 4K/32K.

## What is actually promising

1. Sparse KV / Quest-style attention (Track A); the 128K attention dump is collected.
2. Long-context speculative decoding (Track B); the 4K ngram controls are neutral so far.
3. The existing 128K baseline: `ncmoe6`, 19.76 tok/s. All-GPU is faster at 32K (+22.1%)
   but leaves only 416 MiB free and cannot fit 128K.
4. Structured-output drafting only if the workload is JSON/code, not prose.
5. Quality path at shorter context: higher-bit quant, not 500K.
