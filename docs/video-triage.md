# Video claims triage for RX 6700 10 GB / i7-8700 / 16 GB

Source: "Every Way to Make Inkling 2 Mini Faster (8GB to 32GB GPUs)" by RepoChad.
Verdicts are for this exact machine, not the video's Nvidia/Apple systems.

| Claim | Verdict here | Action |
|---|---|---|
| Update engine: loop-scale, CPU-MoE, AMD Vulkan fixes | Our b12810 is 2026-11-26, after the Nov 23 repack; 128K output is coherent, so loop scale is likely fixed. A newer Vulkan fix may exist. | Check upstream; build/test only if newer. |
| Redownload Nov 23 repack | Our GGUF downloaded 2026-11-27, after the repack. | None. |
| Force one parallel slot | Already `n_slots = 1` in the 128K log. | Keep explicit `--parallel 1`. |
| Disable/offload vision projector | No mmproj in `models/`; not loaded. | None. |
| Lower reasoning effort / cap output | Reduces total wait, not tok/s. | Optional for interactive use. |
| Hot/cold expert pinning | Yes; core layers 6-17 are read 3x. | Track C: visit-aware placement. |
| Manual pin layers 6-17 | Yes; aligns with the 3x core. | Test `-ot`/placement at 32K/128K. |
| FA + small ubatch + q4 KV + single slot | Already: `-fa on`, `-ub 256`, K/V q4_0, 1 slot. | Confirm and keep. |
| DSpark draft head | Already tested: 48.4% acceptance, slower on prose. Video agrees it hurts 12-16 GB/AMD. | Retest only on structured output; not general prose. |
| PolyStrata 8 GB + 48 GB RAM | Not applicable: we have 16 GB RAM, 10 GB VRAM. | Skip. |
| RustingStrata 12 GB | 10 GB card; original Strata measured 8-10 tok/s at 500K. | Low priority. |
| ik_llama CPU fork | Possible prefill/CPU-expert win; not a Vulkan engine. | Consider for CPU cold path later. |
| 3.46-bit trellis 10.5 GB | 10.5 GB weights + q4 KV does not fit 10 GB; custom engine. Better quality at 32K only. | Not for 500K/50 tok/s. |
| HyperInkling, NInfer, Basalt | Nvidia/Linux-specific. | Not applicable. |
| Radeon R9700 Vulkan fix 19->54 | RDNA4; may or may not help RDNA2. | Check merged fix in a newer llama.cpp. |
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

## New finding from our own 128K log

`llama-server` starts with **prompt cache enabled, 8192 MiB RAM limit**. For cold 500K
runs this is pure risk: it is host RAM that can grow while the KV and CPU experts already
pressure 16 GB. The 500K failure had 155 MiB free and a +250 MiB page file.

Action: add `--cache-ram 0` to cold runs. It costs prefix reuse, which cold runs do not
use anyway. Test 32K/128K first, then 500K with the existing runner.

## What is actually promising

1. `--cache-ram 0` for cold 500K (new, free).
2. Visit-aware/manual core pinning (layers 6-17), not alphabetical `ncmoe`.
3. A newer llama.cpp Vulkan build if the merged fix is not in b12810.
4. Structured-output drafting only if the workload is JSON/code, not prose.
5. Quality path at shorter context: higher-bit quant, not 500K.
