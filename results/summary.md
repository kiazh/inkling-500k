# Measured summary

Status: measured. The 500K cold rung was attempted and failed; it is not claimed.

## 4K baseline (measured)

| Field | Value |
|---|---|
| Prompt tokens incl. template | 3,843 |
| Generated tokens | 256 (forced, `ignore_eos`) |
| Context capacity | 8,192 |
| Build | b12810 / ca123ba76 |
| Model | UD-IQ2_XXS, local SHA-256 matches HF LFS |
| KV types | f16 / f16 |
| Expert placement | all 49/49 layers on Vulkan0, `--n-cpu-moe 0` |
| Cold load | 15.1 s (first run; 8.3 s warm) |
| Prefill | 27.25 s, 141.0 tok/s (first run); 164.0 tok/s after freeing apps |
| TTFT | ~27.4 s (first run) |
| Decode | 256 tokens in 13.99 s, 18.2 tok/s (first run); 25.0 tok/s after freeing apps |
| Peak VRAM | 9,173 MiB adapter dedicated (includes desktop) |
| Peak RSS/working set | 8,865 MiB |
| Page-file delta | +1,065 MiB first run (swap); 0 MiB after closing Chrome/Discord/Spotify/Steam |
| Status | PASS at 4K with apps closed; FAIL (swap) with desktop apps open |

The first 4K run proved the model, flash attention, compact indexed bias and KV split work,
but Windows page-file usage rose from 17.8% to 24.4% with ~60k hard faults/s. Closing
Chrome, Discord, Spotify and Steam (Parsec left running) freed ~1.3 GiB; a repeat 4K run
had 0 MiB page-file growth and 140 hard faults/s peak. `--load-mode none` and working-set
trimming both cut prefill from ~141–164 tok/s to ~37 tok/s, so neither is used.

## Ladder (measured so far)

| Context | KV | Prompt tokens | Prefill tok/s | Prefill wall | Decode tok/s | Peak VRAM MiB | Peak WS MiB | Page-file delta | Status |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4K | f16 | 3,843 | 164.0 | 23.4 s | 25.0 | 9,173 | 8,865 | 0 MiB | PASS |
| 4K | q4_0 | 3,843 | 173.9 | 22.1 s | 36.8 | n/m | n/m | n/m | PASS (matrix) |
| 4K | q8_0 | 3,843 | 173.1 | 22.2 s | 37.6 | n/m | n/m | n/m | PASS (matrix) |
| 32K | q8_0 | 32,554 | 23.6 | 1,378 s | 19.8 | 9,443 | 8,933 | 0 MiB | PASS, slow |
| 32K | f16 | 32,554 | 70.8 | 460 s | 5.5 | 9,480 | 9,284 | 0 MiB | PASS, slow decode |
| 32K | q4_0 | 32,554 | 25.1 | 1,297 s | 22.6 | 9,502 | 8,915 | 0 MiB | PASS, slow |
| 32K | q8_0, patched graph | 32,554 | 28.9 | 1,127 s | 23.0 | 9,502 | 8,915 | +19 MiB | PASS, +22% only |
| 500K | q4_0, allocation only, ub1024 | 0 | — | — | — | 9,287 | n/m | +233 MiB | ALLOC ONLY, 5.6 GiB compute, 62 splits |
| 500K | q4_0, allocation only, ub256 | 0 | — | — | — | 9,501 | n/m | 0 MiB | ALLOC ONLY, 3.2 GiB compute, 62 splits |
| 64K | q4_0 | 64,526 | 20.52 | 3,144 s | 20.84 | 9,567 | 9,557 | -28 MiB | PASS |
| 128K | q4_0, n-cpu-moe 6 | 129,434 | 24.63 | 5,255 s | 19.76 | 9,112 | 8,460 | +13 MiB | PASS |
| 128K | q4_0, n-cpu-moe 2 | 104,448 / 129,434 | 16.04 | 6,511 s | — | 9,423 | 9,335 | +47 MiB | FAIL: Vulkan device lost at 81% |
| 256K | — | — | — | — | — | — | — | — | NOT RUN (timing gate) |
| 500K | q4_0, n-cpu-moe 14, t8 | 88,064 / 500,010 | 10.36 | 8,504 s | — | 9,411 | 9,930 | +250 MiB | FAIL: Vulkan device lost at 17.6%, 4.1 GiB shared |

Key measured trade-off at 32K: f16 KV prefill is 3x faster than q8 (70.8 vs 23.6 tok/s),
but f16 decode is 3.6x slower (5.5 vs 19.8 tok/s), and f16 KV cannot fit at 500K.
Quantized KV keeps decode near 20 tok/s but collapses prefill at depth. The 32K runs had
flat page-file usage and near-zero sustained hard faults, so the collapse is compute, not
swapping. A 32K q4 control is running.

Per-token decode latency from the server's `predicted_ms` deltas (not client timestamps):

| Run | Tokens | Decode p50 | Decode p95 | Mean |
|---|---:|---:|---:|---:|
| 4K f16 | 32 | 39.22 ms | 39.44 ms | 39.22 ms |
| 32K q8_0 | 254 | 50.28 ms | 50.93 ms | 50.51 ms |
| 32K q4_0 | 62 | 43.82 ms | 44.30 ms | 44.0 ms |
| 32K q8_0 patched | 62 | 43.01 ms | 43.19 ms | 43.1 ms |
| 32K f16 | 62 | 180.06 ms | 181.24 ms | 180.17 ms |
| 64K q4_0 | 254 | 47.69 ms | 48.30 ms | 47.86 ms |

The q8 tail is tight at 32K; the f16 path is uniformly ~3.6x slower per token.

## Diagnosis (measured, not assumed)

The stock b12810 prefill collapse is not memory, swap, or expert placement:

- 32K q8_0 and f16 runs both had flat page-file usage and near-zero sustained hard faults.
- Decode is stable (q8 p50 50.28 ms; f16 p50 180.06 ms); only prefill degrades with depth.
- A Windows CUDA user reports the same curve (470 tok/s at 3.5K -> 34.6 at 49K) with decode
  unaffected, and attributes it to Inkling's mask construction, not the GPU.
- An RX 6900 XT RDNA2/RADV user restores the Inkling graph-side compact bias that commit
  `9cd1953` removed and reports 665 tok/s at 24K with q8_0 KV, versus our 20.5-28.9 tok/s
  across 32K/64K.
- b12810's source still builds the dense per-head mask (`kq_mask_rel_pos`); the FA kernel's
  indexed-bias path is present (#32898) but the graph does not use it.

The measured branch is therefore guide Task 4A: restore the graph-side compact/indexed
bias, not a new engine or a different quant. A targeted Vulkan build is being prepared;
stock numbers above remain the reference.

## Largest verified cold run

The largest verified cold run is **128K**, not 500K. Do not read this table as a 500K claim.

| Field | Value |
|---|---|
| Prompt tokens (incl. template) | 129,434 |
| Generated tokens | 256 |
| Context capacity | 135,168 |
| Build | b12810 / ca123ba76 |
| Model | UD-IQ2_XXS |
| KV types | q4_0 / q4_0 |
| Expert placement | `--n-cpu-moe 6` (six MoE layers on the host) |
| Cold load | 5.75 s |
| Prefill | 5,254.7 s, 24.63 tok/s |
| Decode | 256 in 12.90 s, 19.76 tok/s |
| Decode p50 / p95 | 50.08 / 51.53 ms |
| Peak VRAM | 9,111.9 MiB adapter dedicated; 368.3 MiB shared |
| Peak RSS | 8,460.3 MiB working set |
| Available RAM minimum | 1,527.9 MiB |
| Page-file delta | +13 MiB |
| Status | PASS at 128K; 500K cold FAILED at 17.6% (device lost) |

The 32K q8 control (256 output) was 23.62 tok/s prefill, 19.76 tok/s decode, p50 50.28 ms,
p95 50.93 ms, 9,443 MiB VRAM, 8,933 MiB working set, -8 MiB page-file delta. The 32K q4
control (64 output) was 25.11/22.57 tok/s, p50 43.82 ms, p95 44.30 ms.

## 128K pass (measured)

`cold-128k-q4-ub256-ncmoe6` processed the full **129,434 / 129,434-token** cold prompt in
5,254.7 s (24.63 tok/s) and generated 256 tokens in 12.90 s (19.76 tok/s), p50 50.08 ms,
p95 51.53 ms. `cache_n=0`, `truncated=false`, no context shift, page-file delta +13 MiB.
Adapter peak was 9,111.9 MiB, working set 8,460.3 MiB, available RAM minimum 1,527.9 MiB.
KV was 1,188 + 56.25 MiB, compute 493.14 MiB, 14 graph splits, `--n-cpu-moe 6`, ub256.
The 1,000-character output is a coherent Tolstoy summary, cut only by the 256-token limit.

The first attempt (`cold-128k-q4-ub512-ncmoe2`, ub512, `--n-cpu-moe 2`) reached
104,448/129,434 tokens, then failed with `vk::Queue::submit: ErrorDeviceLost`. It was
spilling through shared memory: 1,367 MiB shared, 103,388 hard faults/s, 415 MiB free.
The retry cut shared use to 368 MiB and hard faults to 6,360/s, which is why it is also
faster (24.63 vs 16.04 tok/s at the failure depth). The speed came from removing a
pathological spill, not from a new algorithm.

## Decode screen (4K, measured)

| Placement | Threads | Decode tok/s | p50 ms |
|---|---:|---:|---:|
| all 49 layers on GPU | 12 | 37.4 | 26.4 |
| `--n-cpu-moe 8` | 12 | 20.0 | 47.6 |
| `--n-cpu-moe 12` | 12 | 14.4 | 68.4 |
| `--n-cpu-moe 14` | 12 | 12.0 | 78.8 |
| `--n-cpu-moe 14` | 8 | 13.5 | 72.8 |

The all-GPU ceiling is 37.4 tok/s. The 8.486 GB model at that rate reads 317 GB/s, which
is 99% of the RX 6700's 320 GB/s peak; 40 tok/s would need 339 GB/s, or 106% of peak. The
target is excluded by bandwidth even with zero host layers. Each host-resident expert
layer costs about 1.9 tok/s at 4K. The 500K placement improves from 12.0 to 13.5 tok/s
with 8 threads; the MoE expert cache regresses to 5.6-7.3 tok/s and is rejected. See
`docs/decode-screen.md` and `results/raw/decode-screen/`.

## 500K gate (measured, allocation only)

Two 500K allocations were attempted, no prompt was evaluated:

| Config | Context | KV MiB | Compute MiB | Splits | Adapter MiB | Page-file delta | Load |
|---|---:|---:|---:|---:|---:|---:|---:|
| q4, `--n-cpu-moe 14`, ub1024 | 500,736 | 4,401 + 56 | 5,621 | 62 | 9,287 | +233 MiB | 12.6 s |
| q4, `--n-cpu-moe 14`, ub256 | 500,736 | 4,401 + 56 | 3,246 | 62 | 9,501 | 0 MiB | 9.5 s |

The 500K fixture renders to **500,010 tokens** including the chat template (verified with
`/apply-template` + `/tokenize` at 500K context), so it meets the 500,000-token requirement.

The ub256 allocation fits with zero page-file growth, but allocation was not the hard
limit. The cold attempt that followed failed at 17.6% (below). Its early depth curve was
steeper than the 64K quadratic fit: marginal prefill fell from 19.5 tok/s at 2K to 6.73
at 88K, so the fit's 24.1 h projection is superseded by the measured failure.

The 500K compute arena is 5.6 GiB at ub1024 and 3.2 GiB at ub256, with 62 scheduler
splits. The relative-bias/mask tensors are the suspected major component, but this is not
yet a per-tensor attribution, and 62 splits are not proof of CPU fallback. The graph-side
compact-bias patch (reverse of `9cd1953`) improved 32K prefill only 22% (23.6 -> 28.9
tok/s); it did not remove the cost.

## 500K cold attempt (failed, measured)

`cold-500k-q4-ub256-ncmoe14-t8` processed **88,064 / 500,010 prompt tokens (17.6%)** in
8,504 s (10.36 tok/s average), then failed with
`vk::Queue::submit: ErrorDeviceLost` at 8,584 s. It was not a watchdog kill and not a
timeout; the 30-hour ceiling was not reached.

The cause is capacity spill, not a slow run. Adapter dedicated peaked at 9,411 MiB while
**shared GPU memory reached 4,120 MiB**, available RAM fell to **155 MiB**, hard faults
peaked at **53,171/s**, and the page file grew 2,094 -> 2,344 MiB. The 500K graph carries
KV 4,401 + 56 MiB and a 3,246 MiB compute arena with 62 splits; combined with the weights
it cannot fit in 10 GB VRAM plus 16 GB RAM, so WDDM spilled the overflow into shared
system memory and the Vulkan device was lost.

The depth curve was already collapsing:

| Tokens processed | Average tok/s | Marginal tok/s |
|---:|---:|---:|
| 2,048 | 19.54 | 19.54 |
| 8,192 | 18.72 | 17.84 |
| 32,768 | 16.19 | 13.63 |
| 64,000 | 12.44 | 7.88 |
| 88,064 | 10.36 | 6.73 |

At the failure point the marginal rate was 6.73 tok/s and still falling, so even without
the device loss the remaining 412K tokens projected beyond the 30-hour ceiling. The
largest verified cold run remains **128K**.

## Optimization campaign: the 500K allocation matrix

Stock b12810, q4 KV, ub256, 500,736 cells. The compact-bias build and stock produce the
same compute and splits, so the table is valid for both.

| `--n-cpu-moe` | Compute MiB | Splits | Adapter MiB | Shared MiB | Total MiB |
|---:|---:|---:|---:|---:|---:|
| 0 | 818 | 2 | 9,626 | 5,283 | 14,909 |
| 4 | 864 | 10 | 9,049 | 5,054 | 14,103 |
| 6 | 1,196 | 14 | 9,488 | 4,377 | 13,865 |
| 8 | 1,363 | 26 | 9,366 | 4,176 | 13,542 |
| 10 | 2,082 | 38 | 9,481 | 4,069 | 13,550 |
| 12 | 2,730 | 50 | 9,100 | 4,442 | 13,542 |
| 14 | 3,246 | 62 | 9,408 | 4,133 | 13,541 |

The working set is **~13.5 GiB at every placement**; the card is 10 GiB. Moving experts
between CPU and GPU only shifts bytes between adapter and shared memory. The 3,246 MiB
at ncmoe14 is CPU-expert staging, not the dense mask: stock all-GPU 500K is 818 MiB / 2
splits, identical to the compact-bias build.

Rejected paths: compact bias (no compute change, ncmoe14 decode 8.3 vs 13.7 stock),
post-#32898 master (all experts CPU, 7 tok/s; `-ot` PCIe copies 1.4-3.1), TurboQuant KV
(Atomic build cannot load `inkling2_loop`), chunked mask (9.39 GB allocation OOM), DSpark
(-20.7% on prose), ngram (zero drafts).

At 500K the decode reads 8.43 GB of weights + 4.78 GB of q4 KV = **13.21 GB/token**. At
320 GB/s that is **24.2 tok/s absolute**, before inefficiency. 40 tok/s needs **528 GB/s
(165% of peak)**. Even IQ1_S + 2-bit KV is 9.28 GB/token and still needs 371 GB/s for 40.
The requirement is a >=16 GiB, >=528 GB/s GPU (24 GB RX 7900 XTX / RTX 4090 class). See
`docs/final-wall.md`.

## What was tried

1. Stock b12810 Vulkan, 4K f16: pass, 164 tok/s prefill, 25 tok/s decode.
2. 32K sweep: f16 70.8 tok/s prefill but 5.5 tok/s decode; q8 23.6/19.8; q4
   25.1/22.6. All decode p50/p95 stable; prefill collapses with depth.
3. Microbatch 512/1024 at 4K: q4/q8 ~174 tok/s, no large gain; 32K used 1024.
4. KV precision: q4/q8 fit and decode well; f16 is faster to prefill but cannot fit 500K
   and is 3.6x slower to decode on this RDNA2 driver.
5. Memory: closing Chrome/Discord/Spotify/Steam removed the 4K page-file growth.
   `--load-mode none` and working-set trimming were rejected (4x slower prefill).
6. Graph-side compact bias reverse of `9cd1953`: built, tested, +22% at 32K only.
7. 500K allocation: ub1024 needs 5.6 GiB compute and +233 MiB page file; ub256 fits with
   zero page-file growth but 3.2 GiB compute and 62 graph splits.
8. 64K cold q4: pass, 64,526 tokens, 20.52 tok/s prefill, 20.84 tok/s decode, 9,567 MiB
   adapter, 9,557 MiB working set, -28 MiB page-file delta.

## Smallest next change supported by the measurements

- **Memory:** apply the closed `#32752` "build mask in chunks" graph patch (or equivalent
  exact tiling) to cut the 500K dense-mask buffer from ~3.2 GiB to a few hundred MiB. This
  is a graph-side change, not a new engine. It does not fix the timing gate by itself.
- **Time:** the 24 h projection is dominated by the mask/global-attention cost. The
  smallest measured alternative is the Linux/RADV path: an RX 6900 XT RDNA2 report gets
  665 tok/s at 24K with q8 KV and the graphics queue, versus our 20.5-28.9 tok/s. That is
  a system/OS change and was not attempted here. A sparse global-prefill implementation
  (guide Task 4B) is the in-repo alternative but is much larger than a patch.
- **Budget:** 128K is projected at 2.45 h, above the 90-minute per-run ceiling; 500K is
  projected at 24.1 h. Both are blocked, not failed. Do not launch a full 500K cold prefill
  on stock Windows Vulkan without accepting a ~24 h run.

## Retrieval (partial)

See `results/retrieval-summary.json` and `results/retrieval-32k-benign-summary.json`.
Two 32K queries were attempted:

- "vault access code" needle: safety refusal, no clean extraction.
- benign "sealed letter" needle: the model found "A silver wolf" in the text, then looped
  the phrase repeatedly and appended non-ASCII output. The scorer classifies this as
  `repetition`, not a pass.

The remaining seven questions were not run because `cache_prompt=true` did not reuse the
32K prefix (a 4K control with a repeated 3,176-token prefix still reported `cache_n=0`),
so each would need another ~22-minute prefill. A 4K benign control also located the fact
only in reasoning, with no clean final answer. These are quality/safety limitations of the
IQ2_XXS model, not a cold performance result; no 500K retrieval is claimed.
