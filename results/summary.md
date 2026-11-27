# Measured summary

Status: ladder in progress. Values below are measured; the 500K rung is not yet claimed.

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
| 64K | — | — | — | — | — | — | — | — | NOT RUN (timing gate) |
| 128K | — | — | — | — | — | — | — | — | NOT RUN (timing gate) |
| 256K | — | — | — | — | — | — | — | — | NOT RUN (timing gate) |
| 500K | — | — | — | — | — | — | — | — | COLD PREFILL NOT RUN |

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

The q8 tail is tight at 32K; the f16 path is uniformly ~3.6x slower per token.

## Diagnosis (measured, not assumed)

The stock b12810 prefill collapse is not memory, swap, or expert placement:

- 32K q8_0 and f16 runs both had flat page-file usage and near-zero sustained hard faults.
- Decode is stable (q8 p50 50.28 ms; f16 p50 180.06 ms); only prefill degrades with depth.
- A Windows CUDA user reports the same curve (470 tok/s at 3.5K -> 34.6 at 49K) with decode
  unaffected, and attributes it to Inkling's mask construction, not the GPU.
- An RX 6900 XT RDNA2/RADV user restores the Inkling graph-side compact bias that commit
  `9cd1953` removed and reports 665 tok/s at 24K with q8_0 KV, versus our 23.6 at 32K.
- b12810's source still builds the dense per-head mask (`kq_mask_rel_pos`); the FA kernel's
  indexed-bias path is present (#32898) but the graph does not use it.

The measured branch is therefore guide Task 4A: restore the graph-side compact/indexed
bias, not a new engine or a different quant. A targeted Vulkan build is being prepared;
stock numbers above remain the reference.

## Largest verified cold run

The largest verified cold run is currently **32K**, not 500K. Do not read this table as a
500K claim.

| Field | Value |
|---|---|
| Prompt tokens (incl. template) | 32,554 |
| Generated tokens | 256 |
| Context capacity | 36,864 |
| Build | b12810 / ca123ba76 |
| Model | UD-IQ2_XXS |
| KV types | q8_0 / q8_0 |
| Expert placement | all 49/49 layers on Vulkan0 |
| Cold load | 8.74 s |
| Prefill | 1,378 s, 23.62 tok/s |
| TTFT | 1,378.65 s (request); 1,387.4 s cold end-to-end |
| Decode | 256 in 12.91 s, 19.76 tok/s |
| Decode p50 / p95 | 50.28 / 50.93 ms |
| Peak VRAM | 9,443 MiB adapter dedicated |
| Peak RSS | 8,933 MiB |
| Page-file delta | -8 MiB |
| Status | PASS at 32K; 500K cold prefill NOT RUN |

The q4 control at the same 32K prompt generated 64 tokens: 25.11 tok/s prefill,
22.57 tok/s decode, p50 43.82 ms, p95 44.30 ms, 9,502 MiB VRAM, 8,915 MiB RSS, 0 MiB
page-file delta.

## 500K gate (measured, allocation only)

Two 500K allocations were attempted, no prompt was evaluated:

| Config | Context | KV MiB | Compute MiB | Splits | Adapter MiB | Page-file delta | Load |
|---|---:|---:|---:|---:|---:|---:|---:|
| q4, `--n-cpu-moe 14`, ub1024 | 500,736 | 4,401 + 56 | 5,621 | 62 | 9,287 | +233 MiB | 12.6 s |
| q4, `--n-cpu-moe 14`, ub256 | 500,736 | 4,401 + 56 | 3,246 | 62 | 9,501 | 0 MiB | 9.5 s |

The 500K fixture renders to **500,010 tokens** including the chat template (verified with
`/apply-template` + `/tokenize` at 500K context), so it meets the 500,000-token requirement.

The ub256 allocation fits with zero page-file growth, but it is **allocation-only**. A cold
500K prefill was not run: the measured 32K prefill is 25.1 tok/s (q4) and 28.9 tok/s (patched
q8), and a quadratic fit to the 32K depth curve projects **20-28 hours** for 500K. At ub256
the batch count is four times larger than ub1024, so that projection is optimistic for a
real 500K run. The guide's timing gate is not met.

The 500K compute arena is 5.6 GiB at ub1024 and 3.2 GiB at ub256, with 62 scheduler
splits. The relative-bias/mask tensors are the suspected major component, but this is not
yet a per-tensor attribution, and 62 splits are not proof of CPU fallback. The graph-side
compact-bias patch (reverse of `9cd1953`) improved 32K prefill only 22% (23.6 -> 28.9
tok/s); it did not remove the cost.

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

## Smallest next change supported by the measurements

- **Memory:** apply the closed `#32752` "build mask in chunks" graph patch (or equivalent
  exact tiling) to cut the 500K dense-mask buffer from ~3.2 GiB to a few hundred MiB. This
  is a graph-side change, not a new engine. It does not fix the timing gate by itself.
- **Time:** the 20-28 h projection is dominated by the mask/global-attention cost. The
  smallest measured alternative is the Linux/RADV path: an RX 6900 XT RDNA2 report gets
  665 tok/s at 24K with q8 KV and the graphics queue, versus our 23.6-28.9 tok/s. That is
  a system/OS change and was not attempted here. A sparse global-prefill implementation
  (guide Task 4B) is the in-repo alternative but is much larger than a patch.
- **Do not** launch a full 500K cold prefill on stock Windows Vulkan without accepting a
  20-28 h run. The 500K result here is allocation-only and is labelled as such.

## Retrieval (partial)

See `results/retrieval-summary.json`. The 32K attempt returned a safety refusal on the
"vault access code" needle; the remaining eight questions were not run because
`cache_prompt=true` did not reuse the 32K prefix (a 4K control with a repeated 3,176-token
prefix still reported `cache_n=0`), so each would need another ~22-minute prefill.

A benign 4K control ("The sealed letter is marked with a silver wolf.") shows the model
locates the fact in its reasoning, but it did not emit a clean short final answer within
128 tokens. This is a quality/safety limitation of the IQ2_XXS model, not a cold
performance result, and no 500K retrieval is claimed.
