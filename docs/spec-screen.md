# Speculative-decoding screen (4K, measured)

> **Correction (2026-11-27 late): not valid for mainline DSpark.**
> The drafter used here, `models/atomic/dspark-Inkling-2-Mini-Q8_0.gguf`, is the
> old root/Unsloth drafter format. Mainline DSpark is PR #32218 at head
> `e4b1cb531` and needs
> `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file` (503,889,952 B,
> sha256 `3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0`),
> renamed to `.gguf`. The 48.4% acceptance / mean len 2.44 numbers below do not
> apply to the mainline drafter. The mainline support README reports only
> **~1.1-1.2x** with `--spec-draft-n-max 5`, and says n_max=2 can be slower than
> no drafter at all. The old drafter was not re-tested on #32218. This screen is
> historical evidence only. New acceptance runs use temp 1.0, top_p 1.0,
> top_k 0, min_p 0 (small quants loop at temp 0); this screen used greedy temp 0.

Date: 2026-11-27. Stock b12810 (`ca123ba76`), UD-IQ2_XXS, q4_0/q4_0 KV, ub256,
8 threads, 3,843-token cold prompt, 128 generated tokens, `cache_prompt=false`.

The DSpark drafter is the 481 MiB `dspark-Inkling-2-Mini-Q8_0.gguf` exported by
AtomicChat from Thinking Machines' `mtp.safetensors`. It loads and runs on the stock
Vulkan build. The server reported **48.4% draft acceptance** (75 accepted / 155
generated) and mean accepted length 2.44.

## Results

| Placement | Speculation | Decode tok/s | Delta | Prefill tok/s |
|---|---|---|---:|---:|
| all 49 layers GPU | none | **38.53** | — | 150.5 |
| all 49 layers GPU | DSpark, n_max=3 | 30.54 | **-20.7%** | 149.4 |
| all 49 layers GPU | DSpark, n_max=7 | 9.68 | -74.9% | 133.6 |
| all 49 layers GPU | ngram-simple | 38.15 | -1.0% | 150.6 |
| all 49 layers GPU | ngram-map-k4v | 38.34 | -0.5% | 150.5 |
| all 49 layers GPU | ngram-mod | 38.30 | -0.6% | 150.0 |
| `--n-cpu-moe 14` | none | 13.70 | — | 99.4 |
| `--n-cpu-moe 14` | DSpark, n_max=3 | 11.68 | **-14.7%** | 108.9 |
| `--n-cpu-moe 14` | ngram-map-k4v | 13.63 | -0.5% | 99.3 |

The ngram decoders generated **zero drafts** on this task: `#gen drafts = 0`. The
summary text does not reproduce a long enough exact n-gram from the 3,843-token
prompt for the lookup to fire.

## Why DSpark loses here

DSpark is trained to help code and tool-call generation. AtomicChat's own A100 run
used code, explanation and JSON prompts and saw +35% with 44.9% acceptance
(46.4 -> 62.7 tok/s). An independent M5 Max report shows the same split: prose
39 -> 33 tok/s (-15%), code 38 -> 53 (+39%), tool calls 40 -> 57 (+43%). Our
benchmark is a prose summary, so the negative result is expected, not a broken
draft.

The mechanical reason is MoE verification cost: a 4-token verification pass may read
up to four times as many distinct experts as a single-token pass. At 4K the target is
already at 99% of DRAM bandwidth, so the extra expert reads are not free. On a
bandwidth-saturated RX 6700 the loss is larger than on an A100.

## Decision

Speculative decoding is **not** the route to 40 tok/s for this prose task. It is
rejected for the 500K run. The remaining lever is memory: the compact indexed-bias
FA path (upstream #32898, merged 2026-11-27) removes the dense 500K mask and allows
the CPU-resident expert layers to move back to the GPU. That raises the base decode
rate; no draft model is involved.
