# Qwen4 @ 250K: speed status, 2026-12-07 night

Measured on RX 6700 10 GB, Vulkan, llama.cpp 7a7142b, model UD-IQ1_S, q4_0 KV, `-ub 256`.

## The one solid, reproducible finding: a step at ~64K-98K

Decode with an empty cache, varying only the allocated context (`tools/qwen-spec.ps1`,
`-N 64`, same prompt):

| `-c` | decode tok/s | prefill tok/s |
|---|---:|---:|
| 4096 | 51.84 | 120.5 |
| 32768 | 51.58 | 123.9 |
| 49152 | 51.89 | 129.3 |
| 65536 | 52.18 | 128.6 |
| 98304 | 27.10 | 66.5 |
| 131072 | 26.67 | 68.8 |
| 196608 | 27.13 | 61.2 |
| 262144 | 25.98 | 59.8 |

A **sharp step between 65,536 and 98,304**, then flat. Prefill steps with it (129 -> 66 tok/s),
so the same threshold affects both phases. It is a threshold, not a slope: 26-27 tok/s is
identical from 98K to 262K.

Note this also means most of the "250K is slow" cost is **not** proportional to context. Going
from 98K to 250K is free; going from 65K to 98K costs half the throughput.

## What the threshold is NOT (each tested)

| candidate | test | result |
|---|---|---|
| Quantized-KV sparse FA gate | `GGML_VK_FA_SPARSE_DISABLE=1` A/B at 262144 | 26.54 vs 27.14 — no effect |
| f16 vs quantized KV | f16 KV at 65536 | 26.27 — f16 is the slow one, so KV precision is not the threshold |
| VRAM pressure | `-ncmoe 2` and `-ncmoe 4` at 262144 (frees ~0.4/0.8 GiB) | 22.5 and 16.4 — worse, CPU expert cost dominates |
| ubatch | `-ub 128 / 64` at 262144 | 18.8 / 17.5 (under load) — no effect |
| Vulkan env knobs | 7 arms | 17.6-19.2, all noise |

The earlier "VRAM spill" story fit the 64K->98K step (total 8.93 -> 9.10 GiB against ~9.2
usable), but `ncmoe` disproves it as the *sole* mechanism: freeing VRAM that way costs more
than it saves. Recorded as unresolved.

## MTP (speculative decoding) is the one confirmed win

Depth 2, unsloth's documented default. Exact output - drafted tokens are verified.

| context | open-ended | copy-heavy text | acceptance |
|---|---:|---:|---:|
| 262,144 | 28.1 / 32.4 | 41.8 / 42.2 / 42.2 | 42/42 |
| 65,536 | 25.5 | 32.9 | 42/42 |

Depth 1 gave 31.8 / 33.0; depth 3 gave 24.1 (acceptance 0.48) and is why an early test wrongly
concluded speculation was useless.

## Variance warning

Run-to-run spread is large (±2x in the worst case) and correlates with whatever else holds
VRAM - a running chat server cost ~0.73 GB and dropped 250K decode from 26.6 to 18.7. **Any
number quoted here needs its VRAM context.** Single runs are not evidence; the table above is
the best-sampled set.

## The open question the Q8 download answers

`q1_0` halves expert bytes (9.09 -> 4.3 GiB). If the 64K-98K step is caused by total VRAM, a
262144 window with q1_0 should sit near the fast branch (~50 tok/s) instead of 26. If it stays
~27, the threshold is something else in the qwen4exp long-context path and 64K is the fastest
usable window on this card.

Q8_0 download: `models/qwen4/q8`, ~56 GB, `tools/dl-q8.ps1` (resumes). Then
`tools/gen-tensor-types.py q1_0 ... && tools/qwen-requant.ps1 -Imatrix ... -MaxBufferMiB 512`,
QA gate, then a 262144 measurement.
