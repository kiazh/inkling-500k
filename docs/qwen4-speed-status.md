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

## The cliff is expert bytes in VRAM (proven 2026-12-07 23:55)

Built q1_0 from Q8_0 and measured it even though its quality is broken (raw completion loops:
"the city of the city of the city of..."). Compute does not care about quality, so the speed is
valid as a diagnostic:

| model | expert bytes | decode @65536 | decode @262144 |
|---|---:|---:|---:|
| UD-IQ1_S | 6.89 GiB | 52.2 | 26.0 |
| q1_0 from Q8 | 4.32 GiB | 52.6 | **51.6** |

With 4.32 GiB of experts the 250K window runs at the same speed as 64K. **The 64K-98K step was
VRAM residency all along**, not an algorithmic threshold: total footprint (experts + 1.69 GiB
weights + ~1.7 GiB q4_0 KV) crosses ~9.1 GiB, which is what is left of 10 GB after the desktop
takes 0.73.

Boundary check with IQ1_S: fast at 73728 (KV 0.39, total 8.97), slow at 81920 (KV 0.44, total
9.02). So the usable ceiling is ~9.0 GiB.

## The consequence: prune ~17% of experts

At a 262144 window:

```
budget            9.0 GiB
- weights         1.69
- q4_0 KV         1.70
= experts         5.6 GiB
```

IQ1_S experts are 6.89 GiB, i.e. **17% too large**. Pruning 256 -> ~212 experts lands at
5.7 GiB and should put the 250K window on the 52 tok/s branch with the weights otherwise
untouched.

Quality floor evidence, all measured on this box:

| expert quant | bytes | quality |
|---|---:|---|
| IQ1_S (1.56 bpw) | 6.89 GiB | **9/10** |
| q1_0 from IQ2 (1.06 bpw) | 4.32 GiB | 0/10 |
| q1_0 from Q8 (1.06 bpw) | 4.32 GiB | broken - loops, repeats the prompt |

So 1.06 bpw is out regardless of source, and 1.56 bpw is fine. Pruning keeps 1.56 bpw and
removes whole experts instead of squeezing every weight, which is why it is the right lever:
REAP's published 20-25% prune is near-lossless on MoE models of this shape.

Nothing below ~1.5 bpw is viable for this model, so "shrink the quant further" is a dead end.
The options are pruning, or accepting 64K at 52 tok/s.
