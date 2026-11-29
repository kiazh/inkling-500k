# Integration plan: one engine, every measured win

Status: 2026-11-29. This document is the answer to "take the best of everything and
combine". It lists only levers with a measured number behind them, marks whether each is
already in the decode path, and defines the single composite run that settles the 50
question.

Rule for this phase: **no new levers until the measured ones are in one binary.** Anything
that is not on this page waits.

## 1. The levers we actually have

| # | Lever | Measured result | In the 500K decode path? |
|---|---|---|---|
| 1 | 48-visit chunked prefill | 500K in 151.7 min, 54.9 tok/s, 8.63 GB (corrected, 0a2) | yes |
| 2 | Global cross-pass KV sharing | 32K PPL +6.27%, KV 380 -> 218 MiB, 30.44 -> 31.14 tok/s | yes |
| 3 | M18 Q2_0 down ILP4 | 0.0698 -> 0.0260 ms, 2.68x, 267.7 GB/s, bit-identical | built, untimed on AMD |
| 4 | Expert cache (4 GiB) | 96% of requests hit, cold tail 16.4 MB/token = 1.3 ms | **no — decode still streams** |
| 5 | pq88w sparse KV | 4.82% err at 23.05% union, scan 2.02 ms, attention 6.18 ms | **no — kernel unbuilt** |
| 6 | 32K head candidate list | head 246 -> 40.1 MB, -2.26 ms | **no** |
| 7 | Reasoning effort + thinking budget | template-only; 318 -> 174 thinking tokens on the author's model | **no — engine has no chat path** |
| 8 | Unbound v3 / Prime behaviour | 2.4x everyday answer time, 8.6x on multi-step tasks | **no — requant in progress** |

Levers 1-3 are in. Levers 4-8 are measured elsewhere and not combined. That gap, not
physics, is why the current 500K decode is 0.22 tok/s.

## 2. Why 0.218 tok/s exists

Measured end-to-end, 256 tokens on the real 499,995-token prompt: **0.218 tok/s**,
p50 4.537 s, p95 5.044 s, GPU ~2.9 s/token, device 3.96 GB. At 128K the same path runs
**0.413 tok/s**. The 1-key graph in the same engine runs **38.423 tok/s**.

So the checkpoint/state decode is **176x slower than the engine's own fast path**. Four
causes, all identified by measurement:

1. **Expert streaming.** ~1 GB/token of top-8 expert traffic over PCIe, every token.
2. **Prefill attention kernel.** The decode path uses the prefill kernel, not graph48's
   one-command-buffer fast-attention decode.
3. **Host-side grouping.** Top-8 expert grouping runs on the host 48 times per token.
4. **48 visits.** Every token pays all 48 loop visits.

Lever 4 addresses (1) and is already measured: a 4 GiB hot-expert cache covers ~96% of
expert requests, cold replay 16.4 MB/token = 1.3 ms. Capacity: 4 GiB cache + 2.62 GB KV +
~1 GB dense + stream buffer = **~7.6 GB of 10 GB**.

Nothing else on this page matters until the decode path stops being the prefill path.
0.218 -> ~30 is the single largest step available, and it is integration, not research.

## 3. The composite projection

Non-attention floor, from the handoff (experts 9.25 ms + dense 7.0 ms = 16.25 ms):

| Configuration | Attention | Token | tok/s |
|---|---:|---:|---:|
| Floor + dense attention | 18.07 ms | 34.32 ms | 29.1 |
| Floor + pq88w f=10% (2.02 ms scan) | 6.18 ms | 22.43 ms | **44.6** |
| Floor - head list + pq88w | 6.18 ms | 20.17 ms | **49.6** |
| Floor - head list + pq88w @250 GB/s scan | 5.17 ms | 19.16 ms | **52.2** |

All four rows are projections over measured components. They are not runs. The 6.18 ms
assumes a union-gather kernel at the 255 GB/s ceiling; the only gather measured so far is
34 GB/s, so 6.18 ms is optimistic by an unknown factor.

**What would make 50 real:** lever 4 in the binary, then lever 5's gather kernel at
>=200 GB/s, then lever 6. Three builds, each with a gate.

## 4. The two axes multiply

Answer time is not just tok/s:

```
total = prefill + output_tokens / tok_s
```

| Lever | Effect on a huge task |
|---|---|
| Prefill reuse (persistent 500K session) | 148 min -> seconds for every question after the first |
| Fewer tokens per answer (lever 7/8) | 1.8x everyday, 8.6x multi-step |
| Higher tok/s (levers 3-6) | 2.4x at best |

So "best of everything" is all three. A 2.4x tok/s win plus a 1.8x token win is 4.3x
faster answers, and prefill reuse is another order of magnitude on repeat questions.

## 5. Build order (one GPU job at a time)

1. **Expert cache in the 500K decode** (lever 4). Gate: >=25 tok/s at 499,995 context,
   coherent 256 tokens, device <=9.5 GB. Everything else waits.
2. **pq88w selector + union gather kernel** (lever 5). Gate: measured attention <=8 ms for
   8 global visits, error <=5% vs dense on the same prompts.
3. **32K head candidate list** (lever 6). Gate: -2 ms measured, identical argmax on the
   validation prompt.
4. **Chat path: effort + thinking budget** (lever 7). Gate: answer time and quality at
   budget 4096 / 1024 / 512.
5. **Unbound v3 at <=8.4 GB** (lever 8). Gate: loads in our engine, 744 tensors, coherent,
   and fewer thinking tokens than base on the same prompts.
6. **Persistent 500K server** tying 1-5 together. Gate: second-question TTFT << prefill.

## 6. What we deliberately drop

- Unbound's creative-writing and roleplay deltas: 29 prompts, wide intervals, not a lever.
- The "3x faster" claim as a speed result: it is fewer tokens, not more tok/s.
- Any further exotic KV codec, cross-layer synthesis, early exit, or loop cutting: all
  measured as losses or quality failures.
- 1M: dropped, time-infeasible.

## 7. Non-claims

No 50 tok/s claim. No 500K Unbound claim. The current end-to-end 500K decode is 0.22 tok/s
on a pre-fix tail; the corrected run is pending. Every number above is either measured in
isolation or a projection over measured components, and is labelled as such.
