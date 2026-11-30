# Plan: 50 tok/s at 500K

Written 2026-11-30 for the overnight run. This is the working plan. It supersedes any
"ceiling" statement in any other document.

## The equation, which is the only honest form

```
tok/s = 320 GB/s x efficiency / bytes_per_token
```

320 GB/s is the RX 6700's DRAM. Everything else — bytes, efficiency — is representation, and
representations change. Do not restate a ceiling. Restate this equation and name what moved.

At the last measurement: **8.35 GB/token at ~40% of peak = 65 ms = 13.3 tok/s** (13.9 after
the ffn-ctrl fix).

For 50 tok/s the token must be **20 ms**, so:

```
bytes / efficiency = 6.4 GB
```

| bytes/token | efficiency needed | reachable? |
|---:|---:|---|
| 8.35 GB (today) | 130% | no |
| 6.4 GB | 100% | no |
| 5.3 GB | 83% | hard |
| **4.3 GB** | **67%** | **the target** |
| 3.2 GB | 50% | within Flint's 54% |

**Target: 4.3 GB/token at 67% of DRAM peak.** Both numbers are ordinary. Flint runs at 54%.

## Lever 1 — bytes: 8.35 -> 4.3 GB

| Item | Bytes now | Target | How | Status |
|---|---:|---:|---|---|
| KV read | 5.12 GB | 2.4 GB | Attention Matching per-key bias, 5% union | analysed, not built |
| KV selection | (in the 5.12) | — | pq88w at 11.34% + tail vector = 4.41% err | measured |
| Score plane round-trip | 0.77 GB | **0** | fused one-pass K+V, 4 KV heads/workgroup | **landed**: -4.6 ms attention term; 0.77 GB = **3.35 ms** at 227-230 GB/s |
| Expert weights | ~0.92 GB | 0.92 | at machine rate, no cut available | measured |
| Dense/loop weights | ~1.5 GB | 1.5 | at machine rate | measured |
| Head | 0.25 GB | 0.25 | 32K candidate list saves 0.2 | not built |

The two that matter: **score round-trip** and **AM at 5% union**. The score
round trip is 0.77 GB = **3.35 ms** at the attention-local 227-230 GB/s, not 5 ms:
5 ms is the same bytes at the token-average 128-139 GB/s. The fused one-pass V
pass is cos-gated, not bit-exact (online softmax); the measured attention delta
is -0.58 ms/visit = **-4.6 ms/token** (2.54 vs 3.12 ms per global visit).

## Lever 2 — efficiency: 40% -> 67%

| Overhead | ms | Fix |
|---|---:|---|
| barriers, 2,104/token at 3.7 us | ~8 | measured **1,891 emitted + 45 empty skipped** after the control merges; <=1,200 needs per-j control scratch (-336) |
| PCIe expert gather, 49 MB/token | ~4.1 | larger transfers per visit, overlap with compute |
| FFN at 114 GB/s (hot 155-178) | 2.8 | dequant+DRAM bound; needs <=3.2 bits or 400 GB/s. Parked |
| m=1 dispatch residue | ? | `docs/m1-audit.md` sweep, in flight |

If all overhead were removed at today's effective bandwidth the token would be 44.8 ms
(22.3 tok/s). Bytes and efficiency must move together: 4.3 GB at 67% is 20 ms.

## Measured: prefill attention v2, landed 2026-11-30

Cold-document latency is a prefill term, not the steady-state token equation above.
The production 500K prefill was 151.7 min; 136.5 min of it is global attention (inferred).

- **475K, one global layer: 59,269.1 -> 45,051.6 ms = 1.316x**, 1.642 -> 2.160 TFLOP/s,
  cos 1.0000000, max_abs 1.70e-6. 128K: 1.284x. 16K: 1.392x.
- **Landed:** `attn_prefill2_q4d1` in `prefill-chain` for the m>1 global branch; the m==1
  branch keeps `attn_prefill_1`. `INKLING_ATTN_V2=0` restores the old kernel for A/B.
- **Projection: 110-119 min for a cold 500K prefill, central ~115 min.** Bases: 12.3 PFLOP
  at the measured 2.160 TFLOP/s + 15.2 min non-attention = 110.0; whole-wall ratio
  151.7 / 1.3156 = 115.3; fixed non-attention 15.2 + 136.5 / 1.3156 = 119.0. Labelled a
  projection from the measured 475K rate; the 500K prefill was not rerun.
- **Withdrawn:** the 78/103-min numbers derived from the 16K shape. That shape's 2.335
  TFLOP/s is the first-chunk rate and is 1.55x above the schedule-average 1.503 TFLOP/s
  implied by run69, so applying it to the whole schedule was 32% optimistic. At 475K the
  old kernel's projection is 139.9 vs 151.7 measured, within 8%, so 475K is the basis.
- Correctness: 16K synthetic cos 1.0000000; the real 16K prefill A/B is in
  `docs/prefill-attn.md` section 10 and `results/raw/prefill-chain/attn2-16k-*`.

## Queue, in order

1. Score-plane round-trip -> 0.77 GB. **Landed:** fused one-pass, 2.54 vs 3.12 ms
   per global visit (-4.6 ms attention term), cos 1.000000000 / max_abs 2.4e-6.
   v1 (2 KV heads/workgroup) measured +0.44 ms/visit and is the documented negative.
2. m=1 sweep -> prevent the fifth occurrence. **In flight.**
3. Attention Matching: needs a **reference-query pass** (our dump has 384 queries/head,
   AM needs ~50k). Dump more queries, then fit per-key beta + refit C_v. Gate: <=4.0% error
   at 11.34% union, or <=4.4% at <=8.0% union.
4. Barrier reduction after (1). Gate: <=1,200/token. Measured 1,891 emitted
   (+45 empty skipped) from 2,104; the next -336 is per-j control scratch.
5. Expert gather consolidation. Gate: <=2 ms.
6. WHT on the KV write path: **-33% storage error, free**. Quality win, land it.
7. 32K head candidate list: 0.2 GB, exact-for-greedy.

## Rules for this run

- **Never declare a ceiling.** State the equation, name the term that moved, run the next experiment.
- Every claim needs a raw log and a commit. Measured / projected / speculative, labelled.
- When stuck: survey, then port. Someone has already attacked the binding term.
  `AGENTS.md` "Methodology harvesting" is the operating rule.
- One GPU job at a time. Check for live processes; the `.gpu-owner-*` markers are often stale.
- Quality is not optional: a fast engine that loops is not a product. Keep the 16K gate green.
- Commit every result. Update `docs/autonomous-log.md`.

## What "done" means tonight

Not necessarily 50. But: **no unmeasured term left in the 60 ms table**, and at least one of
{score plane, AM selection, barriers, gather} landed and measured. Then the equation is
re-evaluated with real numbers, and the next term is attacked.

## GPU arbitration (learned the hard way)

Multiple agents run overnight against one 10 GB card. Three separate `build_bank` attempts
died with `in use 12.28 GB` because a stray `llama-server` held **7.88 GB**. Rules:

1. **Before claiming the card**, check for live processes, not markers:
   `Get-Process | ? { $_.ProcessName -match 'llama|prefill|serve-500k|graph48' }`
   A `.gpu-owner-*` marker with no process attached is **stale** — delete it.
2. **`llama-server` must never be left running.** It is not part of any measurement here and
   it takes 7.9 GB. Kill it the moment it is seen.
3. The full-bank decode graph needs **~10 GB device + ~10 GB host**. Anything else resident
   (a prefill, a server, a second agent) makes it die in `build_bank`, not slowly — it dies.
   So long prefill jobs and token-level decode timing must be **serialised**, not overlapped.
4. Prefer the small-context A/B (one visit, layer-5 cache) for kernel work; it needs a
   fraction of the memory and answers the same question. Reserve the full-bank run for
   end-to-end confirmation, alone on the card.
5. Record every measurement's device usage in the raw log, so a contended run is identifiable
   after the fact and never mistaken for a clean one.
