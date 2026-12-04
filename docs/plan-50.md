# Plan: 50 tok/s at 500K

Written 2026-11-30 for the overnight run. This is the working plan. It supersedes any
"ceiling" statement in any other document.

## The equation, which is the only honest form

```
tok/s = 320 GB/s x efficiency / bytes_per_token
```

320 GB/s is the RX 6700's DRAM. Everything else — bytes, efficiency — is representation, and
representations change. Do not restate a ceiling. Restate this equation and name what moved.

Last measured full token (pre-combined build, weight-path `e2e-64`, `srv30`,
64 tokens): **60.1 ms p50 = 13.9 tok/s**, which is **43.4%** at 8.35 GB/token
(8.35 / 0.0601 / 320). The earlier 65 ms row was the 4.75 GB bank before the
ffn-ctrl fix.

With the score plane gone the bytes are 8.35 - 0.77 = **7.58 GB/token**; the
measured attention term is -4.6 ms, so the same token is **55.5 ms = 18.0
tok/s** [P] at 7.58/0.0555 = 136.6 GB/s = **42.7%** of 320. The 16K token on
main measures 43 ms p50 / 18.4 tok/s [M].

The combined build (dense swap `012cacd` + fused attention `ac2accc` + barriers
`7fc2d8c`) is built and its A/B is scripted, but **not measured**: the card was
held continuously by the Attention Matching / prefill jobs for 60+ min and every
500K attempt died in `build_bank` with a co-tenant holding the device budget.
No combined token is claimed in this plan; see "Measurement status" at the end.

For 50 tok/s the token must be **20 ms**, so:

```
bytes / efficiency = 6.4 GB
```

| bytes/token | efficiency needed | reachable? |
|---:|---:|---|
| 8.35 GB (dense today) | 130% | no |
| 5.3 GB | 83% | hard |
| **3.8 GB (sparse KV + score plane gone)** | **60%** | **the target** |
| 3.2 GB | 50% | inside Flint's measured 54% |

**Target: 3.8 GB/token at 60% of DRAM peak.**

That moved on 2026-11-30 when the gather was measured properly. The previous target was
4.3 GB at 67%. The gather is **90 GB/s**, not the 34 GB/s a one-workgroup latency probe had
suggested, and the indirect in-place read wins **3.5×** over a staging buffer:

| arm (11.34% union, 72.6 MB/visit) | ms/visit | GB/s useful | 8 visits |
|---|---:|---:|---:|
| dense stream of the same 640 MB | 2.82 | 227.0 | 22.6 |
| **interleaved, one thread per row** | **0.78** | **93.0** | **6.2** |
| staging gather (read+write+read) | 1.88 | 77.1 r+w | 15.0 — **wrong design** |

CORRECTED 2026-11-30 by measurement: the scan is **4.4 ms, not 2.0** (the 2.0 was a
projection at 127 GB/s; the kernel measures 53.5 GB/s at true 500K geometry), and **pq84w is
rejected on error** — 7.61% at 11.62% union against pq88w's 4.41%, a 72% regression. So the
attention term is **6.4 + 4.4 + 0.3 = ~11.1 ms**, still −10 to −12 ms/token against dense but
**2.8 ms over the ≤8 ms gate**, and the gap is a kernel gap (the same 32 MB streams at
191–230 GB/s), not a bytes gap. The GPU selector also fails its correctness check at this
date (21.1% vs 4.41% at an identical union). See docs/kv-sparse-engine.md.

And the sparse path **sharpens** attention rather than hedging it — margin **1.743× dense**,
maxp 1.407×, top10 1.402×. The exact opposite of WHT's −3.2%. Its real perturbation is
`p_tail = 0.101`: 10.1% of the answer mass becomes a mean vector instead of keys.

## Lever 1 — bytes: 8.35 -> 4.3 GB

| Item | Bytes now | Target | How | Status |
|---|---:|---:|---|---|
| KV read | 5.12 GB | 3.5-4.0 GB | QAT-only: V-writer 2-bit (P 0.25-0.35, -1.5 GB) or 3-bit writer (P 0.25) | PTQ/selection closed on the tail |
| KV selection | (in the 4.66) | - | pq88w at 11.34% + tail vector = 4.41% err | measured |
| Score plane round-trip | 0.77 GB | **0** | fused one-pass K+V, 4 KV heads/workgroup | **landed**: -4.6 ms attention term; 0.77 GB = **3.35 ms** at 227-230 GB/s |
| Expert weights | ~0.92 GB | 0.92 | at machine rate, no cut available | measured |
| Dense/loop weights | ~1.5 GB | 1.5 | at machine rate | measured |
| Head | 0.25 GB | 0.25 | 32K candidate list saves 0.2 | not built |

The two that matter: **score round-trip** and **per-query selection**. The score
round trip is 0.77 GB = **3.35 ms** at the attention-local 227-230 GB/s, not 5 ms:
5 ms is the same bytes at the token-average 128-139 GB/s. The fused one-pass V
pass is cos-gated, not bit-exact (online softmax); the measured attention delta
is -0.58 ms/visit = **-4.6 ms/token** (2.54 vs 3.12 ms per global visit).

**Update 2026-12-04, measured.** The AM row above is superseded: `docs/attn-matching.md`
is a closed negative (AM 3-8x worse than pq88w at equal union; do not re-run). Cross-pass
KV sharing halves the KV (4.66 -> 2.35 GB) but costs +6.26% PPL against a +3% gate, and
q8/q5 precision recovers <5% of that gap because the later passes read the wrong content
(`docs/kv-precision.md`). The open KV lever is per-query selection at a *larger* union:
pq88w+tail is 4.41% output error at 11.34% union, the KV read is 0.581 GB, and the 5.5%
point's 16K QA (20/30 vs dense 24/30) was never swept. `scripts/sel-qa-sweep.ps1` runs
dense vs `--sel-frac` 0.08/0.11/0.15/0.22 at the fixed seed; the passing frac sets the
new KV row.

## Lever 2 - efficiency: 40% -> 67%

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
2. m=1 sweep -> prevent the fifth occurrence. **Landed:** detector clean: 0,
   dynk/dynv off the prefill GEMM (`4027218`), dense kernel selection 1.28-2.76x
   isolated (`012cacd`). The combined token is unmeasured (see Measurement status).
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

## Where we are, 03:20

| | Value |
|---|---|
| 16K decode, fused | **43 ms p50 / 18.4 tok/s** [M, QA run, 10 x 320 tok, main] |
| 500K decode | **55.5 ms / 18.0 tok/s [P]** from the measured -4.6 ms attention term; no 500K token has completed on main (all attempts die in `build_bank` with a co-tenant) |
| **Prefill (cold 500K)** | **~110–115 min projected**, v2 kernel live by default |
| Bytes/token (500K) | **7.58 GB** = 8.35 - 0.77 score plane |
| Efficiency at 55.5 ms | 7.58 / 0.0555 = 136.6 GB/s = **42.7%** of 320; `tok/s = 320 x 0.427 / 7.58 = 18.0` |

The 16K token is measured; the 500K token is arithmetic on the measured attention
term, labelled [P] on purpose. To make it [M], run the e2e pair on `--no-wht`
`srv30` in a gap where `build_bank` fits; the script is
`wt-merge/scripts/merge-verify.ps1`.

**Quality gate, 03:20.** 16K QA at budget 32 on `q16d1`, the exact checkpoint
that scored 10/10 on the D1 build: **fused 8/10**, two-pass on the same binary
**9/10**, main's pre-merge binary **7/10**, greedy fused **8/10**. The D1 10/10
is not reproducible on current main by any arm; the merged tree does not lower
the gate relative to main (8 vs 7). Treat the 10/10 as a D1-build property, not
a current one, and the QA gate as the top quality item.

**Prefill v2 is landed and default** (`INKLING_ATTN_V2` defaults on; `=0` restores the old
kernel for an A/B). Measured **1.316× at 475K** (45,051 vs 59,269 ms, 2.160 vs 1.642 TFLOP/s,
cos 1.0000000, max_abs 1.70e-6), and 1.39× at 16K. The 475K projection is within 8% of the
measured 151.7 min; the 16K projection was 32% optimistic and is not to be quoted.

**Decode wins landed:** fused attention −4.6 ms (controlled, cos 1.0); dense GEMV kernels
1.43–2.76× isolated (projected −3.1 ms, e2e confirm pending); barriers 2,104 → 1,875; the
m=1 class eliminated with a live detector.

## Methods tested and rejected on our data

Six, every one of them good on a proxy and worse in the engine:

| method | proxy said | engine said |
|---|---|---|
| 2-bit KV | 4× fewer bytes | 23.6% output error |
| 3-bit KV | KVQuant +0.07 PPL | 12.2% end-to-end |
| KIVI per-channel | published win | worse than our per-block axis |
| Quest page selection | 2.2× attention | 12.6% vs our 4.6% |
| Attention Matching | 5% cache, 93.7% retention | 14–17% at a 16% union |
| **WHT rotation** | **−33% storage error** | **6/10 vs 9/10 QA** |

The last one produced the project's sharpest lesson: WHT improved **every** reconstruction
metric (mean 4.23% vs 5.26%, p99 14.50 vs 18.57, 24/24 heads) and lost 3 QA points, because it
**flattened attention more** — entropy up, maxp down, and the **top1−top2 margin losing 3.2%**
of the reference against direct's 1.7%. The model hedges: "the novel does not state an exact
age" instead of "He was twenty."

> **The instrument we were missing is retrieval rank / decision margin, not output MSE.**

## Gates (all mandatory)

1. **Decision margin.** Report entropy, top-10 mass, maxprob and **top1−top2 relative to
   dense** for any KV change. Reject >2% margin loss regardless of mean error. Deterministic,
   so it pre-screens without the 10-question QA.
2. **QA at fixed seed ≥9/10** on `fixtures/qa-gt16k.json` budget 32. The 10/10 was unfixed-seed
   luck; 9/10 is the reference.
3. **cos ≥ 0.99999** or exactly stated max_abs for any kernel change.
4. Fixed seed for every sampled A/B — the first fused A/B reported +19% when the controlled
   term was +8% because the arms diverged in routing.
5. One GPU job. Kill `llama-server` on sight. Never kill a co-tenant's measurement without
   recording the handover.

## Remaining queue

| Item | Expected | Status |
|---|---|---|
| **Sparse KV in the engine** | attention 20.3 -> <=8 ms | read 6.4 ms measured, scan 4.4 ms not yet correct, ~11.1 ms |
| Barriers 1,875 → 800 | ~4 ms | in progress |
| Expert pin on sampled trace | ~3.5 ms | validated, queued |
| Dense GEMV e2e confirm | −3.1 ms | pending |
| 32K head candidate list | 0.2 GB | not started |

## Where we are, 07:35 — the binding term moved off KV

| | dense | `--sel-gpu` |
|---|---:|---:|
| p50 @500K | 99 ms | **84 ms** |
| bytes/token | 8.35 GB | **4.07 GB** |
| achieved rate | 84 GB/s (26%) | **48 GB/s (15%)** |
| attention, 8 visits | 45.2 ms | **26.7 ms** |
| tok/s | 9.69 | 11.32 |

**50 tok/s = 20 ms = 4.07 GB at 204 GB/s (64% of peak).** Current rate is 48 GB/s.

Token decomposition at 84 ms: **attention 26.7 · weights 39.6 · other 17.7.**

> **The weight path is now the largest term and has been since attention fell below 27 ms.** KV is no longer the binding constraint; further KV work buys single-digit milliseconds.

### Why the weight path is stuck at ~135 GB/s cold
Measured with three probes (`docs/weight-path.md` §4.3):
- removing the dependent grid gather: **no change cold**
- removing the shared-x reads: **no change cold**
- both removed: 403 GB/s **hot**, still ~135 cold
- **coalesced staging is 103.6 GB/s cold — 23% SLOWER**, so sector amplification from 68-byte blocks is **dead**

Cold, every variant converges to ~135 GB/s while hot they differ 3×. That is **memory-level parallelism**, not ALU, not layout amplification. FFN 7.51 ms = 126 GB/s is already **93% of this layout's cold ceiling**; the 6.5 ms gate needs 145, which is 7% above it.

### The night's ledger — what survived contact with the token
| change | measured | status |
|---|---|---|
| Prefill v2 (q4d1) | **1.316× at 475K, cos 1.0, better accuracy check** | landed, default |
| Host store out of VRAM | **+3.73 GB freed** (was allocating DEVICE_LOCAL) | landed |
| Expert pin, sampled trace | **+1.75 ms, 8/8 answers identical** | landed |
| FFN 28-row shape | **+8.3% at 16K, output-identical** | landed |
| Barrier elision | 1,875 → 1,419, bit-exact per cut | landed |
| Tau correctness | **matches llama.cpp at 9,216** | verified |
| Sparse KV wiring | **−15 ms but 21.85% error, QA 7/10** | behind `--sel-gpu`, off |
| Dense/dynk/j=3 fast paths | 25/30 vs 24/30, **Fisher p = 1.0** | old kept by pre-set rule |

### Rules this night forced
1. **Cold measurements only for decisions.** Hot numbers produced two wrong conclusions (the LUT, the sector theory).
2. **A kernel A/B must run at the shape the token uses (m=1) and pass QA, not just cos.** Three substitutions passed `cos 1.000000000` and moved QA points.
3. **A ten-question gate cannot resolve two points.** Three "decisive" QA results were noise at n=30 (p = 1.0). Use 3 seeds minimum, and state the rule before seeing the numbers.
4. **Isolated wins do not compose.** Fused attention reported +19% e2e; the controlled term was +8%; at 26-tail banks it was nothing.
5. **Never trust a commit that a worktree branch holds.** 19 commits sat unmerged for hours and every "after" measurement ran a stale binary.
6. **Prefer the same binary, same bank, same seed, twice.** The 500K p50 has read 77, 84, 87, 99, 104, 108, 116 across configs tonight; no single figure is a result until it repeats.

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

## Measurement status - combined A/B blocked (2026-11-30 03:02)

The combined build is `scoreplane-merge` 7fc2d8c (dense swap + fused attention
+ barrier merges); the before arm is 4027218 (old dense, two-pass, 2104
barriers). `scripts/combined-ab.ps1` runs three alternating 64-token greedy
pairs plus `--bench-visits` / `--count-commands` and writes
`results/raw/combined-ab/`.

It was attempted from 02:00 to 03:02. The card never had a clean window. The
process list at 03:02 (and repeating every ~3 min through the hour):

  serve-500k   pid 6744   74 s CPU   4.0 GB WS   started 03:00:54
  (earlier: 11688, 18972, 14704, 8856, 16700 ... same loop)
  attn-refine, attn-sparse, prefill-chain, wht-serve in the same window.

Every 500K attempt died in `build_bank` with the co-tenant holding the device
budget:

  allocate 126 MiB on type 0 (in use 12.28 GB) failed
  allocate  45 MiB on type 0 (in use 13.05 GB) failed
  allocate 512 B   on type 0 (in use  7.95 GB) failed

The graph needs ~13 GB across both heaps; one co-tenant serve is enough to kill
it. This is a block, not a result: no combined token is claimed. The last
measured full token remains **60.1 ms / 13.9 tok/s / 43.4%**.

**Largest remaining term:** attention. 24.76 ms in the last full phase table;
the fused kernel measures -4.6 ms of that (2.54 vs 3.12 ms/visit), leaving
20.3 ms in the combined graph. The next move is Attention Matching
(KV 5.12 -> 2.4 GB at 5% union), not another dense kernel.

Do not run the 500K A/B while a serve/prefill/attn process is live. The next
quiet window should run `scripts/combined-ab.ps1` unchanged; it reports
p50/mean/tok_s/cold MB/token and the two command counts.

## Where we are, 10:00 - 67 ms / 14.45 tok/s measured, attention is 66% again

The bank plan is now the default and it is deterministic: `BANK_BUDGET =
5 GiB - 256 MiB`, `TAIL_SLOTS_DEFAULT = 26` -> pin 3.56 GB + tail 1.54 GB +
4.00 GB host store. Two cold runs, same binary and seed:

| | Value |
|---|---|
| 500K decode | **67-68 ms p50 / 14.29-14.45 tok/s** [M, 2 runs] |
| bytes/token | 8.35 GB -> 124.6 GB/s effective = **39%** of 320 |
| attention | **~24.5 ms, 37%** of the token (5.97 GB at 228-247 GB/s) |
| dense + head | 11.94 + 2.02 = 13.96 ms |
| FFN experts | ~10.4 ms for **860 MB/token** = 82 GB/s in-graph (bytes, not latency) |
| FFN control | ~12.0 ms ablation upper bound (the e2e fast-path delta for control+dense+dyn is 8.6) |
| barriers | 1,915 x 3.7 us ~= 7.1 ms |
| copies + norms | ~0.2-0.5 + 0.7 ms (the 4.03 ms "copies" row was routing divergence) |
| quality | logits hashes and all 64 answer tokens identical to the pre-bank reference |

The corrected term table with the ablation evidence is in "Where we are,
10:35" below; this row set replaces the earlier "attention 45.2 / residual 13"
version.

**Correction 10:35.** The 45.2 ms attention row was a contended-run artifact
(5.65 ms/visit against a clean 3.12); three in-graph measurements agree at
24.8-26.9 ms. See `docs/attn-bytes-audit.md`. Attention is still the largest
single term, but it is not two-thirds of the token.

This supersedes the 84 ms / 11.32 row: that was a **1.6 GB** bank held by an
`INKLING_BANK_MB` override, not this plan. The 3.73 GB freed by `e6f45d3` is
what made the default 5.10 GB plan fit.

The target arithmetic has changed shape. Non-attention is ~42 ms, so **50
tok/s (20 ms) requires the non-attention block to halve**, not attention alone.
The measured sparse KV term is 11.1 ms; landing it at 11.34% union gives ~53 ms
/ 18.9 tok/s [P]. Fused attention gives ~58 ms / 17.2 tok/s [P] from a measured
10 ms delta. The next terms after that are the ~13 ms residual, barriers
(7.1 ms) and dense (11.94 ms, already at the 140 GB/s plateau).

Queue, revised:

1. **Fused attention is 10 ms, gated on QA, not on speed.**
   `results/raw/combined-ab/` has identical-build pairs: two-pass 2,912
   dispatch / 1,891 barrier / **87 ms**, fused 2,896 / 1,875 / **77 ms**. The
   code comment at `serve-500k.rs:4758-4762` has the arms swapped; fused is
   the faster arm. Gate: 3-seed 16K QA >=9/10 and not below two-pass on any
   seed, then one 500K token A/B. Do not land on the single-seed 8/10.
2. **Sparse KV quality: CLOSED on the 3-seed QA.** Dense 24/30,
   `--sel-gpu` **20/30** (rule: <=25/30 off); k02 and k10 fail in all three
   selector seeds. Strict holdout: answer-regime 5.449% mean (3.16x better than
   Sigma_k), doc 7.609% (the old 4.13 was self-fit). No alpha reaches 4.5; the
   best mixture is 5.884 at alpha 0.1; per-visit choice reaches 5.275, still
   over. The doc regime has only 381 calibration rows against a 128x128 metric,
   which is not estimable - a future doc selector needs >=10k sampled tokens
   before it can be judged. The decode path only needs the answer branch, and
   that branch's QA is now measured and off. Union cap for any future retry:
   <=30% (at 50% density the sparse read is 105 GB/s and loses to dense).
3. **Barriers: the control path is 528 of 1,915, not 336.** The 336 was the
   saving of the full cut. Per-j scratch removes the cross-j WAR only:
   **-240 barriers = 0.89 ms**, bit-exact, design in `docs/bar-cut.md`. The
   remaining 96 needs the fused j=3 control kernel (QA-blocked). The gated SWA
   cut stays behind `INKLING_ATTN_GATE=1` until the e2e logits gate passes (it
   did not: 0/47 hashes, divergence at step 0).
4. **Head candidate list** 0.25 -> 0.2 GB (32K candidates, exact for greedy),
   ~1.4 ms.
5. **m=1 alarm: CLOSED.** `docs/m1-audit.md` proves the 104 is
   `24 ffn-controls x 4 GEMMs + 8 dynk/dynv`, a throughput class, not a
   correctness bug: the m=1 GEMM is the numerically reference path and scores
   10/10, while the 0-dispatch fast path scores 9/10 for 8.6 ms. The current
   default keeps the QA-exact path. The only real defect is detector
   attribution (a 16K A/B can consume the once-per-process flag); fix is P2 in
   that doc, not a kernel change.

## Where we are, 10:35 - the measured ladder, and what 50 actually needs

The phase table (`--bench-visits`, full 5.10 GB bank) closes the token. Scaled
from the 82 ms bench token to the 67 ms decode token:

| term | ms | lever | state |
|---|---:|---|---|
| attention | ~24.5 | sparse KV / fused | sparse error 3.8-7.3%, fused 10 ms but QA 8/10 |
| FFN control | ~12.0 | **P3 seq GEMV** | **312/312 bit-exact**, Gate 2/3 queued |
| FFN experts | ~10.4 | m=1 parallelism / fusion | open |
| dense / loop | ~11.9 | at the 140 GB/s plateau | no byte cut allowed |
| copies | ~3.3 | 28 dispatches cost 4 ms | open |
| head | ~2.0 | 32K candidate list | not built |
| norms | ~0.7 | - | - |

Two levers are quality-neutral or nearly so and are queued:

- **P3: REJECTED in both forms.** 1-row is bit-exact 312/312, QA 10/10 and
  71 ms; 4-row + vec4 loads is 312/312 and **72 ms**; both transcripts are
  identical to the default. The 121 us/dispatch stream limit is not moved by
  wider loads; the GEMM's 64-lane waste is cheaper than any bit-exact chain
  on this card. The 7.6 ms projection is withdrawn permanently.
- **Fused attention**: identical-build pairs read 87 vs 77 ms; **10 ms saved**
  if the QA clears (single seed 8/10 vs 9/10).

Corrected 11:50: the sustained state is 78, not 67. The near-term ladder is
**78 - 7 (fused, pending QA) - 0.93 (SWA) = 70.1 ms / 14.3 tok/s [P]**. Sparse
KV would add ~8-13 ms but is quality-blocked (selector floor 5.5% at 12%
union). **That is the ladder with today's representation in its sustained
state: ~14.3 tok/s.** The cool-state 67 / 14.45 remains the best observed.

50 tok/s needs 20 ms, so the attention and FFN levers alone cannot get there:
even zero attention leaves ~42 ms of weights/FFN/copies. The next
representation must attack the weight path itself, and the candidates are:

1. **FFN experts are bytes, not latency.** 48 visits (not 24) x 8 experts x
   2.24 MB = **860 MB/token**; the phase table's 10.4 ms is **82 GB/s**
   in-graph (hot 155-178). The "11 GB/s" was 120 MB of cold PCIe traffic
   divided into the same 10.4 ms. A persistent expert GEMV (`m1seq` branch,
   `7a66df4`) is bit-exact but removes only 2 of 3.1 wave drains and 4.5 MB of
   x staging: **0.3-0.7 ms/token**, not 10. No two-layer overlap exists (strict
   dependency). The only lever that changes 860 MB is reading one expert for
   two tokens - speculative decode - and prompt lookup failed acceptance at
   1.06x, so this term is fixed for this model.
2. **CISA chunk-index** (`docs/lit-kv-2026.md`): training-free, 512K evidence
   on a 7-global/35-SWA topology; CPU pre-screen at 12.5% union, <=4.0% error,
   margin <=2%. It improves selection quality, so it is the way to make sparse
   KV pass QA at a small union.
3. **Head candidate list: REJECTED on the exactness bound** [A]. Cauchy-Schwarz
   over 200,058 rows cannot exclude any row before computing it, and a
   sketch-based set is not exact; 1.4 ms is not available. Copies are not a term:
   `docs/copy-path.md` shows the 28 `copy_ranges` dispatches move 2.10 MB
   device-local (0.52 GB/s, 400x below the card) and the 4.03 ms ablation delta
   is router/expert divergence. Real copy cost is 0.16-0.5 ms; the largest
   single copy win is the conditional 800 KB logits download (0.064 ms,
   bit-exact, greedy does not need it).

## Where we are, 11:30 - three rejections and the weight-byte bound

| lever | measured | verdict |
|---|---|---|
| default 500K | **78 ms / 12.8 sustained**; 67-68 / 14.45 cool-state | 4 paired runs; 78 text byte-identical to 67; machine state, not code |
| P3 seq GEMV | 71 (1-row), **72 (vec4)** vs 67 | bit-exact 312/312, QA 10/10, identical text, **slower - rejected** |
| fused attention | 71 vs 78 (-7 ms), order-independent | **rejected: 16K QA 7/10 vs 10/10** (k02,k07,k10); the 500K greedy divergence at word 9 was the symptom |
| sparse KV | pq88w 5.5% at 12% union | quality-blocked; oracle chunk 7.7, CISA 12.4, Razor no-go |
| fast kernels | 8.6 ms | 9/10 vs 10/10 at the standard seed; rule keeps off |
| SWA ring | **79 vs 79 ms** | bit-exact 64/64 steps, QA 10/10, **no measurable time win**; branch `swa-ring`, not merged |
| bytes/token | **8.35 GB** | 124.6 GB/s = 39% of 320 |

**The 50 tok/s arithmetic with this model.** The weight bytes alone are
**2.811 GB/token**, and the Dec 3 tensor census (`docs/ptq-2026.md`) shows they
are *not* uniformly 2-bit:

| term | bpw | GB/token | share |
|---|---:|---:|---:|
| attention | **7.26** | 1.244 | 44.3% |
| loop control | **32.00 (F32)** | 0.341 | 12.1% |
| dense FFN | **32.00 (F32)** | 0.059 | 2.1% |
| experts | 2.37 | 0.920 | 32.7% |
| head | 4.25 | 0.246 | 8.8% |
| **weights** | 2.60 | **2.811** | |

Deleting the experts entirely gives 1.891 GB, so the 1.9 GB target is exactly
"experts cost nothing" - the cut has to come from the attention/control/dense
term, where the bits actually are. Routes from the Q8_0 source + imatrix
(already on disk): B = attention IQ3_S + head IQ3_XXS + F16 control -> 1.887
GB; C = attention IQ3_XXS + F16 control -> 1.890 GB; the free step
(loop+dense F32->F16) alone is 2.811 -> 2.610 GB with no calibration.

At the measured 140-142 GB/s plateau 2.811 GB is **20.1 ms = 49.8 tok/s with
zero KV, zero barriers and zero overhead**. Every real token adds the KV
(4.66 GB at 500K), so the m=1 ceiling is **~21-25 tok/s**; the PTQ routes cut
that to ~17-20 ms of weights and the verify amortizes the KV. The mechanisms
are:

1. **Further quantization - reopened Dec 3** ("do whatever it takes"), subject
   to QA 10/10. The bytes are in attention 7.26 bpw (1.244 GB, 44%) and F32
   control (0.341 GB); routes B/C from the Q8_0 source + imatrix reach
   1.887-1.890 GB/token, and F32->F16 control alone is a free 0.201 GB. The
   engine needs IQ3 (or a supported 4-bit) attention GEMV and an F16 control
   GEMV; the PPL gate is running.
2. **A model with fewer active weight bytes** - surveyed (`docs/model-candidates-2026.md`):
   Qwen3.8-27B (27.8B dense, 48 GDN + 16 full attn) is the only 500K-capable
   GGUF that ties Inkling (20.1) but reads **~1.3 tok/s** with 8.2 GB paged KV;
   Qwen3.6-35B-A3B (35B/3.5B, 30 GDN + 10 full) is ~15 tok/s but **-1.9
   quality**. The 2.4T-A95B / V4-Pro giants need H200s. No swap wins at equal
   quality. The hybrid's 500K fit is architectural (only 10-16 full-attention
   layers; the GDN layers keep a constant state) and cannot be trained here;
   the verify pass is our exact equivalent.
3. **Speculative batching** - one weight read for m tokens. Prompt-lookup
   failed at 1.06x, but a **trained draft for this exact model now exists**:
   Inco AI's DFlash 2 head (`incoai/Inkling-2-Mini-DFlash2`), reported at
   2.59x stock / 1.90x plain decoding on mlx-dspark. Porting it into our m=4
   verify pass (implemented, `spec-verify` `d945c69`) is the active track.
4. **A trained linear/hybrid attention model** - not trainable on this box.

Speculative batching was projected at 1.39x (73 ms pass [P], 1.46 tokens/pass).
The **implementation measured 442.8 ms/pass - 6.7x a plain token - and 206
argmax mismatches vs m=1**. The 73 ms was the design with a shared expert
union that is not implemented; the rows4 path reads 4x the expert bytes (2.07
GB) and launches 384 GEMVs. **The 20 tok/s projection is withdrawn.** The path
requires, in order: (1) exactness (the split-K four-query attention or the
history repair, not the rows4 GEMVs), (2) the expert-union kernel, (3)
attention efficiency at m=4. The DFlash 2 drafter (2.59x on mlx) only matters
after (1) and (2); it cannot fix an incorrect or 6.7x pass.

This is not a kernel wall: it is the arithmetic of 2.81 GB of weights at the
card's measured dependent-read rate. The engine work that remains is real but
bounded: barriers 7.1 ms, the 4-row seq GEMV, the SWA ring, and the head list
are together worth ~5-8 ms (67 -> ~59-62 ms, 16-17 tok/s).

## 50 tok/s: the verify-amortization arithmetic (Dec 3, constraint change)

The operator has reopened **precision** ("do whatever it takes"), subject to
the same QA 10/10. But precision alone cannot reach 50: at 500K the **KV is
4.66 GB/token, larger than the 2.81 GB of weights**. The exact way to amortize
the KV is a k=4 verify pass, which reads KV and weights once for four tokens:

| term | m=1 | k=4 per token |
|---|---:|---:|
| KV q4 at 500K | 4.66 GB | **1.17 GB** |
| weights | 2.81 GB | **0.70 GB** |
| compute/overhead | - | 4-row GEMMs, one pass |

At 140 GB/s that is ~1.9 GB/token = **13.4 ms/token** before overhead. With a
drafter at 2.59 tokens/pass (DFlash 2's vendor number), **20 ms/token requires
a pass <=52 ms**. The critical path is now:

1. **Exact m=4 pass** - the implementation has 206 argmax mismatches vs m=1
   (B diagnosing: split-K four-query attention or history repair).
2. **Pass <=52 ms** - today 442.8 ms (6.7x). The shared expert-union kernel
   (A, in flight) removes 1.37 GB of redundant expert reads and 288 of 384
   GEMV launches; then attention efficiency at m=4.
3. **DFlash 2 head** - the trained drafter exists (2.59x vendor); porting it
   into our engine's post-last-layer path is the acceptance source. The stub
   has A=0 and cannot validate e2e.

Quantization is now a **secondary** lever: any PTQ that cuts the 2.81 GB
helps, but the KV amortization is what makes 20 ms arithmetically possible.

### The drafter: DFlash 2 port (`docs/inkling-speedups-2026.md`)

494.98M params, BF16 990 MB (Q4_K_M ~300 MB), Apache-2.0 weights / MIT code.
Mechanism: capture the target hidden at loop visits **5, 23, 41, 48**,
concatenate 9216 -> `fc` 2304 -> 5 Qwen3 layers (74.05M each, 2-tap group conv,
SWA-2048 ring 42 MB) -> a 103.5M selector (two 201024x256 codebooks), block 8,
softcap 30. It borrows the target embedding and head; the embedding input is
`[anchor, mask x 7]` with mask id 200056.

Engine additions: four capture taps, `fc`+norm, the 5-layer draft, the selector
walk, prefix accept + ring rollback. No training unless acceptance collapses.
Cost 4-7 ms/pass (~0.45 GB). Projection **3.5-4.0 tokens/pass [P]** from the
published block-8 hazard curves - nothing published at 500K or 2.06 bpw, so the
gate is the number, not the blog.

Gates, in order:
1. duplicate-token k=4 vs m=1, **0 mismatches over 256 positions**;
2. k=4 pass **<=52 ms**;
3. the real Q4_K_M draft against our target on 32 prompts, **tokens/pass
   >=2.59 at k=4**.

At 2.59 tokens/pass and a 52 ms pass + 6 ms draft that is 44.6 tok/s; at 3.5 it
is 60.3. 50 sits inside that band.

### The 52 ms composition (`docs/lowvram-methods-2026.md`)

**CORRECTED Dec 3 by the implementation:** the union removes **~24 ms**
(443 -> ~419), not 370. The pass is **not expert-bound** - the four-row dense,
attention, control and the 3,544 dispatches scale with the rows, and the
measured pass is 6.7x a plain token, not 1.1x. The 73 ms design assumed the
bytes were the only cost. The `--spec-breakdown` ladder names the bulk; until
it does, no 52 ms composition is claimed.

The earlier (now withdrawn) composition was: union ~370 + control -8.6 +
barriers/head/gather -7.4 + attention floor -5 = 52 ms -> 49.8 tok/s [P] at
2.59 tokens/pass. Only the control/barrier/head cuts remain plausible; the
union's real contribution is 24 ms, and the remaining ~419 ms is the open
problem.
The negations are explicit: KV offload (4.66 GB over PCIe = 370 ms), layer
streaming (2.81 GB over PCIe = 223 ms), CPU expert compute (160 ms on the
i7-8700), PowerInfer (SiLU MoE penalty) all lose on this box. There is no
1.5-1.8-bit PTQ from the 2.06-bit GGUF without BF16 originals or QAT; routes
B/C use the Q8_0 source, which is why they remain valid pending PPL.

### The sparse quality gate is context-dependent

At 16K the forced recent window is 1,028 keys and an 11.34% union is only
1,802 keys, so the selector chooses ~774 keys. That is not the regime the
method was designed for, and the 16K failures (`k01,k02,k07` at 7/10) do not
predict 500K. The product decision therefore uses the 20-question War and Peace
fixture at the real 500K context: `fixtures/qa-500k-serve.tsv` (generated by
`scripts/mk-qa-500k-serve.py`) and `scripts/qa-500k-ab.ps1`. Rule stated in
the script before any number: dense must score >=18/20; sel keeps the flag at
>=18/20 and within 2 of dense; if within 2 but below 18, three seeds and
>=54/60; anything else keeps `--sel-gpu` off. The 16K gate remains the
regression gate for non-sparse changes.

## Overnight corrections, Dec 3-4 (measured; supersedes the rows named)

| item | old row | measured now | consequence |
|---|---|---|---|
| sparse 22% @500K | "sel 84 ms vs dense 99, -15 ms" (07:35) | **82 ms / 11.8 tok/s vs clean dense 57 ms** | the 07:35 dense arm was contended; the selector adds ~25 ms. 16K QA is 9/10 (k10 only), so the arm is quality-green but speed-negative until the read kernel closes the 25 ms. |
| verify exactness | 206 mismatches, rows4 suspect | **97** (pre-Tp4 206), first divergence **SWA kernel reassociation at visit 0 layer 0**, inputs bit-identical | patch B: unify m=1 SWA to `attn_window`; exact by construction, **-120 dispatches/token**. Patch A (+120) is the wrong direction. |
| exact pass time | "+9-12 ms exactness premium" | exact global two-pass is **143.5 ms faster**; pass **299.3 ms at 84.1 us/dispatch** | 52 ms needs 14.6 us/dispatch; the pass is dispatch-bound, not exactness-bound. |
| PTQ B/C | 1.887 / 1.890 GB, PPL pending | **1.921 / 1.919 GB; PPL +3.39% / +5.30% vs +3%** | both fail; B does not load (0/120 attention matmuls). F16 control (0.170 GB, +0.05%) is the free step; **An+top-6 1.886 GB +2.87%** is the only sub-1.9 arm inside the gate. |
| v3 container | 49.8 B, 7.0435 joint | **40.4 MB / 24 slots, 819 keys/head, 48 B; joint 7.0435/21.370/45.578 vs q4 8.1395; engine finite** | quality-green at the V level; 3-seed 16K QA queued. At the 5% union it saves only ~0.23 GB at 500K, so it is not the 50 lever. |

The 50 equation is unchanged: `tok/s = 320 * eff / bytes`; at 57 ms the token is 8.70 GB
(152.6 GB/s, 47.7%), largest terms KV 5.12 GB and weights 2.811 GB. The two live 50 paths are
(1) the k=4 verify pass, now exactness-diagnosed and awaiting the unify patch + expert-union /
multi-row GEMV, and (2) the cold weight path (135 GB/s ceiling, MLP probe in flight).
Sparse KV is quality-green at 22% but **speed-negative in the current engine** (82 ms), so it is
not a 50 lever until the read kernel is fixed.

## Where we are, wake 4 (Dec 4) - the measured ladder and the open gates

| | value | state |
|---|---|---|
| 500K token | **56-57 ms / 17.0 tok/s at 8.70 GB = 47.7%** | measured, unchanged |
| KV cell | **97.26 B/key, 5.501 / 12.46 / 20.36 / 27.34** vs the 8.139/21.37/42.99 gate | measured (dump), CPU pack bit-exact, engine patch compiling |
| KV bytes | 5.12 -> **3.46 GB (-1.66)** at 500K; 10.9 ms at 153 GB/s | [P] until the 16K QA + 500K token |
| weights | probe's 250 GB/s was the 80 B padded layout; L68/L80 real bench built | bench queued; 135 is not the bank ceiling until L68 runs |
| verify pass | merged to main (c3b4218, build 21.4 s O2); G1-G4 queued | source landed, no binary/gate yet |
| quality | 500K dense **4/10** on the four-day-old srv30; qk_clip and bias **closed** | open: checkpoint state (srv31) and q4 KV (5.26%/visit) |
| precision | B/C fail PPL (+3.39/+5.30); F16 control committed (0.170 GB, +0.05%) | opt-in, A/B queued |
| card | srv31 prefill chunk 26/31 | 20Q QA -> bench -> merged build -> G1-G4 |

The 50 equation at this state: 20 ms = **3.8 GB at 60%**, or the verify route 1.9 GB/token at
250 GB/s = **7.6 ms of bytes** plus the m=4 dispatch cost. The KV cell removes the dense KV wall
(5.12 -> 3.46); the verify pass's 3,560 dispatches at 84.1 us (52 ms needs 14.6) is now the
largest open term on the 50 path, with the expert union (1.37 GB and 288 GEMVs removed) and the
R4 shared-weight GEMV as the two mechanisms. Quality stays the product gate: the fresh 20Q at
500K decides whether any of this ships.

### Wake 4 addendum - V40 pack measured (M)
The dense V 40 B `33233222` pack is bit-exact from the bytes: V-only **3.2515%**, joint with K q4
**6.1532 / 12.999 / 20.3437 / 41.7514**, **40.0031 B** (40.000 codes + 0.0951 table). The patch
(`results/raw/v40/v40.patch`, 6 files) passes `git apply --check`, its shaders compile and both
bins type-check, but is **not applied**. Missing: the per-slot `kv48-<tag>-sNN.v40` fit from the
f32 capture (only layer 5 has a query dump today). Combined with K9: **97.197 B -> 3.11 GB engine
stride (-2.01)** or 3.46 GB at the 144 B convention. The 16K QA + 500K token remain the gates.

### Wake 4 addendum - K9 build and the append blocker (M)
The K9 worktree builds (serve + k9-convert, 0 errors O2), the converter packs the four global 16K
slots at **97.10 B/key** (K 57.10 + V 40.00; CPU verify Keff mean 0.11), and the 16K checkpoint
`qa-q16d1-k9` exists. The K9 **append** path is not implemented: answer tokens still append q4 rows
the K9 attention ignores, so the 16K QA is invalid until it lands. `--fast1` selects the K9 pipe
(attn_mode 1 only; default mode 2 and SWA stay q4). This is the last step before the first applied
KV QA.

### Wake 5 - quality is the product blocker (M)
500K retrieval fails: srv31 (v2) 10Q 0/10, 20Q 1/20, coherent but non-retrieving; srv30 (old) 10Q
4/10, 20Q 4/20. 16K is 10/10 and the v2 16K K is byte-identical to q16d1, so the failure is at long
context: q4 KV (5.26%/visit), the v2 prefill at >16K, or the model's retrieval range. A 128K
prefill + the 16K fixture is the discriminator. The R4 bench failed its validity gate, so the
probe's 250 GB/s is inadmissible and the bank R4 is unmeasured. union2 (2,504 dispatches, 2.288
GB/pass) and K9 append (verified, 97.10 B, 16K QA staged) are built; their GPU gates are queued.

### Wake 5 addendum - the context curve (M)
128K v2 prefill + the 16K fixture: **8/10** with name corruption. Curve: 16K 10/10, 128K 8/10,
500K 0/10. The old prefill at 128K (srv128o) is running to separate the v2 prefill from the
context/q4 KV. Gate stays >=9/10.

### CORRECTION - the first 500K/128K QA measured padding (M)
`srv31`/`srv128` are chunk-0 images (16,384 valid of 499,995 / 131,072; the rest zeros); the 0/10,
1/20, 8/10 are void. The complete `c30` (500K v2, 499,995) and `c7` (128K old, 131,072) exist and
are being scored. The v2 c30 vs old srv30: s00/s05 byte-identical, s11/17/23 cos 0.9964/0.9918/
0.9599; the same divergence at 16K where the gate is green, so it is layer-6+ propagation, not a
long-context bug. q4 does not grow with N (5.34% at 500K vs 5.26% at 16K); the 500K softmax is
flat (top-1 3.5%, ~130 effective keys). The direct bug is the tag/header contract.

### Wake 5 - the real curve is 10/9/6 (M)
Complete 128K c7 **9/10**, complete 500K c30 **6/10** (10Q); the earlier 0/10, 1/20, 8/10 were
chunk-0 images (void). The 500K is a 3-point gap; the v2 c30 beats the old srv30 4/20. q4 does not
grow with N (5.34% vs 5.26%); the 500K softmax is flat (top-1 3.5%, ~130 effective keys). The 16K
q16d1 checkpoint is missing s41 (loader os error 3); a fresh q16d2 + K9 converter + both QAs is
running.

### Wake 5 - the v2 prefill 16K regression (M)
q16d2 (v2) 16K **5/10** vs q16d1 (old) **10/10**; the v2 prefill is a quality regression at 16K and
must not be the default. The 500K v2 c30 6/10 beats the old srv30 4/20, so the error is not
uniformly worse. K9's converter is bit-exact but its out dir lacks the q4 slots; the QA needs the
`-k9` copies. Next: the v2-off q16d3 16K -> 10/10, then the K9 over it.

### Wake 6 - v2-off 16K 10/10; K9 engine 1/10 (M)
The old prefill (q16d3, INKLING_ATTN_V2=0) restores the 16K gate to **10/10**; the v2 is the
regression. The K9 over the clean prefill scores **1/10** in the engine despite the bit-exact
converter and the 5.501 dump-gate; the read/attention or --fast1 path is broken. The v2's 500K c30
6/10 still beats the old 4/20; the 500K checkpoint stays v2, the default prefill reverts. Next: K9
engine debug + the v2 16K bug + the V40.
### Wake 6 addendum - v2 prefill default is now OFF (M)
`rust-engine/src/bin/prefill-chain.rs`: `attn_v2` now defaults to false; `INKLING_ATTN_V2=1` enables
the v2 (the 500K `c30` checkpoint was built with it). The old kernel restores the 16K QA 10/10. The
v2's 500K advantage (c30 6/10 vs srv30 4/20) is kept by the existing checkpoint; future 500K
prefills must pass `INKLING_ATTN_V2=1` explicitly until the v2 16K bug is fixed.

### Wake 6 - the missing cell closes the v2 question (M)
Old srv30 at 500K with the 16K fixture: **6/10**, equal to the v2 c30's 6/10. The v2 has no 500K
advantage (the 4/20 was the 20Q fixture) and regresses 16K to 5/10. **The old prefill is the
product.** The v2's only value is the 1.34x prefill speed via the q4d0s, gated on the s41 fix + the
16K QA. The 500K gap: 6/10 (16K fixture) / 4/20 (20Q) vs 9/10 and 18/20; the K9/V40 are the levers.

### Wake 7 - V40 measured: tie at 16K, slower, 500K pending (M)
V40 vs q4 under --fused: 22/30 vs 22/30 (4-seed 28/40 vs 30/40); +5-7 ms/token (append ~5 ms); the
1.278 GB cut is cancelled at 16K. The 500K needs a fresh --v3 f32 capture (~110 min); the post-hoc
q4 route is rejected (10.21 vs 8.14). The append cut is the prerequisite; the 500K QA (q4 6/10) is
the deciding gate. The K9 remains the K-side lever; its calibration is the open item.

### Wake 7 - R4 is dead on the real bank; x-staging is the weight lever (M)
The verified-cold real bank: R1 90.8, R2 46.5, R4 23.6 GB/s; row-GB/s flat 93-94 (no amortization);
diffbits 0. The earlier 250 GB/s was a non-evicting read flush. The padded bank is not the win. The
kernel is x-address-bound (x-collapse 172.1 vs 21.9); the shipped shared-x 190.2. The union's value
is the dispatch/bytes, not the weight sharing. Next weight lever: stage x in shared, expect R1 ~190.

### Wake 7 - K9 calibration validates K, isolates V (M)
K-only layer-5: q4 64.700 vs K9C2 63.500 (the K map 1.2 better). Joint: q4 32.722 vs K9C2 40.549
(7.83 worse) -> the V decoder/weight interaction. The 5.501 probe cell is not reached on the
q4-derived cell. The absolute gate needs mode-2; the next is the V decoder (probe `--stage dec`)
and the mode-2 K9.

### Wake 8 - the 16K gate is not reproducible (M)
The old q16d3 is 6/10 on every current binary (v2fix/main/target-merged/K9 16:52), 8/10 with the
effort path; the historical 10/10 was the gone 13:17 K9 binary. q16d5 (q4d0s) is 20/30 -> the old
prefill stays. The 475K speed gate (46.6 s, 8.2e-8, 1.26-1.34x) stands but cannot ship on an
unstable gate. The 500K same-questions is a tie (old 6/10, v2 6/10). Next: one fixed reference
binary, re-baseline old vs q4d0s at 3 seeds, then the 500K c31.

### Wake 8 - K9 U32 8/10; mode-2 is the absolute gate (M)
The U32 K9 is 8/10 (+1 vs the same-mode fast1 7/10; +3 vs the old K9 5/10; 1 short of 9/10);
q4 mode-2 is 10/10. The K-only map is better than q4 (63.5 vs 64.7); the joint V/decoder is the
residual. Seeds 2/3 incomplete. Next: K9 in mode 2 for the absolute gate; the V decoder for 5.501.

### Wake 9 - K9 mode-2 7/10; q4 remains the quality reference (M)
mode-2 K9 7/10 vs fast1 K9 8/10 vs q4 mode-2 10/10. The K9 K map is better in isolation but the
score-plane/qproj integration costs more; the residual is the K9 K score plane (the V is exact q4).
The 500K K9 is not run; the K9 97 B is a byte cut, not a quality cut. The q4 mode-2 (10/10 at 16K,
6/10 at 500K) remains the reference; the V/decoder and the flat 500K softmax are the levers.

### Wake 10 - the 50 bill of materials, and the honest ceiling (2026-12-03 21:50)

Measured today, all with raw logs:

- **m=1 token 17.0 tok/s** (56-57 ms, 8.70 GB/token, 47.7% of the achilles). Unchanged.
- **Drafter acceptance 2.5435 tokens/pass** (native MTP, 552 positions/10Q; k=4; 0.046 short of
  the 2.59 gate; CPU 776 ms, GPU projection ~0.95 ms [P]). Carried by two loop-heavy answers
  (3.09/3.63); the other eight are 1.80-1.95. Coding-shaped acceptance is ~2.0, not 2.54.
- **Exactness 76 -> 3 mismatches.** Missing barrier before the conv (rows 1-3), then the real
  defect: SpecHist::new pushed layer sites on every pass, so pass-1/2 captures overwrote the
  pass-0 rows and the m=1 reference left hist_* at the pass-2 state - the comparison was
  asymmetric. Patch (worktree 52360d4): capture only at pass 0 + forced per-(pass,layer) history
  for the spec reference. First divergence now layer 11 post-attention. 0/256 still not green.
- **Pass 221.5 ms p50 = 4 x the m=1 token at 16K too**, where the KV is negligible. So the 4x is
  NOT KV bytes. Two scheduling causes, both in the code comments: (a) the experts run the four
  rows **sequentially** on the same scratch (4 x 0.86 GB instead of the 2.07 GB union), and (b)
  ttn_fast_rows4 advances **one key per loop iteration** through a serial online-softmax chain
  (mm/ll/a0..a3, xp in the dependency path) - latency-bound, not bandwidth-bound.
- **Quality is 6/10 for real.** The harness audit (no truncation, fixtures 30/30 verbatim, 22 of
  24 loss events model-wrong, 2 scorer errors, 0 truncation) confirms it. The 16K 10/10 was a
  gone binary; the shippable baseline on current binaries is 6-8/10. docs/qa-500k-audit.md.
- **V decoder is a quality win at zero bytes:** output-fitted V40 (denseW.1) + q4 K at the same
  112 B gives joint 4.97 vs q4's 6.55 (V-only 3.95 vs 5.75). p99/worst still to be held.
- **Loader fixed** (commit 95f01f9): ctx <= ckpt stride, zero tail, named bail -> 32K/128K serving.

The 50 bill of materials (slot arithmetic at 2.5435 tokens/pass):

| term | now | for 51 ms pass | for <=80 ms |
|---|---:|---:|---:|
| attention | 110.5 | ~10 | ~35 |
| experts (union) | ~76 in residual | ~10 | ~20 |
| dense | <=32 | ~15 (x-staging) | ~20 |
| control | 12 | 12 | 12 |

At 500K the KV read alone is 34.8 ms at the achilles, so a perfect pass floors near 99 ms
(**~26 tok/s**); ~31 tok/s if attention hits 34.8 and the union lands. **50 tok/s at 500K is not
reachable without a KV byte cut we have not found** (SRFT/TCQ 70 B, block-mean V, sparse V and
BMS all failed with numbers). 50 is reachable at 16K-64K, where the KV term is 0.7-4 ms.


### Wake 10 - the coding context: one 128K artifact at 32K/64K/128K (M)
The c7 `.bin` contract is `header + 2*NKV*stride*80 + 79,872 B`; c7 holds 131,072 document
keys (q16d3 32,768, c30 499,995, c0 **1,024**). A serve may resize down, never up. Three
failures shared one missing check: `load_slot_resized` sliced past a short slot (panic at
range end 1,966,080 on the 1,024-key c0), the target rows [ctx, max_keys) were never
written, and `--load-only` returned before `load_any`. Fixed in `95f01f9`:
`ckpt_keys()` + `check_slot_span()` in all four loaders, named bails, zero tail, a real
`--load-only`, and the stale 16K c0 A/B now probes c0's real stride and skips.
Measured: c7 loads at 32,768 (16 s), 65,536 (6 s), 131,072 (9.3 s), 730.31 MB, source
stride 131072, target 33,092/65,860/131,396; no panic, no os error. `c0` at 16,384 exits 1
with `ctx 16384 > checkpoint stride 1024 ... --ctx <= 1024`.
Quality: c7 at 128K is **9/10** (re-scored k-fixture; within 1 of the 16K 10/10); the
current binary's 16K is 7/10 at temp 0/decode 128. The 32K/64K 10Q cells are open: every
full-bank run is killed by a peer's 10.7 GB serve or an agent-server restart. Partial 32K:
p50 **112 ms / 8.45 tok/s** (p95 121, cold 16.7 MB/tok), TTFT 4.4 s, k02 fails; 64K 105 ms
at token 29. The fresh p50 is 2x the given 55-59 even with flat p95 -> machine state, not
the loader; the 32K->64K delta is -7 ms, so the context term is still ~0. Next: finish the
resumable per-question QA (`scripts/m1_one_qa.ps1`) on an idle card; make the fast control
path the default; then 32K-128K is one artifact.

### Wake 11 - 500K at 50: two configurations, four conditions, the order (2026-12-03 22:55)

**The law.** `tok/s = A / (pass_ms + draft_ms)`, `pass_ms = pass_bytes / rate`. Everything
below is that equation. Labels [M] measured, [P] projected, [A] arithmetic.

**Measured state.** m=1 **17.0** (57 ms, 8.70 GB/token, 152 GB/s [M]). Verify pass **221.5 ms p50,
12.8 GB/pass = 3.2 GB/token, 58 GB/s** [M], 2,504 dispatches, copies+barriers 2.5 ms. Acceptance
**2.5435** k=4 (552 pos/10Q, CPU) [M]; **2.44** on the official GPU drafter [M]. Drafter
**20.83 ms** GPU [M] (the 0.95 was a byte-floor projection, 22x off). Exactness **17/256** at 500K
(76 was mostly a harness bug; layer 6 fixed by the conv barrier, residual now the post conv)
[M]. Quality: 500K **6/10 is stale** (re-read of pre-V40 transcripts with the corrected scorer:
6/10 machine, 5/10 quote-verified, 22/24 losses model-wrong, 0 truncation) [M]; **128K 9/10** and
16K 8/10 (high effort) are the fresh numbers [M]. V40 output-fitted cell: **6.402/21.02/39.86 at
112 B** vs q4 **8.143/27.22/41.81 at 144 B** - wins all three terms at 22% fewer bytes [M].

**The four conditions.**

| condition | now | target | lever |
|---|---:|---:|---|
| pass bytes | 12.8 GB | <=9.5 GB (config B) | K9 57 B K + V40 112 B V |
| pass rate | 58 GB/s | >=150 GB/s | row-split attention (m=1 proves 152 on this card) |
| acceptance A | 2.54 (k4) | >=4.2 (k6/8) | slot-0 head + k schedule |
| draft cost | 20.8 ms | <=7 ms | shared-weight m=8 GEMV, head fused, q4 markov |

**Config A (no quality spent):** q4 bytes 12.8 GB at 152 GB/s = 84 ms; A=4.8, draft 7 ->
**52.7 tok/s [A]**.
**Config B (measured V40/K9 cells):** 9.5 GB at 150 = 63 ms; A=4.0, draft 7 -> **57.1 tok/s [A]**.
Both need the 2.6x rate. Config A additionally needs A>=4.8 (vendor k=7 is 4.8 [L], ours unknown);
Config B needs A>=4.0 but spends quality on K9.

**Order (one GPU job, watchdog + lock enforced):**
1. **Exactness 0/256** (union2): per-row post conv. Gate 0 mismatches TP4W on/off, x3 identical.
2. **Pass rate** (persist): row-split kernels at 500K. Gate p50 <=105 ms (22 tok/s), then <=85.
3. **A(k)** (taps, CPU): full 10Q k=4/6/8 + slot-0 arms. Gate A>=4.2. **This decides A vs B.**
4. **Drafter** (taps): 20.8 -> <=7 ms.
5. **V40 at 500K** (decv): 110-min f32 capture -> pack -> m=1 token vs 57 ms control (17.0 ->
   ~18.9 [P]) and the quality delta. Quality-neutral-to-positive; queue after the pass work.
6. **Fresh 500K QA** (product) on the final binary, exe hash stamped, corrected adjudication.
   Gate: say stale/reproduced/worse against 6/10.
7. **Compose**: measure A/(pass+draft) on the 500K checkpoint and report tokens/s. No projection
   is a result.

**Kill criteria (stated now, so a stall is a decision and not a drift).**
- Rate stalls <100 GB/s at 500K: Config A needs A>=6 (not reachable) -> bytes become mandatory
  (Config B, with the K9 quality risk).
- A(8) <3.5: 500K@50 is out with this KV; the honest max is ~38 tok/s, and the product
  recommendation becomes 128K (9/10, 14.5 tok/s measured).
- Fresh 500K QA <6: quality is binding; no byte cuts until it moves.

**Closed, do not retry without new data.** 2-bit KV (SRFT 70 B, TCQ, BMS) all fail the output-error
gate; block-mean V 44-52%, sparse V needs 83% of blocks; per-loop cells give no discount;
persistent mega-kernel premise falsified (marginal dispatch 1.2 us); lookup drafter 1.27/1.68/2.25
vs 2.59; dual-request unmeasured; random-access packed KV dies at chunk granularity.

**Ops.** Watchdog (15 s: duplicate model procs, free<1.5 GB, commit>90/96%, stale lock, harness
errors) + gpu-lock (sweeps orphans, refuses <2.5 GB free) + long runs detached. The three crash
sources were orphaned 5 GB serve processes, session-DB pressure under many sessions, and provider
rejections (usage cap / region). Watcher automation paused; scout every 3 h.


## Handoff - operator away ~5 h (2026-12-03 23:33)

**What is running.** utonomous-50-500k-driver (every 30 min, this session) advances exactly one
gate per round; the scout runs every 3 h; scripts/watchdog.ps1 (detached, 15 s) kills duplicate
model processes, guards free RAM <1.5 GB and commit >90/96%, clears stale locks, and tails new
harness errors. One GPU job at a time, via scripts/gpu-lock.ps1 (sweeps orphans, refuses <2.5 GB).

**The deliverable being built.** integrate = one binary with every measured win behind its flag,
default path unchanged. Landed: 14e73be (union2). Remaining: persist (row-split + tail slices),
decv-engine (V40 cell), specfast (m=4 V), k9 (opt-in). After each merge: build, same-window A/B
(500K + 128K, both exe hashes), >2% default regression reverts the merge. Then the combination
matrix, then a real 500K end-to-end run with QA on the composed exe.

**What the numbers should look like if the wins compose [P]:** m=1 57 -> ~53 ms (18.9 tok/s,
V40 + gguf); pass 221.5 -> 58-72 ms (rate 58 -> 120-150 GB/s, V40 -22% bytes, specfast -17%);
composed verify 2.54/(0.058-0.072 + 0.021) = **27-33 tok/s**; with A=4.2 and a 7 ms draft,
**50-65 tok/s [P]**. If the rate stalls at 90 GB/s the composed number is ~23.

**Open blockers, in order.** (1) the 2x base regression (101 ms now vs 57 ms historical): the
spill theory is dead for m=1 (bank fits 9.10 GB of 9.4), so it is the build/flags/machine - the
binary-vs-binary A/B decides; (2) the 1.33 GB 32-slot tail buffer (blocks the pass timing);
(3) A(k=6/8), which decides Config A (no quality spent) vs Config B (K9/V40 bytes); (4) the
500K V40 capture (deferred until the composed run is done).

**Do not redo without new data.** 2-bit KV (SRFT 70 B, TCQ, BMS), block-mean V, sparse V,
per-loop cells, sink as a quality lever, the persistent mega-kernel, the lookup drafter,
per-row conv as a kernel bug (it was a harness bug). Each is closed with a number in
docs/autonomous-log.md.


## 2x regression resolved: one commit, recovered (2026-12-03 23:40)

**Culprit [M]:** 21cc538 "patch B: m=1 SWA decode on ttn_window" (merged to main at 209a2b)
made the m=4 ttn_window/ecord_attn kernel the default for m=1 SWA decode and left the
two-pass ttn2.win behind INKLING_SWA_LEGACY=1. Same window, same prompt, same card:
pre-patch binary **44 ms**, post-patch **114 ms**, the flag **45 ms**. Not machine state, not a
flag combination.

**Corrected product [M]:** 128K = **45 ms p50 / 47 p95 / 21.0 tok/s / TTFT 1.81 s** with
INKLING_SWA_LEGACY=1 INKLING_FAST_FFNCTRL=1 --fused (default path 112 ms). 500K is projected at
**~60 ms** by the measured 15.5 ms KV slope; the confirm cell was blocked by the integrate lock.
The 12.6 sweep's 102-118 ms was the regressed default, not the machine.

**Implication:** the rate reference in Wake 11 (152 GB/s) is intact - 500K ~60 ms for 8.70 GB is
~145 GB/s. The m=1 product is 21 tok/s at 128K and ~17 at 500K on the fast path, before V40's
-4 ms. The pass's SWA term (49.3 ms) uses the same kernel and is being A/B'd now.


## Exactness: post-conv falsified, method changed to oracle-diff (2026-12-03 23:50)

The per-row post conv staging (INKLING_CONV_ROW, a4c918) did **not** move the first flip: still
**pass 1, rows 2/3** (25 vs 150180; 153006 vs 152578), 37 mismatches with staging (17 before, but the
first flip is unchanged). So visit-11 dpost was downstream or a capture artifact, and the
"post conv is the last cause" claim is withdrawn [M].

Method change: build a **sequential 4-row replay** as the correctness oracle (four m=1 passes on
the same KV, exact by construction) and diff the m=4 pass against it buffer-by-buffer at pass 1
row 2, with layer 11's kvk/kvv capture enabled (currently gated to layer 0). This round is
time-boxed: if 0/256 is not reached, the sequential verify ships as the **exact fallback** (slower,
but correct), which at least lets the drafter and the composed run be validated end-to-end.

Exactness remains the only gate on the verify path: 0/256 has never been reached; the best is 3
mismatches at 16K (H1 build) and 17 at 500K. The default path is 76 mismatches / 329.9 ms / 2,504
dispatch; TP4W is 522.8 ms with staging.


## Pass blocker: the "host store" was in VRAM; card put on rails (2026-12-04 00:00)

persist: the 1.33 GB failure was pin + 32 tail slots, not the tail; INKLING_SLOT_CAP_MB=640
trims the pin and the largest layer block is 0.28 GB now [M]. The remaining blocker is that the
per-layer **expert host store (4.95 GB) is allocated DEVICE_LOCAL|HOST_VISIBLE**, so it lands in
VRAM and collides with the bank on the 9.88 GB budget (llocate 272 MiB ... in use 5.79 GB) [M].
Fix named: <=64 MB buffers at the existing 8-expert packing granularity, HOST_VISIBLE only, indexed
by xpert/8 in xpert_gather's off_* push - no arithmetic change.

Card discipline: the integrator owns the GPU until the composed 500K run is done; other tracks are
code-only (persist: the chunking; union2: the oracle diff; decv: merge-ready; taps: CPU A(k)).

Standing terms unchanged: pass 221.5 ms / 12.8 GB / 58 GB/s, SWA term 49.3 ms (33% of the 145 ms
gate), scores+vsum 65% of the bytes; 11.5 tok/s at 221.5, 17.5 at the 145 gate, 48.9 at 52.


## Host-store memory type fixed; pass is runnable (2026-12-04 00:10)

persist 1b2b4ab: gpu.rs now **refuses the DEVICE_LOCAL|HOST_VISIBLE fallback for host=true** and
fails with the buffer size, so the 4.95 GB expert store can only land in system RAM (heap budget
7.82 GB). Compile OK 18.7 s. Bank shape: STORE_GROUP=1, INKLING_SLOT_CAP_MB=640, largest device
block **0.28 GB**, largest store block ~0.3 GB. The 16-expert chunking is designed in
docs/spec-kernel/report.md 11.11 but staged, not landed (it rewrites the packing loop and both
gather shaders and could not be exercised this round).

This is a real residency bug, not just a pass issue: any "host" buffer in this engine was silently
eligible for VRAM. The m=1 fit estimate (9.10 GB of 9.4) assumed the store was in host; re-check it
on the composed build.

Expected pass p50 [P] once the card is free: 16K 55-65 ms default; 500K 221.5 default, 180-200 with
legacy SWA, 150-170 with the row split, 120-150 with both. The 145 ms gate (17.5 tok/s at 2.5435)
sits inside that band; 52 ms (48.9 tok/s) does not.


## Exactness: history exonerated; test narrows to row 2/3 and m=2 (2026-12-04 00:20)

INKLING_HIST_ORACLE=1 feeds the sequential replay's exact hist_* to the m=4 pass and skips the
restore/repair. Result: **36 mismatches (21 row + 15 emit), first still pass 1 row 3 (153006 vs
152578)** [M]. So the capture/repair and the post conv are both exonerated; the defect is inside the
m=4 per-row compute at pass 1 rows 2/3. The visit-11 dpost reading is downstream or a capture
artefact.

Exact fallback measured: four sequential m=1 forwards per pass, **134 ms/token**, 4 tokens in 0.41 s
= 7.37 tok/s [M]; a k=4 pass at that rate is 536 ms -> 4.7 tok/s at 2.5435 acceptance [A]. It is the
drafter-validation oracle, not a speed path.

Exactness counts: default 76 / 329.9 ms / 2,504 dispatch; TP4W+conv-row 37 / 522.8 ms / 2,888;
oracle 36. 0/256 has never been reached.

Next test: **SPEC_ROWS=2**. If the bug is rows >=2 in the 4-row tile, m=2 may be exact, and an exact
2-row verify at ~1.6x m=1 would already beat the composed default (15.8 tok/s at 500K) if acceptance
at k=2 is ~2.2.

Composed build (4/5 merges): 500K default **p50 60 ms / 15.8 tok/s**, TTFT 2.4 s [M]. Matrix next.


## Acceptance measured: A(8)=3.21, gate 4.2 RED -> Config A is dead (2026-12-04 00:35)

Full 10Q, same 552 greedy positions [M]: **A(4)=2.5326, A(6)=2.9221, A(8)=3.2138**
(95% CI [2.43,2.64] / [2.77,3.07] / [3.02,3.41]); A(4) reproduces the 2.5435 reference to -0.011.
Conditional hazards: p0 0.699, p1 0.687, p2 0.736, p3 **0.595**, p4 0.853, p5 0.859, p6 0.894.

- The spread is the story: non-loop questions are **1.82-2.91**; the mean is carried by q04/q09 loop
  answers (5.37/6.51 at k=8). Coding-shaped acceptance is ~2, not 3.2.
- Slot-0 arms: temp-0.6 exact rejection **loses** (0.685 vs 0.699); DFlash2 slot-0 + MTP later
  **loses** (2.60 vs 3.16 - it breaks the Markov chain, p1/p2 0.63/0.60 vs 0.85/0.90).
- **A perfect slot 0 gives A(8)=4.166, still below the 4.2 gate** [A]. The vendor 4.8 is not
  reproduced. The later slots (p3 0.595) and the non-loop text are the binding terms.

**Consequence for 500K@50.** At A=3.21: 50 tok/s needs pass + draft <= 64.2 ms. With a 7 ms draft
that is a **57 ms pass at 9.5 GB = 167 GB/s** - above the 152 GB/s m=1 achieves. At an 80-96 ms pass
the composed number is **33-38 tok/s** [A]. So:

- **Config A (A=4.8, 52.7 tok/s) is dead** - the acceptance does not exist on this model.
- **Config B is the only route**: K9/V40 9.5 GB, pass at the m=1 rate (150 GB/s) -> 64 ms -> 50.2
  with a 7 ms draft. The pass has never run above 58 GB/s; projections are 85-107.
- The realistic composed target is therefore **33-38 tok/s at 500K** (2.1-2.4x the current 15.8),
  and 50 at 500K is contingent on the pass reaching ~160 GB/s, which nothing has yet shown.

**50 at 128K remains reachable**: 1.34 GB KV, so the same pass bytes collapse and the 45 ms m=1
token already implies ~21 tok/s on m=1; a 3.21-acceptance verify at ~3-4x fewer bytes is the
plausible 50 cell.


## m=2 also fails: the bug is a row-1 index, not the tile (2026-12-04 00:45)

SPEC_ROWS=2, union off (its shaders hardcode the 4-row stride): **16K 9 row mismatches, first pass 2
row 0, p50 155.5 ms; 500K 39 mismatches, first pass 2 row 1 (153006 vs 152578), p50 239.3 ms** [M].
First divergent buffer at row 1: **visit 11, layer 11, dpost row 1 = 8.069e-1** - the same buffer,
layer and row as m=4 (7.612e-1). So the defect is **row-1 indexing**, independent of tile width, of
the union, and of the history handoff (oracle-exonerated) [M/A].

m=2 is not a speed path even if exact: A2 = 1+0.70+0.52 = 2.22, 239.3+20.8 ms -> **8.5 tok/s** vs the
composed m=1 **15.8** [A].

Exactness status: **0/256 never reached.** default 76 / 329.9 ms; TP4W+conv-row 37 / 522.8; oracle 36;
m=2 39. The verify path cannot ship until the row-1 index is fixed.

Acceptance status: A(8)=3.21 (gate 4.2 RED); perfect slot 0 = 4.17. The 500K@50 route that remains:
bytes 9.5 GB (K9+V40) + pass at 150 GB/s (63 ms) + A 3.5 (later-slot head) + draft 7 ms = **50 [A]**.
Every term is close; none is landed, and exactness gates all of them.


## Exactness hunt closed with a named defect; one binding fix funded (2026-12-04 00:55)

The mechanical dump excluded (a) row-id collapse, (b) an m=1 stride (row 0 is exact), (c) a row offset
(the per-row staging did not move the flip), and left **(d) a per-row buffer bound with the row-0
slice**: layer 11 pass 0, dpost row 1 = 8.069e-1 (m=2) / 7.612e-1 (m=4) while do_[1*2304*4] is
exactly equal, push 
_ch=2304, inv_scale=1/sqrt(5) [M]. Written up in docs/union2.md 13.

Gates: m=2 9 row mismatches at 16K, 39 at 500K; m=4 37 (TP4W+staging) / 76 default; 0/256 never
reached. The sequential verify is exact by construction at 536 ms/pass (4.7 tok/s) - the drafter
oracle only.

One implementation attempt is funded on the recorded binding (fix the row-1 buffer offset, gate
0/64 at 500K). If it fails, exactness closes as a documented defect and the verify route stays
blocked; the product remains the m=1 composed build (500K 60 ms / 15.8 tok/s, 128K 45 ms / 21.0).


## Composed 500K: 52.2 ms / 18.3 tok/s, but QA 1/10 (2026-12-04 01:05)

The composed build (integrate @ 847592e, exe B76E8575...66DFB) ran the 10Q at 500K: **52.2 ms mean
p50 / 18.3 tok/s / TTFT 1.8 s** - the fastest 500K token measured - and scored **1/10** (only k03),
versus the stale 6/10 on default flags. Every other answer is the 500K phrase loop.

The run used INKLING_TP4W=1 INKLING_SPEC_SCORES_R=1 INKLING_SPEC_VSUM=r1
INKLING_FAST_FFNCTRL=1 --fused - verify-path flags on an m=1 run, never validated at 500K. So the
18.3 is real as a *speed* cell and **not shippable**: no byte or precision win ships on top of a
1/10. A five-cell attribution (pure default / fused / fast control / TP4W / SCORES_R+VSUM) is
running, decode 128, scored with the corrected adjudication; the shipping config must be the
highest-scoring cell.

Ops: the box hit 0.06 GB free / 98.8% commit during these runs and the watchdog killed two
serve-500k-histfix processes (union2's). The gpu-lock now requires **5.5 GB free** to start
(eb2318), because the 500K host store needs ~5 GB; 2.5 was too low.


## Exactness: bug hunt closed, bypass method started (2026-12-04 01:15)

The last binding fix (a missing barrier before crow_out was reused as hist_post[0]) had **no
effect**: 9 row mismatches, first pass 1 rows 2/3, 0/64 not reached [M, convrowbar-exact64-500k.log].
The defect is recorded in docs/union2.md 14: dpost[1] = conv_post(do_[1*2304*4], hist_post) differs
by 8.069e-1 (m=2) / 7.612e-1 (m=4) while do_/dattn row 1 are bit-equal. No more hunting.

**New method (started): per-row recompute of the divergent visit(s).** At visit 11, recompute rows
0..3 with the m=1 kernels inside the m=4 pass and overwrite their outputs, then continue. Exact by
construction for that visit, ~20 ms per pass; add up to 3 visits if a second diverges. Gate 0/64 at
500K, then 256 and 16K. This bypasses the binding bug instead of finding it.

Product standing: composed 500K **52.2 ms / 18.3 tok/s but QA 1/10** on the verify-flag set; the
flag attribution (pure default / fused / fast control / TP4W / SCORES_R+VSUM) is running and the
shipping config is the highest-scoring cell. Lock now needs 5.5 GB free.


## Verify track closed: the residual add, not the conv (2026-12-04 01:25)

The per-row recompute bypass is falsified: INKLING_CONV_ROW=1 *is* the per-row m=1 conv and it
still leaves 9 row mismatches, first pass 1 rows 2/3 [M]. Then the decisive logical point:

dpost[1] = conv_post(do_[1*2304*4], hist_post) with do_ row 1 bit-equal and the m=1 conv already
running means the conv **cannot** be the source - a deterministic function of equal inputs is equal.
So something else writes into dpost after that conv: the residual / prev add path. That is the
next session's starting point, not another round tonight.

Verdict: **0/256 has never been reached** (76 default, 37 TP4W+conv-row, 36 oracle, 39 m=2, 9 after
the barrier fix at 64). The verify path is not shippable on this engine; the sequential replay is
exact at 536 ms/pass (4.7 tok/s) and serves only as the drafter oracle. A(8)=3.21 against a 4.2 gate.

**Product path for the rest of the window:** the m=1 composed build. 500K 52.2-60 ms (15.8-18.3
tok/s) pending the 1/10 flag attribution, 128K 45 ms / 21.0 tok/s / 9-10. The 500K@50 target needs a
verify pass that does not exist yet; the honest near-term 500K cell is 15.8-18.3, and the 50 cell is
128K.


## dpost writer is MIX msg; ordering is the last class (2026-12-04 01:35)

Writers to dpost at layer 11: p_conv_post/p_conv_post_row, then **MIX_ROWS msg j=0..2**
(blocks, msg query). The dump's dpost is the **msg** output, not the conv [M]. No captured input
differs (do_, dattn, dnorm/dq/dk/dv bit-equal; the msg query is a 4-row buffer read at row 0
with 
_queries=1, the same convention as the m=1 ecord_ctrl_v) [M]. So the only consistent
class is **ordering**: msg writes dpost, then pair/apply/down_msg read it without a write->read
barrier [A]. One barrier fix is running, gate 0/64 at 500K.

If it passes, the verify path reopens (0/256 -> 256 -> 16K, then the pass p50). If not, the track
closes for good and the sequential 4-row verify remains the exact baseline (536 ms/pass, 4.7 tok/s).


## Exactness: binding diff impossible; full-barrier test still unrun (2026-12-04 02:05)

Gpu::bind binds every descriptor with **offset 0 / WHOLE_SIZE**, once per pipe; row slices live in
push constants and gl_WorkGroupID, never in a descriptor offset [M]. So there is no per-row binding
to diff, and the row-1 defect is not a descriptor-slice bug - that class is closed by construction.

The last candidate class is a stale write; INKLING_FULL_BARRIER=1 (ALL_COMMANDS, MEMORY_READ|WRITE)
was added but its 64-token 500K run hit **9 allocation failures against co-tenants** (145 MiB at
10.59 GB; 1,114 MiB at 6.61 GB) and produced no summary [M]. So the full-barrier test is **blocked,
not failed** - it needs a quiet box.

State: 0/256 never reached; sequential 4-row verify is the exact baseline (536 ms/pass, 4.7 tok/s).
The layer-11 dpost row-1 write remains the open item.


## Memory wall = ISA wall on IQ2 decode, not bandwidth (2026-12-04 02:25)

docs/memory-wall.md (506 lines, commits a911867/fb6e4ae). The decisive number: the shipped IQ2_XXS
decode costs **0.94 wave-instructions per byte of weight**; at the card's 166-176 G wave-instr/s that
caps the format at **176-187 GB/s = 55-59% of 320**, and the measured hot rate is **174-187** [M].
So the weight GEMV is at **100% of its ISA budget**, not at 47% of DRAM. The KV is fine: **255-267
GB/s (80-83%)** because each KV byte serves 8 heads.

**Ranked levers [M/L]:**
1. **R=4 query sharing in the pass** - madd8 decodes per output row, so R rows divide the 0.94 by
   R. R=4 makes the weight term DRAM-bound: pass **58 -> 150 GB/s** (255 if the split reduction is
   also split), **221 -> 85 ms**, **30-33 tok/s**. fn_r4.comp exists; the missing half is the
   split reduction.
2. **One x stage behind the six dense pre-projections**: 107 -> **176 GB/s**, **-4.3 ms**, bit-exact.
3. **K9+V40 bytes**: 8.70 -> **7.04 GB**, -6.5 ms at the KV rate; composed m=1 **41.6 ms = 24.4
   tok/s**.
4. **2-bit int4-dot format** (_dot8_i32_i4, unrestricted on gfx1030) at ~0.03 wave-instr/byte:
   floor **33.3 ms = 30.5 tok/s**, untested; gate >=250 GB/s cold at 2.0-2.1 bpw.

**50 at 500K, now with mechanisms:** 9.5 GB / 176 GB/s = 54 ms + 7 ms draft = 61 ms ->
**3.21/0.061 = 52.6 tok/s [A]**. Before this, the chain had three unknowns; now every term is a
measured number or a named kernel.

Closed with numbers in the same doc: LUT/coalescing variants of the expert GEMV (-5 to -32%), the
iGPU+dGPU split (A770 25.33 / 2070 15.02 / both 18.57 - below the faster card), fused 8-layer KV
sweeps (no byte sharing), batch-1 low-bit KV codecs (SealKV 0.68x, TurboQuant 0.24x).


## Sustained rate is 139 GB/s; the wall is bytes at 43%, not decode (2026-12-04 02:35)

Per-dispatch series in one submit, 1000 dispatches [M, wall.log]: median **1.305 ms = 138.3 GB/s**,
last 10 at 138-139, first dispatch 4.2 ms; repeats 138.5/139.3/139.3. The 80.5 "hot" was the first two
dispatches of an eight-dispatch window; the flush-subtract cold swings 77-122 for the same kernel, so
**the 266 GB/s is withdrawn** as an instrument artifact.

Dequant isolation [M]: full GEMV 141.1 / raw-words 139.3 / decode-free 140.2 GB/s -> **0.99x, not
instruction-bound**. Occupancy T64/128/256/512 = 129.2/139.0/135.1/121.9 -> not occupancy-bound.
Three kernels 1.02x apart, one with no arithmetic -> **bytes-bound at ~139 GB/s = 43% of 320**.

The engine's KV read gets **255 GB/s** (sequential) while the expert GEMV gets 139 at the same session,
so the suspect is the **gather pattern**: 68 B blocks scattered over a 4.9 GB expert bank. Test running:
same 180.49 MB sequential vs gather vs top-8-contiguous. If sequential/contiguous >=250, the fix is an
expert layout/reorder and the weight term goes 20.2 -> 11.2 ms (m=1 -9 ms).

This also withdraws the "R=4 divides an instruction budget" premise: if the box is bytes-bound at 139,
R=4 row sharing still helps (fewer bytes per output) but the ISA ceiling framing does not apply.


## Quality: the 6/10 was sampled; greedy collapses. No merge regression (2026-12-04 02:45)

The stale 6/10 transcript header is decode 320, temp 0.6, top_p 1, seed 0x9e3779b97f4a7c15
(sampled) - it is **sampled, not greedy**, and records no binary hash [M]. In the same window, the
composed build and a no-merges build both score **2/10 greedy**, and both first-token 371; so
**union2/persist/decv/specfast/k9 never regressed quality** - the sampler did.

The loop is **mode collapse**, not an n-gram cycle: under a 4-gram ban the stream varies case and
punctuation (Anna Anna Anna:Anna ... annAnna), so an exact 4-gram never repeats and the ban does
nothing [M]. A normalised-family ban (lowercase, punctuation stripped) is the right instrument.

Consequence: every quality comparison we have made at greedy is measuring mode collapse, not the
model. The reference protocol is temp 0.6 sampled; the composed build is being re-run on it now.
Shipping config currently: composed default, greedy = 2/10 (not shippable). p50 in today's window is
94 ms / 10.6 tok/s; the same binary reads 52.2 ms / 18.3 in a good window, so machine state carries a
2x spread that must be recorded per cell.


## Pattern exonerated; the session itself caps at 141.7 GB/s (2026-12-04 02:55)

Same 180.49 MB, three address orders, 1000 dispatches each, identical sums to 7 digits [M]:
contiguous **141.5**, 3.92 GB bank scatter **141.6**, routed top-8 order **141.7 GB/s** - ratios 1.00x,
within 0.1%. The gather is not the term. Every kernel measured today sits in 137-142 (GEMV 139.3,
shipped 137.0, decode-free 139.3, pure read 141.7), so **this session's memory subsystem caps at
~141.7 GB/s = 44% of 320**, independent of pattern.

Withdrawn: the co-activation reorder and its -9 ms; the weight path is 2.811 GB at 141.7 = **19.8 ms**,
not 11.2. Experts 0.945 GB = 6.67 ms, -0.84 ms vs the token's 7.51. The KV's 255 GB/s was a different
path in a different session and is not a ceiling the weights can borrow.

Also recorded: the first pattern run reported 1.27 TB/s, which is impossible - a 5.14 GB bank bound with
range=WHOLE_SIZE exceeds maxStorageBufferRange (4 GB) and left the binding unusable; fixed with a
3.92 GB bank plus a byte-sum check [M]. That class of instrument bug is now documented.

Test running: 10 min idle cool-down then re-measure; 5 min sustained series; KV control in the same
session. If cool-down recovers >=180 GB/s, the plan's rate baseline changes and 50 is back in range.


## THE WALL IS THE LANE STRIDE, NOT THE CARD (2026-12-04)

Load-width ladder, 1 GiB contiguous, 1000 dispatches, per-dispatch timestamps [M, ladder.log]:
4 B/lane **298.8**, 8 B **316.5**, 16 B **316.9 GB/s** (98-99% of 320). Same on 180 MB:
310.8/314.3/315.4. The box reaches peak - the runtime, the DRAM and the driver are not the limit.

Same 180.49 MB, four mappings [M]: ladder **315.4**, shipped GEMV **195.9**, fn_r4/bank_gather
**141.5**, coalesced LDS-staged **118.4**. **The wall is the lane stride**: a 4 B load at a 68 B lane
stride touches 17 sectors to deliver 128 B; at a 4 B stride it touches one. That is the 141 -> 315 gap.

Thermal excluded: 10 min idle left the same kernel at 140.7 [M]. Clock state compounds it but is not
the cause: after a fresh boot the card sits at mem_clk 1988-1990 MHz / 105 W under the ladder, while
the 500K engine's setup phase sampled mem_clk 130-144 MHz / 12 W [M, adl-clock] - compute setup does
not escalate MCLK the way a sustained read does.

Payload: the weight path 2.811 GB at 315 = **8.9 ms** vs 19.8 today = **-11 ms/token**, no quality,
no format, no new bytes. FFN 0.945 GB = 3.0 ms vs 7.51.

Also from R1: the machine's "crashes" are **three 0xD1 bugchecks in five hours** (event log), i.e. the
AMD driver, not the harness.


## Lane-contiguous GEMV falsified; the decode is the floor (2026-12-04)

fn_lane (lane-contiguous stage, same 17-word/madd8 arithmetic) is **bit-exact** (diffbits 0,
294,912/294,912 rows) and **slower**: sustained T128 **73.5**, T256 **95.4** GB/s, vs the shipped
kernel's 133.8 hot in the same session [M, lane.log]. The stage costs a barrier + 17 LDS reads per
block and buys nothing.

The pattern across all arms: every kernel that **decodes IQ2_XXS** lands at **95-196 GB/s whatever the
address pattern** (shipped 133.8-195.9, fn_r4s 139.3, fn_lane 95.4, LDS-staged 118.4), while a
one-xor-per-load ladder does **315.4** [M]. Both earlier results hold: the 68 B-stride mapping caps at
141, and outside it the decode caps at ~140-196. **The decode is the floor and we are at it.**

Withdrawn: the lane fix and its -11 ms; m=1 stays 0.945 GB experts at 139-141 = 6.7 ms, weights
19.8 ms. Remaining weight levers: fewer bytes (attention weights 1.244 GB at 7.26 bpw, F32 control
0.341 GB) or a format the GPU can dot natively (int4-dot; R2 estimates 0.03 wave-instr/byte, floor
33.3 ms = 30.5 tok/s). The int4-dot arm is running.


## int4-dot closed on this stack; attention is the term again (2026-12-04)

Hardware advertises shaderIntegerDotProduct/shaderInt8/shaderInt16 and
VK_KHR_shader_integer_dot_product [M, dotinfo.log], but **glslc 2026.1 rejects
GL_EXT_shader_integer_dot_product**, and SPIR-V's DotProductInput4x8BitPackedKHR is four 8-bit
values - there is **no 8x4-bit dot input**, so _dot8_i32_i4 has no spelling [M/L]. The int8
fallback is 8.5 bpw = 4x the bank; break-even needs **564 GB/s** against a 320 peak - dead by
arithmetic [A]. The weight path stays 19.8 ms. OpenCL (ICD unregistered, mdocl64.dll staged) is
the only remaining route to a 4-bit dot, and it is off the critical path.

Loop-sparse measured [M]: k=5/10/20/30% -> 5.48/3.63/1.99/**1.20%** mean error; 10% passes the q4
cap but adds +3.63 over the exact visit (gate +1.5), so the passing k is **30%**; bytes 5.128 ->
**3.333 GB** (pass 11.01 q4 / **9.92** with K9/V40); tok/s at 167 and A=3.2138 = **48.4** (30%),
49.9 (10%, +3.63 QA risk).

The pass's attention is therefore the dominant term: 142 of 221 ms at 58 GB/s, while the KV reads at
255. If it reaches the KV rate, 9.92 GB / 255 = 39 ms + 7 = 46 -> **70 tok/s**; at 167 -> 48.4. The
row-split kernels are written and exact and are being timed now behind the fixed host store.


## Pass trace: SWA is 110 ms for 1 MB; scores fine; row split hurts scores (2026-12-04)

Full per-term trace at 500K [M, 	race-500k-{def,row,swalegacy}.csv]: **SWA 110.3 ms** (40 visits x
2.76 ms, 1 MB window, 24 WGs serial -> **0.4 GB/s**), **vsum 96.1 ms** (4.19 GB at 44 GB/s), **scores
39.5 ms** (4.10 GB at 104 GB/s, already fine), experts+others ~93. Pass p50 in this window **338.9 ms**
(the 221.5 baseline was a faster window: 338.9 - 110 = 229).

Row split: scores 39.5 -> **54.6** (four WGs each stream the same 320 MB layer K block; +10.2 GB/pass,
beyond the 96 MB IC) - it hurts scores and helps only vsum (96.1 -> 86.1). INKLING_SWA_LEGACY=1 is
102.8, so SWA's problem is the launch shape, not the kernel.

Two shape fixes are being implemented: SWA as **96 parallel WGs** (grid y = head*4+row, n_q=1,
qrow0=row) with a 20 ms gate, and **vsum split-K on chunk_keys** (4x chunks, same bytes) with a 50 ms
gate. If both hold, the pass goes 338.9 -> ~150 in this window; with loop-sparse bytes (0.65x on
scores+vsum) the projection is ~120-130 -> 21-25 tok/s at 2.5435.

The remaining fixed terms (experts 41 + others 52) are the floor that 50 still has to cross: pass
<=64 ms total for 50 at A=3.21.


## Adopting the inference-optimisation skill's discipline; draft vocab prune (2026-12-04)

Cloned tools/inference-optimisation-skill (sybil-solutions). Three transfers that matter:
1. **Prune the draft LM head's vocabulary** to the hot token blocks - the target verifies against the
   full vocab, so output is unchanged. Our propose is 9.14 ms and 6.95 ms (42%) is the 200k head.
2. **The best draft length depends on context**: their B390 at 128K runs 1 draft at 29.6 tok/s vs 15.5
   for 3, while 3 wins at short context. We fixed k=4 and never swept it at 500K.
3. **Speculation can lose on bandwidth-poor devices**: Apple M4 6.35 -> 3.25 tok/s with 3 drafts. That
   is our 500K case: a 339 ms pass for 4 rows cannot be amortised by 2 accepted tokens.
4. **Methodology**: compute the ceiling first (A_max / pass_min), one change at a time, interleaved
   controls, medians not single runs, ledger failures, long-context needle gate. Our 2x window swing
   and three withdrawn numbers in one night are exactly what this discipline prevents.

Ceiling at 500K with quality (A=1.97, cap 2.55): pass_min ~= one m=1 token = 56 ms -> **~39 tok/s max**,
and a realistic 4-row pass of 1.5-2x one token (85-110 ms) gives **21-23 tok/s**. That matches the R5
landing (85-115 ms) and confirms 43-48 needs a model-level change, not a kernel.

