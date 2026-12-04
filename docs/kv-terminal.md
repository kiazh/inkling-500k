# KV terminal sharing and the double sweep: where the 2x read is

Status: 2026-12-04. The 5.128 GB read is **8 bank reads of the 4 global banks**, not a
scores+vsum double read. The 4 banks are stored once (2.563 GB) and read 8 times because
layers 11 and 17 are visited three times each; layers 5 and 23 once. The exact fusion
(read each bank once) needs the pass-1/2 queries at pass-0 time, which the loop does not
have. Terminal sharing (using the last pass for all) is the quality-swap form and its
dump gate failed. Labels: [M] measured, [P] projected, [A] arithmetic.

## 1. Read count per bank per token

`make_visits` (`rust-engine/src/bin/prefill-chain.rs:2592`) builds 48 visits; the global
layers are `il % 6 == 5` (5, 11, 17, 23). The shared ones are `pass > 0 && (il == 11 ||
il == 17)`, and their slot is the pass-0 slot (`slot = il`). Therefore:

| global bank | visits | reads/token |
|---|---:|---:|
| layer 5 | pass 0 prelude | **1** |
| layer 11 | pass 0, 1, 2 (1,2 shared) | **3** |
| layer 17 | pass 0, 1, 2 (1,2 shared) | **3** |
| layer 23 | pass 0 postlude | **1** |
| **total** | 8 global visits | **8** |

The stored set is the 4 pass-0 banks (the engine's current share). Measured from the
`srv30` checkpoint s05/s11/s17/s23 files: **2,562,755,712 B = 2.563 GB** for K+V
(0.641 GB/bank). Eight bank reads = **5.126 GB/token** (the task's 5.128). At 128K (`c7`)
the four files sum **671,248,512 B = 0.671 GB**; eight reads = 1.343 GB.

The "2x" is `8 reads / 4 banks`, not a per-bank double read: 11/17 are read **3x**, 5/23
**1x**. The two-pass attention is not the cause: `attn_scores` reads `kcache`, `attn_vsum`
reads `vcache`; those are distinct bytes (K vs V), each read once per visit. The one-pass
`attn_fast` reads K and V in one kernel; the bank bytes are the same. The score plane is
a separate 48 MB/token-class buffer, not the KV bank.

## 2. Why the exact fusion is a graph change, not a kernel fusion

To read each of the 4 banks once, the 3 queries of layer 11 (and 17) must be scored against
the same bank in one sweep. The pass-0 query is available at pass 0; the pass-1 query is
computed after the pass-0 output of layer 11, and the pass-2 query after pass 1. The
pass-0 attention output feeds layers 12..23 **before** the pass-1 query exists. Deferring
the pass-0 attention to pass-2 requires deferring/recomputing layers 12..23, i.e., a
different loop schedule and more compute, not a read fusion.

The exact arithmetic of a hypothetical fused sweep would be per-query identical (same K/V,
same softmax), so 1e-6 is achievable **if** the queries were available. They are not. The
only way to make them available together is a fixed-point/terminal approximation:

- Terminal sharing keeps the pass-2 bank and reuses it for passes 0/1. The probe measured
  K/V relative change **42-105%** across passes, r90 101-109 of 128 (full-rank), and a
  real-query output error **27-64%** vs the 6.15% gate [M, `results/raw/kv-terminal/`].
  It is **not quality-neutral**.
- The pass-0 content is quality-neutral (it is what the engine already stores); the cost is
  the 3 reads, not the content.

Best exact read count with the current graph: **8 bank reads (5.126 GB at 500K)**. Best
approximate: 4 reads (2.563 GB), quality-gated out. The terminal form also stores 4 banks,
so it saves **0 GB of cache** versus the current pass-0 share; only the read changes, and
only under the failed approximation.

## 3. Bytes and the 6.3 GB gate

| token (500K) | GB | source |
|---|---:|---|
| weights | 2.811 | measured census, `docs/above-ceiling.md` |
| KV read, current | **5.126** | 8 x 2.563/4, checkpoint files [M/A] |
| KV read, exact-fusion hypothetical | 2.563 | 4 x 0.641 [A] |
| acts/other | ~0.76 | 8.70 - 2.811 - 5.126 [A] |
| **total, current** | **8.70** | prior measured token bytes [M] |
| **total, fused** | **6.14** | 8.70 - 5.126 + 2.563 [P] |

The gate **bytes/token <=6.3 GB is not met**: the measured/derived current total is 8.70,
and 6.14 is the hypothetical exact fusion, which the query dependency forbids. At 128K the
KV read is 1.343 GB; the weights dominate (2.811), so the 128K token is ~4.16 GB.

## 4. Latency and throughput

| arm | ctx | p50 | tok/s | note |
|---|---:|---:|---:|---|
| legacy SWA control | 128K | **82 ms** | 11.71 | same-window decode 8, `results/raw/disp/e2e-legacy.jsonl` [M] |
| `INKLING_FAST_FFNCTRL=1` | 128K | **76 ms** | 12.95 | same-window, 9/10-QA path [M] |
| `--fused` one-pass attention | 128K | not measured | - | bank build did not complete (log stops after the expert-byte plan) while a 7.8 GB CPU quantize held RAM; the kernel does not change bank bytes |
| legacy 500K (`srv30`, best bank) | 500K | 56-57 ms | **17.0** | prior same-checkpoint measurement [M, `docs/autonomous-log.md`] |
| exact-fusion ceiling | 500K | - | 51 | 315 GB/s / 6.14 GB [P/A], not a run |

The p50 gate "128K <= control" is met by the control itself (82 ms); the bank-fusion arm is
not a separate kernel and was not measured. The `--fused` attention arm is the per-visit
one-pass kernel, not the 4-bank fusion; it would not move the 5.126 GB term.

## 5. Gate verdict and next

- Read count per bank: **1 / 3 / 3 / 1** (5, 11, 17, 23), total 8.
- Exact-fusion read: 4 banks once, 2.563 GB at 500K; **not reachable** without the pass-1/2
  queries (loop dependency).
- Bytes/token: **8.70 current**, 6.14 hypothetical; gate 6.3 **not met** [M/A].
- Quality: terminal content fails the probe (27-64% vs 6.15%); pass-0 content is unchanged.
- p50: 82 ms control, 76 ms fast ffnctrl at 128K; 500K 17.0 tok/s prior; no fused run.
- Next: a **pass-fused loop schedule** that makes the 3 queries available before the bank
  sweep (or a learned/verified fixed point that passes the 6.15% gate), then the 2.563 GB
  read; a kernel-only fusion is blocked by the query dependency.
