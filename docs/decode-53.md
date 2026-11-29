# Decode 65 ms -> ? : the four ranked wins, audited and gated

Date 2026-11-29. Baseline: real 499,995 keys, **13.30 tok/s, p50 65 ms**
(`run78-ctrl-serve.txt`, `bd18671`). This document records, per win, what was
measured before the change, what was changed, and what was measured after.
Numbers are tagged **[M]** measured, **[A]** arithmetic from measured bytes,
**[S]** speculative.

The ranking inherited from the task was head (-4), KV padding (-2.3),
attention bandwidth (-4.3), copies (-1.3) = 65 -> ~53 ms. Two of those
attributions do not survive an audit, and the audit is part of the result:

| win | claimed | audited | reason |
|---|---:|---:|---|
| 1 head | -4.0 | see §1 | the 246 MB head kernel is **not** one workgroup and does **not** run at 41 GB/s in isolation |
| 2 KV padding | -2.3 | -2.3 [A] | real, but a whole-engine layout migration, not a stride tweak |
| 3 attention bandwidth | -4.3 | ~0 [A] | 202 GB/s counts K/V only; with the score round-trip the engine is at 232/255 |
| 4 copies | -1.3 | see §4 | 1195 commands, but only ~2.2 ms is removably avoidable |

## 1. The head is not the m=1 pathology. Its grid was already 25,128 workgroups.

**What the code does** (`prefill-chain.rs:1405`, shader `iq4xs_gemv_warp.comp`):
grid = `((n_vocab + 7) / 8, 1, 1)` = **25,128 workgroups x 256 threads**, one
warp per output row, 8 rows per workgroup, lane l reads uint l, l+32, ... of the
row's 306 uints so each warp instruction touches 128 B contiguous. That is the
opposite of a one-workgroup grid.

**What the kernel measures in isolation**, on the real 201,024 x 2,304 IQ4_XS
weights (246.05 MB):

| source | ms | GB/s |
|---|---:|---:|
| `--bench-head`, shipped warp1 (`graph48-health.txt:30`) | **1.789 / 1.855** | **137.6** |
| `--bench-head` warp2 / warp4 (`:31`, `:32`) | 2.013 / 1.854 | 122.2 / 132.7 |
| `--bench-mats` `head_gemv_200k` on the serve graph (`bench-mats.txt:50`) | **1.890** | 130.2 |

So the 246 MB head costs 1.8-1.9 ms, not 6. The **"head ~6 ms" in the phase
table is inherited from the superseded 28-rows-per-workgroup kernel**
(`decode-opt.md:126`: "The old 28-row kernel was ~6 ms of the 32 ms graph"), and
it only ever appeared in that table's *sum* line, never as a measured phase
row. It was never re-measured in the 65 ms graph.

The rate is structural, not a mapping accident: warp1 (1 row per warp) and
warp4 (4 rows per warp) differ by 3.7% in time and are **bit-identical**
(`max_abs 0.000e0`, `graph48-health.txt:33`), so no row/workgroup remap buys
throughput.

**Three rewrites, all bit-identical, all slower.** `--bench-head2` runs two
candidate SPVs on the real weights and row, compares all 201,024 logits to the
shipped kernel, then times hot and after a 128 MB L2 flush:

| variant | what changed | logits | hot ms | GB/s |
|---|---|---|---:|---:|
| v1 shipped | warp/row, packed LUT | - | **1.789** | **137.5** |
| v2 | 72 block scales decoded once into shared; `xs` padded to 33 floats/group (kills the 8-way LDS conflict) | **0 differing rows, max_abs 0** | 2.026 | 121.5 |
| v3 | row loop unrolled 4x, four 128 B row loads in flight (attn_vsum got 42->121 GB/s from the same move) | **0 differing rows, max_abs 0** | 2.054 | 119.8 |

Cold is not the issue either: the shipped kernel measures 1.79-1.92 ms after a
128 MB flush, +0.02..0.13 ms over hot. So the head is at a real ceiling for this
access pattern - 246 MB of 136 B blocks each carrying 32 uints of packed nibbles
- and the gap to the 1.23 ms floor is not scale decode, not LDS conflicts, not
MLP and not row mapping. Beating it needs a different representation (e.g. an
L1-resident dequantized tile for a hot row set), which is not exact. **Win 1
ends at -0.4 ms (2.19 -> ~1.8 in graph), not -4.**

**Measured in-graph** (this round, `--bench-rpt` with a new `head` phase that
repeats the whole head block - mix, norm, 201024-row gemv, softcap, argmax -
inside the recorded token and reports the p50 slope): see `results/raw/decode/`.

Gate for this win was head <= 2 ms. The kernel is already inside it in
isolation; the question the in-graph slope answers is whether the token's
1.5 GB of dense-weight traffic leaves the head's 246 MB cold enough to double
the number.

## 2. The 8 B of every 80 B *is* padding, and removing it is a migration

Per 128-dim key per head, the cache is four 20 B blocks
(`q4_append_rows.comp:92-97`):

```
block = [u0: d:f16 | qs0 | qs1][u1: qs2..qs5][u2: qs6..qs9][u3: qs10..qs13][u4: qs14 | qs15 | 2 B unused]
```

`c[ob+4] = qs[14] | (qs[15] << 8)` uses 2 of 4 bytes, so **8 B of the 80 B per
plane is unused**: 160 B/key/visit -> 144 B. [M] layout, [A] bytes.

Arithmetic at the measured 202 GB/s on 5.11 GB (8 visits x 8 KV heads x 500K x
160 B): 5.11 GB x 144/160 = 4.60 GB -> 22.8 ms, i.e. **-2.5 ms**. That meets
the 23.0 gate.

Why it is not a stride tweak: 18 B is not 4-byte aligned, so the record must be
split into a 64 B nibble plane and an 8 B f16-scale plane per key
(`[head][key][16 data u32]` + `[head][key][2 scale u32]`, 18 u32 = 72 B, both
4-byte aligned and dense). Writers and readers that hard-code `* 20u`:

`q4_append_rows`, `q4_build`, `q4_append`, `window_copy`, `attn_scores`,
`attn_vsum`, `attn_prefill*`, `attn_window`, `attn_multikey`, `attn_t0_q4`,
plus `prefill-chain.rs`'s `size / (NKV * 80)` arithmetic and the on-disk
checkpoint. A bit-identical proof therefore needs a re-run of the 500K prefill
(151.7 min) that produced `srv30`, not just a decode gate. Recorded as the
next lever, not landed this round.

## 3. Attention is at 91% of peak, not 79%. The gap is bytes, not scheduling.

The 202 GB/s divides 5.11 GB of K+V by 25.3 ms. The visit also round-trips the
score buffer: pass A writes 3 heads x 500,846 x 4 B = 48.1 MB and pass B3 reads
it back (48.1 MB), **96.2 MB per visit**. [M] buffer size in the run log.

Total per visit = 640 MB KV + 96.2 MB scores = 736 MB; 8 visits = 5.89 GB in
25.3 ms = **232.7 GB/s of the 255 GB/s ceiling = 91%**. [A]

The dense floor at 80 B/key is therefore 640 MB + 96 MB = 2.89 ms/visit =
**23.1 ms**, which is *above* the 21 ms gate. The gate cannot be reached by
finding 21% more bandwidth; it needs fewer bytes. Two exact-or-gated byte cuts:

1. 72 B KV (§2): -10% on 640 MB -> 21.3 ms combined with the 232 rate.
2. f16 score buffer: 96 MB -> 48 MB per visit -> -1.6 ms [A]. Precision change,
   gated by cos on the 16K chain, not by assertion.

Both together: 25.3 x (688/736) x (640/711) ... worked exactly:
(640 x 0.9 + 48) / 736 = 0.848 -> **21.4 ms**.

## 4. Copies: 1195 commands, two blocks worth removing

Per token the recorded command buffer issues 1195 `vkCmdCopyBuffer` calls of
4-30 KB. At the measured 2.8 us marginal each that is 3.3 ms; the bytes
themselves are 0.1 ms, so the cost is entirely command count.

Breakdown by call site (static, from `record_visit`):

| block | copies/visit | x48 | note |
|---|---:|---:|---|
| depth-mix staging (`mix_srcs -> mix_state`) | 2-5 | ~216 | 5 buffers gathered so a 1-buffer mix could read them |
| FFN-mix staging (`ffn_srcs -> ffn_state`) | 2-5 | ~192 | same |
| 3-tap conv history (`LayerGpu::record_hist_step`) | 12 | **576** | 2 in-buffer moves + 1 insert, x4 buffers |
| history in (`sh`/`extra` -> `hist_*`) | 4 | ~96 | only shared/slot visits |
| prev / block_out / history out | 2-6 | ~120 | |
| head state staging | 5 | 5 | **dead**: `head.mix` is bound to the real buffers |
| x0 + logits + idx + counters | 4 | 4 | |

Two of these are pure gather-by-construction and disappear without touching
arithmetic:

- The depth-mix and FFN-mix staging existed only because the per-visit mix
  used `depth_mix.comp` (one state buffer). `depth_mix_rows.comp` takes five
  separate bindings and computes the identical reduction in the identical
  order, so binding the real sources removes ~408 copies.
- `record_hist_step` issued two *overlapping* copies inside one buffer
  (`h, rb -> h, 2rb`, then `h, 0 -> h, rb`), which is undefined behaviour for
  `vkCmdCopyBuffer`. One workgroup per buffer, load both old rows into
  registers, barrier, write rows 1/2 and the new row: 12 commands -> 4
  dispatches, and the aliasing becomes defined.
- The remaining per-visit copies (history in, prev, block_out, history out) are
  independent ranges over <=6 source and <=6 destination buffers; one
  `copy_ranges` dispatch per group replaces them.

## Measured after each step

All raw logs in `results/raw/decode/`. Protocol: real `srv30` 499,995-key
checkpoint, 23-token question, greedy sampling disabled (temp 0.6, seed fixed),
`--skip-fast-check`.

### Baseline, clean HEAD in a git worktree, same protocol

| run | decode | tok/s | p50 | p95 |
|---|---:|---:|---:|---:|
| `w1-base-decode` (1 q) | 64 | 12.827 | 65.9 | 67.8 |
| `e2e-nohash` (3 q, 256) | 768 | **13.13 / 13.23 / 13.00** | 65 / 65 / 66 | 68 / 67 / 69 |

The three-question protocol reproduces the recorded 13.26/13.31/13.30 within
run-to-run spread, so 13.1-13.3 is the current number and the baseline is sound.

### 1. Head: 2.190 ms in graph. Gate <= 2 ms: kernel met (1.78), phase not (2.19).

| measure | ms | source |
|---|---:|---|
| gemv hot | 1.780 | `w1-bench-head.err` |
| gemv after 128 MB L2 flush | 1.799 (+0.02) | `w1-bench-head.err` |
| mix + norm + softcap + argmax | 0.227 | `w1-bench-head.err` |
| 5 state copies + 2 barriers | ~0.18 | residual |
| **in-graph marginal (`--bench-rpt`)** | **2.190** | `w1-bench-rpt.err` |
| v2 scale-hoist + padded x | 2.026 (exact) | `head2-v123.txt` |
| v3 4-wide row unroll | 2.054 (exact) | `head2-v123.txt` |

### 4. Copies: 1195 -> ~270 commands, bit-identical, 0.0 ms.

64 tokens, same seed: all 64 per-token FNV hashes of the 200,058-float logit
vector are identical, all 64 answer ids identical, cold/miss counts identical.
4.912 s vs 4.885 s (12.827 vs 12.897 tok/s): +0.55%, noise.

### End to end, same protocol as the 13.30 baseline

**13.13 / 13.23 / 13.00 tok/s, p50 65-66 ms** (`e2e-nohash.err`). Unchanged.
Two of the four projected wins were phantoms; the two real ones (-2.5 padding,
-1.1 scores) are byte cuts that are not landed here.

Projection from the measured graph, not a claim:
65 - 0.4 (head to floor) - 2.5 (72 B KV) - 1.1 (packed f16 scores) - 0.0 (copies)
= **61 ms = 16.4 tok/s** [A].

## Appendix: the per-visit copy set after batching

`make_visits()` fixes 48 visits: 6 prelude, 3 passes x 12 core, 6 postlude. The
static copy sets are (ranges per dispatch, all independent - no destination is
another range's source):

| visit kind | count | pre | post | hist |
|---|---:|---:|---:|---:|
| prelude 0-4 | 5 | 0 | 1 | 4 |
| prelude 5 | 1 | 0 | 2 | 4 |
| core pass0, il 7-16 | 10 | 0 | 1 | 4 |
| core pass0, il 11/17 | 2 | 4 | 4 | 4 |
| core pass0, il 6 | 1 | 1 | 1 | 4 |
| core pass1/2, shared (11/17) | 4 | 4 | 2 | 4 |
| core pass1/2, slot | 20 | 4 | 5 | 4 |
| postlude 18-23 | 6 | 0-1 | 1 | 4 |

Total per token: 28 pre dispatches, 48 post, 192 hist, 4 misc = **268
commands**, down from 1195 copy commands + 408 staging copies. The largest
dispatch carries 5 ranges (6 slots is the push-constant ceiling).

