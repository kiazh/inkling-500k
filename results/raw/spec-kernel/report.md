# k=4 verify pass: what 299 ms → 80–100 ms would take

Status: CPU-only analysis, 2026-12-03. No GPU run, no build, no source edit.
Every number is labelled **[M]** measured (raw log or code count), **[P]** projected
from measured per-term rates, or **[A]** arithmetic from bytes/FLOPs/hardware.
Sources are listed in §10.

## 0. Answer in one page

**The arithmetic is possible; the current kernel family is not close, and the gap
is not bytes and not ALU.**

- The pass moves 13.64 GB and does ~238 GFLOP in 299.3 ms = **45.6 GB/s and
  0.80 TFLOP/s**, i.e. **14% of the 320 GB/s and 7% of the 11.5 TFLOP/s** [A].
  No roofline explains 299 ms. It is 3,560 small dispatches and 2,995 barriers
  running one after another at low occupancy.
- Four-row batching *does* amortize bytes: dense 1.70 GB once (not 4×), head
  0.246 GB once, KV read once (the exact score plane adds 3.07 GB), experts
  3.44 → 2.07 GB with the union. The exact graph is 12.26 GB/pass = **3.07 GB/token
  vs 8.89 GB/token at m=1, a 2.9× byte win** [A]. The pass gets **zero** of it,
  because at 45 GB/s the weight read was never the binding resource.
- The exact-attention premium is only **+2.86 GB (+9–12 ms)** over the fused
  online kernel [A]. The rest of the 110.5 ms attention term is kernel shape
  (74 GB/s vs the m=1 two-pass's 240 GB/s) [M]/[A]. **Exactness is not what makes
  the pass 299 ms.**
- Exact floor **85–100 ms**, realistic **90–100 ms**, not 80. Composition: attention 33–36,
  dense 10–12, experts 13–18, head 2.2–2.5, FFN control 12 (exactness-locked),
  prelude/copies/barriers 15–20 (§5). 80 ms needs one of the 12 ms control block
  or a ≤30 ms attention, i.e. one exactness/baseline compromise or one more
  representation change.
- **40–50 tok/s is a separate gate.** 4 tokens/pass at 80–100 ms needs A = 3.0.
  The measured acceptance is A = 0.46 (1.46 tokens/pass), which gives **18.3 tok/s
  at 80 ms and 14.6 tok/s at 100 ms — 100 ms is exactly break-even with today's
  m=1** [M]/[A]. Kernel work alone cannot produce 40 tok/s.
- int8 dp4a is **irrelevant twice over**: the verify pass must be bit-exact to an
  FP32 GEMV, so integer arithmetic is forbidden; and even if allowed, the graph
  is at 17.4 FLOP/B against a 36 FLOP/B ridge point, so doubling ALU buys nothing.

## 1. The measured 299.3 ms, split by the ablation arms

The arms are from `results/raw/spec-verify/breakdown3.log` (full 458.4 ms p50,
before the exact two-pass attention landed). The attention fix moved only the
attention term: the post-fix full pass is 299.3 ms [M] and `299.3 − 110.5 = 188.8`
is exactly the measured `no-attn` arm, so the non-attention body is unchanged by
that fix [M]/[A].

| term | ms | tag | evidence |
|---|---:|---|---|
| attention (8 global + 40 SWA) | **110.5** | M | `299.3 − 188.8` (`breakdown3.log:38,40`; `exact4b.log:356`) |
| experts (4 rows sequential, no union) | **30.2** | M | `458.4 − 428.2` (`breakdown3.log:38,41`) |
| head (mix + norm + 246 MB head + softcap + argmax) | **7.5** | M | head-only arm (`breakdown3.log:39`) |
| pre (norms, q/k/v/rel/sink/gate, headrot, conv, append) | **≤32.0** | M | `458.4 − 426.4` (`breakdown3.log:43`). Producer-removal arm, so a bound: with `pre` gone attention reads stale q/k/v. |
| FFN control (3 control groups + j=3 on the old path) | **12.0** | P | design term, unchanged at m=4 (`spec-verify.md:166`); no `A_CTRL` arm exists in `spec_breakdown` (`serve-500k.rs:4333-4335`) |
| residual: o, post conv/add, router, depth/FFN mix, ffnpost, hist captures, 1,878 copies, 2,995 barriers | **107.1** | A | `299.3 −` the rows above |

Sum: 110.5 + 30.2 + 7.5 + 32.0 + 12.0 + 107.1 = 299.3.

Honest caveats:

1. **The arms do not close.** 107.1 ms (36% of the pass) is not covered by any
   ablation in the tree. The m=1 versions of those same items (o 2.0, copies 3.3,
   residual 2.2, post/mix/ffnpost ~5) sum to ~14 ms, so the residual is ~7× its
   m=1 counterpart. It cannot be bytes: the whole pass only moves 13.64 GB, and
   107 ms at the achieved 45 GB/s would be 4.9 GB of *extra* traffic that does
   not exist in the graph. It is serialization, not data.
2. `no-post` (472.5) and `no-ffnpost` (512.0) are **slower** than full, and
   `no-router` (461.2) / `no-copies` (462.8) are slower than full. Those arms
   leave consumers reading stale buffers, so they are not usable as deltas. Only
   the arms that remove a consumer (`no-attn`, `no-experts`, `head-only`) are
   trusted here.
3. The 299.3 ms run is 63 passes with A=0 throughout (`exact4b.log:358`,
   `tokens:` line). It is the pass, not the accept loop.

### 1.1 The pass is 4.0–4.5× one m=1 token, and every dispatch scales

`breakdown2.log:56` gives the m=1 token in the same session: 2,912 dispatches,
1,915 barriers, p50 75–77 ms. The canonical m=1 number is 67 ms / 14.45 tok/s
(`spec-verify.md:25`, `results/raw/token-bank51-verify.txt`).

| | m=1 token | k=4 pass | ratio |
|---|---:|---:|---:|
| ms | 75 (67 canonical) | 299.3 | 3.99 (4.47) |
| dispatches | 2,912 | 3,560 | 1.22 |
| barriers | 1,915 | 2,995 | 1.56 |
| copies | 89 | 1,878 | 21.1 |
| **µs per dispatch** | **25.8** | **84.1** | **3.26** |
| non-attention ms | 50.5 | 188.8 | 3.74 |
| attention ms | 24.5 | 110.5 | 4.51 |

The pass is 4× the token because **the dispatch count barely changed while the
work per dispatch went 4×**. That is the signature of an occupancy/latency-bound
kernel, not a bandwidth-bound one: if a kernel were byte-bound, 4 rows would ride
the same bytes for ~1× the time; instead the time tracks the arithmetic, which
quadrupled.

Per term against the m=1 design table (`spec-verify.md:165-172`):

| term | m=1 [M] | k=4 now | ratio | what the ratio means |
|---|---:|---:|---:|---|
| attention | 24.5 | 110.5 | 4.51 | 4 query dots at 74 GB/s; worse than 4× |
| dense+prelude | 11.9+0.7 | ≤32.0 | ≤2.5 | some byte sharing, still latency-bound |
| experts | 10.4 | 30.2 | 2.90 | 4× the bytes (3.44 GB) at a slightly better rate |
| control | 12.0 | 12.0 | 1.0 | latency-bound, does not scale at all |
| head | 2.0 | 7.5 | 3.75 | 4 dots on one 246 MB read, 33 GB/s |
| copies+residual | 5.5 | ~107 | ~19 | not attributable from the logs; see §1 caveat 1 |

## 2. Roofline: the pass uses 14% of the memory system and 7% of the ALU

Hardware (RX 6700, Navi 22): 36 CU × 64 FP32 lanes × 2 FLOP/FMA × 2.45 GHz =
**11.3 TFLOP/s**
(the project uses 11.5), **320 GB/s**, 80 MB Infinity Cache, 64 KB LDS/CU,
INT8 dot (`v_dot4_i32_i8`) at **2× FP32 ≈ 22.6 TOPS** (vendor peak ratio; RX 6700 XT
is 13.21 TFLOPS FP32 / 26.43 TOPS INT8). [A]

Graph totals for the exact pass:

| quantity | value | derivation |
|---|---:|---|
| bytes | **13.64 GB** now / **12.26 GB** with the union | dense 1.70 + experts 3.44 (2.07) + head 0.246 + K 2.56 + V 2.56 + scores 3.07 + SWA 0.05 [A] |
| MACs | **119 G MAC = 238 GFLOP** | dense 9.2 + experts 9.6 + head 1.85 + attention 98.3 [A] |
| arithmetic intensity | **17.4 FLOP/B** (union: 19.4) | 238 / 13.64 |
| machine ridge | **36 FLOP/B** | 11.5e12 / 320e9 |
| memory time at 320 GB/s | **42.6 ms** (38.3 union) | |
| ALU time at 11.5 TFLOP/s | **20.7 ms** | |
| **achieved** | **45.6 GB/s, 0.80 TFLOP/s** | 13.64/0.2993, 238/0.2993 |
| **fraction of peak** | **14.3% BW, 6.9% FLOP** | |

Consequences:

- The pass is memory-bound *in principle* (17.4 < 36) but is at 14% of memory
  peak, so the roofline is nowhere near binding. Even the current, un-unionized
  graph would be 42.6 ms at the memory roofline.
- The useful target number is **average effective bandwidth**, not a kernel
  rewrite in the abstract:
  - 80 ms over 12.26 GB = **153 GB/s** (1.3× the m=1 token's 119 GB/s average),
  - 100 ms = **123 GB/s** (≈ the m=1 token's own average).
  The card already demonstrates 240 GB/s (m=1 two-pass attention, 5.89 GB in
  24.5 ms) and 194 GB/s (m=1 o projection, 7.96 MB in 41 µs), so 123–153 GB/s
  average is not exotic. The current 45.6 GB/s is the anomaly.

## 3. Term-by-term arithmetic

For each term: bytes, ALU, the current effective rate, the floor at 320 GB/s and
at the rate the m=1 kernel already achieves, and whether a 4-token kernel can hit
the m=1 per-token cost.

### 3.1 Attention — 110.5 ms, 8.35 GB, 196.6 GFLOP

Bytes for the exact 4-row two-pass (`attn_scores4` → `attn_stats4` →
`attn_vsum4` → `attn_vsum4_reduce`):

| stream | GB | derivation |
|---|---:|---|
| K read | 2.56 | 500K keys × 8 KV heads × 80 B × 8 global layers |
| V read | 2.56 | same |
| score plane write | 1.54 | 4 rows × 24 heads × 500,317 × 4 B = 192.1 MB/layer × 8 |
| score plane read | 1.54 | `attn_vsum4` reads it once; stats are folded into pass A (`attn_scores.comp:3-8`) so there is **no** second score read |
| SWA + partials | 0.15 | 0.05 KV + 0.1 partials |
| **total** | **8.35** | |

ALU: QK + AV for 4 rows = 4 × 24.6 G MAC = **98.3 G MAC = 196.6 GFLOP** → 17.1 ms
at peak, 28.5 ms at 60% [A].

- Measured: 110.5 ms → **75.6 GB/s**. The m=1 two-pass does 5.89 GB in 24.5 ms =
  **240 GB/s** [M]. The 4-row kernel is at **31% of the m=1 kernel's efficiency**.
- Floor: 26.1 ms at 320 GB/s, **34.8 ms at 240 GB/s**.
- Is it ALU-bound? At m=1 efficiency, no: 34.8 ms of bytes vs 17–28 ms of ALU, so
  bytes still win, but the two are close. That is the crossover the design notes
  at k≈6 (`spec-verify.md:165`). At k=4 the attention term is a **memory problem
  with a 60–80% ALU overlap**, not an ALU wall.
- Exactness premium: the fused online kernel (`attn_fast_rows4`, already written,
  `Attn4::dispatch` keeps it for A/B but does not call it — `serve-500k.rs:3140-3145`)
  reads 5.23 GB KV + 0.1 GB partials = 5.33 GB, i.e. **2.86 GB / 9–12 ms less**.
  Everything else in the 110.5 − 35 = 75 ms gap is kernel shape, not the exact
  algorithm. This is the single most important number in the report.
- Global vs SWA split is **not measured**. Bounds: global ≥ 5.12/0.320 = 16 ms and
  ≤110.5; SWA ≤ 85 ms. 40 of 48 visits are SWA with a 1,024-key window and only
  0.05 GB of KV, so SWA is almost certainly a launch/latency term (40 visits ×
  `record_attn`). It must be split before any attention rewrite: add an `A_ATTNS`
  mask (the m=1 path already has the repeat knobs `R_ATTNG=8`, `R_ATTNS=40`,
  `serve-500k.rs:143`; the spec path calls both without `rn()`).

**Can 4 rows hit the m=1 per-token cost?** Bytes: yes — 8.35 GB for 4 tokens =
2.09 GB/token vs 5.89, a 2.8× win. Time: yes at 240 GB/s (34.8 ms/pass = 8.7
ms/token vs 24.5). Today: no (27.6 ms/token).

### 3.2 Dense (q/k/v/rel/sink/gate/o/router/loop) — ≤32 ms pre + ~4 ms o, 1.70 GB, 18.4 GFLOP

- 1.70 GB/pass regardless of k (the four rows share each weight read). ALU at
  m=4: 2.3e9 weights × 4 dots = 9.2 G MAC = **18.4 GFLOP → 1.6 ms at peak** — 1/7
  of the byte time, so the dots are free *if the kernel is at the byte roofline*.
- Current: the `pre` arm is ≤32 ms for ~0.78 GB of q/k/v/rel/sink/gate plus the
  prelude; that is **≤24 GB/s** on the dense bytes vs 143 GB/s at m=1
  (`spec-verify.md:168`). o is a separate 0.38 GB and should be ~4 ms at m=4
  (m=1: 41 µs × 48 = 2.0 ms at 194 GB/s) [P].
- Floor: 5.3 ms at 320 GB/s, **11.9 ms at the m=1 143 GB/s**, 8.5 ms at 200 GB/s.
- **Why it is slow (the concrete, checkable defect).** The default m=1 path is
  the old one-workgroup-per-row GEMV (`dense_mat` with `INKLING_DENSE_FAST`
  unset — `serve-500k.rs:1949-1958`), 64 threads/row and a 64-lane binary tree
  (`q6_k_gemv.comp:5,64`). For Q6_K/Q5_K/Q4_K at k=2304 the row is 9 blocks of
  256, so the loop `for (b = tid; b < 9; b += 64)` leaves **9 of 64 lanes active
  (14%)**. The rows4 kernel copied that shape verbatim
  (`q6_k_gemv_rows4.comp:49`) and multiplied the per-lane work by 4. Four rows ×
  one ninth of the lanes = 4× time, 1× bytes. Q8_0 has 72 blocks, so it fills 64
  lanes and is the only dense kernel that behaves (1.125 blocks/lane).
- **Can 4 rows hit the m=1 per-token cost?** Yes, and it is the easiest win:
  keep the exact 64-lane tree but pack **7 weight rows per 64-thread workgroup**
  (7 × 9 = 63 active lanes) for the 9-block K-quants, 5 rows for the 12-block
  k=3072 o. Row *j*'s tree is unchanged: its 9 live leaves sit in a 64-float
  shared array padded with zeros exactly as today, and the seven trees run
  sequentially (7 × 6 steps) while the accumulate phase uses 63/64 lanes. The
  grid drops from `n_rows` to `n_rows/7`; x is staged once per group.
  Expected: pre 32 → 10–12 ms; o ~4 ms [P].
  This is the only dense change that does **not** require re-baselining the m=1
  path. (Switching the m=1 path to `INKLING_DENSE_FAST=1` would allow a 28-row
  shape but is a QA/baseline change, `serve-500k.rs:1945-1949`.)

Per-weight check (the "q4 dequant + dot per weight at m=4" question):

| format | B/weight | dequant ops/weight | dots/weight at m=4 | FLOP/B at m=4 |
|---|---:|---:|---:|---:|
| q4_k | 0.5625 | ~2 (nibble unpack, scale/min) | 4 FMA | 14.2 |
| q6_k | 0.828 | ~3 | 4 FMA | 9.7 |
| q8_0 | 1.125 | ~1.5 | 4 FMA | 7.1 |

All are below the 36 FLOP/B ridge, so all are memory-bound **at full bandwidth**.
The instruction count is not the wall: q4_k rows4 is ~9 lane-ops per weight for
4 rows = 2.3e9 × 9 / 32 lanes ≈ 647 M wave-instructions ≈ 1.8 ms at the card's
issue rate [A]. The wall is 9/64 lanes and memory latency.

### 3.3 Experts — 30.2 ms now, 2.07 GB union, 19.2 GFLOP

- Current schedule: 4 rows × 48 FFN visits × 2 dispatches (gu, dn) = **384 GEMVs**
  and 4 slot/gather/copy groups; it reads 4 × 0.86 = **3.44 GB** [M]/[A].
  Measured 30.2 ms = **114 GB/s** — better than the m=1 expert rate (~83 GB/s
  from 0.86 GB / 10.4 ms), because four rows hide latency.
- Union: 19.29 distinct experts of 32 (p95 25, max 31), **2.07 GB, 96 dispatches**
  (`spec-verify.md:112-127`) [M]. At the current 114 GB/s = **18.2 ms**; at the
  m=1 gu rate (176 GB/s) = 11.8 ms; the design projects 13–16 ms. Take **13–18 ms**.
- ALU: 4 rows × 0.86 GB at ~0.32 B/weight ≈ 10.75 G MAC = 21.5 GFLOP → 1.9 ms [A].
  Memory-bound.
- Barrier count: 1,536 of the pass's 2,995 barriers belong to the expert schedule
  (4 rows × 48 FFN visits × 8 barriers: slot, gather, gu, situ, dn, wsum, copy)
  [A from `serve-500k.rs:3573-3625`].
- **Can 4 rows hit the m=1 per-token cost?** Bytes: 2.07 vs 4 × 0.86 = 3.44, a
  **1.66×** saving, not 4×, because the union is only 60% distinct. Time: 13–18
  vs 4 × 7.6 = 30, a **1.7–2.3×** saving. This is the one term where the union's
  byte saving is the whole win; it cannot reach 1× m=1/token.
- The union kernel is not written (design only). The cold-traffic hypothesis is
  dead: `exact4b.log:359` measures 12.2 MB/pass cold, not the 177 MB of the
  first stage run. The expert term is dispatch + hot-byte bound, not host-store
  bound.

### 3.4 Head — 7.5 ms head-only, 0.246 GB, 3.7 GFLOP

- 246 MB read once for 4 logit rows = 0.246 GB/pass; 1.85 G MAC = 3.7 GFLOP →
  0.32 ms [A]. Measured 7.5 ms → **33 GB/s**. The m=1 head alone is 246 MB in
  2.2 ms = **111 GB/s** (`m1-audit.md:103`).
- Floor: 0.77 ms at 320, **2.2 ms at 111 GB/s**. The head-only arm also contains
  depth mix + rms + softcap + argmax, so 2.2–2.5 ms is the fair target [P].
- `iq4xs_head_rows4` uses 8 rows per workgroup and 4 accumulators
  (`serve-500k.rs:3808-3811`); 4× the dequant/dot on the same bytes. At 111 GB/s
  this is a 3.4× win over today.
- **Can 4 rows hit m=1 per-token cost?** Bytes: yes, exactly 1× (0.246 GB for 4
  tokens). Time: 2.2 ms/pass = 0.55 ms/token vs 2.0 — a 3.6× win.

### 3.5 FFN control — 12.0 ms, ~0.11 GB, 0.1 GFLOP

- 24 loop-layer visits × 4 single-workgroup 64×2304 GEMMs at **356.5 µs/visit =
  8.56 ms**, plus the j=0..2 control groups (~1.9 ms) and their barriers
  (`spec-verify.md:166`, `m1-audit.md:25-27, 97`).
- Bytes: 24 × 4 × 0.59 MB ≈ 57 MB → 0.18 ms at 320 GB/s. ALU ≈ 0.01 ms. **The 12 ms
  is 60× the byte floor; it is pure launch/latency.**
- It is **exactness-locked**: the fast control path exists (`record_ctrl_v4`, and
  `INKLING_FAST_FFNCTRL` switches j=3 to it) but it is not bit-identical to the
  default m=1 control, and `spec-verify-impl.md:47-51` keeps j=3 on the old path
  on purpose. Removing the 8.56 ms means re-baselining the m=1 path, which is a
  QA decision, not a kernel optimization.
- **Can 4 rows hit m=1 per-token cost?** It already does (1×), because it does not
  scale with rows. It cannot improve without the baseline change.

### 3.6 Prelude, copies, barriers — 15–20 ms [P]

- 1,878 copies/pass vs 89/token at m=1. The measured copy cost is 1.52 µs
  (`exact4b.log:357`: 552 repair copies in 0.84 ms), so copies are ~2.9 ms, not
  the missing 100 ms. 2,995 barriers at the measured 3.7 µs floor
  (`bar-cut.md:241`, `autonomous-log.md:7011`) = 11.1 ms if fully serialized, but
  most are already inside the term times.
- 1,020 of the copies are history snapshot/capture/repair (184 sites × 7 rows,
  8.57 MB arena) and can be batched with `copy_ranges` (6 ranges/dispatch) to
  ~320 dispatches (`spec-verify-impl.md:111-119`).
- The m=1 equivalent of everything not in §3.1–3.5 is ~14 ms (67 − 24.5 − 11.9 −
  10.4 − 2.0 − 12.0 + copies/norms/residual = 14.2, `spec-verify.md:165-172`).
  At m=4 with the same dispatch count and 4 rows it should be 15–20 ms [P].

## 4. Exactness: what it forbids and what it actually costs

The measured fact: with the exact two-pass global attention in place, the pass
still has **97 argmax mismatches in 256 rows** (`exact4b.log` tail), and the first
named divergence before the fix was `dattn row 3 max_abs 1.049e-5` at visit 0
(`stage9.log:46`), with rows 0–3 all at 6.2e-6…1.05e-5 in the visit-0 table
(`stage9.log:44`). A 1e-5 change in `dattn` flips MoE routes; a route flip changes
the FFN and the logits by O(1) (the final logit rows differ by max_abs 5-13, cos
0.93-0.99 — `exact4b.log` tail). So the verify pass is **bit-exact or it is not a
verify pass**. [M]

What that forbids:

1. **int8 dp4a, fp16 accumulation, reassociation, online softmax** — all change
   the per-row sum. The pass must reproduce the default m=1 kernels' expression
   order per row. Row-parallel accumulators are allowed (each row's order is
   untouched); changing the dot is not.
2. That is why the rows4 kernels were built as "one weight read, four
   accumulators, same tree" (`spec-verify-impl.md:41`) — the right idea.
3. The m=1 default is the old 64-thread one-WG-per-row GEMV (not
   `INKLING_DENSE_FAST`), so the rows4 64-lane tree is the correct tree. Any
   occupancy fix must keep that tree (pack rows, not re-split k).

What it does **not** cost:

- The exact two-pass attention is only **1.39× the fused kernel's bytes**
  (8.19 vs 5.33 GB) and **+9–12 ms** at equal kernel efficiency. The measured
  110.5 vs a 34.8 ms floor is a **kernel-shape** gap of 3.2×, not an exactness gap.
- Exactness does not prevent the dense row-packing fix, the expert union, or the
  control/copy batching.

Outstanding exactness risk (must be measured before trusting any pass time as a
"verify" time): the only valid attention A/B in the tree is **layer 0 (SWA) row 0,
max_abs 0.0, cos 1.0** (`ab2.log:40,46`; `ab1.log:40` has cos 0.0 and is a broken
reference). Layer 0 is SWA (`is_swa = il % 6 != 5`, `prefill-chain.rs:1225`), so
that A/B proves the SWA kernel's row 0, not the global two-pass. The 97
mismatches could be SWA rows 1–3 or a global layer; the visit-0 table's 1e-5 was
SWA. This is a measurement gap, not a conclusion — and it matters because a
fused-vs-exact attention swap would reintroduce a 1e-5 residual in 8 layers.

## 5. The target pass and why 80 is the edge, 100 is comfortable

Use each term's **already-measured m=1 rate** as the achievable rate for a
correctly shaped 4-row kernel:

| term | target ms | implied GB/s | basis |
|---|---:|---:|---|
| attention exact (8.35 GB) | **33–36** | 232–253 | m=1 two-pass 240 GB/s [M] |
| dense (1.70 GB) | **10–12** | 142–170 | m=1 143 GB/s; row-packed exact [P] |
| experts union (2.07 GB) | **13–18** | 115–159 | current 114, design 138 [M]/[P] |
| head (0.246 GB) | **2.2–2.5** | 98–112 | m=1 111 GB/s [M] |
| FFN control | **12** | latency | exactness-locked [P] |
| prelude + copies + barriers | **15–20** | latency | m=1 14.2, 1.1–1.4× [P] |
| **total** | **85–100** | 123–144 | |

Cross-checks:

- 12.26 GB at 123 GB/s = 100 ms; at 153 GB/s = 80 ms. The m=1 token's own average
  is 119 GB/s, so **100 ms is "today's average bandwidth on 1.4× the bytes"**.
- 80 ms is 153 GB/s average, which needs every term at or above its m=1 rate and
  the 12 ms control block unchanged: 33 + 10 + 13 + 2.2 + 12 + 15 = 85.2. **80 is
  below the sum of the measured-rate floors** unless control drops to ~7 ms
  (baseline change) or attention hits 30 ms (fused, inexact).
- 100 ms has 15 ms of slack over the 85 ms floor: the 107 ms residual must fall
  to 15–20 ms (≈6×), and that is the hardest single assumption in the table. The
  residual is currently unattributed, so it may contain one kernel that does not
  want to shrink; §8 experiment 3 exists to find out before the rewrite.

So: **90–100 ms is the realistic exact target; 80 ms is reachable only with one
of the two exactness/baseline compromises.** The user's 80–100 band is correct at
its upper half and optimistic at its lower half.

Sanity check against the design's own table: it projected 73 ms with fused
attention 23–28, experts 13–16, dense 11.9, control 12, head 2.5–4, copies 3.3,
norms 0.9, residual 2.2 (`spec-verify.md:165-173`). Replace fused 23–28 with exact
33–36 (+10) and add the prelude reality (+8–12) and the design number becomes
~91–98 ms. The exact pass is *the design table plus the score plane plus the
prelude*, which is exactly the 85–100 above.

## 6. The throughput arithmetic (separate from the kernel gate)

4 tokens/pass is the all-drafts-accepted case (A = 3). At the measured acceptance
A = 0.46 → 1.46 tokens/pass (`spec-verify.md:31-33`, `scripts/spec-accept.py`):

| pass ms | tok/s at A=0.46 | tok/s at A=2.2 (3.2/pass) | tok/s at A=3 (4/pass) |
|---:|---:|---:|---:|
| 299.3 | 4.9 | 10.7 | 13.4 |
| 100 | 14.6 | 32.0 | 40.0 |
| 90 | 16.2 | 35.6 | 44.4 |
| 80 | 18.3 | 40.0 | 50.0 |
| 73 | 20.0 | 43.8 | 54.8 |

- **100 ms at the measured acceptance is exactly break-even with the 14.45 tok/s
  m=1 baseline** (1.46/0.100 = 14.6). 80 ms is a 1.27× win, not 3.5×.
- 40–50 tok/s at 80–100 ms requires **A = 2.2–3.0**, i.e. 3.2–4.0 tokens/pass.
  The measured suffix-drafter family gives 1.46 (oracle 1.73, `spec-verify.md:441`).
  A perfect greedy oracle would give 4 by construction, but no such drafter exists
  in the tree (`spec-verify-impl.md:209-215`: only the stub and the oracle exist).
- Therefore the 40–50 tok/s headline is **conditional on a drafter that does not
  exist yet**, not on the kernel. The kernel gate should be stated as
  "pass ≤ 100 ms" (break-even at today's acceptance) and "≤ 80 ms" (1.27×), not
  "80–100 ms = 40–50 tok/s".

## 7. Blockers, ranked by what they cost the pass

| rank | blocker | cost now | headroom [P] | how |
|---|---|---:|---:|---|
| 1 | attention kernel shape (74 vs 240 GB/s) | 110.5 | ~75 ms | 4-row scores/vsum tile at the m=1 rate; or the score-plane-free recompute variant (7.68 GB, +49 GFLOP) |
| 2 | unattributed residual (o/post/router/mix/copies/barriers) | 107.1 | ~85 ms | instrument first (`A_CTRL/A_POST/A_ROUTER/A_MIX` arms + per-visit slope); then batch copies, fuse elementwise stages |
| 3 | dense K-quant kernels: 9/64 lanes | ≤32 pre | ~20 ms | 7 weight rows per 64-thread WG, same tree |
| 4 | expert schedule: 384 GEMVs, 3.44 GB | 30.2 | ~14 ms | union kernel (2.07 GB, 96 dispatches) |
| 5 | head at 33 GB/s | 7.5 | ~5 ms | 8-row head tile at 111 GB/s |
| 6 | FFN control latency | 12.0 | 0 (locked) | re-baseline only |
| 7 | exactness (97 mismatches) | — | — | must be 0 before any of the above counts as a verify pass |

The order matters: fixing 1–5 without 7 produces a fast pass that is not a verify
pass. Fixing 7 alone leaves 299 ms. They are independent tracks.

## 8. Smallest first experiment

**One measurement, no new kernel: split the attention term and price the exact
path.** `Attn4::dispatch` already contains the fused split-K kernel and does not
call it (`serve-500k.rs:3140-3145`, "kept for A/B"). It is a one-line environment
switch, one GPU run, and it decides the largest single number in the report.

Procedure:

1. Add `INKLING_SPEC_ATTN_FUSED=1` to dispatch `p_layer` + `p_comb` instead of
   `tp` (a few lines), and add `A_ATTNS` so the 40 SWA visits can be ablated
   separately (the m=1 path already has `R_ATTNS=40`).
2. Run `--spec-run 8` three times at 500K: full, `no-attn`, `no-SWA-attn`.
   Record pass p50 and the three attention deltas.
3. Run `--spec-stage 1` once **with the exact kernel** to find the first visit
   and row where `dattn` is nonzero (that localizes the 97 mismatches); repeat
   with the fused kernel only to confirm the expected ~1e-5 residual.

Pass/fail:

- Fused global attention ≤ 35 ms and exact global attention ≤ 45 ms → the exact
  path is compatible with an 85–100 ms pass; proceed to the dense row-packing
  (experiment 2) and the expert union (experiment 3).
- Both > 60 ms → the attention kernel shape, not the score plane, is the wall;
  the next move is the 4-row scores/vsum tile at the m=1 rate. The exact
  score-plane-free alternative is a stats-only K pass followed by a
  scores+AV recompute (7.68 GB, no 192 MB plane, +49 GFLOP for the second QK) —
  exact because the recomputed scores are bit-identical, but only ~0.5 GB cheaper.
- Exact-kernel `dattn` max_abs ≠ 0 at any visit row → the 97 mismatches are
  localized before any performance work is trusted.

Why this and not the dense kernel: attention is 110.5 ms (37% of the pass) and has
an already-written alternative; the dense defect (9/64 lanes) is proven by code
inspection and can be fixed next with the same A/B harness. The attention
measurement is the one that decides whether 80–100 ms is reachable *with
exactness*, which is the actual question.

Cheapest follow-ups, in order:

1. **Dense row-packing**: change `q6_k_gemv_rows4` to 7 weight rows per 64-thread
   WG (63 active lanes), keep the 64-lane tree per row, stage x once. Gate: one
   q projection at m=4 ≤ 1.3× the m=1 q time; `pre` arm ≤ 14 ms.
2. **Expert union**: pair table (row, expert), one weight read per distinct
   expert, 4 x-rows, 96 dispatches. Gate: experts ≤ 18 ms and cold ≤ 20 MB/pass.
3. **Instrument the residual**: add `A_CTRL`, `A_POST`, `A_ROUTER`, `A_MIX`,
   `A_FFNCTRL` to `spec_breakdown` (`serve-500k.rs:4333-4335`) and run one pass.
   Gate: the 107 ms is attributed to named terms before any of them is rewritten.

## 9. What not to do

- **int8 dp4a**: forbidden by exactness, and the graph is at 17.4 FLOP/B vs a
  36 FLOP/B ridge, so even a free 2× ALU would not move the pass. It would only
  matter with a smaller weight representation (a model change, not a kernel).
- **k=8 instead of k=4**: the KV read is shared, but the exact score plane grows
  linearly with k (3.07 → 6.14 GB) and the attention ALU doubles (196 → 393 GFLOP
  → 34 ms at peak). Per token the pass gets cheaper, per pass it gets slower and
  the acceptance problem gets worse. Not the first move.
- **Fused online attention without re-baselining**: it is 9–12 ms cheaper but
  reintroduces the 1e-5 residual in 8 layers, which is exactly the 97-mismatch
  failure. Only valid if G1 is re-baselined, which changes the product contract.
- **Tuning the current rows4 GEMV shapes**: adding ILP or unrolling inside the
  9-active-lane kernel cannot exceed 9/64 of the machine. Pack rows.

## 10. Evidence index

Raw logs (all in `results/raw/spec-verify/`):

- `breakdown3.log:38-46` — full 458.4, head-only 7.5, no-attn 188.8, no-experts
  428.2, no-pre 426.4, and the four non-additive arms (no-post 472.5,
  no-ffnpost 512.0, no-router 461.2, no-copies 462.8).
- `exact4b.log:356-359` — post-fix pass 299.3 ms p50, 3,560 dispatches, 2,995
  barriers, 1,878 copies, 12.2 MB/pass expert cold, 97 mismatches.
- `exact4.log:356-363` — the same pass at 299.9 with 20.4 MB/pass cold (cold is
  not the term).
- `ab2.log:40,46,53-56` — the only valid attention A/B: layer 0 (SWA) row 0,
  max_abs 0.0, cos 1.0.
- `ab1.log:40` — cos 0.0, broken reference; do not cite the max_abs.
- `stage9.log:44,46` — visit-0 table with `dattn` 6.2e-6…1.05e-5; first
  divergence row 3 at 1.049e-5.
- `breakdown2.log:56` — m=1 75–77 ms, 2,912 dispatches, 1,915 barriers, 89 copies.
- `stage10.log:33-35` — `spec two-pass4: scores 192.0 MB`, split-K partials 48.9 MB.

Docs:

- `docs/spec-verify.md:25-36` (baseline and acceptance), `:112-127` (union
  19.29/32, 2.07 GB), `:145-173` (m=1 vs k=4 term table, 73 ms projection),
  `:432-455` (acceptance A=0.46, oracle 1.73).
- `docs/spec-verify-impl.md:19-22` (union missing, 384 GEMVs), `:41-45`
  (bit-identical rows4 kernel claim), `:47-51` (j=3 control stays on the old
  path), `:111-119` (1,020 copies, 8.57 MB arena), `:209-215` (no real drafter),
  `:336-340` (cold is not the term).
- `docs/m1-audit.md:87-103` (per-occurrence m=1 slopes: q 61–65 µs, gate 62, o 41,
  gu 101.5, dn 67.3, head 2,209 µs), `:25-27` (control 356.5 µs/visit).
- `docs/bar-cut.md:241`, `docs/autonomous-log.md:7011` — 3.7 µs/barrier floor.
- `docs/attn-bytes-audit.md` — m=1 attention 24.2–26.2 ms at 228–247 GB/s.

Code (worktree `C:\Users\kiash\inkling-500k-wt\spec\rust-engine`):

- `src/bin/serve-500k.rs:2940-2957` `rows4_mat` / `dmat4`; `:2970-3000`
  `build_dense4`; `:3082-3117` `Tp4::dispatch` (4-kernel exact path);
  `:3140-3145` `Attn4::dispatch` hardcodes the two-pass, fused kept for A/B;
  `:3573-3625` `record_experts4` (4 sequential rows); `:3628-3769`
  `record_visit_spec`; `:3808-3811` `iq4xs_head_rows4` grid.
- `src/bin/serve-500k.rs:1941-1958` (m=1 `dense_mat` defaults to the old
  one-WG-per-row kernel), `:4333-4335` (the 9 ablation arms — no A_CTRL/A_POST).
- `src/bin/prefill-chain.rs:1225-1226` (`is_swa = il % 6 != 5`, `nq`),
  `:2475-2508` `make_visits` (48 visits, 8 global).
- `shaders/q6_k_gemv_rows4.comp:49` (`b = tid; b < 9` → 9/64 lanes),
  `q8_0_gemv_rows4.comp:49` (72 blocks → full lanes),
  `q6_k_gemv.comp:5,64` (m=1 default: 64 threads, 64-lane tree),
  `q4k_gemv_rows4.comp:44-75` (per-weight dequant + 4-row FMA).
- `shaders/attn_scores.comp:3-8` (block stats folded into pass A, no second
  score read), `attn_vsum.comp:25,50-113` (score read + 8-key AV unroll),
  `attn_fast_rows4.comp:47-48,114-164` (fused 4-query online kernel, 520-float
  partials).

Hardware constants are vendor spec (RDNA2: 36 CU, 2.45 GHz, 320 GB/s, INT8 2×
FP32); everything derived from them is tagged [A].
