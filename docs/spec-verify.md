# m=k speculative verification at 500K: design, cost, acceptance, gates

Status: CPU/source only, 2026-11-30. No GPU binary was launched (serve-500k,
prefill-chain, cargo, and every GPU tool stayed closed; the card is held).
Three new CPU measurements are reported here (expert union, bank slot pressure,
offline acceptance); everything else is code reading plus arithmetic on a
measured number. Every figure is tagged:

- **[M]** measured (raw artifact cited).
- **[A]** arithmetic from the code plus a measured time or rate.
- **[P]** projected from a measured term; falsifiable by the gate named.

The one-sentence result: **the k=4 pass costs ~73 ms [P], not 55-60, and the
measured yield is 1.46 tokens per pass [M], so this design runs at ~20 tok/s.
50 tok/s needs A >= 2.65, and a cheating selector over the whole 500K context
reaches only 1.73 [M]. The pass is a 1.3-1.5x multiplier, not a 3.5x one; the
drafter, not the kernel, is the binding constraint.**

---

## 0. Numbers first

| quantity | value | tag |
|---|---|---|
| m=1 decode, srv30, 499,995 ctx, greedy | **67 ms / 14.45 tok/s**, p50 | [M] `results/raw/token-bank51-verify.txt` |
| k=4 verify pass, one command buffer, srv30 KV | **73 ms** (range 69-78) | [P] term table, §1.3 |
| weight bytes per m=1 token | 2.81 GB (dense 1.70 + experts 0.86 + head 0.25) | [M] `docs/plan-50.md` |
| KV bytes per m=1 token | 5.12 GB global (8 visits x 640 MB) + 0.05 GB SWA | [A] from cache stride |
| k=4 weight bytes (dense + experts + head) | 4.02 GB = 1.43x one token, 0.36x four tokens | [A]/[M] |
| k=4 expert union per visit | 19.29 of 32 possible (p95 25, max 31) | [M] §1.2 |
| mean accepted drafts, k=4, n=2 most-recent suffix | **0.46** (QA generated text), 0.20 (War and Peace prose) | [M] §3.4 |
| tokens per k=4 pass, realistic | **1.46** (QA), 1.20 (prose) | [M] |
| tokens per k=4 pass, cheating oracle | **1.73** (QA), 1.63 (prose) | [M] |
| e2e at 73 ms and A=0.46 | **20.0 tok/s** (1.39x) | [P] |
| A needed for 50 tok/s at 73 ms | **2.65** (3.65 tokens/pass) | [A] |
| break-even A at 73 ms | **0.090** | [A] |

Two things follow immediately.

1. At A=0 the k=4 pass *loses* to plain decode (73 > 67 ms). The pass must land
   under 67 ms for the zero-acceptance floor to hold, and under ~60 ms for the
   A=0 case to be a win at all. The plan's 55-60 ms is achievable only by
   removing ~13-18 ms of term time that no queued lever contains.
2. Even if the pass became free of everything but attention and the weights, A
   is what decides the result. A 50 tok/s claim is a claim about the drafter,
   and the drafter's measured ceiling is 1.73.

---

## 1. What a k=4 forward at pos 499,995 costs

### 1.1 The graph must be serve-500k's, not prefill-chain's `run_chunk`

This is the first thing to settle because it decides the answer to "are the
weights read once".

`prefill-chain::run_chunk` is not a batched decode path. It is a chunk-migration
path with two properties that are fatal at m=4:

- **Per-chunk expert re-upload.** For a 24-layer chain the host keeps one
  layer's packed gate/up + down (max 223 + 191 MB) in one shared staging pair
  and uploads it before that layer's FFN (`prefill-chain.rs:1347`, M4 section of
  `docs/prefill-chain.md`). The measured cost is **11.2 s per 16K chunk
  (7.2 GB at ~0.65 GB/s)**, and the 48-visit 500K run shows it: wall 9,103 s vs
  GPU sum 8,502 s, i.e. ~600 s of streaming over 31 chunks.
- **Per-chunk checkpoint.** Chunk 0 writes a 2,619 MB checkpoint (13.9-20.9 s at
  500K) and chunk 1 reloads it (`docs/prefill-chain.md`, 48-slot checkpoint).

So an m=4 pass issued as `run_chunk(m=4, q0=499995)` would re-upload the whole
expert set and write a 2.6 GB checkpoint for four tokens: **~11 s of streaming
plus ~14-21 s of checkpoint write, i.e. 20-30 s for one pass, ~300x the target**
[A from the two measured rates above]. The m=k path **cannot** read the weights
once through the prefill graph. It is not a kernel problem; the graph is a
migration graph. (Residency is selected by chain size: "the host keeps full
expert weights only for chains <= 2 GB" — the 4-layer path. The 24-layer 500K
chain is 7.56 GB of experts and does not qualify, `docs/prefill-chain.md` M4.)

The only host where the weight read is genuinely shared across k rows is
`serve-500k`'s one-command-buffer-per-token path with the resident bank:
3.56 GB pinned + 1.54 GB tail + a 4.0 GB host store, 5.10 GB of device budget
(`serve-500k.rs:1619 build_bank`, transcript "cache: hits 31879, misses 1529,
cold 3687 MB"). Every dense weight is VRAM-resident, so m=4 does not change the
bytes; only the number of dot products per loaded weight changes.

**Statement, exactly:** at 500K the prefill graph reloads per chunk (7.2 GB of
expert weights at 0.65 GB/s, plus a 2.6 GB checkpoint write), so it cannot be
the verify path. The m=k path reads the weights once **only** inside
`record_token` with `m=k`, and there the weights are read once **for the dense
and head terms, and 2.41x once for the experts** (routing is per token).

### 1.2 What is read once, measured

Dense and head: the *bytes* are read once at any m <= 64, but the *parallelism*
does not come for free. `prefill_gemm.comp` tiles **128 rows x 64 tokens** per
workgroup (`row0 = wg.x*128`, `tok0 = wg.y*64`, `:87-88`), so its grid is
`(N/128, m/64)`. At m=4 that is `(24, 1)` = **24 workgroups** for a 3072-row
matrix — the exact failure class `docs/m1-audit.md` documents ("a matmul kernel
tiled for the 64-row prefill tile dispatched with m=1 ... runs in one or a
handful of workgroups at ~16 GB/s"). So the m=k path must **not** reuse
`prefill_gemm` for the dense term.

What it should use is the m=1 GEMV shape with 4 accumulators: one workgroup per
28 rows (110 WGs for 3072 rows), each weight loaded once and dotted against the
four x-rows (`acc0..acc3 = dot(w_row, x + j*x_stride)`). That keeps the WGs and
the 240 GB/s hot / ~140 GB/s cold rate, and amortizes the weight read across 4
positions. It is a mechanical change to five kernels (`q8_0_gemv_warps`,
`q6/q5/q4_k_gemv_fast`, `iq3xxs_gemv`, `f32_gemv`) plus the six expert GEMVs.
The ALU check: 2.3e9 dense weights x 4 dots = 9e9 FMA, ~1.6 ms at the card's
11 TFLOP/s, well under the 11.9 ms memory time, so the extra dots hide [A].

Experts are not shared, because MoE routing is per token. The union of the four
tokens' top-8 per visit is the bytes that must be read. Measured on the real
route trace (`results/raw/expert-pin/baseline-sampled.trace`, 1,273 tokens x 48
visits x top-8, `scripts/spec-union.py`):

| k | union / (k*8) | union per visit (of 32) | expert bytes for the pass |
|---:|---:|---:|---:|
| 1 | 1.000 | 8.00 | 0.86 GB |
| 2 | 0.782 | 12.51 | 1.34 GB |
| 3 | 0.671 | 16.09 | 1.73 GB |
| **4** | **0.603** | **19.29** | **2.07 GB** |
| 6 | 0.510 | 24.50 | 2.63 GB |
| 8 | 0.455 | 29.09 | 3.13 GB |

[M] — 0.603 x 4 x 0.86 GB = 2.07 GB at k=4, i.e. 2.41x one token's expert bytes
for four positions. Four independent m=1 passes would read 3.44 GB; the verify
pass saves 1.37 GB by sharing the overlapping experts.

The same trace answers the bank question (`scripts/spec-union-slots.py`): the
tail is 26 slots per layer (`TAIL_SLOTS_DEFAULT = 26`, `serve-500k.rs:78`;
`n_slots = n_pin + tail_slots` per layer at `:1715`).

| k | union/visit mean | p95 | max | visits needing > 26 slots |
|---:|---:|---:|---:|---:|
| 2 | 12.51 | 15 | 16 | 0.0% |
| 3 | 16.09 | 21 | 24 | 0.0% |
| **4** | **19.29** | **25** | **31** | **2.5%** |
| 8 | 29.09 | 40 | 52 | 67.9% |

[M] So **k=4 needs no bank growth**: 97.5% of visits route a union that fits the
existing 26-slot tail, and the pinned set already covers the hot experts. k=8
breaks the bank (68% of visits over 26 slots), which is a second, independent
reason k=4 is the right point.

KV: a split-key attention kernel reads each 2,048-key chunk once and scores all
4 queries against it, so 5.12 GB is read once per pass. The current m=1 path
does **not** do that: `Attn2::dispatch` (`serve-500k.rs:517`) writes an
`NH x max_keys` score plane (24 x 500,000 x 4 = 48 MB) per visit, and
`docs/attn-bytes-audit.md` measures total attention traffic 5.971 GB + 0.111 GB
staging at 228-247 GB/s, 24.2-26.2 ms. Replicating that plane per query would
add 3 x 48 MB x 8 visits = 1.15 GB and lose the whole advantage. The k=4 path
must use the fused one-pass form (`dispatch_fused`, `serve-500k.rs:552`), which
reads K and V once and keeps the online softmax in registers — 5.23 GB for the
whole pass, *less* than today's two-pass 6.08 GB because the score plane is
gone.

### 1.3 Term table

The m=1 column is the measured 67 ms token (`docs/plan-50.md`, "Where we are,
10:35"), which sums exactly to 67.0. The k=4 column scales each term by what it
actually depends on.

| term | m=1 [M] | k=4 [P] | why it moves (or does not) |
|---|---:|---:|---|
| attention (8 global + 40 SWA) | 24.5 | **23-28** | KV read once (5.23 GB fused vs 6.08 GB two-pass) but 4 query dots: QK+AV go 49 -> 196 GFLOP [A]. 5.23 GB at 230 GB/s = 22.7 ms; ALU at ~11 TFLOP/s = 18-25 ms; the larger of the two ~25-28. Crossover to ALU-bound at k~6. |
| FFN control | 12.0 | **12.0** | dominated by 24 visits x 4 single-workgroup 64x2304 prefill GEMMs at **356.5 us/visit = 8.56 ms** (`docs/m1-audit.md`), plus the j=0..2 control groups (~1.9 ms) and their barriers. At m=4 the grid is still (1,1,1), so the latency is unchanged [M] |
| FFN experts | 10.4 | **13-16** | bytes 0.86 -> 2.07 GB [M]; 96 dispatches unchanged; 2.07 GB over 96 dispatches = 21.6 MB each at 108 us = 200 GB/s, above the measured hot 155-178 GB/s, so it grows to ~13.9-16 ms [A]. 97.5% of visits fit the 26-slot tail, so no new cold traffic [M]. |
| dense / loop | 11.9 | **11.9** | 1.70 GB at 143 GB/s; needs the 4-accumulator GEMV (§1.2), *not* `prefill_gemm` (24 WGs at m=4) [A] |
| head | 2.0 | **2.5-4.0** | 246 MB once for 4 logit rows; needs a batched head. Today's kernel is one x-row (25,128 WGs, 121.8 GB/s, `docs/head-candidates.md`); 4 dispatches would be 8.1 [A] |
| copies | 3.3 | **3.3** | 28 dispatches; data is 2.1 MB [M] `docs/copy-path.md` |
| norms | 0.7 | **0.9** | 4 rows, same dispatch count [A] |
| residual (barriers + overlap) | 2.2 | **2.2** | 67.0 - 64.8; 1,915 barriers x 3.7 us = 7.1 ms is already inside the terms [M]/[A] |
| **total** | **67.0** | **73** (69-78) | |

### 1.4 Dominant term, and why 55-60 ms is not in this table

Attention is the largest single term at ~25 ms (34%), but the story of the pass
is that **three terms of 12-16 ms do not amortize at all**: FFN control (12.0),
experts (13-16) and dense (11.9). Together 37-40 ms is dispatch- and
weight-bound work that a k=4 pass pays exactly once, and 24-28 ms is one KV
read. That 61-68 ms is the pass floor for this graph.

The plan's 55-60 ms implies 13-18 ms that the term table does not contain. The
measured levers that touch it:

- fused attention re-run: **-4.6 ms** [M] (`docs/attn-bytes-audit.md` §0, eight
  per-visit A/Bs, cos-gated at 500K, currently off because its token A/B was read
  backwards);
- P3 fast control path: **-8.6 ms** end-to-end across control+dense+dyn [M], but
  **QA 9/10 vs 10/10**, rejected as a default (`docs/m1-audit.md`).

Both together give 73 - 4.6 - 8.6 = **59.8 ms**, exactly at the gate. Only the
first is available without a quality fix, so the available number is **68 ms**.
That is why the gate below is written at <= 60 ms: it is the number that has to
be beaten for the A=0 case to be safe, and it is reachable only by also landing
the QA-blocked control path.

---

## 2. The greedy accept loop, exact by construction

### 2.1 Why one pass over k positions is exact

Every query in the pass is causal-bounded by *its own* position:

```glsl
// shaders/attn_prefill2.comp:181
if ((KK) > qbase + cl * uint(QPT) + uint(t)) { continue; }
```

so query `p+j` reads keys `0..p+j` and nothing later. Rows `p..p+j` of the pass
are the current token plus drafts `1..j`; if the accepted prefix is A, then every
query `j <= A` is conditioned only on tokens that matched the target's own
argmax. That is the definition of the sequential computation, so its logits at
`p+j` are the target's logits at `p+j`.

The short convolutions are the only stateful piece, and `conv_rows.comp:39-45`
already implements the within-batch causal history:

```glsl
if (t >= 1u) { h0 = x[base - p.n_ch]; } else { h0 = hist[c]; }
if (t >= 2u) { h1 = x[base - 2u*p.n_ch]; } else if (t == 1u) { h1 = hist[c]; } ...
```

So rows 1..3 of a 4-row batch see the batch's own preceding rows, not a stale
history. The kernel is exact for m=k given `hist` = the last 3 rows of the
accepted prefix.

One requirement that is easy to get wrong: **each query must route its own
top-8.** Sharing the *union* for scheduling is fine; sharing the *gate weights*
or the expert set is not. The union read is exact because every query's FFN sum
still uses its own 8 experts and its own 8 gate values; the union only decides
which expert weight tiles get touched.

The loop, with `x[0]` the just-committed token and `x[1..k-1]` the drafts:

```
pos = ctx; x0 = first token
forever:
    xs   = [x0] + drafts(pos, k-1)      # k rows, row 0 is always the verified token
    a    = pass(pos, xs)                # one m=k command buffer; a[j] = argmax at pos+j
    A    = 0
    while A < k-1 and xs[A+1] == a[A]: A += 1
    emit(a[0..A])                       # A accepted tokens + the bonus token a[A]
    pos += A + 1
    x0   = a[A]
```

`emit(a[0..A])` is the whole acceptance rule: for an accepted `j`, `xs[j] ==
a[j-1]` by definition, so the emitted `a[j-1]` *is* the draft. A=0 still emits
`a[0]`, the target's own next token, so the pass is never wasted. The greedy
target is used at every row; no sampling, no temperature, no repetition penalty.

### 2.2 Where positions roll back

Global KV is written at an absolute key: `q4_append_rows.comp:88-92`

```glsl
uint key = p.key0 + t;
if (p.ring != 0u) { key = key % p.max_keys; }
```

Pure overwrite, no accumulation. Therefore:

- **Global slots: rollback is `pos = q0 + A + 1`. No copy, no truncation, no
  checkpoint.** Rows `q0+A+1 .. q0+k-1` hold rejected drafts and are overwritten
  by later passes before any query can read them (every pass writes row
  `q0'..q0'+k-1` before its attention reads `<= q0'+k-1`). This is the same
  zero-copy argument as the llama.cpp `n_rs_seq` patch, but stronger: there is
  no sequence metadata to repair, only an integer.
- **SWA ring: same pointer move.** `WINDOW_CAP = 1088` vs window 1024 gives 64
  rows of slack, so a 4-row write-ahead never overwrites a key a live query can
  read. This bounds k <= 64 by construction.
- **Conv history: 3-row repair.** `conv_rows` does not update `hist`; the caller
  copies the last three raw rows after the dispatch. After a verify pass the
  correct history is rows `A-2..A`, not `k-2..k`. Snapshot `hist` before the
  pass (per layer: 3x1024x4 x2 for k/v plus 3x2304x4 x2 for post/ffn = ~81 KB x
  24 = 1.9 MB) and issue, per site, 3 copies whose source is the batch row
  `A-lag` when `A-lag >= 0` and the snapshot otherwise. The host knows A, so
  this is index arithmetic: **96 copies, ~1.9 MB, ~0.02 ms** [A].
- **Per-token activations** (`acts.prev`, the three block banks, the head's
  5-state buffer) are re-zeroed at the start of every `record_token`
  (`serve-500k.rs:2776-2780`), so there is nothing to roll back; the head simply
  reads row A.

No 4.6 GB copy, no checkpoint, and the only state that needs repair is 1.9 MB of
conv history.

### 2.3 Where the current code samples and steps, and what moves

The current loop (`serve-500k.rs:5098-5233`) is:

```
pos = ctx
step 0: prepare(q0=pos) while nothing is in flight
loop:
  prepare(q0 = pos+next)          // recorded while the previous token runs
  (argmax, lg, cnt, rec, wall) = tp.wait()   // queue_wait_idle + read idxh
  out = sample_logits(lg, ...) if temp > 0 else argmax
  commit(next_in)                 // map_write 2304 f32 into x0h, submit
```

Sampling happens twice: the graph produces a **greedy argmax on the GPU**
(`h.p_soft` softcap then `h.p_arg`, `record_token:2829-2832`, result copied to
`idxh`), and the host applies temperature/top-p/repetition in `sample_logits`
(`chat.rs:971`, called at `:5182`) over the 800 KB `lg` download. At temp 0 the
host sampler is bypassed and `argmax` is the token. **The gate is greedy, so the
verify path needs only the GPU argmax at each of the k rows.**

What has to move:

| today | verify |
|---|---|
| `record_visit(..., m=1)` hardcoded at `:2460, 2450, 2535, 2556, 2559, 2566, 2594-2620` and `n_tokens: 1` / `n_queries: 1` at `:2441, 2541` | thread `m=k` through `record_visit`/`record_token`; these are the same push fields the prefill path already fills with `m` |
| `x0h` is 9216 B (one 2304-f32 row) | `k * 9216` B; `load_x_ids` already loops over `ids` (`prefill-chain.rs`), so pass `[t, d1, d2, d3]` |
| one row of `dqc/dq/dr/...` | k rows; all `Acts` buffers x4 (a few MB, fits the 4 GB device budget) |
| `attn_mode 2` = two-pass with a 48 MB score plane per visit | `attn_mode 5` = **split-K fused multi-query** (§2.5) |
| router top-8 for one row, `n_used: 8` | top-8 per row, 32 (row, expert) pairs, union <= 26 slots |
| expert GEMV `x_stride: 0` (one x row) | per-pair x row, or 4 accumulators per expert |
| head: one row, one argmax | 4 rows, 4 argmax indices (48 B download, not 4 x 800 KB) |
| `pos` advances by 1 per token | `pos += A + 1` per pass |
| `tp.prepare(next)` overlaps the previous token | record k+1 position variants ahead of time, submit the one matching A (§2.4) |

### 2.4 Fixed shape, pre-recorded position variants

The parked llama.cpp track died on 67 `sched_graph_realloc` events in 256 tokens
because the verify batch alternated between 1 and draft+1 (`docs/spec-decode.md`
§3.1). The lesson is a hard design rule here: **every pass is m=4, no exceptions.**
When A < 3 the engine must not shorten the batch; it leaves the rejected rows in
the command buffer and discards their logits after the argmax. The shape never
changes, so the Vulkan pipeline set is static.

The cost of that rule is that the next pass's `q0 = pos + A + 1` is only known
after the wait. Fix: record the four candidate buffers for `q0' = q0+1..q0+4`
while the current pass runs (they differ only in push constants and the x0
contents), then submit the one that matches A. Recording is measured: **1.4-2.2
ms of CPU for the whole 1,900-dispatch token** (`rec` in
`results/raw/token-bank51-verify.log`, ~1 us per dispatch), so four variants cost
5.6-8.8 ms of CPU behind a 73 ms GPU pass and hide completely. This keeps the
record/submit overlap that today's loop gets for free, without ever changing the
batch shape.

### 2.5 The kernels

| kernel | state | work |
|---|---|---|
| dense GEMV (`q8_0_warps`, `q6/q5/q4_k_fast`, `iq3`, `f32`) | **extend to 4 accumulators** | the m=4 workhorse. `prefill_gemm` at m=4 is 24 WGs (m1-audit bug class) — do not use it |
| `conv_rows` | **reuse, n_tokens=4** | none (already causal within batch) |
| `q4_append_rows` / `window_copy` | **reuse, n_tokens=4** | none |
| `attn_window` (40 SWA visits) | **reuse, n_q=4** | none (`WindowPush` already carries `n_q`) |
| `attn_prefill2_q4d1` | **reuse the math, not the launch** | it loops all keys in one WG and launches `(NH, nblk)` = 24 WGs at m=4. 24 WGs cannot stream 640 MB. Needs the split-K chunk loop from `attn_fast` (FCHUNK=2048 -> 245 chunks, 5,880 WGs at m=1) plus QPT query accumulators >= 4 and a 4-row combine. **This is the one substantial new kernel.** QPT math and per-query causal bound already exist in `attn_prefill2.comp`. |
| `router_top8_par` | extend | `n_queries = 4` |
| `slot_lookup` + `expert_gather` | extend | 32 pairs, dedup to <= 26 slots, gather the misses |
| expert GEMV (`iq1s/iq2xxs/iq2xs/iq2s/q2_0/nvfp4`) | extend | one weight read per expert, 4 x-rows (or 32 pairs with an x-row table and L2 hits for duplicates) |
| head (`iq4xs`) | extend | 4 logit rows per 246 MB read |
| `argmax` | extend | 4 indices |

Note on the expert kernel: the cheap version is 32 (pair) grid slots with the
duplicate expert reads served from the 96 MB Infinity Cache (2.24 MB per expert
x 19 distinct = 43 MB working set per visit), so unique bytes stay 2.07 GB even
though 71.7 MB of reads are issued. The clean version reads each expert once
with 4 accumulators.

---

## 3. Draft candidates, cheapest first

All three are scored against the target's own greedy continuation, so the number
is **exact prefix acceptance for a greedy verify pass**, not a proxy.

The measurement tool is `scripts/spec-accept.py` (CPU only). It builds an
n-gram index over the 499,995-token document, inserts the answer prefix as it
goes, and for each answer position drafts `k` tokens from an earlier occurrence
of the last `n` tokens. Three selectors:

- `recent`: the most recent earlier occurrence (PLD standard).
- `freq`: the continuation with the most votes among all occurrences.
- `oracle`: the occurrence with the longest accepted prefix (cheating; uses the
  future to pick).

### 3.1 (a) Copy the continuation of the last tokens from a KV-selected span

Cost per draft token: **one hash probe over a span list, ~1-3 us for the whole
k-draft** [A]. The history index is 500K entries; the suffix key is a 3-token
integer. The selector already ranks spans for sparse KV (`docs/read-selector.md`,
`SelState::select`), and for a *draft* it can be much cheaper than for attention:
it only has to return candidate positions, not gather KV.

Acceptance: the selector restricts *where* you may copy from, so it is bounded
by the global search with the same n. Measured global search, k=4, n=2, QA
generated text: `recent` 1.460 tokens/pass, `freq` 1.394. On the document's own
prose: 1.196 / 1.238. **A span-selected copy can only be <= these.** Its value
is not acceptance; it is that it needs no full-history index when the history is
the KV, and it can be run entirely on the GPU-side span list.

### 3.2 (b) Repetition of the last n-gram

This is the degenerate case of (a) where the only candidate is the occurrence
immediately before the current position. It is what wins when the model loops.
The gate answer shows exactly that regime: 64 greedy tokens that repeat "War and
Peace is a novel by Leo Tolstoy" ten times, and n=2 copy scores **1.562**
tokens/pass against it [M]. Cost is the same probe, ~1 us.

For the deployment workload (a summary, not a loop) it is worse than (a):
`recent` on the document is 1.196, and the 64-token gate answer is the outlier.
Do not size the design on the loop.

### 3.3 (c) 1-pass early-exit self-draft

Cost per draft token: the first 6 visits of the 48-visit graph are the prelude
(layers 0-5), of which one (layer 5) is global. A 6-visit draft costs ~6/48 of
the dense+control terms plus one global KV visit:

```
dense+control+experts share: (11.9 + 12.0 + 13.0) * 6/48 = 4.6 ms
global KV: 640 MB at 230 GB/s                     = 2.8 ms
head (greedy argmax)                              = 2.0 ms
                                              total ~9.4 ms per draft token [A]
```

Four draft tokens = ~38 ms, i.e. more than half a verify pass, and they are
sequential (each conditions on the previous), so the draft latency adds directly
to the pass.

Acceptance prior is bad and already measured: the closest experiment in the tree
is `loop.count=2` (36 visits instead of 48), which is **+72.8% perplexity and
incoherent output** (`docs/early-exit.md`, all four contexts). The model is
trained for exactly three passes; a 6-visit draft is further out of
distribution than the count=2 run that failed. Rank it third, gate it on a
measured acceptance before building the fusion.

### 3.4 Measured acceptance, k=4

Tokens per pass = 1 + mean accepted drafts. `[M]`, `scripts/spec-accept.py`:

| corpus | n | recent | freq | oracle |
|---|---:|---:|---:|---:|
| 20,000 positions of the 500K prompt (prose) | 2 | 1.196 | 1.238 | 1.631 |
| same | 3 | 1.119 | 1.133 | 1.252 |
| same | 4 | 1.052 | 1.056 | 1.088 |
| 8,791 generated QA tokens (30 answers, real ids) | 2 | **1.460** | 1.394 | 1.728 |
| same | 3 | 1.386 | 1.371 | 1.486 |
| 64-token 500K gate answer (`run.jsonl`) | 2 | 1.562 | 1.562 | 1.875 |
| same | 3 | 1.422 | 1.406 | 1.562 |

Reading:

- Generated text is ~20% more draftable than the source prose (1.46 vs 1.20 at
  n=2). That is the regime that matters.
- Longer keys lose: n=2 beats n=3 everywhere. Prose has no exact 3-gram repeats
  at a useful rate.
- The oracle gap is small at n=3 (1.486 vs 1.386) and large at n=2 (1.728 vs
  1.460). **The remaining upside is in selecting the occurrence, not in adding
  candidates** — 0.27 tokens/pass at n=2 with perfect selection.
- Even the oracle does not reach 2.0, which is the break-even for 50 tok/s at
  any pass cost above 60 ms.

Caveats, stated: the QA measurement searches the full 500K document, while the
real 16K QA prompts contain only a 16K slice, so the true 16K acceptance is
lower; 500K is the deployment regime, so the table is the right proxy for the
500K run. The 64-token answer is a loop and should not be extrapolated. For the
gate answer the 64 ids are appended directly after the document end, so the
23-token question is not in the draft history; that changes the first few drafts
and no other row. None of these caveats moves a number by more than ~0.05
tokens/pass except the prompt-size one.

### 3.5 How to measure acceptance on CPU, exactly

Inputs, all on disk:

- `fixtures/prompt-500k.ids` — 499,995 little-endian u32, SHA-256
  `1df36ad7...` (`docs/prefill-chain.md`).
- `results/raw/serve-500k/run.jsonl` — the 64 greedy ids of the 500K gate.
- `results/raw/serve-500k/qa16k-d1-b{0,32,96}.jsonl` — 30 x 320 `answer_ids`.

Use ids, never the transcript text: the detokenizer is lossy at whitespace
boundaries, so re-tokenizing `token-bank51-verify.txt` does not reproduce the 64
ids. The ids are the artifact. (Two of the QA files are malformed — `b32` has
`"tok_s":inf`, `b96` has a truncated array — so the loader in the script scans
integers instead of calling `json.loads`.)

Method, which is the same rule the engine will run: for each answer position
`p`, take the last `n` ids of `doc + answer[:p]`, find every earlier occurrence
`q < p`, draft `ids[q+1..q+k]`, score the longest prefix equal to
`answer[p..p+k]`. Nothing is approximated.

```powershell
python scripts/spec-accept.py gate   # 64-token 500K answer, n=2..4, k=2,4
python scripts/spec-accept.py qa     # 30 x 320-token 16K answers, n=2,3, k=4
python scripts/spec-accept.py doc    # 20,000 positions of the document
```

Limits of the measurement: the QA answers were generated at 16K from a 16K slice
of the same book, but the search corpus here is the full 500K, so the QA number
is an **upper** bound for 16K and the right proxy for 500K. The `doc` mode
measures the copy drafter against the source prose, which is where a summary is
most likely to copy from.

### 3.6 The next representation, if the gates pass

A **tree verify** at the same m=4 pass cost. Four rows cover four *alternatives*
instead of a 4-chain, and the kernel change is three lines: the per-query causal
bound becomes a per-query parent bound (`if (KK > parent[q]) continue`), with
`parent[]` a 4-entry GPU array. The pass cost is unchanged (same rows, same
expert union, same KV read). The expected accepted length rises by the
probability mass of the second-best token at each level, so the tree's value is
bounded by how often the target argmax is not the draft's first choice. That
cannot be measured offline, because positions 2..4 of a branch need logits the
model has never produced — it is the first GPU gate after the three below.
Selection would use the target's own top-2 from the *previous* pass, which the
head already computes if the argmax kernel is extended to keep top-2.

---

## 4. The first three gates

### G1 — exact greedy output on 64 tokens vs token-bank51-verify.txt

Run the k=4 path greedy at srv30, `q_author`, 64 tokens, and diff the token ids
against `results/raw/serve-500k/run.jsonl` (`answer_ids`, 64 ids) and the
transcript text against `results/raw/token-bank51-verify.txt`.

Pass: identical ids on all 64 positions. This is a *bit-exact* transcript
gate, not a cosine: the path adds no new math except the 4-row tiling, so any
difference is a wiring bug in the m=4 append, the conv repair, or the expert
union. It also catches the two subtle failure modes: a wrong conv history after
A<3 and a stale KV row read by a later query.

Note the existing baseline is already bit-identical across kernels (P3's 71 ms
transcript matched all 10 content lines, `docs/m1-audit.md`), so there is no
tolerance excuse.

Cost: one GPU run, ~64 x 73 ms = 5 s of decode plus load.

### G2 — k=4 pass <= 60 ms

Instrument the pass with the existing `--bench-visits` / `--bench-rpt` harness
and report p50 over 64 passes at 499,995 context. Pass at <= 60 ms; the term
table's point estimate is 73 ms, so this gate is the one that decides whether
the 50 tok/s arithmetic is even addressable.

If it lands at 69-78: the path is still worth having (1.3-1.5x at the measured
A) but every "50 tok/s" sentence must be deleted until the attention ALU or the
12 ms control block moves. If it lands <= 60: A>=2.0 reopens 50.

Also record the four per-term slopes (attention, ctrl, experts, dense) in the
same run so the next decision has a term table rather than a total.

### G3 — e2e >= 20 tok/s

64 tokens of `q_author` at 500K, end to end, p50, with the n=2 suffix drafter and
the accept loop live. 20 tok/s *is* 1.46 tokens per 73 ms pass, so this gate is
really "the live loop costs no more than the bare pass": the acceptance is
already measured, the draft probe is ~1 us, and the conv repair is ~0.02 ms. If
G3 misses while G2 passes, the loss is in the loop machinery (a stall on the
position decision or the draft index), not in the model.

### The measurement that would kill the idea fastest

**The k=4 pass cost at 499,995 on srv30.** One run, no drafter, no accept loop:
record the pass with four fixed draft tokens and time 64 of them. It is the
cheapest possible experiment (~1 minute of GPU) and, because the acceptance is
already measured, it fixes the answer on its own:

| measured pass | tok/s at A=0.46 | verdict |
|---:|---:|---|
| 55 ms | 26.5 | 1.84x, and 50 reopens if A ever reaches 2.0 |
| 60 ms | 24.3 | 1.68x |
| **73 ms [P]** | **20.0** | **1.38x** |
| 85 ms | 17.2 | 1.19x |
| 98 ms | 14.9 | no win at the measured acceptance |

So the two kill lines are 60 ms (for 50 tok/s) and 98 ms (for the idea at all).
It also directly falsifies the one number in this document that is a projection
rather than a measurement: the 73 ms.

The second-fastest kill is offline and already done: **if the acceptance oracle
is below 2.0, 50 tok/s is impossible at any pass cost above 60 ms.** It is
measured at 1.73. That is the number that should decide how much engineering the
drafter gets.

---

## 5. What this changes in `docs/plan-50.md`

The 11:30 section says "at k=4 and a 55-60 ms pass, A=0 -> 18, A=1 -> 36,
A=2 -> 55". The arithmetic is right; the inputs are not:

1. The pass is **73 ms [P]**, because three 12-16 ms terms (control, experts,
   dense) do not amortize and attention only breaks even (5.12 GB read once, 4x
   the ALU). The 55-60 ms figure requires ~15 ms that is not in the term table.
2. A is **0.46 [M]**, not 1 or 2. The realistic result is **20 tok/s (1.39x)**,
   and the oracle ceiling is 1.73 tokens/pass (25 tok/s at 73 ms).
3. The path is still the right next thing to build: 1.3-1.5x from a kernel that
   reads the weights once is the only untested mechanism that attacks the
   2.81 GB weight term without training or more quantization. But it composes
   with sparse KV (which cuts the 25 ms attention term), it does not replace it.
   The order should be: G1 -> G2 -> sparse/fused attention -> G3 -> tree verify.

The 50 tok/s statement should read: *not reachable by speculative verification
alone at k=4 on this model; reachable only if the pass falls under 60 ms and the
drafter reaches A>=2.0, and the only drafter family with that headroom is a tree
whose acceptance is unmeasured.*

---

## 6. Artifacts

New, all CPU:

- `scripts/spec-union.py` — expert union multiplier from the real route trace.
- `scripts/spec-union-slots.py` — per-visit union vs the 26-slot bank tail.
- `scripts/spec-accept.py` — offline greedy acceptance oracle (`gate`, `qa`,
  `doc` modes).
- Inputs: `results/raw/expert-pin/baseline-sampled.trace` (1,273 tokens x 48
  visits), `fixtures/prompt-500k.ids` (499,995 ids),
  `results/raw/serve-500k/run.jsonl` (64 gate answer ids),
  `results/raw/serve-500k/qa16k-d1-b{0,32,96}.jsonl` (30 answers, 8,791 ids).

Read-only for this document: `serve-500k.rs`, `prefill-chain.rs`,
`attn_prefill2.comp`, `attn_fast.comp`, `prefill_gemm.comp`, `conv_rows.comp`,
`q4_append_rows.comp`, `iq4xs_gemv_warp.comp`, `docs/{plan-50,m1-audit,
attn-bytes-audit,spec-decode,early-exit,head-candidates,prefill-chain,copy-path}.md`.

## 7. Implementation (2026-12-03)

`docs/spec-verify-impl.md` records the first landing on branch `spec-verify`: the m=4
forward, the greedy accept loop, the stub drafter, the 7-row history repair and
`--spec-check`, with the exact gate commands and the one kernel still missing (the
shared expert union). Source + SPIR-V only; no GPU binary was launched.
