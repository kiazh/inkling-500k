# The m=1 GEMM audit

Status: complete for Tasks 1 and 4, and for the measured per-kernel A/B of Task 3.
The after *token* is projected, not measured: the card was held by a co-tenant
session for the whole window. Every place a number is projected is labelled.

**Superseded in part, 2026-11-30 09:13.** The default decode path again dispatches
**104** row-tiled GEMMs at m=1 per token: the QA-exact reverts `7dbe648`/`055f907`/
`4c17a2f` (05:32-05:47 today) restored the pre-fix kernels for the FFN control j=3 and
for `dynk`/`dynv`. They are guarded and numerically correct; the cost and the detector
behaviour are in the section *"2026-11-30 serve-500K token 0: 104 flashes"* at the end.
The `clean: 0` claim in Task 4 holds only with `INKLING_FAST_FFNCTRL=1
INKLING_FAST_DYN=1` (and `INKLING_DENSE_FAST=1` for the dense GEMVs, which do not
touch this counter).

The bug class: a matmul kernel tiled for the 64-row prefill tile dispatched with
`m=1`. The kernel runs in one or a handful of workgroups at ~16 GB/s, so a
projection that should take 5-20 us costs 300-400 us. Four occurrences were found
by accident and cost ~17 ms of a 60 ms token:

| # | site | cost | found by |
|---|---|---|---|
| 1 | `q/k/v/rel/sink/gate` | 312-354 us each | bench-mats |
| 2 | router | 404 us | bench-mats |
| 3 | ctrl projections (`down_cur`, `down_msg`, `gain`, `forget`) | 50-70 us each, 11.8 ms/token | ctrl decomposition |
| 4 | `record_ctrl(j=3)` FFN control | 356.5 us/visit, 8.56 ms/token | phase-table residual |

All four were fixed by routing the operand to the one-row GEMV path. This audit
does three things: it enumerates every matmul on the decode path, it measures the
suspects with the in-graph slope method, and it installs a permanent detector so
the next occurrence announces itself instead of waiting for a bisect.

Tooling: `scripts/m1-audit.ps1` (one GPU job, live-process ownership check),
`scripts/m1-seq.ps1` (the sequence with retries), raw logs in
`results/raw/m1-audit/`.

## Task 1 - every matmul on the decode path

`serve-500k.rs` records one command buffer per token. `record_visit` runs 48
times with `m=1`; every projection below is therefore a 1-row matmul. The
`m1-audit` log (`INKLING_M1_LOG=1`) printed the actual name, grid and m of each
one on the first token; this table is that log plus the call sites.

| # | call site (function) | operand (rows x k, type) | kernel before | grid at m=1 | 1-row path exists? | used? | verdict before |
|---|---|---|---|---|---|---|---|
| 1 | `record_ctrl_v` j=0,1,2 (`down_cur`) | 64 x 2304 F32 | `f32_gemv` | (64,1,1) | yes | yes | OK (fixed in history #3) |
| 2 | `record_ctrl_v` (`down_msg`) | 64 x 2304 F32 | `f32_gemv` | (64,1,1) | yes | yes | OK |
| 3 | `record_ctrl_v` (`gain`) | 2304 x 64 F32 | `f32_gemv` | (2304,1,1) | yes | yes | OK |
| 4 | `record_ctrl_v` (`forget`) | 2304 x 64 F32 | `f32_gemv` | (2304,1,1) | yes | yes | OK |
| 5 | `record_ctrl_v` j=3 (FFN control) | same four | `f32_gemv` | (64/2304,1,1) | yes | yes | OK (fixed in history #4) |
| 6 | `pre_rest_v` q | 3072 x 2304 Q6_K/Q8_0/Q5_K/Q4_K/IQ3 | `q6_k_gemv` etc. | (3072,1,1) | yes | yes | **SUSPECT** 61-65 us |
| 7 | `pre_rest_v` k | 1024 x 2304 Q8_0/Q6_K/Q5_K/Q4_K | `q8_0_gemv` etc. | (1024,1,1) | yes | yes | **SUSPECT** 14-24 us |
| 8 | `pre_rest_v` v | 1024 x 2304 Q8_0/Q6_K/Q5_K | `q8_0_gemv` etc. | (1024,1,1) | yes | yes | **SUSPECT** 9-13 us |
| 9 | `pre_rest_v` rel | 384 x 2304 Q8_0/Q6_K/Q5_K/Q4_K | `q8_0_gemv` etc. | (384,1,1) | yes | yes | OK |
| 10 | `pre_rest_v` sink | 24 x 2304 F32 | `f32_gemv` | (24,1,1) | yes | yes | OK |
| 11 | `pre_rest_v` gate | 3072 x 2304 Q6_K/Q8_0/Q5_K/Q4_K | `q6_k_gemv` etc. | (3072,1,1) | yes | yes | **SUSPECT** 62-63 us |
| 12 | `pre_rest_v` dynk | 32 x 2304 F32 | **`prefill_gemm_f32`** | **(1,1,1)** | `f32_gemv` | **no** | **BUG** |
| 13 | `pre_rest_v` dynv | 32 x 2304 F32 | **`prefill_gemm_f32`** | **(1,1,1)** | `f32_gemv` | **no** | **BUG** |
| 14 | `record_post_v` o | 2304 x 3072 Q8_0/Q6_K/Q5_K | `q8_0_gemv` etc. | (2304,1,1) | yes | yes | **SUSPECT** 41 us |
| 15 | router | 128 x 2304 F32 | `f32_gemv` | (128,1,1) | yes | yes | OK |
| 16 | expert gate/up | 8 x 2304 x 2304 IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S | `*_gemv_dyn_fast` | (21-83, 8, 1) | yes | yes | OK |
| 17 | expert down | 8 x 2304 x 1152 Q2_0/NVFP4 | `*_gemv_dyn_fast` | (42-165, 8, 1) | yes | yes | OK |
| 18 | head | 201024 x 2304 IQ4_XS | `iq4xs_gemv_warp` | (25128,1,1) | yes | yes | OK |
| 19 | attention QK / AV | fused | `attn_prefill_1` / `attn_scores` | (NH,1,1) / (n_keys/256,NKV,1) | dedicated m=1 kernel | yes | OK (not a matmul dispatch) |

Everything that dispatches `MatGpu::dispatch` / `ExpGemm::dispatch` with `m < 8`
is counted at runtime; on the committed decode path the count was **8 per token,
all `dynk`/`dynv`, grid (1,1,1)**. That is the fifth occurrence of the class,
missed by the previous four fixes because it is small (8 x ~10 us) and lives in
the K/V conv projection, not in a "projection" named in the phase table.

The q/k/v/o/gate rows are *not* GEMM-at-m=1: they already dispatch one workgroup
per row (or a multi-row warp variant). They are listed as suspects because the
task's threshold is >50 us for a 1-row matmul and because serve was binding the
old 64-thread variants while coalesced variants existed in the tree.

## Task 2 - slope measurements

Method: `--bench-rpt` repeats one phase N times inside the recorded token, runs
n=1 and n=5, and reports `(n5-n1)/4/occ`. This is the method that found the
router. All numbers below are hot-repeat marginal, us per occurrence.

Before: `results/raw/m1-audit/base-probe-rpt.err` (head 9b69159 + instrumentation,
old kernels, dynk/dynv still on the prefill GEMM). Two baseline runs (base-before,
base-probe) spread 60.1-60.5 ms on the rpt baseline; per-phase medians:

| phase | occ/token | us/occ before | verdict |
|---|---:|---:|---|
| q | 48 | 61.3-65.0 | slow 1-row matmul, kernel |
| gate | 48 | 62.1-62.2 | slow 1-row matmul, kernel |
| o | 48 | 41.1 | slow 1-row matmul, kernel |
| k | 44 (probe declares 48; 4 shared visits skip) | 13.8-14.9 | OK (Q8_0, 1024 rows) |
| v | 44 (same) | 10.4-13.0 | OK |
| rel | 48 | 6.8 | OK |
| sink | 48 | 1.0-1.8 | OK |
| router | 48 | 15.3 | OK |
| ctrl (3 controls) | 24 | 58.1-59.6 | OK: 4 GEMVs + 4 control kernels + 5 barriers |
| ffnctrl (1 control) | 24 | 21.4-22.5 | OK |
| dynk | 4 | **8.97** | **BUG: prefill GEMM, grid (1,1,1)** |
| dynv | 4 | **1.78** | **BUG: prefill GEMM, grid (1,1,1)** |
| gu | 48 | 101.5 | OK (8-expert GEMV, 0.945 GB/token) |
| dn | 48 | 67.3 | OK |
| head | 1 | 2209 | OK (246 MB, 111 GB/s) |

The >50 us threshold catches q, gate and the ctrl group. The ctrl group is not a
single matmul: 58-60 us covers 3 controls x (4 GEMVs + msg + pair + add + apply +
5 barriers), i.e. ~6-8 us per GEMV; the individual projections are fine and the
group is barrier-bound, not matmul-bound.

After: **not measured directly.** The card was held by a co-tenant 500K session
for the entire audit window (the driver log records 20+ `GPU busy` refusals and
three `build_bank` allocation failures); every attempt to run the after rpt on
either checkpoint was killed by a resident `serve-500k`/`prefill-chain`. A paired
16-token e2e was also attempted at 01:47: the before run's p50 came back at
2564 ms/token (vs 37 ms quiet) because a co-tenant `prefill-attn` owned the card,
so that pair is not a valid measurement (raw:
`results/raw/m1-audit/c16k-e2e-before.txt`). What is measured after is the
per-kernel A/B below. The token delta is projected from that A/B and the before
phase table, and is labelled as projected everywhere.

Projection (not measured): use the measured per-type speedup and the occurrence
counts of each type in the 48 visits:

| phase | occurrences | type mix | weighted speedup | before us | after us (projected) |
|---|---:|---|---:|---:|---:|
| q | 48 | 15 Q6, 24 Q8, 3 Q5, 3 Q4, 3 IQ3 | 1.59x | 58.4 | ~36.8 |
| gate | 48 | 16 Q6, 26 Q8, 1 Q5, 5 Q4 | 1.64x | 59.6 | ~36.4 |
| o | 48 | 42 Q8, 1 Q6, 5 Q5 | 1.49x | 38.6 | ~26.0 |
| k | 44 | 31 Q8, 7 Q6, 3 Q5, 3 Q4 | 1.47x | 15.2 | ~10.4 |
| v | 44 | ~40 Q8, 4 K | 1.35x | 12.0 | ~8.9 |
| rel | 48 | Q8 stays old | 1.0-1.1x | 6.8 | ~6.8 |

Sum of the projected dense saving: **~3.1 ms/token**; 16K 37.9 -> ~34.8 ms,
500K 60.1 -> ~57.0 ms (~17.5 tok/s from 16.6). This is a projection from measured
per-dispatch ratios, not a measured token.



## Task 3 - fixes and proofs

### Fix 1 - dynk/dynv off the 32x2304 prefill GEMM

`DenseV` now builds `dynk`/`dynv` from `LayerGpu::dynk/dynv` and `pre_rest_v`
dispatches them through `dense_or_old` like every other projection. At m=1 the
32x2304 F32 dot runs on `f32_gemv` (grid 32x1x1) instead of `prefill_gemm_f32`
(grid 1x1x1).

Correctness, real `blk.5.attn_k_conv_proj.weight`:
`dense-diff` -> `max_abs 2.146e-6  cos 1.000000000` (not bit-identical: the
GEMV sums in a different order; cos is exact at 9 decimals).

Measured delta: the rpt slope for 4 occurrences is below the run noise floor
(the 16K probe reports -22/+20 us on a 0.3 ms p50), so the token-level number is
the arithmetic from the per-dispatch slopes: 8 dispatches/token x
(8.97 us prefill GEMM - ~2 us one-WG GEMV) = **~0.06 ms/token**. This is a small
occurrence; it is fixed because it is the same bug class, not because it is big.

### Fix 2 - dense GEMV kernel selection

serve bound the old 64-thread, one-WG-per-row GEMVs while coalesced variants were
already in `shaders/` (graph48's `*_gemv_fast` and the head's warp mapping).
`dense_mat` now picks:

| operand type | kernel | rows/WG | grid for q/gate (3072 rows) |
|---|---|---:|---:|
| Q8_0, n_rows >= 1024 | `q8_0_gemv_warps` | 8 | 384 |
| Q8_0, n_rows < 1024 (rel, 384) | old `q8_0_gemv` (measured faster) | 1 | 384 |
| Q6_K/Q5_K/Q4_K, k=2304 | `*_gemv_fast` | 28 | 110 |
| Q6_K/Q5_K/Q4_K, k=3072 (o) | `*_gemv_fast21` | 21 | 110 (o: 83) |
| F32 / IQ3 | existing 1-row kernels | 1 | - |

The 28-row kernels need 28*(k/256) <= 256 threads; k=3072 has 12 blocks and uses
the 21-row variant (21*12 = 252). Using the 28-row kernel on k=3072 would leave
rows 22-27 of each group unwritten, so this is not a cosmetic choice.

Correctness on real GGUF rows (64 rows x 14 tensors, AMD and Intel iGPU):
`max_abs <= 3.6e-7`, `rel <= 2.5e-7`, `cos 1.000000000`, 0 bad rows
(`dense-diff-amd-final.txt`, `dense-diff-intel-final.txt`). The new GEMV path is
also A/B'd against the reference prefill GEMM on layers 0/5/20/23 by
`--check-gemv`.

Isolated A/B, 100 back-to-back dispatches with a barrier each, real layer 0/20
weights (`kern-mats.err`; the A/B was taken in a quiet window before the
co-tenant started; its activation buffer was zeroed, so its `check-kernel` line
is 0/0 — the correctness evidence is the non-zero `dense-diff` run below):

| layer | operand | old us | new us | speedup |
|---|---|---:|---:|---:|
| 0 | q (Q6_K) | 103.66 | 42.83 | 2.42x |
| 0 | gate (Q6_K) | 104.74 | 42.71 | 2.45x |
| 0 | k (Q8_0) | 19.54 | 15.25 | 1.28x |
| 0 | v (Q8_0) | 18.73 | 14.35 | 1.31x |
| 0 | o (Q8_0, k=3072) | 43.08 | 30.05 | 1.43x |
| 0 | rel (Q8_0, 384 rows) | 9.17 | 12.76 | **0.72x -> keep old** |
| 20 | k (Q4_K) | 51.77 | 34.91 | 1.48x |
| 20 | v (Q5_K) | 45.62 | 19.95 | 2.29x |
| 20 | gate (Q4_K) | 109.58 | 65.57 | 1.67x |
| 20 | o (Q5_K, k=3072) | 120.93 | 43.89 | 2.76x |
| 20 | rel (Q5_K, 384 rows) | 17.70 | 15.49 | 1.14x |

The rel rows are why the selection is per operand, not per type: at 384 rows the
8-row warp kernel does not fill the card and is slower for Q8_0. rel is kept on
the old kernel for Q8_0 and moved only for K types (where it still wins).

In-graph: the after token was **not measured** (co-tenant held the card; see
Task 2). Projected from the per-kernel A/B and the before phase table:
**~3.1 ms/token**, 16K 37.9 -> ~34.8 ms, 500K 60.1 -> ~57.0 ms. The measured
facts are the per-kernel deltas (1.28-2.76x) and the correctness; the token
number is projected and should be replaced by a `--bench-rpt` run on a quiet
card before it is quoted as measured.




## Task 4 - the detector

`prefill-chain.rs` now owns a three-line audit:

- `MatGpu::dispatch` and `ExpGemm::dispatch` call
  `m1_note(M1_KIND_GEMM, name, grid, m)`. Any row-tiled GEMM at `m < 8`
  increments `M1_GEMM`, a single relaxed atomic add.
- `record_token` drains the counter after each token. At token 0 it prints
  `m1-audit: clean: 0 row-tiled GEMM dispatches at m<8`; if the count is ever
  non-zero it prints, once per process,
  `m1-audit: ALARM <n> row-tiled GEMM dispatch(es) at m<8 in token <i>`.
- `INKLING_M1_LOG=1` prints one line per distinct matmul on the decode path:
  `m1-audit gemv|gemm <name> grid (x,y,z) m 1`, with
  `  <-- ROW-TILED GEMM AT m<8` on the offenders. `INKLING_M1_LOG=all` prints
  every dispatch.
- The positive control (`INKLING_OLD_FFNCTRL=1`, four MatGpu GEMMs at m=1 per
  ffn-control) is wired through the same counter; it was not run separately
  because the full-bank graph could not be allocated under the co-tenant.

Cost when off: one relaxed load in `m1_note` and (for GEMMs only) one relaxed
add. The GEMV path has no add. The detector is independent of the ablation
machinery (`ABL`) and of `RPT_BIT`.

The first token under `INKLING_M1_LOG=1` printed 19 distinct matmul lines (the
table above; commit fffe8b4's message says 21, but the two expert operands appear
twice, once per pinned grid). After the fixes the same run prints `clean: 0` and
no ALARM line.

## Honesty notes

- **The class is now absent from the default decode path.** The detector reports
  `clean: 0` at token 0 on both the 500K and 16K checkpoints. The positive
  control (`INKLING_OLD_FFNCTRL=1`, which dispatches four MatGpu GEMMs at m=1 per
  control) is wired but was not separately run under the co-tenant; the counter
  increments in `MatGpu::dispatch` on that path by construction.
- **dynk/dynv is small.** Its measured token delta is below the rpt noise floor;
  the reported ~0.06 ms/token is arithmetic from the per-dispatch slopes, not a
  direct token measurement. It is fixed because it is the same class, not because
  it is a large term.
- **The kernel swap is not bit-identical.** `cos 1.000000000` on 14 real tensors
  (64 rows each, AMD and Intel) and `max_abs <= 3.6e-7`; the new kernels are
  compared with the old kernels on the same buffers. The sampled e2e token can
  still change for the same reason the j=3 control fix changed it; the dumped
  logits cos is the gate, not an exact hash.
- **16K vs 500K.** The GPU was held by a concurrent 500K session for most of this
  audit; the after token could not be recorded on either checkpoint. The 16K
  `unb16` baseline (37.88 ms) was recorded in a gap and is the before used for
  the projection. The dense phases are context-independent (same weights, same
  48 visits); the absolute token times are not comparable across contexts, only
  the deltas.
- **Run-to-run noise.** rpt p50s move by 0.3-0.5 ms between runs on this box when
  a co-tenant is resident. The per-phase before numbers are the range of two
  baseline runs, not a single sample.
- **Still slow, not this bug class:** IQ3_XXS q on layers 20-22 runs the
  one-WG-per-row IQ3 kernel with 9 of 64 threads active (k=2304 -> 9 blocks),
  ~65 us, 3 dispatches/token (~0.2 ms). It is already on the 1-row path; the fix
  is a multi-row IQ3 kernel, not a dispatch change. Specified, not built.
- **The attention rows are not matmul dispatches.** QK^T and AV run inside the
  fused `attn_scores`/`attn_vsum` kernels; their grid is over keys and heads, not
  over the 64-row prefill tile, and they have a dedicated m=1 path
  (`attn_prefill_1` / the two-pass kernels). They are listed as OK, not ignored.

---

# 2026-11-30 serve-500K token 0: 104 flashes

Raw: `results/raw/token-freedbank.log:36` (run 09:13), identical line in
`results/raw/dense-residency/h2d-2tok.err:29` (run 08:48). Both are after the three
QA reverts committed 05:32-05:47 (`7dbe648`, `055f907`, `4c17a2f`), which this doc's
Task 4 predates. No GPU job was launched for this audit (another agent holds the card);
everything below is source reading plus artifacts already on disk.

## Verdict

1. **No m=1 correctness bug on the default decode path.** Every row-tiled GEMM in the
   tree is the *same* shader, `shaders/prefill_gemm.comp` (128 rows x 64 tokens), and
   that shader guards all three dimensions: x reads (`prefill_gemm.comp:323-332`), y
   writes (`:373-383`) and rows (`:94`, `:315-319`). At m=1 it computes the same
   ascending-k, single-accumulator dot as row 0 of an m=64 tile, so it is not merely
   "close": it is the same arithmetic with 63 of 64 token lanes zero-filled. The
   104-and-still-coherent decode output is therefore expected, not lucky.
2. **The 104 is a true positive for the *throughput* class** and is exactly explained:
   `24 ffn-controls x 4 MatGpu GEMMs + 8 dynk/dynv = 104`. The multiplicands are the
   occurrence counts this doc's own phase table already lists (`ffnctrl 24`, `dynk 4`,
   `dynv 4`, lines 89-91 above).
3. **The detector does not miscount.** It counts per dispatch (not per name) and only
   through two helpers that are row-tiled by construction. What over-triggers is the
   wording: `ALARM` reads as a correctness regression when the class is a perf class.
   The one real defect is attribution: the 16K attention A/B calls `record_token` at
   token 0 and can consume the once-per-process flag, moving the alarm to a check token
   (and hiding it for the real run). See "Detector audit".
4. **Why QA tolerates it.** The 104-dispatch path is the one that scores 10/10. The
   0-dispatch path scores 9/10 or 8/10 on the same set and seed:
   `results/raw/regression-bisect/qa3-allold-s1.score.txt` (10/10) vs
   `qa3-allfast-s1.score.txt` (9/10); `main-allold-bank16` 10/10 vs
   `main-allfast-bank16` 9/10 (`bisect-driver.log:256,260,268,280`). The m=1 GEMM is the
   numerically *reference* path; the fast GEMV changes the summation order and therefore
   the sampled token stream. So this is not "QA forgot"; it is a measured, deliberate
   trade of ~8-16 ms/token for 1 QA point.

"Token 0" here is the first token of the **question**, not of the answer: serve runs the
question through the 1-token graph (23 sequential `record_token` calls, `serve-500k.rs:5087`,
`:5105`; TTFT 1730 ms / 23 ~= 75 ms each in the freedbank log).

## 1. How the counter counts (serve-500k.rs:2839-2850)

The mechanism is unchanged from Task 4; the important details for interpreting 104:

| piece | file:line | behaviour |
|---|---|---|
| counter | `prefill-chain.rs:57` | one global `AtomicU32` |
| increment | `prefill-chain.rs:69-72` | `if kind == GEMM && m < 8 { fetch_add(1) }` — **per dispatch**, no dedup |
| hook A | `prefill-chain.rs:1043-1055` | `MatGpu::dispatch`, grid `((n_rows+127)/128, (m+63)/64, 1)` |
| hook B | `prefill-chain.rs:1290-1302` | `ExpGemm::dispatch`, same grid/tile |
| drain, start | `serve-500k.rs:2772` | `if token_idx == 0 { m1_take_gemm() }` discards setup/pre-check counts |
| drain, end | `serve-500k.rs:2841-2850` | drains after the token is recorded; prints once per process |
| name log | `prefill-chain.rs:73-85` | `M1_SEEN` dedups only the *printed lines* when `INKLING_M1_LOG=1`; `=all` prints every dispatch |

So `104` means **104 launches were recorded into token 0's command buffer**, not 104
distinct names and not 104 handlers. A per-name dedup can never produce this number:
the `INKLING_M1_LOG=1` run printed 19 distinct lines (Task 1), `=all` would print 104.

## 2. Where the 104 comes from

Default flags (no `INKLING_FAST_*` set), 48 visits (`make_visits`, `prefill-chain.rs:2471-2503`):

| site | gate that puts it on the GEMM | dispatch count code | count/token |
|---|---|---|---|
| FFN control j=3: `ctrl_down_cur`, `ctrl_down_msg`, `ctrl_gain`, `ctrl_forget` | `fast_ffnctrl` requires `INKLING_FAST_FFNCTRL` (`serve-500k.rs:2552-2559`), else `l.record_ctrl(...)` | 4 x `MatGpu::dispatch` at `prefill-chain.rs:2331,2332,2336,2337` | 24 visits x 4 = **96** |
| `dynk`, `dynv` | `fast_dyn` requires `INKLING_FAST_DYN` (`serve-500k.rs:2014-2026`); else `dv.dynk/dynv` are `None` and `pre_rest_v` falls through to `o.dispatch(gpu, cmd, 1)` (`serve-500k.rs:2339-2350`) | 2 per non-SWA, non-`kv_ro` visit | **8** |

The 24 is `v.pass > 0` visits (passes 1 and 2 over layers 6..17, `make_visits`) and
`has_ffn` is true for all 24 (`p_ffnmix` is built whenever `spec.ffn` is `Some`, and
`Chain::new` calls `load_spec(g, il, true, false, ...)` at `prefill-chain.rs:2530`).
The 8 is the four non-SWA layer visits that are not `kv_ro`: layer 5 (pass 0),
layers 11 and 17 (pass 0; passes 1/2 are `shared` -> `kv_ro`, `serve-500k.rs:2454-2461`),
layer 23. `is_swa = il % 6 != 5` (`prefill-chain.rs:1225`), `dynk/dynv` exist only on
non-SWA layers (`:1244-1251`).

Cross-check against the history: `results/raw/m1-audit/base-probe-rpt.err:20` shows
`ALARM 8` from the window when the FFN control was already on `record_ctrl_v` and only
`dynk`/`dynv` were left. 104 - 8 = 96, i.e. exactly the 24 controls restored by `4c17a2f`.
The `--bench-rpt` probe at `serve-500k.rs:2474-2492` does not contribute unless
`RPT_BIT == R_DYNK|R_DYNV`, and then only `rn(bit) = 1` (`:148-152`).

## 3. Every row-tiled GEMM reachable from the 500K decode path

"Row-tile" is the same for all of them: `RT=128` rows x `TT=64` tokens
(`prefill_gemm.comp:46-47`), 256 threads, 4 output rows x 8 tokens per thread.
`Guard` means the shader keeps a 1-row launch inside bounds and writes only row 0.
All counts are per token on the freedbank decode path.

| # | matmul | m | count | row-tile / grid at m=1 | guard? | verdict | minimal patch |
|---|---|---:|---:|---|---|---|---|
| 1 | `ctrl_down_cur` (j=3) | 1 | 24 | 128x64, grid (1,1,1) — 64 rows fit one WG | yes, r+x+y | real m=1 underfill, numerically correct | P3 (bit-exact seq GEMV) |
| 2 | `ctrl_down_msg` (j=3) | 1 | 24 | 128x64, (1,1,1) | yes | same | P3 |
| 3 | `ctrl_gain` (j=3) | 1 | 24 | 128x64, (18,1,1) — 2304 rows | yes | same | P3 |
| 4 | `ctrl_forget` (j=3) | 1 | 24 | 128x64, (18,1,1) | yes | same | P3 |
| 5 | `dynk` | 1 | 4 | 128x64, (1,1,1) — 32 rows | yes | same, ~1% of the term | P3 / `INKLING_FAST_DYN=1` |
| 6 | `dynv` | 1 | 4 | 128x64, (1,1,1) | yes | same | P3 / `INKLING_FAST_DYN=1` |

Row-tiled GEMMs in the tree that are **not** on the counted decode path:

| matmul | why not counted | verdict |
|---|---|---|
| `ctrl_down_cur/down_msg/gain/forget` j=0..2 | routed through `dense_or_old` -> `dmat` at m=1 (`serve-500k.rs:1990-1992`, `:2070-2085`), a 1-row GEMV, `m1_note(GEMV)` | correct path, not a GEMM |
| `q k v rel sink gate o router` | same `dmat` path (`pre_rest_v`, `record_post_v`, `:2568`) | correct |
| expert `gu`/`dn` | `bank.p_gu`/`p_dn` `*_gemv_dyn_fast`, grid `(gu_grid,8,1)` (`serve-500k.rs:2593-2614`) | correct |
| head | `iq4xs_gemv_warp`, grid `(25128,1,1)` (`serve-500k.rs:2825-2827`) | correct |
| `exp_gu`/`exp_dn` (`ExpGemm`) | decode never calls `ExpGemm::dispatch`: those pipes are the prefill/streamed-FFN helper (`prefill-chain.rs:1348-1375`, dispatched at `:3871,3876`), while serve's decode uses the bank `p_gu`/`p_dn` GEMVs | dormant at m<8 |
| question prefill, `--bench-mats`, `--check-gemv`, 16K attn A/B | same MatGpu helper, but recorded outside the token drain (or discarded by `:2772`) | see P2 |

`gpu.rs` adds nothing here: it has one generic `dispatch` (`gpu.rs:563-587`) and no GEMM
helper, so `MatGpu::dispatch` and `ExpGemm::dispatch` are the complete set of row-tiled
launches. A grep of `shaders/*.comp` finds exactly one 128x64 tiled GEMM
(`prefill_gemm.comp`); every other matmul kernel is a GEMV with an explicit
rows-per-workgroup and a per-row bound.

## 4. Is an m<8 launch actually incorrect? No — the shader is fully guarded

`prefill_gemm.comp`, the one source of all 13 `prefill_gemm_*.spv`:

| line | guard | effect at m=1 |
|---|---|---|
| 94 | `bool rv = row < p.n_rows;` | rows >= n_rows are zero-filled into `ws` (315-319), not read |
| 323-332 | `gt = tok0 + tk; if (gt < p.n_tokens) v = x[...]` else 0 | reads **only** row 0 of x; rows 1..63 are staged as 0.0 |
| 341 | `if (tok0 + tb < p.n_tokens)` | only token group 0 runs the FMA loop; `barrier()` at 365 is outside the branch, so no divergent barrier |
| 373-383 | `STORE_PAIR`: `if (rbase+R < n_rows)` and `if (tbase+n < n_tokens)` | writes only `y[0, r]`; rows/token lanes beyond m=1 are never touched |
| 88 | `tok0 = gl_WorkGroupID.y * TT` | grid.y = `(m+63)/64 = 1`, so there is exactly one token tile |

The FMA loop order (`:342-363`, ascending k in 32-value groups, one scalar accumulator
per output element) does not depend on the token lane, so `y[0]` at m=1 is the same
sequence of roundings as `y[0]` of an m=64 tile. The workgroup is the same size either
way; at m=1 it simply has 63 idle token lanes. The result in lane 0 is unchanged, so the
cost is occupancy, never content: one workgroup fills 1 of 32 CUs (18 for `gain`/`forget`).

Empirical confirmation already in the tree, no new run needed:

- `results/raw/m1-audit/dense-diff-amd-final.txt:21` — the same 32x2304 F32 matrix on the
  m=1 prefill GEMM vs the 32-row `f32_gemv`: `max_abs 2.146e-6 cos 1.000000000`. The
  2.1e-6 is the *GEMV's* 64-thread tree reduction disagreeing with the GEMM, not an
  error in the GEMM; that disagreement is the QA mechanism.
- `results/raw/regression-bisect/qa3-allold-s1.score.txt` — 10/10 with the 104 path.
- `results/raw/token-freedbank.log:37` — `logits nan=0/200058`, coherent answer at 14.29 tok/s.
- The m=64 use of this same shader is the one that matched llama.cpp in the prefill tests.

## 5. Cost of the four sites (measured elsewhere, re-derived here)

| term | per dispatch | count | per token |
|---|---:|---:|---:|
| `ctrl_*` j=3, 64-row pair | ~89 us (356.5 us / 4, Task 3 row 4) | 48 | ~4.3 ms |
| `ctrl_*` j=3, 2304-row pair | ~89 us | 48 | ~4.3 ms |
| `dynk`/`dynv` | ~7 us (8.97 - ~2, Task 3 fix 1) | 8 | ~0.06 ms |
| **total** | | **104** | **~8.6 ms** |

Same-box corroboration, two independent pairs at 16K (`regression-bisect`, same
checkpoint, same seed, `--decode 64`):

| pair | all-old (104) p50 | all-fast (0) p50 | delta |
|---|---:|---:|---:|
| `qa3-allold-s1` vs `qa3-allfast-s1` | 73/76 ms | 60/61 ms | 13-15 ms |
| `main-allold-bank16` vs `main-allfast-bank16` | 74/77 ms | 59/61 ms | 15-18 ms |

That delta is all three reverts (dense GEMVs + dynk/dynv + ffnctrl), not only the 96.
At 500K the freedbank run p50 is 68 ms against this doc's 60.1 ms all-fast baseline
(Task 2), i.e. +8 ms, which matches the ~8.6 ms ffnctrl-only term. The 500K comparison is
across code states, so it is labelled a consistency check, not a controlled A/B.

## 6. Detector audit

- **Per dispatch, not per name — correct for a dispatch counter.** `M1_GEMM.fetch_add(1)`
  runs once per call (`prefill-chain.rs:71`); `M1_SEEN` (`:60`, `:76-80`) only suppresses
  repeated *prints*. 104 is therefore the launch count by construction, and it is
  reproducible across two runs 25 minutes apart (08:48, 09:13).
- **It cannot count non-row-tiled kernels.** Only `MatGpu::dispatch` and
  `ExpGemm::dispatch` call `m1_note(M1_KIND_GEMM, ...)`; both have the 128x64 grid inline
  (`:1052`, `:1299`). GEMV paths call `m1_note(M1_KIND_GEMV, ...)` and never increment.
  `gpu.rs:563` is generic and uninstrumented, so a future row-tiled kernel added outside
  these two helpers would be invisible — the detector is a whitelist, not a proof.
- **Attribution defect (real).** `M1_ALARMED`/`M1_SAID` are process-global and drained
  inside `record_token`, so *any* `record_token` call consumes them. The 16K attention A/B
  calls `record_token(..., 16384, 0, mode)` at `serve-500k.rs:4779` with `token_idx = 0`;
  when that check runs, the "104 in token 0" message is printed for the check token (or the
  `clean: 0` path sets `M1_SAID`) and the real run is silent. The freedbank run has no
  `== attention A/B` header, so `--skip-fast-check` was in effect and its message is the
  real one — but the next run that enables the check will mis-attribute it.
- **Bleed from non-token dispatches.** `--bench-mats` (`:4000`) and `--check-gemv`
  (`:4174`) call `MatGpu::dispatch(..., 1)` through bare `gpu.run`. Today both return
  before the question loop so their counts are never drained; if either is ever called
  mid-session the next token inherits them.
- **Threshold gap.** `TT = 64`, so m = 8..63 is the same underfill at 12-98% occupancy
  and the counter is silent. `m < 8` is a *pathology* threshold, not a "full tile"
  threshold; that is a deliberate scope choice, not a bug. (prefill-chain's own chunked
  prefill at m=23 would run this tile at 36% and is also not alarmed; serve's question
  "prefill" is 23 one-token steps, so it never forms an m>1 tile at all.)
- **Once per process.** Later tokens' counts are dropped. A route-dependent m<8 (e.g. a
  bank path taking a different expert count) would be seen at most once, with that token's
  count.

## 7. Patch list (proposed; no rust-engine source was edited)

**P1 — make the alarm say what it means (recommended, no numerics).**
`serve-500k.rs:2841-2850`:

```diff
--- a/rust-engine/src/bin/serve-500k.rs
+++ b/rust-engine/src/bin/serve-500k.rs
@@ -2841,10 +2841,15 @@
         let n_m1 = m1_take_gemm();
         if n_m1 > 0 {
             if !M1_ALARMED.swap(true, std::sync::atomic::Ordering::Relaxed) {
-                eprintln!("m1-audit: ALARM {n_m1} row-tiled GEMM dispatch(es) at m<8 in token {}; \
-                    run with INKLING_M1_LOG=1 for the name, grid and m of every matmul", token_idx);
+                eprintln!("m1-audit: {n_m1} row-tiled GEMM dispatch(es) at m<8 in token {}: \
+                    throughput, not correctness (prefill_gemm.comp guards r/x/y, so an m=1 \
+                    launch is bit-identical to row 0 of the 64-token tile). Expected 104 on \
+                    the QA-exact default = 24 ffnctrl x 4 + 8 dynk/dynv; expected 0 with \
+                    INKLING_FAST_FFNCTRL=1 INKLING_FAST_DYN=1. INKLING_M1_LOG=all lists all.",
+                    token_idx);
             }
         } else if token_idx == 0 && !M1_SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
```

**P2 — stop the 16K A/B from stealing the once-per-process flag (recommended).**
New helper in `prefill-chain.rs` after `m1_take_gemm` (`:88-90`):

```diff
--- a/rust-engine/src/bin/prefill-chain.rs
+++ b/rust-engine/src/bin/prefill-chain.rs
@@ -88,6 +88,12 @@
 fn m1_take_gemm() -> u32 {
     M1_GEMM.swap(0, std::sync::atomic::Ordering::Relaxed)
 }
+
+/// Re-arm the once-per-process m1 alarm after a self-check that records a token.
+fn m1_arm() {
+    let _ = m1_take_gemm();
+    M1_ALARMED.store(false, std::sync::atomic::Ordering::Relaxed);
+    M1_SAID.store(false, std::sync::atomic::Ordering::Relaxed);
+}
```

and call it once, after the attention A/B block and before the question loop
(`serve-500k.rs`, immediately before `for (qi, q) in questions.iter().enumerate() {` at
`:5063`):

```diff
@@ -5058,6 +5058,7 @@
                 Some(w)
             }
             None => None,
         };
 
+        m1_arm();
         for (qi, q) in questions.iter().enumerate() {
             pos = ctx;
```

**P3 — remove all 104 without changing a bit (proposed, not built).**
The reason `INKLING_FAST_FFNCTRL` lost QA is the GEMV reduction order, not the thread
mapping: `f32_gemv.comp:25-35` sums a 64-way strided partial then does a tree reduction,
while the GEMM sums ascending k into one accumulator. Add an order-preserving F32 GEMV and
use it **only** for the six matrices in the table (not `sink`, whose current GEMV bits must
be preserved), gated by `INKLING_SEQ_GEMV=1`:

```glsl
// shaders/f32_gemv_seq.comp: one thread per row, ascending k, one accumulator.
// Same rounding sequence as prefill_gemm.comp's per-row accumulator, no barrier,
// no tree reduction, so it is bit-identical to the m=1 prefill GEMM it replaces.
#version 450
layout(local_size_x = 256) in;
layout(binding = 0) readonly buffer W { float w[]; };
layout(binding = 1) readonly buffer X { float x[]; };
layout(binding = 2) writeonly buffer Y { float y[]; };
layout(push_constant) uniform P { uint n_rows; uint n_cols; } p;
void main() {
    uint row = gl_WorkGroupID.x * 256u + gl_LocalInvocationID.x;
    if (row >= p.n_rows) { return; }
    float acc = 0.0;
    uint base = row * p.n_cols;
    for (uint k = 0u; k < p.n_cols; ++k) { acc = acc + w[base + k] * x[k]; }
    y[row] = acc;
}
```

Why it should hold: `acc = acc + w*x` is the same *expression shape* as the GEMM's
`a0 += w0 * xv0`, so whatever the backend does with it (contract to FMA or keep
`OpFmul`+`OpFadd`) it does the same to both; the k order is identical and `p.n_cols` is
2304 or 64, both exact. This is why the gate below is a bit compare, not an argument.
Latency is one dependent FADD chain per row, 2304 x ~4 cycles ~= 6.6 us at 1.4 GHz, i.e.
~13x faster than the ~89 us in-graph cost of the m=1 GEMM at these shapes (the isolated
one-shot A/B in `dense-diff` is 981 us cold, so use the in-graph number for the projection).

Wiring, both F32 arms of `dense_mat` (`serve-500k.rs:1956` and `:1967`):

```diff
-            else if row == k as u64 * 4 { (F32_GEMV_SPV, k, 1) }
+            else if row == k as u64 * 4 {
+                let seq = std::env::var("INKLING_SEQ_GEMV").is_ok()
+                    && (what.starts_with("ctrl_") || what == "dynk" || what == "dynv");
+                // 256 rows/WG, not 1: `dmat` builds the grid from rows_per_wg, and the
+                // seq kernel maps one thread per row inside a 256-thread WG.
+                if seq { (F32_GEMV_SEQ_SPV, k, 256) } else { (F32_GEMV_SPV, k, 1) }
+            }
```

Gate, in order:
1. `--check-gemv-seq`: for all six matrices (`ctrl_*` j=3, `dynk`, `dynv`), same x, both
   kernels, require `max_abs == 0.0` and identical bits, not cos.
2. `INKLING_FAST_FFNCTRL=1 INKLING_FAST_DYN=1 INKLING_SEQ_GEMV=1`, 16K QA set, fixed seed:
   must be 10/10 (the current default's score), not 9/10.
3. If 2 passes, flip the three defaults (`7dbe648`/`055f907`/`4c17a2f`) and re-run the
   `main-allold`/`main-allfast` p50 pair; expected ~59-61 ms at 16K instead of 73-77 ms.
4. The m1 counter must read `clean: 0` with no fast-GEMV flags set anywhere.

If step 1 fails on any matrix, the difference is evidence about which operand is *not* a
plain ascending-k F32 dot and that matrix keeps the GEMM.

**Not recommended:** flipping `INKLING_FAST_FFNCTRL`/`INKLING_FAST_DYN` on by default.
It is the 9/10 path (`4c17a2f` body: old 10/10, new 8/10 at q16d1/budget 32). P3 is the
way to get both.

## 8. Dependency on the GPU owner

No measurement was run. When the card is free, one job reproduces the per-name breakdown
in full (the script refuses if any `serve-500k`/`prefill-chain` process is live, so it
cannot collide with the co-tenant):

```powershell
# 104 lines, one per dispatch, from token 0; plus 8 logits hashes
scripts/m1-audit.ps1 -Tag m1-104 -Mode dump -Extra "INKLING_M1_LOG=all"
# expect: 24x "gemm ctrl_down_cur grid (1,1,1)", 24x ctrl_down_msg,
#         24x ctrl_gain grid (18,1,1), 24x ctrl_forget, 4x dynk, 4x dynv
```

`-Mode dump` also writes `--logits-hash` for 8 steps, which is the artifact needed to prove
P3 leaves the token stream unchanged (same hashes, 0 dispatches).

## Files not edited

Only this file (`docs/m1-audit.md`) was written. Read-only for this audit:

- `rust-engine/src/bin/serve-500k.rs` (working tree has an unrelated uncommitted sparse-KV
  diff in `q_sigma`/`fit_one`, lines ~958-1420; it does not touch the matmul path and was
  not modified)
- `rust-engine/src/bin/prefill-chain.rs`
- `rust-engine/src/gpu.rs`
- `rust-engine/shaders/prefill_gemm.comp`, `rust-engine/shaders/f32_gemv.comp`
- `rust-engine/shaders/*.spv` (checked by timestamp: `prefill_gemm_f32.spv` 2026-11-28
  17:39 is newer than `prefill_gemm.comp` 17:25, so the guards above are in the shipped
  binary; not rebuilt)
- `scripts/m1-audit.ps1` and the other `scripts/m1-*.ps1`
- every file under `results/raw/` (logs cited above are unmodified)
- no commit was made; `git status` still shows only the pre-existing modifications

## 2026-11-30 10:30 - P3 Gate 1: 312/312 bit-exact [M]

Worktree `C:\Users\kiash\inkling-500k-wt\m1seq`, branch `m1seq`, commit
`38e9fc5`. Raw: `results/raw/m1seq-gate1.log`.

The sequential GEMV was compared against the current m=1 GEMM at all 104 sites
(24 FFN-control visits x 4 matrices + 8 dynk/dynv), three input patterns each
(`sin`, `alt1e3`, `zero`):

```
seq-diff: 312 comparisons (3 patterns x 104 sites), 0 with a bit mismatch -> PASS
```

Every line reads `bits_diff 0  max_abs 0.000e0`. The run used `--ctx 16384`,
tag `q16d1` and a 2.0 GB bank; the comparison is over dense ctrl/dyn matrices,
so neither choice can affect it. The kernel is bit-identical, not merely close.

Remaining gates, both queued in `scripts/after-sweep.ps1`:

1. 16K QA 10/10 with `INKLING_M1_SEQ=1`
   (`scripts/bisect-qa.ps1 -Worktree ...m1seq -Tag m1seq-qa`).
2. 500K srv30 64-token greedy A/B: p50 <= 67 ms and a transcript identical to
   `results/raw/token-bank51-verify.txt`.

Price of the bit-exact order, measured arithmetic (not a benchmark): one
dependent FADD chain per row, ~2304 x 4 cycles ~= 6.6 us per ctrl matrix,
versus the tree-reduced GEMV's ~2 us and the 64-lane m=1 GEMM's ~89 us. The
projection is 0.7-1.0 ms/token of the 8.6 ms fast-path term - most of it, not
all; 4 independent rows per thread is the documented next step, and it must
pass Gate 1 again.

## 2026-11-30 11:12 - P3 Gates 2 and 3: QA clean, speed negative [M]

Gate 2: **16K QA 10/10** (`results/raw/regression-bisect/bisect-driver.log`,
11:06, tag `m1seq-qa2`), the same score as the m=1 GEMM reference. Gate 1 was
312/312 bit-exact.

Gate 3: 500K `srv30`, 64 greedy tokens:

| arm | p50 | tok/s | transcript |
|---|---:|---:|---|
| current default (m=1 GEMM) | 67 ms | 14.45 | `token-bank51-verify.txt` |
| **P3 seq GEMV** | **71 ms** | 13.50 | identical on all 10 content lines |

The m1 audit is `clean: 0` (the 104 sites are gone), and the two 18-line
transcripts differ only in the model/checkpoint path header and the timing
rows. P3 is therefore end-to-end bit-identical and QA-clean - and **4 ms
slower**.

Why: the seq kernel is one dependent FADD chain per row, and it is still 96
separate dispatches (4 per visit). The latency is not hidden, so the kernel
cost is higher than the m=1 GEMM's 64-lane waste it removes. The fast path's
8.6 ms was not the lane waste: it was the **j=3 fusion** (one dispatch instead
of four) plus the dynk/dynv fold. Removing the waste without the fusion loses.

Verdict: **P3 is rejected as a default.** The only remaining form is four
independent rows per thread (same per-row order, hides the chain), which must
pass Gate 1 again; its ceiling is the fast path's 8.6 ms, and that path is
still QA-blocked at 9/10 vs 10/10 on a single seed.



## 2026-12-04 - dispatch census at 128K: 2,912 dispatches / 1,675 barriers; the GEMV merge cannot reach 1,200 [M/A]

One GPU job (`scripts/disp-census.ps1`, `gpu-lock` owner `disp`), card otherwise idle,
`c7` (128K), `INKLING_SWA_LEGACY=1`, bank 3.0 / tail 8, temp 0. Raw:
`results/raw/disp/{count,visits,rpt,m1-all,e2e-legacy,e2e-fastffnctrl}.log`.

**Exact token census [M].** `--count-commands`: **2,912 dispatches, 1,675 barriers,
45 skipped-empty, 89 copies**. `INKLING_M1_LOG=all`: **865 matmul dispatches**
(761 GEMV + 104 row-tiled m=1 GEMM); the other **2,047** are elementwise, attention,
copies and control kernels. The 865 are disjoint and exact:

| matmul group | dispatches | composition |
|---|---:|---|
| ctrl_down_cur | 96 | 72 GEMV (j=0..2) + 24 GEMM (j=3) |
| ctrl_down_msg | 96 | 72 + 24 |
| ctrl_gain | 96 | 72 + 24 |
| ctrl_forget | 96 | 72 + 24 |
| q | 48 | 48 GEMV |
| rel | 48 | 48 GEMV |
| sink | 48 | 48 GEMV |
| gate | 48 | 48 GEMV |
| o | 48 | 48 GEMV |
| router | 48 | 48 GEMV |
| expert_gu | 48 | 48 GEMV (8-expert group) |
| expert_dn | 48 | 48 GEMV (8-expert group) |
| k | 44 | 44 GEMV (4 shared visits skip) |
| v | 44 | 44 GEMV |
| dynk / dynv | 8 | 8 row-tiled m=1 GEMM |
| head | 1 | 1 GEMV |
| **total** | **865** | 761 GEMV + 104 GEMM |

**Phase ablation [M, upper bound]** (`--bench-visits`, 8 tokens/arm). Skipping a phase
removes the following dispatches/barriers; phases overlap, so the counts are not additive
and the time deltas are confounded by routing, so time is the independent hot slope below.

| phase | dispatches removed | barriers removed | rpt ms/token |
|---|---:|---:|---:|
| pre | 824 | 272 | 11.57 (q 3.48 + k 2.12 + v 1.02 + rel -0.20 + sink 0.65 + gate 4.41 + conv 0.51 + append 0.72 + headqr -1.14) |
| ctrl | 576 | 120 | 0.44 |
| ffnmix | 240 | 192 | -0.19 |
| attn | 192 | 192 | 34.69 (global 23.73 + SWA 10.96) |
| ffnctrl (j=3) | 192 | 144 | **11.17** (legacy) / 2.20 (fast) |
| post | 184 | 192 | 2.59 (o 3.02 + ffnpost -0.43) |
| router | 144 | 144 | 0.65 |
| lookup | 144 | 96 | 1.66 |
| norms | 136 | 48 | 1.69 |
| hist | 240 | 96 | -1.06 |
| ffnpost | 96 | 96 | -0.43 |
| gu / dn | 48 / 48 | 48 / 48 | 7.07 / 4.29 |
| situ / wsum | 48 / 48 | 48 / 48 | 0.39 / 0.80 |
| copies | 28 | 28 | 1.21 |

Top 10 by time (rpt, ms/token): **attng 23.73, ffnctrl 11.17, attns 10.96, gu 7.07,
gate 4.41, dn 4.29, q 3.48, o 3.02, head 2.14, k 2.12**. The rpt sum is 78.80 ms vs
the same-window baseline 76.40 ms (the 2.4 ms is phase overlap/noise).

**Why the requested merge does not reach 1,200 [A + M].** The existing
`*_gemv_rows4` kernels bind **one** W buffer, one X and one Y, and use the four
accumulators for **four x rows of the same weight matrix** (`x_stride` is the only row
selector). They do not carry a per-row weight/x/y base. The 4 ctrl matrices and the
q/rel/sink/gate matrices are **different weights**, so the existing kernel computes the
wrong product if used as a group. A `rows4g` descriptor variant (4 W/X/Y bindings or a
per-row descriptor) is required. The arithmetic ceiling of a perfect 4x merge of **all**
865 matmuls is 2,912 - 649 = **2,263 dispatches**, still 1,063 above the 1,200 target.
To reach 1,200, at least 1,063 of the **2,047 non-matmul** dispatches must also be fused
(pre 536, ctrl 288, post 136, norms 136, hist 96, ffnpost 96, router 96, ffnctrl 96,
plus copies/attention). That is a visit-level elementwise fusion, not a GEMV-group
change. The per-row KV base in `attn_fast_rows4` is a **batching** feature (four
sequences against four KV bases); the lanes experiment already measured 0.98x and
non-bit-identical, so it is not a single-token dispatch lever.

**Same-window end-to-end control [M].** Legacy SWA vs `INKLING_FAST_FFNCTRL=1`,
one process each, decode 8, temp 0:

| arm | p50 | tok/s | dispatch | barrier | GB/s (3.49 GB/token) |
|---|---:|---:|---:|---:|---:|
| legacy (control) | **82 ms** | 11.71 | 2,912 | **1,675** | 42.6 |
| fast ffnctrl | **76 ms** | 12.95 | 2,912 | **1,651** | 45.9 |

The fast arm replaces 96 row-tiled m=1 GEMMs with 96 f32 GEMVs (**104 -> 8** m=1 GEMMs)
and saves 8.97 ms of the ffnctrl slope, but **not one dispatch**; it is the known 9/10-QA
path, so it stays opt-in. The gate p50 <=100 ms passes in both arms. The 1e-6 gate is
met by the unchanged legacy path; the fast arm is a different arithmetic order and is not
claimed as 1e-6/QA. No GEMV-group merge is landed: the existing kernel cannot express
it, and even if it could, the target would still be 2,263.

**Next.** (1) `rows4g` with four W/X/Y bindings, gate 1e-6 per row, expected 865 -> 217
matmul dispatches / 2,264 total. (2) A visit-level `pre+ctrl+post` elementwise fuse,
target <=1,200 and p50 <=70 at 128K. (3) Only then revisit the per-row KV base; it is a
batching lever, not the m=1 dispatch term.


## 2026-12-04 - KV double sweep: the 5.126 GB is 8 bank reads (1/3/3/1), not scores+vsum [M/A]

The dispatch census's attention group (192 dispatches, 34.69 ms/token at 128K) reads the
4 global q4 banks. The read count is taken from `make_visits`: global layers 5, 11, 17, 23
are visited 1, 3, 3, 1 times, because the pass-1/2 visits of 11/17 are `shared` and use the
pass-0 slot. Stored pass-0 banks: **2,562,755,712 B = 2.563 GB** (srv30 s05/s11/s17/s23);
8 bank reads = **5.126 GB/token** (0.641 GB/bank). The "2x" is the average 8/4; 11/17 are
3x, 5/23 1x. The two-pass attention reads K (scores) and V (vsum) as distinct bytes once
each; the one-pass `attn_fast` reads both in one kernel. There is no scores+vsum double read
of the same byte.

The exact fusion (4 bank reads, 2.563 GB) needs the pass-1/2 queries at pass-0 time. The
pass-0 attention output feeds layers 12..23 before the pass-1 query exists; the queries are
sequential. Terminal sharing (pass-2 bank for all) is the quality-swap form, and its dump
gate failed: K/V 42-105% across passes, output 27-64% vs the 6.15% gate
(`results/raw/kv-terminal/`, `docs/kv-terminal.md`). Best exact read count with the current
graph: **8**; best approximate: 4, quality-gated out.

Bytes/token (500K): current **8.70** (2.811 weights + 5.126 KV + ~0.76 other); exact-fusion
hypothetical **6.14**. The 6.3 GB gate is **not met**; the 6.14 is [P], blocked by the query
dependency, not by a kernel. 128K control p50 82 ms (legacy) / 76 ms (fast ffnctrl); 500K
prior 17.0 tok/s. Next: a pass-fused loop schedule or a verified fixed point, then the
2.563 GB read.


## 2026-12-04 - ffnctrl block: 192 dispatches / 10.6 ms; the fast path is -9.66 ms and 9/10, not a 1e-6 fusion [M/A]

The 192 launches are **8/visit x 24 visits**: 4 control GEMVs (`down_cur`, `down_msg`,
`gain`, `forget`) and 4 elementwise stages (`msg`, `pair`, `add`, `apply`). The
`visit-bench ffnctrl` cell **34.16 ms** is the `A_FFNCTRL` **skip** arm
(`results/raw/ab-an.log:32`); it is the block's upper-bound saving, not a fused kernel.
The block costs **10.6 ms** at 108 us/dispatch and 1.1 MB of weights (10.6 GB/s).

The implemented `INKLING_FAST_FFNCTRL=1` path swaps the 4 old prefill GEMMs for 4 f32
GEMVs, keeps 2,912 dispatches, cuts barriers 1,675 -> 1,651, and measures **76.40 -> 66.74
ms rpt** (-9.66) and **82 -> 76 ms e2e** (-6.0) in the dispatch-test window. It is the
known **9/10** path; the f32 dot order is not the prefill GEMM order, so it does **not**
meet 1e-6. A true 1e-6 fusion must group the old GEMMs (down pair, gain pair) and the
stages, 192 -> 96 dispatches; it cannot remove the 4 GEMV kernels' time and has not been
built. The 128K c7 10Q QA is 9/10 on the base binary; the fast path's 128K QA is not
re-run. The p50 <=36 / tok/s >=27 gate is **not measured**: the v40c 500K prefill held the
card; `scripts/ffnctrl-gate.ps1` is queued behind `scripts/ffnctrl-queue.ps1`.


## The 72 B q4 KV row in the m=1 path (2026-12-04)

The m=1 token reads 8 global visits x 8 KV heads x (K+V) and 8 B of each 80 B row are
never read. The repack removes them: K+V 160 -> 144 B/key/head, **-0.512 GB/token** at 500K
(-0.139 at 128K), **2.18 ms** at the measured 237 GB/s; in the V40 cell (V already 40 B) the
K-only repack is -0.256 GB. Layout proof: 8,008,112 real rows, 0 differing bytes
(`docs/k9-apply.md` §10). Engine: branch `kv72` @ `f5ccae4`, `INKLING_KV72=1`, the 80 B path
unchanged by default; on-load 80->72 repack, flag-selected scores/vsum/fused4/append/window
readers, the remaining readers guarded. Gate: bit-identical token ids + `dattn max_abs = 0`,
p50 <= control, then 500K 10Q >= 6/10. **Status: code compiles and is committed; the GPU
tests are queued behind the 500K V40 capture (v40c).**

**Test result (22:00): FAIL.** The 72 B path is not landed: at 128K the control's answer ids
are valid and the `INKLING_KV72=1` arm is `logits nan=200058/200058` (all-zero ids); the fused
and 16K variants hard-crash. The default 80 B path is untouched. The CPU layout proof
(0/8,008,112 rows) stands; the bug is in the engine conversion (scale/nibble address or an
append/OOB). The -0.512 GB figure is not realized; no p50/QA claim. Debug next: dump one
loaded K row vs `repack72`, check the 72 dispatch's `max_keys`, then 16K no-resize.

## 2026-12-04 - bank sweep 500K: 3.0/tail8 176.4 ms vs 4.29/tail16 79.6 ms (2.22x); the 500K product bank is wrong [M/P]

The R8 128K default (pin 3.56 / tail 26 / store 4.00) is not a 500K config: at
`ctx 499995` the 5.1 GB bank cannot fit. The sweep ran the grid
`INKLING_TAIL_SLOTS {8,16,26} x INKLING_BANK_MB {2048,3072,4096}` plus the compiled default
under `window-gate`; the grid builds failed on device/host allocation (sequential-run
pressure), and only the 3.0/8 control ran.

| config | plan | p50 | cold MB/tok | hit % | result |
|---|---|---:|---:|---:|---|
| t8_b3000 (clamp control, ADMISSIBLE 271 GB/s) | pin 2.53 / tail 0.47 / store 5.04 | **176.4** | 95.0 | 90.58 | fit |
| t16_b4290 (run75, prior clean session) | pin 3.35 / tail 0.94 / store 4.21 | **79.6** | 40.9 | ~94 | fit |
| t8_b2048 | pin 1.58 / 0.47 / 5.99 | - | - | - | fail, 1.34 GB device alloc |
| t8_b3072 | pin 2.60 / 0.47 / 4.96 | - | - | - | fail at 20/24 |
| t8_b4096 | pin 3.62 / 0.47 / 3.94 | - | - | - | fail |
| t16_b2048 / b3072 / b4096 | pin 1.10-3.15 / 0.94 / 6.46-4.41 | - | - | - | fail |
| t26_b2048 / b3072 / b4096 | pin 0.51-1.54 / 1.54 / 7.05-6.03 | - | - | - | fail |
| default (5.1/26) | pin 3.56 / 1.54 / 4.00 | - | - | - | fail at 500K |

**Best fit:** 4.29 GB bank, tail 16 (pin 3.35 / store 4.21), the `run75` plan. The three
full-q4 bank reads at 500K are what the 3.0/8 config starves: cold **95.0 -> 40.9 MB/tok**
(2.3x less), hit **90.6 -> ~94%**, p50 **176.4 -> 79.6 ms**, **2.22x**. Dispatch and
barrier are unchanged (2,792 / 1,555); the bank changes residency, not the graph.

The 128K default (4 GiB, 59 ms, cold 13.4-21.6 MB/tok) is fine; the 500K 3.0/8 control
was the wrong product config. The 176 vs the 128K 63-95 is bank + context; the bank part
at 500K is the 2.22x above. The 4.096/16 grid cell failed in the sequential sweep; the
4.29/16 prior clean run proves it fits (allocated 12.53 GB, device 8.32 GB).

**Fix:** 500K launch `INKLING_BANK_MB=4290`, `INKLING_TAIL_SLOTS=16`; keep 128K at the
4 GiB / tail 26 default. The same-window A/B (3.0/8 vs 4.29/16) was queued behind another
agent's 250K combo + v40 pack (commit 88%); the cross-session pair above is the evidence
for the change, the A/B is the confirmation. Mechanism: cold traffic/residency, not
eviction policy; the 4.29 pin+tail holds 2.3x more expert bytes per token.


## 2026-12-04 - bank default 4.29/16 at 500K: same-window A/B is 1.045x, not 2.22x; cold traffic is not the p50 term [M]

The 4.29/16 default is now in the engine for `ctx > 262144` (4290 MB, tail 16; explicit
env wins; the chosen config is logged at startup as `expert bank config: ...`). The
same-window ADMISSIBLE run (`window-gate` FAST, 268/271 GB/s) corrects the cross-session
2.22x:

| arm | p50 | tok/s | cold MB/tok | hit % | allocated |
|---|---:|---:|---:|---:|---:|
| 3.0 / tail 8 | **177.0 ms** | 5.58 | 95.0 | 90.58 | 12.05 GB |
| 4.29 / tail 16 (default) | **169.4 ms** | 5.80 | 23.6 | 97.52 | 12.52 GB |
| **ratio** | **1.045x** | | | | |

The cold traffic falls **4.0x** and the hit rate rises **+6.9 points**, but the p50 moves
**7.6 ms (4.3%)**. The 2.22x was **decode-length + window confounded**: the 79.6 ms cell
is `run75`'s 255-token median, the 176.4 ms cell is a 16-token p50 whose first tokens carry
the cold misses; the same-window 16-token pair is 177 vs 169. The bank is a
residency/hit-rate lever, not a 2.8x token lever. The 1.5x gate **FAILS**.

The fit tests all build: **4.096 / 4.5 / 5.0 GB at tail 16**, allocated **12.52 GB** each;
the largest tested is **5.0/16** (pin 4.05 / tail 0.94 / store 3.51), cold **19.69
MB/tok**, hit **97.89%**, p50 **168.2 ms** (decode 8) - 1 ms better than 4.29, not a new
product. The compiled 5.1/tail 26 still fails at 500K; 4.29/16 is the safe default.

The 10Q QA at 500K with the shipping sampler and the default bank is **5/10** (gate
>=6 **FAIL**). The base `srv30` is 5/10 quote-verified / 6/10 machine; the bank changes
residency only, so the QA is not a bank regression, but the 500K product row is not
shippable at 6/10. The product cell remains 128K; 500K stays a research context.

