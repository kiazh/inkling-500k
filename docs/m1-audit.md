# The m=1 GEMM audit

Status: complete for Tasks 1 and 4, and for the measured per-kernel A/B of Task 3.
The after *token* is projected, not measured: the card was held by a co-tenant
session for the whole window. Every place a number is projected is labelled.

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

