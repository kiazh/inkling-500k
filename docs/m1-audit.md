# The m=1 GEMM audit

Status: in progress (measurements land in the same commit).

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
does three things: it enumerates every matmul on the decode path, it measures all
of them with the in-graph slope method, and it installs a permanent detector so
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
router. All numbers below are hot-repeat marginal, us per occurrence, from
`base-probe-rpt.err` (old kernels) and `gemvfix-rpt.err` (new kernels).

TBD

## Task 3 - fixes and proofs

TBD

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

Cost when off: one relaxed load in `m1_note` and (for GEMMs only) one relaxed
add. The GEMV path has no add. The detector is independent of the ablation
machinery (`ABL`) and of `RPT_BIT`.

The first token under `INKLING_M1_LOG=1` printed 21 distinct matmuls (the table
above); after the fixes the same run prints `clean: 0` and no ALARM line.

## Honesty notes

TBD
