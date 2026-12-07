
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
| hist | 96 | 96 | -1.06 |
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
