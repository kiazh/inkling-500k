
## 2026-12-04 - R8 ffnctrl: 34.16 ms is the skip arm, not a fusion [M/A]

The R8 line "ffnctrl fusion -10.6 ms (44.76 -> 34.16, 29.3 tok/s)" is the
`--bench-visits ffnctrl` **ablation** arm: `A_FFNCTRL` skips the block. It measures the
block's cost, not a fused kernel (`results/raw/ab-an.log:32`, `ab-iq2.log`). The block is
**192 dispatches = 8/visit x 24 visits**: 4 control GEMVs (`down_cur`, `down_msg`, `gain`,
`forget`) + 4 elementwise stages (`msg`, `pair`, `add`, `apply`). At 108 us/dispatch and
1.1 MB of weights, the block is **10.6 GB/s** and 10.6 ms; the 34.16 cell does zero work.

The implemented real fast path is `INKLING_FAST_FFNCTRL=1`: the 4 old prefill GEMMs are
replaced by 4 f32 GEMVs. It keeps the 192 dispatches (4 GEMVs + 4 stages), drops barriers
1,675 -> 1,651, and measured, in one window:

| arm | p50 | tok/s | dispatch | barrier | source |
|---|---:|---:|---:|---:|---|
| legacy | 76.40 ms (rpt) / 82 ms (e2e) | 11.71 | 2,912 | 1,675 | `results/raw/disp/` [M] |
| fast ffnctrl | 66.74 ms (rpt) / 76 ms (e2e) | 12.95 | 2,912 | 1,651 | `results/raw/disp/` [M] |

So the real kernel swap is **-9.66 ms rpt / -6 ms e2e**, 91%/57% of the skip upper bound,
and it is the known **9/10-QA** path (16K; 128K c7 base is 9/10). It does **not** meet the
1e-6 gate: the f32 GEMV dot order differs from the prefill GEMM.

Projection, not measurement: if the An same-window fast path captures 9.0 of the 10.6 ms,
44.76 -> **35.8 ms = 27.9 tok/s**; the <=36 / >=27 gate is borderline [P]. The 30-34 tok/s
cell needs the 72 B KV repack (-0.5 ms, bit-exact) and the IQ4_XS lane map (-4.2 [P]) on
top. The true 1e-6 fusion (grouping the 4 old GEMMs 4 -> 2 and the 4 stages 4 -> 2, same
per-row order) is **not implemented**; it caps at 192 -> 96 dispatches and cannot save the
full 10.6 ms because the block's time is the 4 GEMV kernels, not the 192 launch count alone.
The GPU was held by the v40c 500K prefill (chunk 14/61 at 19:26) for the whole window; the
same-window gate is queued (`scripts/ffnctrl-gate.ps1`, `scripts/ffnctrl-queue.ps1`).
