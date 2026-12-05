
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
