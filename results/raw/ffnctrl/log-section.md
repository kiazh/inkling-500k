
## 2026-12-04 - ffnctrl: 34.16 ms is the skip arm; the real fast path is -9.66 ms / 9-10 QA; 128K product gate queued [M/A/P]

- The R8 "ffnctrl fusion -10.6 ms (44.76 -> 34.16 = 29.3 tok/s)" is the `--bench-visits ffnctrl` **ablation** (`A_FFNCTRL`), i.e. the block is skipped. It is the block's upper-bound saving, not a fused kernel (`results/raw/ab-an.log:32`).
- The block is **192 dispatches = 8/visit x 24**: 4 control GEMVs (`down_cur/down_msg/gain/forget`) + 4 elementwise stages (`msg/pair/add/apply`), 108 us/dispatch, 1.1 MB of weights, **10.6 GB/s**, 10.6 ms.
- The implemented real path `INKLING_FAST_FFNCTRL=1` swaps 4 prefill GEMMs for 4 f32 GEMVs; dispatch stays 2,912, barrier **1,675 -> 1,651**, p50 **76.40 -> 66.74 ms rpt** (-9.66) / **82 -> 76 ms e2e** (-6.0), same window (`results/raw/disp/`).
- It is the known **9/10** path (16K; 128K c7 base 9/10), not 1e-6: the f32 dot order differs from the prefill GEMM. A true 1e-6 fusion would group the old GEMMs 4 -> 2 and stages 4 -> 2 (192 -> 96), but it cannot remove the 4 GEMV kernels' time; not built.
- Projection [P]: An same-window 44.76 - ~9.0 = **35.8 ms / 27.9 tok/s**, borderline for the <=36 / >=27 gate. The 30-34 cell needs the 72 B KV repack (-0.5, bit-exact) and the IQ4_XS lane map (-4.2 [P]).
- The 128K product gate (control/fast + 10Q) is **not measured**: the v40c 500K prefill held the card (chunk 14/61 at 19:26). `scripts/ffnctrl-gate.ps1` is queued behind `scripts/ffnctrl-queue.ps1` under `window-gate`; ADMISSIBLE is printed before any number.
- No product row is claimed. Next: when the queue finishes, read `results/raw/ffnctrl/ffnctrl-summary.json`; if fast p50 <=36 and QA >=9/10, the row is 128K/9-10/~28-29 tok/s; else group the old GEMMs or accept the speed.
