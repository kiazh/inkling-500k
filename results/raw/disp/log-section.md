
## 2026-12-04 - disp census 128K: 2,912 dispatches / 1,675 barriers; GEMV merge ceiling 2,263, target 1,200 needs elementwise fusion [M/A]

- One job (`scripts/disp-census.ps1`, gpu-lock `disp`), c7 128K, `INKLING_SWA_LEGACY=1`, bank 3.0/tail 8, temp 0. Raw `results/raw/disp/`.
- `--count-commands` **2,912 dispatch / 1,675 barrier / 89 copy**; `INKLING_M1_LOG=all` **865 matmul** (761 GEMV + 104 m=1 GEMM), **2,047 non-matmul**.
- Exact top counts: ctrl_down_cur/down_msg/gain/forget **96 each** (72 GEMV + 24 GEMM), q/rel/sink/gate/o/router/experts **48 each**, k/v **44**.
- rpt top time (ms/token): attng 23.73, ffnctrl 11.17, attns 10.96, gu 7.07, gate 4.41, dn 4.29, q 3.48, o 3.02, head 2.14, k 2.12.
- The `*_gemv_rows4` kernels bind **one W** and four x rows; they cannot group the four different ctrl/q weights. A `rows4g` per-row descriptor kernel is the missing piece.
- Even a perfect 4x merge of all 865 matmuls is **2,912-649 = 2,263**, above the 1,200 target by 1,063. The target requires fusing the 2,047 elementwise/attention/copies (pre 536, ctrl 288, post 136, norms 136, hist 96, ffnpost 96, router 96, ffnctrl 96).
- Same-window e2e (decode 8): legacy **82 ms p50 / 11.71 tok/s / 2,912 / 1,675 / 42.6 GB/s**; `INKLING_FAST_FFNCTRL=1` **76 ms / 12.95 / 2,912 / 1,651 / 45.9 GB/s**. Both pass p50 <=100; the fast arm is the known 9/10-QA path and is opt-in.
- No GEMV-group merge landed: the existing kernel cannot express it and the target is arithmetically out of reach for that class. The 1e-6 gate is met only by the unchanged legacy path; the fast arm changes arithmetic order.
- Next: `rows4g` (4 W/X/Y, gate 1e-6, 2,264 total), then a visit-level `pre+ctrl+post` fuse targeting <=1,200 and p50 <=70. Per-row KV base is a batching lever (lanes 0.98x, non-bit-identical), not the m=1 term.
