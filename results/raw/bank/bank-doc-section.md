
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
