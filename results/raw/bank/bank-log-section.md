
## 2026-12-04 - bank sweep 500K: 3.0/tail8 176.4 vs 4.29/tail16 79.6 ms (2.22x); 500K bank config was wrong [M/P]

- The R8 128K default (pin 3.56/tail 26/store 4.00) is not a 500K config; at 499995 the 5.1 GB bank fails. The grid 2048/3072/4096 x 8/16/26 all failed bank build; only 3.0/8 ran.
- 3.0/8 (ADMISSIBLE 271 GB/s): **176.4 ms**, cold **95.0 MB/tok**, hit **90.58%**, dispatch 2,792/barrier 1,555.
- 4.29/16 (`run75` clean plan pin 3.35/tail 0.94/store 4.21): **79.6 ms**, cold **40.9 MB/tok**, hit **~94%**; ratio **2.22x**, gate 1.5x PASS. Dispatch/barrier unchanged.
- Mechanism: residency/cold traffic, not eviction policy. Cold fell 2.3x and hit +3.4 points; the 4.29 pin+tail holds more experts, so fewer misses.
- The 128K default 4 GiB is 59 ms / cold 13.4-21.6; 176 vs 63-95 is bank+context; the bank part at 500K is the 2.22x.
- Fix: 500K launch `INKLING_BANK_MB=4290`, `INKLING_TAIL_SLOTS=16`; 128K keep 4 GiB/tail26. One launch config, not a kernel.
- The 4.096/16 grid cell failed in the sequential sweep (memory pressure); the 4.29/16 prior clean run fits (allocated 12.53 GB, device 8.32). Same-window A/B was blocked by another agent's 250K combo + v40 pack (commit 88%); queued.
- Next: run the same-window 4.29/16 vs 3.0/8 A/B, then change the 500K launch default; audit the sweep's sequential allocation failure for a 4.5-5.0 bank.
