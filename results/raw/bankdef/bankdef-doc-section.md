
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
