
## 2026-12-04 - bank default 4.29/16 at 500K: same-window 1.045x, not 2.22x; cold 4x cut is 4.3% of p50 [M]

- Engine default now: `ctx > 262144` -> `INKLING_BANK_MB=4290`, `INKLING_TAIL_SLOTS=16` if unset; `<=262144` keeps the compiled default. The chosen config is logged at startup (`expert bank config: ...`). Explicit env always wins.
- Same-window ADMISSIBLE (window-gate FAST 268/271 GB/s): 3.0/8 **177.0 ms**, 4.29/16 **169.4 ms**, ratio **1.045x**; the >=1.5x gate **FAILS**.
- Cold **95.0 -> 23.6 MB/tok** (4.0x less), hit **90.58 -> 97.52%**; the p50 moves **7.6 ms (4.3%)**. The cold traffic is not the p50 term.
- The prior 2.22x was **decode-length + window confounded**: 79.6 ms is `run75`'s 255-token median; 176.4 ms is a 16-token p50 whose first tokens carry the cold misses. The same 16-token pair is 177 vs 169.
- Fit: **4.096 / 4.5 / 5.0 GB tail16 all build**, allocated **12.52 GB**; largest tested **5.0/16** (pin4.05/tail0.94/store3.51), cold **19.69 MB/tok**, hit **97.89%**, p50 **168.2 ms** (decode8) - 1 ms over 4.29. 5.1/tail26 still fails at 500K.
- 10Q QA with the shipping sampler and the default bank: **5/10**, gate **FAIL** (base srv30 5/10 quote-verified / 6/10 machine; the bank is residency-only, so not a bank regression).
- Product row: 500K 4.29/16 at p50 169/16-token and QA 5/10 is **not shippable** at the 6/10 gate; the shipping cell remains 128K. Stop chasing the bank; the 500K term is not cold traffic.
- Next: attention/weights at 500K, and re-baseline the 500K QA before any product claim.
