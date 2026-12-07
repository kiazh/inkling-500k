
## 2026-12-04 - KV double sweep: the 5.126 GB is 8 bank reads (1/3/3/1), not scores+vsum [M/A]

The dispatch census's attention group (192 dispatches, 34.69 ms/token at 128K) reads the
4 global q4 banks. The read count is taken from `make_visits`: global layers 5, 11, 17, 23
are visited 1, 3, 3, 1 times, because the pass-1/2 visits of 11/17 are `shared` and use the
pass-0 slot. Stored pass-0 banks: **2,562,755,712 B = 2.563 GB** (srv30 s05/s11/s17/s23);
8 bank reads = **5.126 GB/token** (0.641 GB/bank). The "2x" is the average 8/4; 11/17 are
3x, 5/23 1x. The two-pass attention reads K (scores) and V (vsum) as distinct bytes once
each; the one-pass `attn_fast` reads both in one kernel. There is no scores+vsum double read
of the same byte.

The exact fusion (4 bank reads, 2.563 GB) needs the pass-1/2 queries at pass-0 time. The
pass-0 attention output feeds layers 12..23 before the pass-1 query exists; the queries are
sequential. Terminal sharing (pass-2 bank for all) is the quality-swap form, and its dump
gate failed: K/V 42-105% across passes, output 27-64% vs the 6.15% gate
(`results/raw/kv-terminal/`, `docs/kv-terminal.md`). Best exact read count with the current
graph: **8**; best approximate: 4, quality-gated out.

Bytes/token (500K): current **8.70** (2.811 weights + 5.126 KV + ~0.76 other); exact-fusion
hypothetical **6.14**. The 6.3 GB gate is **not met**; the 6.14 is [P], blocked by the query
dependency, not by a kernel. 128K control p50 82 ms (legacy) / 76 ms (fast ffnctrl); 500K
prior 17.0 tok/s. Next: a pass-fused loop schedule or a verified fixed point, then the
2.563 GB read.
