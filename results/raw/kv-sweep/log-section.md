
## 2026-12-04 - KV double sweep: 5.126 GB read is 8 bank reads (1/3/3/1), not scores+vsum; exact fusion is a loop-graph change [M/A]

- `make_visits`: global layers 5/11/17/23 visited 1/3/3/1 times; pass-1/2 of 11/17 share the pass-0 slot. Read count per bank **1/3/3/1**, total **8**.
- Stored srv30 s05/s11/s17/s23 = **2,562,755,712 B = 2.563 GB**; 8 bank reads = **5.126 GB/token** (0.641 GB/bank). The 2x is 8/4 average; 11/17 are 3x, 5/23 1x.
- The two-pass attention reads K (scores) and V (vsum) as distinct bytes once each; `attn_fast` reads both in one kernel. There is **no scores+vsum double read** of the same byte.
- Exact 4-bank fusion (2.563 GB) needs the pass-1/2 queries at pass-0 time. The pass-0 output feeds layers 12..23 before the pass-1 query exists; sequential. Terminal sharing is the quality-swap form; probe K/V 42-105%, output 27-64% vs 6.15% gate (`results/raw/kv-terminal/`). Not quality-neutral.
- Bytes/token 500K: current **8.70** (2.811 weights + 5.126 KV + ~0.76 other); exact-fusion hypothetical **6.14** [P]. Gate **6.3 not met**; best exact read count **8**, best approximate 4 (gated out).
- 128K p50: **82 ms legacy**, 76 ms fast ffnctrl (same window, prior commit); 500K prior **17.0 tok/s** best bank. The `--fused`/500K job did not complete: bank build stopped while a 7.8 GB CPU `llama-quantize` held RAM; lock released, no serve process.
- Next: a pass-fused loop schedule (or a verified fixed point passing 6.15%) to make the 3 queries available before the bank sweep, then the 2.563 GB read. A kernel-only fusion is blocked by the query dependency.
