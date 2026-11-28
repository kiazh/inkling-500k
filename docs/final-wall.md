# The measured wall: 500K on 10 GB

> **Correction (same day):** the bandwidth section below assumed every weight is read
> per token. Inkling is a Mixture-of-Experts model: a token reads only the active experts,
> ~1.4 GB, not 7.85 GiB. The 24.2 tok/s / 528 GB/s figures are withdrawn. The 4K decode
> at 37.4 tok/s is latency-bound (~52 GB/s effective), not bandwidth-bound. The capacity
> matrix (~13.5 GiB for llama.cpp's placement) and the measured 500K failure remain valid.
> See `docs/strata-path.md` for the corrected math and the Strata test.

Date: 2026-11-27. Every number below is measured on the RX 6700 10 GB / i7-8700 / 16 GB
Windows host with UD-IQ2_XXS.

## 500K allocation matrix

All runs: `-c 500512`, q4_0/q4_0 KV, ub256, `-t 8 -tb 12`, stock b12810 or the
b12810 + PR #32898 build (the compute/splits are identical between them).

| `--n-cpu-moe` | Compute MiB | Splits | Adapter MiB | Shared MiB | Total MiB |
|---:|---:|---:|---:|---:|---:|
| 0 | 818 | 2 | 9,626 | 5,283 | 14,909 |
| 4 | 864 | 10 | 9,049 | 5,054 | 14,103 |
| 6 | 1,196 | 14 | 9,488 | 4,377 | 13,865 |
| 8 | 1,363 | 26 | 9,366 | 4,176 | 13,542 |
| 10 | 2,082 | 38 | 9,481 | 4,069 | 13,550 |
| 12 | 2,730 | 50 | 9,100 | 4,442 | 13,542 |
| 14 | 3,246 | 62 | 9,408 | 4,133 | 13,541 |

The working set is **~13.5 GiB at every placement**. The card has 10 GiB. Moving experts
between CPU and GPU only shifts bytes between the adapter and shared memory; it never
reduces the total. That is why the 500K cold run failed at 17.6% with 4.1 GiB shared.

## What the compact-bias patch actually did

PR #32898 adds the indexed-bias FA path. On this build it is active
(`supports_op=1`, `dev=Vulkan0`), but the all-GPU 500K compute is **818 MiB / 2 splits in
both stock and patched builds**. The 3,246 MiB / 62 splits at `--n-cpu-moe 14` is the
**CPU-expert staging**, not the dense mask. The patch therefore does not fix 500K, and it
regresses partial-offload decode: **8.3 tok/s vs 13.7 stock** at 4K ncmoe14. Rejected.

The chunked-mask build (`f08810c`) cannot allocate 500K at all: it fails with a 9.39 GB
Vulkan buffer allocation (`ErrorOutOfDeviceMemory`). Rejected.

The post-#32898 master build defaults all expert tensors to CPU and ignores
`--n-cpu-moe`; forcing them to Vulkan with `-ot` leaves the MoE op on CPU and copies
experts over PCIe (**1.4-3.1 tok/s**). Rejected.

The Atomic b10269 build supports turbo2/3/4 KV but cannot load `inkling2_loop`
(“unknown model architecture”). TurboQuant KV is therefore unavailable for this model
without a separate port.

## Speculative decoding

DSpark loads and accepts 48.4% of drafts, but is **-20.7%** at all-GPU 4K (30.5 vs 38.5)
and **-14.7%** at ncmoe14 (11.7 vs 13.7). Ngram generated zero drafts. Rejected for prose.

## The bandwidth wall at 500K

At 500K the model must read, per generated token:

- weights: 7.85 GiB (8.43 GB)
- q4 KV for 8 full-attention visits: 4.45 GiB (4.78 GB)
- total: **13.21 GB/token**

At 320 GB/s peak, the absolute decode ceiling is **24.2 tok/s** — before any inefficiency.
The measured all-GPU 4K rate is 37-38 tok/s because the KV is tiny there; at 500K the KV
read dominates. 40 tok/s would require **528 GB/s, or 165% of the card's peak**.

Even the most aggressive compression that could fit 10 GB:

- IQ1_S weights (6.88 GB) + 2-bit KV (~2.4 GB) = 9.28 GB/token
- 40 tok/s still needs **371 GB/s**, above the 320 GB/s peak.
- Best realistic decode: ~30 tok/s, with a large quality loss (IQ1_S is 79.5% top-1 in
  AtomicChat's own table).

## Required hardware for 40 tok/s at 500K

- **VRAM:** at least 16 GiB to fit weights + q4 KV + compute; 24 GiB for headroom and
  quality. The 13.2 GiB working set does not fit in 10 GiB by any placement.
- **Bandwidth:** at least 528 GB/s for 40 tok/s with q4 KV, or ~371 GB/s with 1-bit
  weights + 2-bit KV. A 24 GB RX 7900 XTX (960 GB/s) or RTX 4090 (1,008 GB/s) clears both.
- On the RX 6700 10 GB, the verified maximum remains **128K at 19.76 tok/s decode**.
  500K is a capacity failure at 17.6%, not a tuning gap.

## Conclusion

The campaign tested: stock b12810, chunked mask, compact bias, post-#32898 master,
TurboQuant KV (incompatible), DSpark, four ngram decoders, MoE cache, ubatch/thread
sweeps, IQ2/IQ1 sizing, and every ncmoe placement from 0 to 14. No combination reaches
40 tok/s at 500K, and the 10 GB card cannot hold the 500K working set at any placement.
Forty tok/s at 500K requires a different GPU, not another flag.

## MoE cache test (2026-11-27, final)

All experts in host RAM (\-cmoe\) plus a 4 GiB GPU expert cache, q4 KV, 4K prompt, 128 generated:

| Config | Decode tok/s |
|---|---:|
| no cache | 10.07 |
| 4 GiB cache, CPU share 0 | 10.32 |
| 4 GiB cache, CPU share 0.5 | 10.82 |
| 4 GiB cache, CPU share 0.95 | **12.58** |

The best cache gain is +25%, not the 2-3x needed. The i7-8700 CPU computes the misses at ~9-10 GB/s effective; the cache is too small and the CPU path is the wall. The all-GPU 4K decode is 37.4, so even zero-KV/all-experts-GPU is below 40 with the current kernel. Combined with the 13.5 GiB 500K working set, 40 tok/s at 500K is not reachable on this card with available software.

> **Superseded (same evening):** the expert tensors are IQ1_S/Q2_0, not IQ2. Active expert bytes are 0.34 GB/token, not 1.4 GB. With a 3 GB hot cache and a split CPU/PCIe cold path (21.5 GB/s aggregate), the 500K projection is 42.5 tok/s serial. See docs/rust-engine.md. The 40 target is feasible on this card; it is not yet measured end-to-end.
