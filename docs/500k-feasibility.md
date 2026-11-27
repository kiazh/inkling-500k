# 500K at 40 tok/s: the hard wall

This is the memory/bandwidth arithmetic for the requested 40 tok/s at 500K on the
10 GB RX 6700. It is not a prediction of the 500K run; it explains what the run can and
cannot reach.

## Resident budget

| Item | Size |
|---|---:|
| UD-IQ2_XXS weights | 7.85 GiB |
| 500K q4_0 KV (8 global visits + local SWA) | ~4.45 GiB |
| Compute arena at ub256 (measured allocation) | ~3.2 GiB |
| Total if all resident | ~15.5 GiB |
| VRAM | 10 GiB |

Even KV + weights alone are ~12.3 GiB, before compute. At least ~2.3 GiB must live in host
memory, and the measured ub256 allocation uses ~14 CPU expert layers to make room.

## Why CPU-offloaded experts cap decode

`--n-cpu-moe 14` moves roughly 14/24 of the 6.4 GiB expert weights to host: about
3.7 GiB of active expert bytes per token (top-8 of 128 experts, all 48 visits).

| Host read bandwidth | Time for 3.7 GiB | Decode ceiling before GPU work |
|---:|---:|---:|
| 40 GB/s | 93 ms | ~10.7 tok/s |
| 60 GB/s | 62 ms | ~16 tok/s |
| 80 GB/s | 46 ms | ~21 tok/s |
| 150 GB/s | 25 ms | ~40 tok/s |

The CPU in this machine has nowhere near 150 GB/s of useful expert-read bandwidth. The
40 tok/s target therefore requires **all weights resident on the GPU**, not a faster CPU
path.

Measured 4K decode versus host-resident expert layers (stock b12810, q4 KV, ub256, 12
threads, 128 generated tokens):

| `--n-cpu-moe` | Decode tok/s | p50 ms |
|---:|---:|---:|
| 0 | 37.4 | 26.4 |
| 8 | 20.0 | 47.6 |
| 10 | 16.7 | 58.2 |
| 12 | 14.4 | 68.4 |
| 14 | 12.6 | 78.4 |

Each host-resident expert layer costs roughly 1.9 tok/s at 4K. The 500K placement is 14,
so its short-context decode is 12.6 tok/s before depth-related attention cost.

## Measured all-GPU ceiling (4K, q4 KV, 2026-11-27)

The 4K screen isolates the decode ceiling with every layer on the GPU: **37.4 tok/s**
(steady 37.9, p50 26.4 ms). The RX 6700 (non-XT) has 320 GB/s peak DRAM bandwidth and the
model file is 8.486 GB, so one weight read per token at 37.4 tok/s is **317 GB/s = 99% of
peak**. A 40 tok/s decode would require 339 GB/s, i.e. **106% of peak bandwidth**, before
any attention or KV traffic. The short-context decode path is already saturated; 40 tok/s
is not reachable on this GPU even if the whole 500K working set fit in VRAM.

## What all-resident would require

- 16 GB VRAM: 7.85 GiB weights + 4.45 GiB q4 KV = 12.3 GiB, plus compute; a 16 GB card
  could hold it, but the RX 6700 is 10 GB.
- 2-bit KV: ~2.2 GiB KV + 7.85 weights = 10.05 GiB, still no room for a large compute
  arena and only possible with a custom KV format/kernel; quality is not free.
- Smaller weights: IQ1-class (~6.7 GiB) + q4 KV = 11.15 GiB, still over 10 GB, and loses
  model quality.
- A different GPU or a smaller model: outside the stated target.

## Measured 500K attempt (2026-11-27)

The cold run was attempted and failed at **88,064 / 500,010 tokens (17.6%)** after 8,504 s
with `vk::Queue::submit: ErrorDeviceLost`. Shared GPU memory reached **4,120 MiB**,
available RAM fell to **155 MiB**, hard faults peaked at **53,171/s**, and the page file
grew 250 MiB. The adapter's dedicated allocation peaked at 9,411 MiB, so the driver moved
the overflow into shared system memory and the device was lost. This is the measured
confirmation of the resident-budget table: the 500K working set is ~15.5 GiB before any
spill, against 10 GB VRAM + 16 GB RAM shared with Windows.

Marginal prefill also collapsed: 19.5 tok/s at 2K, 13.6 at 32K, 7.9 at 64K, 6.73 at 88K.
Even without the device loss, the remaining 412K tokens projected beyond the 30-hour
ceiling.

## Consequence

- 500K cold is **not feasible on this host** with the stock graph. The allocation fits on
  paper, but a real prompt spills 4.1 GiB into shared memory and loses the Vulkan device.
- There is no 500K decode result, so no 500K tok/s claim is made.
- The only credible routes are:
  1. remove the 3.2 GiB compute arena with a chunked/tiled mask and re-measure at depth
     (the 4K-only chunked build regressed, so it is unproven), or
  2. a GPU with >=16 GB VRAM, which also keeps more expert layers on the GPU, or
  3. a smaller model / lower-quality quant, which conflicts with "without losing
     performance."
- 40 tok/s remains excluded separately by DRAM bandwidth, even if the capacity problem is
  solved.

The 64K/128K results remain useful: they show the model can decode at ~20 tok/s when the
working set fits, and they isolate the 500K problem as capacity plus host-expert traffic,
not a generic decode failure.
