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
confirmation of the resident-budget table. The measured allocation matrix is **~13.5 GiB
at every `--n-cpu-moe` placement** (0 through 14):

| ncmoe | Compute MiB | Adapter MiB | Shared MiB | Total MiB |
|---:|---:|---:|---:|---:|
| 0 | 818 | 9,626 | 5,283 | 14,909 |
| 4 | 864 | 9,049 | 5,054 | 14,103 |
| 6 | 1,196 | 9,488 | 4,377 | 13,865 |
| 8 | 1,363 | 9,366 | 4,176 | 13,542 |
| 10 | 2,082 | 9,481 | 4,069 | 13,550 |
| 12 | 2,730 | 9,100 | 4,442 | 13,542 |
| 14 | 3,246 | 9,408 | 4,133 | 13,541 |

Moving experts only shifts bytes between adapter and shared memory. The 3,246 MiB at
ncmoe14 is CPU-expert staging: stock all-GPU 500K is 818 MiB / 2 splits, identical to the
compact-bias build. The card has 10 GiB.

Marginal prefill also collapsed: 19.5 tok/s at 2K, 13.6 at 32K, 7.9 at 64K, 6.73 at 88K.
Even without the device loss, the remaining 412K tokens projected beyond the 30-hour
ceiling.

## Consequence

- 500K cold is **not feasible on this host** with the stock graph. The allocation fits on
  paper, but a real prompt spills 4.1 GiB into shared memory and loses the Vulkan device.
- There is no 500K decode result, so no 500K tok/s claim is made.
- The only credible route is a different GPU:
  1. **>=16 GiB VRAM** to fit the 13.5 GiB working set, ideally 24 GiB for quality/headroom.
  2. **>=528 GB/s** for 40 tok/s at 500K with q4 KV (13.21 GB/token); a 24 GB RX 7900 XTX
     (960 GB/s) or RTX 4090 (1,008 GB/s) clears both.
  3. A 16 GB card at 320 GB/s fits but caps near 24 tok/s at 500K.
- Compression is not a shortcut: IQ1_S + 2-bit KV is 9.28 GB/token, which still needs
  371 GB/s for 40 and loses substantial model quality.
- 40 tok/s is excluded on the RX 6700 by both capacity (13.5 GiB vs 10 GiB) and bandwidth
  (528 GB/s needed vs 320 GB/s peak).

The 64K/128K results remain useful: they show the model can decode at ~20 tok/s when the
working set fits, and they isolate the 500K problem as capacity plus host-expert traffic,
not a generic decode failure.
