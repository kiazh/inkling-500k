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

## What all-resident would require

- 16 GB VRAM: 7.85 GiB weights + 4.45 GiB q4 KV = 12.3 GiB, plus compute; a 16 GB card
  could hold it, but the RX 6700 is 10 GB.
- 2-bit KV: ~2.2 GiB KV + 7.85 weights = 10.05 GiB, still no room for a large compute
  arena and only possible with a custom KV format/kernel; quality is not free.
- Smaller weights: IQ1-class (~6.7 GiB) + q4 KV = 11.15 GiB, still over 10 GB, and loses
  model quality.
- A different GPU or a smaller model: outside the stated target.

## Consequence

- The 500K cold run is worth doing: it gives the real prefill time and decode rate, and
  tests whether the allocation survives a real prompt.
- It cannot be expected to reach 40 tok/s decode while 14 expert layers are on the CPU.
  The realistic range is roughly 10-20 tok/s decode, and the CPU/host path is the limiter.
- The only credible routes to 40 are:
  1. a 2-bit KV format plus a Vulkan attention kernel that keeps all weights on the GPU
     (quality gates required), or
  2. a GPU with >=16 GB VRAM, or
  3. a smaller model / lower-quality quant, which conflicts with "without losing
     performance."

The 64K/128K results remain useful: they show the model can decode at ~20 tok/s when the
working set fits, and they isolate the 500K problem as capacity plus host-expert traffic,
not a generic decode failure.
