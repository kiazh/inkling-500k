# Decode screen: is 40 tok/s reachable before the 500K run?

Date: 2026-11-27. Stock b12810, UD-IQ2_XXS, q4_0/q4_0 KV, ub256, 4K cold prompt,
128 generated tokens, `cache_prompt=false`. Full raw output in
`results/raw/decode-screen/`. The purpose was to find any flag-level path to 40 tok/s
before spending a day on 500K.

## Results

| Tag | `--n-cpu-moe` | Decode tok/s | p50 ms | Prefill tok/s |
|---|---:|---:|---:|---:|
| gpu-all-t12-gq | 0 | 37.37 | 26.4 | 152.2 |
| gpu-all-t12 | 0 | 37.27 | 26.5 | 152.2 |
| gpu-all-ub512-gq | 0 | 37.20 | 26.7 | 167.0 |
| ncmoe08-t12 | 8 | 20.01 | 47.6 | 126.4 |
| ncmoe10-t12 | 10 | 16.69 | 58.2 | 118.9 |
| ncmoe12-t12 | 12 | 14.44 | 68.4 | 104.1 |
| ncmoe14-t08 | 14 | **13.51** | 72.8 | 98.5 |
| ncmoe14-t06 | 14 | 12.65 | 78.1 | 98.5 |
| ncmoe14-ub128 | 14 | 12.50 | 78.6 | 77.6 |
| ncmoe14-t12-nogq | 14 | 12.13 | 78.5 | 98.2 |
| ncmoe14-t12 | 14 | 12.03 | 78.8 | 98.1 |
| ncmoe14-moe1024 | 14 | 7.26 | 136.3 | 97.6 |
| ncmoe14-moe512 | 14 | 5.56 | 181.0 | 97.6 |
| ncmoe14-nommap | 14 | did not load | - | - |

## Findings

1. **40 tok/s is physically excluded, even all-GPU.** The model file is 8.486 GB and the
   RX 6700 (non-XT) has 320 GB/s peak DRAM bandwidth. 37.4 tok/s already reads
   317 GB/s = 99% of peak. 40 tok/s would require 339 GB/s = 106% of peak, before any KV or
   attention traffic. The short-context decode path is bandwidth-saturated; no flag can
   recover 6-8% that does not exist.
2. **Each host-resident expert layer costs about 1.9 tok/s at 4K.** The 500K placement
   (`--n-cpu-moe 14`) is 12.0 tok/s at 12 threads. The target is not a tuning gap; it is
   the capacity split.
3. **8 threads is a real +12% for decode.** 13.51 vs 12.03 tok/s, p50 72.8 vs 78.8 ms.
   Six threads gives 12.65. Prefill is unchanged at 98.5 tok/s, so the final config uses
   `-t 8 -tb 12`.
4. **The MoE expert cache is a regression.** 512 MiB = 5.56 tok/s, 1,024 MiB = 7.26 tok/s.
   The cache thrashes on per-token expert changes; it is not used.
5. **`ub128` does not help decode** (12.50 vs 12.03, within noise) and cuts prefill 21%
   (77.6 vs 98.1). Rejected.
6. **`--no-mmap` does not load** on this 16 GB host. Rejected.
7. **`GGML_VK_ALLOW_GRAPHICS_QUEUE` is noise** at this scale (37.27 vs 37.37 all-GPU;
   12.03 vs 12.13 at 14 CPU layers). Kept at 1 to match the approved 500K config.

## Decision

The 500K run uses `--n-cpu-moe 14`, ub256, `-t 8 -tb 12`, no MoE cache, q4 KV. Expected
short-context decode is 13.5 tok/s; at 500K depth it will be lower. The run is a real
capacity measurement, not a path to 40. Reaching 40 needs a GPU with >=16 GB VRAM (or a
smaller model), because the weights alone exceed this card's bandwidth budget at 40 tok/s.
