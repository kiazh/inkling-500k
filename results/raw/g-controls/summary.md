# Track G controls: measured on RX 6700 10 GB / i7-8700 / 16 GB

Server: llama.cpp b12810 (ca123ba76), Vulkan0. Model: Inkling-2-Mini-UD-IQ2_XXS
(SHA-256 2f953a44...c544). CTK/CTV q4_0, -fa on, -ub 256, -t/-tb 8, -np 1.
Each run is one cold request, cache_prompt=false, 128 generated tokens.
`contended=False` means no second llama-server or vk-bench overlapped the run.

| run | ctx | placement | cache-ram | parallel | prefill tok/s | decode tok/s | vs base | WS MiB | private MiB | GPU proc MiB | adapter MiB | adapter shared MiB | avail min MiB | pf delta MiB |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| g4k-allgpu | 4096 | all-GPU (ncmoe 0) | default | -np 1 | 149.73 | 38.39 | +36.5% | 8115 | 8960 | 8232 | 9057 | 167 | 1230 | -2 |
| g4k-base-ncmoe6 | 4096 | ncmoe 6 | default | -np 1 | 131.53 | 28.12 | +0.0% | 8112 | 7716 | 6985 | 7814 | 167 | 2886 | -3 |
| g4k-cache0 | 4096 | ncmoe 6 | --cache-ram 0 | -np 1 | 131.65 | 27.89 | -0.8% | 8112 | 7715 | 6985 | 7802 | 167 | 2513 | -16 |
| g4k-par1 | 4096 | ncmoe 6 | default | --parallel 1 | 128.66 | 28.24 | +0.4% | 8112 | 7715 | 6985 | 7811 | 167 | 1286 | -8 |
| g4k-ot-outer | 4096 | ot outer experts CPU | default | -np 1 | 112.60 | 22.42 | -20.3% | 8120 | 5834 | 5085 | 5911 | 167 | 2722 | -1 |
| g32k-allgpu | 32768 | all-GPU (ncmoe 0) | default | -np 1 | 67.43 | 31.86 | +22.1% | 8162 | 9352 | 8564 | 9394 | 214 | 416 | +36 |
| g32k-base-ncmoe6 | 32768 | ncmoe 6 | default | -np 1 | 63.96 | 26.09 | +0.0% | 8178 | 8110 | 7319 | 8148 | 214 | 926 | -21 |
| g32k-cache0 | 32768 | ncmoe 6 | --cache-ram 0 | -np 1 | 64.15 | 26.07 | -0.1% | 8178 | 8101 | 7319 | 8148 | 214 | 2531 | -16 |
| g32k-par1 | 32768 | ncmoe 6 | default | --parallel 1 | 64.22 | 26.04 | -0.2% | 8178 | 8101 | 7319 | 8148 | 214 | 1868 | -8 |
| g32k-ot-outer | 32768 | ot outer experts CPU | default | -np 1 | 59.74 | 21.03 | -19.4% | 8185 | 6221 | 5420 | 6249 | 214 | 2468 | -16 |

Notes:
- `all-GPU` is the fastest short-context config but leaves only ~416 MiB free at 32K
  and cannot be extended to 128K (KV adds ~1.0 GiB).
- `ot-outer` frees ~1.9 GiB of GPU memory but pays ~20% decode for CPU postlude experts.
- `--cache-ram 0` and `--parallel 1` are neutral within run-to-run noise; `-np 1` and
  `--parallel 1` are the same server option.
