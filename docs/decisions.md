# Decisions

## D1. Stock engine first; no custom engine

The target was attempted with mainline llama.cpp b12810 Vulkan. The 4K/32K runs load, use
flash attention, and produce coherent output. No custom engine was built. A targeted fork
was built only after a measured 32K prefill collapse.

## D2. KV precision by context

- 4K: f16 is fine (128 MiB non-SWA + 240 MiB SWA) and gives the best decode.
- 32K: q8_0 or q4_0. f16 prefill is 3x faster (70.8 vs 23.6-25.1 tok/s) but decode is 3.6x
  slower (5.5 vs 19.8-22.6 tok/s) and f16 cannot fit 500K.
- 500K: q4_0 is the only tested fit. KV is 4,401 + 56 MiB; the rest of the 500K cost is the
  compute arena, where relative-bias/mask tensors are the suspected major component. Every
  byte is not yet attributed, and 62 splits are not proof of CPU fallback.

## D3. Expert placement

All 49/49 layers were on Vulkan0 at 4K/32K. The 500K allocation uses `--n-cpu-moe 14` to
make room; this is allocation-only and its prefill cost was not measured.

## D4. Compact-bias patch is not promoted

The graph-side reverse of `9cd1953` restored the compact indexed bias and built cleanly.
It improved 32K q8 prefill only 22% and did not reduce the 500K mask buffer enough to
matter. It stays in `patches/` as an experiment; stock remains the reference.

## D5. 500K cold prefill was attempted and failed

The 500K allocation at ub256 succeeds with zero page-file growth, but the cold run
`cold-500k-q4-ub256-ncmoe14-t8` failed at 88,064 / 500,010 tokens (17.6%) with
`ErrorDeviceLost`. Shared GPU memory reached 4,120 MiB, available RAM 155 MiB, and hard
faults 53,171/s: the graph does not fit in 10 GB VRAM + 16 GB RAM. Marginal prefill was
6.73 tok/s at the failure point, so the 30-hour ceiling was also at risk. Repeat only
after removing the 3.2 GiB compute arena or moving to a >=16 GB GPU.

## D6. Windows memory policy

Windows has no cgroup v2. Page-file usage is already nonzero at idle. Completed runs are
judged by page-file delta plus hard-fault activity, not absolute page-file usage. Closing
Chrome/Discord/Spotify/Steam removed a 1,065 MiB page-file growth at 4K; Parsec was kept.
No driver, kernel, or global page-file setting was changed.

## D7. Harness reuse

Machina's `RunRecord`/`Ledger` is the evidence format. Machina is an agent harness and has
no raw 500K prefill path or VRAM/RAM/swap sampler. Its smoke tests (7/7) pass; it was not
refactored. Inference telemetry comes from llama.cpp's native `timings` and Windows
performance counters.
