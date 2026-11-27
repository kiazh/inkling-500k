# Environment inventory — Inkling 2 Mini 500K on RX 6700

Measured 2026-11-27 on the target machine. Values are observed, not assumed.

## Host

| Item | Value | Evidence |
|---|---|---|
| OS | Windows 11 Pro, 10.0.26300, 64-bit | `Get-CimInstance Win32_OperatingSystem` |
| Virtualization / cgroup | No WSL distro running; WSL service unavailable (`HCS_E_SERVICE_NOT_AVAILABLE`) | `wsl.exe -l -v` |
| CPU | Intel Core i7-8700, 6 cores / 12 threads, 3.19 GHz base | `Get-CimInstance Win32_Processor` |
| SIMD | AVX2 (no AVX-512 on Coffee Lake) | CPU model; confirmed by llama.cpp selecting a Haswell/SkylakeX-class CPU backend |
| RAM | 16 GiB physical (2 x 8 GiB DDR4-2666) | `Win32_PhysicalMemory`, `Win32_ComputerSystem` |
| RAM free at idle | ~7.4 GiB visible free | `Win32_OperatingSystem.FreePhysicalMemory` |
| Page file | 16 GiB allocated, 3.06 GiB in use at inventory, 9.57 GiB peak since boot | `Win32_PageFileUsage` |
| System disk | C: 283.3 GiB free of 930.4 GiB | `Get-PSDrive` |

Windows has no cgroup v2. The guide's Linux `MemoryMax`/`MemorySwapMax` controls have no
direct equivalent. We therefore do **not** claim a hard memory cap. Instead we record:

- per-process peak working set and private bytes (`Get-Process`),
- per-process page-file bytes and peak (`\Process(*)\Page File Bytes*`),
- system page-file usage before/after and at peak (`Win32_PageFileUsage`),
- `\Memory\Pages Input/sec` for hard-fault activity,
- per-process dedicated GPU memory from `\GPU Process Memory(*)\Dedicated Usage`,
- adapter dedicated usage from `\GPU Adapter Memory(*)\Dedicated Usage`.

These are sampled, not continuous. Sampling interval and its blind spot are recorded with
each run. "No swap" is reported as: no growth in system page-file usage and no sustained
hard-fault input during load/prefill/decode. The host page file already holds ~3 GiB
before any benchmark, so absolute page-file usage is not a valid no-swap test.

## GPU

| Item | Value | Evidence |
|---|---|---|
| GPU | AMD Radeon RX 6700, 10 GB, discrete | `vulkaninfo --summary` |
| Driver | AMD proprietary 26.11.2, Vulkan driver 2.0.353, API 1.4.315 | `vulkaninfo --summary` |
| Windows driver version | 32.0.21045.29003 (2026-11-16) | `Win32_VideoController` |
| Adapter LUID | `0x00000000_0x00010f04` (dedicated usage ~1.7 GiB at idle with desktop) | GPU Adapter Memory counters |
| Integrated GPU | Intel UHD 630, Vulkan 1.3.215 | `vulkaninfo --summary` |
| PCIe link | Not readable on this Windows host without vendor tooling; **unmeasured** | — |

VRAM is treated as measured usable capacity, not the 10 GB nameplate. The desktop already
uses ~1.7 GiB of dedicated GPU memory at idle, so the benchmark budget is smaller than 10 GiB.

## llama.cpp build

| Item | Value |
|---|---|
| Build | `b12810` |
| Commit | `ca123ba76` |
| Version string | `1.1.0-dev (build 12810, commit ca123ba76)` |
| Compiler | Clang 22.1.8, Windows x86_64 |
| Artifact | `llama-b12810-bin-win-vulkan-x64.zip` (37.5 MB) from ggml-org/llama.cpp releases |
| Backend | Vulkan (`ggml-vulkan.dll`), CPU fallback DLLs bundled |
| Inkling requirement | `inkling2_loop` mainline support; Unsloth states b12611+ is required. b12810 satisfies this. |

Pinned revision: `ca123ba76` / b12810. Binaries are kept in `build/b12810-vulkan/`
(git-ignored). The zip SHA-256 is recorded in `results/manifest.json` after hashing.

### Relevant runtime flags present in `--help`

Documented and present in the binary:

- `-c/--ctx-size`, `-b/--batch-size`, `-ub/--ubatch-size`
- `-fa/--flash-attn {on,off,auto}`
- `-ctk/--cache-type-k`, `-ctv/--cache-type-v`
- `--swa-full` (default off)
- `-ngl/--gpu-layers`, `-sm/--split-mode`, `-mg/--main-gpu`
- `-cmoe/--cpu-moe`, `-ncmoe/--n-cpu-moe`, `--moe-cache-mib`, `--moe-cache-cpu-share`
- `-ot/--override-tensor`
- `-nkvo/--no-kv-offload`
- `--no-context-shift`, `--no-mmap`, `--mlock`
- `--perf`, `--show-timings`
- server: `--metrics`, `--slots`, `--cache-prompt/--no-cache-prompt`, `--parallel`
- `--jinja`

Compiled support is established by the binary running; `--help` only proves the flag
exists, not that the Vulkan path implements the operation.

### Confirmed in a run

| Feature | Result | Evidence |
|---|---|---|
| Vulkan device | RX 6700 (`Vulkan0`), 10,224 MiB reported, 9,426 MiB free | server log |
| Flash attention | `flash_attn = enabled`; Q/K/V attention runs on Vulkan | 4K/32K logs |
| Quantized KV | q8_0 and q4_0 accepted, coherent output, no truncation | 32K runs |
| KV split | 4K f16: 128 MiB non-SWA + 240 MiB SWA; 32K q8: 612 + 170 MiB; 500K q4: 4,401 + 56 MiB | server logs |
| Indexed relative bias | stock graph builds a dense mask; the graph-side compact patch built and ran but gave only +22% at 32K | `results/raw/patched-32k-q8` |
| Expert placement | `--n-cpu-moe 14` accepted for the 500K allocation; graph splits 62 ways | allocation logs |
| 4 GB buffer limit | not hit at 4K/32K; the 500K ub1024 compute buffer is 5.6 GiB and spills/pages | allocation logs |

The 500K compute arena is the dominant memory and time cost; relative-bias/mask tensors are
the suspected major component, but per-tensor attribution is incomplete. See
`results/summary.md` and `docs/mask-audit.md`.

## Model

| Item | Value |
|---|---|
| Repo | `unsloth/Inkling-2-Mini-GGUF`, `Mainline_Support/` |
| File | `Inkling-2-Mini-UD-IQ2_XXS.gguf` (downloaded from `.gguf_file`) |
| Size | 8,486,237,632 bytes (7.90 GiB) |
| HF LFS SHA-256 | `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544` |
| Local SHA-256 | recorded in `results/manifest.json` after download |
| Layout | `inkling2_loop`; mainline llama.cpp b12611+ |
| Quant | Unsloth Dynamic IQ2_XXS, 2.0625 bpw; loader reports 26,070,390,272 params and 7.89 GiB |
| Observed tensor type | `token_embd.weight` is `iq4_xs`; the GGUF ftype is IQ2_XXS. Per-tensor expert mix beyond the loader line was not exhaustively dumped. |
| Tokenizer | bundled in GGUF; actual evaluated token count is read from llama.cpp logs |

The FP16/BF16 reference checkpoint is ~20 GB and cannot be resident alongside a 500K KV
cache on this host. A Q4_K_XL reference (16.42 GB) also cannot be resident. Any dense or
higher-precision comparison is therefore limited to short contexts and is labelled as such.

## Storage

| Item | Value |
|---|---|
| Models | `C:\Users\kiash\inkling-500k\models` |
| Workspace free | 283 GiB before model download |
| Prompt fixtures | generated under `fixtures/`, git-ignored (prompt contents are not committed) |
| Raw logs | `results/raw/`, small text logs only; large traces git-ignored |

## Measured memory policy

The host page file is already in use at idle (~1.5-1.8 GiB observed). Absolute usage is not
a valid no-swap test. Runs record page-file usage before and after plus sampled
`\Memory\Pages Input/sec`.

The first 4K run grew the page file by 1,065 MiB because Chrome, Discord, Spotify and Steam
held ~2.2 GiB. Closing those four (Parsec kept running) freed ~1.3 GiB; every completed
4K/32K run afterwards had zero or negative page-file growth. `--load-mode none` and
`EmptyWorkingSet` trimming were tested and rejected: both cut 4K prefill from ~141-164
tok/s to ~37 tok/s.

## Patched build

A targeted Vulkan build was made from `ca123ba76311290ec6ab041dd2058fed8d9f03d2` with the
reverse of the graph-side changes in `9cd1953` (compact indexed relative bias). Patch:
`patches/inkling-compact-bias-b12810.patch`, SHA-256
`68c287b1ea215a76935ddd6b363f68135a08746e6ebed8e374de34cdcb628345`. It was built with
MSYS2 UCRT64 GCC 15.2.0, CMake, Ninja, Vulkan 1.4.341 headers/loader and shaderc 2026.1.
It improved 32K q8 prefill by only 22% (23.6 -> 28.9 tok/s) and did not remove the dense
mask cost. The stock b12810 result remains the reference.

## What is still unknown at Task 0

- Actual per-tensor quant types and non-expert weight size.
- Whether Vulkan implements the model's relative-bias attention without CPU fallback.
- Whether quantized V is usable with flash attention on this backend.
- Actual KV allocation for the 40 local (SWA) visits vs 8 global visits.
- Actual usable VRAM with the desktop active.
- PCIe link generation/width.

These are resolved by the Task 2 smoke and baseline runs, not assumed here.
