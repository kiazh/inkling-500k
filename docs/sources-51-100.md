# Sources 51-100: inference backends for an AMD RX 6700 (gfx1031, RDNA2, 10 GB, 320 GB/s) on Windows

Second batch of 50 sources, numbered 51-100 to follow the parent series. Scope: CUDA/HIP/Vulkan/SYCL/OpenCL comparisons on RDNA2, Windows-specific ROCm/Vulkan/WDDM evidence, language/runtime choices for a custom engine, RDNA2 kernel-level facts, and the stack choices of comparable projects.

**How to read the numbers.** The closest published card is the **RX 6700 XT**: same `gfx1031` ISA, 40 CU, 384 GB/s, 12 GB. Our card is 36 CU, **320 GB/s**, 10 GB. Where a source reports 6700 XT tok/s, treat it as an upper bound of roughly 1.2x from bandwidth alone before any Windows penalty. Every entry states its hardware. Vendor claims are marked `[L]`. Derived bandwidth is labelled "derived" and is arithmetic on the published tok/s and model size, not a separate measurement.

**Verification.** All 50 URLs were fetched on 2026-12-07 with `curl` and returned HTTP 200 (one GitHub URL returned 429 on the first pass and 200 on retry). Titles and page text were read; the RDNA2 ISA PDF was fetched and its feature list cross-checked against AMD's documentation. Numbers below are copied from the fetched pages, not from memory.

**Overlap note.** `docs/sources-1-50.md` was written in parallel. Four entries here (51, 53, 54, 94) also appear there: 51/53/54 are the only measured gfx1031 ROCm-vs-Vulkan evidence and 94 is the closest 6 GB long-context analogue, so they are repeated to keep this batch self-contained. The other 46 URLs are unique to this file; the two files together contain 96 unique URLs.

---

## 1. Backend comparisons on RDNA2

### 51. Performance of llama.cpp with Vulkan (scoreboard)
- URL: https://github.com/ggml-org/llama.cpp/discussions/10879
- Type: issue
- Measured: RX 6700 XT (gfx1031, RADV NAVI22, Arch Linux, Ryzen 9 5900X): Llama-2-7B Q4_0 `pp512` **1247.24 ± 0.45 t/s**, `tg128` **84.21 ± 0.01 t/s** at commit `b1b770d`; a later entry `e46069c` gives **1304.95 / 88.43**. Device string: `warp size: 32 | shared memory: 65536 | int dot: 1 | matrix cores: none`.
- Mechanism/claim: Vulkan scoreboard for llama.cpp. gfx1031 exposes integer dot product and `dot2` but **no matrix cores**; 84.21 t/s on a 3.56 GiB Q4_0 7B model is about **322 GB/s derived**, i.e. ~84% of the 6700 XT's 384 GB/s.
- Applies to us: **yes** (same ISA; the Linux entry uses RADV, while Windows uses AMD's LLPC). The 6700 XT has 384 GB/s and 40 CU; our 320 GB/s and 36 CU make ~0.8x the expected ceiling.
- Take: the Vulkan baseline and its device-feature fingerprint (`int dot: 1`, `matrix cores: none`). Use the same `llama-bench` command and commit pin for our A/B.

### 52. Performance of llama.cpp on AMD ROCm (HIP) (scoreboard)
- URL: https://github.com/ggml-org/llama.cpp/discussions/15021
- Type: issue
- Measured: RX 6700 XT (Sapphire Pulse, 12 GB, gfx1031), Fedora 43, ROCm 6.4.4, wave size 32: Llama-2-7B Q4_0 `pp512` **1239.37 ± 9.98**, `tg128` **70.30 ± 0.07** without FA; with FA **1418.90 / 76.55**. Same model on Vulkan in source 51: 1247.24 / 84.21 (no FA), 1304.95 / 88.43 (FA).
- Mechanism/claim: HIP wins prefill slightly with FA (+8.7% pp) and loses decode by 10-14%. Decode on a dense 7B is a pure weight-stream, so this is a bandwidth/kernel-efficiency result, not a scheduling one.
- Applies to us: **yes** for the Linux comparison; the same ROCm 7.x/10.x line is what TheRock builds for gfx1031 on Windows, but Windows driver overhead is different (sources 60-69).
- Take: decode is the term that matters for a 10 GB chat engine; Vulkan is ahead there. HIP only pays when prefill dominates (source 53).

### 53. llama.cpp issue: ROCm gfx1031 build report (why ROCm is better than Vulkan)
- URL: https://github.com/ggml-org/llama.cpp/issues/26702
- Type: issue
- Measured: RX 6700 XT, Ubuntu 26.04, ROCm 7.1.52801, llama.cpp `0a50d99` build 10108, gemma-4-12b IQ4_NL (6.24 GiB), `pp8192`/`tg512`, 3 runs: **ROCm 653.9 / 34.60 t/s** vs **Vulkan 354.4 / 40.92 t/s** (+84.5% pp, -15.4% tg). Full 8192+512 cycle: **27.3 s ROCm vs 35.6 s Vulkan** (~23% net ROCm). Crossover ~**1,760 prompt tokens**.
- Mechanism/claim: HIP's GEMM path is much faster at large prefill; Vulkan is faster per decoded token. A long-context workload that prefills once and decodes a little is net faster on HIP; a short-prompt chat is net faster on Vulkan.
- Applies to us: **yes**, directly relevant to gfx1031 and to a 128K/500K prefill-heavy engine, but this is a single-user Linux report with a runtime gfx1030 override and a FA assert patch. Windows numbers will differ.
- Take: route by prompt length, and measure the crossover on our box rather than assuming it. The ~23% net win is a wall-clock calculation, not a tok/s claim.

### 54. llama.cpp issue: Vulkan backend relatively slower at certain quants
- URL: https://github.com/ggml-org/llama.cpp/issues/5323
- Type: issue
- Measured: RX 6700 XT, Mistral-7B-Instruct, ROCm 6.0, Feb 2024: Q4_0 **ROCm 1023.16 / 59.07** vs **Vulkan 309.84 / 23.22** (pp512/tg128); by March 2024 Vulkan reached **423.82 / 41.39**; Q4_K_M 828.36 / 49.16 vs 356.07 / 48.97. Q8_0 1029.19 / 37.19 vs 307.54 / 22.85.
- Mechanism/claim: early Vulkan dequant kernels were far behind HIP for some formats; the gap narrowed over a month but decode still trailed. This is a historical snapshot, not current Vulkan performance.
- Applies to us: **partly**: it shows how much Vulkan quant-kernel maturity moved in one month, so 2024 numbers must not be used for a 2026 decision. The card and ISA are ours.
- Take: pin the llama.cpp commit and re-run the quant matrix; never compare a Vulkan number from one build to a HIP number from another.

### 55. Mesa Rusticl OpenCL outperforms ROCm on RX 6700 XT (LuxMark)
- URL: https://www.phoronix.com/news/Rusticl-Outperformed-ROCm
- Type: blog
- Measured: RX 6700 XT (RDNA2), LuxMark: **ROCm 36,108 points**, **Rusticl 37,423 points** (~3.6% faster). Author: Karol Herbst (Red Hat), Mesa 22.3 era.
- Mechanism/claim: Mesa's Rust-based OpenCL implementation can beat AMD's ROCm OpenCL on the same RDNA2 card for at least one compute benchmark. It says nothing about LLM inference, and Rusticl is Linux-only.
- Applies to us: **partly**. It is evidence that the OpenCL path on RDNA2 is not intrinsically slow; it is not a route on Windows and it lacks the integer-dot extension our 4-bit GEMV needs.
- Take: nothing directly; use it to avoid concluding "OpenCL is slow on RDNA2" from one bad kernel.

### 56. bitsandbytes installation: Windows gfx1031 wheels
- URL: https://huggingface.co/docs/bitsandbytes/installation
- Type: docs
- Measured: none; support table for **Windows x86-64, ROCm 7.2.1**: RDNA `gfx1100/1101/1102/1150/1151/1200/1201`, **no gfx1031**; **Windows x86-64, ROCm 7.14.0 and 10.0.0**: `gfx1010-1012, gfx1030-1036, gfx1100-1103, gfx1150-1153, gfx1200/1201`, **including gfx1031**. Linux 7.14.0 also includes gfx1031. Source builds take a `-DBNB_ROCM_ARCH` list (the docs show `gfx90a;gfx942` as an example), so gfx1031 can be requested explicitly.
- Mechanism/claim: per-architecture wheels; the newer Windows ROCm builds ship gfx1031 kernels, the older 7.2.1 wheel does not. This is a packaging-level counterexample to "no gfx1031 kernels exist on Windows".
- Applies to us: **partly**: it is a PyTorch library, not a C++/Rust engine, but it is a working Windows gfx1031 4-bit matmul path and can serve as a reference/control.
- Take: use the 7.14+ Windows wheel as a correctness and performance reference for 4-bit matmul; do not add a Python dependency to the engine.

### 57. WebGPU vs SYCL vs Vulkan compute on an RX 6800 (thesis)
- URL: https://ulb-dok.uibk.ac.at/ulbtirolhs/download/pdf/11304364
- Type: paper
- Measured: RX 6800 (RDNA2, gfx1030), Arch Linux 6.10, AdaptiveCpp 24.06, Vulkan/Mesa 24.1.5, wgpu 22.1, Dawn; 4096×4096 matrix: at workgroup 4 **SYCL ~2x faster** than Vulkan/wgpu/Dawn; at wg8 SYCL still leads; at wg16 SYCL takes **36% longer** than at wg8 while wgpu drops ~19% (1.26 s -> 1.02 s); at wg32 SYCL more than **3x** its wg16 time. At sample size 7104: wg4 SYCL **13% slower** than Dawn; wg8 SYCL ~12% behind wgpu; wg16 SYCL **54% ahead** of Vulkan. With local-memory tiling: wg4 SYCL ~12% behind Dawn; wg16 Vulkan 16% ahead of wgpu; wg32 SYCL first.
- Mechanism/claim: no framework wins all shapes. SYCL (AdaptiveCpp) can be 2x faster at its sweet spot and last at others; the WebGPU implementations are competitive at small workgroups; **workgroup size is a bigger lever than framework choice**.
- Applies to us: **partly**: RX 6800 is RDNA2 but gfx1030, Linux, and SYCL via AdaptiveCpp, not Windows/HIP. The lesson (tune the workgroup, do not pick a backend from one shape) transfers directly.
- Take: benchmark the workgroup sizes we will actually use; a single 4096 matmul number is not a backend verdict.

### 58. hipBLASLt: no gfx1030/RDNA2 kernels
- URL: https://github.com/ROCm/rocm-libraries/issues/14838
- Type: issue
- Measured: none; report says gfx1030 is not in `SUPPORTED_ARCHITECTURES`, no `TensileLibrary_*_gfx1030` is built, and a `hipblasLtMatmul` on a Radeon PRO V620 ends in "no solution found" on every data type. RDNA2 has no WMMA, so it needs a non-matrix-instruction kernel path.
- Mechanism/claim: hipBLASLt ships one device library per architecture; RDNA2 is absent, so the library cannot serve matmuls on gfx1030/31/32 without a community port.
- Applies to us: **yes**: hipBLASLt is not a usable GEMM path on gfx1031 today; rocBLAS or hand kernels are.
- Take: do not design around hipBLASLt fused epilogues; keep a rocBLAS FP16 path and an own-kernel path.

### 59. vLLM ROCm installation requirements
- URL: https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html
- Type: docs
- Measured: none; supported AMD GPUs are MI200 (`gfx90a`), MI300 (`gfx942`), MI350 (`gfx950`), RX 7900 (`gfx1100/1101`), RX 9000 (`gfx1200/1201`), Ryzen AI Max/AI 300 (`gfx1151/1150`). No gfx1031. "vLLM does not support Windows natively."
- Mechanism/claim: vLLM's ROCm stack targets CDNA and RDNA3+, and its OS is Linux; gfx1031 is outside both.
- Applies to us: **no** on Windows; **partly** through WSL with a patched build, which sources 64-66 show is possible but not supported.
- Take: vLLM is not a candidate runtime here; borrow its paged-attention and scheduling ideas, not its stack.

---

## 2. Windows-specific evidence

### 60. HIP SDK for Windows 7.2: supported GPUs
- URL: https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html
- Type: docs
- Measured: none; official table marks **RX 6750 XT, RX 6700 XT, RX 6700 (gfx1031) as ❌ Runtime, ❌ HIP SDK, ❌ ROCm Debugger**. Every consumer RDNA2 card (RX 6950 XT down to RX 6600) is ❌, as are the RDNA2 PRO W6800/W6600; only RDNA3/RDNA4 cards are ✅. [L]
- Mechanism/claim: the official HIP SDK 7.2 for Windows does not support gfx1031. This is a vendor support statement, not a measured failure.
- Applies to us: **yes**, directly: the official Windows HIP path is closed for our card.
- Take: the only HIP-on-Windows routes are TheRock community builds (62) and the per-arch wheel workarounds (65-66). Treat them as unsupported.

### 61. ROCm 10.2 compatibility matrix (Radeon)
- URL: https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html
- Type: docs
- Measured: none; Radeon support covers `gfx1201/1200` (RX 9000), `gfx1100/1101/1102` (RX 7000), and `gfx1030` only for Radeon PRO V620/W6800. Windows 11 25H2 is supported; the Windows PyTorch wheel list is `gfx1100, gfx1101, gfx1102, gfx1103, gfx1150-1153, gfx1200, gfx1201`. gfx1031 is absent. [L]
- Mechanism/claim: gfx1031 is not a supported Radeon target in ROCm 10.2, and no official Windows PyTorch wheel contains gfx1031 kernels.
- Applies to us: **yes**: even if the runtime enumerates the card, the framework kernels are missing.
- Take: plan for per-arch device wheels or source builds; do not expect `pip install torch` to work on gfx1031/Windows.

### 62. TheRock supported GPUs (gfx1031 on Windows)
- URL: https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md
- Type: repo
- Measured: none; table lists **RDNA2 gfx1031: ✅ Build Passing, ✅ Sanity Tested, ✅ Release Ready** on both the Linux and the Windows tables (as do gfx1030, gfx1032, gfx1033-1036). The page also warns the project is "still under active development and is not yet stable for production use".
- Mechanism/claim: TheRock's community CI publishes gfx1031 runtime tarballs for Windows and Linux. This contradicts the official HIP SDK table (60) because TheRock is a separate, community-oriented build/distribution channel.
- Applies to us: **yes**: this is the most concrete evidence that a native Windows gfx1031 runtime exists.
- Take: use TheRock's gfx1031 runtime as the HIP substrate, and verify the exact release tarball plus rocBLAS gfx103X kernel data before building on it.

### 63. TheRock Windows support status
- URL: https://github.com/ROCm/TheRock/blob/main/docs/development/windows_support.md
- Type: docs
- Measured: none; warns that Windows source builds (including PyTorch) "are working for some expert developers" but support "is relatively new and is not yet mature". `ROCR-Runtime`, `rocminfo`, `amdsmi`, `rocprofiler-sdk`, `rocgdb`, and `rccl` are ❌; `clr` needs prebuilt static libs; `rocBLAS` and `hipBLASLt` are ✅.
- Mechanism/claim: the Windows ROCm build is usable for math libraries and HIP, but the observability/tooling layer is missing.
- Applies to us: **yes**: no rocm-smi/rocprof on Windows means our usual GPU clock/power/occupancy instrumentation is unavailable.
- Take: budget for vendor-neutral timing (wall clock, `hipEvent`, PresentMon) and for missing profilers; validate with hipInfo and a rocBLAS benchmark first.

### 64. TheRock issue: native RX 6000 Windows runtime, rocBLAS and vLLM numbers
- URL: https://github.com/ROCm/TheRock/issues/7480
- Type: issue
- Measured: user-reported, **not independently reproduced**: ROCm 7.15 (TheRock) + rocBLAS/Tensile built for gfx1031 + PyTorch 2.12.0+rocm7.15 + vLLM 0.19.1, native Windows 11, no WSL/Docker: **rocBLAS FP16 25.97 TFLOPS**; **vLLM 59-62 tok/s** on Qwen3.5-4B AWQ 4-bit. Also reports RX 6800 (gfx1030) working via `HSA_OVERRIDE_GFX_VERSION=10.3.1`.
- Mechanism/claim: gfx103x is one ISA target for rocBLAS/Tensile, so one gfx1031 build can cover gfx1030/31/32; the missing pieces are packaging, not ISA.
- Applies to us: **yes**, but this is the single most important number to reproduce before trusting it. The card model is not named in the report.
- Take: reproduce the rocBLAS FP16 TFLOPS first (a pure GEMM test), then the vLLM tok/s. If the GEMM number holds, the rest is packaging.

### 65. Windows gfx1031 ROCm field guide (per-arch wheels)
- URL: https://github.com/p3nr0s3/rocm-windows-gfx1031-guide
- Type: repo
- Measured: "verified once, on a single machine": Windows 11, RX 6700 XT, ROCm 7.14.1. Installing `rocm-sdk-device-gfx1031==7.14.1` and `amd-torch-device-gfx1031==2.11.0+rocm7.14.1` makes a 2048×2048 `torch.matmul` succeed; `HSA_OVERRIDE_GFX_VERSION=10.3.0` had no effect on this Windows build; Smart App Control blocks `rocm_kpack.dll` with `0xc0e90002`; support is unofficial.
- Mechanism/claim: the runtime package alone is not enough; PyTorch's own kernels come from `amd-torch-device-*`, so the per-arch torch device wheel must match the GPU and the torch version.
- Applies to us: **yes**: this is the exact Windows install failure mode for gfx1031 and the minimum fix.
- Take: install both the `rocm-sdk-device-gfx1031` and the matching `amd-torch-device-gfx1031`; do not rely on `HSA_OVERRIDE` on Windows.

### 66. LM Studio ROCm unlock for gfx1031 (Windows benchmark)
- URL: https://github.com/calvinjin-king/lmstudio-rocm-gfx1031
- Type: repo
- Measured: Windows 10 19045, RX 6700 XT 12 GB, LM Studio 0.4.26, Qwen3.5-9B Q4_K_M, same prompt: **ROCm 48.13 tok/s vs Vulkan 40.77 tok/s (+18%)**; a 300-token generation at 32K context: **43.4 tok/s**. Runtime 2.47.0 (llama.cpp b11235), Adrenalin 32.0.21045.16010.
- Mechanism/claim: official HIP fails to enumerate gfx1031 on Windows ("No hip devices found"); swapping in TheRock's `amdhip64_7.dll`, llama.cpp's HIP `ggml-hip.dll` (which ships gfx1030-1036 code objects), and TheRock's rocBLAS/hipBLASLt gfx103X kernels makes it work. This is the project's own benchmark, not an independent one.
- Applies to us: **yes**, and it is the only Windows 10 gfx1031 ROCm-vs-Vulkan tok/s pair I found. The card is the 12 GB XT, not our 10 GB non-XT.
- Take: the three-layer patch (HIP runtime, ggml-hip, rocBLAS) is the minimum viable Windows HIP stack; replicate the 48-vs-41 A/B on our card before believing the +18%.

### 67. llama.cpp issue: Windows ReBAR host-visible buffers spill to system memory
- URL: https://github.com/ggml-org/llama.cpp/issues/33498
- Type: issue
- Measured: RTX 3060 12 GB, Windows 11, ReBAR on (BAR1 16384 MiB), driver 610.88, llama.cpp build 12886: ggml-vulkan allocates every device buffer host-visible; Windows silently places part of large allocations in system memory while VRAM is free; **decode up to 11% slower**, loading slower; only 7.5-8.5 GB of a 12 GB card stays in VRAM with 1 GiB blocks. `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` or device-local allocation avoids it.
- Mechanism/claim: WDDM lets CPU-accessible allocations live in system memory and still reports them as VRAM to Vulkan/DXGI, so the backend cannot detect the spill. Large weights/KV gain nothing from being host-visible.
- Applies to us: **yes**: this is a Windows Vulkan failure mode independent of vendor, and it directly attacks the 320 GB/s stream on a 10 GB card.
- Take: test `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` (or a >512 MiB device-local rule) on our card; measure decode and actual VRAM residency, not the reported budget.

### 68. Phoronix: llama.cpp Windows 11 vs Linux on an RX 9070 XT
- URL: https://www.phoronix.com/review/llama-cpp-windows-linux
- Type: blog
- Measured: RX 9070 XT (RDNA4), Windows 11 25H2 + Radeon 25.8.1 vs Ubuntu 24.04.3 (Linux 6.14, Mesa 25.0) and Linux 6.17 + Mesa 25.3-devel, Vulkan backend: decode "quite comparable" between platforms; prompt processing much slower on stock Ubuntu than Windows, but 6.17 + Mesa 25.3 "match or outperform" Windows. No numeric table in the text (charts).
- Mechanism/claim: the Windows-vs-Linux gap is mostly the maturity of the Linux Vulkan driver, not the OS; with a new Mesa, the gap closes.
- Applies to us: **partly**: RDNA4, not gfx1031, and the Windows side uses AMD's proprietary Vulkan driver (the only option on Windows). It sets the expectation that a Linux advantage is a driver-version artifact.
- Take: pin the Windows driver and the Mesa version in any cross-OS comparison; do not generalize an RDNA4 result to gfx1031.

### 69. llama.cpp-rdna-lab: Windows vs Linux L1-L3, Vulkan vs ROCm
- URL: https://github.com/MrLordCat/llama.cpp-rdna-lab/blob/master/PERFORMANCE.md
- Type: repo
- Measured: 2× RX 9070 XT (gfx1201), Qwen3.8-27B-UD-Q4_K_M, one slot, cold prompts. **Windows Vulkan**: L1 1569.17 / 25.42, L2 1470.80 / 23.61, L3 1243.99 / 22.19 (prompt/decode t/s). **Windows ROCm 10.2**: L1 1996.02 / 30.90, L2 1910.62 / 29.66, L3 1653.65 / 28.05. Deltas: Vulkan prompt **-15..-20%** vs Windows ROCm, decode at parity; NVFP4-native Windows ROCm prompt **-84% / -83%** vs Linux at L2/L3. Linux rows used GPU P2P, which Windows ROCm does not expose.
- Mechanism/claim: on Windows, ROCm wins prompt throughput but Vulkan is at parity on decode; the NVFP4 path is catastrophically slow on Windows HIP (a prompt-only failure, decode unaffected). The P2P caveat mixes OS and interconnect effects.
- Applies to us: **partly**: RDNA4 and dual-GPU, not gfx1031; but it is one of the few careful Windows-vs-Linux, Vulkan-vs-ROCm datasets and its method (L1/L2/L3 lanes, cold prompts, same binary) is directly reusable.
- Take: measure prompt and decode separately; the Windows HIP penalty can be format-specific (NVFP4), so test our actual quant.

### 70. Microsoft: Video Memory Management and GPU Scheduling (WDDM)
- URL: https://learn.microsoft.com/en-us/windows-hardware/drivers/display/video-memory-management-and-gpu-scheduling
- Type: docs
- Measured: none; describes `dxgkrnl.sys`/`dxgmms2.sys`, the video memory manager (VidMm) and GPU scheduler, memory segments, residency, offer/reclaim, and preemption.
- Mechanism/claim: Windows does not give an application permanent ownership of VRAM. VidMm manages residency and can demote CPU-accessible allocations; submissions go through the kernel graphics subsystem, which adds a scheduling layer that a Linux DRM/amdgpu submission does not have.
- Applies to us: **yes**: this is the mechanism behind source 67's spill and behind the Windows-vs-Linux overhead in sources 68-69.
- Take: design for a residency budget and query it via `VK_EXT_memory_budget`; do not poll GPU utilization counters per frame (source 69 measured that halving decode).

### 71. AMDVLK: AMD's open-source Vulkan driver (discontinued)
- URL: https://github.com/GPUOpen-Drivers/AMDVLK
- Type: repo
- Measured: none; README: "This project is discontinued as announced here"; it is an open-source Vulkan driver for Radeon on **Linux**, built from the same sources as AMD's Windows/Linux proprietary driver but with the LLVM AMDGPU compiler.
- Mechanism/claim: the vendor's Windows Vulkan driver is proprietary (LLPC); AMDVLK was the open Linux counterpart and is now discontinued. There is no AMDVLK on Windows.
- Applies to us: **partly**: on Windows the only Vulkan driver is AMD's closed one, so we cannot choose RADV/AMDVLK; on Linux we can.
- Take: on Windows, pin the Adrenalin driver and treat its LLPC shader compiler as the only Vulkan codegen path.

### 72. Phoronix: RADV vs AMDVLK on RDNA2 (mid-2022)
- URL: https://www.phoronix.com/review/radv-amdvlk-mid22
- Type: blog
- Measured: RX 6800 XT (RDNA2), Ubuntu 22.04, Mesa 22.0.1 / 22.2-dev vs AMDVLK 2022.Q3.3: "RADV continues competing -- and usually outperforming -- AMD's own official open-source driver" across Vulkan games. No compute/AI numbers.
- Mechanism/claim: on Linux RDNA2, the Mesa RADV driver is usually faster than AMDVLK; the gap is workload-dependent and was large enough to matter.
- Applies to us: **partly**: Linux only, and the Windows driver is a different codebase. It shows driver choice can move Vulkan results by double digits.
- Take: when comparing Vulkan numbers from different machines, record the driver and version; a "Vulkan" result is not one thing.

---

## 3. Language and runtime choices for a custom engine

### 73. Triton AMD backend: FMA fallback and arch gating
- URL: https://github.com/triton-lang/triton/blob/main/third_party/amd/backend/compiler.py
- Type: repo
- Measured: none; `get_min_dot_size()` returns `(1, 1, 1)` and comments that it falls back to FMA and casts when matrix cores do not support a configuration; `is_in_thread_transpose_enabled()` is gated to `gfx942`, `gfx110*`, `gfx115*`, `gfx117*`, `gfx120*` (not gfx103x); `is_async_copy_enabled()` only `gfx950/gfx1250`; `is_pingpong_schedule_enabled()` only `gfx942/gfx950`.
- Mechanism/claim: Triton's AMD backend is tuned around MFMA (CDNA) and WMMA (RDNA3/4). RDNA2 takes the generic FMA path; the RDNA-specific scheduling and transpose passes do not apply.
- Applies to us: **partly**: Triton may compile for gfx1031 through ROCm, but it will not generate `v_dot`/WMMA-tuned kernels, and the ROCm path is Linux-first.
- Take: do not expect Triton to beat a hand-written `v_dot4` kernel on gfx1031; use it only for FMA-bound, non-GEMV work, and only on Linux.

### 74. IREE ROCm backend guide
- URL: https://iree.dev/guides/deployment-configurations/gpu-rocm/
- Type: docs
- Measured: none; supports Linux and Windows HIP (`hipInfo.exe` check); the documented architecture table lists MI100/MI210/MI250/MI300 (`gfx908/90a/942`), and `--iree-rocm-target` takes an arbitrary target such as `gfx1100`.
- Mechanism/claim: IREE lowers through the HIP HAL to LLVM AMDGPU; gfx1031 can be passed as a target string, but it is not in the documented/tested list.
- Applies to us: **partly**: the Windows HIP path exists, and one command would test gfx1031, but there is no evidence of a tuned RDNA2 codegen path.
- Take: cheap experiment: `iree-compile --iree-hal-target-device=hip --iree-rocm-target=gfx1031` on a small matmul, then measure against rocBLAS.

### 75. IREE Vulkan backend guide
- URL: https://iree.dev/guides/deployment-configurations/gpu-vulkan/
- Type: docs
- Measured: none; Vulkan 1.x dynamic HAL, SPIR-V, no vendor libraries.
- Mechanism/claim: a portable Vulkan compute path that runs wherever a Vulkan 1.x driver exists; the compiler generates SPIR-V and the runtime dispatches it.
- Applies to us: **yes** (Vulkan exists on Windows for gfx1031), but the generated code will not use RDNA2 `v_dot` or coopmat unless the compiler learns it.
- Take: useful as a portability/rapid-prototype path; not a performance path for 4-bit GEMV.

### 76. TVM: bringing AMD GPUs to the TVM stack with ROCm
- URL: https://tvm.apache.org/2017/10/30/Bringing-AMDGPUs-to-TVM-Stack-and-NNVM-Compiler-with-ROCm
- Type: blog
- Measured: two AMD cards (models not named in the post), square GEMM with CUDA-derived schedules, no AMD-specific tuning: **60-65% of peak**.
- Mechanism/claim: TVM's ROCm backend emits LLVM AMDGPU through the existing GPU schedule machinery; a generic schedule gets most of the way, and AMD-specific tuning is the remaining gap.
- Applies to us: **partly**: 2017, pre-RDNA2, and no gfx1031 target. The 60-65% number is a useful prior for a first-cut schedule.
- Take: expect a generic compiler schedule to leave 35-40% on the table; the last third is hand-tuning, not language choice.

### 77. Modular MAX / Mojo hardware compatibility
- URL: https://max.modular.com/stable/gpu/hardware-compatibility
- Type: docs
- Measured: none; AMD table lists CDNA2-4, RDNA4 (`gfx1201/1200`), RDNA3.5 (`gfx1150/1151/1152`), RDNA3 (`gfx1100/1101/1102/1103`), RDNA2 **`gfx1030` (Radeon RX 6900)** and **`gfx1033` (Van Gogh)**, but **not `gfx1031`**. Software: AMD driver 6.3.3+, Linux/ROCm (and WSL for Radeon).
- Mechanism/claim: Mojo compiles GPU code for a listed arch target; gfx1031 has no listed target, so the compiler cannot select it by name. RDNA2 is supported only for two specific SKUs.
- Applies to us: **no** today: gfx1031 is absent, and there is no native Windows path (WSL only).
- Take: nothing now; revisit if `gfx1031` appears in the table. Mojo is not a shortcut around the ROCm support gap.

### 78. ash: Rust Vulkan bindings
- URL: https://github.com/ash-rs/ash
- Type: repo
- Measured: none; "A very lightweight wrapper around Vulkan", "No validation, everything is unsafe", generated from `vk.xml`, Vulkan 1.1-1.4, `no_std` support, device-local function pointer loading.
- Mechanism/claim: ash is a thin, zero-magic FFI layer; it does not add a runtime or a scheduler, so the only overhead is your own command recording. You own synchronization, memory, and lifetime.
- Applies to us: **yes** (Rust/Vulkan on Windows). It is the lowest-overhead Rust route, but it is also the most code.
- Take: if the engine is Rust, ash + a small arena/command-buffer layer is the honest baseline; measure dispatch cost, not the binding.

### 79. wgpu compute performance report vs raw Vulkan
- URL: https://github.com/gfx-rs/wgpu/discussions/6688
- Type: issue
- Measured: a Go->WGSL neural simulation (~50k neurons, ~32M synapses), wgpu-native vs a previous Vulkan implementation on a MacBook Pro M3 Max: wgpu-native **1.65x** the runtime of the Vulkan version; wgpu-native v22.1.0.5 was **2x** slower; a later PR brought it to 1.65x. Follow-up: wgpu-native v25 vs v23, Metal **+20%**, NVIDIA H100 **-20%**.
- Mechanism/claim: the gap is mostly WGSL->SPIR-V codegen and dispatch/pipeline overhead, not the Vulkan API itself; small models with more host-device interaction improved 1.5x with transfer optimization, the large model did not.
- Applies to us: **partly**: Apple/NVIDIA, not gfx1031; it quantifies the abstraction cost of WebGPU for compute.
- Take: expect 1.5-2x vs raw Vulkan on dispatch-heavy graphs; if using wgpu, fuse kernels and pre-record.

### 80. Characterizing WebGPU dispatch overhead for LLM inference (arXiv)
- URL: https://arxiv.org/abs/2604.02344
- Type: paper
- Measured: desktop Vulkan **24-36 µs per dispatch** across NVIDIA/AMD/Intel; wgpu **35.8 µs** (RTX 5090) and **24.8 µs** (AMD iGPU); Chrome desktop **~33-67 µs**; browsers single-op 2-3 ms; RMSNorm fusion (6->1 dispatch) **1.41x** on wgpu RTX 5090 and **1.67x** on wgpu AMD iGPU; at MLP dimensions dispatch is <0.6% of wall time.
- Mechanism/claim: WebGPU's per-operation validation and dispatch dominates small ops but is negligible for large matmuls; fusion helps Vulkan but not Metal in their tests. Native Vulkan is at the low end of the dispatch-cost range.
- Applies to us: **partly**: the AMD data is an iGPU, not gfx1031, and the paper measures WebGPU, not HIP. The 24-36 µs floor is the useful number.
- Take: a 100-dispatch/token graph costs 2.4-3.6 ms/token before compute on native Vulkan; that is a hard budget for a 10 GB decode loop.

### 81. ZINC: a Zig + Vulkan inference engine for AMD GPUs
- URL: https://github.com/zolotukhin/zinc
- Type: repo
- Measured: no tok/s table in the README I read; the engine is ~5k lines of Zig + ~2k lines of GLSL; targets RDNA3/RDNA4 (RX 9070 XT / R9700) with ROCm or Vulkan; author's note: "The biggest bottleneck is decode overhead, not lack of GPU capability... paying too many GPU/CPU synchronization costs per token. The next major step is to collapse that into a pre-recorded decode graph."
- Mechanism/claim: a from-scratch Zig/Vulkan engine reaches coherent output but is limited by per-token submission/readback, not by kernel math; graph capture is the fix.
- Applies to us: **partly**: Zig/Vulkan exists and works on AMD, but gfx1031 is not listed and the project is RDNA3/4-first.
- Take: the decode-graph lesson is architecture-independent; the Zig ecosystem itself is not a performance advantage.

### 82. Compiling compute shaders for LLM inference (ZML Vulkan/PJRT)
- URL: https://www.reesechong.com/blog/zml
- Type: blog
- Measured: no final tok/s; Nsight showed "thousands of tiny GPU dispatches and constant queue submissions" starving the GPU; the fix was command-buffer batching and more aggressive fusion, after which Vulkan compute was fully utilized (Llama3 1B demo on an RTX 4090).
- Mechanism/claim: XLA's default GPU pipeline lowers each graph op to an individual dispatch with explicit synchronization; on Vulkan that becomes a host-side submission bottleneck. Descriptor sets, barriers, and queue submits must be batched.
- Applies to us: **yes** (Vulkan engine design on Windows). It is the same failure mode as source 81, from a compiler-integration angle.
- Take: batch command buffers per token/layer and fuse elementwise ops; never submit one dispatch per op.

---

## 4. Kernel-level facts on RDNA2

### 83. "RDNA 2" Instruction Set Architecture reference guide
- URL: https://gpuopen.com/download/rdna2-shader-instruction-set-architecture.pdf
- Type: docs
- Measured: none; the ISA adds inference dot-product ALU ops: `V_DOT2_F32_F16`/`V_DOT2C_F32_F16`, `V_DOT2_I32_I16`, `V_DOT2_U32_U16`, `V_DOT4_I32_I8`/`V_DOT4C_I32_I8`, `V_DOT4_U32_U8`, `V_DOT8_I32_I4`, `V_DOT8_U32_U4`. It documents wave32 and wave64 and LDS. [L]
- Mechanism/claim: RDNA2's answer to tensor cores is packed dot-product instructions, not matrix units. These are the instructions a hand-written 4-bit/8-bit GEMV should target.
- Applies to us: **yes**: primary ISA reference for gfx1031.
- Take: use `v_dot2_f32_f16` for FP16 pairs and `v_dot4_i32_i8`/`v_dot8_i32_i4` for quantized integer dots; there is no `v_wmma` to call.

### 84. hipfire: RDNA & WMMA
- URL: https://hipfire.dev/learn/rdna-wmma/
- Type: docs
- Measured: none; table: RX 6900 XT (RDNA2, gfx1030) has "v_dot4 / v_dot2 (packed DOT, no WMMA)"; RX 7900 XTX (RDNA3, gfx1100) has "WMMA (16×16×16, half16)"; LDS is 128 KiB per WGP, 64 KiB per workgroup; wave width is 32.
- Mechanism/claim: the matrix unit appears at RDNA3. Before gfx1100, the fastest FP16 MAC path is `v_dot2_f32_f16` (2-wide packed FMA) or `v_dot4_i32_i8` (dp4a).
- Applies to us: **yes**: directly answers "are there matrix instructions on RDNA2?" No; there are packed dot instructions.
- Take: target wave32, <=64 KiB LDS per workgroup, `v_dot2`/`v_dot4`; do not port RDNA3 WMMA kernels.

### 85. LLVM AMDGPU backend user guide
- URL: https://llvm.org/docs/AMDGPUUsage.html
- Type: docs
- Measured: none; `gfx1031` is in the `gfx10-3-generic` family (`amdgpu10.31`), with the `wavefrontsize64` feature and no restrictions; the guide documents `llvm.amdgcn.sdot2/sdot4/udot2/udot4/udot8`, and notes that RDNA3 does not offer `v_dot4_i32_i8` but offers `v_dot4_i32_iu8`.
- Mechanism/claim: gfx1031 is a first-class LLVM target; wave64 is the default subtarget feature but wave32 is available. The dot intrinsics exist for gfx10.
- Applies to us: **yes**: `clang --offload-arch=gfx1031` and the `llvm.amdgcn.sdot4` intrinsic are the correct low-level tools.
- Take: compile for `gfx1031` explicitly; use the dot intrinsics rather than hoping autovectorization finds them.

### 86. AMD GPUOpen: RDNA performance guide
- URL: https://gpuopen.com/learn/rdna-performance-guide/
- Type: docs
- Measured: none; "RDNA runs shader threads in groups of 32 known as wave32"; LDS is 32 banks × 32 bits, bank conflicts increase latency; make workgroup size a multiple of 64 for best cross-generation performance; use swizzled layouts for bandwidth.
- Mechanism/claim: occupancy/LDS rules for RDNA. Wave32 changes the occupancy math relative to GCN's wave64; LDS bank conflicts are the first thing to fix in a tiled kernel.
- Applies to us: **yes** (RDNA2 is wave32-native).
- Take: wave32, workgroup multiple of 64, padded LDS, swizzled loads.

### 87. AMD Radeon RX 6700 product page
- URL: https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6700.html
- Type: docs
- Measured: 36 CU, 10 GB GDDR6, 160-bit, **320 GB/s**, 80 MB Infinity Cache, **effective memory bandwidth up to 1065 GB/s**, 11.29 TFLOPS FP32, 22.58 TFLOPS FP16, 175 W. [L]
- Mechanism/claim: our exact card. The 320 GB/s is the GDDR6 roofline; the 1065 GB/s "effective" figure is the Infinity Cache bandwidth, only reachable for working sets that fit in 80 MB.
- Applies to us: **yes**: this is the hardware constraint every decode kernel runs into.
- Take: 320 GB/s is the decode roofline; IC helps KV/activations, not a 3.8 GB weight stream.

### 88. RDNA2 INT8 DP4A engineering report (RX 6700 XT, Windows 11)
- URL: https://github.com/onuracar-dev/dlss5-rdna2-dp4a/blob/main/docs/RDNA2_ENGINEERING_REPORT.md
- Type: repo
- Measured: RX 6700 XT (gfx1031, 40 CU, 12 GB, 96 MB IC), Windows 11, Adrenalin 26.11.2, Vulkan 1.4.315 LLPC: stock `GL_KHR_cooperative_matrix` lowering takes **5-7 minutes** to compile a single Swin shader, spills heavily, and yields **7,494.2 ms/frame (~0.13 FPS)** at 1080p with 28.76 dB. Replacing every matmul with six DP4A wave32 kernels gives 0 scratch and **~53 TOPS peak INT8** (4 MACs/clk/lane), with cold compiles 87 ms-2.3 s.
- Mechanism/claim: RDNA2 has no matrix units; LLPC's cooperative-matrix path is catastrophic on gfx103x, while `v_dot4_i32_i8` via `GL_EXT_integer_dot_product` is the fast path. All kernels are wave32-friendly, 9-44 KB LDS, 77-201 VGPRs.
- Applies to us: **yes**, and it is the only Windows gfx1031 kernel-level report with compile times and frame times I found. It is a DLSS/vision workload, not an LLM, and it is a single author's project.
- Take: the DP4A path and the warning; never use `KHR_cooperative_matrix` on RDNA2.

### 89. Strata: AMD HIP notes for RDNA2
- URL: https://github.com/Niko1221/Strata/blob/main/docs/AMD_HIP.md
- Type: docs
- Measured: RDNA2 (gfx1030/1031): hipBLASLt ships **no gfx1030 kernels**; rocBLAS has tuned kernels for FP16-in/FP16-out only; FP16-in/FP32-out and BF16 run generic kernels about **6.6x slower**. `rocblas-bench`, M=2560, K=2304, FP32 accumulate: N=108 **6.9 TFLOPS** (FP16->FP32) vs **10.8 TFLOPS** (FP16->FP16). No `v_dot4_i32_iu8` on RDNA2, so dp4a uses the signed `v_dot4_i32_i8`; no WMMA.
- Mechanism/claim: the library/kernel gaps, not the raw ALU, are the RDNA2 tax: the fast rocBLAS path is FP16 output, and the FP32-output path is 1.6x slower. hipBLASLt has no gfx1030 tuning table.
- Applies to us: **yes**: gfx1031 has the same instruction set; the 6.9-vs-10.8 TFLOPS pair is a concrete reason to keep GEMM outputs FP16.
- Take: keep the GEMM output in FP16 and convert in the epilogue; do not call hipBLASLt on RDNA2; measure the rocBLAS solution table for our shapes.

### 90. Strata PR: rocBLAS prompt route on RDNA2 (RX 6900 XT)
- URL: https://github.com/Niko1221/Strata/pull/7335
- Type: issue
- Measured: RX 6900 XT (gfx1030, 80 CU), Inkling-2-Mini SQ-15: prompt **198/192 tok/s** at 4K/16K before, **807-810 / 815-816 tok/s** after the rocBLAS route + tiled prompt attention + `--chunk 1024` + `PIN_CORE`; decode **44.3 -> 49.4** at 4K, **40.3 -> 46.2** at 16K, **37.7 -> 42.9-43.2** at 32K (64K context, FP8 KV). rocBLAS 6.9/10.8 TFLOPS (FP16->FP32/FP16->FP16).
- Mechanism/claim: on RDNA2 every WMMA MoE/attention/GEMM fast path is skipped; routing the prompt GEMM through rocBLAS and tiling prompt attention recovers a 4x prompt speedup and a smaller decode gain. The GPU was 99% busy before, so the gain is kernel efficiency, not occupancy.
- Applies to us: **yes**: same ISA, but the 6900 XT has 80 CU and 512 GB/s vs our 36 CU/320 GB/s. It is the closest "comparable project on RDNA2" evidence.
- Take: the rocBLAS prompt route + tiled prompt attention + chunking is the pattern to port; measure on gfx1031 before claiming the same 4x.

### 91. ROCm: AMD GPU hardware specifications (RX 6700 exact)
- URL: https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html
- Type: docs
- Measured: **RX 6700 (gfx1031): 10 GiB, 36 CU, wavefront 32 or 64, LDS 128 KiB, L3 80 MiB, L2 3 MiB, L1 vector 128 KiB, VGPR 512 KiB, SGPR 32 KiB**. RX 6700 XT: 12 GiB, 40 CU, L3 96 MiB, same LDS/L2/VGPR. [L]
- Mechanism/claim: exact resource limits for our card: 80 MB L3 (Infinity Cache), 3 MB L2, 128 KiB LDS, 512 KiB VGPR file. These bound tile size, occupancy, and how much KV/activation working set can stay on-chip.
- Applies to us: **yes**, exact card.
- Take: use 64 KiB LDS per workgroup, 3 MB L2 / 80 MB L3 for tiling, and the 512 KiB VGPR file as the occupancy budget.

---

## 5. Comparable projects and their stack choices

### 92. llama.cpp build documentation (backend matrix)
- URL: https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- Type: docs
- Measured: none; documents CUDA, HIP, Vulkan, SYCL, OpenCL, Metal, and other backends, with the CMake flags (`-DGGML_VULKAN=ON`, `-DGGML_HIP=ON`, `-DAMDGPU_TARGETS=...`, etc.).
- Mechanism/claim: llama.cpp is a C++/ggml engine with multiple interchangeable backends; the backend is a build-time choice, and the same graph runs on all of them.
- Applies to us: **yes**: this is the reference implementation and the fastest way to get a measured baseline on gfx1031.
- Take: build Vulkan and HIP from the same commit; keep the commit hash in every result row.

### 93. Extensa: C++20/CUDA engine for 8 GB consumer GPUs
- URL: https://github.com/dialectmaterial/extensa
- Type: repo
- Measured: RTX 5060 Laptop, 8 GB, 315.5 GB/s, Qwen4-35B-A3B NVFP4 + Q6_32 + DFlash2: **112-128 tok/s** interactive, **1,706-1,845 tok/s** prefill (8K-15.6K), 128K context, 0.019 mean KLD; llama.cpp UD-IQ2_XXS **44-51 tok/s**, Q4_K_XL **10-15 tok/s** on the same GPU.
- Mechanism/claim: a from-scratch C++20/CUDA engine with pinned host experts, QSA gather, MMQ kernels, DFlash2 speculation, and a zero-Python runtime beats llama.cpp by 2-10x on the same 8 GB card; the prefill gap (50x) is kernel selection, not quantization.
- Applies to us: **no** directly (CUDA/NVIDIA, no AMD backend), but the architecture is the closest analogue to our 10 GB problem.
- Take: pinned host experts + gather + MMQ + graph capture; the 50x prefill is a kernel/graph result, not a model result.

### 94. Bantam: llama.cpp patches for 6 GB / 256K context
- URL: https://github.com/mohamed-rabee3/bantam
- Type: repo
- Measured: GTX 1660 SUPER 6 GB, Qwen4-35B-A3B UD-IQ2_XXS: **40 tok/s** decode at 16K, **445-500 tok/s** prefill, 256K usable, MMLU-Pro 77.1%; 128K: 293 prefill / 31.2 decode; 256K: 249 prefill / 24.6 decode. QSA gather patch: at 256K prefill **81 -> 249 tok/s**, decode **6 -> 25 tok/s**. `GGML_CUDA_FORCE_MMQ` improved prefill **46%** on Turing vs cuBLAS. KV-in-host at 64K: decode **5.8 -> 18.4 tok/s**.
- Mechanism/claim: six llama.cpp patches: accurate memory planning, expert prefetch on a second stream, QSA gather (only selected K/V rows), KV in host, launcher heuristics, MMQ. The sparse-attention gather is the biggest decode lever at long context.
- Applies to us: **partly**: CUDA-only patches, but the mechanisms (QSA gather, MMQ, host KV, prefetch) are portable to HIP/Vulkan.
- Take: the QSA gather and MMQ lessons; do not port the CUDA code, port the data movement.

### 95. ExLlamaV2: CUDA-only, EXL2 quant
- URL: https://github.com/turboderp-org/exllamav2
- Type: repo
- Measured: RTX 3090 Ti / 4090: Llama 7B GPTQ **181 / 205 t/s**; 13B **110 / 114**; 33B **44 / 48**; OpenLlama 3B **259 / 296**; CodeLlama 34B EXL2 4.0 bpw **44 / 50**; Llama2 7B EXL2 3.0 bpw **217 t/s** (3090 Ti column).
- Mechanism/claim: ExLlamaV2 is a CUDA/PyTorch extension with its own quant format and fused GEMV kernels; the speed comes from a quant layout designed for the kernel, not from the framework.
- Applies to us: **no** (CUDA-only; no HIP backend). The lesson is the co-design of quant format and GEMV.
- Take: if we design a 4-bit format, design the GEMV around `v_dot4_i32_i8`/`v_dot2_f32_f16` at the same time; a format without a matching kernel is a liability.

### 96. MLX: Apple silicon array framework
- URL: https://github.com/ml-explore/mlx
- Type: repo
- Measured: none in the README; Apple silicon only, unified memory, lazy computation, C++/C/Swift/Python APIs.
- Mechanism/claim: MLX assumes unified CPU/GPU memory and Metal; its performance model (no discrete VRAM, no PCIe) does not transfer to a 10 GB discrete card.
- Applies to us: **no**.
- Take: the useful idea is the lazy graph and fusion; the memory model is the opposite of ours.

### 97. ik_llama.cpp: CPU-first llama.cpp fork
- URL: https://github.com/ikawrakow/ik_llama.cpp
- Type: repo
- Measured: no single headline number in the README; "llama.cpp fork with better CPU performance"; the only fully functional and performant compute backends are CPU (AVX2 or better, ARM); k-quants lack CUDA row-interleaved implementations, so those matmuls stay on the CPU and lower prompt speed.
- Mechanism/claim: the fork invests in CPU quant kernels and row-interleaved formats; GPU offload is secondary and format-dependent.
- Applies to us: **partly**: when experts spill to host RAM on a 10 GB card, the CPU-side quant kernel is on the critical path.
- Take: for host-resident experts, use row-interleaved quant kernels and keep the MoE combine on the CPU; test before offloading.

### 98. austxu: 13.93% faster Llama 2 decode on RX 6700 XT (Vulkan)
- URL: https://github.com/austxu/RX-6700XT-Optimization
- Type: repo
- Measured: RX 6700 XT, Llama-2-7B Q4_0, Linux Vulkan: control **75.23 t/s** -> optimized **85.71 t/s** (+13.93%, 95% CI +13.66..+14.19) with FA off; FA on **80.57 -> 89.67** (+11.29%); `pp512` unchanged (+0.004%, +0.015%). ABBA design, 84 samples per row, 174 W cap, 95 C abort. A later port to master produced byte-identical output but failed the predeclared CPU-vs-Vulkan accuracy gates, so no current-master timing was claimed.
- Mechanism/claim: decode-only Vulkan kernel/graph changes on Navi 22 can recover ~14% without touching prompt processing; the gain is in the small per-token graph.
- Applies to us: **yes** (same card family, Linux). The accuracy-gate failure is as important as the speedup.
- Take: 14% is available in the decode graph, but gate every change on logits/tokens, not just tok/s; the master port's accuracy failure is a warning.

### 99. markb-1: what runs on an RX 6700 XT (Windows 11)
- URL: https://github.com/markb-1/rx6700xt-local-ai
- Type: repo
- Measured: Windows 11, llama.cpp b11146 Vulkan, Qwen3-30B-A3B Q4_K_M (30B, 12 GB card): `-ngl 30` **34.1 tok/s** gen / **384.2** prompt; `-ngl 0` **15.1** gen / 223.4 prompt; CPU-only **20.6** gen / 89.4 prompt; `-ncmoe 18` **33.0** gen / 350.0 prompt. The 30B does not fit; the best generation is the maximum layer split, and CPU-only beats `-ngl 0` because the PCIe round trip costs more than it saves at batch 1.
- Mechanism/claim: a practical Windows/Vulkan compatibility and tuning matrix for RDNA2; the offload sweep is the useful part, and the "CPU-only beats ngl0 for decode" result is a direct PCIe-vs-compute trade.
- Applies to us: **yes**: Windows 11, same card family (12 GB XT vs our 10 GB), llama.cpp Vulkan baseline.
- Take: run the ngl/ncmoe sweep on our card; the best decode config may be the one that keeps the GPU out of the small-matmul path entirely.

### 100. flatrick: llama.cpp HIP for gfx1031 via gfx1030
- URL: https://github.com/flatrick/llama.cpp-hip-gfx1031
- Type: repo
- Measured: none; builds llama.cpp HIP with `-DAMDGPU_TARGETS="gfx1030"` and bakes `HSA_OVERRIDE_GFX_VERSION=10.3.0` into the Dockerfile because "rocBLAS support for gfx1031 is unreliable here, while the gfx1030 path works cleanly"; provides ROCm and Vulkan Dockerfiles and a launcher.
- Mechanism/claim: the mainstream workaround for gfx1031 is to compile for gfx1030 and spoof the GPU, accepting that gfx1031-specific rocBLAS kernels are not used.
- Applies to us: **yes**: it is the fallback if native gfx1031 rocBLAS is not reliable, and it contrasts with TheRock's native gfx1031 route (62-66).
- Take: keep two HIP recipes: native gfx1031 via TheRock, and gfx1030+override via mainline; measure both before choosing.

---

## Table: backend -> measured tok/s or GB/s on AMD -> source

| Backend / stack | Card, OS | Measured | Source |
|---|---|---|---|
| llama.cpp Vulkan, Llama-2-7B Q4_0 | RX 6700 XT, Linux (RADV) | 84.21 tg / 1247.24 pp t/s; ~322 GB/s derived (84% of 384 GB/s) | 51 |
| llama.cpp Vulkan + FA, same | RX 6700 XT, Linux | 88.43 tg / 1304.95 pp t/s | 51 |
| llama.cpp ROCm, Llama-2-7B Q4_0 | RX 6700 XT, Linux, ROCm 6.4.4 | 70.30 tg / 1239.37 pp; FA 76.55 / 1418.90 | 52 |
| llama.cpp ROCm, gemma-4-12b IQ4_NL | RX 6700 XT, Ubuntu 26.04, ROCm 7.1 | 34.60 tg / 653.9 pp; Vulkan 40.92 / 354.4 | 53 |
| llama.cpp ROCm vs Vulkan, Mistral-7B Q4_0 (2024) | RX 6700 XT, Linux | 59.07 vs 23.22 tg; 1023 vs 310 pp | 54 |
| LM Studio ROCm vs Vulkan, Qwen3.5-9B Q4_K_M | RX 6700 XT, **Windows 10** | 48.13 vs 40.77 tok/s (+18%) | 66 |
| vLLM ROCm (user report) | gfx1031, **Windows 11**, ROCm 7.15 | 59-62 tok/s, Qwen3.5-4B AWQ 4-bit | 64 |
| rocBLAS FP16, 2560x2304x108 | RX 6900 XT (gfx1030), Linux | 10.8 TFLOPS FP16->FP16; 6.9 FP16->FP32 | 89 |
| rocBLAS FP16 (user report) | gfx1031, **Windows 11** | 25.97 TFLOPS | 64 |
| llama.cpp Vulkan, Qwen3-30B-A3B Q4_K_M | RX 6700 XT, **Windows 11** | 34.1 tg / 384.2 pp at `-ngl 30`; 20.6 tg CPU-only | 99 |
| Rusticl vs ROCm OpenCL, LuxMark | RX 6700 XT, Linux | 37,423 vs 36,108 points | 55 |
| RX 6700 spec | RX 6700, 10 GB | 320 GB/s GDDR6; 1065 GB/s effective IC | 87 |
| RX 6700 hardware (exact) | RX 6700, 10 GB | 36 CU, 320 GB/s GDDR6, 80 MB L3, 3 MB L2, 128 KiB LDS, 512 KiB VGPR | 91 |
| Windows Vulkan ReBAR spill | RTX 3060, Windows 11 | decode up to **-11%**; 7.5-8.5 GB stays in VRAM | 67 |
| Windows Vulkan vs Windows ROCm, Qwen3.8-27B-UD-Q4_K_M | 2× RX 9070 XT, Windows 11 | Vulkan prompt -15..-20% vs ROCm, decode parity; NVFP4 Windows ROCm prompt -84% vs Linux | 69 |

Non-AMD reference points (not in the table): Extensa on an 8 GB RTX 5060 Laptop, 112-128 tok/s decode and 1,706-1,845 tok/s prefill, versus llama.cpp 44-51 tok/s on the same card (source 93); Bantam on a 6 GB GTX 1660 SUPER, 40 tok/s decode / 445-500 tok/s prefill at 256K (source 94); ExLlamaV2 181-205 tok/s on a 7B GPTQ on 3090 Ti/4090 (source 95).

**Reading the table.** The 6700 XT rows are 384 GB/s cards; our 320 GB/s card cannot be assumed to hit the same tok/s. The only Windows/gfx1031 ROCm-vs-Vulkan pair is source 66 (48.13 vs 40.77), and the only Windows/gfx1031 rocBLAS number is source 64 (25.97 TFLOPS, user-reported). Everything else is Linux, RDNA3/4, or a different vendor.

---

## What to test next on this box (one page)

No GPU is present in this session. These are ordered so that each step either kills a branch or produces a number we can compare with the table. Run each with the same model file, the same prompt set, and 3 repetitions; log wall time, GPU clock, and VRAM residency.

**A. Establish the Windows Vulkan baseline (highest value, no ROCm needed).**
1. Build llama.cpp at one pinned commit with `-DGGML_VULKAN=ON`; run `llama-bench -m <7B Q4_0> -ngl 99 -fa 0,1` and `-p 512 -n 128`. Gate: does `tg128` reach >=70% of 320 GB/s (i.e. >=58 tok/s on a 3.82 GB model)?
2. Repeat with `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` (source 67). Record decode and actual VRAM. Gate: >=5% decode or >=0.5 GB more resident weights.
3. Sweep `-ngl` and `-ncmoe` on a 30B-A3B Q4_K_M (source 99). Gate: find the config that maximizes decode, not the one that maximizes layers.

**B. Try the native gfx1031 HIP route (TheRock), then the gfx1030 fallback.**
4. Install TheRock's gfx1031 Windows runtime + rocBLAS/hipBLASLt gfx103X data (sources 62-63). Run `hipInfo.exe` and a rocBLAS FP16 GEMM (M=2560, K=2304, N=108), recording both FP16->FP16 and FP16->FP32. Gate: the FP16->FP16 / FP16->FP32 ratio is >=1.5x (the RDNA2 ratio in source 89); if both are far below the 25.97 TFLOPS Windows claim (source 64), the kernel data is wrong and an LLM run will not fix it.
5. If the native runtime enumerates but rocBLAS is bad, repeat with `-DAMDGPU_TARGETS=gfx1030` + `HSA_OVERRIDE_GFX_VERSION=10.3.0` (source 100). Gate: same GEMM numbers; compare startup and stability.
6. Build llama.cpp HIP and run the same 7B Q4_0 bench as step 1, with FA on/off. Gate: compare `pp512` and `tg128` to the Vulkan baseline; expect HIP to win prefill and lose decode (sources 52-53). Record the crossover prompt length.

**C. Kernel and memory truth.**
7. Write a 1 GB triad/copy kernel in HIP (or Vulkan) and measure read-only bandwidth at 1, 2, 4, 8 GB working sets. Gate: read-only >=280 GB/s at 1 GB (87.5% of the 320 GB/s spec); if not, the driver/clock is the problem, not the model.
8. Measure the same kernel at 64 MB (fits 80 MB IC) and 256 MB (does not). Gate: quantify the IC benefit; this tells us whether KV/activations can be IC-resident.
9. Compile the 4-bit GEMV twice: `-mwavefrontsize64` and default wave32. Gate: record the delta; if wave32 is not faster, the kernel is not dot-bound and the bottleneck is memory or LDS.
10. Implement the GEMV once with `v_dot4_i32_i8` (or `v_dot2_f32_f16` for FP16) and once with plain FMA. Gate: >=1.5x from the dot instruction, matching the ISA claim (source 83).
11. On Vulkan, test `GL_EXT_integer_dot_product` (the source 88 path) against a plain shader. Gate: same >=1.5x; if the extension is missing on our driver, record it and fall back to HIP.

**D. Host-submission overhead (the thing that kills custom engines).**
12. Time 10k empty dispatches on Vulkan and on HIP on Windows. Gate: <=40 µs/dispatch (source 80's native-Vulkan range); if >100 µs, batch command buffers before writing more kernels.
13. Time a 100-dispatch/token decode graph with and without command-buffer batching/pre-recording (sources 81-82). Gate: batching >=1.3x; this is the same lever ZINC and ZML found.
14. Test `VK_EXT_memory_budget` reporting against actual residency after a 9.5 GB model load. Gate: reported budget within 0.3 GB of what stays resident; if not, the Windows residency illusion (source 67) is active.

**E. Cheap ecosystem probes, one afternoon each.**
15. `iree-compile --iree-hal-target-device=hip --iree-rocm-target=gfx1031` on a 256x256 matmul; run with the TheRock runtime (source 74). Gate: compiles and matches rocBLAS within 5%; otherwise drop IREE.
16. Try Mojo/MAX `--target-accelerator gfx1031` (source 77 lists only gfx1030/gfx1033). Gate: compiles; if it rejects the target, close the branch.
17. Try Triton on gfx1031 with the ROCm runtime (source 73). Gate: a `tl.dot` kernel compiles and beats the FMA fallback; if it only emits FMA, close the branch.

**Stop rules.** If step 1 gives <50 tok/s on a 7B Q4_0 at 4K, fix the Vulkan baseline before any HIP work. If step 4 gives <6 TFLOPS FP16->FP32, the Windows rocBLAS path is not ready; use Vulkan for decode and revisit HIP only for prefill (source 53). If step 12 gives >100 µs/dispatch, no kernel-level work will save the engine; fix submission first.

---

## Verification note

- All 50 URLs were fetched with `curl` on 2026-12-07; 49 returned HTTP 200 on the first pass and one GitHub URL returned HTTP 429 and then 200 on retry. The RDNA2 ISA endpoint returned a 4.4 MB PDF; the docs pages returned HTML.
- Self-reported and not independently reproduced: source 64 (TheRock issue: 25.97 TFLOPS, 59-62 tok/s), source 65 (single-machine Windows guide), source 66 (project's own LM Studio benchmark), source 88 (single-author DP4A report), source 98 (author-operated with a later accuracy-gate failure), source 69 (community benchmark with a P2P caveat).
- Vendor claims marked `[L]`: sources 60, 61, 83, 87, 91. The HIP SDK table and the TheRock table disagree on gfx1031 Windows support because they describe different distribution channels; both are reported above without resolving the conflict.
- No final verdict is written here. The evidence stops at the table and the test list.
