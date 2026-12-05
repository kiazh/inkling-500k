# Alternative compute runtimes on Windows for the RX 6700 (Navi 22, gfx1031)

Research snapshot, 2026-12-04. **No GPU was run for this document.** It is a ranked
transfer report plus arithmetic on already-measured numbers, not a new benchmark.

Labels: **[L]** external measured, **[M]** this project measured, **[A]** inference or
arithmetic from measured terms. Every number that is not ours names its source at the
bottom. A number that is ours without a raw log is marked [A], not [M].

Sources read for the local side: `docs/memory-wall.md`, `docs/ffn-r4.md` 21-23,
`docs/weight-path.md` 4, `docs/environment.md`, `results/summary.md`, the tail of
`docs/autonomous-log.md`, `rust-engine/Cargo.toml`, and the installed driver/runtime
inventory of this box.

---

## 0. The one correction that changes the question

**Navi 22 is gfx1031, not gfx1030.** gfx1030 is Navi 21 (RX 6800 / 6800 XT / 6900 XT /
6950 XT / PRO W6800 / V620). The RX 6700, RX 6700 XT and RX 6750 XT are gfx1031. The
device ID on this box is `1002:73DF`, which is Navi 22. AMD's own Windows support matrix
lists the RX 6700 as `gfx1031`, Runtime only, **HIP SDK ❌** [L AMD].

This matters because the support question has two different answers:

| target | is it this card? | Windows HIP SDK | TheRock device wheel | notes |
|---|---|---|---|---|
| gfx1031 | **yes** | ❌ (official) | ✅ `device-gfx1031` | native target; no override needed if the binary contains gfx1031 |
| gfx1030 | no (Navi 21) | ❌ in 7.1.1/7.2, ✅ in some 7.2.1 Radeon docs | ✅ `device-gfx1030` | what a gfx1030-built llama.cpp binary expects; needs `HSA_OVERRIDE_GFX_VERSION=10.3.0` on this card |

So "gfx1030, Navi 22" is a conflation. The card answers to **gfx1031**. Everything below
is written for gfx1031 and states where a gfx1030-built binary or the gfx1030 override
changes the answer.

Our ground truth, for the arithmetic:

| item | value | label |
|---|---|---|
| GPU | RX 6700, Navi 22 XL, 36 CU, 10 GB GDDR6, 160-bit, **320 GB/s**, 80 MB Infinity Cache, 175 W | [L AMD] |
| Driver | Adrenalin 26.11.2, 32.0.21045.29003, Vulkan 1.4.315 | [M environment.md] |
| Our pure-read stream | **141.7 GB/s** (44.3% of 320), pattern-independent, 3.92 GB bank | [M ffn-r4 23] |
| Our GEMV | 137.0-139.3 GB/s sustained | [M ffn-r4 22] |
| Our hot weight path | 174-187 GB/s, at the IQ2_XXS ISA ceiling | [M weight-path 4.4] |
| Our KV path | 255-267 GB/s, L2-resident at short context | [M memory-wall] |
| Our decode | ~25 tok/s @4K (39 ms m=1 floor), **21.0 @128K, 8.27 @500K** | [M autonomous-log] |
| llama.cpp Vulkan on this box | 37.6 tok/s @4K q8, 19.8 @32K q8, 20.8 @64K q4, 19.8 @128K q4 | [M summary.md] |

---

## 1. Verdict

**1. 141.7 GB/s is not the card and not Vulkan.** A gfx1030 sibling (RX 6800, 512 GB/s)
does **407 GB/s** on a dense 4-bit model under llama.cpp Vulkan, and **324 GB/s** under
HIP on Windows. Bandwidth-scaled to our 320 GB/s card those are **~255** and **~202
GB/s** [A]. Our 141.7 is 56% of the Vulkan-scaled figure and 70% of the HIP-scaled
figure. The gap is our kernel shape and our 2-bit format, not the API.

**2. At the same format, Vulkan beats HIP at decode on gfx1030** in every measured pair
found. gpt-oss-20b MXFP4: Vulkan 145.9 vs HIP 121.2 tok/s. Qwen3.8-27B IQ4_XS: 28.4 vs
26.1. Llama-7B Q4_0: 106.5 vs 93.6. HIP wins prefill by 7-11% [L llama.cpp #10879 /
#15021]. So a runtime switch is not the obvious decode win. It is a bet that HIP's
compiler and ISA control can fix a kernel that Vulkan's compiler currently compiles
badly.

**3. The cheapest decisive experiment is not a port.** Run `clpeak --bandwidth` on
Vulkan, then HIP, then OpenCL, with a working set past the 80 MB Infinity Cache. If
Vulkan passes 200 GB/s, the 141.7 was an instrumentation/shape artifact and no runtime
switch is needed. If only HIP passes, port. If none passes, check clocks, power and the
desktop before touching code.

The ranked table and the pre-registered gates are below. The arithmetic that ties the
whole thing together is in section 5: even a perfect IQ2_XXS kernel is capped at 176-187
GB/s by its own instruction cost, so **the runtime can win the 3.8-4.8 ms to that cap;
the format can win 8.8 ms**.

---

## 2. Ranked table

Rank is by (expected GB/s gained on the binding path) x (evidence strength) / (port
cost). The control row is not ranked; it must run first.

| # | runtime / path | Windows support for gfx1031 (gfx1030 mode) | measured bandwidth or tok/s | effort to port our hot kernels | risk | verdict |
|---:|---|---|---|---|---|---|
| 0 | **Vulkan (current, control)** | native, driver 26.11.2 | **141.7 GB/s** read [M]; 25.0 tok/s 4K / 21.0 128K / 8.27 500K [M] | 0 | none | Run the 1 GiB stream first. If it passes 200 GB/s, no port. |
| 1 | **HIP / TheRock (7.14-10.x)** | official HIP SDK ❌ for gfx1031; **TheRock `device-gfx1031` ✅**; HIP SDK 7.1.1/7.2 failed gfx1030 detection in two reports [L] | **324 GB/s implied** (Bonsai 27B PQ2_0, 44.94 tok/s, RX 6800 XT Windows) [L/A]; decode 121.2 vs 145.9 tok/s HIP vs Vulkan on gpt-oss-20b [L] | 4-6 wk weight path; ~3 mo full engine | medium | Best candidate to exceed 141.7. But same-format decode is behind Vulkan, so port only if the STREAM gate passes and the compiler wins on our kernel. |
| 2 | **OpenCL 2.0 (AMD driver)** | runtime staged (`amdocl64.dll` 10.0.3652.0) but **ICD not registered on this box** [M] | no Navi 22 clpeak number found; a float4 stream should reach 70-90% of 320 = 224-288 GB/s [A] | 4-6 wk weight path; +2 wk interop | medium-high | Cheap 15-min test. Likely HIP-like; `cl_khr_integer_dot_product` is not guaranteed on this 2.0 driver; interop is the blocker. |
| 3 | **D3D12 compute (not DirectML)** | native, DX12 Ultimate 12_2 | no 26B MoE number; DirectML int4 is 8.8 vs fp16 46.8 tok/s because its `MatMulNBits` is non-fused [L] | 6-10 wk (API layer + HLSL) | high | Only if 1-2 fail and the Vulkan control also fails. No evidence of a win. |
| 4 | **IREE (Vulkan / ROCm HAL)** | Vulkan ✅; ROCm needs HIP | no gfx1030 number; AMD rated "Good" on RDNA+ [L] | 3+ mo; model re-import, lose our kernels | high | Codegen comparator only, not a port target. |
| 5 | **Triton (AMD backend)** | 3.8 works on RDNA2; **3.9 removed gfx10** (2026-10-27) [L] | no gfx1030 number; no WMMA on RDNA2 [L] | 3+ mo; not integrable into Rust | high | Dead end on 3.9; keep 3.8 only as a microbench tool. |
| 6 | **ZLUDA (CUDA translation)** | v6/v7 with Windows loader; needs ROCm libs | llama.cpp "nearly identical to ROCm" (author) [L]; SGEMM +0.45-2.20% on gfx1200 [L]; no RDNA2 number | 2+ mo (write CUDA first) | very high | Reject: can at best match HIP, which is behind Vulkan at decode. Unfunded since 2026-06. |
| 7 | **DirectML** | yes via ONNX Runtime DML EP | int4 non-fused: 8.8 vs fp16 46.8 tok/s on a 360M model [L]; ORT GenAI DML cannot reuse a KV cache [L] | not applicable to custom kernels | reject | Reject on mechanism: it cannot run IQ2_XXS GEMV, paged KV or our attention. |
| 8 | **WebGPU / wgpu** | yes (Vulkan or D3D12 underneath) | no measured number; same backend plus validation | 4-8 wk | high | Default 128 MiB storage binding / 256 MiB buffer; our 3.92 GB bank needs raised limits that are not guaranteed. Reject. |
| 9 | **vkBasalt / queue priority / async compute** | n/a | priority affects p99, not mean; async prefetch is worth 0.3-0.6 ms [M/A] | 30 min each | low | Micro-knobs, not runtimes. Test priority and subgroup 64; reject vkBasalt. |

### 2.1 Why the ranking is this order

- **HIP is first only because of one number**: 44.94 tok/s on a 7.21 GB dense model on
  a gfx1030 card under Windows. That is 324 GB/s implied, 63% of that card's peak, from
  a stack that ships and runs today [L PrismML]. No other Windows stack I found has a
  published gfx1030 measurement at this model class above 141.7.
- **OpenCL is second because it is nearly free to test**: the driver already staged the
  runtime in the DriverStore. The ICD is the only missing link. If it works, it is a
  second independent compiler on the same DRAM path with no 700 MB install.
- **D3D12 is third because it is the only remaining API with a different shader
  compiler**. DirectML is not that API; it is an operator library.
- **IREE/Triton/TVM are compiler projects, not drop-in runtimes.** They cannot express
  `inkling2_loop`'s KV codec, router or IQ2_XXS decode without re-authoring the model.
  Their only legitimate use here is to compile a 1 GiB stream and see what their codegen
  does; that is a 2-hour experiment, not a port.
- **ZLUDA is a CUDA shim.** We have no CUDA path. To use it we would first write CUDA
  kernels, then ship a CUDA driver path, then hope a translation layer beats native HIP.
  The measured hierarchy already says HIP is behind Vulkan at decode.
- **DirectML is rejected on mechanism, not on speed.** Its `MatMulNBits` is
  dequantise-to-fp16 then GEMM, so 4-bit moves *more* bytes than fp16 and measured 8.8
  vs 46.8 tok/s. It also cannot reuse a KV cache in ORT GenAI. Both are fatal for a
  26B MoE at long context.
- **wgpu is the same Vulkan/D3D12 backend with a validation layer and binding limits.**
  It cannot represent our 3.92 GB bank without raising limits that many adapters cap at
  2 GiB. It adds dispatch overhead to a token that already has 2,104 barriers.

---

## 3. Pre-registered gates

Every gate is pass/fail with a number, not a vibe. "Working set > 80 MB" means past the
80 MB Infinity Cache; for a 1 GiB buffer that is automatic.

| gate | candidate | exact test (copy-paste-able) | pass | kill | time |
|---|---|---|---|---|---|
| **G0a** | Vulkan control | Download clpeak 3.1.0 Windows AMD64 (plain zip), unblock, extract. `clpeak --list-devices` then `clpeak --devices vulkan:0 --bandwidth -o vk.json`. Check `--verbose` that the working set is > 80 MB. | **>= 200 GB/s** | <= 160 GB/s | 10 min |
| **G0b** | Vulkan, our stack | Add `vk-stream` to `rust-engine`: 1 GiB storage buffer, one `uvec4` load per thread, XOR-reduce to one word, **one dispatch per rep, timestamp before/after the dispatch, no per-rep barrier**, 20 reps after 3 warm-ups. Print GB/s and a sum. | >= 200 GB/s | <= 160 GB/s | 45 min |
| **G1a** | HIP / TheRock | `py -3.12 -m venv C:\rocm-gfx1031`; `C:\rocm-gfx1031\Scripts\pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "rocm[libraries,devel,device-gfx1031]"`; `rocm-sdk test`; `hipInfo.exe` must print gfx1031. Then `$env:HIP_PATH = (rocm-sdk path --root)`; `$env:PATH = "$(rocm-sdk path --bin);$env:PATH"`; `clpeak --devices rocm:0 --bandwidth -o hip.json`. | **>= 200 GB/s** | <= 160 GB/s | 45 min |
| **G1b** | HIP whole stack | Download llama.cpp `b12810` `win-hip-radeon-x64`; set `$env:HSA_OVERRIDE_GFX_VERSION="10.3.0"` (the release is built for gfx1030); run `llama-bench -m <Inkling-2-Mini-UD-IQ2_XXS.gguf> -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128`. Compare to our measured Vulkan 4K q8: 173.1 pp / **37.6 tg**. | **>= 41.4 tok/s** (1.10x Vulkan) | <= 37.6 tok/s | 20 min |
| **G2a** | OpenCL | Register the staged ICD (admin): `$dll="C:\Windows\System32\DriverStore\FileRepository\amdocl.inf_amd64_693206a191dfb649\amdocl64.dll"; New-Item "HKLM:\SOFTWARE\Khronos\OpenCL\Vendors" -Force; New-ItemProperty "HKLM:\SOFTWARE\Khronos\OpenCL\Vendors" -Name $dll -PropertyType DWord -Value 0 -Force`. Add the DriverStore dir to PATH. Run `clinfo.exe` (same dir) then `clpeak --devices opencl:0 --bandwidth -o cl.json`. | **>= 200 GB/s** | <= 160 GB/s | 15 min |
| **G2b** | OpenCL interop | If G2a passes: 50-line C test. Export a 1 GiB Vulkan buffer with `VK_KHR_external_memory_win32` (OPAQUE_WIN32), import into OpenCL with `cl_khr_external_memory_win32` and `clEnqueueReadBuffer`. If the extension is absent, try Vulkan -> D3D11 shared buffer -> `cl_khr_d3d11_sharing`. | zero-copy read >= 150 GB/s | extension absent | 45 min |
| **G3** | D3D12 | 1 GiB UAV, HLSL `uint4` stream, 20 reps, `ID3D12CommandQueue::GetTimestampFrequency` + query heap. Only if G0/G1/G2 all fail. | >= 200 GB/s | <= 160 GB/s | 2-3 h |
| **G4** | IREE | Compile a 1 GiB `flow.tensor.add` stream to `vulkan-spirv` and `rocm`; `iree-benchmark-module`. This measures codegen, not our model. | >= 200 GB/s | <= 160 GB/s | 2-3 h |
| **G5** | Triton | Triton 3.8 (not 3.9), 1 GiB `tl.load` sum kernel on the HIP backend. | >= 200 GB/s | <= 160 GB/s or toolchain fail | 2 h |
| **G6** | ZLUDA | llama.cpp CUDA build under ZLUDA, same model and flags as G1b. | >= Vulkan tg128 | < Vulkan tg128 | 1-2 h |
| **G7** | wgpu | 1 GiB storage buffer read in Rust/wgpu; request `max_storage_buffer_binding_size` and `max_buffer_size` from the adapter. | >= 200 GB/s **and** max binding >= 4 GiB | binding < 4 GiB | 2 h |
| **G8** | exotic knobs | (a) `VK_EXT_subgroup_size_control`, compile the stream at 64; (b) `VK_KHR_global_priority` high-priority compute queue, measure 4K decode p50/p99; (c) second queue for expert H2D prefetch. | (a) +10% GB/s; (b) p99 -20%; (c) -0.3 ms | no change | 30 min each |

**Run order is fixed: G0a -> G0b -> G1a -> G1b -> G2a -> G2b -> G3.** G0 is the control
that decides whether any of the rest is necessary. G1 and G2 are independent. G3 onward
only runs if the first three all fail to explain the 141.7. **The 200/160 GB/s thresholds
are pre-registered: they are fixed before the first run and are not moved after seeing a
number.** 200 is 1.41x today's 141.7; 160 is 1.13x, the point where a runtime gain is
inside the run-to-run spread of this box.

### 3.1 Why clpeak and not a bespoke kernel first

clpeak 3.1.0 (2026-11-26) has Vulkan, OpenCL, ROCm/HIP and WebGPU backends in one
binary, and its ROCm bandwidth test sizes the working set **past the Infinity Cache**
[L clpeak 3.0.0 notes]. That is exactly the mistake that could make 141.7 look like a
card limit. One tool, same kernel shape, same working set, three APIs: the cleanest
possible A/B. The bespoke G0b is the confirmation because it uses our buffer sizes and
our Vulkan device selection.

Caveat: clpeak's Windows ROCm zip needs the HIP runtime on PATH. The plain zip still
gives the Vulkan and (after G2a) OpenCL rows, so a ROCm install failure does not kill
the whole gate.

Two fallbacks for G1a. If the stable index does not resolve `device-gfx1031`, use the
legacy 7.14 index (`https://repo.amd.com/rocm/whl-multi-arch/`, the one the Bonsai
measurement used) or the nightly index; the wheel layout is the same. If clpeak's ROCm
zip lacks a gfx1031 code object and the device is not listed, build BabelStream's
`hip-stream` with the same TheRock `hipcc` for `gfx1031` and run
`hip-stream -s $((2**27))` (1 GiB arrays, 5 reps); that is a 2-minute compile and the
same 200/160 GB/s gate.

---

## 4. Per-runtime detail

### 4.1 ROCm / HIP on Windows

**Support.** AMD's Windows matrix lists the RX 6700 as `gfx1031`, Runtime only, HIP SDK
❌. The RX 6800/6800 XT/6900 XT/6950 XT are `gfx1030`; the 7.1.1 and 7.2 install pages
list them as HIP SDK ❌ too, while some 7.2.1 Radeon/Ryzen pages still show ✅. The
matrix is inconsistent across doc versions; the operational answer is: **do not rely on
the HIP SDK installer for any RX 6000 card on Windows.** Use TheRock, which ships
`device-gfx1030` and `device-gfx1031` wheels [L TheRock RELEASES.md].

Two independent reports say the HIP SDK fails at device enumeration:
- ROCm/HIP issue #3899: HIP SDK 7.1.1 on Windows does not detect an RX 6800 XT
  (gfx1030); HIP SDK 6.4 does. AMD reproduced it and said the 7.1.1 installer's 25.30
  driver branch lacks the gfx1030 hardware IDs; TheRock's driver-agnostic runtime
  detected it [L].
- PrismML's Bonsai Windows benchmark: HIP SDK 7.2 logged
  `ggml_cuda_init: failed to initialize ROCm: no ROCm-capable device is detected` and
  fell back to CPU at ~1.7 tok/s; TheRock 7.14.0 detected the card and ran at 44.94
  tok/s [L].
So: **HIP SDK 7.1.1/7.2 = broken for gfx1030 on Windows; TheRock 7.14+ = works.**

**What ships.** The HIP SDK for Windows includes the HIP runtime, `hipcc`/`amdclang`,
COMGR, `hipInfo`, `amdgpu-arch`, rocprofiler, and the math libraries: hipBLAS/rocBLAS,
hipFFT/rocFFT, hipRAND/rocRAND, hipSPARSE/rocSPARSE, hipSOLVER/rocSOLVER, MIOpen,
rocPRIM/hipCUB, rocThrust. `hipBLASLt` is Linux-only and `rocWMMA` may not ship in the
Windows SDK [L clpeak 2.1.4 notes]. TheRock splits this into `rocm-sdk-core` (~700 MB),
`rocm-sdk-libraries` (~100 MB), `rocm-sdk-device-gfx1031` (~50 MB) and `rocm-sdk-devel`
(compiler, `hipcc`) [L TheRock]. **We need only the compiler, runtime and `hipcc`** —
our GEMV, attention and KV kernels do not call rocBLAS or MIOpen. That removes the
biggest library-support risk.

**Is gfx1030 supported, or does it need the override?** Both. gfx1030 is a real LLVM
target and TheRock builds it; the card in this box is gfx1031, so a *gfx1030-built*
binary needs `HSA_OVERRIDE_GFX_VERSION=10.3.0` to load. A TheRock `device-gfx1031`
build does not need the override. The community has run gfx1031 cards this way since
ROCm 5.x: RX 6700 XT + `HSA_OVERRIDE_GFX_VERSION=10.3.0` + a gfx1030 build is the
standard recipe [L llama.cpp #15021, stew675 #214, markb-1 repo].

**Measured numbers.**

| measurement | card | stack | result | implied weight rate | label |
|---|---|---|---|---:|---|
| Bonsai 2 27B PQ2_0, 6.70 GiB dense, 44.94 tok/s | RX 6800 XT 16 GB, gfx1030 | Windows 11, TheRock 7.14, llama.cpp HIP | pp512 266.4 / tg128 **44.94** | **324 GB/s** (7.21 GB x 44.94) | [L] + [A] |
| gpt-oss-20b MXFP4 (3.6B active) | RX 6800 16 GB, gfx1030 | Linux, HIP, llama.cpp f1cee99 | pp512 2022 / tg128 **121.2** | >= 230 GB/s (active bytes) | [L] |
| Qwen3.8-27B UD-IQ4_XS, 14.35 GB dense | RX 6800 16 GB, gfx1030 | Linux, HIP, same commit | pp512 395 / tg128 **26.1** | **374 GB/s** (14.35 x 26.1) | [L] + [A] |
| Llama-7B Q4_0, 3.82 GB dense | RX 6700 XT 12 GB, gfx1031 as gfx1030 | Linux, ROCm 6.4.4, llama.cpp 8642541 | pp512 1418.9 / tg128 **76.55** | **292 GB/s** (3.82 x 76.55) | [L] + [A] |
| Qwen3.6-35B-A3B IQ4_XS, 17.85 GiB, 24/40 expert layers on CPU | RX 6700 XT 12 GB, gfx1031 as gfx1030 | Linux, ROCm 7.14.1, upstream b11804 | pp512 566 / tg **44.1** fresh, **21.4** at 117K | not computable (MoE + host experts) | [L] |
| same, 512-token chunk prefill | RX 6700 XT | r235 fork / upstream | 773-1031 @0, 510-617 @32K, 273-276 @120K | n/a | [L] |

The Bonsai number is the single most useful external fact in this document: a 26.9B
dense model at 2.13 bpw, fully on GPU, under Windows, on a gfx1030 card, at 44.94
tok/s. 7.21 GB x 44.94 = **324 GB/s**, 63% of that card's 512 GB/s. Bandwidth-scaled to
our 320 GB/s card: **~202 GB/s** [A]. That is 1.43x our 141.7.

The caveat is the format. PQ2_0 is PrismML's 2-bit container at 2.13 bpw, not IQ2_XXS's
256-entry grid + `madd8` chain. The 324 GB/s does not prove HIP compiles *our* kernel
better; it proves a HIP GEMV at 2.13 bpw can stream at 63% of peak on gfx1030. The
same-format A/B is the clean comparison, and it says Vulkan is ahead at decode by
9-20% [L].

**What HIP buys, mechanically.**
- `ld.global.nc` (read-only path) and `ld.global.cs` (streaming, evict-first). Vulkan
  and GLSL expose no portable cache-policy operand. On a 3.9 GB stream through an 80 MB
  Infinity Cache this is the one real ISA-level lever HIP has that Vulkan lacks.
- Wave64 (`-mwavefrontsize64`) and `__launch_bounds__`/VGPR control. A 64-wide wave with
  `uint4` loads is 1 KB per instruction; Vulkan's subgroup size is normally 32 and only
  controllable via `VK_EXT_subgroup_size_control`, if exposed.
- `v_dot8_i32_i4` / `v_dot4_i32_i8` intrinsics with no restrictions on gfx1030. These
  are also reachable from SPIR-V via `OpSDot` + `VK_KHR_shader_integer_dot_product`
  (Vulkan reports `integerDotProduct8BitSignedAccelerated` on NAVI23/gfx1032; not
  re-checked on NAVI22 here), so this is not a HIP-only win. But HIP's inline asm makes
  the layout experiment much faster.
- No win on: bytes per token, KV rate (already 255-267 GB/s, L2-bound), barrier count,
  or IQ2_XXS's 0.94 wave-instr/byte. HIP can shave instructions; it cannot remove the
  format's cost.

**Memory and interop, the real blocker.** At 500K we need ~5 GB of weights + 4.4 GB of
KV in 10 GB, which is why experts already stream from host. A hybrid "HIP owns weights,
Vulkan owns KV" design needs both allocations to coexist. Two contexts with their own
heaps will not fit. The clean architecture is **HIP allocates, Vulkan imports**:
HIP exports an NT handle (`hipMemCreate` with `hipMemHandleTypeWin32`, then
`hipMemExportToShareableHandle`), Vulkan imports it with
`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` + `VkImportMemoryWin32HandleInfoKHR`.
This is unverified on this driver/runtime pair and is a 1-hour gate in its own right.
If it fails, only a **full** HIP port is viable at 500K; a weight-path-only hybrid is a
short-context toy (4K KV is ~0.4 GB, so 7.9 + 0.4 fits).

**Risk.** Unofficial target; TheRock is a Python wheel, not a signed SDK; driver
updates can break enumeration (7.1.1/7.2 already did); the gfx1031 device wheel may lag
the gfx1100/1200 wheels; Windows HIP interop is less exercised than Linux; and the
measured same-format decode is behind Vulkan. This is a medium risk with a real upside
*only if* the STREAM gate shows a >20% gap over Vulkan.

### 4.2 OpenCL

**Local state [M].** `C:\Windows\System32\OpenCL.dll` exists (245,912 bytes), and the
driver package has staged a full AMD OpenCL runtime in
`C:\Windows\System32\DriverStore\FileRepository\amdocl.inf_amd64_693206a191dfb649\`:
`amdocl64.dll` 14,175,896 bytes (FileVersion 10.0.3652.0), `AMD_OpenCL64.dll`,
`amd_comgr_2.dll`, `amdhip64_6.dll`, and `clinfo.exe`. **But**
`HKLM\SOFTWARE\Khronos\OpenCL\Vendors` does not exist and neither does the WOW6432Node
key, so the ICD loader has no vendor and `clpeak`/`clinfo` will see no GPU. This is a
packaging/install gap, not a hardware gap. Registering the DLL is a 2-minute admin fix
(G2a).

**What the API can do.** Navi 22 reports OpenCL 2.0 [L TechPowerUp]. That means:
- `cl_khr_integer_dot_product` is an OpenCL 3.0 extension and is not guaranteed on this
  2.0 driver; if it is absent, there is no `v_dot8` path for a 2-bit format;
- subgroup support depends on `cl_khr_subgroups`; check `clinfo` before relying on it;
  there is no cooperative matrix;
- the compiler is AMD's OpenCL compiler, which lowers through LLVM AMDGPU like HIP but
  is a different front end and codegen path;
- `cl_khr_external_memory_win32` / `cl_khr_external_semaphore_win32` are OpenCL 3.0
  extensions and are very unlikely to be exposed by a 2.0 driver. The fallback is
  `cl_khr_d3d11_sharing`, i.e. Vulkan -> D3D11 shared buffer -> OpenCL, with two handle
  translations and copy/alias hazards.

**Measured bandwidth.** I found no public clpeak/OpenCL global-bandwidth number for
Navi 22. The OpenBenchmarking clpeak page for the RX 6700 XT ranks it in the 9th
percentile overall, which is a compute aggregate, not a bandwidth number [L]. The
expectation for a well-shaped float4 stream is 70-90% of 320 = **224-288 GB/s** [A],
but that is an inference, not a measurement. This is exactly what G2a settles in 15
minutes.

**Port effort.** Similar scope to HIP (the hot kernels are the same math), but:
- OpenCL C is close to GLSL, so the shader translation is mechanical;
- there is no `hipcc`-style host/device split to manage;
- but there is no dot8, no wave64 control as clean as HIP's, and the host API is more
  verbose for our 2,104 dispatches/token;
- interop is worse (see above), so a hybrid design would have to stage x/y through host
  memory. x is 9 KB per stage; even at one stage per projection that is ~6 MB/token,
  0.1-0.5 ms at 12.6 GB/s, and the per-kernel sync could add another 0.1-0.3 ms. At
  40 ms/token that is tolerable; at 121 ms it is noise.
**Verdict:** cheap to test, likely HIP-like, strictly worse tooling than HIP for a new
port. Rank 2 only because the test is 15 minutes.

### 4.3 DirectML / DirectX 12 compute

**DirectML is not a kernel runtime.** It is an operator library (GEMM, conv, pooling)
that dispatches through D3D12. It cannot run our IQ2_XXS GEMV, our paged KV gather, or
our attention kernels. The only way to use it is to export the whole model to ONNX and
run it through ONNX Runtime's DML EP, which throws away the KV codec, the IQ2 format and
the 500K schedule.

**The mechanism evidence is fatal.** A measured ORT-DML study on a 360M model found:
- fp16 decode **46.8 tok/s**, int4 decode **8.8 tok/s**;
- `MatMulNBits` is on the GPU (compute engines 87-90% busy) but DirectML implements it
  **non-fused**: dequantise to fp16, then a full GEMM. So int4 moves *more* bandwidth
  than fp16.
- ORT GenAI's DML path cannot reuse a KV cache, so from the second turn the CPU wins at
  every reachable length [L xllama technical report].
For a 26B MoE at 500K, both properties are disqualifying: we need a fused 2-bit GEMV
and a persistent KV cache. No amount of driver tuning fixes a non-fused operator.

**Measured 26B-class MoE on 10-12 GB, for context (none of it DML):**
- gpt-oss-20b MXFP4 on RX 6700 XT: 19-23 tok/s, partially offloaded [L TechReviewer].
- Gemma 4 26B A4B MXFP4 on RX 6700 XT: 22 tok/s with CPU expert offload [L ToshLLM].
- Our engine: 8.27 tok/s at 500K, 21.0 at 128K [M].
There is no published DirectML 26B MoE number on a 10 GB card. The absence is itself
evidence: the stack that people actually use for MoE on RDNA2 is llama.cpp
Vulkan/ROCm, not DML.

**D3D12 compute directly** is a different question. It is a real compute API: DX12
Ultimate, SM 6.5+, wave intrinsics, 64 KB groupshared, GPU timestamps, and a compiler
(DXIL -> AMD's driver compiler) that is not the SPIR-V path. A port would rewrite
`rust-engine/src/gpu.rs` (30 KB) plus the hot shaders in HLSL, 6-10 weeks. The only
reason to do it is if G0/G1/G2 all fail and we suspect the Vulkan compiler. There is no
measured evidence it wins on RDNA2, and the DML data above says the Microsoft stack's
quantized operator path is worse, not better. Rank 3, behind two cheaper tests.

### 4.4 IREE / TVM / MLIR / Triton (AMD backend)

**IREE.** The Vulkan backend supports AMD RDNA+ on Windows; the ROCm backend needs HIP;
the docs list `rdna2` / `gfx1030` targets and rate AMD desktop GPUs "Good" [L IREE].
There is no measured gfx1030 number for a 26B MoE. IREE is a compiler + runtime: to use
it we would re-author `inkling2_loop` in StableHLO, lose the hand-written IQ2_XXS
decode, the paged KV and the router, and then hope the compiler's schedule beats ours.
That is a 3+ month project with a negative prior. Its legitimate use is G4: compile a
1 GiB stream to `vulkan-spirv` and `rocm` and see whether its codegen reaches 200 GB/s.
If it cannot beat a 50-line kernel, it will not beat our engine.

**Triton.** `triton-windows` supports RDNA2 through 3.8. Triton 3.9.0 (2026-10-27)
**removed RDNA1/RDNA2**: "the AMD backend no longer supports gfx10 targets (gfx101x,
gfx103x). Use Triton 3.8 for those GPUs." The reason given is that gfx10 was "only
partially wired up, never in CI, no matrix-core (WMMA) support" [L Triton 3.9 release
notes; confirmed by sdnext issue #5232]. RDNA2 has no WMMA, so Triton's tile-matmul
path is VALU; our GEMV is not a tile matmul anyway. And Triton is a Python/JIT stack;
calling it from a Rust engine means a Python bridge or a separate process. Dead end for
hot kernels; keep 3.8 only as a 2-hour microbench if G1/G2 fail.

**TVM / MLIR.** TVM has Vulkan/OpenCL/ROCm targets and a Windows host, but no gfx1030
numbers and no path to our custom ops. MLIR is the compiler infrastructure under IREE;
same verdict. Skip.

### 4.5 ZLUDA

**Status in 2026.** v6 released 2026-06-29; v7-preview.21 on 2026-11-11. The project
reports "complete llama.cpp support" and performance "nearly identical to the native
ROCm backend" (the author's own comparison, not an independent benchmark). v6 added
better Windows loader behaviour and automatic performance-library loading. Commercial
funding ended in June 2026; it is back to a weekend project [L ZLUDA blog / Phoronix /
OpenModelsHQ].

**Measured overhead.** The only controlled same-GPU measurement I found is an SGEMM
A/B on an RX 9060 XT (gfx1200, RDNA4): direct HIP vs PyTorch CUDA -> ZLUDA -> rocBLAS,
paired median overhead +1.79% at 1024², +0.45% at 2048², +2.20% at 4096² [L
CUDA-for-AMD-Windows BENCHMARKS.md]. That is RDNA4, not RDNA2, and it is GEMM, not our
GEMV. No gfx1030/1031 ZLUDA decode number exists.

**Why it loses for us.** ZLUDA runs CUDA binaries. We have no CUDA path, so we would
write CUDA kernels, ship a CUDA driver API path, and rely on a translation layer. At
best that matches HIP; the measured same-format hierarchy says HIP is behind Vulkan at
decode by 9-20%. Add the legal ambiguity around CUDA EULA translation and the unfunded
maintenance risk, and the expected value is negative. Reject.

### 4.6 llama.cpp backends on this card

The cleanest external evidence is llama.cpp's own cross-backend scoreboards, because
the same commit, model and flags are run on both backends. On an RX 6800 (gfx1030,
512 GB/s, Linux):

| model | quant | backend | pp512 | tg128 | implied dense weight rate | label |
|---|---|---|---:|---:|---:|---|
| Llama-7B | Q4_0 (3.82 GB) | Vulkan | 1594 | **106.5** | **407 GB/s** | [L] |
| Llama-7B | Q4_0 | HIP | 1739 | **93.6** | **358 GB/s** | [L] |
| gpt-oss-20b | MXFP4 (3.6B active) | Vulkan | 1883 | **145.9** | >= 277 GB/s | [L/A] |
| gpt-oss-20b | MXFP4 | HIP | 2022 | **121.2** | >= 230 GB/s | [L/A] |
| Qwen3.8-27B | UD-IQ4_XS (14.35 GB) | Vulkan | 356 | **28.4** | **407 GB/s** | [L/A] |
| Qwen3.8-27B | UD-IQ4_XS | HIP | 395 | **26.1** | **374 GB/s** | [L/A] |

Read the first and fifth rows together: **Vulkan on gfx1030 reaches 407 GB/s on a dense
4-bit model, 79.5% of the card's 512 GB/s peak.** That is the number our 141.7 should be
compared to, not the 320 GB/s nameplate. Bandwidth-scaled to our card: **254 GB/s**
[A]. The HIP rows are 358 and 374 GB/s, 70-73% of peak, scaled to **224-234 GB/s** [A].

The same-format decode comparison is unambiguous: **Vulkan wins decode in all three
pairs, HIP wins prefill in all three.** The gains are +13.8% (7B), +20.4% (gpt-oss),
+8.8% (Qwen) for Vulkan decode; +9.1%, +7.4%, +11.0% for HIP prefill. A runtime switch
trades decode for prefill. For a 500K decode target, that is the wrong trade.

Two footnotes on the arithmetic. Llama-7B Q4_0 and Qwen3.8-27B UD-IQ4_XS are dense, so
every weight byte is read per token; Qwen3.8-27B's config has no expert keys (64 layers,
hidden 5120, intermediate 17408, hybrid linear/full attention). gpt-oss-20b is MoE (32
experts, 4 active), so its 277/230 GB/s are lower bounds from the 3.6B active fraction,
not whole-file reads.

Our engine versus llama.cpp Vulkan on this exact box and model (Inkling 2 Mini 26B,
IQ2_XXS, 8.49 GB):

| context | llama.cpp Vulkan [M] | our engine [M] | note |
|---|---:|---:|---|
| 4K, q8 KV | **37.6 tok/s** | ~25 tok/s (39 ms m=1 floor) | llama.cpp is 50% faster at short context |
| 32K, q8 KV | 19.8 | not measured in the same arm | - |
| 64K, q4 KV | 20.8 | not measured in the same arm | - |
| 128K, q4 KV | 19.8 (n-cpu-moe 6) | **21.0** | we are 6% ahead |
| 500K, q4 KV | not completed (failed at 88K/500K) | **8.27** | we are the only one that completes |

The 4K gap is our own kernel/format, not the backend: the same Vulkan runtime does 37.6
on llama.cpp. At 128K we are 6% ahead, and at 500K we are the only stack that completes.
A HIP port would have to beat 21.0 at 128K and 8.27 at 500K, not 37.6 at 4K, to be worth
it. The measured HIP decode penalty says it probably will not.

### 4.7 The exotic list

**WebGPU / wgpu.** wgpu on Windows is a thin layer over Vulkan or D3D12. It adds
validation, a binding model, and limits: default `maxStorageBufferBindingSize` is
128 MiB and default `maxBufferSize` is 256 MiB; adapter maxima are typically 1-2 GiB,
not 4 GiB [A].
Our pattern probe already hit the 4 GB storage-buffer limit on this device and had to
use a 3.92 GB bank plus explicit ranges [M ffn-r4 23.2]. A 3.92 GB binding is at the
edge of what WebGPU will grant, and the dispatch overhead is higher than raw Vulkan on
a token with 2,104 barriers. No measured bandwidth number exists; the backend is the
same hardware path. Reject.

**vkBasalt.** A Vulkan post-processing layer (CAS sharpening, HDR, FXAA). It does not
touch compute dispatches and can only add cost. Reject.

**Queue priorities.** `VK_KHR_global_priority` (or the older `VK_EXT_global_priority`)
lets a queue request `VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR` / `_EXT`. On a box running
Parsec and a desktop compositor, this can reduce preemption and improve p99 latency. It does not
raise mean bandwidth. Test: create the compute queue at high priority, run the 4K
decode, compare p50/p99. Pass: p99 -20%. 30 minutes, low risk. This is worth doing
regardless of the runtime decision.

**Async compute.** RDNA2 has async compute queues, but our token is a dependency chain.
The one real overlap is the PCIe expert prefetch: 49 MB/token at 12.6 GB/s = 3.9 ms,
with measured prefetch coverage of misses only 24-30%, so 0.3-0.6 ms realistic [M
expert-prefetch / memory-wall row 8]. A second queue plus timeline semaphores can hide
that; it is a scheduling change, not a runtime switch. Already on the list.

**Subgroup size 64.** `VK_EXT_subgroup_size_control` exposes `minSubgroupSize`,
`maxSubgroupSize` and `requiredSubgroupSize`. RDNA2 normally runs wave32; a 64-wide
wave with 16 B/lane issues 1 KB per instruction instead of 512 B, which can improve DRAM
efficiency for a pure stream. Whether the AMD Windows Vulkan driver allows 64 for
compute is device-specific; test it in 30 minutes (G8a). Pass: +10% GB/s. This is the
cheapest Vulkan-side lever and does not require leaving the runtime.

**Non-temporal loads.** HIP exposes `ld.global.nc` and `ld.global.cs`; Vulkan/GLSL has
no portable cache-policy operand. On a 3.9 GB stream through an 80 MB Infinity Cache,
evict-first loads can matter. If G1a beats G0a by >20% on the same 1 GiB read, suspect
cache policy before suspecting the compiler, and port only the read kernel.

---

## 5. The arithmetic that decides the month

| path | bytes/token | rate | weight-path time | delta vs today |
|---|---:|---:|---:|---:|
| today, IQ2_XXS | 2.811 GB | 141.7 GB/s | **19.8 ms** | - |
| perfect IQ2_XXS (ISA cap) | 2.811 GB | 176-187 GB/s | 15.0-16.0 ms | **-3.8 to -4.8 ms** |
| int4-dot at 2.0-2.1 bpw | 2.811 GB | 255 GB/s (DRAM-bound) | **11.0 ms** | **-8.8 ms** |

The ISA cap is not a tuning gap: `iq2xxs_gemv_shape.comp` costs 2,048 lane-ops per 68 B
block = 30.1 lane-ops/byte = **0.94 wave-instructions/byte**, and the card issues
166-176 G wave-instr/s, so the ALU ceiling is 176-187 GB/s [M/A memory-wall]. The
measured hot rate of the same kernel is 174-187 GB/s, i.e. it is at 100% of its
instruction budget in a fast session. The token-path arithmetic in this session uses
141.7 (the GEMV series is 137-139), so the -3.8 to -4.8 ms is the gap from 141.7 to the
ISA cap, not a promised token result; the cap itself is [A] from the op count. No
runtime switch changes that
arithmetic. A 2-bit int4-dot format costs ~0.03 wave-instr/byte, 30x less, and becomes
DRAM-bound at ~255 GB/s [A memory-wall row 9].

At 25 tok/s (40 ms/token), -8.8 ms is **+28% tok/s**. At 8.27 tok/s (121 ms/token),
-8.8 ms is **+7.8%**. The shorter the context, the more the format win is worth. This is
why the runtime track is capped at the 3.8-4.8 ms to the ISA cap and the format track is
the real prize.

The runtime question is still worth an hour because it separates three terms that are
currently conflated. If a 1 GiB Vulkan stream does 250 GB/s, the 141.7 is a kernel-shape
artifact and the GEMV has 4-5 ms of headroom to its own ISA cap. If the stream does 250
and the GEMV still does 141.7, decode is the term and the only fix is a cheaper format.
If the stream also caps at 141.7, the session/card is the term. G0 decides which of the
three worlds we are in.

---

## 6. Decision tree

```
G0a/G0b: 1 GiB Vulkan stream
  >= 200 GB/s  -> 141.7 was shape/instrumentation. Fix the Vulkan stream kernel
                  (1 GiB, one dispatch, no per-rep barrier), then do int4-dot.
                  STOP the runtime track.
  160-200      -> marginal. Run G1a. If HIP >= G0 + 15%, port the read kernel only;
                  otherwise fix Vulkan and go to int4-dot.
  <= 160       -> run G1a and G2a.
                  If HIP or OpenCL >= 200 -> port that runtime's weight path.
                  If all <= 160 -> check GPU clocks, power limit, desktop/Parsec load,
                  and whether the card is running at 16 Gbps before any port.
G1a >= 200 and G0 <= 160 -> HIP weight path (4-6 wk); keep Vulkan KV; gate G2b
                            (external memory) before committing.
G1b >= 41.4 tok/s        -> whole-stack HIP is worth a 2-week spike; otherwise close.
G2a >= 200 and HIP fails -> OpenCL fallback; G2b decides whether a hybrid is possible.
G3/G4/G5                 -> only if G0/G1/G2 all fail and clocks are healthy.
```

---

## 7. What would change the answer

- **A Vulkan 1 GiB stream at >= 250 GB/s** would kill the entire runtime track. It would
  mean the 141.7 was the 180 MB / per-dispatch-barrier probe, and the fix is in our
  kernel, not in the API.
- **A HIP 1 GiB stream at >= 250 GB/s with Vulkan <= 160** would make HIP the only
  credible path and justify a 4-6 week weight-path port. The same-format decode deficit
  would then be a compiler artifact worth attacking with `ld.global.cs`, wave64 and
  dot8, not a reason to stop.
- **A HIP-Vulkan external-memory import at >= 200 GB/s** would make the hybrid
  architecture viable at 500K (one allocation, two APIs) and remove the biggest risk in
  the HIP row. If it fails, a full HIP port is the only 500K-viable version.
- **A measured int4-dot kernel at >= 250 GB/s cold** would make the runtime question
  moot: the weight path becomes DRAM-bound, and the remaining term is KV bytes.
- **A measured HIP decode at 128K on this exact model** (not llama.cpp, our engine)
  above 21.0 tok/s would be the first external result that beats our engine at long
  context. Nothing in the literature does today.

---

## 8. Sources

Local (measured):
- `docs/environment.md` - driver 26.11.2 / 32.0.21045.29003, Vulkan 1.4.315, model 8,486,237,632 B.
- `docs/ffn-r4.md` 21-23 - 141.7 GB/s pattern test, 137.0 shipped, 139.3 decode-free, 3.92 GB bank, 4 GB binding limit.
- `docs/weight-path.md` 4 - 174-187 GB/s hot weight path, 255-267 GB/s KV.
- `docs/memory-wall.md` - 0.94 wave-instr/byte, 176-187 GB/s ISA cap, int4-dot row 9.
- `results/summary.md` - 4K/32K/64K/128K llama.cpp Vulkan numbers, 37.6 tok/s 4K q8.
- `docs/autonomous-log.md` - 21.0 tok/s @128K, 8.27 @500K, 2,104 barriers, 49 MB/token expert gather.
- Local inventory - `amdocl64.dll` 10.0.3652.0 in DriverStore; no `HKLM\SOFTWARE\Khronos\OpenCL\Vendors`; `amdhip64_6.dll` in System32.

External:
- AMD, Radeon RX 6700 specifications (36 CU, 10 GB, 160-bit, 320 GB/s, 80 MB Infinity Cache): https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6700.html
- AMD, HIP SDK Windows system requirements (RX 6700 = gfx1031, HIP SDK ❌): https://rocm.docs.amd.com/projects/install-on-windows/en/develop/reference/system-requirements.html
- ROCm/HIP issue #3899, HIP SDK 7.1.1 fails to detect gfx1030 on Windows: https://github.com/ROCm/HIP/issues/3899
- TheRock issue #7480, RX 6000 Windows support / native runtime proven: https://github.com/ROCm/TheRock/issues/7480
- TheRock RELEASES.md, `device-gfx1030` / `device-gfx1031`, install extras and wheel sizes: https://github.com/ROCm/TheRock/blob/main/RELEASES.md
- PrismML Bonsai-demo, RX 6800 XT Windows HIP benchmark (44.94 tok/s, 6.70 GiB): https://github.com/PrismML-Eng/Bonsai-demo/blob/main/community-benchmarks/bonsai2/rocm-hip-rx6800xt-windows.md
- llama.cpp Vulkan scoreboard #10879 (RX 6800 Vulkan vs HIP, gpt-oss-20b, Qwen3.8-27B): https://github.com/ggml-org/llama.cpp/discussions/10879
- llama.cpp ROCm scoreboard #15021 (RX 6800 HIP numbers, RX 6700 XT 7B Q4_0): https://github.com/ggml-org/llama.cpp/discussions/15021
- stew675/llama-cpp-rdna-boosts issue #214 (RX 6700 XT gfx1031 as gfx1030, 35B-A3B at 128K, 21.4 tok/s): https://github.com/stew675/llama-cpp-rdna-boosts/issues/214
- llamaperf RX 6800 XT Inkling 2 Mini 26B Q3_K_XL (52.17 tok/s short, 36 t/s at 98K): https://llamaperf.com/
- clpeak 3.1.0 (Vulkan/OpenCL/ROCm/WebGPU/ONNX backends, ROCm working set past Infinity Cache): https://github.com/krishnarraj/clpeak/releases
- Triton 3.9.0 release notes, RDNA1/RDNA2 removed: https://github.com/triton-lang/triton/releases/tag/v3.9.0
- triton-windows README (RDNA2 via 3.8): https://github.com/triton-lang/triton-windows
- sdnext issue #5232, triton-rocm 3.9 incompatible with gfx1030: https://github.com/vladmandic/sdnext/issues/5232
- IREE GPU Vulkan / ROCm deployment docs (RDNA2 target, AMD "Good"): https://iree.dev/guides/deployment-configurations/gpu-vulkan
- ZLUDA Q1/Q2 2026 update: https://vosen.github.io/ZLUDA/blog/zluda-update-q1q2-2026
- ZLUDA v6 release: https://github.com/vosen/ZLUDA/releases/tag/v6
- OpenModelsHQ ZLUDA status summary: https://openmodelshq.com/compute/zluda-and-translation-layers
- CUDA-for-AMD-Windows SGEMM paired overhead on gfx1200: https://github.com/Speedstu/CUDA-for-AMD-Windows/blob/main/docs/BENCHMARKS.md
- xllama technical report, DirectML int4 non-fused / no KV reuse: https://github.com/gianlucamazza/xllama/blob/v1.7.0.0/docs/technical-report.md
- Khronos, VK_KHR_external_memory_win32: https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_external_memory_win32.html
- GPUOpen VMA, VK_KHR_external_memory_win32 support: https://gpuopen-librariesandsdks.github.io/VulkanMemoryAllocator/html/vk_khr_external_memory_win32.html

## G0a answered without clpeak: our own Vulkan ladder reads 317 GB/s

The G0a gate was "Vulkan >= 200 GB/s on a working set > 80 MB". Measured with the
project's own instrument (`ffn-r4-bench --ladder`, 1 GiB and 180 MB contiguous,
16 B/lane, 1000 dispatches, per-dispatch timestamps): **316.9 GB/s on 1 GiB,
315.4 on 180 MB, 298.8 at 4 B/lane** [M, `results/raw/ffn-r4/ladder.log`,
`ladder180.log`]. Session controls: 263-265 GB/s sustained flush, 181/277 stream.

That is 98-99% of the 320 GB/s peak, so **the Vulkan runtime is not the limit**
and the gfx1030 comparables (407 Vulkan / 324 HIP -> ~255 / ~202 scaled) do not
imply headroom we lack; if anything our ladder is above the scaled Vulkan number.
The 141.7 that motivated G2a was the GEMV's 68 B-per-lane access pattern, not the
runtime (see `docs/ffn-r4.md` 25).

Consequence: **G2a (register the staged OpenCL ICD) is deprioritised** -- it
answers "is Vulkan slow", which is now answered no. It stays the next independent
runtime check only if a coalesced GEMV still fails to reach 250 under Vulkan.

## G2a result: OpenCL loads without the ICD, and has no integer-dot extension

**No registry work was needed.** The AMD OpenCL runtime can be loaded directly --
`amdocl64.dll` (10.0.3652.0, DriverStore) by full path, then `clGetPlatformIDs`
-- so the staged-ICD registration in G2a is unnecessary for a probe. Measured:

| property | value |
|---|---|
| platform / device | 1 / **gfx1031** |
| version | **OpenCL 2.0 AMD-APP (3652.0)**, OpenCL C 2.0 |
| global memory | 10.0 GB |
| max allocation | **8,690 MB** |
| `cl_khr_integer_dot_product` | **absent** |
| present and relevant | `cl_khr_fp16`, `cl_khr_subgroups`, `cl_khr_byte_addressable_store`, `cl_khr_gl_sharing`, `cl_khr_d3d11_sharing` |

The full extension list was scanned for `dot`/`int8`: nothing. So the OpenCL 2.0
driver on this box does **not** expose the packed integer dot
(`v_dot8_i32_i4` / `v_dot4_i32_i8` through `cl_khr_integer_dot_product`), which
was the only reason to consider the port.

The OpenCL *bandwidth* number was not taken: the card was held by another
agent's 500K prefill (`gpu.lock` owner `v40c`) for the whole window. It no longer
gates anything -- see `docs/ffn-r4.md` 30 -- and can be taken in any idle window
with the P/Invoke probe (copy-buffer, 0.5 and 2 GiB).

**G2a verdict: closed for the dot purpose.** HIP (G1a) remains the only untested
runtime that certainly has the instruction, and it costs a 45-minute install to
answer a question that the Vulkan ladder already bounded (315 GB/s decode-free vs
139 with the IQ2 decode -- the decode, not the runtime, is the term).
