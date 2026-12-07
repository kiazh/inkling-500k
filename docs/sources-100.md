# 100 sources, and the backend/language verdict

Two files, **96 unique URLs** (4 appear in both, the gfx1031 anchors):

- **`docs/sources-1-50.md`** — MoE offload/residency, QSA/selective attention, KV compression and
  paging, speculative decoding for MoE, llama.cpp internals. Ends with a **Top 10 to port**, each with
  a stop/go gate.
- **`docs/sources-51-100.md`** — backend comparisons, Windows-specific evidence, language/runtime
  choices, RDNA2 kernel facts, comparable projects' stack choices. Ends with a 15-row
  backend→measured number→source table and a 17-step "what to test next" list.

Every URL was fetched and returned HTTP 200 on 2026-12-07. Vendor and self-reported numbers are
marked `[L]`; our own measurements are `[M]`.

## The ten numbers that decide what we build

| # | Measurement | Value | Source | Why it matters |
|---|---|---|---:|---|
| 1 | QSA dense-mask → gather, 256K decode | 6 → **25 tok/s (4×)** | Bantam (sources 1-50 #13) | The single biggest lever; without it 250K stays ~25 |
| 2 | Bantam 256K / 512K decode | 24.6 / 16.2 | Bantam #36 | The fair reference on a 336 GB/s card |
| 3 | Expert hit rate at 2 GB cache | 87% | Bantam #36 | Misses, not bytes, hold Bantam back |
| 4 | `-nkvo` with recurrent state on GPU, 64K | 5.8 → **18.4** | Bantam #36 | KV in host is viable if the state stays on GPU |
| 5 | gfx1031 prefill 8192: Vulkan vs ROCm | 354.4 vs **653.9** | TheRock #26702 | ROCm doubles prefill on our exact chip |
| 6 | gfx1031 full cycle at 8K prompt | 35.6 s vs **27.3 s** | TheRock #26702 | **ROCm wins the metric that matters at long context** |
| 7 | 6700 XT decode: Vulkan vs ROCm (Linux) | **84.21** vs 70.30 | llama.cpp benchmark #1 | Vulkan wins a pure decode loop |
| 8 | 6700 XT Windows decode (LM Studio) | 40.77 vs **48.13** | #1 (self-reported) | On Windows the ordering may flip again |
| 9 | Windows ReBAR/Vulkan host-visible spill | decode **−11%** | #1 | One env var fixes it: `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` |
| 10 | RDNA2 dot instructions | `v_dot2_f32_f16`, `v_dot4_i32_i8`, `v_dot8`; **no WMMA** | #1 | The ISA has int8 dot; SPIR-V/glslc cannot emit the 4-bit form |

## What we take, in order

1. **QSA gather** (#1 above). Gate: 128K decode ≥1.4×, output identical.
2. **Expert residency**: `--moe-cache-mib`, pinned host experts, router prefetch. Gate: hit ≥90%,
   decode ≥1.3×.
3. **`-nkvo` with recurrent/indexer state on GPU** for 250K. Gate: 250K fits, warm TTFT ≤2 s.
4. **q8_0 KV**, not 4/3-bit. Gate: ppl ≤+0.1%, 128K NIAH ≥90%.
5. **MTP at 1–2 drafts only**. Gate: ≥2.5 tokens/pass, ≥1.3× e2e; Bantam measured 3+ drafts 20–30%
   *slower* on MoE.
6. **`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`** on any Vulkan run — free 11%.

## The verdict: runtime and language

**Runtime.** The right metric for 250K is the **full cycle** (prefill + decode), not decode alone,
because prefill dominates at that context. On gfx1031 ROCm wins that by **30%** (27.3 s vs 35.6 s at
an 8K prompt), and it wins prefill 84%. Vulkan wins a pure decode loop by 15–20% on Linux; on Windows
one 6700 XT report puts ROCm ahead on decode too. HIP also has `v_dot8_i32_i4`, which Vulkan/SPIR-V
cannot express.

**So: HIP/ROCm (TheRock build) is the primary runtime for the Qwen path; Vulkan is the fallback.**
The catch is support: gfx1031 is unofficial, and the install is experimental. That is why Stage 0
runs Vulkan first (it is already built here and works), and the HIP switch happens only if the
full-cycle measurement agrees with the reference — gate: **net ≥1.15× at 128K including the
override**, decode allowed to lose 15%.

**Language.** It is not the lever, and the sources say so: the same llama.cpp C++ code path is 20–40%
different between backends on the same card. The measured differences are backend, kernel and patch
differences, not C++ vs Rust vs Zig.

Concretely:

| layer | choice | why |
|---|---|---|
| model serving | **C++ (llama.cpp)** | the patches we need (QSA gather, moe-cache, `-ot`, `-nkvo`) live there; both backends supported |
| runtime | **ROCm/HIP first, Vulkan fallback** | full-cycle 30% on gfx1031; `v_dot8` only in HIP |
| custom kernels (our engine) | **Rust + Vulkan** | proven here: 315 GB/s decode-free, 139–196 IQ2, 255 KV `[M]`; no CUDA on AMD |
| anything NVIDIA-only | **C++/CUDA** | not applicable to this box |

**What would change the verdict:** if TheRock fails to install on gfx1031, or if the Windows
full-cycle measurement contradicts the Linux one, Vulkan stays primary and the plan loses the 30%.
That is why Stage 0 measures both before Stage 1 commits to a backend.
