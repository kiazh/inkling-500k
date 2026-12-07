# Plan: Qwen4-35B-A3B at 40–50 tok/s at 250K (500K if RAM allows)

Status: v1, backend section pending `docs/sources-51-100.md`. Every number is `[M]` measured here,
`[L]` measured by a source, or `[A]` arithmetic. Nothing is a claim until it prints.

## Target and constraint

- RX 6700, 10 GB VRAM, **320 GB/s**; **16 GB RAM** — RAM, not VRAM, is the 500K wall.
- Qwen4-35B-A3B: **3B active**, QSA selective attention (~2K keys/query).
- Reference: **Bantam** on a GTX 1660 SUPER (336 GB/s, 6 GB VRAM, **32 GB RAM**): 16K **40**, 128K
  **31.2**, 256K **24.6**, 512K **16.2** tok/s `[L]`.
- So 250K at 40–50 means **1.6–2× over Bantam on a card with 4 GB more VRAM but 16 GB less RAM.**

## Why 40–50 is plausible at 250K (and not at 500K)

At 250K with QSA gather, the per-token traffic is roughly:

| term | GB/token |
|---|---:|
| experts (3B active × 2.1 bpw) | 0.8 |
| KV read (2K selected keys × 48 layers) | 0.1–0.3 |
| dense / attention / head | 0.5 |
| **total** | **~1.4–1.6** |

At 200 GB/s that is **7–8 ms = 125–140 tok/s** `[A]`. The ceiling is far above 50. What holds
Bantam at 24.6 is **expert misses over PCIe** — a 6 GB card can only cache 2 GB of experts. We have
10 GB of VRAM and 16 GB of RAM: same patches, more room. **That is the bet.**

At 500K the KV and the expert working set together exceed 16 GB of RAM in Bantam's own configuration
(their 512K row needs 32 GB). 500K is therefore **not** a Stage target; it is a "if the numbers
surprise us" stretch.

## Stages, each with a stop/go gate

### Stage 0 — baseline (weights downloading)
`llama.cpp Vulkan` (already built: `build/llama-b12810/build-vulkan/bin`), `UD-IQ2_XXS`,
`-ngl 99 -fa on -ctk q8_0 -ctv q8_0`, at 16K / 128K / 256K.
**Gate:** numbers for all three + the 10Q QA. Expected 25–31 at 128K `[A]`. If ≤15, the backend is the
problem → go HIP before anything else.

### Stage 1 — QSA gather (source 13, 14) — the 4× lever
Gather only the selected K/V rows plus a compact per-cell mask, in both decode and prefill.
**Gate:** 128K decode **≥1.4×** the dense-mask arm, output md5-identical at 128K, prefill ≥1.5× at 94K
and ≥2.5× at 189K. Without this, stop — 250K stays at ~25.

### Stage 2 — expert residency (source 6, 8, 43)
`--moe-cache-mib` sized from measured VRAM headroom, pinned host experts (`-ot …=CUDA_Host`, HIP
only), router look-ahead prefetch.
**Gate:** hit **≥90%** at 128K, decode **≥1.3×** the static `-ncmoe` arm. Then the CPU-share arm
(source 3): ≥10% over upload on the i7-8700, else share 0.

### Stage 3 — placement sweep (source 10, 36, 42)
Full `-ot` / `--n-cpu-moe` sweep including all-CPU experts; record the curve.
**Gate:** best point **≥30 tok/s at 100K** with ≥1 GB VRAM headroom.

### Stage 4 — KV and prefix cache (source 23, 24, 25)
q8_0 K+V, `-nkvo` with recurrent/indexer state kept on GPU (Bantam patch 05), radix prefix cache.
**Gate:** 250K fits with ≥1 GB free VRAM; warm TTFT ≤2 s at 100K; 128K NIAH ≥90%.

### Stage 5 — MTP at 1–2 drafts only (source 33, 36, 39)
**Gate:** acceptance **≥2.5 tokens/pass** and e2e **≥1.3×** over no-draft. Bantam measured 3+ drafts
20–30% *slower*; do not repeat that.

### Stage 6 — compose at 250K
Window-gated, same-window control, 10Q QA.
**Gate: 40–50 tok/s at 250K with QA ≥ Stage-0.** Report the number or the failing term.

## What we deliberately do not do

- **4-bit / 3-bit KV** (source 30): capacity gain eaten by kernel cost; we measured the same thing
  independently (V40 wins bytes but not speed; the output is a near-cancellation).
- **Medusa / EAGLE trained drafters** (source 34, 35): training cost + VRAM, and the MoE negative
  results (36, 37, 40).
- **Rebuild the engine.** llama.cpp is the vehicle; the Inkling engine stays the 500K artifact.
- **Chase 50 at 500K on 16 GB.** The RAM, not the GPU, is the wall.

## Backend — decided by the 96-source audit (`docs/sources-100.md`)

| runtime | gfx1031 / Windows | evidence |
|---|---|---|
| **ROCm/HIP (TheRock)** | unofficial, experimental | **prefill 654 vs Vulkan 354** at 8K; **full cycle 27.3 s vs 35.6 s (+30%)**; `v_dot8_i32_i4` exists; one Windows 6700 XT report puts ROCm ahead on decode too (48.13 vs 40.77, self-reported) |
| **Vulkan** | proven; already built here | wins a **pure decode loop** 84.2 vs 70.3 (Linux, 6700 XT); our engine 315 GB/s decode-free, 139–196 IQ2, 255 KV `[M]`; `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` recovers an 11% ReBAR spill |
| OpenCL | no `cl_khr_integer_dot_product` | 4-bit GEMV is a wash at 2.1× bytes `[M]` |
| CUDA | not available (AMD) | — |

**Decision: HIP/ROCm primary for the Qwen path, Vulkan fallback — but Stage 0 runs Vulkan first**
(it is built and working), and the HIP switch is gated on a net **≥1.15× full-cycle at 128K**,
decode allowed to lose 15%. Language is not the lever: the same llama.cpp C++ is 20–40% different
between backends on the same card; the differences are backend and patches.

## First three commands

```
# weights (already downloading, curl -C -)
curl -L -C - -o models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf

# baseline
build/llama-b12810/build-vulkan/bin/llama-server.exe \
  -m models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 262144

# measure
python scripts/bench_llama.py --url http://127.0.0.1:8080 --ctx 16384,131072,262144
```

## Qwen4 metadata (read from the GGUF header, shard 1)

`qwen4exp.block_count = 41`; **`full_attention_interval = 4`** -> only ~10 layers carry KV (the other
31 are recurrent GDN with a fixed state); `head_count_kv = 2`, `key_length = value_length = 256`;
`attention.indexer.top_k = 2048`; `compress_ratios = 4` on the full-attention layers;
`expert_count = 256`, `expert_used_count = 8`; `context_length = 1,048,576`.

Consequences [A from the header]:

| term | 250K | 500K |
|---|---:|---:|
| experts (IQ2) | ~10.0 GB | ~10.0 GB |
| KV (10 layers x 2 heads x 512 dims, q8) | **2.56 GB** | 5.12 GB |
| indexer cache (4x compressed) | 0.32 GB | 0.64 GB |
| dense / attention / head | ~1.5 GB | ~1.5 GB |
| **total** | **~14.4 GB** | **~17.3 GB** |

**250K fits in 16 GB; 500K does not.** Per token: experts ~800 MB, indexer scan ~1.3 GB, KV read
~21 MB (2.6% of the token). The decode is **expert- and indexer-bound**, not KV-bound - which is why
the plan puts expert residency first and why further KV compression on this model is pointless.

