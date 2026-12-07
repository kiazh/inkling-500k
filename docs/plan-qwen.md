# Plan: Qwen4-35B-A3B at 40–50 tok/s at 250K (and what 500K costs)

Status: proposed, not started. Every number below is either measured by us `[M]`, measured by a
reference repo `[L]`, or arithmetic `[A]`. Nothing here is a claim until it prints.

## The target and the hardware

- GPU: RX 6700, 10 GB, **320 GB/s** (measured sustained 195–315 depending on pattern `[M]`).
- RAM: **16 GB** (this is the binding constraint for 500K).
- Model: Qwen4-35B-A3B, **3B active**, QSA selective attention (~2K keys/query), NVFP4/IQ2 GGUFs.

## The reference points

| engine | card | BW | 16K | 128K | 256K | 512K |
|---|---|---:|---:|---:|---:|---:|
| Bantam (llama.cpp + 6 patches) `[L]` | GTX 1660 SUPER 6 GB, 32 GB RAM | 336 | 40 | 31.2 | 24.6 | 16.2 |
| Extensa (CUDA, NVFP4 + DFlash2) `[L]` | RTX 5060 Laptop 8 GB, 32 GB RAM | 315 | — | 112–128 | — | — |
| **us, today** `[M]` | RX 6700 10 GB, 16 GB RAM | 320 | — | — | — | — |

Bantam is the fair comparison: same bandwidth class, **no tensor cores**, same model. Extensa's
2–3× over Bantam is tensor cores + DFlash2 + INT8 KV, of which only the last two are portable to us.

**So the target is 1.6–2× over Bantam at 250K.** That is not free, and it is not a mystery: Bantam's
own numbers say where the time goes.

## Where Bantam's time goes at 256K (their measurements)

1. **QSA dense-vs-gather**: upstream llama.cpp computed dense attention over the whole cache with a
   mask; gathering the ~2K selected rows took **256K decode from 6 → 25 tok/s (4×)** `[L]`. This is
   the single biggest lever and it is a graph patch, not a kernel.
2. **Expert misses over PCIe**: 2 GB VRAM cache → 87% hit; the misses dominate the rest `[L]`.
3. **Prefetch** (patch 03): +5% `[L]`; pinned host buffers (patch 01): part of the 40 vs 17–28
   tok/s gap they measured against mmap `[L]`.
4. **KV in host** (`-nkvo`, patch 05): 64K decode 5.8 → 18.4 tok/s `[L]`.
5. **Speculation does not pay on llama.cpp for this model**: MTP 20–30% slower, n-gram ±2% `[L]`.
   Extensa's DFlash2 works because it is fused and the experts are resident.

## The plan, staged, each with a gate

### Stage 0 — baseline on our card (half a day)
llama.cpp **Vulkan** + `Qwen4-35B-A3B UD-IQ2_XXS`, `-ngl 99 -fa on -ctk q8_0 -ctv q8_0`, 16K/128K/256K.
Measure decode, prefill, TTFT, VRAM/RAM, and the same 10-question QA.
**Gate:** a number for 128K and 256K. Expected 25–31 at 128K `[A from Bantam]`. If it prints ≥35 at
128K, the rest of the plan gets easier; if it prints ~15, the backend is the problem and we go HIP.

### Stage 1 — QSA gather (the 4× lever)
Port Bantam's `04-qsa-gather-attention` to the backend we are using (it lives in llama.cpp's graph
code, so Vulkan should take it; verify the gather op is supported).
**Gate:** 256K decode ≥2× the Stage-0 number, output identical to the dense path on 32 tokens.
This is the make-or-break step: without it, 250K stays at ~25 tok/s.

### Stage 2 — expert residency and prefetch
- llama.cpp `--moe-cache-mib` sized from the measured VRAM headroom (our 10 GB holds more than their
  6 GB, so the hit rate should exceed 87%).
- Router look-ahead prefetch (Bantam patch 03), if the backend supports a second stream.
- Pinned host buffers: **CUDA/HIP only** in llama.cpp (`-ot …=CUDA_Host`). On Vulkan this step is not
  available — which is the argument for a **HIP/TheRock** build on gfx1031 (experimental, 45 min).
**Gate:** hit rate ≥92% and decode +10% over Stage 1.

### Stage 3 — KV and prefix cache
INT8 KV (`-ctk q8_0 -ctv q8_0`), `--prompt-cache` / slot save for multi-turn, and the KV in host if
RAM allows (`-nkvo` + Bantam patch 05 keeps the recurrent/indexer state on GPU).
**Gate:** 250K fits with ≥2 GB left for experts; multi-turn TTFT ≤2 s warm.

### Stage 4 — speculation, only if Stages 1–3 leave a gap
DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, ~2 GB) **if llama.cpp supports it**. Bantam's MTP
attempt lost 20–30% because draft+verify touch uncached experts; with a high hit rate that flips.
**Gate:** acceptance ≥2.5 tokens/pass and e2e ≥1.3× over Stage 3. If it loses, drop it — Bantam's
negative result is the prior.

### Stage 5 — compose and measure
250K, 10Q QA, window-gated, same-window control.
**Gate: 40–50 tok/s at 250K with QA ≥ the Stage-0 score.** Report the number or the failing term.

## The arithmetic that decides whether 40–50 is possible

At 250K with QSA gather, the token is roughly:
- experts (3B active × 2.1 bpw) ≈ **0.8 GB**
- KV read (2K selected keys × 48 layers) ≈ **0.1–0.3 GB**
- dense/attention/head ≈ **0.5 GB**
→ **~1.4–1.6 GB/token**. At 200 GB/s that is **7–8 ms = 125–140 tok/s** `[A]`.

So the ceiling is far above 50. What stops Bantam at 24.6 is **expert misses**, not bytes: their 6 GB
card can only hold 2 GB of experts. We have 10 GB and 16 GB of RAM — the same structure with more
room. **That is the whole bet: the same patches, on a card with 4 GB more VRAM.**

## Risks, stated up front

1. **16 GB RAM caps 500K.** Bantam's 512K row needs 32 GB. 250K is the realistic target; 500K would
   need either 32 GB of RAM or an INT8 KV that fits in VRAM.
2. **Vulkan lacks pinned host tensors** — the strongest expert-residency tricks are CUDA/HIP-only.
   If Vulkan stalls at Stage 2, the HIP/TheRock build on gfx1031 is the fallback (experimental).
3. **QSA gather must be portable.** If the gather op is CUDA-only in llama.cpp, Stage 1 fails on
   Vulkan and the plan needs the HIP backend from the start.
4. **llama.cpp may not support DFlash2 for Qwen4** — Stage 4 is optional and last for that reason.

## What we do not do

- Do not rebuild the engine. The Inkling engine stays as the 500K artifact; this plan is llama.cpp.
- Do not chase 50 at 500K on 16 GB. The RAM, not the GPU, is the wall there.
- Do not port Extensa's NVFP4/tensor-core path: RDNA2 has no matrix cores, and its IQ2 path is what
  our card can run.

## First three commands

```
# 1. weights
hf download unsloth/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-UD-IQ2_XXS.gguf --local-dir models/qwen4

# 2. baseline (Vulkan)
llama-server -m models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS.gguf -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 262144

# 3. measure with the same harness we use for Inkling
python scripts/bench_llama.py --url http://127.0.0.1:8080 --ctx 16384,131072,262144
```
