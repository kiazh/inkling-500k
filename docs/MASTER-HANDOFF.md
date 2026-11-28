# Inkling 2 Mini 500K on RX 6700: master handoff

Last updated: 2026-11-27 (evening). This file is the single-read handoff. It records
what is measured, what was rejected, the current Rust engine, and the exact next gates.

## 0. Read this first

- Goal: 500,000-token cold prompt + 256 generated tokens, 40 tok/s decode, on one
  **RX 6700 10 GB / i7-8700 6C12T / 16 GB RAM / PCIe 3.0** Windows box.
- Best verified long-context result: **128K cold, 19.76 tok/s decode** (llama.cpp b12810).
- 500K cold with llama.cpp: **failed at 88,064 / 500,010 tokens (17.6%)** by Vulkan device
  loss after a shared-memory spill.
- 500K cold with Strata RDNA2: fits and answers, but only **8-10 tok/s**.
- 40 tok/s at 500K is **not yet measured end-to-end**. The current Rust engine kernel
  projection is **42.5 tok/s** with a 3 GB hot cache and overlapped cold path. The last
  unknown is the real q4 KV attention kernel (subagent running).
- Do not claim 500K success or 40 tok/s until the end-to-end 500K run exists.

## 1. Hardware and model

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 6700 10 GB, 320 GB/s, gfx1030 (RDNA2), no matrix cores |
| CPU | Intel i7-8700, 6 cores / 12 threads, AVX2, no AVX-512 |
| RAM | 16 GB DDR4, Windows 11 |
| Link | PCIe 3.0 x16; measured pinned upload **12.7 GB/s** |
| Model | Inkling 2 Mini UD-IQ2_XXS GGUF, 8,486,237,632 bytes (7.90 GiB) |
| Architecture | `inkling2_loop`, 24 physical layers, 48 visits |
| Attention | 24 Q heads / 8 KV heads; 4 full-attention layers (one per 6-layer block), 20 SWA layers, window 1024 |
| Experts | 128 per layer, 8 active; IQ1_S gate/up, Q2_0 down |
| Context | 1,048,576 trained; 744 tensors |
| Build | llama.cpp b12810, commit `ca123ba76` |

Expert byte correction (important):

- gate/up IQ1_S: 3.19 GB (1.5625 bpw)
- down Q2_0: 2.29 GB (2.25 bpw)
- raw experts total: **5.48 GB**
- active 8/128: **0.34 GB/token**, not the 1.4 GB used in earlier IQ2 estimates.

## 2. Verified llama.cpp ladder

| Context | KV | Prompt tokens | Prefill tok/s | Decode tok/s | p50 / p95 ms | Adapter / WS MiB | Page-file | Status |
|---:|---|---:|---:|---:|---|---|---|
| 4K | f16 | 3,843 | 164.0 | 25.0 | 39.22 / 39.44 | 9,173 / 8,865 | 0 | PASS |
| 4K | q4_0 | 3,843 | 173.9 | 36.8 | - | - | - | PASS |
| 4K | q8_0 | 3,843 | 173.1 | 37.6 | - | - | - | PASS |
| 32K | q8_0 | 32,554 | 23.62 | 19.76 | 50.28 / 50.93 | 9,443 / 8,933 | -8 | PASS |
| 32K | q4_0 | 32,554 | 25.11 | 22.57 | 43.82 / 44.30 | 9,502 / 8,915 | -57 | PASS |
| 32K | f16 | 32,554 | 70.80 | 5.54 | 180.06 / 181.24 | 9,480 / 9,284 | -2 | PASS |
| 64K | q4_0 | 64,526 | 20.52 | 20.84 | 47.69 / 48.30 | 9,567 / 9,557 | -28 | PASS |
| **128K** | **q4_0, ncmoe6** | **129,434** | **24.63** | **19.76** | **50.08 / 51.53** | **9,112 / 8,460** | **+13** | **PASS** |
| 128K | q4_0, ncmoe2 | 104,448 / 129,434 | 16.04 | - | - | 9,423 / 9,335 | +47 | FAIL device lost |
| 500K | q4_0, ncmoe14 | 88,064 / 500,010 | 10.36 avg | - | - | 9,411 / 9,930 | +250 | FAIL device lost |

128K pass: `cold-128k-q4-ub256-ncmoe6`, KV 1,188 + 56 MiB, compute 493 MiB, 14
splits, `cache_n=0`, `truncated=false`, coherent summary output.

500K failure: shared GPU memory 4,120 MiB, available RAM 155 MiB, hard faults 53,171/s,
`vk::Queue::submit: ErrorDeviceLost`, 17.6% complete, marginal prefill 6.73 tok/s.

## 3. 500K allocation matrix (llama.cpp)

| ncmoe | Compute MiB | Splits | Adapter MiB | Shared MiB | Total MiB |
|---:|---:|---:|---:|---:|---:|
| 0 | 818 | 2 | 9,626 | 5,283 | 14,909 |
| 4 | 864 | 10 | 9,049 | 5,054 | 14,103 |
| 6 | 1,196 | 14 | 9,488 | 4,377 | 13,865 |
| 8 | 1,363 | 26 | 9,366 | 4,176 | 13,542 |
| 10 | 2,082 | 38 | 9,481 | 4,069 | 13,550 |
| 12 | 2,730 | 50 | 9,100 | 4,442 | 13,542 |
| 14 | 3,246 | 62 | 9,408 | 4,133 | 13,541 |

The working set is ~13.5 GiB at every placement; the card is 10 GiB. The 3,246 MiB at
ncmoe14 is CPU-expert staging, not the dense mask: stock all-GPU 500K is also 818 MiB /
2 splits. Moving experts only shifts bytes between adapter and shared memory.

## 4. Engines and paths tested

| Path | Result | Verdict |
|---|---|---|
| llama.cpp b12810 | 4K 37.4; 128K 19.76; 500K fails capacity | best verified, capacity wall |
| Compact-bias PR #32898 on b12810 | identical compute; ncmoe14 decode 8.3 vs 13.7 stock | rejected |
| Post-#32898 master | defaults all experts CPU; 7 tok/s; `-ot` PCIe copies 1.4-3.1 | rejected |
| Chunked mask f08810c | 4K 96.4/17.7 vs 173.9/36.8; 500K allocation OOM 9.39 GB | rejected |
| TurboQuant KV | Atomic b10269 cannot load `inkling2_loop` | incompatible |
| DSpark spec decode | 48.4% acceptance; 30.54 vs 38.53 all-GPU; 11.68 vs 13.70 ncmoe14 | negative on prose |
| ngram decoders | 0 drafts generated | neutral |
| 4 GiB MoE cache, all experts host | 12.58 tok/s at 4K (+25%) | insufficient; CPU path |
| Strata RDNA2 SQ-10 | 500K 8.2-8.7 plain, 12.0/9.3 drafted; 4K 10.3 decode/73 prefill | fits, too slow |
| Strata RDNA2 IQ2_XXS | 4K 97 prefill / 8.0 decode; 8.23 GB RAM experts, draft off | rejected |

Strata 4K client-side 57.8 tok/s was a stream-buffering artifact; the server timings are
10.3. Strata RDNA2 is slower than llama.cpp on this 10 GB card.

## 5. Why the Rust engine is the remaining path

Measured GPU kernels (Rust + Vulkan, `ash` 0.38, glslc):

| Kernel | Effective bandwidth | 500K cost |
|---|---:|---:|
| q4 GEMV (simple) | **187 GB/s** | reference |
| IQ1_S dequant GEMV | **41.4 GB/s** | 0.34 GB hot = **8.2 ms** |
| q4 KV sequential stream | **311.5 GB/s** | 4.78 GB = **15.3 ms** |
| Pinned PCIe upload | **12.7 GB/s** | 0.154 GB cold = **12.1 ms** |

Fit with a 3 GB hot expert cache:

- 3.0 GB cache + 4.78 GB q4 KV + 2.1 GB non-expert = **9.88 GB** (fits 10 GB).
- Cold experts: 0.34 x (1 - 3.0/5.5) = **0.154 GB/token**.
- Hot + KV = 23.5 ms -> **42.5 tok/s**; cold 12.1 ms fits inside that 23.5 ms shadow.
- Serial hot+KV+cold = 28.0 tok/s; the target needs the overlap.

The last unknown is the real q4 KV attention (softmax), not the sequential stream. A
background subagent is implementing it in `rust-engine`:

- Session `ses_de0752d59ffexkLBkTnGI53GEi`.
- Task: one-pass online-softmax q4 attention at 500K, benchmark ms/GB/s, target <19 ms.
- If attention <19 ms and the cold pipeline overlaps, the 40 gate is feasible.

Caveats: IQ1_S kernel is v1 (q4 reaches 187 GB/s); Q2_0 kernel not yet measured;
graph/launch overhead not included; no end-to-end 500K run.

## 6. Rust engine layout and commands

```
C:\Users\kiash\inkling-500k\rust-engine
  Cargo.toml
  src/main.rs              GGUF parser / dump
  src/bin/budget.rs        500K cache/overlap budget
  src/bin/vk-bench.rs      Vulkan kernel benchmarks
  shaders/q4_gemv.comp     q4 MoE GEMV (187 GB/s)
  shaders/iq1s_gemv.comp   IQ1_S dequant GEMV (41.4 GB/s)
  shaders/stream.comp      sequential q4 KV stream (311.5 GB/s)
  target/release/...
```

Commands:

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo run --release --bin gguf-dump -- ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
cargo run --release --bin budget -- 20
cargo build --release --bin vk-bench
.\target\release\vk-bench.exe
```

Shader compile:

```powershell
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute shaders\q4_gemv.comp -o shaders\q4_gemv.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute shaders\iq1s_gemv.comp -o shaders\iq1s_gemv.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute shaders\stream.comp -o shaders\stream.spv
```

The GGUF parser confirmed: 24 layers, 24 Q / 8 KV heads, 4 full-attention layers,
20 SWA (window 1024), 128 experts / 8 active, 1,048,576 context, 744 tensors.

## 7. Next gates

1. q4 KV **attention** (softmax) < 19 ms at 500K; subagent result.
2. Q2_0 GPU dequant GEMV (down experts); measure GB/s.
3. Full 4K graph: q4 KV + IQ1_S/Q2_0 + router + sampling; gate **>40 tok/s**.
4. 3 GB hot cache + PCIe/CPU cold pipeline at 500K; fit 9.88 GB; gate **>40 tok/s**.
5. End-to-end 500K cold run; only then claim 40.

## 8. Budget, constraints, do-not-claims

- `configs/budget.json`: 128K approved 200 min; 500K approved 1,800 min; page-file
  growth kill 512 MiB; no OS/driver/global-swap changes.
- Do not further quantize the weights (user requirement). IQ1_S/Q2_0 are the current
  model; q4 KV is current.
- Do not claim 40 tok/s at 500K until the end-to-end 500K run measures it.
- Do not claim 500K success from an allocation-only or partial run.
- The 500K llama.cpp failure is a capacity/device-loss failure, not a timeout.

## 9. Key commits and paths

- `8c4dcad` IQ1_S GPU kernel: 41.4 GB/s, projection 42.5 tok/s
- `0d51703` PCIe 3.0 gate: 12.7 GB/s
- `79472a7` corrected expert bytes: 0.34 GB active, 40 feasible
- `3f9ac26` Rust Vulkan kernels: 187 GB/s MoE, 311 GB/s KV
- `2cda70a` Rust engine start: GGUF parser, budget
- `e6ba02c` optimization campaign closed (old active-byte assumption)
- `f203be5` 4 GiB cache: +25%
- `d2ea04d` 500K cold failure at 17.6%
- `0446a33` 40 tok/s bandwidth ceiling (superseded by expert-byte correction)
- `821e3da` 128K pass
- Docs: `docs/MASTER-HANDOFF.md` (this file), `docs/rust-engine.md`,
  `docs/500k-feasibility.md`, `docs/final-wall.md` (has a correction banner),
  `docs/strata-path.md`, `results/summary.md`, `SUMMARY.md`.
- Raw evidence: `results/raw/`; Strata engine log
  `%LOCALAPPDATA%\Strata\launch\sq-10-500k.engine.log`; Strata model
  `%LOCALAPPDATA%\Strata\Strata-data\models\inkling-2-mini\Inkling-2-Mini-SQ-10.strata`.

## 10. Bottom line

The GPU kernels prove this card can move the 500K bytes fast enough. The corrected
IQ1_S/Q2_0 expert bytes (0.34 GB active) and a 3 GB hot cache make the 500K fit at
9.88 GB, with a kernel-level projection of 42.5 tok/s. The remaining work is the real
attention kernel, the cold pipeline, and the end-to-end run. No 40 claim yet; the
verified result on this machine remains 128K at 19.76 tok/s.
