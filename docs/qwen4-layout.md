# Qwen4-35B-A3B — measured file layout and per-token byte budget

Read directly from the GGUF headers of both shards with `tools/gguf-budget.py`
(exact tensor sizes from data-section offsets, not type-table estimates).
Raw output: `results/raw/qwen/budget.txt`.

## What the model actually is

```
shard 1  Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf   910 tensors   11.06 GiB
shard 2  Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf     1 tensor    10.73 GiB
                                                                    ------------
                                                          911 tensors   21.78 GiB
```

| category | GiB | share | notes |
|---|---:|---:|---|
| `per_layer_token_embd` | 10.73 | 49.3% | **one tensor**, `[128, 160003584]` Q4_0 — 160M-token table |
| routed experts (`ffn_*_exps`) | 9.09 | 41.8% | 256 experts/layer, 8 used |
| token embd + output | 0.60 | 2.8% | `[2048, 248320]` |
| attention | 0.75 | 3.4% | 41 blocks |
| other (hyper-connections, norms) | 0.42 | 1.9% | |
| shared experts (`*_shexp`) | 0.13 | 0.6% | always active |
| PLE per-layer projections | 0.04 | 0.2% | `ple_key`, `ple_value`, `ple_conv1d` |
| indexer (QSA) | 0.03 | 0.1% | |

Per-layer routed-expert stack: 206 MiB (layers 0–23), 230 MiB (24–39), 432 MiB (layer 40).
Attention is 16.8 MiB/layer, 24.6 MiB on the 10 full-attention layers.

## Correction to the earlier memory plan

The plan in `docs/plan-qwen.md` assumed the whole 21.8 GiB had to be resident and
concluded 500K needs ~17.3 GB and does not fit in 16 GB. **That was wrong.**

`per_layer_token_embd` is consumed by `GGML_OP_GET_ROWS`
(`llama-arch.cpp:1233`, `LLM_TENSOR_LAYER_INPUT -> GGML_OP_GET_ROWS`), i.e. it is an
embedding lookup, not a matmul. One row per token position, reused by all 41 layers
through the per-layer `ple_*` projections. Row = 128 elements at Q4_0 = **72 bytes**.

So the table is a lazily-paged, file-backed read-only mapping:

- decode: 72 B/token — noise next to the expert traffic
- prefill 250K: 250K × 72 B = 18 MB logical; worst case one 4 KiB page per row → ~1 GB
  of page-ins from SSD, ~0.3 s at 3 GB/s

It never needs to be resident in RAM or VRAM. That is exactly how Bantam runs this model
on a 6 GB card, and it removes the 10.73 GiB from the residency budget entirely.

## Per-token resident-traffic budget (measured geometry, decode)

```
routed experts   206 MiB/layer / 256 experts = 0.844 MiB per expert
                 8 experts per token         = 6.75 MiB/layer
                 × 41 layers                 = 277 MiB/token   <- binding term
shared experts   0.13 GiB total, always read  = ~3.2 MiB/token
attention+KV     0.75 GiB weights, KV per ctx = weights ~constant, KV grows with ctx
PLE table        72 B/token                   = negligible
indexer          0.03 GiB                    = negligible
```

**277 MiB/token of expert reads is the wall.** At DDR4 dual-channel (~30 GB/s sustained
on this i7-8700) that is a **~110 tok/s** memory floor before any GPU work, and
40–50 tok/s consumes only 11–14 GB/s of it. The earlier "1.3 GB indexer + 800 MB experts
per token" figure in the plan was a projection from the 256-expert total, not from the
8-expert selection; the real number is 277 MiB.

Order-of-magnitude check against the one published comparable (Bantam, 1660S 336 GB/s /
6 GB / 32 GB RAM): 40 tok/s @16K, 31.2 @128K, 24.6 @256K, 16.2 @512K. Those decode
numbers are consistent with a ~277 MiB/token expert term plus a growing attention term,
not with 1.3 GB/token.

## Measured placement: the GPU matters, but only for decode

| workload | all CPU (`-ngl 0`) | attention/SSM on GPU, experts CPU |
|---|---:|---:|
| prefill 2048 tok | 336 / 267 tok/s | 79 / 178 tok/s |
| prefill 8192 tok | 218 / 219 tok/s | 74 / 152 tok/s |
| **decode** | **3.23 tok/s** | **13.0–13.7 tok/s** |

(artifacts: `results/raw/qwen/cpu-prefill.txt`, `cpu-tg.txt`, `pp-gpu_ub512_fa_q8.txt`)

Two different regimes:

- **Decode**: the GPU is worth **4.2×**. Attention plus the 31 SSM layers cost ~240 ms/token
  on CPU, and only ~6 ms on the GPU. Of the 73 ms total at 13.7 tok/s, **~65 ms is the
  CPU expert term** — that is the term to attack.
- **Prefill**: the GPU *loses*. A 2048-token ubatch amortises attention into GEMMs that the
  CPU handles well, while the Vulkan path pays a host↔device round trip every layer and also
  runs the QSA indexer over a growing key set. CPU-only prefill is ~1.4× faster at 8K — and
  it is the configuration that never wedged.

Consequence: the ideal placement for this box is experts on the GPU (kills the 65 ms term)
and as little else crossing the bus as possible. That only becomes possible once the expert
bytes fit in VRAM, which is why the `q1_0` variant (4.2 GiB of experts) is the main line
rather than a fallback.

## Residency plan that follows

```
GPU (10 GB)   attention 0.75 + shared 0.13 + embd 0.60 + other 0.42 + ple/indexer 0.07  = 1.97 GiB
              + KV q8_0 @250K ~2.6 GB   -> ~4.6 GiB, leaves ~4.5 GiB for expert layers
CPU (16 GB)   routed experts 9.09 GiB, mmap'd    (resident, hot)
              per_layer_token_embd 10.73 GiB     (mmap, file-backed, evictable, sparse)
```

- `-ot exps=CPU` — routed experts on CPU (random 0.844 MiB reads; RAM beats PCIe)
- `-ot per_layer_token_embd=CPU` — table stays a file mapping, never anonymous RAM
- `--fit off` — otherwise llama.cpp silently shrinks `-c` to fit VRAM and reports a fast
  number at a context we never asked for
- 500K is **back on the table**: KV 5.1 GB still fits in VRAM alongside the 2 GiB of
  non-expert weights; nothing new needs to be resident in system RAM.

## Flags that were wrong in the v1 harness

`tools/qwen-bench.ps1` passed `-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -c 262144` and nothing
else. With a 21.8 GiB model and 10 GB of VRAM that either offloads experts that cannot fit
or lets auto-fit quietly cut the context. Superseded by `tools/qwen-bench2.ps1`.
