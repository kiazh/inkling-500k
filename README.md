# Inkling 2 Mini at 500,000 tokens on one RX 6700 (10 GB VRAM / 16 GB RAM)

A from-scratch Rust + Vulkan inference engine for Thinking Machines' **Inkling 2 Mini**
(26B MoE, 128 experts, 24 blocks in a 3-pass loop), built to answer questions about a
half-million-token document on a single consumer GPU.

**The 500K run works. The quality validation is in progress. 50 tok/s is not reached.**

| | Measured |
|---|---|
| **500,000-token prefill** | **9,103 s = 151.7 min, 54.9 tok/s**, 8.63 GB device |
| **500,000-token decode** | **13.3–13.9 tok/s**, p50 65 ms, 9.39 GB device |
| KV cache for 500K | **2.62 GB** (~5 bits/value, cross-pass sharing) |
| Total memory | 10 GB VRAM + 16 GB RAM |
| Forward pass vs llama.cpp | **7 / 7 reference lengths match** |
| 16K document QA | **10 / 10** on retrieval keywords at budget 32 |

The engine is complete enough to be wrong in interesting ways, and the measurements below
are separated into what was run, what was projected, and what failed.

---

## What works

**Chunked prefill.** 31 × 16K chunks through a true 48-visit loop (6 prelude + 3×12 core +
6 postlude), SWA ring, global KV sharing (8 → 4 slots), 48-slot checkpoints. 151.7 minutes
for 499,995 real tokens of War and Peace.

**Decode.** One-command-buffer per token, two-pass attention (scores → block stats → V sum),
graph48 warp GEMVs, a 4–5 GiB hot-expert bank with 98% hit rate, GPU-side top-8 routing.

**A persistent server.** Load the checkpoint once (2,621 MB), keep KV resident, answer
questions with **2.1–3.1 s TTFT** instead of re-prefilling for 152 minutes.

**Forward-pass parity with llama.cpp.** Same weights, same ids, same sampler, top-1 token
agrees at 512, 1,023, 1,024, 1,025, 1,088, 1,089 and **4,096** tokens.

**Unbound v3.** A 704-tensor uncensored requant at 8.345 GB — 654 of its tensors are
byte-identical to the source, and it runs 20.5 tok/s at short context with a clean answer turn.

## What does not work yet

**Generation loops after correct retrieval.** At 16K with the keyword gate the model scores
10/10 at budget 32, but most answers are 320-token loops with the right fact buried inside —
*"Anna Pavlovna Scherer"* followed by *"Princess Bolkonskaya Princess Bolkonskaya…"* for 300
tokens. Greedy decoding scores 6/10 on the same checkpoint. Retrieval is fixed; generation is not.

**500K question answering has never been scored.** The engine that would run it is now
correct, but the 20-question set has only been run at 16K.

**50 tok/s.** Today's token is 60 ms. The remaining cost is 93% weight path, 7% attention.
See `docs/weight-path.md` for the decomposition and what has to fall.

---

## The one-line bug

For weeks every correctness check compared the engine **to itself**: cosine 1.000000000,
zero top-8 mismatches, all visit boundaries passing. All of it green, and the engine was
wrong — K and V were built from the Q-controlled state on **20 of the 48 visits**.

It survived because self-consistency is not correctness. The moment we ran llama.cpp on the
same weights and compared **tokens**, it took one afternoon and one line:

```rust
let js: &[usize] = &[0, 1, 2];   // was &[0] — dispatch all three controls, not just Q
```

The same class of bug appeared four times elsewhere: the prefill GEMM dispatched at **m=1**
on the decode path (q/k/v at 312 µs, router at 404 µs, ctrl projections at 50–70 µs each,
and finally a *8.56 ms/token* ffn control). `docs/m1-audit.md` documents the sweep.

**Every external reference we consulted changed the outcome.** That is now the operating rule
in `AGENTS.md`: harvest the method, not the product, and never trust a ceiling that was
measured against your own code.

---

## Where the time goes

Measured token at 499,995 (60 ms):

| phase | ms |
|---|---:|
| attention (8 global + 40 SWA) | 24.8 |
| pre (norms, projections, conv, append) | 11.4 |
| MoE (gate/up, SiTU, down, wsum) | 6.8 |
| post (sigmul, O, post-conv) | 5.8 |
| router + lookup/gather | 5.1 |
| ctrl | 2.8 |
| head, fills, submit | 2.3 |
| mix + hist | 1.0 |
| copies | 0.3 |

Byte traffic is 8.35 GB/token against 320 GB/s of DRAM. At today's ~40% efficiency that is
65 ms; Flint reaches 54% on a card with **3.15× our bandwidth** (`docs/flint-lexi-gap.md`).
The gap is bandwidth and efficiency, not schedule: neither Flint nor LexiEngine uses indirect
dispatch, persistent kernels or megakernels — both measured them and lost.

---

## KV research (the part with published numbers)

| Result | Value | Status |
|---|---|---|
| Per-head exact top-25% | 1.27% error @ 44.08% union | measured |
| pq88w (query-whitened PQ, 8 B/key) | **4.56% @ 20.84%** | measured |
| + single global tail vector (λ=1.4) | **4.41% @ 11.34%, 18.2 B/key** | measured |
| WHT rotation before quantisation | **−33% storage error, zero bytes** | measured |
| 3-bit KV | 6.5% (K alone), 12.2% end-to-end | **too lossy** |
| 2-bit KV | 23.6% end-to-end | **rejected** |
| KIVI per-channel K | worse than our per-block axis | **rejected** |
| Quest page selection | 12.6% vs our 4.6% | **rejected** |
| DuoAttention head split | 80.1% of mass outside the window | **no heads to split** |
| QSA-style 2K-token sparsity | 25–49% error *with perfect selection* | **not portable** |

The last row is the important one: Inkling has **8 global layers and no linear-attention
state**, so its attention mass is spread across 180K–500K keys. Models that do 500K cheaply —
Bonsai, Qwen3.8-Flash-Next — have 36–48 **linear-attention layers** carrying the prefix, which
is what makes sparse global attention viable. That is the architectural lesson, and it is why
50 tok/s ultimately needs a different model, not a better kernel.

---

## Repository

```
rust-engine/src/bin/     prefill-chain, serve-500k, graph48, the analyzers
rust-engine/shaders/     attention, GEMV/GEMM, dequant, control, MoE
docs/                    every measurement, including the failures
results/raw/             raw logs and CSV behind each number
fixtures/                real 500K prompt, ground-truth Q&A sets
scripts/                 runners, scorers, quantization and verification tooling
```

Start with `docs/MASTER-HANDOFF.md` for the current architecture and the honest state, then:

- `docs/autonomous-log.md` — the running record, including everything that failed
- `docs/weight-path.md` — the 60 ms decomposition and the remaining wall
- `docs/flint-lexi-gap.md` — why comparable engines are 3–5× faster (hardware bandwidth)
- `docs/read-selector.md`, `docs/ports-kv.md` — the KV work
- `docs/m1-audit.md` — the bug class that cost four separate fixes
- `docs/llama-ref-diff.md` — line-by-line comparison against llama.cpp's implementation
- `docs/qa-groundtruth.md` — the verified question sets and their limits

---

## Reproducing

```powershell
cd rust-engine
cargo build --release --bin prefill-chain --bin serve-500k

# 500K prefill (~152 min), resumable every 8 chunks
.\target\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --layers 24 --visits48 --ids ..\fixtures\prompt-500k.ids `
  --ctx 499995 --max-keys 500507 --ckpt-every 8

# persistent Q&A against the checkpoint
.\target\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-tag c30 --ctx 499995
```

Ground-truth scoring:

```powershell
python scripts\qa-groundtruth.py --fixture fixtures\qa-gt16k.json `
  --transcript results\raw\serve-500k\qa-gt16k.md --gate 10
```

## Non-claims

- No 500K answer-quality score. The engine is correct; the question set has only run at 16K.
- No 50 tok/s. Measured: 13.3–13.9.
- No claim that 2-bit KV works at 500K — every published 2-bit result is measured at 4K–13K,
  and our own 3-bit and 2-bit gates both failed.
- No claim about models we did not run.

## Licence and provenance

Engine code is original. The model is Apache-2.0 from Thinking Machines Lab via Unsloth's
UD-IQ2_XXS quantisation; llama.cpp (MIT) is used only as an external reference for
correctness and as a baseline, never as a component.
