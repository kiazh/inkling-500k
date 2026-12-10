# toksmaxxing — local inference on a 10 GB card

Two projects live here. **Qwen4-35B-A3B** is the active one: a 35B MoE (3B active) at a
250K window on an RX 6700 (10 GB, 320 GB/s), i7-11700KF, 32 GB DDR4, Windows + Vulkan.
**Inkling-500K** is archived: a from-scratch Rust + Vulkan engine that held 500,000 tokens on
the same card.

Raw artifacts for every number are in `results/raw/`; `docs/audit-independent.md` is an
adversarial audit that found real errors in an earlier draft of this file.

---

# Part 1 — Qwen4-35B-A3B (active)

## Headline

**208 of 256 experts, selected by router-column norm, on an unmodified 1.56 bpw quant.**
250,112-token window. Code gate **7/8**, identical to the unpruned parent.

| window | decode | code gate | notes |
|---|---:|---:|---|
| 65,536 | **42.4–47.3** | 7/8 | margin ~1,400 MiB — stable |
| 250,112 | **30** | 7/8 | margin **154 MiB** — see below |
| 250,112 (desktop idle) | 46.6 | 7/8 | same config, more free VRAM |

**Read that middle row carefully.** 250K is not a stable speed, it is a *margin*. The config
needs 9,271 MiB of the 9,425 the driver reports free, so anything else on the GPU — a browser,
a video call, a second display — pushes it onto the slow branch and it halves to ~30. The 46.6
figure is real but it describes an idle desktop. This is the honest shape of running a 250K
window on a 10 GB card: it fits, with almost nothing to spare.

The 50 tok/s target is not met. At 250K the ceiling is ~47 with the desktop idle and ~30
otherwise; at 64K it is ~47 and stable.

## Run it

```powershell
pwsh -File tools\qwen-serve.ps1                      # 250,112 window, port 8099
pwsh -File tools\qwen-serve.ps1 -Ctx 65536           # stable branch, same speed class
```

Chat UI at <http://127.0.0.1:8099>, OpenAI-compatible API at `/v1/chat/completions`.
`docs/remote-access.md` covers reaching it from another machine over the tailnet.

## Which experts to keep: router norm, not usage

The obvious approach is to rank experts by how often the model routes to them (REAP-style).
It was built, measured, and it is **worse than useless here** — actively harmful.

The control that proved it: keep 224 experts, choose them two ways.

| 224 experts chosen by | code gate |
|---|---:|
| router-column norm | **7/8** (identical to the unpruned parent) |
| measured routing usage | **4/8** |

Usage ranking is dominated by generic prose experts because they fire on every sentence. Those
crowd out the specialists, and the specialists are what writes correct code. Router norm selects
for strong, specific experts instead.

The routing data itself is sound — 11,140 calibration tokens captured through a patch in
llama.cpp, keeping 152 experts covers 99.8% of routing decisions — it is simply the wrong
criterion for this decision. See `tools/moe-routing.py`.

## How quality is measured

Retrieval Q&A cannot see this damage: a pruned model scored 9/10 on passage retrieval while
writing `[a-zA0-9.-]` instead of `[a-zA-Z0-9.-]`. So the gate is **executable**.
`tools/code-eval.py` asks for eight functions, extracts the code, and runs it against hidden
tests. A mangled character class fails a test.

One caveat, stated plainly: `lru` fails on every build including the unpruned parent, because the
test demands `None` for a missing key and most implementations raise. Treat 7/8 as the ceiling.

The control chain that isolates pruning from tooling:

| model | email-regex task |
|---|---|
| unpruned parent | correct |
| rewrite with zero pruning (same writer) | correct — so the writer is lossless |
| 208 experts, norm-ranked | correct |
| 208/224/240 experts, usage-ranked | mangled |

## What governs speed

**VRAM residency, and a ubatch discontinuity.** Two hard numbers from this box:

- Weights must fit under ~9.4 GiB. Unpruned needs 8,553 MiB of weights plus 1,718 MiB of KV at
  250K, which overflows and halves decode to ~25. Dropping 48 experts frees 1,419 MiB.
- `-ub 256` vs `-ub 128` is **46.6 vs 23.3 tok/s at 250K on identical memory**. The smaller
  ubatch changes how the scheduler splits the graph. Larger is better here.

A per-op profile (`GGML_VK_PERF_LOGGER`) shows the token is not bandwidth-bound and not
compute-bound: ~500 dispatches of 4–110 µs each, running at 200–700 GFLOPS on a ~10 TFLOPS card.
The two largest single items are the GDN projections (3.4 ms/token over 30 layers) and the
**output head** (2.06 ms/token for a 248,320-row vocabulary). Both were attacked and both
resisted — see below.

## What did not work

| attempt | result |
|---|---|
| usage-ranked pruning (REAP-style) | 4/8 code — the ranking, not the count, was the problem |
| output head Q4_K → Q2_K, to cut 106 MB/token | blocked: IQ-quants need an imatrix; `--allow-requantize` makes copy-mode re-encode every tensor (verified: 10.4 GB resident, 0 MB/s, disk queue 0.0) |
| router F32 → Q8_0, to cut 49 MiB/token | **slower**: 40.6 vs 46.6 tok/s, gate still 7/8 — the F32 kernel is already the fast path |
| MoE offload to host RAM (`--cpu-moe --moe-cache-mib`) | 25.8 tok/s best; Vulkan's staging path gives ~2.3 GB/s where CUDA zero-copy gives 11–12. See `docs/moe-offload-vulkan.md` |
| `q1_0` at 1.06 bpw | garbage from both 2-bit and Q8 sources |
| KV in system RAM (`-nkvo`) | 3.9 tok/s |
| MTP speculation at 64K | 33.4 tok/s vs 47.3 without |
| KV below `q4_0` | not supported by the build |
| 262,144 window | 25 tok/s — 83 MiB past the cliff |

## Big projects

250K tokens is roughly 900 KB of source. Two practical notes: keep the conversation append-only
so the prefix stays cached, and park a context on NVMe with
`tools/qwen-ctx.ps1 -Action save -Name proj.bin` (restore ~0.3 s) instead of re-prefilling.

For interactive coding, 64K is the better default — it is stable at 42–47 tok/s with 1.4 GiB of
headroom, and it does not collapse when you open a browser.

## Measurement traps, all of which produced fake numbers here

- Benchmarking right after writing a 19 GB GGUF gives **8.9 tok/s instead of 46** (page cache
  evicted behind the 11 GiB mmap'd engram).
- Moving `models/` while the server is running invalidates its mapping: **20.4 instead of 42**.
- At 250K, the difference between a 46.6 and a 30 is **150 MiB of VRAM** held by another process.

Any future number should state free VRAM at load, because on this card that *is* the result.

## Samplers and reasoning

- **`repeat_penalty=1.05` is required for long code answers.** With `min_p` alone, a class
  implementation collapsed into `AnyDict, AnyDict, AnyDict...` for 900 tokens.
- **`presence_penalty` is harmful here** — emoji spam and filler ("…vibe-check? Let us know 👋👋👋").
- **Effort and output cap must be paired.** `high` at `n_predict=1024` hits the ceiling mid-thought
  and returns an empty answer.
- **Reasoning effort is a prompt word, not a budget.** The chat template injects
  `Reasoning effort is set to <effort>.` and branches only on `off`; low/high/xhigh measured
  identically (3/6 each, 7,545 / 7,706 / 7,580 tokens). See `tools/reason-eval.py`.

---

# Part 2 — Inkling-500K (archived)

A from-scratch Rust + Vulkan engine, `rust-engine/`, built to answer one question: can this card
hold **500,000 tokens**? It can.

| | |
|---|---|
| 500K window | **15.8–18.3 tok/s** [M] |
| 128K window | **19.76 tok/s** [M] |
| prefill, 64K | 213 tok/s |
| quality at 500K | 6/10 on the 16K fixture (`docs/quality-500k.md`) |

Superseded as a product by Part 1 — Qwen4 at 250K is faster and much better at code — but the
engine is intact and its measurements still stand. The interesting part was never the model: it
was the KV representation, the loop schedule and the sparse attention that made 500K fit in
10 GB at all.

Start here for the story: `docs/breach-500k.md` (what was tried), `docs/ceiling-audit.md` (where
the arithmetic bound actually sits), `docs/quality-500k.md` (what the quality gate said).

Status: **archived**, not deleted. Nothing here is maintained; the numbers are as measured in
2026-11/12 and the binary is rebuildable from source.

---

## Repository map

```
models/qwen4/      the Qwen4 GGUF (gitignored, lives on E: behind a junction)
tools/             serve, ask, ctx save/restore, prune, routing capture, code + reasoning gates
docs/              every measurement, including the failures, the audit, and the archived 500K work
results/raw/       raw artifacts behind each number
build/llama-qwen4/ llama.cpp at 7a7142b (Vulkan) + the MoE routing-capture patch
rust-engine/       the Inkling 500K engine (archived)
```
