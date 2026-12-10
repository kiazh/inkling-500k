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
**250,112-token window. 79 tok/s prose, 89-115 on code tasks. Code gate 7/8**, identical to the
unpruned parent.

| condition | window | decode |
|---|---:|---:|
| desktop clear | 250,112 | **78.7-85.2** |
| Discord + Chrome open | ~160K (chosen automatically) | **80.9-81.7** |
| same, code-editing prompts | any | **89-115** |
| speculation off for comparison | 250,112 | 63.2-63.6 |

The window adapts to free VRAM at startup, so decode stays high either way and only the window
changes. Before that, a loaded desktop produced **14-31 tok/s** because the experts spilled; now it
shrinks the context to what fits (`adapt : 9057 MiB free -> ctx 155648`).

**Those figures are at `temperature 0`.** The chat UI samples at 0.8, and speculation gains depend on
model confidence, so at `temp 0.8` the same machine measures:

| temp 0.8 | decode |
|---|---:|
| no speculation | 61.3-62.3 |
| MTP depth 4 | 63.5-77.1 (acceptance varies per request) |
| MTP depth 4 + `--spec-draft-p-min 0.5` | 57.1-59.5 (worse - bails too eagerly) |

So **~61-77 is the realistic range at normal sampling**, and 79-85 only at greedy. `p-min` was
tested and rejected.

The third row is not a smaller window or a different build. It is the **same configuration**
with ~2 GB of VRAM held by other apps, which pushes the experts off the fast branch. Measured
during decode: 10,208 of 10,224 MiB in use, with `dwm` 1,032, Chrome 550, Discord 295 and
Wallpaper Engine 139. Dropping just Wallpaper Engine (435 MiB in total) moves the same command
from 41 to **62–64 tok/s**, because the model's allocation goes from 9,073 to 9,556 MiB.

**So the operating rule is: close GPU-heavy apps before serving at 250K.** With them closed the
model needs 9,556 MiB and gets it. This is the single largest determinant of speed here — larger
than expert count, KV type, ubatch, or threads, all of which were swept.

## Run it

```powershell
pwsh -File tools\qwen-serve.ps1                      # 250,112 window, port 8099
```

Close GPU-heavy apps first — a browser with many tabs, Discord, Wallpaper Engine. With them open
the same command runs at ~30 tok/s instead of ~64; that is the whole difference. 64K is the
fallback when you need the desktop back: `-Ctx 65536`.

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

**VRAM residency, and a ubatch discontinuity.**

- The 250K configuration needs **~9,550 MiB**, measured as llama-server's dedicated allocation
  during decode (9,556 MiB). On a 10,224 MiB card that leaves **~670 MiB for everything else** —
  which is why a wallpaper engine alone (435 MiB) is enough to cost 20 tok/s.
- `llama.cpp` prints **9,425 MiB free** at load, but that figure is captured at process start and
  does not stop other apps growing afterwards. What matters is the allocation *during* decode.
- `-ub 256` vs `-ub 128` is **46.6 vs 23.3 tok/s at 250K on identical memory**. The smaller
  ubatch changes how the scheduler splits the graph. Larger is better here.

A per-op profile (`GGML_VK_PERF_LOGGER`) shows the token is neither bandwidth-bound nor
compute-bound: ~500 dispatches of 4–110 µs each, at 200–700 GFLOPS on a ~10 TFLOPS card. The
largest single items are the GDN projections (3.4 ms/token over 30 layers) and the **output
head** (2.06 ms/token for a 248,320-row vocabulary).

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

250,112 tokens is roughly 900 KB of source. Two practical notes: keep the conversation
append-only so the prefix stays cached, and park a context on NVMe with
`tools/qwen-ctx.ps1 -Action save -Name proj.bin` (restore ~0.3 s) instead of re-prefilling.

The window costs memory, not speed: 1.7 GiB of KV at 250K versus 0.45 GiB at 64K. What actually
halves decode is not the window but who else is using the GPU while it runs.

For interactive coding, 64K is the better default — it is stable at 42–47 tok/s with 1.4 GiB of
headroom, and it does not collapse when you open a browser.

## Measurement traps, all of which produced fake numbers here

- Benchmarking right after writing a 19 GB GGUF gives **8.9 tok/s instead of 46** (page cache
  evicted behind the 11 GiB mmap'd engram).
- Moving `models/` while the server is running invalidates its mapping: **20.4 instead of 42**.
- **At 250K the difference between 64 and 30 tok/s is 2 GB of VRAM held by other apps** (a browser,
  Discord, Wallpaper Engine, and a desktop window manager that reached 1,032 MiB). Three separate
  bisections of a "hardware cliff" turned out to be measuring whatever the desktop was holding at
  the time.

Any future number should state free VRAM *during* decode, because on this card that is the result.

## Speculative decoding, harvested from Basalt

`--spec-type draft-mtp` uses the six `blk.40.nextn.*` tensors already inside the model, so it costs
no extra file. Swept at the 250K window, temperature 0, 300-token completion:

| MTP depth | prose tok/s |
|---:|---:|
| off | 63.2–63.6 |
| 2 | 68.9 |
| **4** | **78.7–83.2** |
| 6 | 65.3–65.9 |
| 8 | 39.9 |

The depth matters more than the on/off. At 8 the drafter proposes sequences the target rejects, and
the wasted draft passes cost more than they save. On **code-editing prompts** the same depth-4
setting reaches 89–115 tok/s, because the answer re-emits code the model was just given and drafts
are accepted almost every time — the shape Basalt reports (1.42× general, up to 3.45× structured).
We reproduce it at ~1.24× prose and ~1.5× code.

Quality is unchanged: the target verifies every draft, so output is identical to non-speculative
decoding, and the gate stays 7/8.

Not taken: Basalt's **DFlash2** drafter, which this build also supports (`--spec-type draft-dflash2`).
It needs a separate ~0.8 GB model and the card only has ~670 MiB spare once the experts are resident;
it would have to be quantized first. `nextn` MTP is free in comparison.

Also not taken, and for good reason: tiering/prefetch (the model fits), per-chip autotuning (done
by hand — the `-ub` sweep), and `--load-mode dio`/`mlock` (measured, 63–64 tok/s either way).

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
