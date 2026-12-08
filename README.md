# Qwen4-35B-A3B on a 10 GB GPU

A 35B MoE (3B active) running locally on an RX 6700 (10 GB, 320 GB/s), i7-8700, 16 GB RAM,
Windows + Vulkan. Every number is measured on that machine; raw artifacts are in
`results/raw/qwen/`, and an independent audit of this work is in `docs/audit-independent.md`.

## The honest headline

**What works: `UD-IQ1_S` unpruned at a 65,536-token window — 48 tok/s, correct code, 9/10.**

| config | context | decode | code correct? |
|---|---:|---:|---|
| **UD-IQ1_S unpruned (shipping)** | **65,536** | **48.1 tok/s** | **yes** |
| UD-IQ1_S unpruned | 262,144 | 18–26 tok/s | yes |
| 152-expert prune, routing-ranked | 409,600 | 52.4 tok/s | **no — mangles code** |
| 190-expert prune, routing-ranked | 262,144 | 47.3 tok/s | **no — mangles code** |
| `q1_0` (1.06 bpw, 4.3 GiB experts) | 262,144 | 50.4 tok/s | **no — garbage** |

**50 tok/s at 250K–400K with correct code is not achievable on this card.** The fast
configurations all require pruning experts far enough that code generation breaks. That is the
result of this work, not a missing flag.

## Run it

```powershell
pwsh -File tools\qwen-serve.ps1                    # 65536 window, port 8099 (48 tok/s)
pwsh -File tools\qwen-serve.ps1 -Ctx 262144        # big window, ~18-26 tok/s
```

Chat UI at <http://127.0.0.1:8099>, OpenAI-compatible API at `/v1/chat/completions`. For a remote
machine tunnel rather than expose the port (llama-server has no auth):
`ssh -N -L 8099:localhost:8099 user@<pc-ip>`.

Ask about a file with `python tools\qwen-ask.py --path src\retry.py --question "add a timeout"`.

## What actually governs speed

**A VRAM residency cliff, not kernels.** Decode is ~53 tok/s with experts under ~5 GiB of VRAM and
~26 tok/s above it, and the step is between 73,728 and 81,920 tokens of allocated context
(53.0/54.3 → 25.8/25.7 measured); from 98K to 262K it is flat. Proven with a control: a
deliberately crippled model with 4.32 GiB of experts ran a 262,144 window at 50.4 tok/s, identical
to 64K — same engine, same KV type, only expert bytes differ.

That is why pruning looked attractive. It works for speed, and it fails for code.

## Why pruning is rejected

The mechanism is sound: `tools/prune-experts.py` ranks experts by **measured routing** (11,140
calibration tokens captured through a patch in llama.cpp), drops the rest, and rewrites the GGUF
byte-exactly. Keeping 152 of 256 experts covers **99.8% of routing decisions** (min 98.9% per
layer), and the pruned model chats correctly, writes correct prose, and scores 9/10 on the
retrieval set.

It still mangles code. The control chain that proves it is pruning and not tooling:

| model | email-regex task |
|---|---|
| unpruned parent | `^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$` **correct** |
| rewrite with **zero** pruning (my writer) | **correct** — so the GGUF writer is lossless |
| 152 experts, routing-ranked | `[a-zA0-9.-]`, `[a-zA]{2,}` — **mangled** |
| 190 experts, routing-ranked | `[a-zA0-9.-]` — **mangled** |

Chat, prose and passage retrieval survive a 40% prune. Precise token-level recall — regex
character classes, loop structure, exact identifiers — does not. For extensive coding and UI work
that is disqualifying, so the shipping model keeps all 256 experts.

Below ~1.5 bits the model breaks outright: `q1_0` at 1.06 bpw generates garbage from both the
2-bit file and from Q8_0. Quantization has a floor; there is no bit-width that buys the VRAM back.

## Samplers and reasoning (measured, and they bite)

- **`repeat_penalty≈1.05` is required for long code answers.** With `min_p` alone, a class
  implementation collapsed into `AnyDict, AnyDict, AnyDict…` for 900 tokens. With repeat penalty it
  writes clean code.
- **`presence_penalty` is harmful here.** unsloth recommends 1.5 for these quants; on this box it
  produced emoji spam and filler ("…vibe-check? Let us know 👋👋👋"). It is not used.
- **Effort and output cap must be paired.** `high` at `n_predict=1024` hits the ceiling mid-thought
  and returns an **empty** answer; `off` answers the same problem in 2.2 s vs 27.1 s at `high`.
  The launcher maps `off/low/high/xhigh` → 1024/2048/4096/8192 and defaults to `off`.
- `enable_thinking` and `reasoning_effort` must agree or the template returns HTTP 500.

## Big projects on a 10 GB card

The card cannot hold a whole large repository *and* run fast: correct code needs all 6.89 GiB of
experts, and at a 250K window the KV cache adds ~2.2 GiB, which pushes past the ~9 GiB ceiling and
drops decode from 48 to 18–26 tok/s. Pruning experts to fit breaks code generation (see above), and
moving the KV to system RAM gives 3.9 tok/s. So the workflow is **retrieval, not whole-repo context**:

```powershell
pwsh -File tools\qwen-serve.ps1                       # 65536 window, 48 tok/s
python tools\qwen-ask.py --path src\parser --question "add a timeout to the fetch loop"
python tools\qwen-ask.py --path src --question "..." --max-tokens 60000   # whole module
```

64K tokens is roughly 240 KB of source — a large module or 20–30 files — and `qwen-ask.py` prints
what it skipped so you know what the model did not see. Keep follow-ups in the same conversation so
the prefix stays cached (~2 s per question); park a project context with
`tools\qwen-ctx.ps1 -Action save -Name proj.bin` and restore it later.

For the occasional whole-repo pass, `-Ctx 262144` works and is correct, at ~18–26 tok/s.


Prompt caching is the biggest practical win: loading a 5.7K-token file costs one prefill, then
follow-ups reuse the prefix (~2 s). Keep the conversation append-only; a new chat or an edited
earlier message discards the cache.

Contexts can be parked on NVMe: `tools/qwen-ctx.ps1 -Action save -Name proj.bin`, restore in
~0.3 s for a 5K context.

## What was audited and corrected

`docs/audit-independent.md` re-derived every claim above from artifacts and found real problems in
an earlier draft of this README: a 16K quality score was being presented as if it validated a
400K window; the 400K number came from a 32-token burst while a real session ran 45.5–47.9; the
expert byte count was wrong; and several measurements lacked artifacts. Those are fixed here — the
table above only contains numbers with raw evidence, and the pruning result is reported as a
failure for code rather than as a 53 tok/s win.

## The other path: Inkling at 500K

`rust-engine/` is a from-scratch Rust + Vulkan engine that holds **500,000 tokens on this same
card** — 6/10 quality at 5–13 tok/s at 500K, 9/10 at 13–22 tok/s at 128K. Use it when half a
million tokens matters more than speed. Details in `docs/quality-500k.md` and
`docs/ceiling-audit.md`.

## Repository map

```
models/qwen4/      the GGUF (gitignored)
tools/             serve, ask, ctx save/restore, prune, routing capture, QA harness
docs/              every measurement, including the failures and the audit
results/raw/qwen/  raw artifacts behind each number
build/llama-qwen4/ llama.cpp at 7a7142b (Vulkan) + the MoE routing-capture patch
rust-engine/       the Inkling 500K engine
```
