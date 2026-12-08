# Qwen4-35B-A3B at 400K context on a 10 GB GPU

A 35B-parameter MoE (3B active) running locally at **53 tok/s with a 409,600-token window** on an
RX 6700 (10 GB, 320 GB/s), i7-8700, 16 GB RAM, Windows + Vulkan. Every number here is measured on
that machine; artifacts live under `results/raw/qwen/`.

| | |
|---|---|
| **Model** | `Qwen4-35B-A3B-IQ1S-pruned152.gguf` — 152 of 256 experts, 5.11 GiB |
| **Context** | 409,600 tokens |
| **Decode** | **53.3 tok/s** (54 at 64K) |
| **Quality** | **8/10** on a 10-question reading-comprehension set at a 512-token answer budget |
| **Prefill** | ~57 tok/s at this window, ~338 tok/s below 74K |
| **Footprint** | 5.11 GiB experts + 1.69 GiB weights + ~2.7 GiB q4_0 KV |

## Run it

```powershell
pwsh -File tools\qwen-serve.ps1          # 409600 window, port 8099
```

- Chat UI: <http://127.0.0.1:8099>
- API: `POST http://127.0.0.1:8099/v1/chat/completions` (OpenAI-compatible)

Ask about a file or a directory — it packs real file contents into the window and tells you what it
skipped:

```powershell
python tools\qwen-ask.py --path src\retry.py --question "add a timeout parameter"
```

To use it from another machine, tunnel rather than exposing the port (llama-server has no auth):

```bash
ssh -N -L 8099:localhost:8099 user@<pc-lan-ip>   # then http://localhost:8099
```

## Using it well

**Latency is dominated by two things, both controllable.** A coding question returns in ~3 s;
a paragraph in ~3 s. Prefill of your prompt is ~350 ms, so the wait is almost entirely generation.

**Keep the context stable and append-only.** A follow-up in the same chat reuses the prefix and
answers in ~2 s; opening a new chat, editing an earlier message or reordering turns discards the
cache and pays a fresh prefill.

**Park contexts instead of re-prefilling.** Validated: a 5,002-token context saves to 224 MB on
NVMe in **307 ms** and restores in **316 ms**, after which requests are ~0.1 s.

```powershell
pwsh -File tools\qwen-ctx.ps1 -Action save    -Name proj-a.bin
pwsh -File tools\qwen-ctx.ps1 -Action restore -Name proj-a.bin
```

**Reasoning effort — the pair matters.** `(enable_thinking, reasoning_effort)` must agree or the
template returns HTTP 500. Default is no thinking; escalate deliberately:

```python
{"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}   # default, ~2 s
{"chat_template_kwargs": {"enable_thinking": True,  "reasoning_effort": "high"}}  # hard problems
```

Same problem, same correct answer, measured: `off` **2.2 s** / 86 tokens, `low` 7.9 s, `high`
27.1 s. Effort is not monotonic in this build, and a too-small output cap truncates `high`
mid-thought and returns an **empty** answer — the launcher now maps `off/low/high/xhigh` to
1024/2048/4096/8192 tokens so a level can never strangle itself.

**The samplers are mandatory, not optional.** On `UD-IQ1_S` and below the model loops without
`min_p=0.01` and `presence_penalty=1.5`. Without them a paragraph came back as "a combination of
chemistry and chemistry... the ocean has its water from the water". Both are server defaults now.

## What made it fast — the findings

**1. The bottleneck was VRAM residency, not kernels.** Decode halved between 73,728 and 81,920
tokens of allocated context (53 → 26 tok/s) and was flat from 98K to 262K. Proof it was residency:
a deliberately crippled model with 4.32 GiB of experts ran a 262,144 window at **51.6 tok/s**,
identical to 64K — same engine, same KV type, only expert bytes differ.

**2. So: prune experts, don't shrink bits.** At a 400K window the budget is
`~9.0 GiB usable − 1.69 weights − ~2.7 KV ≈ 4.6 GiB` of experts. `tools/prune-experts.py` ranks
each expert by its router-column norm, drops the weakest, and rewrites the GGUF — expert stacks are
sliced over their contiguous byte range (nothing is dequantized), router columns and `expert_count`
are rewritten, and the engram is carried over. One pass is ~2 minutes.

| model | experts | context | quality | decode |
|---|---:|---:|---:|---:|
| **pruned152** (shipping) | 5.11 GiB | 409,600 | 8/10 | **53.3** |
| pruned208 (removed) | 5.94 GiB | 262,144 | 9/10 | 53.1 |
| UD-IQ1_S unpruned | 6.89 GiB | 98K max | 9/10 | 26.0 |
| q1_0 @ 1.06 bpw | 4.32 GiB | — | loops | 51.6 |

**3. Below ~1.5 bits the model breaks.** `q1_0` at 1.06 bpw generates garbage whether it is built
from the 2-bit file or from Q8_0 — "the city of the city of the city of...". Bit-width has a floor;
pruning is how you buy VRAM without crossing it.

**4. Speculation and pruning don't compose.** MTP helps the unpruned model (26.6 → 42.1 tok/s on
copy-heavy text at depth 2) but *hurts* the pruned one (53 → 29/41), because its draft KV cache
adds ~0.49 GiB and pushes the footprint back over the threshold. The launcher disables it on pruned
models.

**5. Prompt caching is the biggest practical win**, not a kernel: 17 s to load a 5.7K-token file,
then **1.7 s** per follow-up with 5,414 of 5,670 tokens served from cache.

**Dead ends, all measured:** seven Vulkan env knobs (17.6–19.2 tok/s, noise), `-ub 128/64`,
`--load-mode mmap --lazy-mode on` (25.9), 128K+q8_0 (25.7), `ngram-mod` at depth 8 (24.9), chunked
prefill without `--cache-reuse` (8.3 tok/s), `ncmoe` (22.5/16.4 — worse), HIP/ROCm and
ik_llama.cpp (CUDA-only; its own README says Vulkan is slower). Two long prefill dispatches wedged
the Vulkan device; `TdrDelay=60` did **not** fix it.

## The other path: Inkling at 500K

`rust-engine/` is a from-scratch Rust + Vulkan engine that holds **500,000 tokens on the same
10 GB card** — a different, larger-context tradeoff: 6/10 quality at 5–13 tok/s at 500K, and 9/10
at 13–22 tok/s at 128K. Use it when half a million tokens matters more than speed; use Qwen4 above
for everything else. Details in `docs/quality-500k.md` and `docs/ceiling-audit.md`.

## Repository map

```
models/qwen4/      the GGUF (gitignored; rebuild with tools/prune-experts.py)
tools/             serve, ask, ctx save/restore, prune, QA harness, watchdogs
docs/              every measurement, including the failures
results/raw/qwen/  raw artifacts behind each number
build/llama-qwen4/ llama.cpp at 7a7142b, Vulkan (first commit that loads qwen4exp)
rust-engine/       the Inkling 500K engine
```

Start here: `docs/qwen4-speed-status.md` (the VRAM cliff and how it was proven),
`docs/gpu-tdr-and-prefill.md` (device losses), `docs/github-qwen4-speed.md` and
`docs/research-qwen4-speed.md` (what other engines/people do).
