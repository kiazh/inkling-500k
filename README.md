# Qwen4-35B-A3B on a 10 GB GPU

A 35B MoE (3B active) running locally on an RX 6700 (10 GB, 320 GB/s), i7-8700, 16 GB RAM,
Windows + Vulkan. Raw artifacts are in `results/raw/qwen/`; the independent audit that found
errors in an earlier draft is in `docs/audit-independent.md`.

## Headline

**250,112-token window, 43.5-46.9 tok/s, correct code.** 208 of 256 experts, selected by
router-column norm, on an unmodified 1.56 bpw quant.

| config | context | decode | code gate |
|---|---:|---:|---:|
| **norm208 (shipping)** | **250,112** | **43.5-46.9** | **7/8** |
| unpruned 256 | 250,000 | 25.1 | 7/8 |
| norm208 | 65,536 | 47.3 | 7/8 |
| norm152 | 250,000 | 47.0 | not gated |
| prose-routed 208 | 250,000 | 25-27 | **4/8** |
| prose-routed 224 | 16,384 | 47.1 | **4/8** |
| prose-routed 240 | 16,384 | 45.3 | **4/8** |

Removing 48 experts selected by router norm is **1.86x faster than the unpruned model at the same
window with no measurable code loss**. The same 48 removed by measured routing usage destroys code.

The 50 tok/s target is not met: the ceiling for any expert count at 250K on this card is ~47.

## Run it

```powershell
pwsh -File tools\qwen-serve.ps1                      # 250,112 window, port 8099
pwsh -File tools\qwen-serve.ps1 -Ctx 65536           # shorter window, same speed
```

Chat UI at <http://127.0.0.1:8099>, OpenAI-compatible API at `/v1/chat/completions`. For remote
access tunnel rather than expose the port (there is no auth):
`ssh -N -L 8099:localhost:8099 user@<pc-ip>`.

Ask about files with `python tools\qwen-ask.py --path src\retry.py --question "add a timeout"`.

## Which experts to keep: router norm, not usage

The obvious approach is to rank experts by how often the model routes to them (REAP-style). It
was built, measured, and it is **worse than useless here** - it is actively harmful.

The control that proved it: keep 224 experts, but choose them two ways.

| 224 experts chosen by | code gate |
|---|---:|
| router-column norm | **7/8** (identical to the unpruned parent) |
| measured routing usage | **4/8** |

Usage ranking is dominated by generic prose experts because they fire on every sentence. Those
crowd out the specialists, and the specialists are what writes correct code. Router norm selects
for strong, specific experts instead, which happens to be what code needs.

The routing data itself is sound - 11,140 calibration tokens captured through a patch in
llama.cpp, keeping 152 experts covers 99.8% of routing decisions - it is simply the wrong
criterion for this decision. Details in `tools/moe-routing.py`.

## How quality is measured

Retrieval Q&A cannot see this damage. A pruned model scored 9/10 on passage retrieval while
writing `[a-zA0-9.-]` instead of `[a-zA-Z0-9.-]`. So the gate is now **executable**:
`tools/code-eval.py` asks for eight functions, extracts the code, and runs it against hidden
tests - email validation, merge, palindrome, brackets, LRU cache, binary search, flatten, Roman
numerals. A mangled character class fails a test.

One caveat, stated plainly: the `lru` task fails on every build including the unpruned parent,
because the test demands `None` for a missing key and most implementations raise. Treat 7/8 as
the effective ceiling, not as a model defect.

The control chain that isolates pruning from tooling:

| model | email-regex task |
|---|---|
| unpruned parent | correct |
| rewrite with zero pruning (same writer) | correct - so the GGUF writer is lossless |
| 208 experts, norm-ranked | correct |
| 208/224/240 experts, usage-ranked | mangled |

## What governs speed

**VRAM residency, and a ubatch discontinuity.**

Weights must fit in ~9.4 GiB. Unpruned, the model needs 8,553 MiB of weights plus 1,718 MiB of
KV at 250K, which overflows and halves decode from ~47 to 25. Dropping 48 experts frees
1,419 MiB and lands back on the fast branch.

The discontinuity is sharp and worth knowing: with 208 experts at 250K, `-ub 256` gives 46.6
tok/s and `-ub 128` gives 23.3. Same model, same window, half the speed. The smaller ubatch
changes how the scheduler splits the graph, not the memory footprint. Larger is better here.

Also measured, all flat: `-t 6/8/12` (46.0/46.0/45.3), `-ub 512` (45.3), `-b 2048` (46.9).
The 250K ceiling is ~47 for 152, 204 and 208 experts alike, so it is not expert bytes that bind
at this end - it is the per-token base cost.

**Measurement trap:** do not benchmark right after writing a 19 GB GGUF. It evicts the page cache
behind the 11 GiB memory-mapped engram table and decode reads 8-9 tok/s instead of 46 until the
cache warms. Three separate runs were corrupted this way before it was caught.

## Samplers and reasoning

- **`repeat_penalty=1.05` is required for long code answers.** With `min_p` alone, a class
  implementation collapsed into `AnyDict, AnyDict, AnyDict...` for 900 tokens.
- **`presence_penalty` is harmful here.** unsloth recommends 1.5 for these quants; on this box it
  produced emoji spam and filler ("...vibe-check? Let us know"). It is not used.
- **Effort and output cap must be paired.** `high` at `n_predict=1024` hits the ceiling mid-thought
  and returns an empty answer. The launcher maps `off/low/high/xhigh` to 1024/2048/4096/8192 and
  defaults to `off`.
- `enable_thinking` and `reasoning_effort` must agree or the template returns HTTP 500.

## Big projects

250K tokens is roughly 900 KB of source - a whole mid-sized repo. Two practical notes:

- Keep the conversation append-only so the prefix stays cached; a reloaded 250K context is not
  cheap to prefill.
- Park a context on NVMe with `tools/qwen-ctx.ps1 -Action save -Name proj.bin` and restore in
  ~0.3 s instead of re-prefilling.

## What did not work

| attempt | result |
|---|---|
| usage-ranked pruning (REAP-style) | 4/8 code - the ranking, not the count, was the problem |
| `q1_0` at 1.06 bpw | garbage from both 2-bit and Q8 sources |
| KV in system RAM (`-nkvo`) | 3.9 tok/s |
| MTP speculation at 64K | 33.4 tok/s vs 47.3 without |
| KV below `q4_0` | not supported by the build |
| 262,144 window | 25 tok/s - 83 MiB over the cliff |

## Still open

50 tok/s at 250K needs ~1.5 ms/token off a 21-22 ms token. The remaining lever I have not tried
is compressing the QSA indexer cache (343 MiB at 250K), which is independent of the main KV type.
That is a llama.cpp change, not a flag.

## Repository map

```
models/qwen4/      norm208 GGUF (gitignored) + the unpruned IQ1_S parent
tools/             serve, ask, ctx save/restore, prune, routing capture, code gate
docs/              measurements, including failures and the independent audit
results/raw/qwen/  raw artifacts behind each number
build/llama-qwen4/ llama.cpp at 7a7142b (Vulkan) + the MoE routing-capture patch
rust-engine/       the Inkling 500K engine
```
