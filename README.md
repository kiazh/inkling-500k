# tokenmaxxing — local inference on a 10 GB card

![Before/after decode race: pruned model on stock flags vs the tuned moe-cache profile](docs/img/showcase.gif)

*Race terms, precisely:* **Before** = stock llama.cpp at this window with a loaded desktop —
the allocation spills and decode collapses to **11 tok/s** (11.9 measured; the 11.9–13.7 spill
cluster in `docs/sub-8500-wall.md`). For reference on a clean desktop the same stock binary
measures 32.8 tok/s (f16 KV defaults) to 35.4 tok/s (experts offloaded to RAM, 5,500 MiB cache),
and the unpruned 256-expert file spills at 25.1 tok/s (`docs/moe-offload-vulkan.md`).
**After** = Frugal moe-cache profile below (**90 tok/s live**, rounded from 89.1; 7,999 MiB,
84.5 tok/s in the clean benchmark ladder). Same machine, same 250,112 window, same prompt class.

Two projects live here. **Qwen4-35B-A3B** is the active one: a 35B MoE (3B active) at a
250K window on an RX 6700 (10 GB), i7-11700KF, 32 GB DDR4, Windows + Vulkan.
**Inkling-500K** is archived: a from-scratch Rust + Vulkan engine that held 500,000 tokens on
the same card.

Raw artifacts for every number are in `results/raw/`; `docs/sub-8500-wall.md` is the full
measurement history behind Part 1, including the corrections.

---

# Part 1 — Qwen4-35B-A3B (active)

## Headline

**208 of 256 experts, selected by router-column norm, on an unmodified 1.56 bpw quant.
250,112-token window. Code gate 7/8**, identical to the unpruned parent.

Three shipping modes, all at 250,112 context, `q4_0` KV, MTP speculation, measured on this box:

| mode | model VRAM | code tok/s | use it when |
|---|---:|---:|---|
| `-Lite` | **7,492 MiB** | **69.8** | this desktop is busy (e.g. Steam Remote) |
| `-Frugal` | **7,999 MiB** | **84.5** | normal desktop use — the default recommendation |
| `-Max` | 8,415 MiB | 92.5 | hosting for another machine; this PC’s display doesn’t matter |

Prose runs lower than code on every mode because MTP draft acceptance is content-dependent
(~84% per draft token on code-edit tasks, ~30–55% on prose at temp 0.2, ~10–30% at temp 0.8+):
measured prose is 49.4 tok/s on Lite with the explain-after-code prompt. Set **temperature 0.2
and thinking off** in your client for code work; the chat UI’s own sampling defaults override the
server’s and are the single biggest cause of “slow chat” here.

## Run it

```powershell
pwsh -File tools\qwen-serve.ps1 -Frugal   # 7,999 MiB, ~84.5 tok/s code, port 8099
pwsh -File tools\qwen-serve.ps1 -Lite     # 7,492 MiB, ~69.8 tok/s code
pwsh -File tools\qwen-serve.ps1 -Max      # 8,415 MiB, ~92.5 tok/s code (hosting)
```

Chat UI at <http://127.0.0.1:8099>, OpenAI-compatible API at `/v1/chat/completions`.
Stop with `Get-Process llama-server | Stop-Process`.

Hosting for another machine (laptop via LAN — this box’s tailnet is currently down, LAN worked):

```powershell
pwsh -File tools\qwen-serve.ps1 -Max -Bind 192.168.0.179 -ApiKey <secret> -Ctx 250000 -NoAdaptCtx
# then on the other machine: base_url=http://192.168.0.179:8099/v1  api_key=<secret>
```

The launcher refuses non-loopback binds without `-ApiKey`. If the other machine gets
“connection refused”, allow `llama-server.exe` through Windows Firewall on Private networks.

## How we got here

### 1. Keep experts by router norm, not by usage

Ranking experts by measured routing frequency (REAP-style) was built and measured first — and is
actively harmful: generic prose experts fire on every sentence and crowd out the code specialists.

| 224 experts chosen by | code gate |
|---|---:|
| router-column norm | **7/8** (= unpruned parent) |
| measured routing usage | **4/8** |

208 experts by router norm is the shipping model (`models/qwen4/Qwen4-35B-A3B-IQ1S-norm208.gguf`,
18.43 GB on E: behind a junction). 204/200/196 all measure 6/8. The routing capture itself is
sound (11,140 tokens; 152 experts cover 99.8% of decisions — `tools/moe-routing.py`); it is just
the wrong criterion for this decision.

### 2. The VRAM budget is the desktop, and it moves

The all-GPU 250K configuration needs ~9,450 MiB. The card has 10,224. What remains for the model
is whatever the desktop isn’t holding — and dwm alone measured anywhere from 660 to 2,017 MiB
across one day (more windows, Steam Remote presenting the desktop). Three separate “hardware
cliffs” in this project’s history turned out to be desktop drift during a measurement.

Two consequences baked into the launcher:

- **Adaptive context** for the classic profile: measure free VRAM at startup and shrink `-c` to
  the largest 4096 multiple that fits, instead of spilling. (The moe-cache modes size their cache
  instead; `-NoAdaptCtx` forces the full 250,112.)
- **Never trust the driver counter alone.** It swings ±200–600 MiB between runs and counts
  reservations, not residency. llama.cpp’s own `-v` buffer lines are the trustworthy accounting.

### 3. Speculation is where 80+ tok/s comes from

Stock decode at 250K is 33–47 tok/s. MTP depth 4–6 (the `blk.40.nextn.*` tensors already in the
GGUF, no extra file) verifies 5–7 tokens per pass:

| mode | tokens/pass (code) | code tok/s |
|---|---:|---:|
| no speculation | 1 | 33.2 |
| MTP d4, all-GPU | 4.71 | 81.7 |
| MTP d6, moe-cache | 5.86 | 84.5–92.5 |

Greedy output is byte-identical with and without speculation (verified by hash). Depth 8
collapses (9 verify rows fall off the 1–8-token fusion path); depth 2 wastes acceptance.
Basalt’s DFlash2 drafter was not taken: it needs a separate ~0.8 GB model.

### 4. Three code changes in the shipped binary

`build/llama-qwen4/build-vulkan/bin/llama-server.exe` is built from the `llama-fuse` worktree
(base `7a7142b`, rebuild with `tools/build-fuse.ps1`; previous binary kept as
`llama-server.exe.bak-nofuse`):

1. **sigmaSd’s qwen4exp Vulkan fusions** (llama.cpp #34187): hyper-connection mix fused per layer,
   delta-net state written in place, GDN prologue+output-norm inside the scan shader.
   Cherry-picks cleanly onto this base; worth −291 MiB of buffers and up to ~16% decode.
2. **Device-local-first for large allocations** (`ggml_vk_create_buffer_device`): above 512 MiB,
   request `eDeviceLocal` first instead of preferring host-visible. Host-visible allocations are
   legally demotable by WDDM to system memory in 1 GiB blocks, which produced the project’s
   signature mid-session collapses to ~13 tok/s at unchanged flags.
3. **Row-batched IQ1_S dot (`GGML_IQ1S_1XN=1`)**: unpacks each expert once and applies it to up
   to 5 verify rows. Bit-exact vs stock (0 ULP, 1310/1310 backend-op tests), +3–4% end-to-end
   in paired A/B. Also in the binary, off by default: Bantam’s moe-cache prefetch patch (gate
   relaxed 4→16 rows; measured no gain here).

Plus stream-K matmuls (`GGML_VK_FORCE_STREAM_K=1`, −7% pass time at cache 4000) and
`--no-warmup` (warmup alone retains +238 MiB of reserve buffers).

### 5. Per-expert residency beats whole-layer offload

The long detour: `--cpu-moe` (all experts in RAM, GPU cache) measured 9.6–25.8 tok/s in early
tests — because it was run unpinned (mmap) with a zero CPU share. The working shape, measured
step by step at 250,112 ctx:

| step | MiB | code tok/s |
|---|---:|---:|
| moe-cache 3000, CPU share 0.25, unpinned draft layer | 7,060 | 58.2 |
| cache 3584, share 0.25 | 7,647 | 67.8 |
| + draft layer (`blk.40`) pinned on GPU | 7,999 | 76.2 |
| + CPU share 0 (GPU computes and uploads misses) | 7,999 | 83.8 |
| + stream-K | **7,999** | **84.5** |
| cache 4000, same flags | 8,415 | 92.5 |

Whole-layer offload (`-ncmoe`) remains the fallback mental model: ~135 MiB and ~1.3–2.5 tok/s
per layer in the resident regime, flat until ~12 layers then collapsing as the CPU block becomes
the critical path for every token position. Per-expert residency dominates it per byte
(Ostinato measures 2.2–8.5× fewer cold routes at matched bytes) because the GPU and CPU no longer
take turns per layer.

### 6. What 90–100 at sub-8,000 would take

Not reachable with this build’s flags and kernels — proof in `docs/sub-8500-wall.md`:

- Best pass at 7,999 MiB: 68.9 ms for 5.86 tokens. GPU busy ≈40 ms (Vulkan perf logger);
  the other ~29 ms is host: per-layer moe-cache `synchronize` + slot-map upload (40 layers/pass),
  miss uploads, six sequential draft steps, sampler, split planning.
- Every cheap lever measured ~0 or negative: prefetch, nodes-per-submit, poll, no-perf,
  threads 4/16, top-k=1, p-min, temp 0, depth 5/7/8, ngram+MTP combined, graphics queue.
- KV density is closed: q2_0 scored 6/8 on CPU and **1/8 on Vulkan** (the FA q2_0 path lacks
  `dequant_transpose` and produces garbage); indexer-only q2_0 saves 190 MiB but costs 7% speed.

The remaining lever is the upstream in-graph moe-cache design (llama.cpp #33963, CUDA-only
today): move lookup/plan/fill into the graph so there is no per-layer host drain. That is a
multi-day Vulkan kernel port, scoped in the docs, not a flag.

## How quality is measured

Retrieval Q&A cannot see pruning damage: a pruned model scored 9/10 on passage retrieval while
writing `[a-zA0-9.-]` instead of `[a-zA-Z0-9.-]`. So the gate is **executable**:
`tools/code-eval.py` asks for eight functions, extracts the code, and runs it against hidden tests.

Caveats, stated plainly: `lru` fails on every build including the unpruned parent (the test
demands `None` for a missing key; most implementations raise), and `palindrome` is flaky at
temp 0.2 (passed 7/8 runs intermittently). Treat **7/8 as the ceiling** and 6/8 with only those
two failing as equivalent.

## Samplers and reasoning

- **`repeat_penalty=1.05` is required for long code answers.** With `min_p` alone, a class
  implementation collapsed into `AnyDict, AnyDict, AnyDict...` for 900 tokens.
- **`presence_penalty` is harmful here** — emoji spam and filler ("…vibe-check? Let us know 👋👋👋").
- **Effort and output cap must be paired.** `high` at `n_predict=1024` hits the ceiling mid-thought
  and returns an empty answer.
- **Reasoning effort is a prompt word, not a budget.** The chat template injects
  `Reasoning effort is set to <effort>.` and branches only on `off`; low/high/xhigh measured
  identically. See `tools/reason-eval.py`.
- **Temperature drives acceptance.** At temp 0.8 prose draft acceptance falls to ~0.2–0.5 and
  decode drops to 20–45 tok/s on *any* mode below, independent of VRAM. Code at temp 0.2 is the
  fast path.

## What did not work

| attempt | result |
|---|---|
| usage-ranked pruning | 4/8 — ranking, not count, was the problem |
| whole-layer offload past ~12 layers | falls to ~12 tok/s (contaminated sweeps first misread this as 2.5 tok/s/layer) |
| host KV (`-nkvo`) without Bantam patch 05 | 3.9 tok/s; 33–47 with it — CPU gather + staged upload per layer |
| moe-cache unpinned / CPU-share > 0 / no draft-layer pin | 9.6–67.8 tok/s (see ladder above) |
| forced tiled mul_mat_id (`GGML_CPU_TILED_MM_FORCE=1`) | 44.5 tok/s — repack beats reuse at multiplicity ~1.5 |
| row-batched IQ1_S kernel, first version | bit-exact but +1% (later paired A/B: +3–4%, shipped) |
| q2_0 KV (full) | 6/8 on CPU gate; **1/8 on Vulkan** (broken FA path) |
| indexer-only q2_0 | −190 MiB but −7% speed |
| `-ub 128` | −117 MiB, −8 tok/s |
| MTP depth 8 | collapse to 36–44 tok/s (9 verify rows) |
| ngram + MTP combined | 62.2 tok/s — long drafts slow the pass more than they add |
| `--fit on` | aborts with explicit `-ngl` |
| prefetch (Bantam 03) | 0% even with its ≤4-row gate relaxed to 16 |

## Measurement traps (all produced fake numbers here)

- Benchmarking right after a long build or repeated loads: **5× low** (heat-soaked CPU).
  Let the machine settle ~10 s between loads; never benchmark immediately after building.
- The driver VRAM counter is not residency: it reported 9,167 MiB for a 36K config and
  8,743 MiB for 73K in the same session. Use llama.cpp’s `-v` buffer lines.
- `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM` was misspelled (`_VMEM`) in every script for a day, so
  “host-visible off” measurements were actually cliff artifacts. Host-visible is **on** in all
  shipped modes.
- Warmup retains +238 MiB of reserve buffers. `--no-warmup` is load-bearing at these budgets.
- Moving `models/` under a running server invalidates its mapping (**20.4 instead of 42**).
- Benchmarking right after writing a 19 GB GGUF gives 8.9 instead of 46 tok/s (page cache
  evicted behind the 11 GiB mmap’d PLE table).

## Big projects

250,112 tokens is roughly 900 KB of source. Keep conversations append-only so the prefix stays
cached, and park a context on NVMe with `tools/qwen-ctx.ps1 -Action save -Name proj.bin`
(restore ~0.3 s) instead of re-prefilling. The window costs memory, not speed — what costs speed
is who else is using the GPU while it runs.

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
models/qwen4/        the Qwen4 GGUF (gitignored, lives on E: behind a junction)
tools/               qwen-serve.ps1 (Lite/Frugal/Max modes), code-eval.py gate,
                     prune/routing tools, build-fuse.ps1, make-stream-race.py + showcase.json
docs/                sub-8500-wall.md (full measurement history), engine surveys,
                     methodology harvests, and the archived 500K work
results/raw/         raw artifacts behind each number
build/llama-qwen4/   llama.cpp at 7a7142b + Bantam patches 04/05; the shipped binary is the
                     fused build (previous binary kept as llama-server.exe.bak-nofuse)
llama-fuse worktree  C:\Users\kiash\llama-fuse — fusions + device-local-first + 1xN kernel +
                     moe-cache prefetch patch; rebuild with tools/build-fuse.ps1
rust-engine/         the Inkling 500K engine (archived)
```
