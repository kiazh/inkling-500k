# tokenmaxxing — local inference on a 10 GB card

![Before/after decode race: stock flags vs the tuned moe-cache profile](docs/img/showcase.gif)

*Race terms, precisely:* **Before** = stock llama.cpp at this window with a loaded desktop —
the allocation spills and decode collapses to **11 tok/s** (11.9 measured; 32.8–35.4 on a clean
desktop). **After** = the tuned Frugal moe-cache profile (**90 tok/s**, rounded from 89.1,
7,999 MiB) measured on the since-retired router-norm-pruned model; the now-shipping abliterated
model measures 76.7 tok/s sustained in the same profile (see below). Same machine, same
250,112-token window throughout.

**Qwen4-35B-A3B** on an RX 6700 (10 GB), i7-11700KF, Windows + Vulkan. Everything below is
measured on this box; raw artifacts live in `results/raw/`, the full history in
`docs/sub-8500-wall.md` and `docs/autonomous-log.md`.

---

## Current shipping configuration

| | |
|---|---|
| Model | abliterated UD-IQ1_S, **unpruned 256 experts** (huihui-ai shards, `E:\models-ablit\unsloth\UD-IQ1_S\`) |
| Window | 250,112 tokens allocated |
| Profile | Frugal: moe-cache 3,584 MiB, pinned host experts, CPU share 0, draft layer on GPU, stream-K, `--no-warmup` |
| Speculation | MTP depth 6, target ubatch 256, draft ubatch 16 (baseline; see depth notes) |
| KV | q4_0 target + draft |
| VRAM | 7,999 MiB target profile (driver-counter reads vary ±200–600 MiB / desktop state) |
| Speed | **76.7 tok/s** sustained code (400-token profile, loaded desktop); 85+ on short/copy-style prompts |
| Quality gate | **8/8 once** on the fixed executable gate; palindrome is borderline in the base abliterated weights (see below) |

Why this model can do 250K at all: 30 of 40 layers are gated-delta-net (linear attention) with a
fixed 71 MiB recurrent state independent of context length, only 10 layers carry a KV cache, and
the 11 GiB PLE n-gram table is read as a CPU mmap (~72 bytes/token) and never touches VRAM.
Decode time is essentially flat from 16K to 250K context positions in our measurements —
context is a capacity problem on this card, not a bandwidth problem.

Why Vulkan: the RX 6700 (RDNA2) has no usable CUDA path on Windows and ROCm isn't supported for
this card there. ggml compiles the graph to SPIR-V compute shaders run by the Adrenalin driver.
The workload is launch/host-bound (~1,000 tiny dispatches per decode pass), not FLOP-bound —
which is why speculation (amortizing one pass over ~6 tokens) matters more than TFLOPS, and why
a 10 GB consumer card beats expectations here.

## Run it

Desktop shortcut **Turn On Qwen Server** (host-mode: clears GPU apps except Tailscale, starts
Frugal — the button default since 2026-12-11), or directly:

```powershell
pwsh -File tools\qwen-serve.ps1 -Frugal -Ctx 250000 -NoAdaptCtx -Bind 0.0.0.0 -ApiKey <secret>
pwsh -File tools\qwen-serve.ps1 -Lite    # smaller cache, busier desktop
pwsh -File tools\qwen-serve.ps1 -Max     # 8,415 MiB, hosting mode (historical numbers below)
pwsh -File tools\qwen-serve.ps1 -Frugal -ConfigOnly   # print planned argv/env, start nothing
```

Chat UI at <http://127.0.0.1:8099>, OpenAI-compatible API at `/v1/chat/completions`.
Remote access is Tailscale-only by policy (`http://100.109.255.95:8099/v1`).

Opt-in budget presets for prefill-heavy work (`tools/qwen-serve-budget.ps1`, measured by the
2026-12-11 latency audit): **Standard** ub512/cache2240, **WidePrefill** ub768/cache2048
(fastest tested fresh 20K prefill, 125.6 s first text), **FastDraft** d3. See
`docs/qwen-250k-budget.md`. Session save/restore: `tools/qwen-ctx.ps1`.

Historical profile ladder (router-norm-pruned model, clean desktop, for scale):

| mode | model VRAM | code tok/s |
|---|---:|---:|
| `-Lite` | 7,492 MiB | 69.8 |
| `-Frugal` | 7,999 MiB | 84.5–90.5 |
| `-Max` | 8,415 MiB | 92.5 |

Set **temperature 0.2 and thinking off** in your client for code work. The server clamps
temperature to 0.2 and forces thinking off by default (explicit `reasoning_effort=xhigh` is
honored): at temp 1.0 MTP draft acceptance halves (~48% vs ~88%) and decode drops with it —
the single biggest cause of "slow chat" here.

## How we got here

### 1. Expert selection decides fit and quality

The original shipping model pruned 256 → 208 experts by **router-column norm** (byte-slicing
the GGUF, `tools/prune-experts.py`): gate 7/8, identical to the unpruned parent. Ranking by
measured routing usage instead scored **4/8** — generic prose experts crowd out code
specialists. 204/200/196 experts all measured 6/8.

The pruned model was retired 2026-12-11 in favor of the abliterated weights above. Pruning the
abliterated model the same way (79.6 tok/s) was measured and then removed — the unpruned
abliterated is the single shipping model now. Measured-routing and merge-router pruning
variants: no better (77.1 / 76.4 tok/s, gate 6/8 and 5/8).

### 2. The VRAM budget is the desktop, and it moves

The all-GPU 250K configuration needs ~9,450 MiB; the card has 10,224. What remains is whatever
dwm/desktop isn't holding (swings of 600–2,700 MiB measured). Several early "hardware cliffs"
were desktop drift during a measurement. The driver VRAM counter counts reservations, not
residency — llama.cpp's own `-v` buffer lines are the trustworthy accounting.

### 3. Speculation is where the speed is

Stock decode at 250K is 33–47 tok/s. MTP depth 6 (the `blk.40.nextn.*` tensors already in the
GGUF) verifies 7 tokens per pass at ~84% acceptance on code-edit tasks. Greedy output is
byte-identical with/without speculation. Depth is content-dependent: d6 is best for
copy/edit code (79.6–85 tok/s), **d3 is best for from-scratch code** (69.7 vs 59.1 avg in the
2026-12-11 sweep), d8 collapses (9 verify rows exceed the 8-column vec path — now fixed by
cols16 below, still slower). Default remains d6.

### 4. Per-expert residency beats whole-layer offload

`--cpu-moe` whole-layer offload measured 9.6–25.8 tok/s in early tests. The working shape,
measured step by step at 250,112 ctx (pruned model):

| step | MiB | code tok/s |
|---|---:|---:|
| moe-cache 3000, CPU share 0.25, draft layer unpinned | 7,060 | 58.2 |
| cache 3584, share 0.25 | 7,647 | 67.8 |
| + draft layer (`blk.40`) pinned on GPU | 7,999 | 76.2 |
| + CPU share 0 (GPU computes and uploads misses) | 7,999 | 83.8 |
| + stream-K | **7,999** | **84.5** |
| cache 4000, same flags | 8,415 | 92.5 |

### 5. The 8-column cliff (found 2026-12-10)

Depth-8+ collapse was root-caused to two 8-limits in the Vulkan backend:
`mul_mat_vec_max_cols = 8` (dense matmuls fell to tiled MMQ above 8 rows — slow on RDNA2 with
no matrix cores) and the vec-id expert path's 8-token cap. Raising cols to 16 (pipelines are
templated on column count) took d8 from 47.6 → 79.3 tok/s and d12 from 41.5 → 69.4; d16 falls
off the new cliff at 17 rows exactly as predicted. The vec-id cap is env-tunable
(`GGML_VK_VEC_ID_MAX_TOKENS`, default 8 = stock).

### 6. In-graph moe-cache (ported 2026-12-10)

Merged upstream PR #33963 (in-graph cache assign/book/fill ops) and ported the three ops from
CUDA to Vulkan shaders (`internal_cache_assign/book/fill.comp`): lookup and fill now happen in
the graph with no per-layer host synchronize/split for ubatches ≤ 8 tokens. Correctness:
`test-moe-cache-ops` 11/11 on Vulkan0 (3 cases skipped: n_expert > 256). Paired server A/B:
**79.1 vs 76.8 tok/s** (+3%) over host lookup — upstream CUDA gains +13–26% come from
side-stream fill overlap; the Vulkan transfer-queue version was built, verified correct
(11/11 both modes), and **rejected on speed** (65.4 tok/s: forced-submit overhead + PCIe
contention exceed the overlap gain). Serial in-graph fill ships.

### 7. Cold prefill / time-to-first-text (measured 2026-12-11)

Fresh-prompt prefill is the remaining latency wall, measured on the audit 20K fixture
(1-token cap, Frugal baseline): **155.3 s** wall/prompt (128 tok/s). Isolation:
MTP-off = 138.8 s (draft catch-up is only 16.5 s / 11%; draft-ub256 saves just 3.8 s).
Target prefill dominates — the large-ubatch host-lookup path (hit rate ~32% at ub256).
Best measured fresh-20K first-text: WidePrefill ub768/cache2048 at **125.6 s** (audit).
Prefix reuse is separate and fast: exact repeat ≈ 0.1 s first text; session restore ≈ 0.5 s.
No 2× cold-prefill win has been achieved; the ubatch sweep to confirm the optimum was
interrupted at wrap-up (script: `bench-ub.py` in the session temp dir; full data in
`docs/autonomous-log.md`).

### 8. Other shipped binary changes

- sigmaSd qwen4exp Vulkan fusions (−291 MiB buffers, up to ~16% decode upstream)
- Device-local-first allocator for >512 MiB (stops WDDM demoting host-visible buffers to RAM —
  the phantom mid-session collapse to ~13 tok/s)
- Row-batched IQ1_S dot (`GGML_IQ1S_1XN=1`, bit-exact 0 ULP, +3–4%)
- Server-side temp clamp 0.2 + forced no-thinking (explicit `xhigh` honored)
- `--no-warmup` (warmup alone retains +238 MiB)

## How quality is measured

Retrieval Q&A cannot see pruning damage: a pruned model scored 9/10 on passage retrieval while
writing `[a-zA0-9.-]` instead of `[a-zA-Z0-9.-]`. So the gate is **executable**:
`tools/code-eval.py` asks for eight functions, extracts the code, and runs it against hidden
tests. Caveats, stated plainly:

- The gate harness itself had a bug until 2026-12-10: the LRU test call is a statement
  sequence, and `eval()` on it always raised SyntaxError — LRU "failed" on every model ever,
  including correct implementations. Fixed (exec prefix statements, eval final expression);
  LRU now passes on current builds.
- `palindrome` is borderline in the abliterated base weights (greedy temp-0 fails 4/4 on
  unpruned; temp-0.2 pass rate ≈ 1/6). Gate scores therefore fluctuate 6–8/8 run to run on
  abliterated builds; treat single-run 8/8 and 7/8 as the same capability band.
- The gate is a floor, not a ceiling: eight short tasks, no prose/long-context coverage.

## Samplers and reasoning

- **`repeat_penalty=1.05` is required for long code answers** (else class implementations
  collapse into repetition loops).
- **`presence_penalty` is harmful here** — emoji spam and filler.
- **Temperature drives acceptance:** temp 0.8 drops prose draft acceptance to ~0.2–0.5 and
  decode to 20–45 tok/s on any mode. Keep 0.2 for code.
- Reasoning effort is a prompt word, not a budget; thinking-on drafts poorly (~20–40%
  acceptance) and is forced off by default (explicit `xhigh` opt-in measured slower).

## What did not work (all measured, all rejected)

| attempt | result |
|---|---|
| usage-ranked pruning | 4/8 gate |
| merge-router / routing-ranked / keep-224 prunes (abliterated) | 76.3–77.1 tok/s, gate 5–6/8 |
| top-4 experts per token | slower (74.4) — pass is launch-bound, not FLOP-bound |
| moe-cache prefetch (GPU-router and host-Markov) | engages (85% / 58% guess accuracy), server slower at every k |
| grouped-expert vec-id kernel | built + correct (1302/1302 op tests), no gain (d6 −5%, d12 tie) |
| transfer-queue fill | built + correct (11/11 both modes), 65.4 vs 79.2 tok/s |
| q2_0 KV | 6/8 CPU gate; **1/8 on Vulkan** ( broken FA path); indexer-only q2_0 −7% speed |
| forced tiled MMQ / MMVQ-force / fusion-off / int-dot-off | all ≤ control |
| MTP depth 8 (pre-cols16) | 36–44 tok/s collapse at 9 rows |
| ngram + MTP combined | 62.2 tok/s |

## Measurement traps (all produced fake numbers here)

- Benchmarking right after a long build: **5× low**. Let the machine settle ~10 s after loads.
- Driver VRAM counter is not residency — use llama.cpp's `-v` buffer lines.
- `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM` was misspelled (`_VMEM`) in every script for a day,
  so "host-visible off" measurements were actually cliff artifacts. It is **on** in shipped modes.
- Warmup retains +238 MiB. `--no-warmup` is load-bearing at these budgets.
- Moving `models/` under a running server invalidates its mapping.

## Repository map

```
tools/qwen-serve.ps1        Lite/Frugal/Max launcher (-ConfigOnly preview, -SpecDraftUb)
tools/qwen-serve-budget.ps1 opt-in prefill presets (Standard/WidePrefill/FastDraft) + sessions
tools/qwen-ctx.ps1          slot save/restore/list (authenticated)
tools/host-mode.ps1         Turn On Qwen Server button backend (Frugal default)
tools/code-eval.py          executable 8-task gate
tools/prune-experts.py      router-norm expert pruning (byte-slicing GGUF)
tests/test-qwen-profile.ps1 launcher argv contract tests (12 checks)
docs/sub-8500-wall.md       full measurement history behind the VRAM wall
docs/autonomous-log.md      session log, decisions, dead ends
docs/qwen-250k-budget.md    budget-preset measurements
results/raw/qwen/           raw artifacts behind each number (gate TSVs included)
build/llama-qwen4/          shipped binary (fused build; backups alongside)
llama-fuse worktree         C:\Users\kiash\llama-fuse — engine fork, pushed branch
                            tokenmaxxing-fuse-20261211 on kiazh/llama.cpp;
                            rebuild with tools\build-fuse.ps1
rust-engine/                archived Inkling-500K engine (Part 2 below)
```

Engine build: `pwsh -File tools\build-fuse.ps1` in this repo builds the sibling
`llama-fuse` worktree (Vulkan) and installs `llama-server.exe` to
`build\llama-qwen4\build-vulkan\bin\`. Fork branch of record:
<https://github.com/kiazh/llama.cpp/tree/tokenmaxxing-fuse-20261211>.

---

# Part 2 — Inkling-500K (archived)

A from-scratch Rust + Vulkan engine, `rust-engine/`, built to answer one question: can this card
hold **500,000 tokens**? It can: 15.8–18.3 tok/s at 500K, 19.76 tok/s at 128K, 213 tok/s
prefill at 64K, 6/10 quality at 500K (measured, 2026-11/12). Superseded as a product by Part 1 —
Qwen4 at 250K is faster and much better at code — but the engine is intact and its measurements
still stand. Start here: `docs/breach-500k.md`, `docs/ceiling-audit.md`, `docs/quality-500k.md`.
Status: **archived**, not maintained.
