# tokenmaxxing — Qwen4-35B-A3B at 250K context on a 10 GB RX 6700

Local inference of Qwen4-35B-A3B (35B MoE, 3B active) at a **250,112-token window** on an
RX 6700 (10,224 MiB), i7-11700KF, 32 GiB RAM, Windows + Vulkan — with the desktop still usable.
Everything below is measured on this box. Raw artifacts: `results/raw/qwen/`. Full history:
`docs/autonomous-log.md`, `docs/sub-8500-wall.md`.

## Current shipping configuration

| | |
|---|---|
| Model | Stock Unsloth **UD-IQ1_S** (256 experts, unpruned; shards in `E:\models-ablit\stock\`) + **SC117 P3 rank-2 LoRA** (69 MB) applied at runtime — the abliteration is a graph-level LoRA edit, not baked into the weights |
| Window | 250,112 tokens allocated |
| VRAM | ≈8,000 MiB class (7,999 MiB measured on the identical-size UD-IQ1_S file; the LoRA adds ≤69 MiB of adapter tensors) |
| KV | q4_0 target + draft (≈1.7 GiB at 250K; only 10 of 40 layers carry KV — the other 30 are gated-delta-net with fixed 71 MiB recurrent state) |
| Speculation | Embedded MTP draft (`blk.40`), depth **3** (Frugal) / 6 (Max), draft ubatch 16 |
| Sampling | Temp clamped to 0.2 server-side, thinking off by default, `--min-p 0.05 --repeat-penalty 1.05` |

Measured speeds (loaded desktop, Frugal, 250K window):

| Workload | tok/s | Notes |
|---|---:|---|
| Executable code gate (8 tasks, mean) | **77.6** | 8/8 pass at depth 3 (`results/raw/qwen/code-stocklora-d3.tsv`) |
| From-scratch code (sustained, 400 tok) | **69.6** at d3 (65.8 at d6) | Long prompts 71.9–72.3; draft acceptance ~62–66% |
| Copy/edit-style short prompts | 85–95 | Acceptance 81–88%; short outputs |

Quality: executable gate **7/8–8/8** across runs; the historically broken palindrome task now
passes **4/4 greedy** and 4/6 at temp 0.2 (old baked model: 0/4 greedy).

## Methodology — what we did, and why it works

**1. Budget first.** At 250K tokens on 10 GB, the question is where every megabyte goes:
experts (32B params — cannot all be resident), KV (10 layers only), the 11.5 GiB PLE n-gram
table (mmap'd on CPU, ~72 bytes read per token), recurrent state (fixed). Context turned out
to be a *capacity* problem, not a bandwidth problem: decode time is nearly flat from 16K to
250K filled positions at our occupancy.

**2. moe-cache instead of whole-layer offload.** Experts stay pinned in host RAM; a 3,584 MiB
GPU cache holds the hot set; misses upload over PCIe on demand. The assign/book/fill cache
operations run **in-graph** (upstream llama.cpp PR #33963, ported to Vulkan shaders in our
fork — see `test-moe-cache-ops` 11/11). Stream-K splits long expert rows across workgroups.
The draft layer's experts are pinned on GPU so draft steps never fall to CPU. CPU share is 0:
every expert computes on the GPU.

**3. Kernel fixes where the profile pointed.** Decode is launch/host-bound (~1,000 tiny
dispatches/pass), so we fixed the actual cliffs:
- a bit-exact 1×N IQ1_S `mul_mat_vec_id` kernel (0 ULP vs reference, +3–4% paired);
- a 16-column tiled path fixing the 8-row Vulkan cliff (depth 8: 47.6 → 79.3 tok/s);
- a vec-id token cap for large-ubatch prefill (`GGML_VK_VEC_ID_MAX_TOKENS`).

**4. Speculation tuned by content, not by hope.** Acceptance is the decode ceiling: ~85% on
copy/edit code, ~62% on from-scratch code. Depth 6 harvests copy work; depth 3 wastes fewer
draft passes on novel code (+5.8% sustained, gate unchanged). Hence Frugal=d3, Max=d6.

**5. Sampling is a speed knob.** Thinking tokens draft at 20–40% acceptance vs ~85% direct —
so thinking is off by default (explicit `reasoning_effort=xhigh` still works), and temperature
is clamped server-side because the web UI otherwise overrides it to 1.0 (acceptance ~48%).

**6. Model choice by elimination, locally measured.** We downloaded and gate-tested four
same-size abliterated candidates head-to-head (palindrome probe + executable gate + sustained
speed, identical Frugal config):

| Candidate | Verdict (measured) |
|---|---|
| huihui UD-IQ1_S (former shipping) | Crude broad edit, no published metrics; palindrome greedy 0/4 |
| hletrd IQ1_S | Best published KL at tier, palindrome greedy 4/4 — but LRU fails deterministically (0/3), gate 6–7/8 |
| CHiPS UD-IQ1_S | Gate 6–7/8, palindrome still 0/4; **draft acceptance collapsed to 30%** (edited target vs stock MTP draft) — speculation net-negative, 44.6 tok/s |
| **Stock UD-IQ1_S + SC117 P3 LoRA** | **Winner:** greedy 4/4, gate 7/8+8/8, 69.6–77.6 tok/s; LoRA applies in-graph to target *and* draft, so no mismatch |

**7. Benchmark hygiene.** Settle ~10 s after load, one GPU job at a time, record desktop/VRAM
state with every number (a loaded desktop costs ~10% via WDDM demotion of host-visible
buffers), and gate with *executable* tests — a retrieval harness cannot see token-level
damage (mangled output passes retrieval, fails execution).

**Rejected with measurements** (details in `docs/sub-8500-wall.md`): grouped-expert kernel
(−5%), transfer-queue fill (65.4 vs 79.2 tok/s), GPU-router and host-Markov prefetch,
`-ub 128`, draft-ub 64, SMT `-t 16`, top-4 experts, q2_0 KV, expert pruning on the old baked
model (all ≤ plain/unpruned where it mattered, gate ≤7/8), ngram+MTP combos.

## Run it

Build (fork: [kiazh/llama.cpp](https://github.com/kiazh/llama.cpp) branch
`tokenmaxxing-fuse-20261211` — moe-cache Vulkan port, cols16, 1×N IQ1_S kernel, stream-K):

```powershell
pwsh -File tools\build-qwen4-llama.ps1
```

Model files (expected in `E:\models-ablit\stock\`):

- `Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf` + `…-00002…` —
  [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ1_S/`)
- `Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf` —
  [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF)

Serve:

```powershell
# Desktop shortcut "Turn On Qwen Server" (host-mode), or directly:
pwsh -File tools\qwen-serve.ps1 -Frugal -Ctx 250000 -NoAdaptCtx -Bind 0.0.0.0 -ApiKey <secret>
pwsh -File tools\qwen-serve.ps1 -Lite    # 3,080 MiB cache, for a busy desktop
pwsh -File tools\qwen-serve.ps1 -Max     # 4,000 MiB cache + d6 — headless host only (8,415 MiB class)
pwsh -File tools\qwen-serve.ps1 -Frugal -ConfigOnly   # preview exact argv/env, no side effects
```

Endpoints: web UI + OpenAI-compatible API on `:8099` (loopback by default; non-loopback binds
require `-ApiKey`). Explicit `-Model <path>` / `-Lora <path>` override the defaults;
`-Lora ''` serves the stock (censored) weights.

Verify:

```powershell
pwsh -File tests\test-qwen-profile.ps1            # launcher argv contract (13 checks)
python tools\code-eval.py --tag verify --n-predict 700   # executable 8-task gate vs :8099
```

## Next levers (harvested, not yet adopted)

- **TurboQuant KV** ([Atomic-Chat](https://github.com/AtomicBot-ai/Atomic-Chat) /
  [atomic-llama-cpp-turboquant](https://github.com/AtomicBot-ai/atomic-llama-cpp-turboquant)):
  WHT-rotated PolarQuant KV at 3-bit (`turbo3`, ~4.3× smaller than F16 KV, Vulkan kernels
  exist). Vs our q4_0 KV that is −25% KV bytes (≈0.43 GiB at 250K) and −25% KV-read traffic
  at full occupancy — but it must be *ported into this tree* (their binary has no moe-cache),
  so it's queued as a port experiment, not a drop-in.
- **GSQ-RCO quality-first build** (ISTA-DASLab allocation + baked edit, e.g. Abiray uncensored
  IQ2_S): better fidelity at ~55–65 tok/s class. Only if quality ever outranks speed.
- **Clean-desktop runs** (host-mode): +10–13% from removing VRAM pressure — operator-run.

## Repo map

- `tools/qwen-serve.ps1` — shipping launcher (Frugal/Lite/Max, temp clamp, force-no-thinking)
- `tools/code-eval.py` — executable 8-task gate (the quality bar)
- `tools/qwen-serve-budget.ps1`, `tools/qwen-ctx.ps1` — opt-in budget presets, slot save/restore
- `tests/test-qwen-profile.ps1` — launcher contract tests
- `docs/autonomous-log.md` — dated measurement log (every claim above traces to an entry + TSV)
- `docs/sub-8500-wall.md` — full wall-by-wall measurement history

## Credits

Qwen team (model, Apache-2.0) · Unsloth (UD quants) · SC117 (P3 abliteration LoRA) ·
ggml-org llama.cpp (upstream moe-cache PR #33963; Vulkan backend) · AtomicBot-ai
(TurboQuant KV reference). Fork changes: [kiazh/llama.cpp](https://github.com/kiazh/llama.cpp)
branch `tokenmaxxing-fuse-20261211`.
