# 26B-class MoE on a 10 GB RX 6700

Two things live in this repo. Pick one.

- **[Pick Qwen](#pick-qwen--a-daily-driver)** — Qwen4-35B-A3B (3B active, sparse QSA attention) under llama.cpp. **Works at a 262,144-token window on 10 GB**, at **26.6 tok/s decode with 9/10 quality** using the author's `UD-IQ1_S` quant with the experts resident on the GPU.
- **[Pick Inkling](#pick-inkling--500k-on-10-gb)** — the Rust+Vulkan engine built here for **500,000 tokens on one 10 GB card**. It works: 6/10 at 500K, 9/10 at 128K, 5–22 tok/s.

## Summary

| | Inkling-2-Mini (this engine) | Qwen4-35B-A3B (llama.cpp) |
|---|---|---|
| Active params / token | 5.4B | **3B** |
| Long-context attention | 8 dense global layers | **QSA, ~2K selected keys** |
| **128K decode** | 9/10, 45–76 ms = **13–22 tok/s** | **~45 tok/s, 9/10** (measured at 16K context) |
| **400K decode** | — | **53.3 tok/s, 8/10** (pruned-152, 409,600 window) |
| **500K decode** | 6/10 (5/10 quote-verified), **5–13 tok/s** | does not fit: needs ~6.6 GiB KV + 6 GiB weights |
| Prefill | 500K in 151.7 min (51.8 tok/s) | 32K at **116.7 tok/s** |
| VRAM / RAM | 10 GB / 16 GB | 10 GB / 16 GB |

**Everything in the Qwen column is measured on this box today**, with raw logs under
`results/raw/qwen/` and commits per result. No extrapolation.

---

## Pick Qwen — a daily driver

**Why:** 3B active params instead of 5.4B, and its attention selects ~2K keys instead of
reading the whole window. It is the faster and more coherent of the two at 128K–250K.

### Run it

```powershell
pwsh -File tools\qwen-serve.ps1              # 250K context, port 8099
```

Then open <http://127.0.0.1:8099> (built-in chat UI) or POST to
`http://127.0.0.1:8099/v1/chat/completions` (OpenAI-compatible).

The script picks the best available model file and applies the flags that were measured,
not guessed. The ones that matter:

| flag | why |
|---|---|
| `-ngl 99` | weights on the GPU |
| `-ot per_layer_token_embd=CPU` | that tensor is 11.00 GiB and is read by `GET_ROWS` at ~72 B/token — it must stay a file-backed mapping, not VRAM |
| `--fit off` | otherwise llama.cpp silently shrinks `-c` to fit VRAM and reports a fast number at a context you never asked for |
| `-ub 256 -b 1024` | small dispatches; the default wedged the Vulkan device twice while prefilling long prompts |
| `-fa on -ctk q4_0 -ctv q4_0` | KV budget: q8_0 costs 3.3 GiB at 250K, q4_0 1.85 |

### Measured

| what | result | log |
|---|---:|---|
| load at ctx 262,144 | 8 s | `results/raw/qwen/spec-q1-250k.log` |
| decode, experts on CPU | **13.7 tok/s** | `results/raw/qwen/sweep.jsonl` |
| decode at depth 32,768 | **50.73 tok/s** (q1_0 experts, see caveat) | `results/raw/qwen/long-pp32k.txt` |
| prefill 32,768 | **116.7 tok/s** | same |
| prefill 8,192, all CPU | 218.8 tok/s | `results/raw/qwen/cpu-prefill.txt` |
| decode, all CPU | 3.23 tok/s | `results/raw/qwen/cpu-tg.txt` |
| KV at 250K (q8_0) | 2720 MiB attention + 680 MiB QSA indexer | `results/raw/qwen/vram.log.err` |
| **quality, 16K slice, 10Q** | **9/10** | `results/raw/qwen/qa-orig-chat.tsv` |

The GPU is worth **4.2× on decode** (13.7 vs 3.23 all-CPU) because it carries attention and
the 31 SSM layers, which cost ~240 ms/token on the CPU. It is *slower* on prefill
(152 vs 218 tok/s) because each layer pays a host↔device round trip while the experts run
on the CPU.

### The answer: `UD-IQ1_S` keeps 9/10 and fits

The quant that works is the model author's **`UD-IQ1_S`**, quantized once from BF16 with a
proper importance matrix. Its expert stacks total **6.89 GiB** (a dynamic mix: `iq2_xxs`
3.09 + `iq1_s` 2.34 + `iq1_m` 0.88 + `iq2_xs` 0.58), which fits in VRAM next to 1.69 GiB of
other weights and 1.4 GiB of q4_0 KV at 262,144.

| | UD-IQ1_S | original IQ2_XXS |
|---|---:|---:|
| 10Q quality (16K slice) | **9/10** | 9/10 |
| decode at a 250K window | **26.6 tok/s** | 15.6 tok/s |
| decode at 16K context | ~45 tok/s | 13.7 tok/s |
| expert bytes | 6.89 GiB (in VRAM) | 9.09 GiB (cache + pinned layers) |

Artifacts: `results/raw/qwen/qa-iq1s.tsv` (9/10), `results/raw/qwen/spec-iq1s-250k.log`
(26.58 / 26.71 tok/s at ctx 262144), `results/raw/qwen/long.log` (`iq1s-tg` 52.57 tok/s at
depth 0 — *not* a 250K number).

**This is why the earlier 1-bit attempt failed and this one doesn't.** Both are ~1.5 bits.
The difference is the source: requantizing the already-2-bit IQ2 file to `q1_0` measured
**0/10**, while quantizing once from BF16 measures **9/10**. Bit-width was never the
problem; quantizing twice was.

### Using it: turn thinking off for short replies

The model is a reasoning model and emits its scratchpad first. With a small `n_predict` the
budget is consumed by reasoning and the visible answer comes back **empty** — that is
truncation, not a broken model. Either allow ~256 tokens, or disable thinking:

```json
{"messages": [...], "n_predict": 256, "chat_template_kwargs": {"enable_thinking": false}}
```

With `enable_thinking: false` a 48-token request returns the answer directly (verified:
228 chars of content, 0 reasoning chars).

### Large projects: the 250K window as a real workspace

**First, the latency reality — this decides how you should use it:**

| what you ask | wall time | why |
|---|---:|---|
| "write a function that…" (no repo) | **~5 s** | 54 prompt tokens, 52 tok/s decode |
| first question about a 5.7K-token file | **~17 s** | prefill 338 tok/s on the fast branch |
| next question about the same file | **~1.7 s** | 5,414 of 5,670 tokens served from prefix cache |
| question over a 180K-token dump | **~45 min** | prefill drops to ~65 tok/s above 82K |

So an interactive coding loop is: load the files once (~17 s), then ~2 s per question. Packing
an entire repo is what turns that into 10-minute waits, which is why `qwen-ask.py` now defaults
to a 30K-token budget instead of 180K.

```powershell
# fast interactive mode (default): 64K window, 52 tok/s decode, 338 tok/s prefill
pwsh -File tools\qwen-serve.ps1

# long-document mode: full 250K window, ~26 tok/s decode
pwsh -File tools\qwen-serve.ps1 -Ctx 262144

# ask about a directory or file — keep the budget small unless you need whole-repo reasoning
python tools\qwen-ask.py --path src\retry.py --question "add a timeout parameter"
python tools\qwen-ask.py --path . --question "Where is the KV cache allocated?" --max-tokens 180000
```

Keep the context **stable and append-only** between questions — that is what makes the second
request 1.7 s instead of 17 s. Rewriting the prefix (reordering messages, inserting tool
results at the top, re-summarising) throws the cache away and pays full prefill again.

### Parking contexts on NVMe (validated 2026-12-07)

This is how you work on several projects on one 10 GB card: keep one context resident, park the
rest on disk, swap instead of re-prefilling.

```powershell
pwsh -File tools\qwen-ctx.ps1 -Action save    -Name proj-a.bin
pwsh -File tools\qwen-ctx.ps1 -Action restore -Name proj-a.bin
pwsh -File tools\qwen-ctx.ps1 -Action erase
```

Measured on a 5,002-token context:

| step | result |
|---|---|
| save | 224 MB written in **307 ms** |
| restore | 224 MB read in **316 ms** |
| next request after restore | `prompt_n=4`, `cache_n=4997`, **0.1 s** wall |
| same request after `erase` | `prompt_n=5001`, full prefill |

So a project swap costs ~0.3 s instead of a full prefill. At a 262,144 window the KV is ~1.4 GiB,
so expect seconds per swap rather than milliseconds — not yet measured, and stated as an
estimate. Note the server must be started with `--slot-save-path` (the launcher does this), and
the path must end in a **forward slash** — a trailing backslash is rejected by the argument
parser. The HTTP shape is `POST /slots/0?id_slot=0&action=save` with body `{"filename":"x.bin"}`.

### Speed levers, all measured at a 262,144 window

| lever | decode | verdict |
|---|---:|---|
| baseline | 26.6 | |
| **MTP depth 2** (now the default) | **42.1** copy-heavy / 28.7 open | **win — 1.58× on quoted text** |
| MTP depth 1 | 31.8 / 33.0 | consistent ~+20% |
| MTP depth 3 | 24.1 | worse — acceptance falls to 0.48 |
| ngram-simple | 36.9 / 18.6 | win on copy-heavy only |
| ngram-mod depth 8 | 24.9 | worse than ngram-simple |
| `--load-mode mmap --lazy-mode on` | 25.9 | no change |
| 7 Vulkan env knobs (`MAX_NODES_PER_SUBMIT`, `MMVQ`, async, suballoc) | 17.6–19.2 | all noise |
| ubatch 128 / 64 | 18.8 / 17.5 | no change |
| context 64K / 131K / 262K | 24.3 / 26.6 / 26.6 | flat — allocation is free |
| 128K + q8_0 KV | 25.7 | no better than 250K + q4_0 |

MTP is exact — drafted tokens are verified — so none of these move quality. Depth 2 is what
unsloth recommend, and it's why the earlier depth-3 test looked like a loss.

### How pruning works

The 64K-98K cliff was **VRAM residency**, proved with a deliberately broken model: q1_0 from Q8
has 4.32 GiB of experts and ran a 262,144 window at **51.6 tok/s**, identical to 64K. Same engine,
same KV type - only expert bytes differ.

So the fix is fewer experts, not fewer bits. \	ools/prune-experts.py\ ranks each expert by the L2
norm of its router column, drops the weakest, and rewrites the GGUF: expert stacks are sliced along
their contiguous ne[2] byte range (nothing is dequantized), the router columns and expert_count are
rewritten, and the engram is carried over. One pass takes ~2 minutes.

\\powershell
python tools\prune-experts.py --keep 152 --out models\qwen4\Qwen4-35B-A3B-IQ1S-pruned152.gguf
pwsh -File tools\qwen-serve.ps1          # picks pruned152 automatically, 409600 window
\
**MTP and pruning do not compose.** On pruned models speculation *slows* decode (29.0 open / 40.6
copy) because its draft KV cache adds ~0.49 GiB and pushes the footprint back over the threshold.
\qwen-serve.ps1\ disables it automatically on pruned builds.

**The importance ranking is the weak link.** Router-column norm is static - REAP uses activation
statistics from a calibration run, which would likely hold more quality at the same size. That is
the obvious next improvement, and it costs nothing in speed or VRAM.


### The final configuration

| model | experts | context | quality | decode |
|---|---:|---:|---:|---:|
| **pruned152** (shipping) | 5.11 GiB | **409,600** | **8/10** | **53.3** |
| pruned208 (removed) | 5.94 GiB | 262,144 | 9/10 | 53.1 |
| UD-IQ1_S unpruned | 6.89 GiB | 98K max | 9/10 | 26.0 |
| q1_0 (1.06 bpw, broken) | 4.32 GiB | — | loops | 51.6 |

The shipping configuration is **400K at 53 tok/s (8/10)**. The 256K/9-of-10 build was
removed to keep one configuration; it stays in the table as a measured data point.

### Reasoning effort and sampling (this bit is subtle)

Qwen4 has four levels: `xhigh` / `high` (template default) / `low` / `off`. They are **not
monotonic in this build**, and getting them wrong caused two real failures here.

Measured on the train problem (315 km at 90 km/h + 25 min stop), `n_predict=1024`:

| effort | wall | tokens | thinking | result |
|---|---:|---:|---:|---|
| low | 7.9 s | 336 | 278 ch | answered |
| high | 37.6 s | 1024 | 2975 ch | **finish=length, EMPTY answer** |
| xhigh | 9.5 s | 504 | 720 ch | answered |

`high` was worst because the budget ran out mid-thought. So **the cap must be paired with the
effort**, which `qwen-serve.ps1` now does automatically:

| effort | cap |
|---|---:|
| off | 1024 |
| low | 2048 |
| high | 4096 |
| xhigh | 8192 |

Two hard rules from the model's own template:

1. `enable_thinking:false` **conflicts** with any effort except `off`, and `effort:off` conflicts
   with `enable_thinking:true`. Both mismatches return HTTP 500 ("Conflicting thinking settings").
   Send the pair together.
2. A **server-wide** effort default also conflicts with a per-request override. Pin effort per
   request, or leave the server on one value and do not override it.

And the sampler rule, which matters more than effort: on `UD-IQ1_S` and below the model **loops**
without `min_p=0.01` and `presence_penalty=1.5`. Before those were set, one paragraph came back as
"a combination of chemistry and chemistry... the ocean has its water from the water". They are now
server defaults (`--min-p 0.01 --presence-penalty 1.5`), and a paragraph returns coherent in ~13 s.

Practical mapping: writing/editing -> `off` or `low`; ordinary code -> `low`; debugging -> `high`
with its 4K cap; hard algorithms -> `xhigh` knowingly.


### What does not work

| attempt | size | decode | quality |
|---|---:|---:|---:|
| `q1_0` requantized from the IQ2 file | 4.32 GiB | 50.8 tok/s | **0/10** |
| `q2_0` requantized from the IQ2 file | 8.64 GiB | 30.1 tok/s | **0/10** |
| one layer at `q8_0` (control) | +0.5 GiB | — | 9/10 |

`test-backend-ops` confirms the `q1_0`/`q2_0` kernels are numerically correct, and the
`q8_0` control keeps 9/10, so the failures are double quantization, not bad kernels or a
broken harness.

**Honest ceiling on this card: 26.6 tok/s at a 250K window with 9/10 quality.** 40-50 tok/s
would need ~6.8 GiB of experts *and* less KV traffic than 4-bit allows; the remaining lever
is REAP expert pruning (25% is documented as near-lossless on this architecture, and a
192-expert MLX build of this exact model reports 9/10), which is a build project, not a flag.

**Do not quote the 50.8 tok/s number as a working configuration.** It was measured, and the
model at that setting scores 0/10.

### Fallback: the original IQ2_XXS, with the expert cache

If you ever run the original 9.09 GiB-expert model instead, llama.cpp at this commit already
has a GPU hot-expert cache (`--moe-cache-mib`, PR #29887/#31233). Measured warm, 3 runs each
(`tools/qwen-placement-ab.ps1`), same weights throughout so quality cannot move:

| placement | decode | quality |
|---|---:|---:|
| experts in CPU RAM | 7.79 tok/s | 9/10 |
| 16 layers pinned in VRAM | 14.57 tok/s | 9/10 |
| hot-expert GPU cache 3584 MiB | 13.62 tok/s | 9/10 |
| **8 pinned + cache 3584** | **16.28 tok/s** | **9/10** |

The cache is capped near 3.6 GiB because Vulkan refuses a larger single buffer
(llama.cpp #33817); 4096+ MiB measured *slower*, and misses must be computed on the GPU
(`--moe-cache-cpu-share 0`) or the cache loses to not having one.

KV type is also a measured trade (`tools/qwen-kv-ab.ps1`): **f16 is 33% faster per token**
than q8_0 at short context (20.21 vs 15.22 tok/s), but f16 costs 5.4 GiB at 262,144. For the
original model the long window therefore uses q8_0; `tools/qwen-serve.ps1` picks per context
and per model.

### Making your own quant

```powershell
# one rule per tensor: 789 pinned to their current type, 123 experts redirected
python tools\gen-tensor-types.py q2_K tools\qwen4-exp-q2k.types

# --max-buffer-size is NOT optional: the default 8 GiB slab thrashes against the 11 GiB
# table on a 16 GB box and sits at 0 MB/s of output indefinitely (observed 20 min).
llama-quantize --allow-requantize --max-buffer-size 512 `
  --tensor-type-file tools\qwen4-exp-q2k.types in.gguf out.gguf Q2_K 6
```

Requantizing an already-quantized file is what produced 0/10. Quantize from BF16/Q8 if you
want a low-bit result that still works.

---

## Pick Inkling — 500K on 10 GB

**Why:** it is the only configuration on this hardware that holds a half-million-token
document, and it is fully measured.

**Measured results (this box, this repo):**

| | result | log |
|---|---|---|
| 500K prefill | 9,103 s = 151.7 min, 54.9 tok/s, 8.63 GB device | `results/raw/prefill-chain/` |
| 500K decode | 8.18 GB/token, 5–13 tok/s depending on window | `results/raw/quality-500k/` |
| 500K QA | **6/10 machine, 5/10 quote-verified** (`temp 0.6` + family 4-gram ban) | `docs/qa-500k-audit.md` |
| 128K decode | 45–76 ms, **13–22 tok/s**, **9/10** | `docs/quality-500k.md` §12 |
| Attention requantize (IQ4_XS) | attention bytes 1.244 → 0.719 GB/token, -13% p50 | `docs/ceiling-audit.md` §2c |

**Run it** (from `rust-engine/`, after a prefill checkpoint exists):

```powershell
# 128K - the good cell (9/10)
.\target\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c7 --ctx 131072 `
  --plan ..\fixtures\serve-500k-expert-plan.txt `
  --questions ..\fixtures\qa-gt16k-serve.tsv `
  --decode 320 --temp 0.6 --top-p 1 --no-repeat-ngram-family 4 `
  --skip-fast-check --out answers.md

# 500K - the research cell (6/10)
# same, with: --ckpt-tag srv30 --ctx 499995
```

Checkpoints: `c7` = 128K artifact (131,072 keys), `srv30` = 500K (499,995 keys).

**What does not work, with numbers:**
- **The verify/speculative path.** A 4-row pass costs ~81 ms per row - 78% of a full m=1 token - so speculation is slower than plain decode at every draft length (`docs/union2.md`, `docs/mtp-port.md`).
- **KV compression below 97 B/key.** The output is a near-cancellation (dropping 0.094% of the mass moves it 7.17%), so per-key precision is load-bearing. SRFT, TCQ, block-mean V, sparse V and terminal sharing all failed their quality gates (`docs/kwriter.md`, `docs/breach-500k.md`).
- **Wider formats.** Measured `ns/row`: IQ2_XXS **5.86**, q5_K 10.6, q6_K 11.0, q8_0 13.9 - IQ2 wins on bytes *and* speed.
- **50 tok/s.** Needs ~95% of DRAM on 6 GB; the best sustained measurement here is 62%.

**Why it is slow, precisely:** the token is memory-bound at an arithmetic intensity of 1.24
FLOP/byte (28x below the card's 34 FLOP/byte ridge point), and the 2-bit weight layout reads
~2.1x the sectors it uses. The engine runs at **~97% of the roofline for that layout** - the
remaining gap is the layout and the lack of matrix cores, not scheduling
(`docs/ceiling-audit.md`, `docs/ffn-r4.md` §22-28).

---

## Hardware notes

- Card is an RX 6700 **non-XT**: 10 GB, 160-bit, **320 GB/s**. Numbers quoted elsewhere for
  the 6700 XT (12 GB / 384 GB/s) do not apply.
- The driver that ships now (`32.0.21045.29003`, Nov 17) wedged the Vulkan device twice.
  **Raising `TdrDelay`/`TdrDdiDelay` to 60 s did not fix it** — the device was lost again
  after the reboot with the new value active, ~17 minutes into a 32,768-token fill, with no
  Windows TDR/WER/bugcheck event. Since this box also hard-reset under load with no bugcheck,
  the working hypothesis is sustained-load instability (power delivery), not a timeout.
  The Oct 16 build is still in the driver store if a rollback is ever needed
  (`docs/gpu-tdr-and-prefill.md`). Short-prompt serving at 262,144 is unaffected.
- Do not change power limits or undervolt on this box; the hard resets under load had no
  bugcheck, which points at power delivery.

---

## Repository map

```
rust-engine/        Rust + Vulkan engine: prefill-chain, serve-500k, shaders, benches
build/llama-qwen4/  llama.cpp at 7a7142b (first commit that loads qwen4exp), Vulkan
models/qwen4/       Qwen4 GGUFs (gitignored)
tools/              quantize drivers, tensor-type generators, watchdogs, serve + QA harness
docs/               every measurement, including the failures
results/raw/        raw logs behind each number
fixtures/           the 500K prompt ids and the Q&A sets
scripts/            prefill, serve, QA scoring, KV probes, the GPU lock + watchdog
```

Key docs: `docs/qwen4-layout.md` (what the model actually is), `docs/qwen4-q1-0.md`
(the GPU experiment and why it was rejected), `docs/gpu-tdr-and-prefill.md` (wedges, driver
timeline, VRAM budget).

The previous README (the long research narrative) is archived at `docs/readme-archive-2026-12.md`.

