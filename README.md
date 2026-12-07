# 26B-class MoE on a 10 GB RX 6700

Two things live in this repo. Pick one.

- **[Pick Qwen](#pick-qwen--a-daily-driver)** — Qwen4-35B-A3B (3B active, sparse QSA attention) under llama.cpp. **Works at a 262,144-token window on 10 GB.** Measured **13.7 tok/s decode, 9/10 quality** with the experts on the CPU; the GPU-resident variants are fast but not yet acceptable on quality (see below).
- **[Pick Inkling](#pick-inkling--500k-on-10-gb)** — the Rust+Vulkan engine built here for **500,000 tokens on one 10 GB card**. It works: 6/10 at 500K, 9/10 at 128K, 5–22 tok/s.

## Summary

| | Inkling-2-Mini (this engine) | Qwen4-35B-A3B (llama.cpp) |
|---|---|---|
| Active params / token | 5.4B | **3B** |
| Long-context attention | 8 dense global layers | **QSA, ~2K selected keys** |
| **128K decode** | 9/10, 45–76 ms = **13–22 tok/s** | **20.2 tok/s, 9/10** (f16 KV + expert cache) |
| **250K decode** | — | **15.6 tok/s, 9/10**, 262,144 window |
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

### The open problem: fast GPU experts that keep 9/10

At 250K the card has ~5.4 GiB left for experts after 1.69 GiB of other weights and
~2.85 GiB of q8_0 KV. The original expert stacks are **9.09 GiB**, so they cannot be
resident, and every quant small enough to fit is too lossy (table below).

What *does* work is placing them dynamically. llama.cpp at this commit already has a GPU
hot-expert cache (`--moe-cache-mib`, PR #29887/#31233). Measured on the 9/10 model, warm,
3 runs each (`tools/qwen-placement-ab.ps1`):

| placement | decode | quality |
|---|---:|---:|
| experts in CPU RAM | 7.79 tok/s | 9/10 |
| 16 layers pinned in VRAM | 14.57 tok/s | 9/10 |
| hot-expert GPU cache 3584 MiB | 13.62 tok/s | 9/10 |
| **8 pinned + cache 3584** | **16.28 tok/s** | **9/10** |

Same weights throughout — this is pure placement, so quality cannot move. The cache is
capped near 3.6 GiB because Vulkan refuses a larger single buffer (llama.cpp #33817);
4096+ MiB measured *slower*, and misses must be computed on the GPU
(`--moe-cache-cpu-share 0`) or the cache is slower than no cache.

KV type is also a measured trade (`tools/qwen-kv-ab.ps1`): **f16 is 33% faster per token**
than q8_0 at short context (20.21 vs 15.22 tok/s), but f16 costs 5.4 GiB at 262,144 and
starves the cache, so the long window uses q8_0. `tools/qwen-serve.ps1` picks per context.

Quant attempts, for the record:

| expert variant | size | decode | quality |
|---|---:|---:|---:|
| original IQ2_xxs/xs/s | 9.09 GiB | 13.7 tok/s | **9/10** |
| `q1_0`, requantized from IQ2 | 4.32 GiB | 50.8 tok/s | **0/10** |
| `q2_0`, requantized from IQ2 | 8.64 GiB | 30.1 tok/s | **0/10** |
| one layer at `q8_0` (control) | +0.5 GiB | — | **9/10** |

The control proves the requant tooling is sound, and `test-backend-ops` confirms the
`q1_0`/`q2_0` kernels are numerically correct, so the damage is **double quantization**:
the source is already 2-bit and a second 2-bit grid roughly doubles the error.

**Honest ceiling on this card: ~15.6 tok/s at a 250K window with 9/10 quality** (20 tok/s at
shorter context). Reaching 40–50 tok/s here needs fewer expert bytes at unchanged quality,
i.e. expert pruning (REAP at 25% is documented as near-lossless on this architecture, and a
192-expert MLX build of this exact model reports 9/10) — that is a build project, not a flag.

**Do not quote the 50 tok/s number as a working configuration.** It was measured, and the
model at that setting scores 0/10.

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
  `TdrDelay`/`TdrDdiDelay` are set to 60 s (`tools\set-tdr.ps1`); it takes effect on reboot.
  The Oct 16 build is still in the driver store if a rollback is ever needed
  (`docs/gpu-tdr-and-prefill.md`).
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
