# 26B MoE on a 10 GB RX 6700

Two things live in this repo, and you should pick one:

- **[Pick Qwen](#pick-qwen--a-daily-driver)** if you want a usable daily model. Qwen4-35B-A3B (3B active, sparse QSA attention) under llama.cpp. Expect **~30–40 tok/s at 128K**, and 256K if the RAM allows. This is the fast path.
- **[Pick Inkling](#pick-inkling--500k-on-10-gb)** if you need **500,000 tokens of context on one 10 GB card**. That is what this engine was built for, and it works: 6/10 quality at 5–13 tok/s. Nothing else on this hardware does 500K.

## Summary

| | Inkling-2-Mini (this engine) | Qwen4-35B-A3B (llama.cpp) |
|---|---|---|
| Active params / token | 5.4B | **3B** |
| Long-context attention | 8 dense global layers | **QSA, ~2K selected keys** |
| **128K decode** | **9/10, 45–76 ms = 13–22 tok/s** | ~30–40 tok/s *(expected, see below)* |
| **500K decode** | **6/10 (5/10 quote-verified), 5–13 tok/s** | 512K needs 32 GB RAM; 16 GB caps near 256K |
| Prefill 500K | 151.7 min (51.8 tok/s) | — |
| VRAM / RAM | 10 GB / 16 GB | 10 GB / 16 GB |

**What is measured here:** everything in the Inkling column, with raw logs under `results/raw/` and a commit per result.
**What is not:** the Qwen column is extrapolated from [Bantam](https://github.com/mohamed-rabee3/bantam)'s GTX 1660 SUPER numbers (31 tok/s at 128K on a slower card). It has not been run on this box yet — that is the first thing to do if you pick Qwen.

**Honest ceiling:** single-stream decode of this Inkling model on this card tops out at **~27 tok/s** (measured: the 2-bit weight stream runs at 139–196 GB/s; a decode-free read does 315). 50 tok/s at 500K is above what the hardware does with this model, and the measurements are in `docs/ceiling-audit.md`.

---

## Pick Qwen — a daily driver

**Why:** 1.8× fewer active params, and its attention *selects* ~2K keys instead of reading all 500K. That combination is 1.3–2× faster at 512K on a *slower* card than ours.

**What you need:**
- `Qwen4-35B-A3B` UD-IQ2_XXS GGUF (~11 GB)
- llama.cpp with **Vulkan** (this is AMD; the CUDA patches in Bantam/Extensa do not apply)
- 16 GB RAM is the limit: expect **128K comfortable, ~256K ceiling, 512K not on this box**

**Status:** not yet measured here. The plan is in `docs/` — download, run `llama-server` with `-ngl 99 -fa on -ctk q4_0`, measure 128K decode and the same 10-question QA.

---

## Pick Inkling — 500K on 10 GB

**Why:** it is the only configuration on this hardware that holds a half-million-token document, and it is fully measured.

**Measured results (this box, this repo):**

| | result | log |
|---|---|---|
| 500K prefill | 9,103 s = 151.7 min, 54.9 tok/s, 8.63 GB device | `results/raw/prefill-chain/` |
| 500K decode | 8.18 GB/token, 5–13 tok/s depending on window | `results/raw/quality-500k/` |
| 500K QA | **6/10 machine, 5/10 quote-verified** (`temp 0.6` + family 4-gram ban) | `docs/qa-500k-audit.md` |
| 128K decode | 45–76 ms, **13–22 tok/s**, **9/10** | `docs/quality-500k.md` §12 |
| Attention requantize (IQ4_XS) | attention bytes 1.244 → 0.719 GB/token, −13% p50 | `docs/ceiling-audit.md` §2c |

**Run it** (from `rust-engine/`, after a prefill checkpoint exists):

```powershell
# 128K — the good cell (9/10)
.\target\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c7 --ctx 131072 `
  --plan ..\fixtures\serve-500k-expert-plan.txt `
  --questions ..\fixtures\qa-gt16k-serve.tsv `
  --decode 320 --temp 0.6 --top-p 1 --no-repeat-ngram-family 4 `
  --skip-fast-check --out answers.md

# 500K — the research cell (6/10)
# same, with: --ckpt-tag srv30 --ctx 499995
```

Checkpoints: `c7` = 128K artifact (131,072 keys), `srv30` = 500K (499,995 keys).

**What does not work, with numbers:**
- **The verify/speculative path.** A 4-row pass costs ~81 ms per row — 78% of a full m=1 token — so speculation is slower than plain decode at every draft length (`docs/union2.md`, `docs/mtp-port.md`).
- **KV compression below 97 B/key.** The output is a near-cancellation (dropping 0.094% of the mass moves it 7.17%), so per-key precision is load-bearing. SRFT, TCQ, block-mean V, sparse V and terminal sharing all failed their quality gates (`docs/kwriter.md`, `docs/breach-500k.md`).
- **Wider formats.** Measured `ns/row`: IQ2_XXS **5.86**, q5_K 10.6, q6_K 11.0, q8_0 13.9 — IQ2 wins on bytes *and* speed.
- **50 tok/s.** Needs ~95% of DRAM on 6 GB; the best sustained measurement here is 62%.

**Why it is slow, precisely:** the token is memory-bound at an arithmetic intensity of 1.24 FLOP/byte (28× below the card's 34 FLOP/byte ridge point), and the 2-bit weight layout reads ~2.1× the sectors it uses. The engine runs at **~97% of the roofline for that layout** — the remaining gap is the layout and the lack of matrix cores, not scheduling (`docs/ceiling-audit.md`, `docs/ffn-r4.md` §22–28).

---

## Repository map

```
rust-engine/        Rust + Vulkan engine: prefill-chain, serve-500k, shaders, benches
docs/               every measurement, including the failures
results/raw/        raw logs behind each number
fixtures/           the 500K prompt ids and the Q&A sets
scripts/            prefill, serve, QA scoring, KV probes, the GPU lock + watchdog
```

The previous README (the long research narrative) is archived at `docs/readme-archive-2026-12.md`.
