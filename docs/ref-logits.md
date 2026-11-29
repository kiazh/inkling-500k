# Reference logits from llama.cpp (b12810, CPU)

Status: **measured**. Raw artifacts and hashes below.

Every correctness check in this repo before 2026-11-29 compared the engine to itself. Text
output is a lossy projection of the logits, so an all-NaN logits bug survived hours of
`cos 1.0` validation. The artifacts in `results/ref-logits/` hold an **external,
independent** numeric reference: llama.cpp's own logits for a fixed 512-token prefix,
produced on the CPU.

## TL;DR

- The pinned b12810 binaries have **no flag that dumps raw float logits**.
  `llama-perplexity --save-all-logits` exists but writes **16-bit quantized log-probs** and
  **skips the last position** of each window (see "Why not --save-all-logits").
  The filtered `--help` output for all six tools is in `results/ref-logits/flag-hunt.txt`.
- We built a 120-line dumper (`scripts/ref-logits-dump.cpp`) that links the **prebuilt**
  `llama.dll` from `build/b12810-cpu-quant/`. No llama.cpp rebuild, no engine edits, no GPU.
- One 512-token single-shot prefill is ~20 s of compute here (`llama-perplexity` reports
  19.99 s per 512-token pass); the full run is ~45 s including
  loading the 7.9 GiB model.
- Sanity: top-1 is `" VII"` (id 198495) after `CHAPTER VI`, `CHAPTER V`, ... in an
  enumerated chapter list. No NaN, no Inf, min/max inside the `tanh` softcap of 30.
- The dump is **bitwise reproducible** across thread counts (6 vs 12 threads: 0 ULP).
- Two llama.cpp CPU attention paths (stock default flash-attn on vs off) differ by
  `max|d| = 1.17`, `cos = 0.9983`. That is the **reference floor**: no engine should be
  expected to beat it against a different kernel path.

## Files

| File | Bytes | What |
|---|---|---|
| `prompt-512.ids` | 2048 | 512 int32 LE token ids, the first 512 of `fixtures/prompt-500k.ids` |
| `prompt-512.txt` | 2138 | detokenized prefix, for human orientation |
| `llama-b12810-cpu-fa.logits.f32` | 800232 | **primary reference**: 200058 float32 LE logits at position 511, stock default flash-attn |
| `llama-b12810-cpu-fa.first4096.f32` | 16384 | first 4096 of the above (ids 0..4095) |
| `llama-b12810-cpu-fa.top32.tsv` | 976 | top-32 at position 511: rank, id, logit, text |
| `llama-b12810-cpu-fa.argmax.tsv` | 27459 | 512-row series: top-1/top-2 id, logit, margin, text per position |
| `llama-b12810-cpu-fa.meta.json` | 737 | build, model sha256, context params, min/max, NaN count |
| `llama-b12810-cpu-nofa.*` | | same five artifacts for `flash-attn = off` (non-FA path) |
| `fa-vs-nofa.txt` | 649 | measured difference between the two paths |
| `flag-hunt.txt` | 1013 | filtered `--help` output of the six tools, the evidence that no raw dump flag exists |

`prompt-512.ids` sha256:
`262ecd64fea807202ee7dad0a09b8a40ac581be61ca7e1b7401affb618bc10d8`

`llama-b12810-cpu-fa.logits.f32` sha256:
`14dc58af34ff4b8381f131e414e755f599a02f567f5bdc5233aa7f5b93a5ceeb`

`llama-b12810-cpu-nofa.logits.f32` sha256:
`885e20893a181f1241e6c9bfadbd682411f97a7906cb6671ce2d9488f2a0f865`

## Exact commands

Regenerate everything with one command:

```powershell
pwsh -File scripts/ref-logits-dump.ps1
```

What that runs, step by step:

```powershell
# 1. 512-token prefix = first 2048 bytes of the fixture (raw int32 LE)
$b = [IO.File]::ReadAllBytes('fixtures\prompt-500k.ids')[0..2047]
[IO.File]::WriteAllBytes('results\ref-logits\prompt-512.ids', $b)

# 2. build the dumper against the PREBUILT DLLs (seconds, no llama.cpp rebuild)
C:\msys64\ucrt64\bin\g++.exe -O2 -std=c++17 -Wno-deprecated-declarations `
  -I build\llama-b12810\include -I build\llama-b12810\ggml\include `
  scripts\ref-logits-dump.cpp `
  build\b12810-cpu-quant\llama.dll build\b12810-cpu-quant\ggml.dll `
  -o build\b12810-cpu-quant\ref-logits-dump.exe

# 3. dump (CPU only; the CPU-only build has no Vulkan backend at all)
build\b12810-cpu-quant\ref-logits-dump.exe `
  models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  results\ref-logits\prompt-512.ids 512 `
  results\ref-logits\llama-b12810-cpu-fa 12 auto

build\b12810-cpu-quant\ref-logits-dump.exe `
  models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  results\ref-logits\prompt-512.ids 512 `
  results\ref-logits\llama-b12810-cpu-nofa 12 off

# 4. first 4096 logits as their own file
$raw = [IO.File]::ReadAllBytes('results\ref-logits\llama-b12810-cpu-fa.logits.f32')[0..16383]
[IO.File]::WriteAllBytes('results\ref-logits\llama-b12810-cpu-fa.first4096.f32', $raw)
```

Arguments: `<model.gguf> <tokens.ids> <n_tokens> <out_prefix> [threads] [flash_attn auto|off]`.

The same script then runs `scripts/ref-logits-compare.py`, which rewrites `fa-vs-nofa.txt`
and exits non-zero if any vector has a NaN/Inf, leaves `[-30, 30]`, or has a duplicate in
its top-32.

## Facts of the dump

| Item | Value |
|---|---|
| llama.cpp build | b12810, commit `ca123ba76`, `1.1.0-dev` |
| Binaries | `build/b12810-cpu-quant/` (CPU-only, no `ggml-vulkan.dll`) |
| Headers/source | `build/llama-b12810/` (same commit as the binaries) |
| Model | `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` |
| Model sha256 | `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544` |
| n_vocab reported by llama.cpp | **200058** (`vocab_size_unpadded`) |
| n_vocab in the engine | 201024 (966 padding rows) |
| n_ctx / n_batch / n_ubatch | 512 / 512 / 512 |
| positions | 0..511, one `llama_process(DECODE)` call, no BOS inserted |
| logits vector | position 511, predicts token 512 |
| softcap | `final_logit_softcapping = 30.0` |
| flash-attn | `auto` (primary) and `off` (secondary) |
| max top-1 logit over all 512 positions | 29.6009 (FA) / 29.5887 (noFA) |
| min / max at position 511 | -12.115 / 23.622 (FA), -12.115 / 23.880 (noFA) |
| NaN / Inf | 0 / 0 |
| top-32 | 32 distinct ids |

The model sets `tokenizer.ggml.add_bos_token = false`, so the ids file is fed verbatim with
no BOS substitution. That makes this prefix exactly reproducible from the `.ids` file.

The loader prints two warnings that are expected and do not affect the numbers:
`special_eos_id is not in special_eog_ids` (tokenizer config note) and
`llama_kv_cache_iswa: using full-size SWA cache` (512 < `sliding_window = 1024`, so every
layer attends to the full 512-token window here).

## Sanity: the prefix and the prediction

The 512-token prefix ends in an enumerated chapter list, so the next token is highly
constrained and easy to check by eye:

```
... CHAPTER III ... CHAPTER IV ... CHAPTER V ... CHAPTER VI ... CHAPTER
```

top-32 at position 511 (FA, primary):

```
1  198495  23.6216  " VII"
2  198353  17.4506  " VI"
3  149975  17.3861  " V"
4     220  16.8846  " "
5   68014  16.2551  "\n\n"
6  199084  15.7863  " XVII"
7  198566  15.6498  " VIII"
8      50  15.4318  "S"
```

The per-position series reads `CHAPTER III`, `CHAPTER IV`, `CHAPTER V`, `CHAPTER VI` at
positions 499-510 with margins of 2.8-8.9 logits. Position 511 then predicts `" VII"`.

## Why not `--save-all-logits`

`llama-perplexity --save-all-logits FILE` is the only logits-dumping path in b12810. Its
format (`tools/perplexity/perplexity.cpp`, `log_softmax`) is:

- per row: 4 `uint16` slots holding `float scale` and `float min_log_prob`, then
- `n_vocab` `uint16` values: `logits[i]` quantized to `[min_logit, max_logit]` where
  `min_logit = max(min_logit, max_logit - 16)`, step `(max-min)/65535` (2.44e-4 here).

So it is a 16-bit **rank** of the logit, not the float value, and it writes only positions
`n_ctx/2 .. n_ctx-2` - the final position (the one that predicts the next token) is not in
the file at all. Good for PPL and KL, not for a bisect that needs real numbers.

## Cross-validation against llama.cpp's own tool

`llama-perplexity -c 512 --chunks 1 --save-all-logits` on `fixtures/prompt-500k.txt`
re-tokenizes to **exactly** the same 512 ids (verified), and its quantized rows cover
positions 256..510. Comparing its dequantized argmax to our `argmax.tsv`:

| path | argmax agreement, 255 positions |
|---|---|
| flash-attn `auto` | **255 / 255** |
| flash-attn `off` | 254 / 255 |

The single noFA mismatch is position 366: our top-1 is id 21 at 27.9546, id 20 at 27.8982
(margin 0.056), and perplexity's row picks id 20. 0.056 is 231 quantization ticks, so this is
a **real** difference between the FA and non-FA kernels, not quantization. That is the same
effect quantified in `fa-vs-nofa.txt`.

## Determinism

Re-running the dump with `-t 6` instead of `-t 12` produced a **byte-identical**
`logits.f32` (0 ULP). The CPU kernels split work by output row, so thread count does not
change the reduction order on this graph.

## Using this in a bisect

1. Feed the engine exactly `prompt-512.ids`, single 512-key checkpoint, one prefill, and
   take the logits that predict token 512.
2. Slice the engine's logits to the first **200058** entries before comparing; entries
   200058..201023 are padding that llama.cpp never emits.
3. Compare against `llama-b12810-cpu-fa.logits.f32` (stock default) as the primary target.
   Keep `nofa` for a second reading.
4. Expected tolerances, given the measured reference floor of `cos 0.9983, max|d| 1.17`
   between two llama.cpp kernels:
   - healthy: `cos >= 0.999` vs one of the two files, identical top-1 id, top-32 overlap >= 30;
   - suspicious: same top-1 but `cos < 0.99`, or top-32 overlap < 25;
   - broken: NaN/Inf anywhere, or top-1 id differs with margin > 1 logit.
5. A NaN or all-zero vector at position 511 is a hard fail; the reference has
   `min = -12.115`, `max = 23.622`, and the top-32 spans `23.62 .. 13.04`.

## Extending to 4K later

Change `512` to `4096` in the dumper invocation and slice 16 KB of ids. Two things change at
that length and must be recorded with the new dump:

- `sliding_window = 1024` now actually masks the 18 SWA layers, so the SWA path is exercised;
- the full logits vector stays 800232 bytes, but `argmax.tsv` becomes 4096 rows.

No code change is needed. The dump cost grows roughly linearly (~20 s of compute per 512
tokens on this CPU).
