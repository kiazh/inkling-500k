# Quality evaluation: baseline vs global cross-pass KV

Date: 2026-11-28. Status: harness built, portable self-test and dry-run pass.
GPU runs are **not** in this change; the GPU owner is Track M4 prefill, and the
harness refuses to launch while a llama-*/prefill/vk-bench/strata process is
visible. Raw results will be committed only when the runs happen.

This harness compares `INKLING_KV_SHARE=none` (baseline) with
`INKLING_KV_SHARE=global` on the **same patched llama.cpp b12810 tree**, the same
model, the same prompts, and the same placement at each context. Only the KV
share mode changes. It is a 4K/32K/128K quality harness, not a 500K run. It makes
no 500K completion and no 40/50 tok/s claim.

## What is measured

| Stage | Contexts | Prompt | Metric |
|---|---|---|---|
| `ppl` | 4K context | `fixtures/prompt-32k.txt`, four 4K chunks (16,384 tokens) | `llama-perplexity` final estimate and per-chunk PPL |
| `retrieval` | 4K / 32K / 128K | generated `fixtures/needle-<ctx>-prefix.txt` | 10 questions, greedy, pass/total plus per-item answers |
| `coherence` | 4K / 32K / 128K | `fixtures/prompt-<ctx>.txt` | one forced 128-token continuation at temperature 1.0, seed 42 |
| `memory/KV` | 4K / 32K / 128K | same server runs | global + SWA KV buffers, compute buffers, graph splits, typeperf peaks |
| `decode` | 4K / 32K / 128K | same server runs | server-reported prefill and decode tok/s, p50/p95, TTFT |

Perplexity is deliberately 4K context with a 16K-token corpus. The documented
32K-context PPL attempt aborts with `std::bad_alloc` after tokenization on this
model, on both stock and patched binaries; that is a tool/graph allocation limit,
not a sharing result. Long-context quality is therefore covered by retrieval and
coherence at 32K/128K, not by 32K/128K PPL.

## Fairness controls

- **One binary for both modes.** The default is
  `build/llama-b12810-xkv/build-vulkan/bin/llama-server.exe` and
  `llama-perplexity.exe` from the cross-pass tree. `none` in that tree reproduces
  the stock PPL exactly (per `docs/cross-pass-kv.md`).
- **Only `INKLING_KV_SHARE` differs** between the two runs. The harness sets it
  explicitly and records it in `argv.json`.
- **Same prompt files.** The two modes read the same PPL, retrieval, and
  coherence files. The fixture SHA-256 values are in `manifest.json`.
- **Same placement per context.** Defaults are `--n-cpu-moe 0` at 4K and 32K and
  `--n-cpu-moe 6` at 128K, identical for both modes. This is the documented
  all-GPU choice for 4K/32K and the verified 128K placement. Do not change
  placement between modes.
- **Same KV type.** `-ctk q4_0 -ctv q4_0`, `-fa on`, `-b 2048 -ub 256`.
- **Cold requests.** `cache_prompt=false` and a fresh server per context/mode.
  The harness records `cache_n` and warns if it is not 0.

## Retrieval design and scoring

Each context gets one prompt with six inserted facts at 5/25/50/60/75/95% of the
real document, plus ten questions:

- five single-needle questions (one per depth),
- one numeric single-needle question (`4172` vs `4173`),
- two hard-distractor questions (`green` vs `red`, `silver wolf` vs `bronze`),
- one multi-hop question joining the courier and the sealed letter,
- one real-document question (`Tolstoy`).

The prompt asks for one numbered line per question and no explanation. The
model may still reason; the full `content` and `reasoning_content` are saved.

This is one cold multi-question request per context/mode because per-question
prefix reuse is not available for this model. The server log says:

```
forcing full prompt re-processing due to lack of cache data
(likely due to SWA or hybrid/recurrent memory, ...)
```

A separate request per question would therefore cost another full 128K prefill
per question (about 88 minutes each on this box). The multi-question form keeps
the run bounded while still testing retrieval at each depth. A `cache_n != 0`
would be recorded as a warning; it is not assumed.

Scoring is deterministic and conservative:

- If the model emits a numbered answer, that line is the candidate. Required
  terms must be present and forbidden distractor terms must be absent.
- If there is no numbered answer, the whole output is the lenient fallback:
  required terms only. Forbidden terms are not applied there because the model
  may quote the document's decoy while reasoning.
- The result is `passed/total`, with every item's candidate, source, missing
  terms, and forbidden hits in `retrieval.json`. There is no hidden aggregate.

The heuristic is a screen, not a semantic grader. Read `retrieval.txt` and the
per-item JSON before drawing a conclusion. If the numbered list is cut off at
128 tokens, rerun only the retrieval stage with a larger `--n-predict`; the
coherence stage should stay at 128 tokens.

## Coherence design

One request per context/mode uses the real prompt's own summary instruction and
forces `n_predict=128`, `temperature=1.0`, `seed=42`, `ignore_eos=true`. The 128
token output is saved as `coherence.txt`; `coherence.reasoning.txt` is separate.

The portable screen flags empty/non-printable output, low unique-word ratio, and
a repeated 6-gram. It does not prove coherence. The output is the evidence; the
screen only catches obvious degeneration and repetition. A run whose
`predicted_n` is not 128 is marked `forced_128=no`.

## Memory, KV, and decode

From the server startup log the harness records:

- every `Vulkan0 KV buffer size` (global and SWA), their sum, and the per-buffer
  values,
- `Vulkan0` and `Vulkan_Host` compute buffer sizes,
- graph splits and `n_ctx`,
- the loop line (`3 passes`, cache slots, share mode).

From `typeperf` (2 s samples, started after the server process exists) it records
peak adapter dedicated/shared, peak process private/working set, minimum
available RAM, and peak page-file percent. Page-file MiB before/after comes from
`Win32_PageFileUsage`. A 2 s sample can miss a shorter peak; the number is a
sample, not an exact high-water mark.

Decode tok/s, prefill tok/s, TTFT, p50/p95, and `predicted_n` come from the
server's own `/completion` timings. The coherence request is the primary decode
measurement because it is a fixed 128-token generation; the retrieval request's
timings are also recorded.

## Commands

Portable checks (no GPU, no server, no model load):

```powershell
python scripts\quality_eval.py --self-test
```

Dry run (writes fixtures and the exact commands; does not start a server,
perplexity, or typeperf):

```powershell
python scripts\quality_eval.py --dry-run --tag quality-eval-dry-run
```

Optional context-fit check. `llama-tokenize` is CPU-only but does load the model
on the host; run it when the GPU owner is idle to avoid host-RAM contention:

```powershell
python scripts\quality_eval.py --dry-run --check-tokens --tag quality-eval-dry-run
```

Full comparison, when the GPU is free:

```powershell
python scripts\quality_eval.py --tag quality-20261128 --stage all
```

Partial stages (recommended for the first pass because 128K dominates the cost):

```powershell
python scripts\quality_eval.py --tag quality-ppl --stage ppl
python scripts\quality_eval.py --tag quality-4k-32k --stage retrieval --contexts 4k,32k
python scripts\quality_eval.py --tag quality-128k --stage coherence --contexts 128k
```

The harness exits 2 without launching if a llama-*/prefill/vk-bench/strata
process is visible. It re-checks before every PPL and server run. If the guard
fires mid-series, remaining cases are skipped and the partial summary is still
written.

If the harness itself is killed, check `results/raw/<tag>/<context>-<mode>/server.pid`
and stop that process. The per-run watchdog is a second guard: it kills the
server on a 20-minute log stall, a 512 MiB page-file growth, or the request
deadline, and writes `watchdog.txt`.

## Cost

The full `--stage all` run is dominated by 128K: two cold prefills per mode
(retrieval and coherence), about 88 minutes each at the verified 24.6 tok/s, so
roughly six hours for the 128K pair plus about 35 minutes at 32K and a few
minutes at 4K and for PPL. Treat that as an estimate, not a promise; the server
timings in `summary.json` are the measured values.

## Output layout

```
results/raw/<tag>/
  manifest.json                 inputs, hashes, argv
  summary.json                  all rows, per-item retrieval, memory
  summary.md                    comparison tables
  ppl-<mode>/                   argv.json, stdout.log, stderr.log, result.json
  <context>-<mode>/             server argv/pid, stderr, counters.csv,
                                retrieval.sse.tsv, retrieval.txt,
                                retrieval.reasoning.txt, retrieval.json,
                                coherence.sse.tsv, coherence.txt,
                                coherence.reasoning.txt, coherence.json,
                                watchdog.txt (if it fired), result.json
```

Fixtures are generated under `fixtures/` (`needle-<ctx>-prefix.txt`,
`needle-<ctx>-questions.json`, `needle-<ctx>-meta.json`) and are git-ignored.
Raw results are evidence, not a claim; commit them only with the run that
produced them.

## How to read the comparison

- **PPL:** the harness prints the delta against `none`. The cross-pass note's
  gate is `<= 10%`. The prior 16,384-token measurement was 8.3848 -> 8.9100
  (+6.27%); that is context for the expected result, not a result of this
  harness until it is rerun.
- **Retrieval:** compare `passed/total` and the failed ids at each context. A
  score is only comparable when both modes used the same probe and both
  `cache_n` values are 0.
- **Coherence:** read the 128-token output. The screen can pass a locally
  repetitive but still readable answer, and can fail a terse but valid one.
- **KV:** global sharing should halve the global-attention KV; the SWA KV is
  unchanged. The total-KV reduction is smaller at 4K than at 128K. The compute
  buffer is not expected to halve.
- **Decode:** the 32K cross-pass reference was 30.44 -> 31.14 tok/s (+2.30%) and
  temp 1.0 was 29.46 -> 30.16. The 128K global decode has not been measured;
  19.76 tok/s is the baseline 128K result. Do not project a 128K number from 32K.

## Non-claims

- No 500K completion, no 500K decode, no 40 tok/s, no 50 tok/s.
- No claim that global sharing is free: the measured PPL cost is the result.
- No claim from allocation-only logs, partial prefills, or a single heuristic
  score. The raw outputs are the evidence.
- No OS, driver, page-file, or model-quant changes. The harness uses the
  existing q4_0 K/V and the existing model.

## Prior measured reference (not produced by this harness)

These are the committed cross-pass numbers the harness is designed to
reproduce or challenge; they are not rerun here.

| Measurement | Baseline `none` | `global` | Source |
|---|---:|---:|---|
| PPL, 16,384 tokens | 8.3848 | 8.9100 (+6.27%) | `docs/cross-pass-kv.md` |
| 32K decode tok/s | 30.44 | 31.14 (+2.30%) | same |
| 32K temp 1.0 tok/s | 29.46 | 30.16 | same |
| 32K total KV MiB | 380.25 | 218.25 | same |
| 128K decode tok/s | 19.76 | not measured | `docs/MASTER-HANDOFF.md` |

The 128K baseline is a cold 129,434-token prompt at q4 KV / `ncmoe6`; the global
128K decode is not measured. No 40/50 claim follows from any row above.
