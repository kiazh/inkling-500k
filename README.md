# Inkling 2 Mini at 500K on one RX 6700 (10 GB VRAM / 16 GB RAM)

Status: **measured; target not reached**. The largest verified cold run is **129,434
prompt tokens -> 256 generated** at 128K context. The 500K allocation fits at
`-ub 256` with `--n-cpu-moe 14`, but the cold attempt **failed at 88,064 / 500,010 tokens
(17.6%)** with a Vulkan device loss after spilling 4.1 GiB into shared GPU memory. It also
projected beyond the 30-hour ceiling: marginal prefill was 6.73 tok/s at 88K. The 500K
graph carries a 3.2 GiB compute arena with 62 scheduler splits. See `results/summary.md`
and `results/manifest.json`. Nothing below claims a 500K cold success.

## Target

- Model: Thinking Machines Inkling 2 Mini, text only, Unsloth UD-IQ2_XXS GGUF
- Hardware: one AMD Radeon RX 6700 (10 GB), Intel i7-8700, 16 GB RAM, Windows 11
- Primary proof: one previously unseen real prompt with **≥ 500,000 model tokens**
  including the chat template, then **256 generated tokens**, cold, with no swap, OOM,
  truncation, context shift, or prefix reuse.
- Stretch: 8 tok/s decode. Not a requirement.

Retrieval is a separate run on the same document and is labelled as such. Synthetic
allocation, append, and snapshot runs are not cold success.

## Measured result

| Metric | Value |
|---|---|
| Largest verified cold context | 128K (135,168 cells) |
| Prompt tokens / generated | 129,434 / 256 (128K q4); 64,526 / 256 (64K q4); 32,554 / 256 (32K q8) |
| Prefill | 24.6 tok/s q4 at 128K; 20.5 at 64K; 25.1 q4 / 23.6 q8 / 70.8 f16 at 32K |
| Decode | 19.8 tok/s q4 at 128K; 20.8 at 64K; 22.6 q4 / 19.8 q8 / 5.5 f16 at 32K |
| Decode p50 / p95 | 50.08 / 51.53 ms (128K); 47.69 / 48.30 ms (64K); 50.28 / 50.93 ms (32K q8) |
| Peak VRAM / RSS | 9,112 / 8,460 MiB (128K); 9,567 / 9,557 MiB (64K); 9,443 / 8,933 MiB (32K q8) |
| Page-file delta | +13 MiB at 128K; 0 MiB on completed 4K/32K runs |
| 500K allocation | PASS at ub256, q4 KV, `--n-cpu-moe 14`, 0 MiB page-file delta |
| 500K fixture | 500,010 rendered tokens including template (verified by tokenizer) |
| 128K cold | PASS: 129,434 tokens, 24.63 tok/s prefill, 19.76 tok/s decode, 9,112 MiB adapter, +13 MiB |
| 500K cold prefill | FAILED at 88,064/500,010 tokens: device lost, 4.1 GiB shared, 155 MiB free, 10.36 tok/s at failure |
| Retrieval | partial; 32K safety refusal + repetition, 7 questions not run (no prefix reuse) |

The stock 32K run is cold: `timings.cache_n = 0`, `prompt_n` equals the independently
tokenized rendered prompt, `truncated = false`, and no context-shift line appears.

## Pinned inputs

| Input | Pin |
|---|---|
| llama.cpp | b12810, commit `ca123ba76`, Windows x64 Vulkan prebuilt |
| llama.cpp archive SHA-256 | `134e518ee19a7c9d27b478a0d0817ce4e5f11b4f0d4f721dee8cbde2fc8017ee` |
| Model | `models/Inkling-2-Mini-UD-IQ2_XXS.gguf`, 8,486,237,632 bytes |
| Model HF LFS SHA-256 | `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544` |
| Document | *War and Peace*, GITenberg mirror of Project Gutenberg #2600 |

The build and model are git-ignored; `results/manifest.json` records the local hashes.

## Layout

```text
configs/experiment.example.json   pinned build/model and the run matrix
configs/budget.json               wall-clock/page-file budget for this pass
docs/environment.md               measured host/GPU/build/model inventory
docs/runbook.md                   exact commands and promotion rules
fixtures/                         prompt fixtures (git-ignored, contain document text)
models/                           GGUF weights (git-ignored)
build/                            pinned llama.cpp binaries and reference text (git-ignored)
results/raw/                      raw server/counter logs per run
results/ledger.jsonl              Machina RunRecord-format evidence
results/summary.md                measured summary and largest verified cold run
SUMMARY.md                        standalone summary of the whole effort
```

## Reproduce

See `docs/runbook.md`. In short:

```powershell
cd C:\Users\kiash\inkling-500k
.\build\b12810-vulkan\llama-cli.exe --version   # b12810 / ca123ba76
.\build\b12810-vulkan\llama-server.exe -m .\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  -c 4096 -ngl 99 -fa on -ctk f16 -ctv f16 --no-context-shift --jinja `
  --host 127.0.0.1 --port 8091
```

The cold request uses `/apply-template` then `/completion` with `cache_prompt=false`,
`return_progress=true`, and `timings_per_token=true`; `timings.cache_n` must be 0 and
`timings.prompt_n` must equal the independently tokenized rendered prompt.

## Harness reuse

The existing Machina benchmark harness was inspected and its smoke test run:

- Entry point: `C:\Users\kiash\machina\machina\bench\ledger.py` (`TaskSpec`,
  `TaskLockbox`, `RunRecord`, `Ledger`).
- Executable suite runner: `C:\Users\kiash\machina-rsi\orchestrator\bench_runner.py`.
- Smoke test: `pytest tests/test_bench_ledger.py` → 7 passed.

Machina is an agent-evaluation harness. It records token counts, wall time and peak
context, but it has no cold-prefill path, no prefill/decode split, and no VRAM/RAM/swap
sampler. It cannot execute a raw 500K prefill. No refactor was made. Its ledger format is
reused for the run records, and the missing metrics are collected from llama.cpp's native
timings and Windows performance counters alongside the run.

## Non-goals

Training, vision, a custom server, multi-GPU, 1M context, or a custom engine without a
measured blocker. System drivers, kernel settings, and the global page file are not
modified.
