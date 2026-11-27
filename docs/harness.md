# Existing harness inspection and reuse

The existing harness on this machine is Machina (`C:\Users\kiash\machina`), with its
evaluation runner in `C:\Users\kiash\machina-rsi\orchestrator`.

## Entry points and configs

| Piece | Path | Role |
|---|---|---|
| Evidence schema | `machina/bench/ledger.py` | `TaskSpec`, `TaskLockbox`, `RunRecord`, `Ledger`, percentiles |
| Suite runner | `machina-rsi/orchestrator/bench_runner.py` | four-task agent fitness suite, JSON results |
| Session creation | `machina-rsi/orchestrator/new_session.py` | creates a Machina session for the suite |
| Model bridge | `machina-rsi/orchestrator/model_bridge.py` | TCP bridge to a local llama-server |
| Config | `machina-rsi/README.md`, `bench/tasks-baseline/` | fixed model/context and frozen tasks |

## Smoke test run

```powershell
cd C:\Users\kiash\machina
.\.venv\Scripts\python.exe -m pytest tests/test_bench_ledger.py -q
```

Observed: **7 passed** (1 pytest-asyncio deprecation warning). This is the harness's
portable smoke test; no model or GPU is required.

## What the harness can and cannot verify

Can verify, for agent-task runs:

- actual input/output token counts (`tokens_in`, `tokens_out`),
- wall time, turns, tool calls,
- peak context tokens,
- pass/fail from an external checker,
- cache-read/write tokens when the provider reports them.

Cannot verify, for a raw 500K prefill:

- cold prefill time or prefill throughput separately from decode,
- generated-token count from raw llama.cpp `timings` / `cache_n`,
- peak VRAM or process RSS,
- page-file growth or hard faults,
- no truncation, context shift, or prefix reuse at the llama.cpp level.

`bench_runner.py` drives Machina's agent loop with a 65,536-token context budget and
compaction. It is not a raw single-shot 500K prefill path, and its timeouts are sized for
agent tasks. Using it for the 500K proof would measure the agent harness, not the model.

## What was reused

- `machina.bench.ledger.RunRecord` as the evidence record shape.
- `Ledger` append-only JSONL with canonical deduplication.
- `percentile` semantics for small samples where needed.

`results/ledger.jsonl` is written by importing Machina's ledger directly:

```python
from machina.bench.ledger import Ledger, RunRecord
```

No Machina file was modified.

## What was added alongside

- `scripts/watchdog.ps1`: kills a server on a 5-minute log stall or 512 MiB page-file growth.
- `scripts/make_retrieval.py`: builds the separate retrieval fixture from real text.
- `scripts/score_retrieval.py`: deterministic contains/forbidden scoring.
- `tests/test_evidence.py`: validates raw token accounting, `cache_n = 0`, no truncation,
  no context shift, page-file delta, and the allocation-only label.

Inference telemetry comes from llama.cpp's native `/completion` `timings` and Windows
performance counters (`GPU Process Memory`, `Process`, `Paging File`, `Memory`). It is
collected alongside the run, not inside Machina.
