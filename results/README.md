# Results

| File | Contents |
|---|---|
| `summary.md` | measured ladder, 500K gate, diagnosis, next change |
| `manifest.json` | pinned hashes, builds, fixtures, per-run metrics, status |
| `ledger.jsonl` | append-only Machina `RunRecord` JSONL (one line per run) |
| `raw/<tag>/` | raw server logs, counters CSV, SSE timings, load/page-file notes |

`results/raw/<tag>/sse.tsv` is the request stream with the `prompt` field replaced by
`<omitted>` so prompt bodies are not committed. Timings, token counts, `cache_n`,
`truncated`, and content tokens remain. `request.json` files are git-ignored for the same
reason.

The ledger uses `machina.bench.ledger.RunRecord` from the existing Machina harness. The
inference-specific fields are in `artifacts`; Machina was not refactored.

Status: the largest verified cold run is 128K. The 500K cold attempt failed at 17.6% by
device loss; the allocation-only runs are labelled as such. No file
here claims a 500K cold prefill.
