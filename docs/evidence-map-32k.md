# 32K/64K evidence map

Every value below is tied to a raw artifact. `cold-64k-q4-stock-v2` and `cold-32k-q8`
verify 256 generated tokens; the q4, f16 and patched 32K rows are controls or comparisons.

| Run | Prompt | Gen | KV | Prefill | Decode | p50/p95 | Page-file delta | Raw artifact |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `cold-64k-q4-stock-v2` | 64,526 | **256** | q4/q4 | 3,144.09 s / 20.52 tok/s | 12.23 s / 20.84 tok/s | 47.69/48.30 ms | -28 MiB | `results/raw/cold-64k-q4-stock-v2/` |
| `cold-32k-q8` | 32,554 | **256** | q8/q8 | 1,378.48 s / 23.62 tok/s | 12.91 s / 19.76 tok/s | 50.28/50.93 ms | -8 MiB | `results/raw/cold-32k-q8/` |
| `cold-32k-f16` | 32,554 | 64 | f16/f16 | 459.9 s / 70.80 tok/s | 11.56 s / 5.54 tok/s | 180.06/181.24 ms | -2 MiB | `results/raw/cold-32k-f16/` |
| `cold-32k-q4-ub1024` | 32,554 | 64 | q4/q4 | 1,297.0 s / 25.11 tok/s | 2.84 s / 22.57 tok/s | 43.82/44.30 ms | -57 MiB | `results/raw/cold-32k-q4-ub1024/` |
| `patched-32k-q8` | 32,554 | 64 | q8/q8 | 1,127.05 s / 28.88 tok/s | 2.78 s / 23.04 tok/s | 43.01/43.19 ms | +19 MiB | `results/raw/patched-32k-q8/` |
| `cold-4k-f16-clean` | 3,843 | 32 | f16/f16 | 23.43 s / 164.0 tok/s | 1.24 s / 24.97 tok/s | 39.22/39.44 ms | -1 MiB | `results/raw/cold-4k-f16-clean/` |

Raw files per run: `stderr.log` (progress), `progress.csv` (depth bins, where generated),
`sse.tsv` (token events and final `timings`, `prompt` stripped), `counters.csv` (1 s
sampling), `load.txt` (page-file before/after and expected token count), `server.pid`.

Independent checks:

- `prompt_n` in the final `timings` equals `expected_tokens` from `/tokenize` of the
  rendered prompt.
- `cache_n = 0` for every cold run.
- `truncated = false`.
- No `context shift` line in `stderr.log`.
- `patched-32k-q8` is a separate compact-bias comparison; it is **not** the stock control.

The q8 run is the only one with 256 generated tokens; the q4/f16/patched runs are controls
with 64 tokens. Do not mix their decode numbers as if they were the same sample size.
