# Handoff

## Result

- **Largest verified cold run:** 128K, `cold-128k-q4-ub256-ncmoe6`.
  - 64,526 prompt tokens including template -> 256 generated.
  - Prefill 3,144.09 s (20.52 tok/s); decode 12.23 s (20.84 tok/s).
  - Decode p50 47.69 ms, p95 48.30 ms.
  - Peak adapter 9,567 MiB, peak working set 9,557 MiB, page-file delta -28 MiB.
  - `cache_n=0`, `truncated=false`, no context-shift line.
- **128K:** PASS. `cold-128k-q4-ub256-ncmoe6` processed all 129,434 prompt tokens in
  5,254.7 s (24.63 tok/s) and generated 256 in 12.90 s (19.76 tok/s), p50 50.08 ms,
  9,111.9 MiB adapter, page-file +13 MiB, `cache_n=0`, `truncated=false`. KV 1,188 + 56 MiB,
  compute 493 MiB, 14 splits, `--n-cpu-moe 6`, ub256. The earlier ub512/`--n-cpu-moe 2`
  attempt failed at 104,448 tokens with a device loss caused by shared-memory spill.
- **500K:** cold run in progress (`cold-500k-q4-ub256-ncmoe14-t8`), not a result yet.
  q4 KV, `--n-cpu-moe 14`, ub256, `-t 8 -tb 12`, 500,736 cells; allocation was 9,501 MiB
  adapter with 0 MiB page-file delta. First 8K prompt tokens processed at 18.7-19.5 tok/s,
  62 graph splits, page-file stable.
- **500K fixture:** 500,010 rendered tokens including template, verified by
  `/apply-template` + `/tokenize`.
- **Projection:** the 64K quadratic fit projected 128K at 2.45 h; the measured run took
  1.46 h, so the 24.09 h 500K projection is pessimistic. The live 500K job is the measured
  source of truth. 128K/500K run under explicit operator approvals, not the 90-minute
  default.
- **Retrieval:** partial. One 32K query refused a secret-like needle; one benign 32K query
  found the fact then repeated it (scorer class `repetition`). Seven questions were not run
  because prefix reuse returned `cache_n=0`; each would need another ~22-minute prefill.

## Task state

| Group | State |
|---|---|
| 1-10 evidence/repro | Done, with mask/arena attribution still partial |
| 11-14 exact path | Mask audit done; per-tensor and per-op attribution partial/not run |
| 15-20 chunked/upstream | PR #32752 head built and rejected on 4K throughput; no chunked promotion |
| 21-27 retrieval/backend | Benign fixtures/scorer done; 32K results are refusal/repetition, 7 not run; cache reuse not observed; RADV blocked |
| 28-30 64K/refit | 64K passed; 128K blocked by budget; 64K fit done |
| 31-40 sparse | Skipped/blocked; separately scoped plan in `docs/sparse-scope.md`; no sparse claim |
| 41-50 500K/handoff | 500K preflight done; cold 500K blocked; this handoff |

Detailed status: `docs/next50-status.md`.

## Tests and commands

```powershell
cd C:\Users\kiash\inkling-500k
python -m unittest discover -s tests -v                 # 18 tests
C:\Users\kiash\machina\.venv\Scripts\python.exe -m pytest `
  C:\Users\kiash\machina\tests\test_bench_ledger.py -q  # 7 passed
```

Raw 64K evidence: `results/raw/cold-64k-q4-stock-v2/`.
Ledger: `results/ledger.jsonl` (Machina `RunRecord`).
Manifest: `results/manifest.json`.

## Branch and diff

- Stock control: b12810 `ca123ba76`, `build/b12810-vulkan/`.
- Compact-bias experiment: `patches/inkling-compact-bias-b12810.patch`, not promoted;
  +22% at 32K only.
- Chunked-mask PR head `f08810c`: `build/llama-chunked-pr/`, rejected; 4K 96.4 vs 173.9
  tok/s prefill and 194 splits.
- No new engine, SSD backend or cross-pass sharing was built.

## Next decision

The 128K rung passed and the 500K cold run is in progress under the 30-hour approval
(`cold-500k-q4-ub256-ncmoe14-t8`). While it runs, do not start a second GPU job. When it
finishes, record the measured prefill time, decode rate, p50/p95, peak VRAM/RSS, page-file
delta, `cache_n`, `truncated`, and output quality, then decide:

1. If 500K completes without swap or device loss, the capacity target is met and the
   remaining gap is decode speed; 40 tok/s is excluded by DRAM bandwidth (99% of peak at
   37.4 tok/s all-GPU), so the only honest upgrade is a >=16 GB GPU or a smaller model.
2. If 500K fails by page-file growth or device loss, retry is not justified on this host;
   the failure is recorded as capacity, not timeout.
3. Linux/RADV remains the untested external comparison; it needs operator authorization.

Until the run finishes, the repo's verified claim is 128K cold, and 500K is in progress.
