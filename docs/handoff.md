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
- **500K:** allocation-only. q4 KV, `--n-cpu-moe 14`, ub256, 500,736 cells,
  9,501 MiB adapter, 0 MiB page-file delta, 9.5 s load. No cold prefill.
- **500K fixture:** 500,010 rendered tokens including template, verified by
  `/apply-template` + `/tokenize`.
- **Projection:** quadratic fit to 31 depth bins: 128K 2.45 h, 256K 7.64 h, 500K 24.09 h.
  Exploratory, not measured. 128K/500K exceed the 90-minute per-run budget.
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

## One evidence-backed next decision

If 500K is required, do not start it on stock Windows Vulkan at 24 h. Choose one:

1. Approve a **128K cold run** first (2.45 h projection) to validate the depth curve at a
   cost above the current 90-minute budget; or
2. Move to **Linux/RADV** and repeat the matched 64K run before trusting the 665 tok/s
   external RDNA2 headline; or
3. Fund a **separately scoped sparse-prefill plan** with the gates in
   `docs/sparse-scope.md`.

Until one is approved, the repo's verified claim is 128K cold, and 500K is allocation-only.
