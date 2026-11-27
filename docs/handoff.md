# Handoff

## Result

- **Largest verified cold run:** 128K, `cold-128k-q4-ub256-ncmoe6`.
  - 129,434 prompt tokens including template -> 256 generated.
  - Prefill 5,254.7 s (24.63 tok/s); decode 12.90 s (19.76 tok/s).
  - Decode p50 50.08 ms, p95 51.53 ms.
  - Peak adapter 9,111.9 MiB, peak working set 8,460.3 MiB, page-file delta +13 MiB.
  - `cache_n=0`, `truncated=false`, no context-shift line.
- **128K:** PASS. `cold-128k-q4-ub256-ncmoe6` processed all 129,434 prompt tokens in
  5,254.7 s (24.63 tok/s) and generated 256 in 12.90 s (19.76 tok/s), p50 50.08 ms,
  9,111.9 MiB adapter, page-file +13 MiB, `cache_n=0`, `truncated=false`. KV 1,188 + 56 MiB,
  compute 493 MiB, 14 splits, `--n-cpu-moe 6`, ub256. The earlier ub512/`--n-cpu-moe 2`
  attempt failed at 104,448 tokens with a device loss caused by shared-memory spill.
- **500K cold:** FAILED at 88,064 / 500,010 tokens (17.6%), 8,504 s (10.36 tok/s avg),
  then `vk::Queue::submit: ErrorDeviceLost` at 8,584 s. Adapter peak 9,411 MiB, **shared
  GPU memory 4,120 MiB**, working set 9,930 MiB, available RAM minimum 155 MiB, hard faults
  peak 53,171/s, page-file +250 MiB. Not a watchdog kill, not a timeout. Marginal prefill
  was 6.73 tok/s at the failure point, so the 30-hour ceiling was also at risk. No 500K
  decode exists.
- **500K fixture:** 500,010 rendered tokens including template, verified by
  `/apply-template` + `/tokenize`.
- **Depth curve:** measured prefill marginal rate was 19.5 tok/s at 2K, 17.8 at 8K, 13.6
  at 32K, 7.9 at 64K, and 6.73 at 88K. This is steeper than the 64K quadratic fit, which
  projected 500K at 24.09 h; the fit is superseded by the measured failure.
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

The optimization campaign is closed. The 500K working set is **~13.5 GiB at every
`--n-cpu-moe` placement** (0 through 14); moving experts only shifts bytes between adapter
and shared memory. The card has 10 GiB. The 3,246 MiB “compute arena” at ncmoe14 is
CPU-expert staging, not the dense mask: stock all-GPU 500K is 818 MiB / 2 splits, identical
to the compact-bias build. The compact patch is a no-op for compute and regresses
partial-offload decode (8.3 vs 13.7 tok/s). Chunked mask OOMs at allocation; TurboQuant
cannot load `inkling2_loop`; DSpark and ngram are negative/zero on prose.

The only supported next step is a different GPU:

1. **>=16 GiB VRAM** to fit 13.5 GiB, ideally 24 GiB for quality and headroom.
2. **>=528 GB/s** to reach 40 tok/s at 500K with q4 KV (13.21 GB/token). A 24 GB RX 7900 XTX
   (960 GB/s) or RTX 4090 (1,008 GB/s) clears both. A 16 GB card at 320 GB/s would fit but
   cap near 24 tok/s.
3. Linux/RADV remains an untested external comparison; it does not change the VRAM total.

The repo's verified claim remains 128K cold at 19.76 tok/s decode; 500K is a recorded
capacity failure at 17.6%.
