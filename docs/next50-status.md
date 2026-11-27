# Next-50 task status

Operating state: stock control is b12810 `ca123ba76`; compact-bias and chunked-mask are
experiments. Budget: 90 minutes per run by default, with operator approvals for 128K
(200 min) and 500K (1,800 min) in `configs/budget.json`. No OS/driver/global-swap changes.
128K cold passed. The 500K cold run failed at 88,064 / 500,010 tokens with a Vulkan device
loss after spilling 4.1 GiB into shared GPU memory (`cold-500k-q4-ub256-ncmoe14-t8`). The
decode screen shows 40 tok/s is excluded by DRAM bandwidth, not by a missing flag.

| # | Status | Evidence / reason |
|---:|---|---|
| 1 | Done | `SUMMARY.md`, `docs/runbook.md`, `results/manifest.json`, `docs/decisions.md`, `git status`; entry points listed in `docs/harness.md` |
| 2 | Done | `results/summary.md` ladder + raw run folders; 32K q8 is the 256-output cold run, q4 is the 64-output control |
| 3 | Done | `results/manifest.json` pins model/archive/prompt hashes, stock/patched/chunked binary hashes, driver |
| 4 | Done | `configs/budget.json`: 90 min/run, 240 min total, 512 MiB page-file kill, no OS/driver changes |
| 5 | Done (after one caught bug) | `scripts/watchdog.ps1` matches progress heartbeats, deadline and page-file growth; `docs/watchdog-test.md` has stall/live/deadline/page-file tests. The first 64K attempt was killed by a log-share bug in the earlier reader; fixed and rerun |
| 6 | Done | `scripts/parse_progress.py`; depth samples in `results/raw/*/progress.csv`; `tests/test_progress.py` |
| 7 | Done (collection); sample pending | Expanded counters in `configs/experiment.example.json`; 64K run collects dedicated/shared, commit, hard faults |
| 8 | Done | `tests/test_evidence.py` rejects truncation, wrong prompt length, cache hits, missing generation, allocation mislabels; `tests/test_retrieval_score.py` |
| 9 | Done | 4K cold smoke in ledger; heartbeat parser validated on 32K logs |
| 10 | Done | Stock q4 32K control (`cold-32k-q4-ub1024`) and compact q8 pair (`patched-32k-q8`) kept separate |
| 11 | Done | `docs/mask-audit.md`; PR #32752 closed, base/head recorded |
| 12 | Partial | Compute arena sizes measured; no per-tensor breakdown. The arena is not assumed to be all mask |
| 13 | Partial | 2 or 62 scheduler splits measured; no op/device attribution. Split count is not called a fallback |
| 14 | Not run | Per-op mask/attention/MoE timing needs a separate diagnostic logger build; no claim made |
| 15 | Done (attempt, rejected) | Standalone PR #32752 head `f08810c` built; compact-bias patch kept separate. PR is a 4K regression (96.4 vs 173.9 tok/s) and 194 splits |
| 16 | Skipped | Chunked candidate rejected on 4K throughput before a parity campaign; no chunked parity is claimed |
| 17 | Skipped | Paired 32K stock vs chunked not run: 4K regression made it non-viable |
| 18 | Skipped | 500K allocation with chunked not run: candidate rejected; stock allocation evidence remains |
| 19 | Skipped | Larger ub with chunked not run: candidate rejected |
| 20 | Partial | Upstream #32752 and #32898 reviewed; no other Vulkan candidate was built. #33116 fusions are not bundled |
| 21 | Done (fixture) | Benign 32K prefix `fixtures/retrieval-32k-benign-prefix.txt`; tokenization pending until GPU is free |
| 22 | Done | `scripts/score_retrieval.py` separates answer/refusal/reasoning-only; 7 unit tests |
| 23 | Done (negative) | 32K benign single-needle query found "A silver wolf" then looped it; scorer classifies `repetition`, 0/1. 4K benign smoke was reasoning-only. Full suite not run |
| 24 | Done (diagnosis) | 4K repeated 3,176-token prefix still returned `cache_n=0`; warm reuse is not proven. Negative early-token control not run |
| 25 | Blocked | No Linux/RADV environment; no OS install authorized |
| 26 | Blocked | No RADV run, so no matched Windows/RADV comparison |
| 27 | Done | Stock b12810 q4/q8 chosen; chunked rejected; compact patch not promoted |
| 28 | Done | 64K cold q4 + 256 output: 64,526 tokens, 20.52 tok/s prefill, 20.84 tok/s decode, p50 47.69 ms, p95 48.30 ms, 9,567 MiB adapter, 9,557 MiB working set, -28 MiB page-file. First attempt retained as `cold-64k-q4-stock-watchdog-timeout` |
| 29 | Pass | 128K cold q4, ub256, `--n-cpu-moe 6`: 129,434 prompt, 24.63 tok/s prefill, 19.76 tok/s decode, p50 50.08 ms, 9,112 MiB adapter, +13 MiB page-file, `cache_n=0`, no truncation. The earlier ub512/`--n-cpu-moe 2` attempt failed at 104,448 tokens with a shared-memory spill and device loss |
| 30 | Done (superseded) | `scripts/fit_time.py` projected 128K 2.45 h and 500K 24.09 h from 64K bins; the measured 128K run took 1.46 h, so the projection was pessimistic. 500K is now measured directly |
| 31-40 | Skipped / blocked | Exact 500K timing fails the budget; sparse prefill is a separately scoped implementation. No Q/K dumps or sparse scorer were built, and no sparse win is claimed |
| 41 | Skipped | 256K not run; the operator approved 500K directly after 128K passed |
| 42 | Done (preflight) | 500K fixture hash/token count (500,010 rendered), capacity 500,736, watchdog thresholds, storage checked |
| 43 | Failed | `cold-500k-q4-ub256-ncmoe14-t8` processed 88,064/500,010 tokens in 8,504 s, then `ErrorDeviceLost`: 4,120 MiB shared GPU memory, 155 MiB free RAM, 53,171 hard faults/s, +250 MiB page-file. Not a watchdog kill; marginal prefill was 6.73 tok/s |
| 44 | Blocked | 500K retrieval would need the same cold prefill; warm reuse is not proven |
| 45 | Partial | 128K/64K/32K TTFT/prefill/decode/p50/p95 and memory reported; 500K has prefill depth metrics only and no decode, because it failed at 17.6% |
| 46 | Done | Evidence tests 15/15 pass; ledger/raw reconciled; allocation labelled allocation-only |
| 47 | Done | Patches reviewed: stock default, compact patch opt-in experiment, chunked rejected, rollback is the stock binary |
| 48 | Done | Manifest, runbook, patch hashes, raw artifact paths; no weights/large traces committed |
| 49 | Done (128K pass) | `SUMMARY.md`, `results/summary.md`; highest verified rung is 128K, 500K cold is a recorded failure at 17.6% |
| 50 | Done | `docs/handoff.md`; current result is 128K cold, 500K failed by capacity, retrieval partial with refusal/repetition |
