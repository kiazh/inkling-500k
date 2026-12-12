# Overnight plan — DFlash2 push past 100 tok/s (2026-12-12)

Operator instruction: after occupancy test completes, check results, then execute
this plan without stopping until done. Update checkboxes + `docs/autonomous-log.md`
as phases complete. Restore best-known shipping server at the end, always.

Baseline (fuse, stock+LoRA, Frugal d3, loaded desktop):
- Fresh from-scratch sustained: 69.6 tok/s (MTP d3)
- Gate mean: 77.6 tok/s, 8/8
- Occupancy: @21K filled decode 45.1 tok/s; prefill decay 121 tok/s avg @21K → ~63 tok/s cumulative @31K (measuring)

## Phase 0 — occupancy results (DONE 2026-12-12)
- [x] @21K filled: decode 45.1 tok/s (n=60), prefill 121 tok/s avg; @43K: decode 67.7 (n=55), prefill 59.2 tok/s cumulative avg — prefill superlinearity is the filled-context wall; decode noisy/non-monotonic at small n
- [x] moe-cache hit lines: none emitted (kill before flush) — hit rate unmeasured directly
- [x] Logged to autonomous-log.md (occupancy section)

## Phase A — DFlash2 smoke test on fuse as-is (mean-signal)
Drafters ready: `E:\models-ablit\dflash2\dflash2-Qwen4-35B-A3B-Q8_0.gguf` (525 MiB),
`…-Q4-K-Mixed.gguf` (451 MiB). BF16 ngram download also in flight (PLE swap test later).
- [ ] Launch fuse binary Frugal-replica + `--spec-type draft-dflash2 -md <Q8_0 drafter> --spec-draft-n-max 4` (p-min default 0)
- [ ] Confirm: loads on Vulkan/RDNA2? acceptance %? prefill penalty check (@4K rate vs 121 baseline)?
- [ ] Speed probe (from-scratch x3) + record acceptance
- Success = server healthy + acceptance measured (any value). Expect 15–25% (mean-signal flaw).

## Phase B — port attn_mix feature source (PR #33695) into llama-fuse
- [ ] Fetch PR #33695 diff (GitHub API pulls/33695/files); identify feature-extraction hunks
- [ ] Locate fuse equivalent code (common/speculative.cpp dflash path / llama-graph features for qwen4exp)
- [ ] Implement: drafter `dflash.target.feature_source` metadata → attn_mix.cur for qwen4exp+DFLASH2 (fallback mean)
- [ ] Rebuild: `pwsh tools\build-qwen4-llama.ps1` (note duration/failures)
- [ ] Re-run smoke: acceptance target 37–42%, speed probe
- Rollback: git stash/revert in llama-fuse; shipping binary untouched until adopt decision

## Phase C — tune
- [ ] n-max sweep 3/4/5/6 (restart per config), from-scratch probe each
- [ ] Gate at best n-max (expect ≥7/8)
- [ ] Occupancy spot-check @21K with winning config (prefill + decode)

## Phase D — cheap stack (only if B/C done)
- [ ] blk.40 output.weight → Q2_K surgery (`tools/retint-tensor.py`) on a COPY of stock shard 1; MTP speed probe + gate spot-check (DGX recipe)
- [ ] BF16 PLE swap test if ngram download finished: hardlink BF16 as shard2 in a test copy dir; gate + palindrome + factual probe (6 PopQA-style questions) vs current shard2

## Phase E — adopt or reject (criteria pre-registered)
Adopt DFlash2 profile iff ALL: from-scratch ≥90 OR gate-mean ≥105; gate ≥7/8;
prefill penalty <10% vs MTP config; VRAM ≤8,000 MiB class @250K.
- [ ] If adopt: launcher gains `-DraftModel` (mirror `-Lora` pattern); shipping default
      only if criteria clearly met, else opt-in `-SpecType draft-dflash2 -DraftModel …`
- [ ] Update tests/test-qwen-profile.ps1 if defaults change; run 13 checks
- [ ] Restart shipping on best config; verify health loopback+Tailscale, live args
- [ ] Log each phase to autonomous-log.md; commit+push per phase

## Hard rules
- One GPU job at a time; settle 10s after kills; never bench right after build (~5x low reads — wait/settle + warmup request)
- Shipping server restored (best known config) before ending any sleep/idle gap
- Every number measured, labeled with binary+config+desktop state; no projections stated as results
- On any phase failure: record in this file + log, move to next phase (no hard walls — next representation)
