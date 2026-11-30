# Step 10 working notes (2026-11-30, post-restart)

## What changed in the binary (uncommitted at start, now built)
`serve-500k.rs` already had mixture support (INKLING_SEL_QDUMP_DOC + INKLING_SEL_ALPHA,
mixture before eigendecomposition). Added a guard: a layer with no doc rows keeps the
answer metric instead of alpha*0 -> zero metric (which clips to 1e-12 and blows up the
whitening). Build at opt-level=2 because opt3 rustc OOM'd (LLVM, 15.9 GB box):
`results/raw/sel-gpu/build-mixture3.log`, exit 0.

## Regime labels (the correction)
`qdump-500k-c30.bin`: 6549 tokens = 5879 generated + 670 question-prefill.
`qdump-16k-q16d1.bin`: 3863 = 3193 generated + 670 question-prefill.
The 16K audit query token 800 is a PREFILL token, not answer generation. The prior
"answer regime" fit and audit were blends. scripts/qdump-regimes.py reconstructs.

## Held-out split (curve)
- answer: skip all 670 prefill + decode stripe t%5==0 (1175 tokens) -> fit 4704 decode.
- doc: skip tokens 0..5 -> fit 122 doc tokens.
- audit: ans 1000,2000,3000,4000,5000 (all decode, held out); doc 0..5 (held out).
- alpha 0..1 step 0.1, frac 0.055, one visit L5, 500K c30.

## Covariance overlap (HS, trace-normalised), L5
decode vs question-prefill : 0.667-0.957 (mean ~0.80)
doc vs question-prefill    : 0.019-0.113
doc vs decode              : 0.026-0.162
=> answer+question are one cluster; document is the orthogonal regime.
Raw: results/raw/sel-mix/regime-hs.log
Dumps: results/raw/sel-fit/mix2/qdump-500k-{decode5,prefill}.bin (subset, L5).

## The 4x fit-sensitivity result
Same alpha 0.5, same query (byte-identical q.bin):
- fit with parent's loose skip (ans only {1000,1500,2000,3000,4000,5000}, doc {0}):
  23.527%, union 12.23%  (results/raw/sel-mix/diag/a05-parentskip.log)
- fit with clean skip (1845 ans, 6 doc): 6.004%, union 12.46%
  (results/raw/sel-mix/smoke/a0.5/ans-t3000.log)
L5 mixture spectra nearly identical (trace 329 vs 328, top1 24.6 both, floor 2.69e-1
vs 2.63e-1) -- so this is selection fragility to a small metric perturbation on one
query, not a spectrum difference. Both fits fresh (fit built, not cache hits).

## Parent session's loose-holdout smoke (for reference, NOT the curve)
a=0.1: ans 4.707/5.499/7.192, doc 6.138
a=0.2: ans 5.113/5.476/7.900, doc 12.633
a=0.5: ans 5.451/23.527/9.138, doc 4.750
Logs: results/raw/sel-fit/mixture/smoke-a0*.log

## Curve (running)
results/raw/sel-mix/curve/results.jsonl, scripts/sel-mix-audit.ps1
Early alpha=0: ans 6.419, 5.836, 6.296, 7.278, 3.806 (mean 5.927, worst 7.278);
doc-t0 24.143. So the held-out pure answer fit is mean 5.93, NOT the in-sample 5.41.

## QA gate (pending)
scripts/sel-mix-qa3.ps1: dense vs sel with decode-only 16K Sigma_q (skip 670 prefill),
3 seeds 11400714819323198485, 2611923443488327891, 13249961062380153450, 10 q x 3.
Rule: >=27/30 and deficit<=2 ON; <=25/30 OFF; else UNDECIDED.
