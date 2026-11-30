# Attention Matching on our KV: beta works, the fixed union set does not, and the fit is query-starved

Status: **CPU measurement complete on the real 128K dump; the reference-query GPU pass is
built, patched and armed to run when the card is free.** 2026-11-30.

Sources: Zweiger, Fu, Guo, Kim, *Fast KV Compaction via Attention Matching*, arXiv 2602.16284,
used by SwaT (arXiv 2610.15095). Literature extraction: `docs/swat.md`.

Analyzer: `rust-engine/src/bin/attn-match.rs`.
Raw rows: `results/raw/attn-match/frontier-128q.csv`,
`results/raw/attn-match/oldsweep/run.log`, `results/raw/attn-match/oldsweep/freq.log`.
Dump patch: `patches/attn-dump-qrows.py`. Runner: `scripts/attn-match-run.ps1`,
`scripts/attn-match-gpu-once.ps1`, `scripts/attn-match-gpu-watch.ps1`.

## Verdict first

1. **The analyzer reproduces the known baseline, so the comparison is trustworthy.**
   At union 100% the reconstructed output matches dense attention to **0.009%**.
   Per-query top-f with no tail gives **7.543% at 11.22% union** against the recorded
   `7.307% at 11.35%` (`docs/refinekv-port.md`) - a 3% relative agreement on a different
   code path.
2. **beta is real, and it is a `p90` fix, not a mean fix.** Fitted per retained key by
   ridge least squares against attention mass, it takes the fixed-set output error from
   **19.06% to 16.82%** at 12% union and halves p90 (**49.5% -> 30.9%**). It is worth
   **1.5-2.2 points** at every union from 16% down to 4%. That is the same family as the
   global `lambda=1.4`, one parameter per key instead of one for the cache.
3. **beta is second-order by construction, and that is the ceiling on it.** The output is
   normalised by the fitted mass, so a uniform rescale of every retained weight cancels.
   Only the *relative* per-key correction survives. AM's bias can therefore never
   recover the dropped mass on its own; that is the refit's job.
4. **The C_v refit does not work at our query count.** With 64 fit queries and ~20
   retained keys per 256-key chunk (`n/t_c = 3`), the refit *raises* error by 2.3-2.9
   points over beta alone, and the degradation grows with `n`, which is the signature of
   fitting noise rather than signal. This is the `n/t` blocker the brief predicted,
   arriving at chunk scale instead of context scale.
5. **A fixed union set is 5-6x worse than our per-query selection at equal union, and AM's
   fit closes only a fifth of that gap.** At 11.2% union our per-query arm + chunk tail is
   **3.07%**; the fixed set with beta is **16.8%** at 12%. Fixed+AM would need a 6-point
   gain from the fit to be competitive and it delivers 2.
6. **The fit is query-starved, measured.** Holding the evaluation set fixed and growing the
   fit rows 8 -> 16 -> 32 -> 64, beta at 8% union goes **35.6 -> 30.5 -> 25.0 -> 20.8%**.
   Still falling steeply at the last point, no plateau. This is the direct evidence that
   step 1 of the brief (a reference-query pass) is the binding term, not the codec.

## What was measured, and on what

Real dump `results/raw/sparse-128k-final/dump`: layer 5, 8 KV heads x 3 query heads = 24,
head dim 128, 129,280 keys, q4_0, 128 query tokens at positions 129,152..129,279.
128 query tokens x 3 query heads = **384 queries per KV head**.

The distance-bucket bias is applied per key (`min(1024, pos - j)`, from `bias.bin`), so the
full 129,280-key set is used and the numbers are comparable to the recorded frontier.

Fit/test split: even queries fit, odd queries evaluate (as specified). All rows below are
held-out, `n = 1,536` output vectors per row (64 test tokens x 24 heads).

## 1. Validation

| configuration | this analyzer | recorded | note |
|---|---|---|---|
| fixed set, union 100% | 0.009% | ~0 | pipeline is exact |
| per-query top-f, no tail, 11.22% union | **7.543%** | 7.307% @ 11.35% | `docs/refinekv-port.md` |
| per-query top-f + chunk tail, 11.22% | **3.073%** | 4.412% @ 11.35% | see caveat below |

Caveat on the third row: the recorded 4.412% is pq88w selection with one global tail vector
and a 32-key chunk; this run is exact per-query selection with 256-key chunk means and the
exact residual subtracted, over the full key set. The tail here is a separate mechanism from
AM and is not the subject of this doc; it is reported only so the per-query and fixed arms
are compared on identical queries and an identical evaluator.

## 2. The fixed-union arm (what AM requires)

AM fits one bias per retained key, which needs a retained set that is fixed for the context.
This is the arm that can carry beta and C_v. Selection is the top `t` keys by summed
*normalised* attention probability over the fit queries (summing raw `exp(s-max)` instead
bias-selects toward diffuse queries and measured 3.9 points worse).

| union | B/key | fixed | + beta | + beta + C_v | mass kept |
|---:|---:|---:|---:|---:|---:|
| 16% | 25.60 / 26.56 | 16.496% | **14.216%** | 17.246% | 0.663 |
| 14% | 22.40 / 23.24 | 17.653% | **15.350%** | 18.384% | 0.625 |
| 12% | 19.20 / 19.92 | 19.055% | **16.820%** | 19.622% | 0.586 |
| 10% | 16.00 / 16.60 | 20.795% | **18.567%** | 20.907% | 0.544 |
| 8% | 12.80 / 13.28 | 22.770% | **20.823%** | 22.276% | 0.496 |
| 6% | 9.60 / 9.96 | 25.805% | **23.850%** | 24.158% | 0.442 |
| 5% | 8.00 / 8.30 | 27.592% | **25.534%** | 25.026% | 0.410 |
| 4% | 6.40 / 6.64 | 29.756% | **27.793%** | 26.297% | 0.376 |

Bytes: exact keys are 160 B/key at union `u`; beta adds one f16 per (retained key, query
head), i.e. `6 x u` B/key, which is +3.75% on the exact term. At 11.34% union that is
0.68 B/key, not the 0.45 the brief assumed (0.45 would be 4 B/key, i.e. one f32 or two f16
per retained key rather than three). C_v is stored in the same 72 B q4_0 record, so it costs
no extra bytes.

## 3. The per-query arm on the same queries

| f | union | B/key | no tail | + chunk tail | p99 (tail) |
|---:|---:|---:|---:|---:|---:|
| 0.04 | 9.17% | 14.67 | 8.463% | **3.516%** | 16.7% |
| 0.05 | 11.22% | 17.95 | 7.543% | **3.073%** | 16.6% |
| 0.06 | 13.22% | 21.15 | 6.810% | **2.756%** | 17.1% |
| 0.08 | 17.05% | 27.28 | 5.696% | **2.351%** | 18.1% |

At 8% union the per-query arm interpolates to roughly 3.8-4.0%, against 20.8% for
fixed+beta. The gap is not a tuning gap; it is the value of choosing the read set per query.

## 4. Why C_v fails here, and why more queries should fix it

The per-chunk C_v normal equations are `30 x 30` with 64 equations behind them. Least
squares at that ratio interpolates, exactly as the brief warned, just at chunk granularity
rather than context granularity. The learning curve, with the evaluation set held fixed:

| fit rows n | n/t_c at 8% union | beta @ 8% | beta+C_v @ 8% | beta @ 5% | beta+C_v @ 5% |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.4 | 35.638% | **33.666%** | 41.501% | **38.498%** |
| 16 | 0.8 | 30.524% | 32.402% | 35.819% | 36.049% |
| 32 | 1.6 | 24.974% | 27.533% | 29.809% | 30.061% |
| 64 | 3.1 | **20.823%** | 22.276% | **25.534%** | 25.026% |

Two readings:
- At n=8 the refit is *better* than beta (it is doing shrinkage, and a small fit cannot
  overfit much). From n=16 onward it is worse and the gap widens. That is overfitting, and
  it is the reason a bigger reference-query set is the precondition, not a nicety.
- beta itself is still falling fast at n=64, so even the bias is not converged.

**Required ratio.** The chunk solve needs `n_fit >> t_c`, not `n_fit >> t`. At 8% union and
chunk 256, `t_c ~ 20`, so 2,000 fit rows gives `n/t_c ~ 100`. That is the target of the GPU
pass below, and it is 30x cheaper than AM's `n/t ~ 17` against 14,660 global keys.

## 5. The reference-query pass (built, armed, not yet run)

**Design.** Prefill the *same* 128K document (`fixtures/needle-128k.txt`, byte identical, so
the first 129,434 keys are unchanged) followed by 240,000 characters (~58K tokens) of
*War and Peace* continuation: `fixtures/attn-match-192k.txt`, 192,605 tokens total. Dump
2,048 query rows from the last full ubatch at layer 5. Every one of those rows sees every
key of the 128K document, and every key is at distance >= 1,024, so the distance-bucket bias
is one constant inside the target softmax.

That is **6,144 queries per KV head** against 14,660 retained keys at 11.34% union
(`n/t = 0.42`) and 6,470 at 5% (`n/t = 0.95`). Against the *chunk* solve it is
`n_fit/t_c ~ 60-120`, which is the ratio that matters. 2,048 rows is 16x the current dump and
fits one ubatch, so the graph is not re-armed per ubatch.

**What went wrong, twice, and is fixed.**
- Dumping q on every ubatch forces `ggml_set_output` on K/V/bias/mask each time and takes the
  graph from 1,263 to 11,507 nodes: prefill fell to 17 tok/s. Fixed by arming once on the
  final ubatch (`patches/attn-dump-qrows.py`, `INKLING_ATTN_DUMP_END_POS_FILE`) and by
  raising the ubatch cap to 4,096 so a single dump carries 2,048 rows.
- The first two launch attempts lost a VRAM race to another track on the card
  (`serve-500k`, then `prefill-chain`). The job now runs through a watcher that refuses to
  start while any project GPU binary is alive, and retries every 15 minutes
  (automation `attn-match reference-query pass`).

**Gate, unchanged from the brief.** beta + C_v must reach <= 4.0% at 11.34% union, or
<= 4.4% at <= 8.0% union, on odd queries, with bytes/key reported. Given that fixed+beta is
at 20.8% at 8% union on 64 fit rows and the curve is still falling at ~5 points per doubling,
the pass has to deliver roughly four doublings of fit rows to be in range. That is 1,024 fit
rows, which the 2,048-row dump provides.

If it does not land, the honest reading is the one this doc already supports: **AM's value
refit is the right mechanism but a fixed union set is the wrong representation for our
workload** - we already select per query, and that is worth 5x more than the fit.

## 6. What is not verified

- The C_v refit has never been run above `n/t_c = 3`. Its behaviour at `n/t_c ~ 100` is
  **projected**, not measured. The learning curve is the only evidence, and it is
  non-monotone in the right direction.
- The fixed-arm selection is 2x worse in mass captured than `results/raw/read-sparse/shared.csv`
  at the same union (0.544 vs 0.667 at 10%). That prior arm was built by a different code
  path and I did not reconstruct it. A frequency-ranked selector was tried and is worse
  (0.370 at 10%, `oldsweep/freq.log`). **The fixed arm may therefore be understated by up to
  ~2x**, but even a perfect 9.4% at 10% union would leave fixed+AM ~3x behind per-query.
- AM's own numbers are downstream benchmark scores on QASPER/LongBench-v2 at 5-60K context.
  Ours are attention-output reconstruction error at 129K on one document. Not like for like.
- Only one layer (5) and one document. No cross-document or cross-layer check.
