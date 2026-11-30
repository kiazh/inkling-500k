# Attention Matching: rejected on our data

Status: **closed negative.** CPU measurement on the real 128K dump, 2026-11-30.
No further tuning of this arm.

Sources: Zweiger, Fu, Guo, Kim, *Fast KV Compaction via Attention Matching*, arXiv 2602.16284;
used by SwaT (arXiv 2610.15095). Literature extraction: `docs/swat.md`.

Analyzer: `rust-engine/src/bin/attn-match.rs`.
Raw: `results/raw/attn-match/frontier-128q.csv`, `results/raw/attn-match/learning-curve.csv`,
`results/raw/attn-match/oldsweep/run.log`, `results/raw/attn-match/oldsweep/freq.log`.
Dump patch: `patches/attn-dump-qrows.py` (kept; it is a general reference-query dump, not AM-specific).

## Verdict

**AM is 3-8x worse than our pq88w selector at equal union on this cache, and its two fitted
objects fail in opposite directions: beta helps a little, the C_v refit makes things worse.**
The paper's 5%-cache / 93.7%-of-QASPER-F1 result does not transfer to Inkling.

| arm | union | B/key | err_mean | p90 | p99 |
|---|---:|---:|---:|---:|---:|
| fixed set, no fit | 16% | 25.6 | 16.50% | 41.5% | 87.4% |
| + beta | 16% | 26.6 | **14.22%** | 25.9% | 88.6% |
| + beta + C_v | 16% | 26.6 | 17.25% | 32.7% | 92.0% |
| fixed set, no fit | 12% | 19.2 | 19.06% | 49.5% | 89.7% |
| + beta | 12% | 19.9 | **16.82%** | 30.9% | 90.2% |
| + beta + C_v | 12% | 19.9 | 19.62% | 37.5% | 92.1% |
| + beta | 8% | 13.3 | **20.82%** | 40.3% | 95.3% |
| + beta + C_v | 8% | 13.3 | 22.28% | 44.4% | 95.3% |
| + beta | 5% | 8.3 | **25.53%** | 51.0% | 99.5% |
| + beta + C_v | 5% | 8.3 | 25.03% | 51.9% | 101.2% |

Reference points in the same units:
- **pq88w, no tail, 4.561% at 20.84% union** (`docs/refinekv-port.md`, validation row).
- pq88w + chunk tail, **4.412% at 11.34% union** and 3.898% at 13.35%.
- Our per-query selection measured on *these* queries by *this* evaluator: **7.543% at
  11.22% union** with no tail, **3.073% with the chunk tail**.

So: at 11.2% union the per-query arm is 3.07%, AM's best is 16.8-19.6%. At 8% union AM's
best is 20.8%, against roughly 5.5% interpolated for pq88w+tail. There is no operating point
where AM is within 3x.

Note on the two rows quoted in the brief: `beta 8% = 30.5%` and `am 5% = 36.0%` are the
`nfit = 16` points of the learning curve below, not the `nfit = 64` frontier. The final
numbers are better than that and still 4-6x behind.

## Why it fails, measured

**1. beta is second-order by construction.** The approximate output is normalised by the
fitted mass, so scaling every retained weight by a constant cancels. Only the relative
per-key correction survives. AM's bias therefore cannot recover dropped mass at all; it can
only redistribute weight among retained keys. Measured effect: a consistent 1.5-2.2 point
gain and a large p90 gain (49.5% -> 30.9% at 12% union), never more. That is the same family
as our single global `lambda = 1.4`, one parameter per key instead of one per cache.

**2. The C_v refit overfits at our query count.** With 128 reference tokens (384 per KV
head) and ~20 retained keys per 256-key chunk, the per-chunk normal equations are `20 x 20`
with 64 fit rows behind them (`n/t_c = 3`). Held-out error with the evaluation set fixed and
only the fit rows growing:

| fit rows | n/t_c @ 8% | fixed | beta | beta + C_v |
|---:|---:|---:|---:|---:|
| 8 | 0.4 | 22.770% | 22.451% | 30.117% |
| 16 | 0.8 | 22.770% | 21.969% | 26.666% |
| 32 | 1.6 | 22.770% | 21.096% | 24.923% |
| 64 | 3.1 | 22.770% | **20.823%** | 22.276% |

The fixed arm is identical across rows (the retained set is held fixed), so the movement is
entirely the fit. beta is still falling steeply at the last point; C_v starts far behind and
closes as it stops interpolating. Both are query-starved, and neither reaches the per-query
arm's 3.07% at 11.2% union.

**3. The reference ratio is the structural gap.** AM fits against ~50,000 reference queries
per KV head with `n/t ~ 17-80` at their 1-5% retention on 5-60K contexts. Our dump has
**384 queries per KV head against 14,660 retained keys, `n/t = 0.026`** - three orders of
magnitude short. Chunking makes the solve well-posed (`n/t_c` instead of `n/t`), which is
why the fits run at all, but it does not make them generalise: the quantity of independent
query evidence is what the learning curve is measuring, and it is not there. Their
compaction is also per-chunk on much shorter contexts; at 129K the attention outside the
recent window is far more diffuse, which is exactly the regime where a fixed retained set
is worst.

**4. A fixed retained set costs 5-6x relative to per-query selection.** AM requires one
retained set for the context, because `C_v` is a single matrix. We already select per query.
At equal union on identical queries and an identical evaluator:

| union | fixed + beta | per-query + chunk tail |
|---:|---:|---:|
| 9.2% | ~21.9% | **3.52%** |
| 11.2% | 16.8% (at 12%) | **3.07%** |
| 17.1% | ~15.5% (at 16%) | **2.35%** |

That is the useful negative: **selection adaptivity is worth more than the whole AM fit in
this workload.** Any future fit has to be conditioned on the selected set, per query, or it
is starting 5x behind.

## What was validated, so the negative is trustworthy

| check | result |
|---|---|
| union 100%, fixed arm vs dense | **0.009%** error |
| per-query top-f, no tail, 11.22% union | **7.543%** vs recorded 7.307% at 11.35% |
| even/odd split, held-out only | all rows above are odd-query / held-out |
| selection ablation | summing raw `exp(s-max)` instead of normalised probability costs 3.9 points; ranking by top-t frequency is worse still (mass 0.370 vs 0.544 at 10% union) |

## What was learned that outlives the arm

- **Ridge scale must be relative to the Gram trace.** An absolute ridge of `1e-2 * nfit`
  against a Gram of `~1e-5` does not freeze the fit, it inverts it: the solution becomes
  `V + A^T Y / lambda`, a spurious additive term. That single bug turned a 2-point gain into
  a 7-point regression and cost several runs to find. Any future per-key LS here must use
  `lambda * trace(G) / m`.
- **`ggml_set_output` on K/V per ubatch is a 9x graph blowup.** Arming the attention dump on
  every prefill ubatch takes the graph from 1,263 to 11,507 nodes and prefill from 116 to
  17 tok/s. The dump must be armed once, on the final ubatch
  (`INKLING_ATTN_DUMP_END_POS_FILE`), and can carry 2,048 rows in one shot with the ubatch
  cap raised to 4,096.
- **The distance-bucket bias saturates.** For a query at position `p`, any key older than
  1,024 positions gets the same bias, so for continuation queries the bias is a constant
  across the whole compacted body and cancels inside its softmax. Compaction experiments on
  a long prefix do not need the bias term at all.

## Bytes, for the record

Exact keys are 160 B/key at union `u`; beta adds one f16 per (retained key, query head),
`6 x u` B/key, which is +3.75% on the exact term (0.68 B/key at 11.34% union, not the 0.45
the brief assumed). The C_v refit costs no extra bytes because it replaces the stored values
in the same 72 B q4_0 record. Even at zero extra bytes the arm loses on error, so the byte
question is moot.

## If this is ever revisited

Only one shape has a chance: **fit conditioned on the per-query selected set**, with
reference queries generated per context, and accept that the fit must run at compaction
time on the doc being compacted. The 6,144-query continuation dump that was built
(`fixtures/attn-match-192k.txt`, `scripts/attn-match-run.ps1`) is the right instrument for
that experiment if it is ever wanted; it is not being run.

Do not re-run AM as specified. The result above is the answer.
