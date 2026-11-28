# Novel KV representations: the measured quality gate at 128K

Status: offline analysis on the real 128K dump, 2026-11-28. No GPU kernel was
built. No 40/50 tok/s claim. The gate is attention-output quality.

## Verdict first

**Both hypotheses fail the gate, and the attention-output-aware hybrid also
fails.** The gate was <=2% attention-output relerr at <=72 bytes/key (2x fewer
than the q4 K+V baseline of 144 B/key), with the per-head worst case reported,
not just the mean.

| Family | Configuration | Bytes/key | Mean relerr | Worst pair |
|---|---|---:|---:|---:|
| A. bias + K sketch, shared top-25% | sketch r=32, 8-bit | 68.5 | 7.27% | 49.5% |
| A. exact shared top-25% (search ceiling) | exact QK | 90.3 | 4.83% | 45.7% |
| A. per-head exact top-25% | 58% union (prior) | 83.5 | **2.03%** | **16.9%** |
| B. PCA K/V, separate rank 64, 4-bit | rk=rv=64 | 68.5 | 18.71% | 99.5% |
| B. PCA K/V, separate rank 64, 8-bit | rk=rv=64 | 132.5 | 18.02% | 92.6% |
| Hybrid, exact top-25% + K16/V16 tail (held out) | rk=16, rv=16 | 68.5 | 2.90% | 22.7% |
| Output-PCA V ceiling, shared basis rank 64 | r=64, V only | 64 | 5.53% | 33.5% |

Nothing reaches 2% at <=72 B/key. The 128-dim V space is genuinely high-rank
(rank-64 PCA leaves 33.5% of V and 5.5% of the dense output), and the learned
relative bias is position-clamped for 99.2% of keys at 128K, so it cannot rank
the tail. Sparse per-head selection is the only family that reaches 2% on the
mean, and it reads ~83.5 B/key at the measured 58% union (109.6 if disjoint),
which is only 1.72x, not 2x.

The literal ask, **top 256 keys**, is far outside the operating range: at
129,152 keys that is 0.2% of the cache. Exact shared top-256 captures 26.7%
of mass and has 41.0% mean error; the best sketch is 46.1% mean / 212% worst.
There is no representation that makes 256 keys sufficient at this length.

## Data and method

- Real dump: `results/raw/sparse-128k-final/dump`, layer `il=5` (global
  attention), `nt=128` queries, `nmax=129,152` valid keys, 24 Q heads / 8 KV
  heads, `kq_scale=0.0883883461`. K/V are the model's q4_0 cache, dequantized
  exactly as in the existing `attn-*` tools. Bias is the exact 1025-tap learned
  relative-position table + per-(query,key) index. Mask marks invalid keys.
- 3,072 (query,head) pairs per experiment. Each pair is a full dense softmax
  over all valid keys; the reference output is computed from the exact q4 K/V.
- New tool: `rust-engine/src/bin/attn-kvrep.rs`. It reuses the dequant, bias,
  mask, q2, and metric conventions of `attn-bias.rs`, `attn-shared.rs`,
  `attn-q2.rs`, and `attn-sparsity.rs`. It adds per-KV-head PCA/random bases,
  rank-r K/V scoring, coefficient quantization, shared-key selection, and the
  hybrid tail codec.
- Cross-check against the published gate: per-head exact top-25% = 91.55% mass,
  2.03% mean (docs: 91.4%, 2.07%); shared exact top-25% = 81.0% mass, 4.83%
  (docs: 80.8%, 4.9%); q2 shared top-25% = 75.0% mass, 5.58% (docs: 74.7%,
  5.65%); bias-only top-25% = 32.1% mass, 18.45% (docs: 32%, 19.2%). The
  pipeline reproduces the existing analyzer within 0.1-0.8 points.

Bytes/key is per KV head per key, counting what must be read for a decode step:
sketch/coefficient bytes for every key plus exact q4 K/V for selected keys.
Basis/mean tables are included (0.1-0.5 B/key) where applicable. The baseline
is 72 B K + 72 B V = 144 B/key.

## Hypothesis A: bias-first KV

Selection is shared per KV head, because the 3 query heads of a GQA group share
the K/V bytes. The score is `scale * q . K_sketch + bias`, the shared set is the
top-B by the max over the 3 heads (the same convention as `attn-shared`), then
exact q4 K/V are read for those keys and exact weights are used. `bytes_nok`
is the cheaper variant that also uses bias/sketch logits as weights without
reading K; it is much worse and is not a candidate.

### The literal top-256

| Method | Bytes/key | Mass | Mean relerr | p99 | Worst |
|---|---:|---:|---:|---:|---:|
| bias only | 0.29 | 5.82% | 64.27% | 172% | 233% |
| bias + K4/8b | 4.29 | 5.66% | 72.97% | 190% | 238% |
| bias + K8/8b | 8.29 | 6.42% | 74.14% | 184% | 213% |
| bias + K16/8b | 16.29 | 9.00% | 67.27% | 170% | 225% |
| bias + K32/8b | 32.29 | 13.45% | 59.12% | 173% | 254% |
| bias + K64/8b | 64.29 | 21.92% | 46.09% | 147% | 212% |
| exact QK shared | 72.14 | 26.67% | 41.04% | 146% | 221% |
| q2 shared | 36.29 | 14.44% | 48.02% | 160% | 223% |
| exact QK per-head (ceiling) | 0.86* | 39.65% | 23.64% | 66% | 90% |

\* The per-head row reads its own 256 keys per query head; the byte count is the
lower bound if the 3 sets were disjoint at 3x256 keys, not a shared set.

At 0.2% of keys, even the oracle per-head set leaves 23.6% mean error. The
attention output is not concentrated enough for a 256-key budget at 128K.

If K is not read for the selected keys at all (the literal "read only V" design:
bias/sketch logits are used as the weights), top-256 is worse: bias 49.96% mean
/ 207% worst, K32/8b 59.12% / 254%, K64/8b 48.68% / 215%, q2 64.92% / 247%.
Reading exact K for 256 keys costs only 0.14-0.29 B/key, so skipping it saves
almost nothing and loses a lot; the exact-weight rows are the right comparison.

### Budget frontier (shared, exact weights)

| Budget | Fraction | bias only | K32/8b | K64/8b | exact shared | q2 shared |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 3.2% | 46.3% | 26.6% | 18.2% | 16.4% | 18.7% |
| 16,384 | 12.7% | 27.1% | 12.5% | 8.94% | 8.11% | 9.29% |
| 32,768 | 25.4% | 18.4% | 7.27% | 5.25% | 4.83% | 5.58% |

Mean relerr. The corresponding bytes/key at 25.4% are 36.5 (bias), 68.5
(K32/8b), 100.5 (K64/8b), 90.3 (exact, includes the 72 B full-K scan), and
72.5 (q2). The p99/worst columns in `final-128k.txt` are far above 2% at every
budget: e.g. K32/8b at 25.4% has p99 29.0%, worst 49.5% (t=66,h=10); exact
shared has p99 24.0%, worst 45.7% (t=19,h=17).

Sketch dims x bits at the 25.4% budget (bytes/key includes the 36.5 B of exact
K+V for the selected keys; mean error in parentheses):

| dims | 8-bit bytes (err) | 4-bit bytes (err) |
|---:|---:|---:|
| 4 | 40.5 (23.9%) | - |
| 8 | 44.5 (17.4%) | 40.5 (17.35%) |
| 16 | 52.5 (11.4%) | 44.5 (11.36%) |
| 32 | 68.5 (7.27%) | 52.5 (7.28%) |
| 64 | 100.5 (5.25%) | - |

The best cell that fits <=72 B/key is K32/4b at 52.5 B/key: 7.28% mean, 48.7%
worst. No cell is close to 2%.

The per-head exact top-25% reaches 2.03% mean, but the worst pair is still
16.9% (t=25,h=0). The measured 3-head union at 25% is ~58% of keys (from
`docs/sparse-kv.md`), i.e. ~83.5 B/key (109.6 if the sets were disjoint), so it
is only a 1.72x reduction, not 2x. The published fixed-point measurement put
the per-head 25% chain at ~15 ms/8 vs 17.5 ms dense, about 14% faster.

### Why bias cannot carry selection at 128K

The bias index is the relative distance clamped at 1024. In the dump, t=0 has
129,025 valid keys and **128,001 of them have tap 1024**; only the last 1,024
keys have distinct taps. So bias is a free prior for recency but a constant for
99.2% of the cache. Bias-only top-25% is essentially "last window + arbitrary
old keys": 32.1% mass and 18.4% error. The earlier 4K result ("bias restores
concentration") does not extrapolate: at 4K the 1,024-tap range covers a large
fraction of the sequence. At 128K the qk sketch must rank the entire clamped
tail, which is why A reduces to a K-sketch selection problem.

### 4-bit vs 8-bit sketch

At 25%, K32/4b is 7.28% vs 7.27% for 8-bit; K16/4b is 11.36% vs 11.40%; K64/4b
is 5.25% vs 5.25%. Coefficient quantization is not the bottleneck; the missing
K directions are.

## Hypothesis B: low-rank KV

Per KV head, centered PCA of K and V. Scores are `scale * q . (mu_k + U_k c_k)
+ bias`; the output is `mu_v + U_v (sum_j w_j c_v[j])`; `mu` is stored per head
(negligible). Coefficients are per-key symmetric quantized at 8 or 4 bits with a
per-key scale; the 4-bit rows also include the scale bytes. Bases are 128 x r
per KV head, 0.1-0.5 B/key amortized. For r<64 the per-key scale is derived
from the full 64-dim coefficient vector, which is slightly conservative for the
truncated rank; this does not change the conclusion (8-bit and 4-bit errors are
nearly identical).

| Combo | rk | rv | bits | Bytes/key | Mean | p90 | p99 | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sep r8 | 8 | 8 | 8 | 20.1 | 33.66% | 67.4% | 87.8% | 112% |
| sep r16 | 16 | 16 | 8 | 36.1 | 31.44% | 65.0% | 89.3% | 132% |
| sep r32 | 32 | 32 | 8 | 68.3 | 27.31% | 61.3% | 87.4% | 123% |
| sep r64 | 64 | 64 | 8 | 132.5 | 18.02% | 38.0% | 67.8% | 92.6% |
| sep r16 | 16 | 16 | 4 | 20.1 | 31.52% | 65.2% | 89.7% | 133% |
| sep r32 | 32 | 32 | 4 | 36.3 | 27.38% | 60.9% | 87.5% | 125% |
| sep r64 | 64 | 64 | 4 | 68.5 | 18.71% | 40.3% | 70.0% | 99.5% |
| K32 only, V exact | 32 | 0 | 8 | 106.0 | 24.91% | 60.1% | 89.1% | 127% |
| V32 only, K exact | 0 | 32 | 8 | 106.0 | 15.67% | 30.7% | 45.2% | 68.7% |

- **No rank <=64 is within 2%, and none is within the 5% fallback.** The
  smallest tested rank that gets under 5% would have to be close to full rank.
  The mean-error trend (33.7% at r8, 31.4% at r16, 27.3% at r32, 18.0% at r64)
  does not reach 2% before roughly r~120, which is 124 B/key even at 4 bits.
  The 128-dim V is not compressible (kv head 0): PCA reconstruction residuals
  are 61.9% (r8), 56.0% (r16), 47.3% (r32), 33.5% (r64) for V, and 67.1%,
  60.9%, 50.8%, 34.9% for K. Even rank-32 with exact K scores (V-only diag) is
  15.7% mean / 68.7% worst.
- Separate vs joint: the "joint total rank r" formulation (r/2 K + r/2 V)
  is exactly the separate rank-r/2 row at the same bytes. It adds no
  representational power. The joint rows in the raw file are therefore
  duplicates of the smaller separate rows (e.g. joint_r64_8b == sep_r32_8b,
  68.25 B/key, 27.3% error).
- Random orthonormal projections are much worse than PCA: r32/8b is 37.2%
  mean / 105% worst at 68.3 B/key, r64/8b is 34.4% / 105% at 132.5 B/key.
  This confirms the value is in the learned, data-dependent basis; but PCA
  itself is not low-rank enough.

## Why a low-rank V codec cannot pass

The dense output itself was projected onto a basis fit on even queries and
tested on odd queries, shared per KV head (and, as a ceiling, per query head):

| Basis | Rank | Output relerr mean | p90 | p99 | Worst |
|---|---:|---:|---:|---:|---:|
| per KV head | 8 | 16.96% | 31.0% | 53.2% | 82.8% |
| per KV head | 16 | 13.04% | 24.0% | 45.4% | 70.9% |
| per KV head | 32 | 9.19% | 17.2% | 34.6% | 53.9% |
| per KV head | 64 | 5.53% | 10.8% | 22.6% | 33.5% |
| per query head | 32 | 8.41% | 16.4% | 33.0% | 52.6% |

Even a per-head output basis (not GQA-byte-feasible) at rank 32 leaves 8.4%
error. The output is not a low-dimensional object; it is an average of many
high-rank V rows. A rank-64 V representation costs 64 B/key for V alone and
still leaves 5.5% mean / 33.5% worst. This is the hard ceiling for B.

## Hybrid attention-output codec (tested, still fails)

The best-motivated next representation is not a global low-rank V; it is a
two-part codec:

1. exact q4 K/V for a query-selected top-B shared set;
2. a rank-rk K sketch for the tail weights and a rank-rv V basis for the tail;
3. a tail partition-function estimate to normalize the union.

The V-tail ceiling is good: with exact tail weights and the top 25.4% exact,
the error from replacing the tail V by rank 16 is **1.07% mean / 13.1% worst**;
rank 64 gives **0.45% / 5.5%**. The problem is the tail denominator. A rank-16
or rank-32 K sketch overestimates the tail mass by 7-15% (`mass_b` 1.07-1.15
after a per-head log-normalizer fitted on even queries), which alone produces
2.5-4.2% output error.

Held-out results (fit on even t, evaluated on odd t):

| Top set | rk | rv | Bytes/key | Mean | p90 | p99 | Worst | mass_b |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25.4% | 16 | 16 | 68.5 | 2.90% | 8.29% | 15.5% | 22.7% | 1.072 |
| 25.4% | 16 | 32 | 84.5 | 2.79% | 7.52% | 14.0% | 20.5% | 1.072 |
| 25.4% | 64 | 64 | 164.5 | 2.52% | 6.51% | 16.6% | 30.2% | 1.126 |
| 12.7% | 16 | 16 | 50.3 | 4.13% | 9.81% | 16.8% | 22.7% | 1.060 |
| 12.7% | 32 | 16 | 66.3 | 4.17% | 9.90% | 17.8% | 26.9% | 1.112 |

The uncalibrated version at 25.4%, rk16/rv16 is 3.04% mean / 22.9% worst,
so the per-head log-normalizer helps by only ~0.15 points. It does not fix the
per-query mass spread. A larger rk does not help either, because the mass error
grows with the sketch's tail variance (rk64 has mass_b 1.126 and a worse worst
case than rk16). The top-set selection is still oracle here; a real bias+sketch
selector would add its own error (0.4-2.4 points at 25%, from the A table), pushing
the hybrid further from the gate.

This is the honest state of the next representation: **the V tail is
compressible, the tail partition function is not yet**. A query-conditioned
normalizer (not a constant per head) is the missing piece, and even then the
rank-16 V-tail worst case is 13%, so the hot set must be larger or the rank
must be adaptive per head.

## Hypothesis C: cross-pass folding

Not tested. A and B failed, which is the stated precondition. There is also no
pass-1/2 dump to test it on: the 128K dump is `il=5` from the prelude-only
build, i.e. one visit of layer 5. Testing cross-pass folding requires dumping
the same layer under pass 1 and pass 2 (the loop's `bank`/`bank_out`/`mix`
path), which this dump does not contain. Do not infer a folding result from
pass-0 data.

## What this rules out, and the next representation

Ruled out on real data at 128K:

- **Top-256 selection**, shared or per-head. The mass is not there.
- **Bias-first selection of the clamped tail.** Bias is constant for 99.2% of
  keys; it only ranks the last 1,024.
- **Global low-rank K or V** at any rank that fits <=72 B/key. K and V are
  high-rank, and the output is high-rank.
- **Random projections**; they are strictly worse than PCA and PCA already
  fails.
- **A constant per-head tail normalizer.** The per-query mass spread remains
  larger than the 2% gate.

The next representation worth testing is an **attention-output-aware codec with
a query-conditioned tail normalizer and a fixed hot set**:

1. Choose a hot key set per KV head from the union of high-mass keys over a
   calibration set of queries; store exact q4 K/V for the hot set.
2. Store a rank-r K sketch and a rank-r V sketch for the cold tail. The cold
   tail is where the V rank can be low because those keys are rarely top.
3. Replace the constant `delta` with a tiny per-head regressor for the tail log
   partition function. Inputs available without a full K scan: exact top-set
   log-sum-exp, sketch tail log-sum-exp, the top-set mass, the query norm, and
   the head id. Fit on held-out queries, not the evaluation half.
4. Gate it on the same 3,072-pair worst case at <=72 B/key before any kernel.
   The measured ceiling says the V side can reach ~1% mean at rank 16, but the
   worst pair is ~13%, so the hot set or per-head rank allocation must absorb
   the worst heads. If the worst cannot be brought under 2%, stop: do not build
   a 500K kernel for a mean-only win.

A fallback that is known to work on the mean but not the bytes is per-head
exact 25% (2.03% mean, 16.9% worst, ~83.5 B/key at the measured 58% union;
109.6 if disjoint). It is a quality reference, not a 2x KV reduction.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-kvrep
.\target\release\attn-kvrep.exe ..\results\raw\sparse-128k-final\dump all   # A + B + hybrid, ~183 s
.\target\release\attn-kvrep.exe ..\results\raw\sparse-128k-final\dump hc    # calibrated hybrid, 2 passes
.\target\release\attn-kvrep.exe ..\results\raw\sparse-128k-final\dump brand # random projections
.\target\release\attn-kvrep.exe ..\results\raw\sparse-128k-final\dump o     # output-aware basis
```

The dump is not committed (~262 MB of .bin); regenerate it with
`scripts/sparse-dump-run.ps1` as documented in `docs/sparse-kv.md`.

## Raw artifacts

- `results/raw/novel-kv/final-128k.txt` - consolidated A/B/hybrid run
  (`all`, 3,072 pairs, 183 s).
- `results/raw/novel-kv/hypA-128k.txt` - A table with q2 and per-head exact.
- `results/raw/novel-kv/hybrid-cal-128k.txt` - calibrated hybrid, fit/held split.
- `results/raw/novel-kv/hybrid2-128k.txt` - uncalibrated K-sketch/V-tail grid.
- `results/raw/novel-kv/randB-128k.txt` - random-projection B.
- `results/raw/novel-kv/output-basis-128k.txt` - output-PCA ceiling.
- `results/raw/novel-kv/pca-128k.txt` and `smoke-4k.txt` - earlier passes and the 4K sanity run.
- Analyzer: `rust-engine/src/bin/attn-kvrep.rs`.
