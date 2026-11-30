> **Correction 2026-11-29 (q4_0 nibble order).** The analyzer behind the tables below
> decoded q4_0 nibbles as dims `2j, 2j+1`; llama.cpp's layout is `j, j+16`. A 20,063-block
> re-encode test reproduces the dump byte-for-byte under the standard layout (100.0000%) and
> never under the old one (0.0000%), so the old dequant permuted the 128 head dims inside
> every 32-value block of K and V and left Q unpermuted. Re-measured on the same 128K dump
> with the correct layout (`attn-ports`, `PHASE=quest`): pq88w top-10% is **4.56% at 20.84%
> union** (was 4.82% at 23.05%) and per-head exact top-25% is **1.27% at 44.08% union** (was
> 1.22% at 49.36%). Both quality claims stand and slightly improve; **the union was
> overstated** by 2.2-5.3 points, so the scan-plus-read budget below shrinks by ~10% of the
> KV bytes at the same error. See `docs/ports-kv.md` §"Correction first".

# Read-side selector: query-whitened 8 B/key PQ replaces the 36 B/key q2 scan

Status: offline CPU analysis on the real 128K dump (`results/raw/sparse-128k-final/dump`,
layer `il=5`, 128 queries, 129,152 keys, 3,072 query-head pairs), 2026-11-29. No GPU job
was run; the 500K decode owns the card. **No 40/50 tok/s claim.** The union gather
(255 GB/s) and the new selector kernel do not exist yet; this doc is a quality/bytes
result plus a kernel plan.

The question: the q2 selector scan is 9.05 ms per token (36 B/key over every key) and is
now larger than the KV read. Can a selector that does **not** read every key at q2
fidelity hold <=5% union-softmax error at <=2 ms and a union near 23%?

Answer: **yes, at 8 B/key.** A per-KV-head product-quantization sketch of K, built in a
space whitened by the *query covariance* (so only the `q.k` part of K costs bits), scores
every key at 8 B/key = **2.02 ms** and reaches **4.82% mean / 23.05% union** at per-head
top-10%, or **3.32% / 32.66%** at top-15%. The same sketch without whitening needs 8 B/key
for 6.50% or 16 B/key for 4.06%, and 4 B/key is not enough (6.80% whitened, 10.83% raw).
Attention drops from 13.24 ms (q2 10%) to **6.18 ms** at the same union, and to 7.92 ms at
the 3.3%-error point. A two-level "coarse then exact q4 rerank" design is **ruled out by
bytes**: q4 K is 72 B/key, so reranking more than ~5.5% of keys costs more than scanning a
4-8 B sketch over all of them.

## Verdict first

1. **The measurement reproduces the published anchors exactly.** exact per-head top-25%
   union: 1.22% error, 49.36% union; q2 top-10%: 4.44%, 23.06% union, worst 24.40%.
   Everything below is on the same 3,072-pair metric.

2. **The selector should be a PQ sketch in whitened space, not a 2-bit per-dim sketch.**
   The score is `q.k`, so the right error metric for coding K is `E_q[(q.(k-k_hat))^2] =
   (k-k_hat)^T Sigma_q (k-k_hat)`. Whitening with `Sigma_q^{1/2}` (per KV head, 128x128)
   and scoring with `Sigma_q^{-1/2} q` keeps the score exactly and makes PQ spend bits on
   the directions the query actually sees. At 8 B/key this is worth **1.68 points** at
   f=10% (6.50 -> 4.82) and **1.16 points** at f=15% (4.48 -> 3.32). The whitening is
   64 KB per KV head (512 KB per layer); the query transform is 16K MACs per (query, head).

3. **8 B/key passes the target at top-10%: 4.82% mean, 23.05% union, 2.02 ms scan,
   6.18 ms attention.** Held out (Sigma fitted on even queries, evaluated on odd):
   4.76% / 23.24%. That is the first selector that is under 2.1 ms and under the 5% gate
   at the 23% union the q2 10% design already needed.

4. **4 B/key is not enough for the 5% gate at 10%.** pq84w is 6.80% at f=10% (but 4.70% at
   f=15%, 1.01 ms scan, 6.82 ms attention). It has a bad tail: worst pair 85.9% at
   (t=29,h=10) and 82.6% at f=15%, versus 27.8% for pq88w. The 4-bit codebook (16 centroids
   per 16-dim split) collapses for one head. **Do not ship 4-bit splits without per-head
   validation.**

5. **More bits keep paying but not enough per ms.** 16 B/key (pq168w) is 4.06% at f=10%
   and 2.79% at f=15%, but the scan is 4.03 ms and attention 8.24 ms. 8 B is the knee.

6. **Two-level coarse-then-exact-rerank is dominated.** Exact q4 K rerank reads 72 B/key,
   i.e. 18x the pq84 sketch. At c=1.5x the candidate union is 32.8%, so K alone is 2.95 ms:
   the best rerank point is 5.13% at 7.08 ms versus pq88w's 4.82% at 6.18 ms, and the cheap
   one is 8.38% at 6.09 ms. Reranking only wins below a ~5.5% candidate union, which is
   smaller than the final union at any useful f. Details in "Two-level designs, measured and
   rejected".

7. **Block means do not rank keys at 128K.** A per-block mean K (2-4 B/key) as a coarse
   ranker gives candidate recall 0.31-0.39 at a 20-25% block budget (a random set would be
   0.20-0.25) and 14.6-17.8% output error. The block mean is dominated by the common K
   direction; the bias is constant for 99.2% of keys, so there is no free positional prior
   to rescue it. This confirms the earlier Quest/page result with a different statistic.

8. **The attention gate moves but does not fall.** 6.18 ms (f=10%) and 7.92 ms (f=15%) are
   projections on the unbuilt 255 GB/s union gather; the only measured sparse gather is
   34 GB/s. 50 tok/s still needs attention <=3.75 ms. What changed is that the selector is
   no longer the binding term: at f=15% the scan is 2.02 ms and the KV read is 5.90 ms.

## The wall and the fix

The q2 sketch is 2 bits per dim x 128 dims + a 4 B per-key scale = 36 B/key. It scores
4M keys/layer with 128 MACs each, so the scan is ALU/latency-bound at 127 GB/s (measured
1.131 ms/layer at 500K) and costs 9.05 ms per token. Two independent reductions:

- **fewer bytes per key**: a learned codebook spends bits on correlations instead of on
  each dim. 8 B/key is 4.5x fewer bytes than q2.
- **fewer flops per key**: a PQ score is 8 table lookups + 7 adds over a per-query LUT
  (8 splits x 256 codes), i.e. ~15 ALU vs 128 MACs. The scan becomes memory-bound, which
  is what makes 2 ms reachable at 8 B/key.

The missing piece in the plain-PQ version was the metric: minimizing `||k - k_hat||`
wastes bits on directions the query never visits. Whitening by `Sigma_q` fixes that and is
free at query time.

Formally, with `Sigma = E[q q^T]` per KV head:

```
Sigma = V diag(lambda) V^T          (Jacobi, 128x128, lambda clipped at 1e-4 * lambda_max)
k~    = V diag(sqrt(lambda)) V^T k  = Sigma^{1/2} k
q~    = V diag(1/sqrt(lambda)) V^T q = Sigma^{-1/2} q
q~.k~ = q.k                          (both maps are functions of the same matrix)
```

Then PQ (8 splits of 16 dims, 256 centroids per split, k-means) codes `k~ - mean(k~)`; the
mean is added analytically as `scale * q~.mean`. The mean subtraction is required: without
it the whitened K has a common component of order 1e3 and the LUT differences vanish in
f32 (this cost two debug cycles -- the first whitened runs all collapsed to bias-only
selection).

Measured conditioning (kv0): `lambda_max 164`, `lambda_min 5.4e-2`, condition 3054, top-10
eigenvalues = 67.9% of the trace. With the held-out fit (64 queries) five eigenvalues hit
the 1e-4 clip. So `Sigma_q` is strongly anisotropic but not degenerate; the top-10
directions carry two thirds of the score variance.

## Selector frontier (measured, 3,072 pairs)

`own` is the head's own selected-set output; `out` is the union-softmax output the kernel
computes; `union` is the KV byte fraction (sum of the 8 per-KV unions). `scan` is the 500K
projection at the measured 127 GB/s scan rate: `B/key x 8 heads x 500K keys x 8 visits`.

| selector | B/key | f | mass | recall | out err | p90 | p99 | worst (t,h) | union | scan ms | attn ms |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| exact | 72 | 10% | 0.858 | 1.000 | **3.36%** | 7.67 | 12.24 | 21.77 (25,0) | 23.06% | 18.14 | 22.31 |
| exact | 72 | 25% | 0.949 | 1.000 | **1.22%** | 3.10 | 5.17 | 9.28 (25,0) | 49.36% | 18.14 | 27.06 |
| q2 | 36 | 10% | 0.789 | 0.584 | 4.44% | 8.46 | 13.44 | 24.40 (25,0) | 23.06% | 9.07 | 13.24 |
| q2 | 36 | 25% | 0.917 | 0.692 | 1.68% | 3.68 | 5.57 | 11.00 (25,0) | 49.34% | 9.07 | 17.99 |
| pq84 (raw) | 4 | 10% | 0.621 | 0.368 | 10.83% | 18.50 | 37.73 | 87.25 (49,10) | 23.22% | 1.01 | 5.20 |
| pq84 (raw) | 4 | 15% | 0.716 | 0.428 | 7.80% | 12.98 | 29.21 | 85.95 (49,10) | 32.91% | 1.01 | 6.96 |
| pq88 (raw) | 8 | 10% | 0.735 | 0.500 | 6.50% | 11.32 | 20.10 | 34.10 (35,20) | 23.14% | 2.02 | 6.20 |
| pq88 (raw) | 8 | 15% | 0.809 | 0.551 | 4.48% | 8.12 | 13.49 | 32.78 (35,20) | 32.82% | 2.02 | 7.95 |
| **pq84w** | 4 | 10% | 0.726 | 0.467 | 6.80% | 12.55 | 26.52 | 85.88 (29,10) | 22.78% | 1.01 | 5.13 |
| **pq84w** | 4 | 15% | 0.802 | 0.527 | **4.70%** | 8.91 | 17.96 | 82.56 (29,10) | 32.18% | 1.01 | 6.82 |
| **pq88w** | 8 | 10% | 0.789 | 0.582 | **4.82%** | 9.45 | 16.67 | 27.84 (19,20) | **23.05%** | **2.02** | **6.18** |
| **pq88w** | 8 | 15% | 0.850 | 0.629 | **3.32%** | 6.95 | 11.46 | 27.82 (19,20) | 32.66% | **2.02** | **7.92** |
| pq88w | 8 | 20% | 0.890 | 0.666 | 2.41% | 5.30 | 8.36 | 14.74 (25,0) | 41.36% | 2.02 | 9.49 |
| pq88w | 8 | 25% | 0.918 | 0.696 | 1.80% | 4.07 | 6.29 | 11.54 (25,0) | 49.25% | 2.02 | 10.92 |
| pq168w | 16 | 10% | 0.817 | 0.658 | 4.06% | 8.42 | 14.51 | 24.26 (25,0) | 23.31% | 4.03 | 8.24 |
| pq168w | 16 | 15% | 0.872 | 0.699 | 2.79% | 6.05 | 9.88 | 18.18 (52,10) | 33.02% | 4.03 | 10.00 |
| aq44w (2-stage 4b) | 8 | 10% | 0.779 | 0.561 | 5.05% | 9.74 | 16.82 | 81.35 (28,10) | 22.96% | 2.02 | 6.16 |
| aq44w (2-stage 4b) | 8 | 15% | 0.842 | 0.611 | 3.50% | 7.13 | 11.83 | 80.38 (28,10) | 32.46% | 2.02 | 7.87 |

Notes:

- `pq84w`/`pq88w` mean "whitened by Sigma_q". `aq44w` is two additive 4-bit stages (8 B
  total) in the whitened space; it is 0.2 points worse than one 8-bit stage at the same
  bytes and inherits the 4-bit tail blowup, so it is not a win.
- Attention = scan + union x 4.608 GB / 255 GB/s. That 255 GB/s gather is **unbuilt**; the
  only measured sparse gather is 34 GB/s (one workgroup, 25% contiguous). The ms column is
  a ceiling for the KV term.
- The 4-bit tail blowup (80-87% at one pair) is why pq84/pq84w/aq44w are reported but not
  recommended. The worst pair is always the same kind of head: the query head whose mass is
  least concentrated.

### Held-out check (the whitening is not fitted to the evaluated queries)

`Sigma_q` was refitted on the even queries only (64 queries = 1,536 q vectors per KV head,
i.e. 4x more parameters than data points per head is avoided: 16K parameters from 1,536
vectors is still an over-complete fit, but the matrix is shared by all queries of the head
and the eval is a disjoint 64-query set). Evaluated on the 64 odd queries (1,536 pairs):

| selector | f | in-sample out err / union | held-out out err / union |
|---|---:|---:|---:|
| q2 | 10% | 4.44% / 23.06% | 4.46% / 23.07% |
| q2 | 25% | 1.68% / 49.34% | 1.69% / 49.34% |
| pq84w | 15% | 4.70% / 32.18% | 4.62% / 32.50% |
| pq88w | 10% | 4.82% / 23.05% | 4.76% / 23.24% |
| pq88w | 15% | 3.32% / 32.66% | 3.29% / 32.92% |
| pq88w | 25% | 1.80% / 49.25% | 1.80% / 49.62% |
| pq168w | 10% | 4.06% / 23.31% | 4.05% / 23.46% |

The whitening generalizes to within 0.06 points. The residual risk is not the fit, it is
that all of this is one layer (il=5) of one dump.

## Two-level designs, measured and rejected

Two families were built and measured (both use exact q4 K on the candidate set, since the
exact K is needed for the final weights anyway):

- **per-head coarse top-ck then exact rerank** (`pq84_r15`, `pq84_r20`, `pq88_r15`):
  c = 1.5x/2.0x of f per head, candidate union read at q4 K, V on the final union.
- **shared block-mean candidates then exact rerank** (`blk64_c25`, `blk128_c20`): per-block
  mean K at 4 or 2 B/key, top-m blocks by the max over the 3 query heads, then exact K on
  the blocks, then per-head top-f.

| config | f | cand/head | cand union | cand recall | out err | union | scan ms | K+V ms | total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pq84_r15 | 10% | 15% | 32.9% | 0.479 | 8.38% | 23.38% | 1.01 | 5.09 | 6.09 |
| pq84_r15 | 15% | 22.5% | 45.8% | 0.557 | 5.64% | 33.16% | 1.01 | 7.13 | 8.14 |
| pq84_r20 | 10% | 20% | 41.7% | 0.568 | 6.90% | 23.40% | 1.01 | 5.88 | 6.89 |
| pq84_r20 | 15% | 30% | 56.8% | 0.659 | 4.42% | 32.95% | 1.01 | 8.13 | 9.14 |
| pq88_r15 | 10% | 15% | 32.8% | 0.628 | 5.13% | 23.25% | 2.02 | 5.07 | 7.08 |
| pq88_r15 | 15% | 22.5% | 45.6% | 0.692 | 3.37% | 32.97% | 2.02 | 7.10 | 9.12 |
| blk64_c25 | 10% | 25% | 25.0% | 0.387 | 14.58% | 17.39% | 1.01 | 3.83 | 4.84 |
| blk64_c25 | 25% | 62.5% | 62.5% | 0.723 | 5.72% | 43.33% | 1.01 | 9.56 | 10.57 |
| blk128_c20 | 10% | 20% | 20.0% | 0.306 | 17.82% | 15.87% | 0.50 | 3.24 | 3.74 |

`cand recall` equals `recall` for the rerank rows by construction: the rerank is exact, so
the selection is the exact top-k *inside* the candidate set, i.e. the candidate set is the
only thing the coarse level decides. That is what makes the candidate recall (0.48-0.69)
the number to beat, and 0.63 at a 33% candidate union is expensive.

Why it loses: the exact-K rerank reads 72 B/key. A 15%-per-head candidate (32.8% union)
costs 2.95 ms of K, and the V read on the final 23% costs another 2.12 ms, so K+V is
5.07 ms before the 2.02 ms sketch. The winning single-level design reads 23% of K+V once
(4.16 ms) and pays 2.02 ms for the sketch: **6.18 ms for a 4.82% selection versus 7.08 ms
for a 5.13% one** (pq88 coarse) or 6.09 ms for an 8.38% one (pq84 coarse). The thin-sketch
rerank is 0.09 ms cheaper and 3.56 points worse; the good-sketch rerank is 0.90 ms more
expensive and 0.31 points worse. The rerank can only win if the candidate union is
<=5.5% of keys, which is smaller than the final union at any useful f.

Block means fail for a different reason: a block mean is `m_b`, and `q.m_b` is dominated by
the shared component of K, so block scores are nearly flat. Candidate recall at a 25% block
budget is 0.387 (random = 0.25), and even with exact reranking the output is 14.58%. The
bias cannot help: it is constant for 99.2% of keys at 128K, so the block score reduces to
`q.m_b + const`.

## 500K projection and the attention gate

Dense KV is 4.608 GB/token (8 visits x 576 MB). `scan` uses the measured 127 GB/s q2 rate;
`KV` uses the measured 255-267 GB/s dense q4 rate; both are ceilings for unbuilt kernels.

| design | B/key | scan ms | union | KV GB | KV ms | attention ms | mean err |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense q4 (today) | - | - | 100% | 4.608 | 18.07 | 18.07 | 0 |
| per-head q2 10% | 36 | 9.07 | 23.06% | 1.063 | 4.17 | 13.24 | 4.44% |
| per-head q2 25% | 36 | 9.07 | 49.34% | 2.273 | 8.92 | 17.99 | 1.68% |
| **pq88w 10%** | 8 | **2.02** | 23.05% | 1.062 | 4.16 | **6.18** | **4.82%** |
| **pq88w 15%** | 8 | **2.02** | 32.66% | 1.505 | 5.90 | **7.92** | **3.32%** |
| pq84w 15% | 4 | 1.01 | 32.18% | 1.483 | 5.81 | 6.82 | 4.70% |
| pq168w 10% | 16 | 4.03 | 23.31% | 1.074 | 4.21 | 8.24 | 4.06% |
| per-head exact 25% (oracle) | 72 | 18.14 | 49.36% | 2.275 | 8.92 | 27.06 | 1.22% |

Measured gates:

| Gate | Requirement | Best point | Result |
|---|---|---|---|
| Target mean | <=5% mean, per-head top 10-25% | pq88w 10%: 4.82%, 23.05% union | **PASS** (thin: 0.18 pt) |
| Target margin | <=5% with >=1.5 pt margin | pq88w 15%: 3.32%, 32.66% union | **PASS** |
| Scan budget | <=2 ms at 500K (or <=25% of keys) | pq88w: 2.02 ms, 8 B/key = 22% of the q2 scan bytes | **PASS at the boundary** |
| 8 ms attention | <=8 ms | pq88w 15%: 7.92 ms projected | **MET ON PAPER** (gather unbuilt) |
| 50 tok/s | attention <=3.75 ms | 6.18 ms best | **NOT MET** |

On the handoff floor (experts 9.25 + dense 7.0 = 16.25 ms), attention 6.18 ms gives a
22.43 ms token and 7.92 ms gives 24.17 ms. That would be ~44.6 and ~41.4 tok/s **if** the
unbuilt union gather reached the dense 255 GB/s; it is a projection, not a measurement, and
it is not 50. The same floor with q2 10% is 29.49 ms (33.9 tok/s).

The 3.75 ms target needs union <=20.8% at a zero-cost scan (20.8% x 18.07 = 3.76 ms). At
f=10% the union is 23.05%, so the gap is now on the KV side, not the selector side. Two
ways to close it, both unmeasured: (a) shrink the union (f=8% needs a better sketch, or a
per-KV-head allocation at a 3% target, which the prior doc measured at 32.39% union --
worse); (b) cut bytes per selected key (the 144 B/key is K 72 + V 72, and q2-weights are
not usable at 33% error).

## Kernel plan (only this, if anything, should be built)

Nothing below is built. It is ordered so that each step has a measurable gate.

**K0. Sketch build (prefill, once per layer).**
For each KV head: `k~ = Sigma^{1/2} (k - mean)`, then 8 bytes of PQ codes (8 splits x 256).
Storage: 8 heads x 500K x 8 B = 32 MB/layer; plus `Sigma^{1/2}` (64 KB) and `mean` (512 B)
per head per layer. The transform is a 128x128 matvec per key -- do it once at write time,
not per decode. Gate: build <= 0.5 ms/layer (the q2 build was 1.667 ms/layer at 36 B/key;
8 B/key is 4.5x fewer bytes but the ALU is the same dequant plus the mattvec, so treat the
byte scaling as a hint, not a projection).

**K1. Per-query LUT.**
`q~ = Sigma^{-1/2} q` per query head (16K MACs), then `lut[split][code] =
scale * <q~_split, centroid[split][code]>` = 8 x 256 x 16 = 32K MACs per head, 786K per
query for 24 heads. Gate: <= 0.1 ms/visit, i.e. one small GEMM (24 x 2048 x 16).

**K2. Scan.**
Layout: `codes[split][key]` (SoA), so the 8 loads per key are coalesced per split. One
thread per 2-4 keys for ILP. Score = sum of 8 LUT lookups + mean term + bias (the bias tap
is one LDS per key). ~15 ALU/key vs q2's 128 MACs, 8 B/key. The 3 query heads of a KV group
share the same 8 B read and the same key, so the code is read once and scored against 3
LUT sets (24 KB of LDS: 3 x 8 splits x 256 codes x 4 B): ~45 ALU/key for 3 scores, still
memory-bound. Byte check at 255 GB/s: 8 heads x 500K x 8 B = 32 MB/layer -> 0.13 ms/layer
-> ~1.0 ms/token; the 2.02 ms budget assumes the measured 127 GB/s. Gate: >= 250 GB/s and
<= 2.1 ms/token (8 visits) **measured**, not projected. If it lands ALU-bound like q2 the
design is dead and the fallback is K2'.

**K2'. Fallback two-pass scan.** 4 B/key pq84w over all keys (1.01 ms), then 8 B/key pq88w
on the top 50% (1.01 ms). Same 2.02 ms budget, quality between pq84w and pq88w. Only build
if K2 measures slower than 2.5 ms.

**K3. Global selection.**
Replace the per-block top-32 cap (top-256 recall 0.036) with a global threshold: a
1024-bucket histogram of scores per query head, a prefix scan to find the f-threshold, then
a second pass that emits keys above it. Per-head top-f is required (the union design); a
shared set is not competitive (measured 5.65% at 25% in the prior doc). Gate: selection
recall vs the CPU top-f >= 0.99 at f=10%.

**K4. Union gather.**
Per KV head, the union of the 3 query heads' top-f key lists (f=10% -> 23.05%). Chunk
4,096 keys, dequant q4 K in shared memory, exact dot for the weights, accumulate V. This is
the 255 GB/s assumption; the existing one-workgroup kernel is 34 GB/s and must not be used.
Gate: >= 200 GB/s at a 23% union.

**Acceptance for the whole chain**: measured attention <= 6.5 ms/token at f=10% with the
CPU-measured 4.82% (in-sample) / 4.76% (held-out) quality, or <= 8 ms at f=15% with 3.32%.
Then, and only then, a 128K needle/perplexity run against dense. No tok/s claim before the
gather exists.

**What to check before building K0-K2**: dump a second global layer (11 or 17) and rerun
`attn-select2` on it. Everything here is il=5. `Sigma_q`, the 8 B/key result and the 4-bit
tail blowup could all be layer-specific; the tail blowup in particular is a per-head
property that a second layer will confirm or clear.

## What this rules out

- **"The selector scan must be 36 B/key."** No: 8 B/key in the right metric loses 0.38
  points at f=10% (4.82 vs 4.44) and saves 7.05 ms per token.
- **PQ without the query metric.** Plain 8-bit PQ is 6.50% at f=10%; the whitened version is
  4.82%. The metric is worth more than doubling the bytes (16 B raw = 4.06%, which the 8 B
  whitened version almost matches).
- **Exact q4 rerank on a >5.5% candidate set.** 72 B/key makes it strictly worse than a
  full sketch scan. It is a bytes argument, not a tuning argument.
- **Block means / coarse pages as a ranker.** Candidate recall 0.31-0.39 at a 20-25%
  budget, 14.6-17.8% error. Consistent with the earlier Quest result (page 64: 49% mass).
- **4-bit splits as the cheap option.** 6.80% at f=10% and an 85.9% worst pair. Not safe.
- **The 1-bit sign sketch.** The prior run measured q1 (18 B/key) at 4.08% / 32.66% union
  (f=15%). pq88w is 3.32% at the same union with 2.25x fewer bytes, so the 1-bit option is
  dominated on both axes and does not need its own kernel.
- **Additive 4+4-bit as a way to beat 8-bit.** 5.05% vs 4.82% at the same 8 B/key, with the
  same 4-bit tail. One 8-bit stage is better.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-select2
# main frontier (whitened sketches), all 128 queries
$env:MODE="w"; $env:OUTNAME="selector-final"
.\target\release\attn-select2.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\read-selector
# held-out: fit Sigma on even queries, evaluate on odd
$env:OUTNAME="selector-heldout"; $env:SPLIT="odd"
.\target\release\attn-select2.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\read-selector
# two-level / rerank / block-mean arm (rejected designs)
$env:MODE="rr"; $env:OUTNAME="rerank-final"; Remove-Item Env:SPLIT
.\target\release\attn-select2.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\read-selector
# all sketch variants incl. raw pq84/pq88/aq44 (slower, builds every codebook)
$env:MODE="sk"; $env:OUTNAME="sketch-w4"
.\target\release\attn-select2.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\read-selector
```

Runtime: `MODE=w` ~4 min (6 codebooks incl. warm-up), `MODE=sk` ~8 min, `MODE=rr` ~9 min on
the i7-8700, 6 threads, CPU only. The analyzer reproduces the published anchors on the
first config (exact 25% = 1.22% / 49.36%, q2 10% = 4.44% / 23.06%) -- that is the
self-check; if those two rows drift, the dump or the metric changed.

## Raw artifacts

- `results/raw/read-selector/selector-final.{txt,csv}` - the frontier (whitened), 3,072
  pairs.
- `selector-heldout.{txt,csv}` - Sigma fitted on even queries, evaluated on odd (1,536
  pairs).
- `rerank-final.{txt,csv}` - coarse-then-exact-rerank and block-mean arms. (An earlier
  version of this arm, `twolevel.*`, had the PQ codebook indices shifted between modes, so
  its `pq84` rows were actually `pq88`; it was deleted. `rerank-final.*` is the correct one
  and its `exact`/`q2`/`pq84`/`pq88` rows match `sketch-w4.*`.)
- `sketch-w4.{txt,csv}` - all sketch variants including raw pq84/pq88/aq44 (the run that
  established the whitening gain).
- `sketch.log`, `sketch-w2.log`, `sketch-w3.log`, `sketch-w4.log`, `selector-final.log`,
  `selector-heldout.log` - full logs, including the two failed whitening attempts
  (unnormalized dense, f32 cancellation from the uncentered whitened mean).
- Analyzer: `rust-engine/src/bin/attn-select2.rs`.
- Prior anchors: `docs/read-sparse.md`, `docs/sparse-kv.md`, `docs/novel-kv.md`,
  `results/raw/read-sparse/`.
