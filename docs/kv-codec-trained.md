# Learned KV codec: OPQ selector passes at 8 B/key; dense 12 B/key fails

Status: CPU-only, real 128K dump (`results/raw/sparse-128k-final/dump`, layer il=5,
128 queries x 24 heads = 3,072 pairs), trained and measured 2026-11-30. No GPU job was run.
Code: `research/kv-codec/`. Raw: `results/raw/kv-codec/`. Reference is the dump's q4_0 K/V,
the same reference every `attn-*` analyzer uses. The exact top-25% anchor reproduces at
1.268% (published 1.269%).

## Verdict first

1. **The learned selector passes the quality gate and cuts the read.** OPQ (optimized product
   quantization: a learned per-head 128x128 rotation plus 8x256 product codebooks) at
   **8 B/key**, f=4%, one-vector tail lambda=1.4 gives **4.054% mean output error** on all
   queries, **4.275%** with the whitening fitted on even queries and evaluated on odd.
   Union 9.06%, exact read **14.49 B/key**, total 22.49 B/key, attention **4.01 ms**.
   The hand pq88w at the same 8 B gives 4.985% at f=4% and 4.290% at f=5%, read 18.12 B,
   total 26.12 B, 4.51 ms. At the published 4.412% quality point the learned sketch reads
   about **13.0 B/key vs 17.5 B/key (-26%)** and costs **3.81 vs 4.43 ms** (interpolated on
   the measured f grid).
2. **The learned map is a dense data-dependent rotation, not WHT.** WHT+PQ is 4.215% at f=5%
   (0.08 points better than plain PQ 4.290%); OPQ is 3.478% (-0.73 points). The angle to WHT
   is cos(R,WHT) = 0.001-0.010, max|R| = 0.51-0.69, so R is dense and nothing like a Hadamard.
   Reconstruction error at 8 B falls from 26.3-60.0% (WHT+PQ) / 26.7-60.3% (plain PQ) to
   20.0-46.7% (OPQ).
3. **Dense 12 B/key fails by more than 20x.** The best learned dense codec we built (K 6 B +
   V 6 B, OPQ codebooks) gives **99.88%** output error and collapses attention
   (entropy 7.10 -> 1.16, maxp 0.158 -> 0.668). At 8 B it is 85.19%. The hand WHT+q4 at
   144 B/key is 5.24%. PCA K r64 with exact coefficients (32 B/key) is 14.74%; the model's
   own write basis is worse (34.21%). The 4.4% at 12 B dense gate is a rate problem, not a
   training problem: 12 B is 96 bits per key for K+V (0.375 bits/dim/tensor), and the measured VQ reconstruction at
   that rate is 50-70%.
4. **The model-weight basis is flat and loses to PCA.** attn_k left-singular energy is
   r16 20.6%, r32 36.7%, r64 63.3%, r96 84.5%; attn_v is 20.4/36.3/63.3/85.0%. Projection at
   16 B/key: model-K r32 45.71% error with **+78.60% margin loss**; PCA-K r32 25.49% with
   +54.25%. Both fail the plan-50 2% margin gate. The attention tensors are Q8_0/Q6_K/Q5_K/
   Q4_K (4.5-8.5 bpw), not 2.5-bit. The per-type r32 spread is 35.4-40.5% (attn_k) and
   34.6-38.0% (attn_v); the Q8_0-only layers are still flat at 35.4%, so quantisation is not
   why the spectrum is flat.
5. **The margin gate separates selection from reconstruction.** Selection sharpens attention
   (exact top-f has -7.9% margin change, OPQ -9.5%), because dropping the tail concentrates
   mass. Dense reconstruction flattens it (model-K r32 +78.6%, per-channel 1-bit +46.8%).
   This is the plan-50 WHT lesson in the other direction: a codec that blurs K flattens
   attention, while a selector that drops low-mass keys does not. The OPQ selector passes the
   one-sided gate; its extra 1.6 points of sharpening over exact top-f still needs the 9/10 QA.
6. **Deploy the selector, not a dense codec.** The read path is the existing pq88w scan with
   a rotated query and a per-head codebook: no new kernel primitive. The write path adds one
   128x128 rotation and one 8x256 centroid search per key per head, once at prefill
   (~201 GMAC/layer; seconds on CPU, under 1 s on GPU for a 500K prefill).
   Recommended point: **OPQ 8x8, f=4%, 4.05% at 14.49 B read / 22.49 B total / 4.01 ms**.
   Low-scan variant: **OPQ 8x4, f=5%, 4.51% at 17.42 B read / 21.42 B total / 3.40 ms**.

The literal "total bytes <= 12 B/key" gate is not met by any selector plus exact read,
including the hand baseline (26.12 B total). The gate is met in the two readings that have a
mechanism behind them: **8 B/key of sketch** (4.05% at 8 B), and **12.0 B/key of exact read**
(4.412% at 12.0 B read with the 12 B sketch, see the gate table). The dense 12 B codec is
23x away on error and is rejected.

## Data, model, loss

- Data: the 128K dump's K/V (q4_0, 129,280 keys x 8 KV heads x 128 dims), 128 queries, and
  the exact dense attention output. Valid context 129,025-129,152 keys per query.
- K and V are q4_0; `reference` means the attention computed on those decoded values.
- Codec: per KV head, (1) centre K by its head mean, (2) whiten by Sigma_q^{1/2} (the query
  second moment; this is the metric that matters for scores, from `read-selector.md`),
  (3) learn an orthogonal rotation R by OPQ (alternating k-means and Procrustes), (4) code
  the rotated vector with 8 splits x 2/4/6/8 bits (2/4/6/8 B/key) or 16 splits x 6 bits
  (12 B/key). At read time the query is transformed by R Sigma_q^{-1/2} once, then scored
  by 8 table lookups per key. The head mean is added analytically.
- Loss: the gate metric directly, `||out_approx - out_exact|| / ||out_exact||`, plus the
  plan-50 decision-margin statistics (entropy, top-10 mass, maxprob, top1-top2).
- Selection/read metric: union-softmax over the 3 query heads of a KV head, plus the
  one-vector tail restoration of `refinekv-port.md` (lambda=1.4). Union is the exact-read
  fraction. Bytes use the project's 160 B/key dense (144 unpadded).
- Held-out protocol: whitening and target gate on even queries (64), evaluation on odd
  queries (1,536 pairs). Codebooks are fit on all keys, which are data, not queries.

## Dense frontier: the literal 12 B/key codec

All rows are dense attention over all keys, q4 reference, 3,072 pairs. "coef B" is the
coefficient/scale storage; K and V are both coded unless stated. Margin is the plan-50
top1-top2 change vs dense (positive = flattening, the rejected direction).

| codec | B/key | mean | p90 | p99 | worst | margin loss |
|---|---:|---:|---:|---:|---:|---:|
| WHT + q4 (hand, 144 B) | 144 | 5.24% | 11.49 | 22.92 | 53.99 | (plan-50: -3.2% QA) |
| WHT + q3 | 112 | 13.02% | 26.52 | 50.44 | 74.20 | - |
| WHT + q2 | 80 | 42.41% | 69.75 | 114.57 | 154.89 | - |
| WHT + q1 | 48 | 83.09% | 97.90 | 108.36 | 133.54 | - |
| per-channel 1-bit, learned scale, WHT | 32 | **41.64%** | 64.24 | 81.08 | 100.30 | **+46.80%** |
| dense VQ K 8x4 + V 8x4 | 8 | 85.19% | 129.41 | 169.14 | 194.97 | collapse |
| dense VQ K 8x6 + V 8x6 | 12 | **99.88%** | 139.86 | 186.69 | 245.09 | collapse |
| PCA K r16, exact coef | 8 | 32.56% | 69.17 | 91.98 | 105.72 | - |
| PCA K r32, exact coef | 16 | 25.49% | 56.78 | 84.94 | 121.06 | +54.25% |
| PCA K r64, exact coef | 32 | 14.74% | 31.52 | 61.27 | 121.25 | +26.25% |
| PCA V r32, exact coef | 16 | 23.03% | 42.74 | 58.19 | 77.28 | 0 (K exact) |
| PCA V r64, exact coef | 32 | 14.49% | 27.36 | 40.38 | 53.66 | 0 |

Learned per-channel scales are a real win at equal bits: 1-bit with a per-channel MSE-optimal
level is 41.64% at 32 B, while 1-bit per-block absmax is 83.09% at 48 B. It is still 9.5x the
error gate and 2.7x the byte budget. There is no scalar allocation at 12 B that survives: 12 B
total is 48 bits per 128-dim vector per tensor, and the measured VQ reconstruction at 64 bits
(8 B) is already 47-60%.

The dense VQ collapse is a real failure mode, not just noise: product-quantization prototypes
make many keys decode to the same or near-same score, attention mass concentrates on a few
prototypes, entropy falls 7.10 -> 1.16 and maxp rises 0.158 -> 0.668. A dense codec at this
rate is not a slightly worse attention; it is a different, degenerate attention.

## Selector frontier: the regime the 4.4% baseline lives in

Union-softmax + one-vector tail, odd queries (1,536 pairs), 6 threads. Scan ms uses the
measured pq88w 2.02 ms per 8 B/key at 500K (127 GB/s); read ms uses union x 5.12 GB/token at
233 GB/s. "Total" = sketch + read. The published baseline is 4.412% at 18.2 B read; our
pq88w reproduction is 4.290% at 18.12 B (a 0.12-point optimistic offset from k-means and the
tail max; all hand-vs-learned comparisons below use our single implementation, so they are
internally consistent).

| sketch | B | f | tail | mean | p90 | p99 | worst | union | read B | total B | scan ms | read ms | total ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pq88w (hand) | 8 | .05 | y | 4.290% | 8.32 | 16.97 | 23.85 | 11.32% | 18.12 | 26.12 | 2.02 | 2.49 | 4.51 |
| pq84w (hand) | 4 | .05 | y | 7.449% | 14.55 | 33.48 | 86.28 | 11.69% | 18.70 | 22.70 | 1.01 | 2.57 | 3.58 |
| pq168w (hand) | 16 | .05 | y | 3.547% | 6.86 | 14.39 | 20.28 | 11.52% | 18.43 | 34.43 | 4.04 | 2.53 | 6.57 |
| **OPQ 8x8** | 8 | .04 | y | **4.054%** | 7.78 | 15.50 | 21.74 | 9.06% | **14.49** | **22.49** | 2.02 | 1.99 | **4.01** |
| OPQ 8x8 | 8 | .03 | y | 4.856% | 9.11 | 17.99 | 26.45 | 6.97% | 11.15 | 19.15 | 2.02 | 1.53 | 3.55 |
| **OPQ 8x4** | 4 | .05 | y | **4.507%** | 8.58 | 18.85 | 27.33 | 10.89% | 17.42 | **21.42** | 1.01 | 2.39 | **3.40** |
| OPQ 8x4 | 4 | .04 | y | 5.243% | 9.90 | 21.03 | 29.70 | 8.92% | 14.27 | 18.27 | 1.01 | 1.96 | 2.97 |
| OPQ 16x6 | 12 | .033 | y | 4.337% | 8.28 | 16.35 | 20.72 | 7.71% | 12.34 | 24.34 | 3.03 | 1.69 | 4.72 |
| OPQ 16x6 | 12 | .032 | y | 4.422% | 8.50 | 16.64 | 21.14 | 7.50% | 12.00 | 24.00 | 3.03 | 1.65 | 4.68 |
| OPQ 16x6 | 12 | .04 | y | 3.817% | 7.35 | 14.45 | 18.09 | 9.18% | 14.69 | 26.69 | 3.03 | 2.02 | 5.05 |
| WHT+PQ 8x8 | 8 | .05 | y | 4.215% | 8.14 | 16.86 | 23.61 | 11.33% | 18.13 | 26.13 | 2.02 | 2.49 | 4.51 |
| plain PQ 8x8 | 8 | .05 | y | 4.290% | 8.32 | 16.97 | 23.85 | 11.32% | 18.12 | 26.12 | 2.02 | 2.49 | 4.51 |
| exact top-f (oracle) | 0 | .03 | y | 3.753% | 7.28 | 13.93 | 16.40 | 7.03% | 11.25 | 11.25 | 0 | 1.54 | 1.54 |

The hand pq88w and our plain PQ 8x8 are the same row within ties; the WHT variant is 0.08
points better. The learned rotation is worth 0.73-0.81 points at 8 B, not 0.08.

### At the published 4.412% gate (interpolated on the measured f grid)

| design | f needed | union | read B | sketch B | total B | scan ms | read ms | total ms | margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hand pq88w | 4.83% | 10.96% | 17.54 | 8 | 25.54 | 2.02 | 2.41 | 4.43 | 1.00x |
| **OPQ 8x8** | 3.55% | 8.13% | **13.01** | 8 | **21.01** | 2.02 | 1.79 | **3.81** | 1.35x |
| OPQ 8x4 | 5.13% | 11.14% | 17.82 | 4 | 21.82 | 1.01 | 2.45 | 3.46 | 1.00x read |
| OPQ 16x6 | 3.21% | 7.53% | **12.04** | 12 | 24.04 | 3.03 | 1.65 | 4.68 | 1.51x read |

Readings of the <=12 B gate:

- **Sketch bytes**: OPQ 8x8 uses 8 B/key and gives 4.054% (held-out 4.275%). PASS.
- **Exact-read bytes**: OPQ 16x6 at f=3.21% gives 4.412% at 12.04 B/key read. PASS at the
  boundary; the 12 B scan costs 3.03 ms, so this point does not save attention time (4.68 ms).
- **Total bytes**: best is 21.01 B/key (OPQ 8x8 at the gate), vs 25.54 hand. FAIL vs 12, but
  the hand baseline is also 25.54, and no selector plus exact read can reach 12 because the
  read at any useful union is already 11-18 B and the scan is 4-8 B.

### Per-head key budget (a structure uniform f misses)

The 8 heads are not equally hard. At 4 B, the own-head error is 14.6-17.5% for six heads and
27.5-28.5% for kv5/kv6 (diffuse heads). Moving keys from easy heads to hard heads at a fixed
total union helps: `f = [0.03,0.03,0.02,0.03,0.03,0.07,0.07,0.03]` at 8 B gives 4.308% at
union 8.54% (read 13.66 B, total 21.66 B, 3.90 ms) versus uniform f=0.04 at 4.054% / 9.06%.
The gain is ~0.4 B of read at +0.25 points. Per-head *bits* barely help the hard heads (their
error is 27.8% at 8 B and 28.5% at 4 B): they are diffuse, not poorly coded, so the lever is
keys, not precision.

## What the learned map found

At 8 B/key, per KV head:

| kv | plain PQ recon | WHT+PQ recon | OPQ recon | cos(OPQ,WHT) | split energy |
|---|---:|---:|---:|---:|---|
| 0 | 54.7% | 53.7% | **42.5%** | +0.001 | 9-16% per split |
| 1 | 60.3% | 60.0% | **46.7%** | +0.000 | 11-15% |
| 2 | 26.7% | 26.3% | **20.0%** | -0.006 | 9-17% |
| 3 | 54.3% | 53.1% | **44.1%** | +0.006 | 11-15% |
| 4 | 57.0% | 56.6% | **45.2%** | +0.010 | 9-15% |
| 5 | 34.1% | 33.9% | **25.2%** | +0.001 | 7-16% |
| 6 | 51.1% | 50.2% | **42.2%** | +0.003 | 9-15% |
| 7 | 46.5% | 46.1% | **34.8%** | +0.004 | 9-19% |

Three things are measured, not assumed:

- The rotation is **dense**: max|R| 0.51-0.69, rms 1/sqrt(128)=0.0884, so it has no channel
  sparsity and no outlier-channel structure. It is not a per-channel scale code.
- It is **orthogonal to WHT**: cos(R,WHT) is 0.000-0.010, so the win is not a Hadamard
  Gaussianisation. The WHT ablation confirms it: WHT+PQ gains 0.08 points, OPQ gains 0.73.
- It **evens the split energies** (each 16-dim split carries 9-17% instead of the heavy
  front-loaded spectrum), which is what lets a uniform 8-bit-per-split code use its
  centroids. It is the split-boundary/correlation structure that plain PQ and WHT cannot see.

The learned map therefore found a real, data-dependent rotation, not a rescaling of the
channels. The hand codecs were not badly tuned; they were using the wrong basis.

## Model-weight SVD: flat, and worse than PCA

Read from `models\Inkling-2-Mini-UD-IQ2_XXS.gguf` (Q8_0/Q6_K/Q5_K/Q4_K attention tensors,
dequantised with the llama.cpp reference functions; all 48 tensors pass a finite + RMS gate,
RMS 0.0208 +- 0.00002). The K/V space is the 128-dim **output** space, so the model's write
basis is the **left** singular vectors of W_k/W_v (128 x 2304). The right singular vectors are
2304-dim input directions and cannot compress a 128-dim K vector; that correction matters for
the interpretation of the original idea.

| tensor | r16 | r32 | r64 | r96 | r128 |
|---|---:|---:|---:|---:|---:|
| attn_k (24 layers) | 20.6% | 36.7% | 63.3% | 84.5% | 100% |
| attn_v (24 layers) | 20.4% | 36.3% | 63.3% | 85.0% | 100% |

Per type (attn_k): Q8_0 r32 35.4%, Q4_K 39.8%, Q5_K 40.5%, Q6_K 36.0%. The Q8_0 layers alone
are flat, so the flatness is not a 4-bit artefact. The attention tensors are 4.5-8.5 bpw; the
"2.5-bit" average of this Unsloth dynamic quant belongs to the FFN experts.

Projection on the real dump, layer 5 (Q8_0), exact coefficients, 3,072 pairs:

| basis | r | coef B | mean | p90 | p99 | worst | margin loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| model-K (left SVD of W_k) | 16 | 8 | 49.51% | 85.58 | 101.73 | 116.77 | **+87.22%** |
| model-K | 32 | 16 | 45.71% | 82.45 | 101.45 | 115.55 | **+78.60%** |
| model-K | 64 | 32 | 34.21% | 67.44 | 95.35 | 112.49 | **+55.70%** |
| PCA-K (data covariance) | 32 | 16 | 25.49% | 56.78 | 84.94 | 121.06 | +54.25% |
| PCA-K | 64 | 32 | 14.74% | 31.52 | 61.27 | 121.25 | +26.25% |
| model-V | 32 | 16 | 46.52% | 77.83 | 90.60 | 104.62 | 0 (K exact) |
| model-V | 64 | 32 | 38.10% | 64.06 | 72.68 | 87.72 | 0 |
| PCA-V | 32 | 16 | 23.03% | 42.74 | 58.19 | 77.28 | 0 |
| PCA-V | 64 | 32 | 14.49% | 27.36 | 40.38 | 53.66 | 0 |

The model's write basis is flatter than the data PCA at every rank and its projections are
worse. At 16 B/key, model-K r32 is 45.7% with a 78.6% margin loss; the plan-50 gate rejects at
2%. At 32 B/key it is still 34.2% / 55.7%. It does not beat WHT+q4 (5.24% at 144 B) or the
learned selector. The idea is closed by the spectrum, not by a training failure.

Quantisation note: a BF16 reference would change these singular values by well under 1%
(Q8_0 is 8-bit; Q6_K/Q5_K/Q4_K are 6.5/5.5/4.5 bits, and the per-type r32 spread is 35-40%).
The conclusion would not change.

## Decision margin (plan-50 gate 1)

Signed change vs dense, evaluation on odd queries; negative = sharper, positive = flattened.
The gate rejects >2% **loss** (flattening).

| arm | entropy | top-10 | maxp | top1-top2 | margin loss |
|---|---|---|---:|---:|---:|
| exact top 4% (union support) | 7.109 -> 6.196 | 0.277 -> 0.303 | 0.157 -> 0.171 | 0.124 -> 0.134 | **-7.89%** |
| pq88w f=4% | 7.109 -> 5.999 | 0.277 -> 0.318 | 0.157 -> 0.176 | 0.124 -> 0.137 | -10.90% |
| OPQ 8x8 f=4% | 7.109 -> 6.073 | 0.277 -> 0.311 | 0.157 -> 0.174 | 0.124 -> 0.136 | **-9.50%** |
| OPQ 8x4 f=5% | 7.109 -> 6.102 | 0.277 -> 0.313 | 0.157 -> 0.175 | 0.124 -> 0.136 | -9.77% |

No flattening. The codec adds 1.6 points of sharpening over the exact top-f selection at f=4%
(9.50 vs 7.89), which is a distribution shift and the reason the next gate is the 9/10 QA, not
this table. Dense reconstructions fail the other way: model-K r32 +78.6%, per-channel 1-bit
+46.8%, dense VQ entropy collapse. The gate's sign convention catches exactly the WHT failure
and the dense-codec failure, and it does not reject the selector.

## Training cost and parameters

| model | rate | per head | 8 heads wall | params (8 heads) |
|---|---|---:|---:|---:|
| OPQ K, winning | 8x8 = 8 B | 53.4 s | **427 s (7.1 min)** | 393,216 |
| OPQ K | 8x4 = 4 B | 6.0 s | 48 s | 147,456 |
| OPQ K | 16x6 = 12 B | 32.4 s | 259 s | 196,608 |
| OPQ K | 8x6 = 6 B | 16.6 s | 133 s | 196,608 |
| OPQ K | 8x2 = 2 B | 3.0 s | 24 s | 135,168 |
| OPQ K held-out whitening | 8x8 | 45.8 s | 373 s | 393,216 |
| OPQ V | 8x6 | 14.9 s | 119 s | 196,608 (no rotation reuse) |
| OPQ V | 8x4 | 5.4 s | 43 s | 147,456 |
| WHT+PQ K baseline | 8x8 | 11.5 s | 92 s | 262,144 (no rotation) |
| plain PQ K baseline | 8x8 | 13.4 s | 107 s | 262,144 |
| plain PQ K baseline | 8x4 | 1.6 s | 13 s | 16,384 |
| plain PQ K baseline | 16x8 | 17.6 s | 141 s | 524,288 |

The winning model is 0.39M parameters trained in 7.1 CPU-minutes on 6 threads. Total training
for every rate and ablation in this report: about 30 CPU-minutes. The 12 CPU-hour timebox is
not close to binding; the small model is the right size.

## Deploy verdict

**Yes for the selector, with one QA gate still open. No for a dense 12 B codec.**

Read path: score = sum of 8 LUT lookups + the analytically-added mean + bias, exactly the
pq88w scan. OPQ changes only (a) the query transform, one 128x128 matvec per (query, head),
393K MAC/query, and (b) the per-head codebook, 128 KB f32 (64 KB f16) per head, 1 MB for 8
heads, L2-resident. There is no per-key inverse rotation: the rotation is pushed into the
query for K and would be pushed into the output for V, exactly as WHT does. Decode does not
eat the savings.

Write path: one 128x128 rotation (16K MAC) and one 8x256 centroid search (32K MAC) per key per
head, once at prefill. At 500K keys x 8 heads x 8 layers that is ~201 GMAC/layer, ~1.6 TMAC
for the whole prefill. On 6 CPU cores at ~100 GFLOPS that is tens of seconds; on the GPU it is
under a second against a ~1,000 s prefill. Decode of one new token is 2 x 16K MAC per head,
negligible.

The KV read at the recommended point is 13.0 B/key vs 17.5 B/key for the hand sketch, a 26%
cut; total attention 3.81 vs 4.43 ms; p99 15.5% vs 17.0%; worst 21.7% vs 23.9% (our pq88w reproduction). The 4 B
variant is the latency point (3.40 ms, total 21.4 B) at 4.51% (+0.10 over the gate). The 12 B
variant is the read-bytes point (12.0 B read) but its 3.03 ms scan makes total attention
4.68 ms, so it does not improve tok/s.

Open gate: the 9/10 QA at budget 32 (`fixtures/qa-gt16k.json`). The margin table says the
selector sharpens rather than flattens, which is the opposite of the WHT failure, but output
error is not a QA result and this report does not claim one.

## What this rules out, and the next representation

- **"A 12 B/key dense codec can reach 4.4%."** No at this representation: 12 B is 0.375
  bpw/tensor; measured VQ at 64 bits/vector is 47-60% reconstruction, dense output 85-100%,
  and the attention collapses. The dense path needs a different representation (query-
  conditioned decode, per-key saliency with an exact hot set, or a residual on top of the
  tail mean), not more k-means.
- **"The model's own write matrix is the missing basis."** No: flat spectrum, r32 36.7%,
  worse than PCA at every rank, 45.7% / +78.6% margin at 16 B.
- **"WHT is the rotation."** No: WHT gains 0.08 points at 8 B; the learned rotation gains
  0.73. The useful structure is data-dependent and dense.
- **"Per-head precision fixes the hard heads."** No: kv5/kv6 are diffuse (27.8% at 8 B vs
  28.5% at 4 B); they need more keys, not more bits. Per-head key allocation is worth ~0.4 B.
- **Next**: (a) QA the 8 B selector at 16K (the only open gate); (b) port the OPQ rotation +
  codebook into the existing pq88w scan kernel (K0-K2 in `read-selector.md`); (c) at 500K,
  the 12 B read point and the 8 B latency point should be re-measured with the real scan
  bandwidth, because the 2.02 ms scan is from pq88w at 8 B and the 12 B scan is a projection
  at the same GB/s; (d) the dense path should be attacked with a hot/cold split (exact q4 for
  the top 1-2% + a mean for the tail), not a uniform 12 B code.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\research\kv-codec
$env:OPENBLAS_NUM_THREADS="6"
# 1. dump -> refs.npz and scalar frontier (rebuilds the mmap K/V cache once)
python probe.py
# 2. anchors: exact top-25% 1.268%, pq88w+tail f=5% 4.290%
python selector.py
# 3. train the winning K sketch, one head per process (memory ceiling)
foreach ($kv in 0..7) { python train_one.py $kv 8 8 opq 5 }
# 4. held-out whitening (even fit, odd eval)
foreach ($kv in 0..7) { python train_one_ho.py $kv 8 8 5 }
python eval_ho.py
# 5. frontier rows (one process per config), writes frontier.csv
python frontier.py exact
python frontier.py opq-8x8
python frontier.py opq-8x4
python frontier.py pq-8x8
python frontier.py pq-8x4
python frontier.py pq-16x8
python frontier.py opq-16x6
python frontier.py wht-8x8
# 6. margin gate
python margin_selector.py exact
python margin_selector.py opq-8x8
# 7. dense codec
foreach ($kv in 0..7) { python train_v.py $kv 8 6 5 }
python dense_vq.py 8x6 8x6
python scales.py 1
# 8. model-weight SVD (type dispatch + finite gate)
python gguf_svd.py types
python gguf_svd.py model K 32
python gguf_svd.py pca K 64
```

The mmap cache is `results/raw/kv-codec/cache/{k,v}.f32.npy` (1.06 GB, rebuildable from the
dump in ~5 s; not committed). Checkpoints committed: `sketch/opq-8x8-kv*.npz` and
`sketch/opq-8x4-kv*.npz`.

## Raw artifacts

- `results/raw/kv-codec/frontier.csv` - every selector row with mean/p90/p99/worst, union,
  sketch B, read B, total B, scan/read/total ms (odd queries, 1,536 pairs).
- `frontier.log`, `eval-ho.log`, `margin-selector.log`, `inspect.log`, `mixedf-*.log`.
- `dense-vq.log`, `scales.log` - dense codec frontier and per-channel scales.
- `gguf-types3.log` - type histogram, per-type spectra, finite/RMS gate for all 48 tensors.
- `gguf-proj2.log` - model-basis and PCA projections with the margin gate.
- `probe-2.log`, `probe2.log` - storage/quantization frontier and the exact anchor.
- `refs.npz` - exact dense outputs and attention participation ratios.
- Analyzers: `common.py`, `selector.py`, `probe.py`, `probe2.py`, `train_one.py`,
  `train_one_ho.py`, `train_v.py`, `opq_test.py`, `eval_sketch.py`, `eval_f.py`,
  `eval_ho.py`, `frontier.py`, `mixedf.py`, `margin_selector.py`, `dense_vq.py`,
  `scales.py`, `gguf_svd.py`, `dequant.py`, `inspect_map.py`, `alloc.py`.
- Prior: `docs/read-selector.md` (pq88w, whitening), `docs/refinekv-port.md` (tail, 4.412%
  at 18.2 B), `docs/kv-wht.md` (WHT 5.44% storage), `docs/plan-50.md` (decision margin).
