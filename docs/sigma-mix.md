# Sigma_mix: one mixed query metric does not close the 4.5% gate

Status: measured, CPU-only, 2026-11-30. This document answers the question the
mixture proposal was made to answer, and the answer is **no**: no single
`Sigma_mix = alpha*Sigma_doc + (1-alpha)*Sigma_ans` in the measured family reaches
a held-out mean of 4.5%, and neither does a per-query oracle over the five arms.
The best single global arm on the four (which include the document query) is
`alpha=0.1`: **5.88% mean / 7.19% worst** in-engine (6.21 / 7.38 offline). On
the answer-only sets the best global arm is `alpha=0` (5.93 / 8.15 offline on
six held-out answers; 5.53 / 7.78 on 17 positions), and it is still above 4.5.
A per-query oracle over `alpha in {0, 0.1, 0.2, 0.5, 1.0}` reaches **5.27% mean
/ 6.92% worst** in-engine (5.63 / 7.27 offline). The gap is the selector's own
error floor at ~12% union, not the regime mismatch.

The two corrections that matter:

1. **The 4.13% and 4.87% rows in `docs/kv-sparse-engine.md` were fitted on the
   query they score.** `doc-t0` is inside the 128-token `Sigma_q(D)` fit and
   each answer token is inside the 6,549-token `Sigma_q(A)` fit. On a six-token
   holdout the matched arms move to **7.61%** (`doc-t0`, pure doc fit) and
   **5.03%** (`ans-t3000`, pure answer fit). The answer rows barely move; the
   document row does.
2. **The regime is a forward-type split, not a per-query continuum.** The 17
   evaluated document queries (`doc-t0` + 16 held-out) prefer a doc-bearing arm;
   all 17 unique evaluated answer queries (six held-out + 11 extra position
   tokens) are best served by the answer arm (a=0, or a=0.1 within 0.1 point).
   There is no decode-step crossover `k>0`: `t0`
   is already answer-like. At L5 the two populations are separated exactly by
   query RMS (`doc 1.651-1.911`, `answer 1.249-1.538`), so a free per-query
   selector exists at that layer — but it only reaches the oracle, which is
   5.27/6.92.

All numbers below are at `--sel-frac 0.055`, `lambda 1.4`, 1,028 forced keys,
union 11.4-13.6% unless stated. Raw artefacts:
`results/raw/sel-fit/mix2/cpu-six.json`, `cpu-pos.json`, `cpu-doc.json`,
`curve.json`, `stability.json`, the engine smoke logs
`results/raw/sel-fit/mixture/smoke-*.log`, and `scripts/fit-sigma-mix.py`.

---

## 1. The metric, stated exactly

The engine's audit (`serve-500k --bench-sel`, `bench_sel` at
`rust-engine/src/bin/serve-500k.rs:3001`) prints one number per query visit:

```
out err = || out_sparse - out_dense || / || out_dense ||
```

pooled over all **24 query heads x 128 dims** of that visit (one global squared
norm, not a mean of per-head ratios):

* `out_dense` = exact softmax over all **499,995** q4 keys plus the learned
  sink (score 0). Scores are `(q.k/sqrt(128) + bias[head][min(1024, qpos-k)]) *
  tau`, `tau = 1 + 0.1*ln((qpos+1)/8192) = 1.4111` at `qpos=499,994`.
* `out_sparse` = the same softmax restricted to the selector's **union of the
  three query heads' top-f sets** plus the forced **4 sink + 1,024 recent**
  keys, plus the **lambda=1.4 tail**: one residual `(kbar, vbar, count)` per KV
  head over the dropped keys, with `kbar_res=(sum_all-sum_selected)/r`,
  mass `lambda*r`, value `lambda*(vsum_all-vsum_selected)`.
* K and V are the q4 rows decoded exactly as `attn_fused4` does (4 blocks x 32
  dims, f16 scale, 16 packed nibble bytes at `o+2..o+17`). The dense reference
  and the sparse output read the same rows, so quantisation cancels in the
  comparison.
* The bias table is the real one from the 128K dump (`24 x 1025` f32, token 0),
  used for every query the way the engine audit does it.

The comparison therefore measures **selection + tail error**, not K/V
quantisation error.

---

## 2. Code and data map

### 2.1 The fit code (engine, CPU)

| what | where |
|---|---|
| QDMP1 load | `serve-500k.rs` `qdump_load` (~944) |
| `Sigma_q[kv] = (1/nq) sum q q^T`, uncentred, 3 heads/KV, skip set | `serve-500k.rs` `q_sigma` (~965) |
| per-head fit: `mu_k` over the 3,072-key sample, 1e-4*lmax clip, `Sigma^+-1/2`, `mu_w=W_k mu_k` | `serve-500k.rs` `sel_fit_head` (~764) |
| deterministic k-means: init `c = pts[(c*7919+13) % n]`, 6 Lloyd iterations, 8 splits x 256 x 16 | `serve-500k.rs` `sel_train_pq` (~697) |
| mixture, skip env, fit cache, row sums, per-layer setup | `serve-500k.rs` `SelState::setup` (~1246) |
| q4 row decode | `serve-500k.rs` `sel_deq_row` (~1091) |
| shared score function (analyzer + CPU emulator) | `rust-engine/src/pqref.rs` |
| encode kernel | `shaders/pq_encode.comp` |
| LUT / threshold / scan | `shaders/pq_lut.comp`, `pq_thresh_eng.comp`, `pq_scan_eng.comp` |
| sparse attention + tail | `shaders/attn_sel.comp`, `tail_sel.comp` |
| out-err audit | `serve-500k.rs` `bench_sel` (~3001) |
| CPU analyzer of the 128K dump (the 4.412% frontier) | `rust-engine/src/bin/attn-refine.rs` |
| CPU emulator of the GPU selector | `rust-engine/src/bin/pq-sim.rs` |
| prior mixture design check (proxy only, not out-err) | `scripts/sel-mixture-fit.py`, `results/raw/sel-fit/mixture/cpu-mix.json` |
| this work | `scripts/fit-sigma-mix.py` |

The key property is that `W_q = V L^-1/2 V^T` and `W_k = V L^+1/2 V^T` come
from the same eigendecomposition, so `q_w . k_w = q . k` exactly and changing
`Sigma` changes only the quantiser's residual metric and the codebook, not the
attention score. A mixture is therefore a linear combination **before** the
eigendecomposition, exactly as the engine implements it.

### 2.2 The dump format (QDMP1)

```
"QDMP1\0\0\0", u32 n_slots, u32 nh=24, u32 hd=128, u32 n_tok,
n_slots x u32 layer,
n_tok x n_slots x 24 x 128 f32        # [token][visit][head][dim]
```

* `qdump-500k-c30.bin`: 6,549 tokens x 8 visit slots, 643.8 MB. Slot list is
  visit-indexed `[5,11,17,11,17,11,17,23]`, not layer-indexed; layer 5 has one
  slot and **19,647 query rows per KV head** (3 x 6,549).
* `qdump-128k-l5.bin`: 128 document tokens x 1 slot, 1.57 MB, **384 rows/head**.
* The checkpoint `kv48-c30-s05.bin` is 640,728,864 B: 32-byte `INKP48` header
  (magic, total u64, fnv1a u64, WHT flag), then `K: 8 x 500,507 x 80` and
  `V: 8 x 500,507 x 80`, then history. The engine loads the first 499,995 rows
  of each head; this script does the same.
* `bias.bin` is `128 x 24 x 1025` f32 from the 128K dump; the engine refits a
  rank-16 `r` from it and rebuilds the table. This script uses the stored table
  directly. The reconstruction difference is part of the +0.1..+1.1 point
  calibration offset below.

### 2.3 The new script

`scripts/fit-sigma-mix.py` rebuilds the engine pipeline on the host:

1. `sigma()` from the dumps with a skip set (identical to `q_sigma`);
2. `clip_eig()` and `fit_head()` (identical to `sel_fit_head`; verified against
   the engine's cached fits to **3.3e-6** on centroids and **8e-8** on `W_q`);
3. `encode()` (identical to `pq_encode.comp`);
4. `select()` (per-head strided sample + 26 bisections + scan);
5. `exact_scores()` + dense/selected/tail output and the pooled out-err.

It reproduces the engine's **ranking in all 17 comparable (query, alpha) pairs**
and is **+0.10..+1.06 points** high in absolute error (mean +0.44). The offset
is one-signed (bias-table reconstruction and code ties), so the offline numbers
are conservative. See table 4.1.

---

## 3. Held-out splits

### 3.1 The split used before

* `scripts/sel-mixture-fit.py` (the proxy design check) used
  `--skip-ans 1500,3000,4000 --skip-doc 0` and evaluated exactly those four
  tokens. Its output `cpu-mix.json` records `holdout_doc=[0]`,
  `holdout_ans=[1500,3000,4000]`.
* The in-engine smoke sweep (`results/raw/sel-fit/mixture/smoke-*.log`) uses
  `INKLING_SEL_QDUMP_SKIP={1000,1500,2000,3000,4000,5000}` and
  `INKLING_SEL_QDUMP_DOC_SKIP={0}`. Every line of every log states the skip
  set; all six answer tokens and doc token 0 are excluded from the fit.

**This is the split reconstructed and used for the primary table.** The six
answer tokens plus `doc-t0` are the only queries that were never in any fit.

Note that the 9.3 audit predates both protocols: its `Sigma_q(A)` and
`Sigma_q(D)` fits had **no skip at all**, so the scored token was in the fit.
The six-token protocol is the first held-out one; the mixture script's
four-token hold was a proxy design check, not the engine audit.

### 3.2 The wider hold used for the position sweep

A per-position table over `t=0..5000` cannot use a fit that contains those
tokens. For the position table the answer fit is rebuilt with
`skip = six ∪ POS` (22 tokens, 19,596 rows/head instead of 19,629; a 0.17%
change). Every tabulated position is excluded from the metric that scores it.
`doc-t0` still uses the doc fit with `skip_doc={0}`.

### 3.3 The document split

The 128-token document dump is split by token:

* fit `Sigma_doc` on tokens **0..63** (192 rows/head);
* validation on tokens **64..92** (8 queries, every 4th);
* test on tokens **96..124** (8 queries, every 4th).

No evaluated doc token is in the doc fit. The answer metric for the mixture is
the six-skip fit. The doc queries are scored against the c30 K/V (the only 500K
cache on disk), so the doc numbers include a **document/corpus mismatch** (the
queries are from the 128K dump's document, the keys are War and Peace). This is
the same protocol as the engine's original 4.13% audit and is stated again in
the caveats.

---

## 4. Results

### 4.1 Calibration: engine smoke vs this pipeline

The engine smoke logs are measured on the RX 6700. The offline pipeline is the
same math on the host. Delta is `offline - engine` (positive = offline worse).

| query | arm | engine % | offline % | delta |
|---|---|---:|---:|---:|
| doc-t0 | a=0.0 | 21.008 | 21.84 | +0.83 |
| doc-t0 | a=0.1 | 6.138 | 6.42 | +0.28 |
| doc-t0 | a=0.2 | 12.633 | 13.25 | +0.62 |
| doc-t0 | a=0.5 | 4.750 | 5.00 | +0.25 |
| doc-t0 | a=1.0 | 7.609 | 8.02 | +0.41 |
| ans-t1500 | a=0.0 | 4.402 | 4.51 | +0.11 |
| ans-t1500 | a=0.1 | 4.707 | 4.85 | +0.14 |
| ans-t1500 | a=0.2 | 5.113 | 5.32 | +0.21 |
| ans-t1500 | a=0.5 | 5.451 | 5.72 | +0.27 |
| ans-t3000 | a=0.0 | 5.031 | 5.76 | +0.73 |
| ans-t3000 | a=0.1 | 5.499 | 6.21 | +0.71 |
| ans-t3000 | a=0.2 | 5.476 | 6.25 | +0.77 |
| ans-t3000 | a=0.5 | 23.527 | 24.59 | +1.06 |
| ans-t4000 | a=0.0 | 6.915 | 7.27 | +0.36 |
| ans-t4000 | a=0.1 | 7.192 | 7.38 | +0.19 |
| ans-t4000 | a=0.2 | 7.900 | 8.08 | +0.18 |
| ans-t4000 | a=0.5 | 9.138 | 9.52 | +0.38 |

The ranking is identical in every pair. Use the engine numbers where they
exist; the offline numbers fill the rest and are conservative.

### 4.2 The four held-out queries

Engine (smoke logs), union 11.78-13.56%:

| query | union % | Sigma_k | a=0 (ans) | a=0.1 | a=0.2 | a=0.5 | a=1.0 (doc) |
|---|---:|---:|---:|---:|---:|---:|---:|
| doc-t0 | 13.09 | 21.85 | 21.008 | **6.138** | 12.633 | **4.750** | 7.609 |
| ans-t1500 | 12.06 | 8.46 | **4.402** | 4.707 | 5.113 | 5.451 | - |
| ans-t3000 | 11.98 | 27.13 | **5.031** | 5.499 | 5.476 | 23.527 | - |
| ans-t4000 | 12.98 | 16.12 | **6.915** | 7.192 | 7.900 | 9.138 | - |
| mean | | 18.39 | 9.339 | **5.884** | 8.225 | 10.717 | - |
| worst | | 27.13 | 21.008 | **7.192** | 13.25 | 23.527 | - |

`Sigma_k` is the pre-2026-11-30 engine default (key covariance), from
`docs/kv-sparse-engine.md` 9.3; it is the current behaviour if `--sel-gpu` is
enabled (with the flag off, the engine is dense: 0% output error and a 5.12
GB/token read). It was fitted on keys, so it has no query leak. The union column
is the a=0 union; per-arm unions differ by at most 1.8 points (the engine logs
give 11.78-13.56%).

### 4.3 The six held-out answer queries + the two extra checks (offline)

Offline, six-skip fit, union 11.6-13.4%:

| query | a=0 | a=0.1 | a=0.2 | a=0.5 | a=1.0 | best |
|---|---:|---:|---:|---:|---:|---|
| ans-t1000 | 8.15 | **7.61** | 7.81 | 8.75 | 14.73 | 0.1 |
| ans-t1500 | **4.51** | 4.85 | 5.32 | 5.72 | 12.58 | 0 |
| ans-t2000 | **5.75** | 6.44 | 6.81 | 8.37 | 17.89 | 0 |
| ans-t3000 | **5.76** | 6.21 | 6.25 | 24.59 | 26.77 | 0 |
| ans-t4000 | **7.27** | 7.38 | 8.08 | 9.52 | 18.45 | 0 |
| ans-t5000 | **4.18** | 4.25 | 4.28 | 5.41 | 10.35 | 0 |
| mean (six) | **5.93** | 6.12 | 6.42 | 10.39 | 16.80 | |
| worst (six) | 8.15 | **7.61** | 7.81 | 24.59 | 26.77 | |

The answer regime prefers `alpha=0` at 5/6 tokens and `alpha=0.1` at t1000. The
difference between 0 and 0.1 is 0.2-0.6 points; the difference to 0.5 is
uniformly worse and sometimes catastrophic.

### 4.4 The document regime: 16 held-out doc queries

Fit `Sigma_doc` on doc tokens 0..63; evaluate tokens 64,68,...,124 against the
c30 K/V. Union 11.4-13.6%.

| arm | mean % | worst % | worst query | oracle picks |
|---|---:|---:|---|---:|
| a=0 (ans) | 13.02 | 15.81 | doc-t80 | 0 |
| a=0.1 | 7.25 | 11.58 | doc-t116 | 5 |
| a=0.5 | **6.43** | **11.27** | doc-t112 | 11 |
| a=1.0 (doc) | 14.75 | 21.30 | doc-t112 | 0 |
| per-query oracle | **6.30** | 10.53 | doc-t112 | |

This is the strongest correction to the old story. The old 4.13% was **one**
doc query with the fit containing that query; on 16 held-out doc queries the
best fixed arm is **6.43% mean / 11.27% worst**, and the per-query oracle is
**6.30%**. Pure `Sigma_doc` is *worse* than the 0.5 mixture (14.75 vs 6.43):
the doc-only estimate over-rotates without the answer component. The doc
queries include a corpus mismatch (see caveats), but the 4.13% number is not a
held-out mean under any reading.

### 4.5 The position sweep: the phase test

Wide holdout (22 answer tokens excluded), 17 positions, offline:

| t | a=0 | a=0.1 | a=0.2 | a=0.5 | a=1.0 |
|---:|---:|---:|---:|---:|---:|
| 0 | **6.71** | 7.07 | 7.28 | 8.66 | 16.39 |
| 1 | 6.90 | **6.88** | 7.09 | 8.60 | 16.16 |
| 2 | **4.89** | 5.98 | 6.03 | 7.14 | 14.92 |
| 4 | 5.27 | **5.18** | 5.48 | 6.28 | 13.35 |
| 8 | **5.37** | 5.75 | 6.37 | 7.83 | 21.17 |
| 16 | **4.98** | 5.13 | 5.40 | 10.04 | 14.03 |
| 32 | **3.83** | 3.85 | 3.94 | 4.19 | 8.61 |
| 64 | **3.94** | 4.14 | 4.33 | 5.11 | 9.99 |
| 128 | **6.10** | 6.17 | 6.61 | 7.41 | 14.97 |
| 256 | **4.96** | 5.16 | 5.23 | 5.88 | 16.61 |
| 512 | **5.83** | 6.00 | 6.37 | 7.46 | 15.50 |
| 1000 | 7.78 | 8.15 | **7.70** | 8.02 | 14.73 |
| 1500 | **4.60** | 4.75 | 5.28 | 5.69 | 12.58 |
| 2000 | **5.82** | 6.56 | 6.82 | 8.52 | 17.89 |
| 3000 | **5.54** | 6.11 | 6.30 | 24.53 | 26.77 |
| 4000 | **7.33** | 7.83 | 9.63 | 9.22 | 18.45 |
| 5000 | **4.13** | 4.22 | 4.28 | 5.40 | 10.35 |
| mean | **5.53** | 5.82 | 6.13 | 8.24 | 15.44 |

`alpha=0` is the best arm at 14/17 positions and within 0.1 of the best at 17/17.
The two nominal wins of 0.1 are 0.02 (t1) and 0.09 (t4); the one nominal win of
0.2 is 0.08 (t1000). **There is no decode-step crossover.** `t0` is already
answer-like (6.71 at a=0 vs 8.66 at 0.5 vs 16.39 at 1.0). A phase split at a
step index `k>0` is not supported by this data; the only split the data supports
is the document-prefill vs question/answer/decode split.

The simplest all-steps variant, `alpha=0.1` everywhere, does **not** make the
phase split unnecessary: `ans-t0` is 7.07% and `doc-t0` is 6.14% in-engine
(6.42 offline), both above the 5% screen, and it costs 0.2-0.5 points on the
later answer positions relative to `alpha=0`.

### 4.6 The oracle and the alpha spread

Oracle = the alpha minimizing each query's error on the five-arm grid. The
headroom ceiling is the mean of those per-query minima.

| set | n | a=0 mean | a=0.1 mean | oracle mean | oracle worst | spread of argmin alpha |
|---|---:|---:|---:|---:|---:|---|
| four (engine, measured) | 4 | 9.339 | 5.884 | **5.274** | 6.915 | 0.5 x1, 0 x3 |
| four (offline) | 4 | 9.845 | 6.215 | **5.632** | 7.269 | 0.5 x1, 0 x3 |
| six answers (offline) | 6 | **5.930** | 6.120 | 5.844 | 7.610 | 0 x5, 0.1 x1 |
| 17 positions (offline) | 17 | **5.530** | 5.820 | 5.516 | 7.702 | 0 x14, 0.1 x2, 0.2 x1 |
| 16 doc (offline) | 16 | 13.020 | 7.250 | **6.297** | 10.525 | 0.5 x11, 0.1 x5 |

Two facts decide the question:

* **The oracle over the four is 5.27% in-engine, not 4.5%.** Even a selector
  that knows the dense answer cannot reach the gate with this arm family.
* **The argmin alpha is bimodal, not continuous:** 0 (or 0.1/0.2 within 0.1)
  for every answer query, 0.5 for 11/16 document queries and 0.1 for the other
  5. There is no per-query "in-between" that a feature could predict; the two
  modes are the two forward types.

### 4.7 The cheap per-query selector: query RMS

The task asked for a selector that picks alpha without the dense reference.
The simplest feature is the query RMS over all 24x128 values (3,072 floats, a
single sum of squares). The two populations are **exactly separated** on this
data:

| population | n | min RMS | max RMS |
|---|---:|---:|---:|
| document dump (128K, prefill, L5) | 128 | **1.651** | 1.911 |
| answer dump (500K c30, decode, L5) | 6,549 | 1.249 | **1.538** |

A threshold at **1.63** classifies 128/128 doc queries and 0/6,549 answer
queries **at L5**. The other seven visit slots (L11/L17/L23) have answer RMS up
to 1.824, so the threshold is layer-specific; the causal rule is the forward
type, not the number. The rule:

```
rms(q) > 1.63  ->  doc arm (alpha=0.5)
else           ->  answer arm (alpha=0.0)
```

On the four held-out queries this is exactly the per-query oracle:

| rule | doc-t0 | t1500 | t3000 | t4000 | mean | worst | max dist to oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| phase/RMS (offline) | 5.00 | 4.51 | 5.76 | 7.27 | 5.63 | 7.27 | 0.00 |
| phase/RMS (engine, where measured) | 4.75 | 4.40 | 5.03 | 6.92 | **5.27** | **6.92** | 0.00 |
| global 0.1 (offline) | 6.42 | 4.85 | 6.21 | 7.38 | 6.21 | 7.38 | 1.42 |
| global 0.1 (engine) | 6.14 | 4.71 | 5.50 | 7.19 | 5.88 | 7.19 | 1.39 |
| global 0 (offline) | 21.84 | 4.51 | 5.76 | 7.27 | 9.84 | 21.84 | 16.84 |

The RMS rule passes the "within 0.5 of oracle on all four" criterion (it *is*
the oracle on this grid) but **fails the mean <=4.5 gate by 0.77 in-engine
(1.13 offline)** and the worst <=6 gate by 0.92 (1.27 offline). On the wider
sets: doc 16 mean 6.43 / worst 11.27; answer six mean 5.93 / worst 8.15. The
selector is not the bottleneck.

Candidates (b) score entropy/maxp on a 1/16 sample and (c) reconstruction
residual were not needed: (a) separates the populations with zero errors and is
strictly cheaper. The recorded per-query `mass_captured` in the JSON is the
diagnostic that explains why a wrong arm is expensive (4.9), not a selector
feature the deployable path can compute without the dense reference.

### 4.8 Is `ans-t3000` a data/fit artifact?

It is **not a third regime**, and its 23.5% at alpha=0.5 is **not** a doc-like
query:

* It is in the six-token skip set, slot 0, no NaNs, `rms=1.420` (81st
  percentile of 6,549; min 1.249, max 1.538), `max|q|=16.2`. It is an ordinary
  answer query by every cheap statistic.
* Its prior 4.87% was fit-inflated: with t3000 excluded, the pure answer arm is
  **5.031%** in-engine (5.76 offline). The leak is +0.16 points, small.
* At alpha=0.5 the error is 23.5%, but at 0.1 and 0.2 it is 5.50% and 5.48%.
  The curve in alpha is strongly non-monotone (5.03 -> 5.50 -> 5.48 -> 23.53 ->
  7.61 for 0/0.1/0.2/0.5/1.0). A regime effect would be monotone.
* The mechanism is visible in the captured exact mass: 0.751 at a=0, 0.741 at
  a=0.2, **0.687** at a=0.5, 0.515 at a=1.0. The 0.5 arm loses ~6 points of
  mass; the dense output is a near-cancellation, so that mass loss costs 19
  points of relative error. It is a composition instability, not a query
  outlier.
* The co-tenant's "384-row doc covariance is noisy" hypothesis is **not**
  supported as the primary cause: a half-split of the 128 doc queries (64 vs
  64, 192 rows/head each) gives trace-normalised HS **0.789-0.989** (mean 0.91)
  between the two halves. The doc estimate is stable. The answer half-split is
  0.998-1.000. The failure is the equal-weight mixture of two near-orthogonal
  operators (cross-regime HS **0.024-0.161**, matching the docs' 0.03-0.16),
  not variance in either estimate.

So: keep t3000 in the answer set, drop alpha=0.5 as a **global** candidate (it
remains the best document-phase arm). Do not add a third regime.

---

## 5. Verdict against the gate

| gate | required | best measured | verdict |
|---|---|---|---|
| one mixed Sigma, held-out mean | <=4.5% | 5.884% (engine, a=0.1) | **fail** |
| worst query | reported | 7.192% (ans-t4000) | - |
| per-query oracle mean | (headroom) | 5.274% (engine) | **fail** |
| worst at oracle | <=6% | 6.915% (ans-t4000) | **fail** |
| doc regime mean, 16 held-out | <=4.5% | 6.43% (a=0.5) | **fail** |
| doc regime worst, 16 held-out | <=6% | 11.27% (a=0.5) | **fail** |
| KV path at 11.34% union | <=4.0% | >=5.27% at ~12.2% (projected) | **fail** |
| KV path at <=8% union | <=4.4% | not measured; a smaller union is a subset of the same ranking and cannot recover missing top-mass | **projected fail** |
| decision-margin loss | <=2% | engine margin ratios 1.45-4.45 (all >1) | no loss observed (different instrument) |

The 11.34% row is **projected**, not measured: all arms here run at 11.4-13.6%
union, i.e. slightly *more* keys than the gate, which favours the arms. Removing
keys cannot lower the selection error. The 4.0% gate is 1.3 points below the
best oracle mean at a higher union, so this family does not reach it.

The decision-margin ratios are from the smoke logs (a=0 / a=0.1): doc-t0 1.4525
/ 1.4778, ans-t1500 4.4142 / 4.4474, ans-t3000 1.6478 / 1.6976, ans-t4000
2.7381 / 2.9270. The sparse margin is larger than dense in every arm; no margin
loss is observed. That instrument does not rescue the output-error gate.

**The pre-registered alpha rule.** Before looking at the four, the rule was:
choose the alpha minimizing `max(mean doc-validation 64..92, mean answer-
validation {t1000,t2000,t5000})`, ties to the smaller alpha. Validation values
(offline): a=0 max(13.41, 6.02)=13.41; a=0.1 max(6.38, 6.10)=**6.38**;
a=0.5 max(5.91, 7.51)=7.51; a=1.0 max(12.71, 14.33)=14.33. The rule picks
**alpha=0.1**. Held-out result: the four mean 6.215 / worst 7.38; the doc test
96..124 mean 8.12 / worst 11.58. It fails the 4.5/6 gate. This is the honest
pre-registered answer, and it agrees with the post-hoc best global arm (0.1).

---

## 6. The engine change the phase split would need (not shipped)

The data support a **forward-type split**, not a step-index split:

* document prefill -> doc-bearing arm (`alpha=0.5` measured best, 6.43 / 11.27);
* question + decode -> answer arm (`alpha=0`, 5.93 / 8.15 on six held-out).

The exact engine change, if it were justified, is:

1. **One extra fit per global layer** (`wq`, `wkey`, `cent`, `mu` + the 32 MB
   code buffer) for the doc arm, selected by the forward/visit type. No new
   kernel: `pq_lut`, `pq_thresh`, `pq_scan`, `attn_sel` and `tail_sel` already
   take these buffers; bind the doc-phase buffers for the document prefill.
2. The doc dump is **L5-only**. L11/L17/L23 have no doc rows, so a second fit
   per global layer requires a doc-phase reference pass at those layers (one
   QDMP dump, checkpoint-build cost), or the doc arm falls back to the answer
   arm for those layers.
3. Selection by `q` RMS (`>1.63`) is a 3,072-float sum of squares on the host;
   it needs no new kernel and no reference pass, but it still needs the second
   fit per layer.
4. Memory: +128 MB of code buffers (4 layers x 32 MB) + 8.4 MB of fits.

**It should not be wired yet.** The gate for the change is mean <=4.5% and worst
<=6% on the held-out four (or on the 16 doc + 6 answer sets), then the 3-seed QA.
The measured numbers are 5.27 / 6.92 even with a per-query oracle; the phase
split cannot pass by construction. The binding term is the answer arm's ~5.5%
floor, not the metric composition.

### 6.1 Exact next GPU command (confirmation only; do not run the 3-seed QA)

The co-tenant currently holds the card; this is the command shape for the
single-arm confirmation. It is expected to reproduce the smoke numbers and
fail the gate, so it is a calibration run, not a ship run.

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin serve-500k --target-dir target-sel

# answer arm: Sigma_q, six held-out tokens excluded from the fit
$env:INKLING_SEL_QDUMP='..\results\raw\sel-fit\qdump-500k-c30.bin'
$env:INKLING_SEL_QDUMP_SKIP='1000,1500,2000,3000,4000,5000'
$env:SEL_DUMP='..\results\raw\sel-fit\mix-q\ans-t4000'
$env:SEL_TOK='0'
$env:SEL_DIAG='1'
.\target-sel\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c30 --ctx 499995 --no-wht `
  --questions ..\fixtures\qa-gt16k-serve.tsv --bench-sel --sel-frac 0.055 `
  --sel-lambda 1.4 --sel-fit-cache ..\results\raw\sel-fit\mix2\engine-ans --sel-refit
# repeat with SEL_DUMP = mix-q\doc-t0, mix-q\ans-t1500, mix-q\ans-t3000

# doc arm: the 0.5 mixture, doc token 0 held out
$env:INKLING_SEL_QDUMP_DOC='..\results\raw\sel-fit\qdump-128k-l5.bin'
$env:INKLING_SEL_QDUMP_DOC_SKIP='0'
$env:INKLING_SEL_ALPHA='0.5'
$env:SEL_DUMP='..\results\raw\sel-fit\mix-q\doc-t0'
.\target-sel\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c30 --ctx 499995 --no-wht `
  --questions ..\fixtures\qa-gt16k-serve.tsv --bench-sel --sel-frac 0.055 `
  --sel-lambda 1.4 --sel-fit-cache ..\results\raw\sel-fit\mix2\engine-doc --sel-refit
```

Gate: mean out err <=4.5% and worst <=6% over `{doc-t0, ans-t1500, ans-t3000,
ans-t4000}`, then the 3-seed QA protocol. Predicted from the smoke logs:
answer arm 4.40/5.03/6.92 (mean 5.45, worst 6.92); doc arm 4.75; phase-oracle
mean 5.27, worst 6.92. The gate fails by 0.77 mean and 0.92 worst. Do not spend
the 3-seed QA on this arm family.

---

## 7. Proposed text for `docs/kv-sparse-engine.md` (do not edit it in place)

> ### 9.8 The mixture: the 4.13/4.87 rows were fit-on-query, and the ceiling is 5.27%
>
> The 9.3 rows are not held out: `doc-t0` is inside `Sigma_q(D)`'s 128-token fit
> and each answer token is inside `Sigma_q(A)`'s 6,549-token fit. On the six-token
> holdout the matched arms are **7.61%** (`doc-t0`, pure doc) and **5.03%**
> (`ans-t3000`, pure answer); the answer rows barely move, the document row does.
>
> A global `Sigma_mix = alpha*Sigma_doc + (1-alpha)*Sigma_ans`, rebuilt from the
> dumps with the engine's own fit (centroids reproduce to 3.3e-6), swept over
> `alpha in {0,0.1,0.2,0.5,1.0}` on 6,549 answer and 128 document queries
> (`scripts/fit-sigma-mix.py`, `results/raw/sel-fit/mix2/*.json`): at
> `--sel-frac 0.055` the best global arm is **alpha=0.1, mean 5.88%, worst 7.19%
> (ans-t4000)**. The per-query oracle over the five arms is **5.27% mean / 6.92%
> worst** — still above 4.5/6. The answer regime prefers `alpha=0` at 5/6 held-out
> tokens; the document regime prefers `alpha=0.5` (16 held-out doc queries:
> **6.43% mean / 11.27% worst**; pure doc 14.75, alpha=0 13.02). Even the doc
> per-query oracle is 6.30%.
>
> The position sweep `t=0..5000` shows **no decode-step crossover**: `alpha=0` is
> best or within 0.1 at all 17 positions, `t0` included. The split is
> prefill/document vs decode, not a step index `k`. At L5, query RMS separates
> the two dumps exactly (doc 1.651-1.911, answer 1.249-1.538; threshold 1.63,
> 128/128 and 0/6,549); the other visit slots overlap, so the causal selector is
> the forward type, not the threshold. Either way it only reaches the oracle,
> which is 5.27/6.92.
>
> `ans-t3000` is not a third regime: it is answer-like (RMS 81st percentile, no
> NaN, slot 0), it prefers alpha 0/0.1/0.2 (5.03/5.50/5.48), and its 23.5% at
> alpha=0.5 is a non-monotone composition effect (captured exact mass drops
> 0.751 -> 0.687 with the output near-cancelling). The doc covariance is stable
> under a half-split (HS 0.789-0.989), so this is not 384-row noise.
>
> **The mixture does not close the gate.** The binding error is the selector's
> own ~5.5% floor at ~12% union: attack the codec and the union
> (`INKLING_SEL_FIT_KEYS` 3072 -> 12288, the 8% union arm, the RefineKV tail),
> not the metric composition. The existing single `Sigma_q(A)` is the correct
> arm for the decode selector; the document arm is only needed if the selector
> is enabled during the document prefill, and it fails its own gate (6.43/11.27).

---

## 8. Reproduction

```powershell
# CPU only. Use a numpy/BLAS interpreter (the machina venv has numpy 2.5.4).
$py = 'C:\Users\kiash\machina\.venv\Scripts\python.exe'

# 1. Sigma-only spectrum / HS overlap / split-half stability
& $py ..\scripts\fit-sigma-mix.py curve `
  --out ..\results\raw\sel-fit\mix2\curve.json
& $py ..\scripts\fit-sigma-mix.py stability `
  --out ..\results\raw\sel-fit\mix2\stability.json

# 2. the four + three extra held-out queries, five arms (about 7 min)
& $py ..\scripts\fit-sigma-mix.py eval --queries four,extra `
  --alphas 0,0.1,0.2,0.5,1.0 --holdout six `
  --out ..\results\raw\sel-fit\mix2\cpu-six.json

# 3. the position sweep (about 10 min; wide holdout)
& $py ..\scripts\fit-sigma-mix.py positions --alphas 0,0.1,0.2,0.5,1.0 `
  --out ..\results\raw\sel-fit\mix2\cpu-pos.json

# 4. the 16 held-out document queries (about 7 min; doc fit on 0..63)
& $py ..\scripts\fit-sigma-mix.py eval --queries docsplit --docfit split `
  --alphas 0,0.1,0.5,1.0 --out ..\results\raw\sel-fit\mix2\cpu-doc.json

# 5. the summary table (means, worst, per-query oracle)
& $py ..\scripts\fit-sigma-mix.py summary
```

The engine smoke numbers are in `results/raw/sel-fit/mixture/smoke-*.log`; the
cached engine fits are in `results/raw/sel-fit/mixture/cache-a*`. The cache
directory names `cache-a001`/`cache-a002` are run labels, not alphas: their
logs state `alpha 0.1000` / `alpha 0.2000` and their fit suffixes are
`mix1000` / `mix2000`. The log's alpha line is authoritative.

---

## 9. Caveats, stated plainly

* **Offline absolute error is +0.10..+1.06 points above the engine** (mean
  +0.44) on the 17 pairs that can be compared; the ranking is identical. The
  offset is one-signed and comes from the bias-table reconstruction and f32
  code ties. Engine numbers are quoted where they exist; offline numbers are
  conservative.
* **The doc queries are a different document and a prefill pass**, scored
  against the c30 K/V. The 6.43% doc mean includes that corpus mismatch and is
  not an in-distribution doc-regime error. It is the same protocol as the
  engine's 4.13% audit, so it is comparable to the old number, but it is not a
  clean doc-only measurement.
* **The union is 11.4-13.6%, not the gate's 11.34% or 8%.** The arms run at a
  slightly larger union than the gate, which favours them. The 11.34% and 8%
  rows in section 5 are projected, not measured.
* **The RMS selector is one document deep.** 128 doc queries from one document
  versus 6,549 answer queries from another; the separation is exact here, but a
  second doc reference pass is needed before treating 1.63 as a universal
  threshold. The phase flag (document prefill vs decode) is the causal version
  of the same rule and does not need the threshold.
* **No GPU run was made in this task.** The engine numbers are the co-tenant's
  read-only smoke logs; the offline numbers are CPU-only and reproducible with
  the commands above.
