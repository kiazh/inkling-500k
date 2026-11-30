# CISA CPU pre-screen on the real 128K dump: no-go at the 4% gate

Status: CPU-only, 2026-11-30. **No GPU binary was launched.** The card is held by a
co-tenant sweep; this run used numpy/BLAS only.

Analyzer: `scripts/cisa-prescreen.py`.
Raw: `results/raw/cisa-prescreen/cisa-prescreen.csv`,
`results/raw/cisa-prescreen/cisa-prescreen.json`.
Dump: `results/raw/sparse-128k-final/dump` (q4_0, layer `il=5`, 128 queries, 24 query
heads = 8 KV heads x 3, 129,025-129,152 valid keys each). Scale `kq_scale=0.0883883461`.

**No missing dump.** The 128K dump contains q, q4 K/V, the bias table, the index buckets,
and the validity mask, so the dense reference and all selectors are computable on CPU. No
GPU score dump was needed; the only GPU artifact is the engine A/B, which was not run.

This is the gate from `docs/lit-kv-2026.md` section 4.1 and the same evaluator as
`docs/read-selector.md` / `docs/refinekv-port.md`. The dense reference is **exact
softmax over the q4_0 K/V with the dump's own bias table**, not the method under test.
All arms use the same one-global-tail term for the unselected mass:

```
U        = selected keys (+ last 1,028 keys)
out      = [ sum_{j in U} w_j v_j + e_tail (sum_v - sum_{j in U} v_j) ]
           / [ sum_{j in U} w_j + e_tail * r ]
e_tail   = lambda * exp(scale * q . mean_{j not in U} k_j + mean_bias - m)
lambda   = 1.4
```

so the comparison is selection quality, not tail handling. `p_tail` is the true
unselected attention mass fraction; `margin` is top1-top2 attention probability divided
by the dense top1-top2 margin (1.0 = same decision margin; loss = 1 - ratio).

## Verdict

**No-go for CISA at 12.5% union.** Mean output error is **12.37%** (gate 4.0), worst
**37.73%** (gate 6.0), p90 18.42%. The margin gate passes (loss 0.81% <= 2%), but the
error gate fails by 3x.

The more important result is that **the one-chunk-set-per-KV-group representation is the
limit, not just the index query.** Selecting the top chunks by the *true* group attention
mass (`oracle_chunk`) still gives **7.69% mean / 13.65% worst** at 12.5% union. CISA's
calibrated index query is **12.37%**, i.e. 4.7 points worse than the mass-oracle chunks.
To pass 4.0%, a chunk selector would have to beat mass ranking by 3.7 points; nothing in
this family does. This matches the earlier 128K result in `docs/read-selector.md` section
7: block means do not rank keys at 128K (candidate recall 0.31-0.39 at 20-25% block
budget, 14.6-17.8% output error).

At 6.25% union CISA is **17.30% mean / 39.28% worst**, also no-go.

The pq88w CPU reimplementation is the closest arm: **5.51% mean / 14.89% worst** at 12.5%
(cos 0.99835, margin loss 0.40%). It still does not meet the 4.0/6.0 gate, but it is 2.2x
better than CISA. The exact-mass chunk oracle is 7.69%; the exact top-k score oracle is
7.77%. **CISA is dominated by the per-key pq88w selector on this dump.**

## Table

64 held-out odd queries, 24 heads each = 1,536 head-query pairs. Mean is per-query pooled
relative output error over 128 dims and 24 heads, then averaged over queries; worst is the
maximum query. All queries have n = 129,025-129,152, so the prefix is effectively 128K for
every sample. This is enough: the CISA mean is 8.4 points above the gate, >10 standard
errors at the observed per-query spread; the worst is 6.3x the gate.

### 12.5% union (8x)

| Arm | Union | Mean err | Worst | p50 | p90 | cos | Margin ratio | Margin loss | p_tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CISA, calibrated index query** | 12.49% | **12.368%** | **37.726%** | 10.735% | 18.423% | 0.991145 | 0.991879 | 0.81% | 0.4436 |
| Squeezed, k-means centroids | 12.50% | 10.746% | 31.305% | 9.344% | 14.454% | 0.993335 | 0.982323 | 1.77% | 0.3178 |
| pq88w, Sigma_q 8-bit PQ | 12.50% | **5.507%** | 14.892% | 5.079% | 6.956% | 0.998345 | 0.996041 | 0.40% | 0.2326 |
| oracle chunk, true mass | 12.49% | 7.691% | 13.647% | 7.415% | 9.410% | 0.997142 | 1.000606 | -0.06% | 0.3155 |
| exact top-k score oracle | 12.50% | 7.769% | 18.739% | 6.980% | 10.168% | 0.996707 | 0.997618 | 0.24% | 0.2459 |

### 6.25% union (16x)

| Arm | Union | Mean err | Worst | p50 | p90 | cos | Margin ratio | Margin loss | p_tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CISA, calibrated index query** | 6.24% | **17.300%** | **39.275%** | 15.107% | 26.435% | 0.983304 | 0.983473 | 1.65% | 0.5572 |
| Squeezed, k-means centroids | 6.25% | 13.806% | 34.838% | 12.608% | 17.495% | 0.989702 | 0.981427 | 1.86% | 0.4168 |
| pq88w, Sigma_q 8-bit PQ | 6.25% | **8.673%** | 21.461% | 7.968% | 10.810% | 0.995980 | 0.992983 | 0.70% | 0.3425 |
| oracle chunk, true mass | 6.24% | 11.118% | 17.668% | 10.698% | 13.700% | 0.994099 | 1.001463 | -0.15% | 0.4164 |
| exact top-k score oracle | 6.25% | 10.250% | 21.521% | 9.347% | 13.889% | 0.994465 | 0.996346 | 0.37% | 0.3297 |

## What was run

1. **CISA.** 16-token chunk means per KV head; one index query per KV group; candidates =
   the three query heads plus their average (CISA's H+1). The candidate is chosen per KV
   head on the 64 even queries by the KL of the chunk softmax to the group-average dense
   attention over eligible chunks (CISA Eq. 6-7). At eval, top-k chunks by
   `scale * q_index . mean_k_chunk + mean_bias_chunk`; recent 1,028 keys always exact;
   `k = floor((target*n - 1028)/16)` so the total union is the stated 12.5/6.25%.
2. **Squeezed control.** k-means with 2,048 centroids per KV head (sampled 8,192 keys,
   6 Lloyd iterations, assign all keys), then key-level centroid scoring:
   `max over the 3 query heads of scale * q_h . centroid[cluster(key)]`. This is a
   **stronger control** than whole-cluster selection: it can pick individual keys inside a
   cluster, and it is matched to the exact same union. It is not the paper's whole-cluster
   read, and it still loses to pq88w.
3. **pq88w baseline.** Sigma_q-whitened 8-bit PQ (8 splits x 16 dims x 256 centroids,
   8 B/key), per-head top-k + exact-union fill. Because a 64-query Sigma fit collapsed
   (8.10% at 12.5% in a 1-head smoke), this baseline is fit on **all 128 dump queries**;
   the engine's normal fit is thousands of queries, so all-128 is the closer analogue.
   This asymmetry favors the baseline, which makes the CISA no-go conservative.
4. **Diagnostics.** `oracle_chunk` selects chunks by the true group attention mass;
   `exact_topk` selects keys by the max true score. Both use the same tail and union.

All arms use the same exact-tail term and the same dense reference. No method was used to
approximate its own reference.

## Why CISA fails here

- **The chunk mean is a weak ranker at 128K.** The attention mass is spread over the whole
  129K prefix; a 16-token mean K is dominated by the common key direction. The group-level
  mass-oracle chunk result (7.69% at 12.5%) is the ceiling for this one-chunk-set-per-group
  design, and it is still 3.7 points above the gate. CISA's index query (12.37%) is worse
  than that ceiling, so both the representation and the calibration contribute.
- **One index query per KV group cannot represent three query heads at this scale.** The
  KL calibration values are large and the chosen candidate varies by head:
  `kv0 2, kv1 0, kv2 3, kv3 3, kv4 3, kv5 2, kv6 3, kv7 2` (candidate index; 3 = average).
  The group-average attention is not close to any single head's chunk distribution.
- **The published CISA result is a different metric and a different byte regime.**
  CISA's 512K RULER is 81.33 vs 82.78 (-1.45) at k=4096, with NVFP4 weights and a
  128-page (2K-token) recent window. A 1.45-point RULER change is compatible with a 12%
  all-head output error on our metric; RULER is retrieval-oriented, our error is pooled
  over all 24 heads. The 1,028-key recent window specified here is half of CISA's 2K.
- **The tail does not rescue it.** The one-global-tail term is included in every arm;
  CISA still hides 44.4% of the attention mass at 12.5% union (`p_tail` 0.444), vs 23.3%
  for pq88w. The selector is dropping too much of the decision mass, not just failing a
  reconstruction metric.

## Gate result

| Gate | Target | CISA 12.5% | Verdict |
|---|---:|---:|---|
| Mean output error | <= 4.0% | 12.368% | **fail** |
| Worst query | <= 6.0% | 37.726% | **fail** |
| Margin loss | <= 2% | 0.81% | pass |
| Union | 12.5% | 12.49% | pass |

**No-go.** Do not spend the GPU slot on CISA in this form. The CPU pre-screen is decisive:
CISA is 3x over the mean gate and 6x over the worst-query gate, and even the mass-oracle
chunk selector is 1.9x over the mean gate.

## If it had passed: the exact engine change (not recommended)

This section is conditional and is recorded so the port is not re-derived if a future
variant (2K recent, per-head chunks, or a learned index query) changes the result.

- **Chunk index buffer.** Per global layer and KV head, store one 16-token mean K
  (f16 or q4, 128 dims) plus a mean bias scalar and a count. At 500K there are 31,250
  chunks; 8 KV heads; 8 global layers. At f16 this is **512 MB** for the whole model
  (64 MB/layer), which is 10% of the 5.12 GB KV and does not fit comfortably beside the
  full bank on the 10 GB card. At q4/5-bit it is ~160-200 MB. This residency cost alone
  is a reason the 128K pre-screen is not a free win.
- **Index query.** One 128-d vector per KV group per layer, selected from the H+1
  candidates during calibration; store 8 groups x 8 layers x 128 f16 = 16 KB.
- **Threshold rule.** `k = floor((target_union * n - 1,028) / 16)`; select top-k chunks by
  `scale * q_index . chunk_mean_k + chunk_mean_bias`; read all 16 keys of each selected
  chunk exactly; always read the last 1,028 keys; no per-key selector scan. Add the
  one-global-tail term (lambda 1.4) if the tail is kept.
- **CPU fit artifact.** `results/raw/cisa-prescreen/cisa-index.bin`: per layer/group,
  the chosen candidate id and the 128-d index query; plus chunk means and counts. The
  pre-screen script already computes the candidate choice; a writer would serialize it.
- **Why not implement it now.** The oracle chunk ceiling (7.69% at 12.5%) is above the
  4.0% gate. A port would spend 512 MB and a GPU slot to reproduce a selector that is
  dominated by the existing pq88w path.

## Proposed GPU A/B command (do not run)

The current `serve-500k` has no `--sel-cisa` path. If a future variant passes the CPU gate,
the command would be:

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
# NOT RUN: --sel-cisa does not exist in the current binary.
.\target-sel\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c30 --ctx 499995 --no-wht `
  --questions ..\fixtures\qa-gt16k-serve.tsv --bench-sel `
  --sel-cisa --sel-frac 0.125 --sel-recent 1028 --sel-lambda 1.4
```

A/B rule if it is ever run: same binary, same bank, same seed, cold, 64 tokens; gate
attention <=28 ms, token <=51 ms, QA >=9/10 at 3 seeds, margin loss <=2%. The CPU gate
must pass first. It did not.

## Reproduce

```powershell
C:\Users\kiash\AppData\Local\Programs\Python\Python312\python.exe `
  scripts\cisa-prescreen.py --heads 8 --eval-every 2 `
  --out results\raw\cisa-prescreen
```

The script is deterministic: fixed even/odd split, deterministic pq init (the engine's
`(c*7919+13) % n`), deterministic k-means init from a linspace sample. Runtime was
~6.5 min on the CPU for 8 heads and 64 eval queries.

## What this changes in the ranking

- CISA drops from #1 to **not recommended** at the 12.5% gate. The closest working path
  remains **pq88w at 12.5%: 5.51% mean / 14.89% worst**, which still misses 4.0/6.0 but is
  2.2x better than CISA. The next honest move is a like-for-like CPU pq88w run at **11.35%**
  (the engine's row) to reconcile 5.51% at 12.5% with the engine's 4.412% at 11.35%, before
  asking any selector to pass 4.0 at 12.5%.
- RazorAttention is now the first GPU candidate in the `docs/lit-kv-2026.md` ranking,
  because CISA's only advantage — a published 512K same-family result — did not survive
  our output-error metric.
- The 16-token chunk family should be treated as a **4x fallback** at best, not an 8x
  method, until a chunk ranker beats the mass-oracle 7.69% at 12.5%.
