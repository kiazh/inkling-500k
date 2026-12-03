# OSCAR / WUSH attention-aware rotation vs 2-bit KV — measured on the layer-5 dump

Status: 2026-12-03. CPU only, numpy, no GPU, no Rust build, no engine change.
Instrument: `results/raw/kv16-16k/dump` (layer 5, 96 query tokens, 16384 keys, 8 KV
heads, 24 query heads, 128 dims, K/V f16, `nmax=16160`, `kq_scale=0.0883883461`).
Script: `scripts/oscar_probe.py`. Raw log: `results/raw/oscar/run.log`.
Per-row table: `results/raw/oscar/oscar.csv`. Nothing committed.

**This supersedes commit `ea1a003`.** That commit captured an intermediate run made before two
bugs were fixed (see §2), so its numbers for every per-channel row are stale — e.g. K
coord+OSCAR 16.83 % → **21.77 %**, joint best 17.00 % @104 B → **11.62 %** @104 B. The
qualitative verdict (OSCAR worse than plain, WHT the best basis, 2-bit closed) is unchanged
and, if anything, stronger. `docs/autonomous-log.md`'s overnight entry and the commit message
of `ea1a003` need correcting against this file.

**Label convention.** Every error / cos / p90 / p99 / worst / byte number below is
**measured** on that dump. Everything about 500K size, milliseconds or tok/s is
**projected** and marked as such. QA is **not measured** (needs the GPU and the engine).

---

## 1. Verdict

**No. The OSCAR rotation does not make 2-bit KV viable here, and at equal bits it is
worse than the data-oblivious WHT.**

At the engine's own 2-bit layout (`blk32` RTN, 80 B/key/head), joint K+V error:

| row | cache | err mean | cos | B/key/head | vs (a) |
|---|---|---:|---:|---:|---|
| (a) | q4 K blk32 + V blk32 (engine) | **8.139 %** | 0.996622 | 144.00 | — |
| (b) | 2-bit blk32, no rotation | 35.065 % | 0.937909 | 80.00 | 4.31× |
| (c) | 2-bit blk32 + WHT | 26.789 % | 0.960950 | 80.00 | 3.29× |
| (d) | 2-bit blk32 + **OSCAR** | 33.287 % | 0.934168 | 80.00 | 4.09× |

With the stronger per-channel quantiser (fitted 4-level clip, 64.13 B), the ordering does
not change and OSCAR's relative penalty gets *bigger*:

| row | cache | err mean | cos | p90 | p99 | worst | B/key/head |
|---|---|---:|---:|---:|---:|---:|---:|
| (b′) | 2-bit per-channel clip, no rotation | 18.225 % | 0.977668 | 32.9 | 55.0 | 101.0 | 64.13 |
| (c′) | 2-bit per-channel clip + WHT | **17.473 %** | 0.978600 | 32.0 | 57.1 | 100.4 | 64.13 |
| (d′) | 2-bit per-channel clip + OSCAR (K), V-PCA (V) | 25.365 % | 0.950009 | 51.6 | 95.2 | 117.8 | 64.13 |
| (d″) | 2-bit per-channel clip + OSCAR both sides | 25.286 % | 0.949819 | 51.6 | 96.3 | 117.6 | 64.13 |

- OSCAR vs WHT at identical bytes and identical quantiser: **+24.3 % relative** (d vs c),
  and **+45.2 % relative** at the better quantiser (d′ vs c′).
- OSCAR vs *no rotation* at the better quantiser: **+39.2 % relative** (d′ vs b′): the
  attention-aware rotation is worse than not rotating at all.
- Every 2-bit variant is 2.1–4.3× the q4 error, and **every measured 2-bit or mixed row
  below 144 B is worse than (a)**; the best is 11.622 % at 104 B (§6).

Per side (V exact / K exact), same story:

| side | q4 blk32 72 B | 2-bit blk32 40 B | 2-bit best basis 32.06 B | 2-bit OSCAR R 32.06 B |
|---|---:|---:|---:|---:|
| K | 4.338 % | 16.959 % | **11.736 %** (no rotation) | 21.770 % |
| V | 6.153 % | 29.132 % | **10.826 %** (WHT); V-PCA 11.203 % | n/a — V has no q (see §4.4) |

The best 2-bit K basis is *no rotation*; the best 2-bit V basis is WHT. Neither is OSCAR.
OSCAR on K is 1.85× worse than no rotation at the same bytes.

**Therefore: no engine change is proposed.** The rotation recipe is nevertheless fully
specified in §3 so the negative result is reproducible and auditable.

---

## 2. Harness validation (measured, exact)

`scripts/oscar_probe.py` re-implements `Dump::load`, `eval_rows`/`stats`, `quantize`,
`had_signs`/`rotate` from `rust-engine/src/bin/attn-ports.rs`. It reproduced the six
published rows from `results/raw/attn-ports/{ports-k,ports-v,ports-j}.csv` cell for cell:

| row | Rust CSV | this probe |
|---|---|---|
| K blk32 q4 (V exact) | 0.04338, cos 0.9982568, p90 9.31005, worst (62,11) | 4.338 %, 0.998257, 9.310, (62,11) |
| K blk32 q2 (V exact) | 0.16960, cos 0.9781280, worst (71,11) | 16.959 %, 0.978128, (71,11) |
| V blk32 q4 (K exact) | 0.06153, cos 0.9983989 | 6.153 %, 0.998399 |
| V blk32 q2 (K exact) | 0.29132, cos 0.9629858 | 29.132 %, 0.962986 |
| joint q4 blk32/blk32 | 0.08139, cos 0.9966217, p90 13.29083, p99 21.37417, worst 42.99013 (62,11) | 8.139 %, 0.996622, 13.29088, 21.37413, 42.99001, (62,11) |
| joint q2 blk32/blk32 | 0.35065, cos 0.9379092 | 35.065 %, 0.937909 |

The match includes the p90/p99 percentiles and the identity of the worst (token, head)
pair, so the mask / bias / index / row-layout handling is validated, not just the metric.
Dump facts the loader verified instead of assuming: mask is a contiguous prefix for all
96 rows (otherwise the Rust reader silently drops mid-row keys), `idx ∈ [0,1024]`,
`valid ∈ [16065,16160]`, `nmax = 16160`.

Two bugs found and fixed during the build, recorded because they change conclusions:

1. **Un-rotation applied twice** on the rotated rows (the storage-basis reconstruction was
   already un-rotated and `Vout` un-rotated it again). Invalid rows discarded and re-run.
2. **`q_coord` used `min(|x−μ|, level)`**, which made the reconstruction exact in two bands
   — not representable with four codes, so those rows were invalid. The tell was the full
   Lloyd–Max ceiling scoring *worse* than a 2-parameter grid, which is impossible. After the
   fix every per-channel row moved (K 12.426 % → 11.736 %, V 13.057 % → 12.506 %, joint
   20.426 % → 18.225 %). All numbers here are post-fix.

Sanity gates in the log: rotation round-trip `max|RᵀRk − k| = 2.6e-14`; the
"store R·k, fold R into q" path vs the un-rotated path: `cos = 1.000000000000`,
`max|Δ| = 3.0e-14`. So the recipe's arithmetic is exact and the measured errors are the
quantiser, not the transform.

---

## 3. The recipe that was tested (exact)

Per KV head `h` (each head owns 3 query heads):

```
S_q  = (1/288) Σ_{t, j3} q qᵀ                  # 96 tokens x 3 query heads, uncentred
S_k  = (1/n)   Σ_j (k_j - μ_k)(k_j - μ_k)ᵀ     # keys; centred (see §4.3 for the ablation)
A    = S_q^{1/2} S_k S_q^{1/2}                 # symmetric PSD, eigh
R    = Uᵀ,  A = U Λ Uᵀ
store:  k̃ = q2(R k),  ṽ = q2(R v)
read :  s_j = kq_scale · (R q)ᵀ (R k_j) + bias_j        # identical scores
        out = Rᵀ ( Σ_j w_j R v_j )                       # R orthogonal
```

Quantiser (the "fitted thresholds" of the brief): per coordinate `d`, centre `μ_d`, RMS
`r_d`, four levels `{−b,−a,+a,+b}·r_d` with the decision boundary at `(a+b)/2·r_d`; `(a,b)`
chosen per coordinate by least squares over an 8×8 grid on a stride-8 subsample of the same
dump (2020 keys). Table cost 8 B/coord = 0.063 B/key/head. The fit lands on
`a ≈ 0.45`, `b ≈ 1.52` (the Gaussian Lloyd–Max ratios), and a full per-coordinate Lloyd–Max
codebook is only 3 % (K) / 6 % (V) better in SSE, i.e. this 2-parameter family already sits
on the 2-bit scalar ceiling:

|  | per-channel grid | Lloyd–Max 4-level | q2 LUT attention err |
|---|---:|---:|---:|
| K (fit-set SSE, mean/coord) | 610.1 | 592.5 | 11.600 % (grid: 11.736 %) |
| V (fit-set SSE, mean/coord) | 142.6 | 133.7 | 11.511 % (grid: 12.506 %) |

So the negative result is **not** a weak quantiser. It is the basis.

---

## 4. Why OSCAR loses — measured mechanism, not speculation

### 4.1 The basis concentrates the score energy instead of spreading it

Measured on the 8 heads (means):

| quantity | value |
|---|---|
| `tr A = Σ λ` | 1127.3 |
| λ share of the largest coordinate | **0.485** |
| λ share of the top 8 / top 32 | 0.834 / 0.952 |
| λ_max / λ_min | 1.8 × 10⁴ |
| K coordinate kurtosis: none / WHT / **OSCAR** | 5.84 / **2.88** / **6.55** |
| V coordinate kurtosis: none / WHT / V-PCA | 8.63 / **2.85** / 8.67 |

An equal-bit quantiser wants *low* coordinate kurtosis (fewer bits wasted on crest factor).
WHT drops K's kurtosis from 5.84 to 2.88; OSCAR raises it to 6.55. That is the whole
difference in one number.

### 4.2 The eigenbasis is the *maximiser* of the constant that sets the error

For an equal-relative-error per-coordinate quantiser, the score-error variance is
`κ · Σ_d a_d b_d` with `a_d = (R S_q Rᵀ)_dd`, `b_d = (R S_k Rᵀ)_dd`. `Σ a_d b_d` is invariant
in its *trace* (so no rotation changes the total score energy) but **not** in this sum. The
eigenbasis of `S_q^{1/2} S_k S_q^{1/2}` puts each coordinate's k-energy in the direction where
the q-energy is largest — it aligns the two, which *raises* `Σ a_d b_d` (measured: it is the
largest of the bases tested). Normalised to the unrotated basis:

| basis | `Σ a_d b_d` | √(·) predicted | measured `mean|Δs|` ratio |
|---|---:|---:|---:|
| none | 1.000 | 1.000 | 1.000 (0.6735) |
| WHT | 1.456 | 1.207 | 1.162 (0.7828) |
| OSCAR | 3.750 | **1.936** | **1.800** (1.2125) |

The closed-form predictor is within 4–7 % of the measured logit error. That is the answer
to "why is a rotation that is *designed* for attention worse than a random Hadamard": at
**uniform** bits, the attention-aware basis is the worst possible orthogonal basis, and it
only pays off under reverse water-filling (`bits_d ∝ ½ log₂(a_d b_d)`), which is a different
experiment and is measured in §6.

### 4.3 It is not an artifact of the query/k mean

`|mean_t q| / rms|q| = 0.519` per KV head — the queries have a large common component, so
`S_q` is mean-dominated and `S_q^{1/2} S_k S_q^{1/2}` is close to rank-1. Both ablations were
measured, and neither rescues it (K only, 32.06 B):

| basis variant | K err | cos |
|---|---:|---:|
| OSCAR, `S_q` uncentred, `S_k` centred (as specified) | 21.770 % | 0.957520 |
| OSCAR, `S_q` **centred** (query variation only) | 20.274 % | 0.961352 |
| OSCAR, `S_k` **uncentred** | 20.284 % | 0.964401 |
| no rotation, same quantiser | **11.736 %** | 0.988341 |

### 4.4 No orthogonal rotation can fix V, because the V error is key-localised

`1/Σw²` over the 2304 (token, head) pairs: mean 422, **p10 3.6**, p50 113. Decomposing the
squared output error `‖Σ_j w_j δv_j‖²` by key (V only, K exact):

| V cache | top-1 key share | top-8 share | measured error / white-noise prediction |
|---|---:|---:|---:|
| q2 per-channel + WHT (10.83 %) | **0.729** | 0.862 | 163× |
| q2 Lloyd–Max (11.51 %) | 0.729 | 0.872 | 174× |
| q4 blk32 (6.15 %) | 0.525 | 0.626 | 221× |

A single key carries ~73 % of the 2-bit V output error energy; eight keys carry 86 %. The
error is 163–221× larger than if the per-key errors averaged out white-noise-like. An
orthogonal rotation preserves each key's error norm at a fixed bit rate, so **no rotation,
per-channel scale or per-coordinate refinement can address this** — it is a per-key
precision problem — which is consistent with the doc's pq88w result (4.82 % mean error,
QA 20/30): the mean is not the binding statistic.

The K side shows the same localisation in logit space (K exact / V exact rows,
`|δs_top1 − Σw δs|`):

| K cache | logit rms over keys | top-1 logit error |
|---|---:|---:|
| q4 blk32 | 0.330 | 0.201 |
| 2-bit per-channel | 0.674 | 0.963 |
| 2-bit per-channel + WHT | 0.783 | **0.579** |
| 2-bit Lloyd–Max | 0.655 | 0.969 |
| 2-bit per-channel + OSCAR | 1.213 | 1.143 |

WHT *raises* the global logit error vs the per-channel fit (0.783 vs 0.674) yet *lowers* the
error at the key the softmax actually uses (0.579 vs 0.963) — which is why WHT wins the
output metric. A good basis for this model must decorrelate the error across keys, not
minimise the average logit error. OSCAR fails both.

---

## 5. The comparison the brief asked for (all measured, same dump, same metric)

| # | cache | K B | V B | total B/key/head | err mean | cos | p90 | p99 | worst (t,h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| a | q4 blk32/blk32 (engine reference) | 72.00 | 72.00 | 144.00 | **8.139 %** | 0.996622 | 13.29 | 21.37 | 42.99 (62,11) |
| b | 2-bit blk32, no rotation | 40.00 | 40.00 | 80.00 | 35.065 % | 0.937909 | 51.33 | 76.29 | 119.39 (71,11) |
| c | 2-bit blk32 + WHT | 40.00 | 40.00 | 80.00 | 26.789 % | 0.960950 | 41.05 | 67.18 | 111.07 (35,5) |
| d | 2-bit blk32 + OSCAR | 40.00 | 40.00 | 80.00 | 33.287 % | 0.934168 | 55.24 | 91.52 | 168.61 (25,10) |
| b′ | 2-bit per-channel clip, no rotation | 32.06 | 32.06 | 64.13 | 18.225 % | 0.977668 | 32.90 | 55.04 | 101.03 (7,22) |
| c′ | 2-bit per-channel clip + WHT | 32.06 | 32.06 | 64.13 | **17.473 %** | 0.978600 | 31.99 | 57.13 | 100.39 (7,22) |
| d′ | 2-bit per-channel clip, OSCAR K + V-PCA | 32.06 | 32.06 | 64.13 | 25.365 % | 0.950009 | 51.56 | 95.18 | 117.77 (39,6) |
| d″ | 2-bit per-channel clip, OSCAR both | 32.06 | 32.06 | 64.13 | 25.286 % | 0.949819 | 51.55 | 96.33 | 117.56 (35,5) |

Byte accounting (per key per head, the `docs/methodology-sweep.md` convention):
`blk32 qb` = `128·b/8 + 4·2`; per-channel = `32 + 128·8/16160 = 32.063` (codes + 8 B/coord
table amortised over the cache). At 500K the repo's own constant is 4.608 GB at 144 B, so
**projected** KV size is 2.052 GB at 64.13 B and 2.56 GB at 80 B.

---

## 6. Waist: where the 2-bit family actually stops (measured)

Mixed precision, both planes ordinary 2-bit planes (2-bit base + a second 2-bit plane on the
`m` coordinates with the largest `q-energy × residual-energy` in the OSCAR basis for K and
V-PCA for V). This is the regime where an eigenbasis *should* pay, because the bit
allocation can now follow `a_d b_d`:

| cache | B | err | cos |
|---|---:|---:|---:|
| K only, 2-bit base | 32.06 | 11.736 % | 0.988341 |
| K only, + plane m=16 / 32 / 48 / 64 | 36.06 / 40.06 / 44.06 / 48.06 | 11.247 / 10.187 / 9.771 / 9.657 % | 0.9876 / 0.9897 / 0.9902 / 0.9904 |
| V only, 2-bit base (V-PCA) | 32.06 | 11.203 % | 0.991029 |
| V only, + plane m=8 / 16 / 32 / 64 | 34.06 / 36.06 / 40.06 / 48.06 | 9.004 / 8.105 / 7.015 / **5.770 %** | 0.9940 / 0.9951 / 0.9963 / 0.9975 |
| joint K m=32, V m=64 | 88.13 | 12.456 % | 0.987191 |
| joint K m=64, V m=96 | 104.13 | **11.622 %** | 0.988410 |
| q4 reference (a) | 144.00 | 8.139 % | 0.996622 |

Two measured facts worth keeping:

- **V at 3 bits beats q4 V at 2/3 of the bytes**: 5.770 % at 48.06 B vs 6.153 % at 72 B.
  The V ceiling is *not* the problem. (The base is already at the scalar ceiling, and the
  extra plane attacks the top keys directly, which is exactly what §4.4 says is binding.)
- **K is the wall.** 3 bits/dim buys only 11.7 → 9.66 %; q4's 4.338 % is 2.2× better and
  the whole joint result is stuck at 11.6 % even at 104 B. No measured variant below
  144 B beats (a): q4's 8.139 % at 144 B is the best point in the whole table.

Extrapolating the measured per-side curve (projected, not measured): the joint would need
K ≈ q4 quality, i.e. ≈ 4 bits on K ≈ 72 B, plus V ≈ 48 B → ≈ 120 B → 3.84 GB, a 17 % byte
cut for no quality gain. That is the honest arithmetic: **KV precision is not where the
50 tok/s comes from** unless a scheme beats q4's rate–distortion point, and nothing measured
here does. The doc's independent QA evidence points the same way: pq88w at 4.82 % mean error
already failed the 16K QA 20/30, so a family whose best member is 11.6 % is not a candidate.

---

## 7. What would have to be true for OSCAR to be the right rotation

Recorded so the next session does not re-derive it:

1. **Non-uniform bits per coordinate, allocated by `a_d b_d`,** not a fixed 2 bits. Then the
   eigenbasis is optimal by construction (it diagonalises the thing you allocate against),
   and WHT is the worst choice. §6 is the first measurement of that regime and it still does
   not reach q4, because K needs ≈ 4 bits, not 2.
2. **A K-side objective that is not the average logit error.** Measured: the output error
   tracks the logit error *at the key the softmax uses* (0.579 WHT vs 0.963 per-channel,
   while the global rms runs the other way). A rotation fitted to reduce the *top-key* logit
   error — e.g. weight `S_k` by attention mass rather than by the uniform key average —
   is a different matrix and was not tested here.
3. **A per-key precision plane** (2 bits for all keys, 4 bits for the few keys that carry
   the mass), because 73 % of the V error energy and ~all of the softmax sensitivity sit on
   1–8 keys per (token, head). That attacks the measured binding term; rotation cannot.
   Gate: joint ≤ 8.139 % at ≤ 104 B, then the 16K QA (24/30 baseline).

Until one of those clears 8.139 % at fewer bytes, the engine's q4 cell stays.

---

## 8. Projected cost of the 2-bit path (moot while the quality gate fails)

Numbers below are **projected** from measured bytes, not measured:

- KV at 500K: 4.608 GB at 144 B → **2.052 GB** at 64.13 B, **2.56 GB** at 80 B,
  3.332 GB at 104.13 B.
- Attention KV read: the repo's own dense-q4 measurement is 5.1 GB/token in 25.3 ms
  (≈ 201.6 GB/s effective). 2.052 GB → **≈ 10.2 ms**, i.e. −15.1 ms. The Rust cost model's
  q2 scan runs at 127 GB/s (ALU-bound) → **≈ 16.2 ms**, i.e. −9.1 ms. The truth is between.
- Rotation cost if it had won: R per head per tensor, 128×128 f16 = 32 KB → 8 heads × 2
  tensors × 64 layers = **32 MB** of tables; read once per token (≈ 0.13 ms at 255 GB/s).
  Fold into q is one 128×128 matvec per query head (negligible). Not recommended.
- QA / tok/s: **not measured.** No engine change was made, so no end-to-end claim is made.

---

## 9. Reproduction

```
C:\Users\kiash\machina\.venv\Scripts\python.exe scripts/oscar_probe.py \
    --dump results/raw/kv16-16k/dump --out results/raw/oscar
```
Runtime 256 s single-threaded numpy; writes `oscar.csv`, prints the tables above.
Deterministic (no RNG; Lloyd–Max uses fixed quantile inits).

**Not measured / out of scope:** other layers (this is layer 5 only), the 128K/500K dumps,
QA, engine kernels, per-token decode timing, and whether the fitted per-channel table
generalises off this dump (it is a calibration artefact: 8 B/coord per (layer, head,
tensor), ≈ 1 MB for 64 layers — cheap, but it is calibration data, not a fold).
