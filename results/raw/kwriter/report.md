# K writer map at 2 bits — measured on the 96-query dump

CPU-only, numpy. Dump `results/raw/kv16-16k/dump` (layer 5, 96 tokens, 16160 keys,
8 KV heads × 3 query heads × 128 dims, f16 K/V, `kq_scale` 0.0883883461).
No GPU, no Rust. Raw logs and arm tensors are in this directory (`run.log`,
`arms.log`, `alpha.log`, `best.log`, `dec.log`, `curve.log`, `diag.log`, `cond.log`,
`tail.log`, `varm.log`, `joint.log`, `*.csv`, `*.npz`).

## Bottom line (attention errors measured; GB projected from bytes)

| | mean | p99 | worst | bytes/key/head | vs q4 |
|---|---|---|---|---|---|
| **K q4 blk32 (engine)** | **4.338** | 20.00 | 44.93 | 72.00 | — |
| **Best K 2-bit arm** (learned map + allocation) | **7.663** | 33.87 | 81.03 | 32.90 | 1.77× error, 0.46× bytes |
| **Joint: K q4 + V q4 (gate)** | **8.139** | 21.37 | 42.99 | 144.0 | — |
| **Joint: K 2-bit best + V 2-bit** | **10.332** | 44.56 | 79.02 | 64.96 | +2.19 mean, 2.08× p99 |

- No writer map at 2 bits/32 B beats K q4 (4.338%). The best of fifteen map variants and
  three decoder/allocation schemes is **7.663%**, i.e. **1.77× worse at 0.46× the bytes**.
- The 64 B/key KV target is met in *size* (64.96 B, 45.1% of q4, −2.84 GB at 500K×72
  layers) but **not in scores**: the joint is 10.332/44.56/79.02 vs the 8.139/21.37/42.99
  gate.
- The failure is in the **tail**, and it is structural: rows with concentrated attention
  (`1/Σw²` ≤ 18) carry 15–18% error at 2 bits vs 5–8% for diffuse rows; a small score
  error flips the top key. The mean is optimisable; the p99 is not, with a per-channel
  scalar code.
- Divergence from the V-writer: its 128×128 covariance/lattice decoder halved V's error
  (10.6→5.35) by hiding quantisation error in the *linear* output map. The same decoder on
  K buys 6% (11.70→10.98). K's error is a 288-dim score vector per key that must vanish
  wherever the softmax has weight; a linear decoder cannot do that.

## The contract and the metric

Writer map `P` (one 128×128 per KV head): store `K' = P K` quantised, read with
`q' = P^{-T} q`, so `q'·K' = q·K` exactly; `P^{-T}` (and the decoder) fold into `W_q`, so
they cost no bytes. Verified: storing the 2-bit code of `P K` and reading with
`Q P^{-1}` reproduces the un-rotated path to float32 (`max|Δout| 1.2e-5`, cos 1.000000)
for both the learned orthogonal map and the non-orthogonal whitening map (`fold.log`).

Fit objective: the first-order output-error variance from score errors,
`M = Σ_r α_r q_r q_rᵀ`, `α_r = Σ_j (w_rj ‖V_j−o_r‖ / ‖o_r‖)²`, the softmax² sensitivity of
row `r` (this is the brief's `P^{-T} S_q P^{-1}` weighting, with `S_q` replaced by the
attention-weighted query covariance). It is concentrated: the top-8 metric directions
carry 57–82% and the top-32 87–97% of the energy (`diag.log`).

Metric used for every row: per (token, query head) `‖out−dense‖/‖dense‖`, then
mean/cos/p90/p99/worst over the 96×24 rows; V exact for the K-only rows.

## 1. K-only, 2 bits (32 B), required table

K q4 blk32 reference: **4.338%**, cos 0.998257, p90 9.31, p99 20.00, worst 44.93 (72 B).

| arm (all 2 bit, 32.06 B unless noted) | mean | cos | p90 | p99 | worst |
|---|---|---|---|---|---|
| identity (per-channel Lloyd) | 11.703 | 0.988388 | 24.37 | 53.95 | 94.49 |
| WHT (`DHD/√128`) | 12.000 | 0.987659 | 25.70 | 53.12 | 98.06 |
| K-PCA (eig of centred `K`) | 13.866 | 0.982205 | 27.41 | 71.74 | 103.49 |
| whitening `Σ_k^{-1/2}` (ridge 1e-6) | 13.666 | 0.984485 | 28.99 | 60.81 | 108.52 |
| whitening + WHT | 14.891 | 0.980746 | 32.02 | 69.17 | 121.94 |
| OSCAR (existing probe: `S_q^{½}S_kS_q^{½}`) | 19.030 | 0.966630 | 40.45 | 95.95 | 138.84 |
| M-eig (learned: eig of the softmax metric `M`) | 16.938 | 0.974022 | 36.46 | 72.82 | 102.98 |
| GOR (learned: Jacobi-min of `Σ_d (PCPᵀ)_dd (PMPᵀ)_dd`) | 12.793 | 0.985523 | 27.48 | 59.40 | 101.76 |
| **C+0.3M uniform** (learned joint diagonalisation) | 17.512 | 0.971023 | 34.60 | 95.24 | 130.41 |
| identity + aggregate covariance decoder (K "dec-mix") | 10.982 | 0.989360 | 23.46 | 49.12 | 91.48 |
| M-eig + aggregate covariance decoder (K "dec-mix") | 15.092 | 0.979346 | 32.31 | 65.10 | 96.26 |
| M-eig + per-key softmax²-weighted decoder | 12.376 | 0.988059 | 23.14 | 48.65 | 111.07 |
| M-eig + covariance decoder + 1 lattice-CD round | 46.032 | 0.844417 | 82.19 | 102.11 | 145.52 |
| **M-eig + 256-bit allocation (32.3 B)** | 9.589 | 0.991166 | 19.04 | 54.72 | 92.17 |
| **C+0.1M + 256-bit allocation (32.1 B)** | 8.200 | 0.994043 | 17.49 | 38.47 | 87.64 |
| **C+0.3M + 256-bit allocation (32.1 B)** | 8.187 | 0.994025 | 17.07 | 37.23 | 86.71 |
| **C+αM per-head + global 2048-bit allocation (32.9 B)** | **7.663** | **0.995025** | **16.56** | **33.87** | **81.03** |
| C+αM + global alloc + IRLS tail reweight, 2 rounds | 8.100 | 0.994587 | 16.47 | 35.61 | 88.24 |

Other references: K q2 blk32 (engine) 16.959%, cos 0.978128; K per-channel q3 6.895%
(48 B); K per-channel q4 4.872% (64 B) — the engine's block q4 (72 B) beats a per-channel
q4 by 0.53 points, so the per-32-block gain is worth more than the 8 B it costs, and that
is why the engine's q4 is hard to match with a per-channel 2-bit code.

## 2. What worked, what did not

**The map that wins is the joint diagonalisation `C_k + α M`, plus allocation.**
`C_k` is the centred K covariance; `M` is the softmax-sensitivity metric. Uniform 2 bits in
*both* the metric basis and the C+αM bases is *worse* than identity (16.9–17.5%), because
the metric concentrates into a few channels that then need more than 2 bits. Per-channel
bit allocation is what converts the basis into a large gain: 17.5 → 8.19 (α=0.3), and with
a global (cross-head) allocation and per-head α → 7.66. The α=0.3 arm is stable across
α∈[0.1,1] (8.19–8.52) and the even/odd check holds: **fit M on even tokens → 7.91% even /
8.67% odd** (the non-CV α=0.3 arm is 8.19%), i.e. the map generalises; the +0.48 is the
usual in-sample cost.

**The Gaussian surrogate is not predictive for K, and actively misleads.** The GOR arm
lowers the equal-rate Gaussian objective `Σ_d (PCPᵀ)_dd (PMPᵀ)_dd` by 2.2–5.8× per head,
yet measures *worse* than identity (12.79 vs 11.70). The reason: that objective is the
right one only under equal per-channel rate; with allocation, the basis must instead make
the metric × MSE product *spiky* so bits can be concentrated. GOR flattens it and the
allocator loses more than the rotation gains. OSCAR (a fixed `S_q`-based rotation) is the
worst of the family (19.0), consistent with the earlier OSCAR probe on K.

**The V-writer's decoder does not transfer.** The K "dec-mix" is the closed-form
counterpart of the V dec-mix (min ‖K−UA‖² + λ·‖softmax²-weighted score error‖²): the
aggregate covariance decoder. It gives 11.70→10.98 (−6%). Per-key softmax²-weighted
decoder: helps a bad basis (M-eig 16.94→12.38) but is still worse than the plain identity
code (11.70) and far worse than allocation (8.19). The lattice/CD encoder **diverges**
(43–46%). Cause: unlike the V arm, the K decoder has no key-space anchor, so the CD
optimises the S-space quadratic and excites the low-metric directions that `S^{-1}`
amplifies (`cond(M)` 4e3–3e5, `cond(S)` up to ~540); the softmax then punishes exactly
those directions. Recorded as a failed arm; the next version needs the V arm's key-fit
anchor (μ) inside the CD, and a per-key diagonal metric.

**Per-block gain-shape (the engine's q4 trick) does not compose with 2 bits.** A free
per-key, per-32-block gain on top of the 2-bit learned code gives 12.01% (32 B + free
gain), 11.99% at 8-bit gains (36 B), 13.23% at 4-bit gains (34 B) — all worse than the
allocation. The gain helps the uniform code (17.5→12.0) but costs the per-channel
resolution the allocator is using.

**The real lever is bit allocation, and heads differ a lot.** Per-head errors at the best
arm span 5.2–15.5% (kv3 15.5, kv4 9.0, kv0 5.2); the global allocator moves kv4 up and
kv5 down (per-head bits 257/268/268/251/285/221/258/240 out of 256 avg). This is where
the last 0.5 point came from.

**Tail-aware reweighting fails, which pins the cause.** Two IRLS rounds that upweight the
metric rows by `(err/median)²` (clip 25) give 8.10% mean / p99 35.6 vs 7.73% / 34.3 for
the untargeted allocation (`tail.log`) — no p99 gain, worse mean. Re-allocating the same
128 directions cannot fix the tail; the tail is per-key ranking noise, not variance that
lives in particular directions.

## 3. Where the error lives (`diag.log`)

| statistic | value |
|---|---|
| attention participation `1/Σw²` p5/25/50/75/95 | 1.1 / 18.4 / 112.7 / 462 / 1940 |
| mean top-1 / top-4 / top-16 / top-64 weight | 0.167 / 0.257 / 0.366 / 0.493 |
| K q4 err by neff quintile (low→high neff) | 5.09 / 7.12 / 4.86 / 3.04 / 1.59 % |
| K q2-per-channel err by neff quintile | 15.37 / 18.18 / 11.67 / 8.21 / 5.09 % |
| corr(err, neff) | −0.32 (q4 −0.315) |

Worst rows at 2 bits are concentrated rows (e.g. t7/h22 neff 4.4 → 94.5% error; t90/h5
neff 1.4 → 92.6%) where q4 keeps 8.3% / 5.9%. This is top-key ranking, not reconstruction:
the mean score error is only 1.96× q4's while the output error is 2.67×.

## 4. Joint with V 2-bit, gate and bytes

V arm: a V 2-bit arm of the vwriter family (WHT per-channel Lloyd, w1-weighted
output-anchored decoder, lattice encoder — the arm that scored 5.35% K-exact in the
vwriter run) re-measured here at **5.316%** (32.06 B). The brief's 5.973% dec-mix arm is
0.66 points weaker on V alone; its joint would be ~0.2–0.3 points higher than the numbers
below. Joint is an exact attention pass.

| K arm | V | joint mean | cos | p90 | p99 | worst |
|---|---|---|---|---|---|---|
| K q4 + V q4 (gate) | q4 | **8.139** | 0.996622 | 13.29 | **21.37** | **42.99** |
| K q4 + V 2-bit | 2-bit | 7.615 | 0.994280 | 14.82 | 40.86 | 56.48 |
| K q2 blk32 + V 2-bit | 2-bit | 18.746 | 0.974803 | 36.13 | 69.47 | 108.92 |
| K native q2 + V 2-bit | 2-bit | 14.077 | 0.984415 | 29.18 | 55.17 | 94.30 |
| K M-eig alloc256 + V 2-bit | 2-bit | 12.115 | 0.987273 | 24.74 | 55.12 | 92.13 |
| **K learned alloc32 + V 2-bit** | 2-bit | **10.332** | 0.991040 | 21.97 | 44.56 | 79.02 |

Note the decomposition: **V 2-bit alone already breaks the p99/worst gate** (K q4 + V 2-bit
= p99 40.86 / worst 56.48 vs 21.37 / 42.99), even though its mean is fine. Adding the 2-bit
K costs another +2.7 mean and +3.7 p99. A 64 B plan therefore needs tail-aware V as much
as tail-aware K.

Bytes (per key, per head, per layer):

| component | dump amortisation (16.2K keys) | 500K amortisation |
|---|---|---|
| K: 256 bits of codes | 32.00 | 32.00 |
| K: per-channel codebook (0–5 bits/channel) | +0.90 | +0.03 |
| V: 2-bit WHT writer arm | 32.06 | 32.00 |
| **total** | **64.96** | **64.03** |

At 144 B for q4/q4, the 2-bit pair is 45.1% of the KV: **2.31 GB vs 5.18 GB at
500K×72 layers (−2.87 GB)**, or 2.34 GB (−2.84 GB) with the dump's 16K table
amortisation — the brief's 2.28 GB assumes exactly 64.0 B. The size target is met; the
score gate is not.

## 5. Byte/quality curve — what it would take

Global allocation + per-head α on the learned map (`curve.log`):

| K bytes/head | 32 | 36 | 40 | 48 | 56 | q4 (72) |
|---|---|---|---|---|---|---|
| K-only mean % | 7.73 | 6.88 | 6.09 | 5.08 | 4.55 | 4.34 |
| p99 | 34.3 | 31.1 | 29.7 | 25.3 | 23.7 | 20.0 |
| worst | 80.5 | 80.1 | 65.3 | 66.8 | 69.5 | 44.9 |

The learned variable-rate 2-bit family needs **~60 B/head** to match the engine's 4-bit
block quantiser at 72 B — no K saving at equal quality, though 40 B gets within 1.75
points (6.09) and would make a 72 B/key KV pair. The p99/worst barely improve with bytes,
consistent with ranking noise on concentrated rows rather than reconstruction noise.

## 6. Honest limitations

- One layer (5), one prompt, 96 queries, 16160 keys. All maps, α and allocations are fit
  **in-sample on these 96 queries** as the brief specifies. The only generalisation check
  is the even/odd split of the α=0.3 arm: 7.91% even / 8.67% odd (+0.48). Treat 7.66 as an
  in-sample best; the measured out-of-sample estimate is ~8.3–8.7.
- The V reference measured here is 5.316%, not the brief's 5.973%; the joint with the
  brief's arm would be ~0.2–0.3 higher.
- Float32 arithmetic throughout; the q4 control reproduces 4.338 exactly and q2 blk32
  16.959, so the harness is calibrated. The same 7.66 arm re-run with 6-iteration level
  fits measures 7.73 (`curve.log`, `tail.log`): a ±0.07 reproducibility band from the
  Lloyd iterations, not a different arm.
- The table byte count depends on cache length (0.90 B at 16.2K keys, 0.03 B at 500K);
  both are given above.
- A prior probe in this directory (`kwriter_basis.json`, 08:52) measured K q4 in the WHT
  basis at 2.84%; that is a 4-bit arm (≥64 B), not a 2-bit result, and does not change the
  conclusion.

## 7. Next representations (each with a gate)

1. **Per-top-key residual.** The tail is ranking noise on concentrated rows, so target the
   keys that are top-1/top-4 for some row (union ≤ 1.1K keys) with a second plane or 3
   bits, and leave the rest at 2 (`tail.log` shows direction reweighting does not work).
   Gate: K-only p99 < 30 at 36 B.
2. **Two-plane instead of variable rate.** 2-bit base + a 1-bit residual plane on the
   top-m metric channels (the V "boost" structure) — the allocation already approximates
   this, but an explicit plane keeps a uniform decoder and may be kernel-friendlier.
   Gate: ≤ 8.5 at 36 B.
3. **Per-block gain on top of allocation** (not instead of it): gain-shape on the
   *allocation residual*, 4 B of gains at 36–40 B. Gate: beat 6.09 at 40 B.
4. **Score-only K, measured on a disjoint corpus.** The metric's top-32 directions carry
   ~90% of the softmax² energy (top-64 ~97%). If a 16K-token query corpus shows the same
   concentration, choose the subspace and the 0–5-bit allocation on that corpus (not on the
   96 evaluation queries), so the complement can be dropped without leakage. Gate: 99% of
   `S_q` trace in ≤ 96 dims and K-only < 5% at 32 B. Needs a new dump.
5. **If the gate can be relaxed:** K 40 B (6.09) + V 2-bit = 72 B/key joint ≈ 8.9–9.2
   mean with the same V tail. That is −50% KV for ~+1 point mean; the p99/worst still need
   the V tail fix.

## Reproduction

```
python scripts/kwriter_probe.py --stage diag    # metric concentration, neff, per-head
python scripts/kwriter_probe.py --stage arms    # controls + maps + allocation (kwriter.csv)
python scripts/kwriter_probe.py --stage alpha   # C+αM sweep, even/odd CV, per-head (alpha.csv)
python scripts/kwriter_probe.py --stage best    # per-head α + global 2048-bit allocation
python scripts/kwriter_probe.py --stage tail    # IRLS tail reweighting (negative result)
python scripts/kwriter_probe.py --stage dec     # covariance / per-key / CD decoder arms
python scripts/kwriter_probe.py --stage varm    # V 2-bit reference arm (5.316%)
python scripts/kwriter_probe.py --stage joint   # exact joint pass (joint.csv)
```

Raw log: `run.log` (all stages concatenated). Arm tensors: `k_global32.npz` (best K),
`v2bit.npz` (V), plus the intermediate arms. No GPU, no Rust, no commit.
