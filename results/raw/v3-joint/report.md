# v3 joint probe — K q4 unchanged + V mixed 2+2 planes: the gate fails on the tail, and the tail is K-bound

Status: 2026-12-03. CPU only, numpy, no GPU, no Rust build, no engine change, nothing
committed. Instrument: `results/raw/kv16-16k/dump` (layer 5, 96 query tokens, 16,160
valid keys, 8 KV heads, 24 query heads, 128 dims, f16 K/V, `kq_scale=0.0883883461`).
Reference: the f16 dense attention pass. Every error / cos / p90 / p99 / worst / byte
number below is **measured** on that dump. Time and 500K footprint numbers are marked
**projected**.

Probe: `scripts/v3_joint.py`, which imports the loader / metric / quantiser from the
validated `scripts/oscar_probe.py` (that file is unchanged). It reproduces the published
joint q4 row cell for cell: **8.1395 % / cos 0.9966217 / p90 13.291 / p99 21.374 /
worst 42.990 (t62,h11)** vs the published 8.139 / 0.996622 / 13.29 / 21.37 / 42.99 (62,11).

Raw artifacts (all in `results/raw/v3-joint/`): `run.log` (main probe), `v3-joint.csv`,
`v3-joint.json`, `diag.log` (per-key mechanism), `keyplane.log` (sparse per-key follow-up),
`lm.log` (matched-codebook follow-up). Scripts: `scripts/v3_joint.py`,
`scripts/v3_diag.py`, `scripts/v3_keyplane.py`, `scripts/v3_lm.py`.

---

## 1. Verdict

**The requested cut is not quality-positive on the stated gate.** K q4 + V mixed 2+2
planes at m=64 (V 48 B, joint 120 B) improves the mean and blows up both tail statistics:

| statistic | engine joint K q4 + V q4 | K q4 + V mixed m=64 | delta | gate |
|---|---:|---:|---:|---|
| mean | 8.1395 % | **7.7529 %** | **−0.3866** | **PASS** |
| p99 | 21.374 | **25.590** | **+4.216** (+19.7 % rel) | **FAIL** |
| worst | 42.990 (62,11) | **52.052 (62,11)** | **+9.062** (+21.1 % rel) | **FAIL** |

At m=48 (V 44 B, joint 116 B) the mean also fails, by +0.023: 8.1624 % / p99 26.069
(+4.695) / worst 53.808 (+10.818). At m=32 (V 40 B, joint 112 B) all three fail:
8.7699 % (+0.630) / 27.861 (+6.487) / 54.236 (+11.246).

**But the more important result is that the `worst` clause is not reachable by improving V.**
With K q4 and **V exact**, the worst is **44.930 at the same (t62,h11)** — above the
42.990 gate. q4 V passes that point only because its 11.2 % error happens to
*anti-correlate* with K's 44.9 % error there. A V cache that is **more accurate than q4 at
that point** (9.24 % vs 11.21 %) produces a **worse** joint (45.62 vs 42.99), and exact V
produces 44.93. So `worst ≤ 42.99` is a gate on reproducing the q4 V *error direction*,
not on V quality. The real V-side failures are the mean at m≤48 and p99 at all m — and
p99 is fixable in principle (V exact gives 19.997).

Per-key, this is the same mechanism the OSCAR report measured: the V error is key-localised
(1 % of keys carry 87–89 % of the weighted error energy; at 6 of the 10 worst points one
key carries 55–97 %). At (62,11) the single key is **key 0**, residual-norm rank **11 of
16,160**; the mixed container's error there is 24.0 % (vs q4's 11.2 %) and positively
correlated with K's error (cos +0.586 vs q4's −0.174), which is what adds the 9 points.

---

## 2. The joint arms (the requested measurement)

All rows: K = `q_blk32(K, 4)` exactly as the engine / analyzer, 72 B, V replaced. V-PCA
basis per KV head, 128 base 2-bit codes + m second-plane 2-bit codes, f16 tables and f16
rotation (the engine container, §5). `attn_pass` applies `R` to the accumulated output,
i.e. the engine read path; the un-rotated-reconstruction path agrees to `max|Δ| = 1.1e-14`
(fold gate in `run.log`).

| # | cache | V B | joint B | mean | cos | p90 | p99 | worst (t,h) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| a | **K q4 + V q4 (engine)** | 72.00 | 144.00 | **8.1395 %** | 0.9966217 | 13.291 | 21.374 | 42.990 (62,11) |
| b | K q4 + V mixed **m=32** | 40.00 | 112.00 | 8.7699 % | 0.9944900 | 17.192 | 27.861 | 54.236 (62,11) |
| c | K q4 + V mixed **m=48** | 44.00 | 116.00 | 8.1624 % | 0.9952055 | 15.811 | 26.069 | 53.808 (62,11) |
| d | K q4 + V mixed **m=64** | 48.00 | 120.00 | **7.7529 %** | 0.9956843 | 14.834 | 25.590 | 52.052 (62,11) |

Gate for d: mean PASS (−0.3866), **p99 FAIL (+4.216)**, **worst FAIL (+9.062)**.
Gate for c: mean FAIL (+0.0229), p99 FAIL (+4.695), worst FAIL (+10.818).
Gate for b: mean FAIL (+0.6304), p99 FAIL (+6.487), worst FAIL (+11.246).

V side alone (K exact), same containers — the mean is not the binding statistic:

| V cache | V B | V-only mean | p99 | worst (t,h) |
|---|---:|---:|---:|---|
| V q4 (engine) | 72.00 | 6.153 % | 12.679 | 15.821 (39,20) |
| V mixed m=32 | 40.00 | 6.985 % | 22.627 | 33.469 (65,22) |
| V mixed m=48 | 44.00 | 6.263 % | 20.464 | 32.498 (65,22) |
| V mixed m=64 | 48.00 | **5.734 %** | 18.873 | **30.973 (65,22)** |

The V cut buys 0.42 points of V-only mean at m=64 and *doubles* the V-only worst
(15.82 → 30.97). In the joint, K dominates the mean, so the mean gain shrinks to 0.39
while the tail gain is negative. This is another independent measurement in this repo
showing that the mean is not the statistic that survives QA.

---

## 3. Held-out split (odd query tokens)

The V basis / tables / plane mask are fitted on the **keys** (per head, all 16,160 keys);
the 96 **query** tokens are held out by parity. This tests whether the tail is specific to
the queries that happened to be in the dump, not whether the V calibration generalises.

| split | arm | mean | p99 | worst (t,h) |
|---|---|---:|---:|---|
| full (2304 pairs) | q4 | 8.1395 % | 21.374 | 42.990 (62,11) |
| full | m=64 | 7.7529 % | 25.590 | 52.052 (62,11) |
| odd (1152) | q4 | 8.1181 % | 20.025 | 40.489 (61,11) |
| odd | m=64 | 7.7900 % | **23.791 (+3.766)** | **46.852 (+6.363)** |
| even (1152) | q4 | 8.1608 % | 22.197 | 42.990 (62,11) |
| even | m=64 | 7.7157 % | **26.403 (+4.206)** | **52.052 (+9.062)** |

The tail is **not** query-specific: both halves fail p99 and worst by 3.8–9.1 points. The
identity of the worst pair moves with the half — (62,11) is even, (61,11) is odd — but
both are head 11, and each is already its half's q4 worst. The failure travels with the
(head, key) region, not with the fit/held-out split.

---

## 4. Per-key concentration and why the tail moves

### 4.1 One key carries the error

Decomposition of the V output error by key, `‖Σ_j w_j δv_j‖²` split into
`w_j²‖δv_j‖²`, on the 23 pairs that form the q4 joint top 1 %:

| V cache | top-1 key share, median / p90 / max | white-uniform ratio | cos(e_K, e_V) on the tail |
|---|---|---:|---:|
| V q4 | 0.821 / 0.954 / 0.990 | 223.1× | −0.024 |
| V mixed m=64 | **0.913** / 0.968 / 0.988 | 164.7× | **+0.243** |

The white-uniform ratio is the OSCAR report's §4.4 convention (every key given the same
mean per-key MSE); it gives 223.1× for q4 here (the OSCAR report's dense-weight value is
221×) and shows the mixed error is still ~165×.
Globally, 1 % of keys carry **88.7 %** (q4) / **87.4 %** (m=64) of the weighted V error
energy, and **46 keys carry 50 %** of it. If the denominator uses each key's own measured
error energy instead (independence across keys), the ratio is 1.7× for q4 and 1.2× for
m=64 — the mixed error is not more coherent per key; it is simply larger on the key the
softmax uses.

At the ten worst q4 pairs, the single key carrying the most mixed-V error energy is:

| (t,h) | q4 joint | key | w | share | residual-norm rank |
|---|---:|---:|---:|---:|---:|
| (62,11) | 42.99 | **0** | 0.211 | 0.965 | 11 (0.07 %) |
| (61,11) | 40.49 | **0** | 0.130 | 0.888 | 11 |
| (31,11) | 39.50 | **0** | 0.083 | 0.550 | 11 |
| (29,9) | 36.96 | **0** | 0.111 | 0.968 | 11 |
| (52,9) | 36.01 | **0** | 0.193 | 0.831 | 11 |
| (22,5) | 35.26 | 14504 | 0.291 | 0.431 | 15046 (93.1 %) |
| (43,5) | 34.60 | 16107 | 0.653 | 0.913 | 3972 (24.6 %) |
| (58,13) | 32.28 | 9979 | 0.380 | 0.869 | 2741 (17.0 %) |
| (38,11) | 30.45 | **0** | 0.149 | 0.931 | 11 |
| (9,13) | 29.09 | 4907 | 0.362 | 0.957 | 806 (5.0 %) |

Six of ten are key 0 (the first key of the prefix, a known attention sink); the tail of
the *quantiser* is a per-key property, not a per-coordinate one. That is why the V-PCA
coordinate plane helps the mean and cannot help these points.

### 4.2 The (62,11) cancellation

At the worst pair, with K fixed at q4:

| V cache | V-only err at (62,11) | joint err at (62,11) | cos(e_K, e_V) |
|---|---:|---:|---:|
| V **exact** | 0.000 % | **44.930** | — |
| V q4 (72 B) | 11.214 % | **42.990** | −0.174 |
| V mixed m=64 (48 B) | 23.991 % | 52.052 | +0.586 |
| V mixed m=64 + per-key p5, Lloyd (49.8 B) | 9.238 % | 45.619 | +0.149 |

The joint worst is **44.930 with a perfect V**. q4 V's 42.990 is a 1.94-point *cancellation*
of K's error, not a V-quality win. Every V change tested here that removes that particular
error raises the joint worst, even when it makes V strictly more accurate (9.24 % < 11.21 %).
This is not an argument that the cut is good — p99 still fails — it is the exact reason the
`worst ≤ 42.99` clause cannot be used as a V gate. The clause is dominated by K q4.

Aggregate over all 2304 pairs, `cos(e_K, e_V)` is +0.061 for q4 V and +0.128 for m=64;
on the tail it is −0.024 (q4) vs +0.243 (m=64). The mixed error adds to K's at exactly
the pairs the gate measures.

---

## 5. The exact V container that was measured

Per **(layer, KV head)**, fitted from that head's V rows (all keys, centred):

```
R_h   : 128x128 eigenvectors of Cov(v), stored f16, row-major       32,768 B
        encode  y = v @ R_h^T          (v is the 128-d f16 V row)
        decode  o = o_rot @ R_h        (applied once per output row, not per key)
base  : per coord d: mu_d, rms_d, a_d, b_d, all f16                 128 x 8 = 1,024 B
        levels {mu - b*rms, mu - a*rms, mu + a*rms, mu + b*rms}
        boundary |y-mu| > (a+b)/2 * rms  ->  outer level
        code 0..3 = (-b, -a, +a, +b)   (bit1 = sign, bit0 = outer/inner)
        fitted on every 8th key by the 8x8 (a,b) grid of oscar_probe.q_coord_fit
        measured means over the 8 heads x 128 coords: a = 0.4515, b = 1.5299
mask  : 128 bits, the m coords with the largest mean squared base residual   16 B
plane : per selected coord: mu2_d, rms2_d, f16                       m x 4 B
        levels {mu2 +- 0.4528*rms2, mu2 +- 1.51*rms2}, same boundary rule
codes : base 128 x 2 bit = 32 B/key; plane m x 2 bit = m/4 B/key
```

The row is **48 B at m=64 with no per-key scale** — every scale lives in the per-coordinate
table, which is why the row is smaller than q4's 72 B (64 B nibbles + 4 x 2 B scales).
Packing is 4 coords per byte, coord d in bits `2*(d&3)` of byte `d>>2`; the plane uses
the same packing in ascending mask order. The probe packs, unpacks and decodes every row
and asserts `max|decode(pack(codes)) - reconstruction| = 0` for all 8 heads and all m
(`run.log`).

**Container size, measured and amortised** (side data is per layer/head, written once):

| m | base + plane codes | side table + mask + R | side/key @ 500,114 | V total @ 500K | joint total | Δ vs 144 B | GB/token saved |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 32 + 8 = 40.00 | 33,936 B | 0.0679 | 40.068 | 112.068 | −31.93 | **−1.032** |
| 48 | 32 + 12 = 44.00 | 34,000 B | 0.0680 | 44.068 | 116.068 | −27.93 | **−0.903** |
| 64 | 32 + 16 = 48.00 | 34,064 B | 0.0681 | 48.068 | 120.068 | −23.93 | **−0.774** |

`GB/token = ΔB x 8 kv heads x (500,114 keys x 8 visits + 1024 x 40) / 1e9`, the repo's own
read model (`docs/attn-bytes-audit.md:372`). **The brief's −0.85 GB is 10 % high**: at
144 → 120 B the repo's constant gives −0.774 GB (a cut of 26.3 B would be needed for
−0.85). Against the live GPU cell, which is 80 B per tensor because of the 8 B of
never-read padding, V 80 → 48.07 is −31.93 B and −1.032 GB/token. State which baseline
is meant.

Other measured facts for the container: V reconstruction relative error (unweighted
Frobenius) is 0.1212 for q4, 0.2050 / 0.1842 / 0.1677 for m=32/48/64. The plane removes
50.6 / 59.0 / 65.5 % of the base residual SSE. The f16 R is not exactly orthogonal
(`max|R^T R - I| = 2.7–2.9e-4`), which adds 2.7e-4 relative reconstruction error, ~0.5 % of
the quantisation error; it is included in every number above. The container at m=64 gives
5.734 % V-only where the OSCAR report's double-precision `mixed2` gave 5.770 %: the
difference is the stride-8 table fit and f16 tables, not a harness change.

### Engine change required

K is untouched: `attn_scores.comp` reads the same 72/80 B q4 K row, the same `d`, the same
nibbles; the score is bit-identical to today. The change is a **separate V buffer** (the
engine already keeps `kcache` and `vcache` separately; `serve-500k.rs:386-395`) with a
12-u32 (48 B) stride instead of 20 u32:

1. `q4_append.comp` / `q4_append_rows.comp`: add a V writer that emits the 32 B base codes
   + m/4 B plane codes; write the 34 KB side block once per (layer, head) at build. The K
   writer is unchanged. This is a second kernel, not a branch in the q4 path.
2. `attn_vsum.comp`: replace the V row decode (currently `vbase = (kv*max_keys)*20 + g*5`,
   nibble + `unpackHalf2x16` scale, 2 dims/thread) with the 2-bit table decode (16 coords
   per u32), add the plane on the masked coords, and apply `o_rot @ R` once per output row
   after the key loop. The 4 x f16 per-coordinate table is 1 KB/head and fits in LDS.
3. `attn_fused4.comp`: same V decode if the fused path is the default (it is, per the
   audit); `window_copy.comp`: the SWA ring copies V rows, so its stride becomes 12 u32.
4. `serve-500k.rs` / `prefill-chain.rs`: every `* 80` **V** size (lines 386-395, 1400,
   2684, 2749, 3329, 4211, 4451, 5077, 5328, 5504 in `serve-500k.rs`; 1482-1483 in
   `prefill-chain.rs` per the audit) becomes `* 48`; K's `* 80` stays. The `vsz == ksz`
   assert in `attn-ports.rs:491` and in the probe loader is analyzer/harness-only and needs
   a v3 branch.
5. Optional exact fold: precompute `Wo_h' = R_h @ Wo_h` for the 3 query heads under each KV
   head, then no per-token matvec. That edits quantised weights at load; the per-row matvec
   (128x128 per output row, 24 rows/token) is ~0.4 MFLOP/token and does not need it.

**Cost:** V bytes −33 %. Time is **not measured**. At the repo's 201.6 GB/s effective
dense-q4 rate, V 2.304 → 1.536 GB/token is −3.8 ms; if the 2-bit table decode runs at the
q2 scan's 127 GB/s it is +0.7 ms. The gate below fails on quality, so no timing run was
attempted.

---

## 6. Measured follow-ups (not the requested arm)

Two levers were measured because the failure is specific and cheap to attack. Both keep
the same 2-bit code width; only the codebook and the per-key allocation change.

**(a) Matched residual codebook.** The requested plane reuses the Gaussian ratios
{0.4528, 1.51} on a residual that is already bounded by the base quantiser. Replacing them
with a per-coordinate 4-level Lloyd–Max codebook fitted on the residual (same 2 bits,
+4 B/coord of table) gives, at m=64:

| V variant | V B | joint mean | p99 | worst |
|---|---:|---:|---:|---:|
| fixed ratios m=64 (requested) | 48.00 | 7.7529 % | 25.590 | 52.052 |
| Lloyd m=64 | 48.03 | 7.4810 % | 24.499 | 51.679 |
| Lloyd m=64 + per-key p5 | 49.80 | **7.0420 %** | **21.363** | **45.619** |

**(b) Sparse per-key plane.** 2 bits on all 128 dims of the top-p fraction of keys by
residual norm (p=5 % = 808 keys: +1.6 B/key of codes, +0.1 B/key of f16 scales, +0.125 B/key
bitmap). This is the representation §4 says is binding: at (62,11) it cuts the V error from
24.0 % to 9.2 %, *better than q4's 11.2 %*. At 49.8 B the joint reaches **mean 7.042
(PASS −1.10), p99 21.363 (PASS by 0.011), worst 45.619 (FAIL +2.63)**. The worst is still
0.69 above the V-exact floor (44.930), so the remaining failure is K, not V.

Held-out for that arm: odd mean 7.066 / p99 20.204 (vs q4 20.025, +0.18) / worst 41.916
(vs 40.489, +1.43); even mean 7.018 / p99 23.008 (vs 22.197, +0.81) / worst 45.619 (vs
42.990, +2.63). The p99 pass is a 0.011-point margin on the full set — call it neutral,
not a win, and it costs 1.8 B over the requested V budget.

**What this establishes:** the V 3-bit cut can be made mean-positive and p99-neutral at
~50 B, but the three-stat gate as written cannot pass while K is q4, because its worst
clause is below the K-only floor at the same pair. The next experiment that can move the
gate is on K (or a gate that measures V quality without requiring cancellation). For K,
the measured 2-bit/mixed curve tops out at 9.66 % K-only at 48 B vs q4's 4.338 %, so this
is not a small change.

---

## 7. Reproduction

```
C:\Users\kiash\machina\.venv\Scripts\python.exe scripts/v3_joint.py \
    --dump results/raw/kv16-16k/dump --out results/raw/v3-joint
C:\Users\kiash\machina\.venv\Scripts\python.exe scripts/v3_diag.py \
    --dump results/raw/kv16-16k/dump
C:\Users\kiash\machina\.venv\Scripts\python.exe scripts/v3_keyplane.py \
    --dump results/raw/kv16-16k/dump --out results/raw/v3-joint
C:\Users\kiash\machina\.venv\Scripts\python.exe scripts/v3_lm.py \
    --dump results/raw/kv16-16k/dump
```

Wall time 1–7 min per script on the shared CPU (the first, uncontended `v3_joint` run was
73 s; a co-tenant run took 410 s). Results are deterministic: the two full runs produced
identical numbers.

Deterministic (no RNG; Lloyd–Max uses fixed quantile inits). The first command reproduces
the engine q4 joint row before running any new arm; the container round-trip and the
fold gate are printed in the log. `scripts/oscar_probe.py` was not modified, so its
published 8.139 / 21.37 / 42.99 row still reproduces.

**Not measured / out of scope:** other layers (layer 5 only), the 128K/500K dumps, QA,
engine kernels, decode timing, and whether the V-PCA basis fitted on this dump generalises
to another layer or checkpoint (it is a per-layer calibration artefact, ~34 MB for 64
layers x 8 heads, cheap but not a fold). No commit was made.
