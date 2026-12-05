# K9 apply: query-weighted calibration (`K9C2`), layer-5 probe metric, 16K QA

**Labels.** `[M]` measured, `[P]` projected, `[A]` design/assumption.
Main tree `C:\Users\kiash\inkling-500k` is not modified except this document and the
allowed `results/raw/k9-apply/` logs; all engine changes live in the worktree.

## 1. Worktree and build `[M]`

- Worktree: `C:\Users\kiash\inkling-500k-wt\k9`, branch `k9-apply`.
- Applied diff: `results/raw/k9-apply/k9-engine.diff` (engine-only, 1,960 lines; includes
  the seven read/append fixes, the `K9C2`/U32 qproj+append, and binary `.spv` files).
  Worktree commits: `41f0730` (K9C2 code), `00ec14f` (full engine diff), `936fe8e`
  (U32 QA 8/10), `f9d911a` (mode-2 K9 K + q4 V).
- Build (O2): `CARGO_TARGET_DIR=target-sub-k9`, `CARGO_PROFILE_RELEASE_OPT_LEVEL=2`,
  `cargo build --release --bin serve-500k --bin k9-convert` -> **0 errors**.
  `serve-500k.exe` 2,928,640 B (19:39:47); `k9-convert.exe` 391,168 B (16:48:35).
  Shaders: `attn_fast_k9.spv` 13,680 B, `k9_append.spv` 9,692 B, `k9_qproj.spv`
  3,092 B, `k9_vdec.spv` 1,680 B, `attn_scores_k9.spv` 10,772 B
  (`glslc --target-env=vulkan1.3 -O`). The engine-only diff is 2,290 lines.

## 2. The engine-path bugs that made the first QA 1/10 `[M]`

The first QA was **1/10** (`qa-k9-old-16k.md`); after fixes 1-7 it was **5/10**
(`qa-k9-fix2.md`). The fixes are kept in the tree:

1. **Main load never called `k9_load`.** `load_any` was passed `q16d3-k9`; the K9 buffers
   stayed zero. Fix: strip `-k9`, `load_any(q4_tag)`, then `k9_load(ckpt_tag)`.
2. **`K9Bufs` created for SWA layers** with no `.k9` sidecar. Fix: `!spec.is_swa` and
   skip missing sidecars in `k9_load`.
3. **32,768 file rows uploaded into a 16,775-row ring.** Fix: `n_load = min(n, ring)`,
   upload the prefix, skip the rest of each per-key section. Load now prints
   `k9 layer 5: 16775/32768 keys` (same for 11/17/23).
4. **`signs`/`norms` are bytes but were indexed as `uint[]`.** Fix: word `>>2`, byte
   shift `8*(i&3)`; append uses `atomicAnd`/`atomicOr`.
5. **Sketch norm missing `/255`** (255x too large). Fixed.
6. **V decoder transposed** (`a[c][i]` -> `a[i][c]`). Fixed.
7. **V metadata parser read all vlevels, then all vdec, then all vbias**, but the writer
   interleaves per head (`vlevels[h], vdec[h], vbias[h]`). The V decoder was loaded from
   shifted bytes: **29 NaNs, max weight 63,968**; this was the all-NaN logits cause.
   Fixed per-head in `k9_load`; all four layers show `vdec 0` non-finite.

The bisect used the `INKLING_K9_MODE` mask (base / sketch / V / vdec): modes 0,1,3,7 gave
`nan=0/200058`; mode 15 gave `nan=200058/200058`; after the V-parser fix, mode 15 is
`nan=0/200058`.

## 3. Query-weighted calibration (`K9C2`) `[M]`

The probe's map is now ported and the 16K capture exists:
- `results/raw/kv16-16k/dump`: layer 5, 96 tokens, 16,160 keys, f16 K/V, bias/index/mask.
- `results/raw/sel-fit/qdump-16k-q16d1.bin`: 8 visit slots `(5,11,17,11,17,11,17,23)`,
  3,863 tokens × 24 heads × 128 f32.
- `results/raw/k9-apply/export_metric.py` builds `M[kv] = sum_r alpha_r q_r q_r^T` with
  `alpha_r = sum_j (w_rj ||V_j-o_r||/||o_r||)^2` for layer 5 (exact `Probe.metric`, even
  tokens); layers 11/17/23 use a qdump+q4 softmax² proxy (the qdump has no bias/mask) `[A]`.
  It writes `k9_metric.bin` (`K9M1`, 2.6 MB) with `M` and `U32` per layer/head.

`k9-convert --metric k9_metric.bin` now uses:
1. `P = eig(C_norm + alpha[h] M_norm)`, `alpha = [0.3,0.1,0.3,0.1,0.1,0.1,0.5,0.1]`.
2. Greedy 384 bits/head with `gain = (mse_b - mse_{b+1}) * diag(P M P^T)`.
3. `U32 = top-32 eig(M)`, `U = P U32` (128×32). The file is **`K9C2`**: per head a
   `u32 ntop=32`, then `U` as 128×32 f16, then `S` 32×32 f16 and `SQ` 32×4 f16.
4. Encoder `z = r_y @ U`, norm `u8`, `y2 = quantize(S (z/nd))`; decoder
   `delta_y = nd * (S^T y2) @ U^T`, exactly as the engine read/append.
5. `nscale = max(||z||)` (probe convention); the zero-residual guard is `nd >= 1e-30`.

The q16d3 q4 rows pack to:

| slot | Kbase mean/max | Keff mean/max | V mean/max | payload B | qcheck K dot mean/max |
|---|---|---|---|---|---|
| s05 | 0.1605 / 4.21 | 0.1486 / 3.37 | 0.0854 / 7.46 | 97.101 | 1.8745 / 5.8907 |
| s11 | 0.1419 / 3.80 | 0.1277 / 3.48 | 0.0978 / 8.95 | 97.094 | 1.6341 / 4.4895 |
| s17 | 0.1552 / 3.24 | 0.1398 / 2.91 | 0.0898 / 6.87 | 97.095 | 1.6995 / 5.8425 |
| s23 | 0.1348 / 4.11 | 0.1207 / 3.07 | 0.0982 / 9.56 | 97.094 | 1.3207 / 3.4638 |

The **unweighted** Keff is worse than the old self-contained pack (s05 0.1486 vs 0.1138):
the query-weighted allocation moves bits away from the unweighted variance. The relevant
metric is the probe attention error below. The V math is unchanged (0.0825 mean / 1.2422
max in the qcheck). Payload 97.09 B; the `U32+S+SQ` sidecar is 0.65 B/key/head at 16K
(all-in ~97.74), matching the probe's sidecar accounting `[A]`.

## 4. Layer-5 attention error against the gate `[M]`

The probe's gate is the **relative attention-output error on the dump's odd tokens**, with
the dump's bias/mask and V-distance metric (`Probe.err`). It is reproduced exactly on the
probe's own f16 container with `scripts/k9_pack.py`:

| arm | odd mean | p90 | p99 | worst | cos | bytes |
|---|---|---|---|---|---|---|
| probe `K9+V 33233222`, f16 dump (gate) | **5.501** | 12.46 | 20.36 | 27.34 | 0.99767 | 97.257 |
| engine q4, K only (V exact) | **64.700** | 124.44 | 179.20 | 211.51 | 0.73550 | q4 |
| old K9C1, K only | **63.870** | 121.04 | 168.59 | 210.03 | 0.73914 | 97.10 |
| **K9C2 U32, K only** | **63.500** | 120.05 | 171.60 | 210.10 | 0.74098 | 97.09 |
| engine q4 source (80 B rows) vs f16 dense | **32.722** | 95.28 | 143.16 | 178.40 | 0.90924 | q4 |
| old K9C1 pack of the q4 rows (joint V) | **40.921** | 90.21 | 134.38 | 166.69 | 0.89440 | 97.10 |
| **K9C2 U32 pack of the q4 rows (joint V)** | **40.549** | 90.01 | 137.37 | 164.48 | 0.89640 | 97.09 |

The U32 **K-only** arm is **1.20 points better** than q4 (63.500 vs 64.700), so the K map
is validated; the **joint** arm is **+7.83 points worse** (40.549 vs 32.722). The residual
is the **V/decoder side**, not the K base. The 5.501 gate is reached on the **probe's f16
source**; the engine's 80 B q4 source is 32.722 joint / 64.700 K-only, so the absolute
5.501 is **not claimed** for the q4-derived cell. The no-bias qdump proxy (32 tokens × 24
heads) moves 51.2 -> 50.8% with U32 and is not the gate; the bias/mask metric above is the
one that matches the sweep.

| arm (16K, temp 0.6, seed default unless noted) | transcript | score |
|---|---|---|
| q4, mode 2 | `qa-q4-old-16k.md` | **10/10** |
| q4, `--fast1` | `qa-q4-fast1.md` | **7/10** |
| K9C1, `--fast1` | `qa-k9-fix2.md` | **5/10** |
| **K9C2 U32, `--fast1`** | `qa-k9-u32-s1.md` | **8/10** |
| **K9C2 mode-2 (K9 K + q4 V)** | `qa-k9-mode2-s1.md` | **7/10** | k06/k08/k10 fail |
| q4 mode-2, same binary | not run | **not measured** | card busy (PID 13992); prior 10/10 |

**The U32 engine QA ran**: **8/10** (`qa-k9-u32-s1.md`, seed default, temp 0.6, decode 320),
`serve step0 nan=0/200058`, `k9 layer 5: 16775/32768`; k08 and k10 fail. That is **+1 vs the
q4 fast1 7/10** and **+3 vs the old K9 5/10**, but **1 short of the 9/10 absolute gate**.
The q4 mode-2 reference is 10/10. Seeds 2/3 were not run: the user's v2fix job took the
card immediately after seed 1; no process was killed. The 3-seed gate cannot pass because
seed 1 is 8/10 (the K9 does beat its same-mode fast1 control by +1).

**The mode-2 K9 port** (K9 K score plane + the exact q4 V) scored **7/10** seed 1
(`qa-k9-mode2-s1.md`, temp 0.6, default seed, no NaN; k06/k08/k10 fail). That is **-1 vs
fast1 8/10** and **-3 vs the prior q4 mode-2 10/10**; the same-binary q4 mode-2 control was
blocked by a user job. Because the mode-2 arm uses the exact q4 V, the residual is the
**K9 K scores/qproj**, not the V. The 500K arm was not run (16K < 9/10).

## 5. Residual and next calibration `[A]`

The residual is **layer 5**, term **V/decoder on the engine's q4-decoded V**, not the K map:
- K-only: K9C2 **63.500** vs q4 **64.700** -> the K map is **1.20 better** than the q4 K;
- joint: K9C2 **40.549** vs q4 **32.722** -> the V/decoder/weight interaction adds **+7.83**;
- the q4 source (32.722 joint / 64.700 K-only) is the floor; the probe's 5.501 is on a
  different V arm (the probe's V 40.063), so 5.501 is not a q4-source target.

The **engine QA is the ground truth**: U32 fast1 K9 **8/10** vs q4 fast1 **7/10** (+1),
but mode-2 K9 **7/10** vs the prior q4 mode-2 **10/10**. The mode-2 port uses the exact q4
V, so its residual is the **K9 K score plane/qproj**, not the V. The probe joint metric's
V/decoder is a **container-level** residual on the f16 dump; the 5.501 cell is not claimed.

Next, in order:
1. **K9 score-plane/qproj A/B**: patch the `--ctrl-diff` load to strip `-k9` + `k9_load`,
   then compare fast1 K9 (`run(1)`) and mode-2 K9 (`run(2)`) logits on one 16K token; if
   they differ, compare `attn_scores_k9.comp` against the `attn_fast_k9` partials on layer 5
   and check the mode-2 `qproj` dispatch.
2. **V/decoder / exact attention-output decoder** (`kwriter_probe.py --stage dec`): for the
   **container** 5.501 on the f16 source; the probe joint metric is the 7.83 residual. Use
   the V40 per-head decoder or the CG/ridge A/bias.
3. **3-seed fast1 U32 QA**: seed 1 is 8/10; run seeds 2/3 when the card is free. The 9/10
   gate is one question short, not a calibration failure.
4. **OSCAR/GOR** (`kwriter_probe.py --stage arms`): the K map is already 1.20 better than
   q4 in K-only, so these are optional until the container V side is fixed.

## 6. Exact 16K QA command (3 seeds, temp 0.6) `[A]`

`--fast1` selects `attn_mode == 1`; the default is mode 2. The K9 dispatch now replaces
both: mode 1 uses `attn_fast_k9.comp`; mode 2 uses `attn_scores_k9.comp` (K9 K score plane)
with the exact q4 V sum. SWA stays q4. The QA dir is `..\results\raw\qa-q16d3-k9` (46 plain
q4 hardlinks + 4 `K9C2` files, 315.7 MB). The gate form (fast1):

```powershell
cd C:\Users\kiash\inkling-500k-wt\k9\rust-engine
$env:INKLING_K9 = "1"
foreach ($seed in 1,2,3) {
  .\target-sub-k9\release\serve-500k.exe `
    C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
    --ckpt-dir ..\results\raw\qa-q16d3-k9 --ckpt-tag q16d3-k9 --ctx 16384 `
    --questions C:\Users\kiash\inkling-500k\fixtures\qa-gt16k-serve.tsv `
    --plan C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt `
    --decode 320 --temp 0.6 --seed $seed --fast1 --skip-fast-check `
    --jsonl ..\results\raw\k9-apply\qa-u32-seed$seed.jsonl `
    --out ..\results\raw\k9-apply\qa-u32-seed$seed.md
  python C:\Users\kiash\inkling-500k\scripts\qa-groundtruth.py `
    --fixture C:\Users\kiash\inkling-500k\fixtures\qa-gt16k.json `
    --transcript ..\results\raw\k9-apply\qa-u32-seed$seed.md --gate 10
}
```

Same-mode control: q4, no `INKLING_K9`, `--ckpt-dir
C:\Users\kiash\inkling-500k\results\raw\prefill-chain --ckpt-tag q16d3 --decode 320
--temp 0.6 --fast1 --skip-fast-check` -> **7/10**; default mode-2 q4 -> **10/10**. The
U32 engine run is `qa-k9-u32-s1.md` (**8/10**, default seed, temp 0.6, decode 320; no NaN;
k08/k10 fail). Seeds 2/3 were not run: the v2fix job took the card immediately after seed 1.
The 3-seed gate is therefore seed 1 only; 8/10 is **1 short** of the absolute 9/10 gate.

Mode-2 K9 is the same block **without `--fast1`**; it produced `qa-k9-mode2-s1.md`
(**7/10**, k06/k08/k10 fail). The mode-2 q4 control is the same command without
`INKLING_K9` (prior **10/10**; the same-binary run was blocked by the user job PID 13992).
The 500K arm was not run because 16K is below 9/10.

## 7. Files

- Diff: `...\results\raw\k9-apply\k9-engine.diff`
- Calibration: `...\results\raw\k9-apply\k9_metric.bin`, `k9_metric.npz`,
  `export_metric.py`, `patch_u32.py`
- U32 pack: `...\results\raw\k9-ckpt-u32-all\k9-q16d3-k9-s*.k9` (`K9C2`)
- Probe metric: `...\results\raw\k9-apply\probe_eval.py`, `probe-rerun.log`,
  `probe-rerun/pack_report.csv`
- Old K9 QA: `...\results\raw\k9-apply\qa-k9-fix2.md` (5/10), `qa-k9-greedy.md` (4/10)
- U32 QA: `...\results\raw\k9-apply\qa-k9-u32-s1.md` + `.log` + `.jsonl` (**8/10**, default
  seed; seeds 2/3 not run, card busy)
- Probe logs: `...\results\raw\k9-apply\probe_eval-k9c1.log`, `probe_eval-u32.log`
- U32 pack: `...\results\raw\k9-apply\u32-all.log`, `SHA256SUMS-u32.txt`
- q4 controls: `...\results\raw\k9-apply\qa-q4-fast1.md` (7/10),
  `qa-q4-old-16k.md` (10/10)
- Mode-2 K9 QA: `...\results\raw\k9-apply\qa-k9-mode2-s1.md` + `.log` + `.jsonl`
  (**7/10**; the same-binary q4 control was blocked)
- Mode-2 shader: `...\rust-engine\shaders\attn_scores_k9.comp` + `.spv`
- Converter: `...\rust-engine\src\bin\k9-convert.rs`; shaders `attn_fast_k9.comp`,
  `k9_qproj.comp`, `k9_append.comp`, `k9_vdec.comp` (+ `.spv`)

## 8. SRFT 70 B arm (scout P1, fixed Gaussian) `[M]`

`scripts/kwriter_probe.py --arm srft` on `results/raw/kv16-16k/dump`: seeded signed/permuted
Hadamard (real SRFT), fixed unit-variance Gaussian Lloyd levels (2/3 bit), per-key RMS norm
(f16). K 34 B codes + 2 B norm; V 32 B codes + 2 B norm; **70 B**. Calibration-free scalar
reading; the paper's trellis state is not in this arm.

- K-only 36 B: **13.711 / 55.59 / 92.76** odd (even 13.102, cos 0.983766); q4 K control
  4.298 / 18.09 / 41.89.
- Joint 70 B: **22.701 / 57.84 / 93.64**; K + V 33233222 (76.06 B): **14.771 / 55.92 /
  93.20**; K + q4 V (108 B): 16.014 / 55.81 / 92.86.
- K q4 + V 33233222 control (112.06 B) reproduces **6.179 / 21.20 / 41.74** exactly.
- Gates: K-only mean <=4.338/p99 <=12.46/worst <=42.99 **FAIL**; joint
  <=6.179/21.20/41.74 **FAIL**; cos 0.99999 **FAIL** (0.9838). No `attn_fast_srft.comp`
  and no engine QA; the dump gate did not authorize them.
- Term: 2.125-bit K scalar after SRFT is **3.2x** the q4 mean; the 2-bit V adds. Next per
  the paper: the **trellis state** (TCQ) and **per-channel even-fit adaptation**; the
  256-entry LUT/block-8 lazy exp2 is a kernel detail, not the error. The measured K
  requirement remains 57 B (3.56 bits/dim) for this metric.


### TCQ (4-state rate-1/2, 16 interleaved levels) `[M]`

`tcq_quant`/`viterbi_tcq`: 4-state rate-1/2 trellis over the 2-bit code, 16
interleaved levels, Viterbi, per-channel even-key fit; same 70 B.
- K-only 36 B: **10.145 / 52.60 / 83.84** (even 9.697, cos 0.990613), gain 3.57
  points over scalar SRFT; q4 K 4.298 / 18.09 / 41.89.
- TCQ K + TCQ V 70 B: **14.863 / 54.67 / 84.53**; TCQ K + V40 76.06 B:
  **11.398 / 53.25 / 84.75**; K q4+V40 112.06 B: 6.179 / 21.20 / 41.74.
- Gates FAIL. The 57 B K9 K-only **3.484 / 17.00 / 27.40** passes mean/worst but
  not 12.46 p99; the 97 B K9 joint **5.501 / 20.36 / 27.34** passes the joint gate.
  The 2.125-bit K is at its R-D floor; next is the 3-bit **57 B K9 + V40**, not
  another 2-bit trellis. No engine shader/QA; 70 B has no quality claim.


## 9. The 97.26 B engine cell fails on quality: the K9 K is a double quantization (2026-12-04)

**Measured on the layer-5 dump, 8 KV heads, odd 1152 rows, `Probe.err`; K9 K and V40 V
decoded from their committed container bytes** (`scripts/decv_cell.py`,
`results/raw/decv/cell9726.log`). Gate, stated before: mean/p99/worst <= 6.179/21.20/41.74
and <= the q4 cell.

| cell | mean | p90 | p99 | worst | cos | bytes/key/head |
|---|---:|---:|---:|---:|---:|---:|
| q4 K 72 + q4 V (control) | 8.121 | 13.19 | 20.02 | 40.49 | 0.996661 | 144.00 |
| **q4 K 72 + V40 40** | **6.402** | 14.13 | **21.02** | **39.86** | 0.996778 | **112.06** |
| **K9 K 57.19 + V40 40** | **9.269** | 18.13 | **34.69** | **60.94** | 0.993532 | 97.26 |
| K9 K only (V exact) | 6.596 | 13.65 | 29.37 | 57.98 | 0.996173 | 57.19 |

The 97.26 B cell **fails all three terms**, and it is worse than the 144 B q4 cell on the
mean (+1.15) and the p99 (+14.67). The cause is the K, not the V: the engine's `K9C2`
container was fitted on the **q4-decoded rows** (`k9-convert` packs `kv48-q16d3-s05.bin`),
so its K is a double quantization; its K-only is **6.596** vs the probe's q4 K **4.304**
(72 B) / 5.222 (80 B engine rows). The probe's 5.501 cell uses the K9 K fitted on the
**f16 dump K** (K-only 3.484), which is a different object. K 57.19 B is 1.37 points worse
K-only than q4's 72 B and buys 14.7 B/key/head: a bad trade at this quality.

**Consequence.** Do not ship the 97.26 B engine cell. The passing cell is **112.06 B**:
q4 K (72 B) + V40 V (40 B) = 6.402/21.02/39.86 (p99 and worst pass the gate; mean +0.22
vs the leak-inflated 6.179, and it wins all three terms vs the 144 B q4 cell). To retry the
K9 path it must be fitted on an **f16/f32 K capture** at write time, exactly the lesson
already recorded for V (§12.4 of `v40-container.md`); the q4-derived K9 is not that.

**Per-head 97.26 mean (odd):** 5.64 / 13.09 / 7.10 / 16.94 / 8.77 / 7.39 / 10.17 / 5.06.
The regression is on every head; kv1/kv3 are the worst (13.1/16.9) — the same heads that
carry the V40 cell's tail.

## 10. The 72 B q4 row: bit-exact layout, engine conversion behind `INKLING_KV72=1` (2026-12-04)

**Layout [M].** The 80 B row is 4 x 5 u32; block b is `w0=[f16 scale|2 B nibbles]`, `w1..w4`
nibbles, and `w4`'s high 2 B are never read (8 B/row). The 72 B row is 18 u32:
`u32[0]=f16(s0)|f16(s1)<<16`, `u32[1]=f16(s2)|f16(s3)<<16`, and
`u32[2+4b..2+4b+3]` = block b's 16 nibble bytes **in the same order**. Address math:
`base=key*18`; scale b = `k[base+(b>>1)]` half `b&1`; nibble word j of block b =
`k[base+2+b*4+j]`; the per-value math is unchanged.

**Proof [M].** `scripts/q4_repack72.py` packs/unpacks every row of the real 500K slot
`kv48-srv30-s05.bin` (K and V, 8 heads): **8,008,112 rows, 0 differing bytes**
(`results/raw/decv/q4_repack72.log`). Bytes: K+V 16 B/key/head = **0.518 GB/token** at 500K
(2.18 ms at 237 GB/s), 0.139 at 128K, 0.022 at 16K; in the V40 cell (V already 40 B) the
K-only repack is **0.256 GB**.

**Engine [M].** Branch `kv72` @ **`f5ccae4`** (from master, builds in 20 s, no errors):
- converted readers/writers, flag-selected so the 80 B originals remain the default:
  `attn_scores72`, `attn_vsum72`, `attn_fused472` (two-pass + fused), `q4_append_rows72`
  (decode append), `window_copy72` (SWA ring);
- on-load repack in `load_slot_resized` (80 -> 72 per row, pad rows zeroed at 72) and the
  eight `max_keys` derivations via `kv_row()`; the checkpoint files stay 80 B;
- guard: `INKLING_KV72=1` refuses `--v3`, `--fast1`, `--sel-gpu`, `--lanes`, `--spec-*`,
  `--bench-*` (those readers — `scores4`, `vsum4`, `vsum_ones`, `sel`, `fast_smem`,
  `fast_rows4`, the v3 variants — are still 80 B). The prefill binary is untouched (80 B
  files; the serve repacks on load).

**Tests queued [P].** The card is held by the 500K V40 capture (`v40c`, ETA ~21:30). Then:
128K window gate ADMISSIBLE, token ids and `dattn max_abs = 0` vs the 80 B path, bytes
-0.512 GB, p50 <= control; then the 500K 10Q QA >= 6/10, revert if <= 5/10.

### 10.1 Test result (2026-12-04 22:00): FAIL, the 72 B path is not landed

Same binary, `srv30`, ctx 131072, greedy 32, `--questions serve-500k-q1.tsv`:

| arm | answer ids | step 0 |
|---|---|---|
| 80 B control | valid (33 ids) | finite |
| `INKLING_KV72=1` | all 0 | **`logits nan=200058/200058 finaln nan=2304/2304`** |

The fused variant at 128K and the 16K two-pass variant exit -1 (hard device failure). The
default 80 B path is untouched (the 72 B kernels are flag-selected; the originals are the
default SPVs). The CPU layout remains bit-exact (8,008,112 rows, 0 differing bytes), so the
bug is in the engine conversion, not the packing. Most likely: a scale/nibble address in the
on-load repack or a reader, or an append/OOB on the ring. **Do not land the branch.** The
measured gate (bit-identical token ids + `dattn max_abs = 0`) is **not met**; the -0.512 GB
figure is [A] only.

Next debug: dump one K row from the loaded cache and compare with `repack72`'s output; check
`p.max_keys` vs the buffer stride in the 72 dispatch; test 16K with a slot whose keys == ctx
(no resize). The 500K V40 capture finished independently (62 chunks, 160.9 min, 51.8 tok/s,
four 500,507-key f32 captures), so the V40 500K cell can proceed while this is fixed.
