# K9 apply: engine path fixed, 16K QA measured, and the calibration gate

**Labels.** `[M]` measured, `[P]` projected, `[A]` design/assumption.
Main tree `C:\Users\kiash\inkling-500k` is not modified by this work except this document
and the allowed `results/raw/k9-apply/` logs; all engine changes live in the worktree.

## 1. Worktree and build `[M]`

- Worktree: `C:\Users\kiash\inkling-500k-wt\k9`, branch `k9-apply` @ `44ae3a2`.
- Final applied diff: `results/raw/k9-apply/k9-engine.diff` (**1610 lines**, includes the
  seven shader/source fixes below and the binary `.spv` files). Worktree commit
  `4f83d87`; artifact hashes in `results/raw/k9-apply/SHA256SUMS.txt`.
- Build:
  ```
  cd C:\Users\kiash\inkling-500k-wt\k9\rust-engine
  $env:CARGO_TARGET_DIR = "target-sub-k9"
  $env:CARGO_PROFILE_RELEASE_OPT_LEVEL = "2"
  cargo build --release --bin serve-500k --bin k9-convert
  ```
  **0 errors**. `target-sub-k9/release/serve-500k.exe` 2,913,792 B (14:20:46),
  `k9-convert.exe` with the new `--qcheck`. The K9 shaders compile with
  `glslc --target-env=vulkan1.3 -O` (`attn_fast_k9.spv` 13,680 B, `k9_append.spv`
  9,340 B, `k9_qproj.spv` 2,652 B, `k9_vdec.spv` 1,680 B).

## 2. The seven engine-path bugs that made the first QA 1/10 `[M]`

All were fixed in the worktree; the first QA at 13:27 was **1/10** (`qa-k9-old-16k.md`),
the rebuilt one is **5/10** (`qa-k9-fix2.md`).

1. **The main load never loaded the K9 sidecars.** `serve-500k.rs` called
   `load_any(..., &ckpt_tag, ...)` with `ckpt_tag = q16d3-k9` and never called `k9_load`;
   the K9 buffers stayed zero. The strip+K9 load existed only in the `--bench-attn2-early`
   branch. Fix in the main path:
   ```
   let q4_tag = ckpt_tag.strip_suffix("-k9").unwrap_or(ckpt_tag.as_str());
   load_any(&gpu, &chain, &ckpt_dir, q4_tag, ctx)?;
   if k9_serve() { k9_load(&gpu, &mut chain, &ckpt_dir, &ckpt_tag)?; }
   ```
2. **`K9Bufs` was created for SWA layers** (no `.k9` file), so the loader failed on
   `k9-...-s00.k9`. Fix: `k9_serve() && !spec.is_swa`, and `k9_load` skips missing files.
3. **Full-file upload into a smaller ring.** The file has 32,768 rows; the 16K engine ring
   is 16,775. `k9_load` uploaded all 32,768 rows into a 16,775-row buffer. Fix:
   `n_load = n.min(k9.n_keys)`, upload the prefix, and skip the rest of each per-key
   section. The load now prints `k9 layer 5: 16775/32768 keys` (same for 11/17/23).
4. **`signs` and `norms` are byte arrays but were indexed as `uint[]`** in both
   `attn_fast_k9.comp` and `k9_append.comp` (4x offset, out-of-bounds reads/writes during
   question prefill). Fix: word index `>>2`, byte shift `8*(i&3)`; the append writes bytes
   with `atomicAnd`/`atomicOr` so the four heads sharing a word do not clobber each other.
5. **The sketch norm was missing `/255`.** `attn_fast_k9.comp` used
   `n = u8 * nscale` instead of `n = u8/255 * nscale`, a 255x-too-large sketch term.
6. **The V decoder matrix was transposed** in `k9_vdec.comp`:
   `a[(kv*128+c)*128+i]` -> `a[(kv*128+i)*128+c]`, matching the converter's
   `acc = vbias[d] + sum_c vdec[c,d] u[c]`.
7. **The V metadata parser read the file in the wrong order.** The writer interleaves
   `vlevels[h], vdec[h], vbias[h]` per head; `k9_load` read all vlevels, then all vdec,
   then all vbias. The V decoder matrix was loaded from shifted bytes: **29 NaNs and a
   max weight of 63,968** in s05. This was the all-NaN logits cause. Fix: per-head
   interleave in `k9_load`; all four layers now show `vdec 0` non-finite.

The bisect that isolated bug 7 used the `INKLING_K9_MODE` mask in `attn_fast_k9.comp`
(base K / sketch / V / vdec): modes 0, 1, 3, 7 gave `nan=0/200058`; mode 15 (vdec) gave
`nan=200058/200058`. After the per-head parser fix, mode 15 gives `nan=0/200058`.

## 3. Converter, checkpoint, and bytes `[M]`

The q16d3 global-slot repack reproduces the q16d1 numbers exactly (same Kbase/Keff/V on
all four slots), consistent with the global K/V being unchanged and only the SWA/history
state differing `[A]`; the numbers are `[M]`:

| slot | Kbase mean/max | Keff mean/max | V mean/max | K B | V B | total |
|---|---|---|---|---|---|---|
| s05 | 0.150 / 8.75 | **0.114 / 3.74** | 0.085 / 7.46 | 57.103 | 40.000 | 97.103 |
| s11 | 0.147 / 4.90 | **0.109 / 4.04** | 0.098 / 8.95 | 57.102 | 40.000 | 97.102 |
| s17 | 0.160 / 3.60 | **0.119 / 2.79** | 0.090 / 6.87 | 57.101 | 40.000 | 97.101 |
| s23 | 0.142 / 5.12 | **0.106 / 2.65** | 0.098 / 9.56 | 57.105 | 40.000 | 97.105 |

The converter verifier decodes **every key** from the written file and compares to the q4
source. The CPU `--qcheck` on s05 (real rows, deterministic q) gives:
- **K dot** (exact `q.K` vs the engine's `P q` + sketch formula): mean **1.2009**, max
  **4.5205**;
- **V** (exact weighted V vs `vbias + A u`): mean **0.0825**, max **1.2422**.

The K dot error is the container's K quantization error accumulated over 128 dims, not a
math mismatch; the V math is essentially exact. The 97.10 B layout is K 57.10 + V 40.00
(codes 48 + levels + signs 8 + norm 1; V 33233222).

QA checkpoint: `...\results\raw\qa-q16d3-k9` (46 plain `kv48-q16d3-*.bin` hardlinks +
4 `k9-q16d3-k9-s{05,11,17,23}.k9`, 315.7 MB). The engine strips `-k9` to load the q4 rows.

## 4. What the 16K QA actually measures `[M]`

All at 16K, `--fast1`, 10-question `qa-gt16k-serve.tsv`, decode 320, temp 0.6, default
seed unless noted; scored with `scripts/qa-groundtruth.py --fixture qa-gt16k.json`.

| arm | transcript | score | note |
|---|---|---|---|
| q4, default mode 2 | `qa-q4-old-16k.md` | **10/10** | prior reference, no `--fast1` |
| q4, `--fast1` | `qa-q4-fast1.md` | **7/10** | same fast kernel as K9; k02/k08/k10 fail |
| K9, `--fast1`, temp 0.6 | `qa-k9-fix2.md` | **5/10** | k03/k05/k06/k08/k10 fail |
| K9, `--fast1`, greedy | `qa-k9-greedy.md` | **4/10** | k02/k03/k06/k07/k08/k10 fail |

So the fast kernel itself loses 3 of the 10 vs mode 2; K9 loses 2 more. The K9 load lines
are clean (`k9 layer 5: 16775/32768 keys` ...), and the first-token logits are
`nan=0/200058, finaln 0/2304` on every question.

**The remaining gap is calibration, not a shader crash.** The real attention-output error
on layer 5 (first K9 global layer) was measured on **32 sampled qdump tokens × 24 heads =
768 query/head pairs** over all 16,384 keys, exact q4 K/V vs the current K9 decode:
**62.272% mean, p90 110.853, p99 142.616, worst 177.491, cos 0.742294** (`attn_err.py`,
`attn_err_layer5.npy`). The probe's same metric on its query-weighted K9 is **5.501%**
(mean), p90 12.46, p99 20.36, worst 27.34, at **97.257 B**, reproduced here with
`scripts/k9_pack.py` on `results/raw/kv16-16k/dump` (`probe-rerun.log`,
`probe-rerun/pack_report.csv`) `[M]`.

The cause is the converter's **self-contained, unweighted** calibration: PCA of the K
covariance, bit allocation by residual variance, sketch on the top-32 residual PCA channels.
The probe's 5.501 is `P = eig(C_norm + alpha*M)` with the **softmax-sensitivity query
metric** `M = sum_r alpha_r q_r q_r^T`, bit allocation weighted by `diag(P M P^T)`, and the
top-32 query basis `U32` in the sketch. That is the next method, and the 16K qdump now
exists, so it is no longer blocked on query capture.

## 5. Next method (CPU-ready, exact recipe) `[A]`

Port the probe map to `k9-convert.rs`:
1. Load `results/raw/kv16-16k/dump` (layer 5, 96 tokens, 16,160 keys, f16 K/V, 1,025-wide
   bias/index/mask) and `results/raw/sel-fit/qdump-16k-q16d1.bin` (8 visit slots
   `5,11,17,11,17,11,17,23`, 3,863 tokens × 24 heads × 128 f32).
2. Build `M[kv] = sum_r alpha_r q_r q_r^T` with
   `alpha_r = sum_j (w_rj ||V_j - o_r|| / ||o_r||)^2` (`Probe.metric` in
   `scripts/kwriter_probe.py`); use `tok=even` for fit, `odd` for the gate.
3. `P = eig(C_norm + alpha[h] M_norm)`, `alpha = [0.3,0.1,0.3,0.1,0.1,0.1,0.5,0.1]`.
4. Greedy bit allocation at 384 bits/head with
   `gain = (mse[b][d] - mse[b+1][d]) * diag(P M P^T)[d]`.
5. Sketch `U32 = top-32 eig(M)`, `U = P U32` (128x32 f16). Store `U` and `S`; the read
   folds `qsk = qp @ (U S^T)` (32 MACs/score), the append computes `z = r_y @ U` (128x32
   matvec per token/head), and the norm/codes stay the same. This adds the 0.65 B/key/head
   U32 sidecar (all-in 97.907 B at 16K), as in `docs/kwriter.md` §11.4.
6. Re-run `k9-convert --qcheck` and `attn_err.py`; the target is the probe's **5.501%**
   attention error, then the GPU QA below.

The exact failing layer is **5** (the first global K9 layer; visits 5, 11, 17, 23). The
failing term is the base K calibration, not a shader line: the qcheck's K dot error is the
container's K error, and the V error is 0.08. The engine read/append formulas themselves
match the converter.

## 6. The exact 16K QA command (current, 3 seeds) `[A]`

`--fast1` selects `attn_mode == 1`, the only mode the K9 dispatch replaces; the SWA layers
and mode 2 stay q4. The 10-question fixture is `fixtures/qa-gt16k-serve.tsv`; the scorer is
`fixtures/qa-gt16k.json`. The loop below is the staged 3-seed gate form (greedy, temp 0).
The one-seed diagnostic that produced `qa-k9-fix2.md` used the same command with
`--temp 0.6` (default seed) — that is the 5/10 arm:

```powershell
cd C:\Users\kiash\inkling-500k-wt\k9\rust-engine
$env:INKLING_K9 = "1"
foreach ($seed in 1,2,3) {
  .\target-sub-k9\release\serve-500k.exe `
    C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
    --ckpt-dir ..\results\raw\qa-q16d3-k9 --ckpt-tag q16d3-k9 --ctx 16384 `
    --questions C:\Users\kiash\inkling-500k\fixtures\qa-gt16k-serve.tsv `
    --plan C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt `
    --decode 320 --temp 0 --seed $seed --fast1 --skip-fast-check `
    --jsonl ..\results\raw\k9-apply\qa-seed$seed.jsonl `
    --out ..\results\raw\k9-apply\qa-seed$seed.md
  python C:\Users\kiash\inkling-500k\scripts\qa-groundtruth.py `
    --fixture C:\Users\kiash\inkling-500k\fixtures\qa-gt16k.json `
    --transcript ..\results\raw\k9-apply\qa-seed$seed.md --gate 10
}
```

Gate **>=9/10 per seed**, all three. Same-mode control (q4, no `INKLING_K9`):
`--ckpt-dir C:\Users\kiash\inkling-500k\results\raw\prefill-chain --ckpt-tag q16d3
--decode 320 --temp 0.6 --fast1 --skip-fast-check` (this measured **7/10**; the default
mode-2 q4 reference is **10/10**). Do not run while another GPU job is alive (the v40
`serve-500k` PID 4656 was running during the greedy pass; no process was killed).

## 7. Files

- Final diff: `...\results\raw\k9-apply\k9-engine.diff`
- K9 QA (5/10, temp 0.6): `...\results\raw\k9-apply\qa-k9-fix2.md` + `.log` + `.jsonl`
- K9 greedy (4/10): `...\results\raw\k9-apply\qa-k9-greedy.md`
- q4 fast1 (7/10): `...\results\raw\k9-apply\qa-q4-fast1.md`
- CPU qcheck: `...\results\raw\k9-apply\qcheck-s05.log`
- Real attention error: `...\results\raw\k9-apply\attn_err.py`, `attn_err_layer5.npy`
- Probe gate rerun: `...\results\raw\k9-apply\probe-rerun.log`, `probe-rerun/`
- Packed slots: `...\results\raw\k9-ckpt-q16d3\k9-q16d3-k9-s*.k9`
- QA checkpoint: `...\results\raw\qa-q16d3-k9\`
- Converter source: `...\rust-engine\src\bin\k9-convert.rs`
- Shaders: `...\rust-engine\shaders\attn_fast_k9.comp`, `k9_qproj.comp`,
  `k9_vdec.comp`, `k9_append.comp` (+ `.spv`)
