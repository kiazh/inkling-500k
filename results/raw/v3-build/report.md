# V3 49.8 B V container — build, prefill checkpoint, CPU dequant, engine path

Status: 2026-12-03. CPU tests + one 16K prefill + one 1-question/1-token smoke.
No 500K prefill, no full QA, no commit. The q4 path is still the default.

Raw artifacts (all under `results/raw/v3-build/`):
`v3-test.log`, `v3-test-final.stderr.log`, `check-v3-16k.log`,
`check-q4src-5.log`, `prefill-v3-16k.log`, `convert-v3-16k.log`,
`serve-smoke-v3c.log.err`, `serve-load-v3-16k.log.err`, `v3-test.log`.
Checkpoint: `results/raw/prefill-chain/kv48-v3-16k-s??.{bin,v3}` and
`v3-v3-16k-s??.f32`; tag **v3-16k** (q16d1 and srv30 untouched).

---

## 1. What was delivered

1. **Container** (`rust-engine/src/v3_core.rs`, the CPU reference):
   - `R_h`: 128x128 f16 V-PCA per KV head (row d = eigenvector d), `y = v @ R^T`.
   - base: 32 B/key, 2-bit codes, 4 f16 levels per coord `{-a,-b,+a,+b}*rms+mu`
     (the v3_lm code order), fitted on every 8th key.
   - coord plane: 16 B/key, 2-bit codes on the top-64 residual coords, per-coord
     4-level Lloyd-Max fitted on the fit rows' residual.
   - sparse key plane: 32 B for the top-5% keys by residual norm, a per-coord
     4-level Lloyd-Max fitted on those keys; the key list is u32 and the
     per-2048-key offsets are u32. **819 keys/head at 16,384 keys** (5%).
   - Byte count: 32 + 16 + 0.05*32 = **49.60 B codes** + 0.20 B key list
     + 0.0707 B side at 500,114 keys = **49.87 B/key/head** (the brief's 49.8).
2. **Append / readers**:
   - `v3_append.comp`: one 128-thread workgroup per (token, head), `y = v @ R^T`,
     nearest-of-4 base/plane codes, 12 u32 (48 B) row.
   - `vsum_v3` + `v3_plane` + `vsum_reduce_v3`: 48 B base+coord decode, sparse
     key plane added by a separate per-dim kernel, then `o = o_rot @ R` once per
     output row in the reduce.
   - `attn_fused4_v3` / `attn_fused_reduce_v3` exist for the base+coord decode;
     with `--v3` the fused path is redirected to the two-pass path until the
     fused sparse pass is A/B-validated. The score path is untouched either way.
   - `window_copy_v3.comp`: SWA window copy with a 20-u32 K row and 12-u32 V row;
     the SWA key list is ring-slot indexed and the kernel maps ring slot ->
     compact window position with `window=1`.
3. **Flag**: `--v3` (or `INKLING_V3`) on `serve-500k`; q4 is the default. The
   prefill has `--v3` to capture the f32 pre-quant V (see §3).
4. **CPU dequant test**: `v3-test` (q4 control + three V3 arms + per-key errors).
   The fixed q4 control and the exact-fit arm are **cell-for-cell** the probe:
   `q4 8.1395 / 21.374 / 42.991 (62,11)` and
   `v3 f16 tables 7.0435 / 21.370 / 45.578 (62,11)` (the probe's 7.042 /
   21.363 / 45.619 uses f64 Lloyd levels; the engine stores f16).
5. **Checks**: `v3-convert` builds the `.v3`/side blob; `serve-500k --v3` loads
   it (197.54 MB in 0.7 s) and runs the v3 attention.

---

## 2. The q4 control (harness fixed)

Earlier this session the harness loaded K/V with the **query token** index
instead of the **key** index (`s = (t*NKV+h)*NQ`); only keys 0..95 had V, the
dense rms was 1.0 instead of 0.6487 and the q4 control was 12.5683%. Fixed to
`s = (j*NKV+h)*NQ`. The final log:

```
dense reference: rms|out| 0.6487
q4 joint: mean 8.1395%  cos 0.9966217  p90 13.291  p99 21.374  worst 42.991 (t62,h11)
```

This is the published row (worst 42.990 vs 42.991 is f32 summation in the last
digit). The V3 arms on the same dump:

| arm | V only mean | joint mean | p90 | p99 | worst (t,h) |
|---|---:|---:|---:|---:|---:|
| exact-fit, f64 Lloyd (probe) | 4.821 | **7.0420** | 13.736 | 21.363 | 45.619 (62,11) |
| exact-fit, f16 tables (engine) | 4.822 | **7.0435** | 13.748 | 21.370 | 45.578 (62,11) |
| q4-calibrated side / exact write | 4.946 | 7.1993 | 13.811 | 21.109 | 46.034 (62,11) |
| q4-fit / q4 (post-hoc converter) | 8.321 | **9.9564** | 16.912 | 23.035 | 43.964 (62,11) |

V dequant relative Frobenius vs exact V (unrotated): q4 0.1212,
V3 exact-fit 0.1543, V3 q4-fit 0.1944, q4-cal/exact 0.1549.

The 7.0435 arm is the one implemented. The post-hoc q4 converter is **9.9564**
and is not the QA arm.

---

## 3. The 16K v3 checkpoint (fresh, from the f32 pre-quant V)

The exact-fit side needs the **exact f32 V**, which the q4 checkpoint no longer
contains. The prefill therefore captures the f32 pre-quant V at each append
(`v3_capture.comp`, same key/ring rule as the q4 append), and the container is
fitted/encoded from that capture after the run. This is the only way to
reproduce the exact-fit arm without a second prefill; the q4-encode path is the
9.956 arm.

Exact command (run from `rust-engine/`):

```
.\target\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf ^
  --layers 24 --visits48 --ctx 16384 ^
  --ids ..\fixtures\prompt-500k.ids ^
  --ckpt-tag v3-16k --ckpt-every 8 --no-validate --v3
```

Measured (cold first run, model/disk cold): 202.6 s wall, 80.9 tok/s,
GPU sum 136.1 s. A warm re-run of the same command (the log currently in
`prefill-v3-16k.log`) measured **74.47 s wall, 220.0 tok/s, GPU sum 53.49 s**;
44-slot checkpoint 226.99 MB in 4.13 s, reload 0.37 s, SWA ring boundary PASS.
The cold run's +82 s GPU over the q16d1 54.4 s is the capture + cold I/O; the
warm run is within 1 s of the q16d1 GPU sum, so the capture itself is small
once the gguf is cached. The q4 attention path is unchanged, so the prefill
output is the q16d1 output; the `kv48-v3-16k-s05.bin` K rows are
**byte-identical** to `kv48-q16d1-s05.bin` (checked at keys 0, 1, 100, 1000,
16000 and the first 1000 bytes).

Then (CPU, 31.6 s):

```
.\target\release\v3-convert.exe --dir ..\results\raw\prefill-chain ^
  --tag v3-16k --from-f32
```

This writes `kv48-v3-16k-s??.v3` (32 B header + side/key/offset/plane blob +
48 B V rows) with tag v3-16k. It does **not** touch q16d1 or srv30.

Verification on the layer-5 file (`s05`), decoded from the written bytes:

```
V3 vs f32 capture: relative Frobenius 0.15506 (8 heads, 16,384 keys)
head 0..7: n_keys 16384 n_sel 819 keycap 1088 noff 10
```

The probe's exact-fit V recon is **0.1543**; the q4-source recon on the same
capture is **0.18842** (measured by running the q4 converter on
`kv48-v3-16k-s05.bin --keys 16384` and decoding its `.v3` against the same
capture). The written V therefore matches the exact-fit 7.0435 arm, not the
9.956 arm.

**What is not measured:** the exact 7.042 *attention* number on the q16d1
document. The q16d1 Q rows were not captured, and the 16,160-key probe dump is
a different document: its K at key 0 differs from q16d1's K by 0.39 relative
(decoded q4), so replaying the q16d1 V through the dump's Q/K gives 55% and is
**not** a V3 result. The V-level recon (0.15506 vs 0.1543) is the valid
comparison; the main session's QA measures the output quality.

---

## 4. Engine smoke (16K, 1 question, 1 token)

The first v3 runs found and fixed three dispatch/kernel bugs:

* `v3_append` is one 128-thread WG per (token, head); it was dispatched with the
  q4 append's flat `grid64(m*NKV*4)` grid, so `gl_WorkGroupID.x` ran past the
  token range and read `dvr` out of bounds (device lost). Fixed with
  `append_grid` (serve and prefill).
* the SWA blob's key list is ring-slot indexed (0..1087); the kernel treated it
  as an absolute document key and read `off[7]` from a 3-entry table. Fixed with
  a `window` mode that maps ring slot -> `(slot - start mod 1088)` -> compact
  window position.
* the in-kernel sparse pass in `attn_vsum_v3` produced NaNs even with all
  indices clamped; the base+coord path alone is clean. The sparse plane now runs
  in a separate `v3_plane.comp` kernel (one thread per output dim, one WG per
  (KV head, chunk), weights from the score plane), and the vsum no longer adds
  it. The 2-bit unpack in the shaders also used bits 0..3 for every lane; it
  now uses `2*(dim0&3)` (half the lanes are coords 2 mod 4).

Final smoke command (reduced bank because the desktop held VRAM):

```
set INKLING_BANK_MB=3000
set INKLING_TAIL_SLOTS=4
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf ^
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag v3-16k --ctx 16384 ^
  --v3 --no-wht --plan ..\fixtures\serve-500k-expert-plan.txt ^
  --questions ..\results\raw\v3-build\smoke-q.tsv --decode 1 --think-budget 0 ^
  --temp 0 --out ..\results\raw\v3-build\smoke-v3.txt
```

Result: `serve step0: logits nan=0/200058 finaln nan=0/2304 argmax=11`,
TTFT 15.9 s with the 3 GB/4-tail bank. The q4 baseline q16d1 run on this box
used the full bank; the v3 path adds only the side blob (~9 MB of `v3data`),
so it does not change the bank budget.

---

## 5. Build

`cargo build --release` at `opt-level=3` for `serve-500k` now exceeds this
box's free RAM (`rustc-LLVM ERROR: out of memory`; `Allocation failed`). The
release profile is set to `opt-level = 2` in `rust-engine/Cargo.toml` (46 s
build); override with `CARGO_PROFILE_RELEASE_OPT_LEVEL=3` on a bigger machine.
Built and tested: `serve-500k` (target-serve), `prefill-chain`, `v3-test`,
`v3-convert`. The q4 path is unchanged and is the default.

---

## 6. Files / lines (working tree vs HEAD 75c16d7)

New:
- `rust-engine/src/v3_core.rs` (container fit/encode/decode, 25.9 KB)
- `rust-engine/src/bin/v3-test.rs` (CPU dequant/attention, 25.5 KB)
- `rust-engine/src/bin/v3-convert.rs` (q4 or f32 capture -> .v3, 7.9 KB)
- `rust-engine/shaders/v3_append.comp` + `.spv`
- `rust-engine/shaders/v3_capture.comp` + `.spv`
- `rust-engine/shaders/v3_plane.comp` + `.spv`
- `rust-engine/shaders/attn_vsum_v3.comp` + `.spv`
- `rust-engine/shaders/attn_vsum_reduce_v3.comp` + `.spv`
- `rust-engine/shaders/attn_fused4_v3.comp` + `.spv`
- `rust-engine/shaders/attn_fused_reduce_v3.comp` + `.spv`
- `rust-engine/shaders/window_copy_v3.comp` + `.spv`
- `scripts/v3_q4src.py` (reproduces the q4-source/calibration arms)

Modified (delta since HEAD; the v3 constants/mode/capture are already in HEAD):
- `rust-engine/src/bin/prefill-chain.rs`: +1 line (`V3_PLANE_SPV`); the
  `--v3` store mode, capture buffer/pipe, `append_grid`, SWA window mapping and
  v3 loader were landed earlier in this work.
- `rust-engine/src/bin/serve-500k.rs`: +26/-1 (`v3_plane` pipe/vector, plane
  dispatch, fused->two-pass redirect).
- `rust-engine/Cargo.toml`: not diffed (profile O2 is in HEAD).

Not changed: `attn_scores.comp`, `attn_vsum.comp`, `attn_fused4.comp`,
`q4_append_rows.comp`, `q4_append.comp`, the bias/rel path, the K layout.

---

## 7. Known limitations / next

- The sparse key plane is written only for the **converted document keys**.
  Tokens appended during serve (question/answer) get base+coord only (48 B);
  this is 5% of the cache and is not the measured tail.
- With `--v3`, `--fused` is redirected to the two-pass path; the fused v3
  kernel's in-kernel sparse pass is not used until it is A/B-validated.
- The 500K v3 prefill was **not** run (150 min) and must not be; the 16K
  checkpoint is the QA artifact. A 500K run would need the same `--v3` capture
  (600 MB per global layer at 16K; 2 GB per global layer at 500K) or a streaming
  fit.
- The exact 7.042 attention number on q16d1 is not measured here; the main
  session's QA on `v3-16k` vs `q16d1` is the next measurement.
- The q4 post-hoc converter remains 9.9564 and should not be used for QA.

Reproduce the CPU numbers:

```
cargo run --release --bin v3-test -- --dump ..\results\raw\kv16-16k\dump --out ..\results\raw\v3-build
cargo run --release --bin v3-test -- --check-v3 ..\results\raw\prefill-chain\kv48-v3-16k-s05.v3 --f32 ..\results\raw\prefill-chain\v3-v3-16k-s05.f32 --dump ..\results\raw\kv16-16k\dump
```
