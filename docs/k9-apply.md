# K9 apply: worktree, build, converter, 16K checkpoint, QA command

**Labels.** `[M]` measured (CPU), `[P]` projected, `[A]` design/assumption.
Main tree `C:\Users\kiash\inkling-500k` is **not modified** by this work except this
document; all code changes live in the worktree below.

## 1. Worktree

- Path: `C:\Users\kiash\inkling-500k-wt\k9`
- Branch: `k9-apply`, based on `master` @ `44ae3a2` (v3 window, F16 control, early-EOS,
  spec path and patch B present `[M]`).
- Applied patch: `results/raw/k9-apply/k9-engine.diff` (1201 lines) — the design diff was
  corrupt (a hunk count), so the K9 read path was implemented directly in the worktree and
  the real diff was regenerated from `git diff`; it includes the binary `.spv` files.
- Files added: `rust-engine/shaders/attn_fast_k9.comp` + `.spv`,
  `shaders/k9_qproj.comp` + `.spv`, `shaders/k9_vdec.comp` + `.spv`,
  `rust-engine/src/bin/k9-convert.rs`. Files changed: `rust-engine/Cargo.toml`
  (`[[bin]] k9-convert`), `src/bin/prefill-chain.rs` (K9Bufs + LayerGpu field + append-free
  read path), `src/bin/serve-500k.rs` (K9 load, qproj/attn/combine/vdec dispatch,
  `--ckpt-tag *-k9` suffix).

## 2. Build (O2) `[M]`

```
cd C:\Users\kiash\inkling-500k-wt\k9\rust-engine
$env:CARGO_TARGET_DIR = "target-sub-k9"
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL = "2"
cargo build --release --bin serve-500k --bin k9-convert
```
Result: **both binaries built, 0 errors** (serve-500k rebuilt 11:47 with the append path), 95 warnings (pre-existing style /
`mem::forget`). `target-sub-k9/release/serve-500k.exe` 2,903,040 B,
`k9-convert.exe` 353,280 B. The K9 shaders compile with
`glslc --target-env=vulkan1.3 -O` (SPIR-V 1.3 for the subgroup ops).

## 3. Converter `k9-convert` and the 16K checkpoint `[M]`

```
k9-convert.exe --dir C:\Users\kiash\inkling-500k\results\raw\prefill-chain `
  --tag q16d1 --out-tag q16d1-k9 --out-dir ..\results\raw\k9-ckpt `
  --slot 5 --verify        # then --slot 11, 17, 23
```
The 16K checkpoint `q16d1` has 4 global (32,768-key) slots `s05/s11/s17/s23`; the other
44 slots are SWA (1024 keys) and stay q4. Each global slot packs to one `.k9` file with
K **57.10 B/key/head** (codes 48 + levels + signs 8 + norm 1), V **40.00 B/key/head**
(33233222 codes), total **97.10 B** `[M]`. The converter verifier decodes **every key**
from the written file and compares to the q4 source:

| slot | Kbase mean/max | Keff mean/max | V mean/max | K B | V B | total |
|---|---|---|---|---|---|---|
| s05 | 0.150 / 8.75 | **0.114 / 3.74** | 0.085 / 7.46 | 57.103 | 40.000 | 97.103 |
| s11 | 0.147 / 4.90 | **0.109 / 4.04** | 0.098 / 8.95 | 57.102 | 40.000 | 97.102 |
| s17 | 0.160 / 3.60 | **0.119 / 2.79** | 0.090 / 6.87 | 57.101 | 40.000 | 97.101 |
| s23 | 0.142 / 5.12 | **0.106 / 2.65** | 0.098 / 9.56 | 57.105 | 40.000 | 97.105 |

(`max` is over all 32768x8x128 elements; the V max is a ring-outlier key, the mean is
0.09. The K base is a re-quantisation of the q4 decode, not of f16: the q4 source itself
is ~2-3 off f16, so K9-vs-f16 is q4-vs-f16 plus this 0.11 `[A]`.) The K sketch cuts the
K error 24% mean / 2.3x max; `cos 0.94` at the diagnostic key.

Calibration is per-layer and self-contained: K PCA basis (eig of the q4-decoded K
covariance), per-channel 0-5-bit Lloyd levels by greedy at 384 bits/head (min 1 bit),
residual RaBitQ on the top-32 residual PCA channels with a p99.9 norm scale; V per-channel
2/3-bit Lloyd + a 129x128 per-head decoder. This is **not** the query-weighted `C+alpha M`
map of the probe (the converter has no query capture), so the dump cell's 5.501 is not
claimed for this checkpoint `[A]`.

Checkpoint dir for the QA: `C:\Users\kiash\inkling-500k-wt\k9\results\raw\qa-q16d1-k9`
(46 hardlinked `kv48-q16d1-*.bin` + 4 `k9-q16d1-k9-s{05,11,17,23}.k9`, 315.7 MB `[M]`).
The engine loads the q4 tag `q16d1` from the same dir via the `-k9` suffix strip.

## 4. The 16K QA command (do not run while the GPU is on the 500K prefill) `[A]`

`--fast1` selects `attn_mode == 1`, the only mode the K9 dispatch replaces. The 10-question
fixture is `fixtures/qa-gt16k.tsv` / `.json` (served from `qa-gt16k-serve.tsv`), gate 9/10.

```powershell
cd C:\Users\kiash\inkling-500k-wt\k9\rust-engine
$env:INKLING_K9 = "1"
foreach ($seed in 1,2,3) {
  .\target-sub-k9\release\serve-500k.exe `
    C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
    --ckpt-dir ..\results\raw\qa-q16d1-k9 --ckpt-tag q16d1-k9 --ctx 16384 `
    --questions C:\Users\kiash\inkling-500k\fixtures\qa-gt16k-serve.tsv `
    --plan C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt `
    --decode 256 --temp 0 --seed $seed --fast1 `
    --jsonl ..\results\raw\k9-apply\qa-seed$seed.jsonl `
    --out ..\results\raw\k9-apply\qa-seed$seed.md
}
```

Score each seed (`docs/qa-groundtruth.md`):

```powershell
foreach ($seed in 1,2,3) {
  python C:\Users\kiash\inkling-500k\scripts\qa-groundtruth.py `
    --fixture C:\Users\kiash\inkling-500k\fixtures\qa-gt16k.json `
    --transcript ..\results\raw\k9-apply\qa-seed$seed.md --gate 10
}
```

**Drop-in gate:** >= 9/10 correct per seed, all three seeds; and `watch` the K9 load lines
(`k9 layer ..: 32768 keys`) plus the first-token logits against the q4 control at 16K.

## 5. K9 append path `[M]`/`[A]`

**Implemented (GPU shader).** `k9_append.comp` runs one 128-lane workgroup per
(token, KV head), dispatched from `LayerGpu::append` right after `p_append_k` and before
the barrier, for both the prefill (`ring = 0`) and serve (`ring = 1`) appends, when
`self.k9` is present. It reproduces the converter's encode exactly:

1. `y = P k` (the 128x128 PCA map, f32);
2. per channel `c`: `g = geom[h*128+c]`, nearest of the stored `2^b` levels at
   `levels[lvoff[h] + (g>>17) ..]`, and the `b` code bits are written into the key's
   3072-bit stream at `key*3072 + (g & 0xFFF)` with `atomicAnd`/`atomicOr` (the stream is
   fully partitioned over the 128 channels, so no read-modify-write race is lost);
3. residual `r = y - level`; `n = ||r[top32]||` over the 32-wide subgroup, u8 norm,
   `nd = u8/255*nscale`, `y2 = S (r/nd)`, 4-level SQ per sketch dim, 2-bit signs in
   `signs[key*64 + h*8]`;
4. V: per channel nearest of the `2^vb` levels, packed into the 320 B V stream at
   `key*2560 + vofs + c*vb` with the same atomics.

The SWA layers, the default score-plane mode (2) and the q4 two-pass path are untouched;
`--fast1`/`INKLING_K9` are the only switches.

**Verification.** `k9-convert --self-check` mirrors the shader in f32 on the real 16K
slot (1024 rows, every 257th): **max |append decode - converter decode| = 0.00000 K units,
0 norm mismatches**, max per-channel level step 10.11 (the top PCA channel; the typical
step is far smaller) `[M]`. The append reads `P`, `geom`, `levels`, `lvoff`, `top`, `S`,
`SQ`, `nscale` from the same `.k9` file the decoder uses, so the decoder state is shared
by construction — the self-check asserts the encode, not a refit. The shader compiles with
`glslc --target-env=vulkan1.3` (SPIR-V 1.3); it is **not GPU-run here** (the GPU is on the
500K prefill), so the first QA run is also the append's first end-to-end test `[A]`.

**QA command (unchanged, now valid).** The exact drop-in:

```powershell
cd C:\Users\kiash\inkling-500k-wt\k9\rust-engine
$env:INKLING_K9 = "1"
foreach ($seed in 1,2,3) {
  .\target-sub-k9\release\serve-500k.exe `
    C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
    --ckpt-dir ..\results\raw\qa-q16d1-k9 --ckpt-tag q16d1-k9 --ctx 16384 `
    --questions C:\Users\kiash\inkling-500k\fixtures\qa-gt16k-serve.tsv `
    --plan C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt `
    --decode 256 --temp 0 --seed $seed --fast1 `
    --jsonl ..\results\raw\k9-apply\qa-seed$seed.jsonl `
    --out ..\results\raw\k9-apply\qa-seed$seed.md
  python C:\Users\kiash\inkling-500k\scripts\qa-groundtruth.py `
    --fixture C:\Users\kiash\inkling-500k\fixtures\qa-gt16k.json `
    --transcript ..\results\raw\k9-apply\qa-seed$seed.md --gate 10
}
```

Gate **>= 9/10 per seed**, all three seeds. The q4 control arm remains the reference
(16K two-pass 10/10, `docs/what-worked-what-didnt.md`).

**What is still not verified.** The GPU append has not been executed; its first run must
show the same `self-check`-equivalent equality (a 16K `--check-only` plus the q4-vs-K9
first-token logits is the intended check). The self-check's 0.0 is the f32 mirror vs the
converter, not the GPU. If the GPU atomics or the ring wrap misbehave, the QA will show
it as a quality drop, not a build failure.

## 6. Files

- Worktree diff: `C:\Users\kiash\inkling-500k-wt\k9\results\raw\k9-apply\k9-engine.diff`
- Converter log: `...\results\raw\k9-apply\convert.log`
- Append self-check: `...\results\raw\k9-apply\selfcheck.log` (max 0.00000, 0 norm mismatches)
- Append shader: `...\rust-engine\shaders\k9_append.comp` + `.spv`
- Packed slots: `...\results\raw\k9-ckpt\k9-q16d1-k9-s*.k9`
- QA checkpoint: `...\results\raw\qa-q16d1-k9\`
- Converter source: `...\rust-engine\src\bin\k9-convert.rs`
