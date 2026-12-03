# v2fix: the bit-exact v2 prefill, built and gated

Status 2026-12-03 14:00: **worktree built, shaders compiled and validated, CPU
self-tests pass, no GPU run.** The card is owned by the K9 debug this window; the
commands below are to be run when it is free. CPU-only work only; no Vulkan
binary was executed.

Context: `docs/quality-500k.md` (commit `058f074`) shows the v2 prefill's
`DEQ=1` nibble-space dot + cross-lane bias reduction change the trajectory
(16K QA 5/10 vs the old 10/10). The fix is to keep the v2 schedule but restore
v1's arithmetic exactly: `DEQ=0` + a serial lane-0 bias (`BIAS_SERIAL=1`).

## 1. Worktree

| | |
|---|---|
| path | `C:\Users\kiash\inkling-500k-wt\v2fix` |
| branch | `v2fix` |
| base | `058f074` (master, the quality-500k commit) |
| commit | `8a17a44` |
| main tree | untouched (`git status --short rust-engine/` empty) |

Patch: `results/raw/v2fix/v2-bitexact-qpt4.patch` (9,136 B), applies cleanly to
main at `058f074` with `git apply --check`. It touches four files:

1. `rust-engine/shaders/attn_prefill2.comp` - `BIAS_SERIAL` switch and the
   `BIAS_TERM` macro;
2. `rust-engine/src/bin/prefill-chain.rs` - `ATTN2X_SPV` and the
   `INKLING_ATTN_V2=2` selection;
3. `rust-engine/src/bin/prefill-attn2.rs` - a `q4d0s` bench variant;
4. `scripts/bench-prefill-attn2.ps1` - compiles that variant.

**Correction to the previous patch.** `results/raw/quality-500k/v2-bitexact.patch`
(commit `058f074`) compiled `q4d0s` with `-DQPT=2` (BQ=32), which is **not** the
engine's v2 shape: `attn_prefill2_q4d1.spv` is `-DQPT=4` (BQ=64). It also used a
runtime `if` that changed the generated code even when the switch was 0. This
worktree fixes both: the kernel is QPT=4/BK=64, and the switch is preprocessor-
gated so the off build is the old build. Do not apply the old patch.

## 2. Inertness proof

The patched shader with `BIAS_SERIAL=0` must reproduce the shipped kernels
exactly. It does, byte for byte:

| build | MD5 | checked-in | |
|---|---|---|---|
| `-DQPT=4 -DDEQ=1 -DBIAS_SERIAL=0` | `290DAF833E36940A1779170EA4BC7250` | `attn_prefill2_q4d1.spv` | **identical** |
| `-DQPT=4 -DDEQ=0 -DBIAS_SERIAL=0` | `CE5EE46AD204F71D274C0B8F2E9E5DA2` | `attn_prefill2_q4d0.spv` | **identical** |

So `INKLING_ATTN_V2=1` and the old kernel are unchanged by the patch; only the
new `=2` path differs.

The q4d0s kernel itself:

```
glslc --target-env=vulkan1.3 -O -DWG=256 -DQPT=4 -DBK=64 -DDEQ=0 -DBIAS_SERIAL=1 \
  rust-engine/shaders/attn_prefill2.comp -o rust-engine/shaders/attn_prefill2_q4d0s.spv
```

34,760 B, MD5 `7ACC142802B7DF89F61C4638E7989083`, `spirv-val` OK, rebuild is
deterministic. The 48-byte probe from the SPV is present in
`prefill-chain.exe`, so the `=2` pipe is embedded.

## 3. Build

```
cd C:\Users\kiash\inkling-500k-wt\v2fix\rust-engine
$env:CARGO_TARGET_DIR = 'target-sub-v2fix'
cargo build --release --bin serve-500k --bin prefill-chain --bin prefill-attn2
```

`[profile.release] opt-level = 2` (the repo's O2): **31.29 s** for
`serve-500k` + `prefill-chain` on the cold `target-sub-v2fix`, then **18.69 s**
incremental for all three after the shader/variant edit; no errors (warnings
only). Binaries:

| binary | bytes |
|---|---:|
| `target-sub-v2fix/release/serve-500k.exe` | 2,901,504 |
| `target-sub-v2fix/release/prefill-chain.exe` | 1,623,040 |
| `target-sub-v2fix/release/prefill-attn2.exe` | 733,184 |

CPU checks that ran during the build/validation (no device): the bench's
`--cpu-selftest` passed (segment proof over 924,831,972 (query,key) pairs; 16-lane
dim map exact; nibble dot 0.0; bias scale fold 3.23e-8), and the `--plan` output
shows `q4d0s` at BQ=64, grid (24,256,1), 475.2 GB issued at 475k - the same
geometry as the old kernel and q4d0.

## 4. Command A - the 16K QA (fresh q16d4, 3 seeds)

Run from the worktree's `rust-engine`. `INKLING_ATTN_V2=2` selects q4d0s; the
fixtures and the model stay in the main tree (the worktree does not carry the
8 GB GGUF or the generated `.ids`/`.tsv`).

```
$wt   = 'C:\Users\kiash\inkling-500k-wt\v2fix'
$main = 'C:\Users\kiash\inkling-500k'
cd "$wt\rust-engine"
$env:INKLING_ATTN_V2 = '2'
$env:CARGO_TARGET_DIR = 'target-sub-v2fix'
New-Item -ItemType Directory -Force "$wt\results\raw\v2fix" | Out-Null

# 1) fresh 16K prefill -> kv48-q16d4-* in the worktree's results dir
.\target-sub-v2fix\release\prefill-chain.exe `
  "$main\models\Inkling-2-Mini-UD-IQ2_XXS.gguf" `
  --ctx 16384 --visits48 --ckpt-tag q16d4 `
  --ids "$main\fixtures\prompt-500k.ids"

# 2) the 10-question QA at the three seeds (the first is the historical one)
foreach ($seed in '11400714819323198485','13249961062380153450','2611923443488327891') {
  .\target-sub-v2fix\release\serve-500k.exe `
    "$main\models\Inkling-2-Mini-UD-IQ2_XXS.gguf" `
    --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag q16d4 --ctx 16384 `
    --questions "$main\fixtures\qa-gt16k-serve.tsv" `
    --plan "$main\fixtures\serve-500k-expert-plan.txt" `
    --decode 320 --temp 0.6 --top-p 1.0 --seed $seed `
    --out "$wt\results\raw\v2fix\qa16k-q4d0s-$seed.md"

  & "$main\.venv-scraper\Scripts\python.exe" "$main\scripts\qa-groundtruth.py" `
    --answers "$wt\results\raw\v2fix\qa16k-q4d0s-$seed.md" `
    --fixture "$main\fixtures\qa-gt16k.json" --gate 10
}
```

Cost: the 16K prefill is one chunk (50-52 s GPU, 62-64 s wall in the
q16d2/q16d3 logs), and each 10-question QA is ~192 s of decode (sum of the
q16d3 transcript's per-question `decode` lines) plus ~15 s load and ~2 s TTFT
per question, so **~15 min of card time for all three seeds**. The checkpoint is
227 MB in the worktree.

Reference: `q16d3` (old kernel, current tree) scored **10/10** at seed 1 with
`qa-q4-old-16k.md`; `q16d2` (v2 q4d1) scored **5/10**. The gate is the same
fixture and scorer.

## 5. Command B - the 475K A/B

```
cd "$wt\rust-engine"
.\target-sub-v2fix\release\prefill-attn2.exe --shapes 475k --reps 1 --variants old,q4d0s
```

This is the one-global-layer bench (synthetic q4 KV in the engine layout, the
real relative-bias contract, M=16,384 at q0=475,136, 491,520 keys) that produced
45,051.6 ms for q4d1, 47,209.7 ms for q4d0 and 59,269.1 ms for the old kernel.
It runs its CPU self-test first and refuses the device while a `.gpu-owner-*`
marker exists (the `-Run` guard in the PS wrapper; the raw exe does not check).

Read the `q4d0s` row: `ms`, `cos`, `max_abs` (vs the old-kernel reference).

## 6. Pre-registered rule

Stated before any GPU number exists. R0 is already met (build + shader + CPU
checks).

| gate | condition | meaning |
|---|---|---|
| **R0** | builds, `spirv-val` OK, CPU self-test PASS | met |
| **R1** | 475K `q4d0s` **max_abs <= 4.17e-7** (target 0.0) | the arithmetic is v1's, or within q4d0's measured value |
| **R2** | 475K `q4d0s` **ms <= 51,000** (target 47,200-48,500) | >=1.16x over the old 59,269 ms; q4d0 is 47,210 |
| **R3** | 16K q16d4 QA **>=9/10 on each of the 3 seeds**; seed 1 is the primary | the 16K gate is the project's fixed-seed gate |
| **R4** | 500K q4d0s prefill + k01-k10 **>=6/10** (needs the old `srv30` k-set baseline) | the 500K half, after the next cold prefill |

Decision:

- **R1 + R2 + R3 with seed 1 = 10/10 -> ship `=2`.** The q4d0s prefill is the
  old numbers at 1.26-1.33x; use it for the next 500K prefill and keep `=2` as
  the opt-in (default stays old, `=1` stays the 5/10 trajectory).
- **R1 + R2 + R3 with seed 1 = 9/10** (no seed below 9, 3-seed total >= 28/30):
  this is *at* plan-50's fixed-seed gate, one point under the old 10/10. The
  speed is worth it **only if R4 also holds at >=6/10**: it saves ~28-31 min on
  a cold 500K prefill (151.7 min measured old; 136.5 min attention / 1.256 +
  15.2 = 123.9 min central projection). If R4 is below 6/10, keep the old
  kernel and record the one-point QA loss as not worth 1.26x.
- **R1 fails (max_abs > 4.17e-7) -> do not ship.** The source is right but the
  compiler's FMA order is not; the next fix is a bitwise FMA-order check
  (`spirv-dis` on the q4d0s dot block vs `attn_prefill_64.spv`), not more QA
  seeds.
- **R2 fails (ms > 51,000) -> keep v2 off.** R1 alone is not enough to justify
  the maintenance.
- **R3 fails on any seed (<9) -> do not ship**, regardless of R4.

If R1 is exactly 0.0, R3 should be exactly the old result (10/10) because the
kernel numbers are the old numbers; a 9/10 in that case is a harness
difference, not the kernel, and must be explained before any ship.

## 7. Not claimed / next

- No GPU run happened. The 16K 10/10-at-fixed-numbers and 47-48 s are
  **[P]**, not [M], until commands A/B run on an idle card.
- The 500K half (R4) needs the q4d0s 500K cold prefill (~124 min projected) and
  the old `srv30` k-set baseline (zero-prefill, ~500 s). R4 is the product gate.
- If q4d0s is bit-exact, the old `=0` and the new `=2` produce identical
  checkpoints; the only difference is prefill time. That is the point: take the
  schedule, not the rounding.

## 8. Repro

```
git -C C:\Users\kiash\inkling-500k worktree add C:\Users\kiash\inkling-500k-wt\v2fix -b v2fix
git -C C:\Users\kiash\inkling-500k-wt\v2fix apply C:\Users\kiash\inkling-500k\results\raw\v2fix\v2-bitexact-qpt4.patch
glslc --target-env=vulkan1.3 -O -DWG=256 -DQPT=4 -DBK=64 -DDEQ=0 -DBIAS_SERIAL=1 \
  C:\Users\kiash\inkling-500k-wt\v2fix\rust-engine\shaders\attn_prefill2.comp \
  -o C:\Users\kiash\inkling-500k-wt\v2fix\rust-engine\shaders\attn_prefill2_q4d0s.spv
cd C:\Users\kiash\inkling-500k-wt\v2fix\rust-engine
$env:CARGO_TARGET_DIR='target-sub-v2fix'; cargo build --release --bin serve-500k --bin prefill-chain --bin prefill-attn2
```

Artifacts: `results/raw/v2fix/v2-bitexact-qpt4.patch`,
`attn_prefill2_q4d0s.spv`, `attn_prefill2.patched.comp`, `build.log`,
`bench-plan.txt`, `copies/` (the four modified sources).

## 10-line summary

1. Worktree `C:\Users\kiash\inkling-500k-wt\v2fix`, branch `v2fix`, base
   `058f074`, commit `8a17a44`; main sources untouched.
2. Patch `results/raw/v2fix/v2-bitexact-qpt4.patch` (4 files) applies cleanly to
   main; it supersedes the QPT=2 patch in `results/raw/quality-500k/`.
3. The kernel is QPT=4/BK=64/DEQ=0/BIAS_SERIAL=1 -> 34,760 B,
   MD5 `7ACC1428...`, `spirv-val` OK.
4. Inertness proof: with BIAS_SERIAL=0 the patched source rebuilds the checked-in
   q4d1 (`290DAF83...`) and q4d0 (`CE5EE46A...`) byte-identically.
5. Built O2 (`opt-level=2`) with `CARGO_TARGET_DIR=target-sub-v2fix`: 31.29 s
   cold + 18.69 s incremental for serve-500k, prefill-chain, prefill-attn2.
6. CPU self-tests PASS; `--plan` shows q4d0s at BQ=64, grid (24,256), 475.2 GB
   issued at 475k; the SPV probe is embedded in prefill-chain.exe.
7. Command A: prefill `q16d4` with `INKLING_ATTN_V2=2 --ctx 16384 --visits48`
   then 3-seed `serve-500k` + `qa-groundtruth.py`, gate >=9/10 each.
8. Command B: `prefill-attn2 --shapes 475k --reps 1 --variants old,q4d0s`, gate
   max_abs <=4.17e-7 and ms <=51,000.
9. Rule: R1+R2+R3(seed1 10/10) -> ship `=2`; seed1 9/10 -> worth it only if
   R4 (500K k-set >=6/10) holds; any gate fail -> keep v2 off.
10. **Next: run the 475K Command B on an idle card (one-layer, ~1 min) to settle
    R1/R2, then the 16K Command A (3 seeds, ~15 min); no Vulkan binary was run
    here.**
