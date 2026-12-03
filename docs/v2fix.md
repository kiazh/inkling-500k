# v2fix: q4d0s 16K gate result - keep the old prefill

Status 2026-12-03 18:10: **q16d5 ran; 3 seeds 7/6/7 = 20/30; the 16K gate
fails. Decision: keep the old prefill. The 500K `c31` was not run.** The
historical 10/10 for the old checkpoint is not reproducible on any current
binary; the 16K gate is binary/answer-path dependent (details in §4). No main
sources were touched; all writes are the worktree, `docs/v2fix.md` and
`results/raw/v2fix/`.

## Verdict

1. **q16d5 (q4d0s) scores 7/10, 6/10, 7/10 = 20/30** on the pre-registered
   three seeds (gate >=9/10 each; seed 1 primary) [M, `qa16k-summary.txt`].
   Seed 1 fails k02/k07/k10; seed 2 k01/k06/k08/k10; seed 3 k02/k08/k10.
2. **The same-binary controls do not reproduce the historical 10/10.** The old
   q16d3 checkpoint (files unchanged, mtime 13:13:16) scores **6/10** on the
   v2fix serve, **6/10** on the main 08:38 serve, **6/10** on the
   `target-merged` 11:41 serve, and **6/10** on the K9 16:52 binary. With the baseline answer path
   (`--effort high --think-budget 32`) it is **8/10**, and q16d5 is **7/10** on
   the same flags [M].
3. **The same-binary delta is -1..+1, inside the fixture's +/-1-2 noise.**
   q4d0s is not a demonstrated regression against old, but it is not a pass
   either; the historical 10/10 cannot be used as this binary's reference.
4. **Decision (pre-registered): seed 1 = 7/10 < 9/10 -> keep the old prefill.**
   The 500K `c31` cold prefill (step 2 of the task) was not started because it
   requires seed 1 = 10/10.
5. **The 475K kernel gate still PASSES** [M, `cmd-b.log`]: 46,637.4 ms,
   2.086 TFLOP/s, cos 1.0, max_abs 8.20e-8. The 1.26-1.34x is real, but it
   cannot be taken without a 16K gate that the old passes and the new matches.
6. **At 500K the same-questions comparison is a tie:** old `srv30` 6/10
   [M, `results/raw/quality-500k/srv30-500k-16kfixture.md`] and v2 `c30`
   (q4d1) 6/10 [M, `c30-500k.md`]. No q4d0s 500K run exists; there is no
   evidence of a 500K quality gain to trade against the 16K loss.
7. **The q16d4 340 s was contention, not the 16K shape.** q16d5 (idle-ish)
   is 82.6 s GPU / 119.7 s wall vs old 52.1 / 63.6; the 16K chunk is 1 of 31,
   so it adds at most ~1 min to the 113.4 min cold-start projection.
8. **The pass-slot contract remains fixed and proven**: q16d5 wrote
   `kv48-q16d5-slots.txt`, `--check-ckpt q16d5` found all 20 required slots
   (29.5 MB), and the q4d0s 475K gate is unchanged.

## 1. Worktree and build

| | |
|---|---|
| path | `C:\Users\kiash\inkling-500k-wt\v2fix` |
| branch | `v2fix` |
| commits | `8a17a44` (q4d0s), `595c7f9` (slot contract) |
| base | `058f074`; main sources untouched |
| patches | `v2-bitexact-qpt4.patch`, `slotfix.patch`, `v2fix-full.patch` (applies to `058f074`) |

Built O2 (`opt-level=2`) with `CARGO_TARGET_DIR=target-sub-v2fix`; binaries
`serve-500k.exe` 2,917,888 B, `prefill-chain.exe` 1,636,352 B,
`prefill-attn2.exe` 733,184 B. The kernel `attn_prefill2_q4d0s.spv` is
34,760 B, MD5 `7ACC142802B7DF89F61C4638E7989083`; with `BIAS_SERIAL=0` the
patched source still rebuilds the checked-in q4d1/q4d0 SPVs byte-identically.

Two harness requirements for running from the worktree (both hit this window):

- the serve reads the document ids from the hardcoded `../fixtures/prompt-500k.ids`,
  so the worktree needs `fixtures/prompt-500k.ids` (copied, 2 MB);
- the serve A/Bs fast attention on a hardcoded `c0` checkpoint before loading;
  pass `--skip-fast-check` for a 16K QA run.

## 2. The pass-slot contract (still fixed)

The q16d4 s41 failure was a loader/prefill slot-set skew, not a missing write:
q16d3 and q16d4 have identical 44-file sets, both lacking s29/s35/s41/s47 (the
shared 11/17 pass slots), and the visit list only reads 20 pass slots. The fix
derives the required set from `make_visits` (`!shared && slot >= 24`), writes a
`kv48-{tag}-slots.txt` manifest, names a missing required slot, and skips a
`Some` slot no visit reads. CPU gates: `prefill-chain --print-slots` and
`serve-500k --check-ckpt`.

q16d5 evidence [M, `slots.txt`, `check-q16d5.txt`]:

```
required pass slots (20): s24..s28 s30..s34 s36..s40 s42..s46
checkpoint q16d5: 20 required pass slots present, 29.5 MB
(kv48-q16d5-slots.txt, 20 lines, INKSLOT1)
```

## 3. q16d5 results

Prefill: `INKLING_ATTN_V2=2`, `--layers 24 --ctx 16384 --visits48 --no-validate
--ckpt-tag q16d5`, GPU 82,584.9 ms, wall 119,741.6 ms, 44 slots, 226.99 MB
[M, `prefill-q16d5.log`]. QA: `fixtures/qa-gt16k.json`, decode 320, temp 0.6.

| run | binary / flags | score | failed |
|---|---|---:|---|
| **q16d5 s1** | v2fix serve, default (effort 0.9, think 0) | **7/10** | k02,k07,k10 |
| **q16d5 s2** | v2fix serve, default | **6/10** | k01,k06,k08,k10 |
| **q16d5 s3** | v2fix serve, default | **7/10** | k02,k08,k10 |
| q16d3 s1 | v2fix serve, default | 6/10 | k02,k07,k08,k10 |
| q16d3 s1 | main 08:38 serve, default | 6/10 | k02,k06,k08,k10 |
| q16d3 s1 | `target-merged` 11:41, default | 6/10 | k02,k07,k08,k10 |
| q16d3 s1 | K9 16:52 binary, default | 6/10 | k02,k07,k08,k10 |
| q16d3 s1 | v2fix serve, `--effort high --think-budget 32` | **8/10** | k02,k10 |
| q16d5 s1 | v2fix serve, `--effort high --think-budget 32` | **7/10** | k01,k02,k10 |
| q16d3 s1 | historical 13:17 K9 binary | **10/10** | - |
| q16d2 s1 | historical q4d1 | 5/10 | (from `qa-q4-16k.md`) |

The three requested seeds are the first three rows; their total is **20/30**.
The q16d5 prefill's own `--check-ckpt` passed; the 44-file checkpoint and the
20-slot manifest are complete.

## 4. The harness confound: the 10/10 is not current

The q16d3 checkpoint files are unchanged since 13:13:16 (mtime), yet its score
is 10/10 only on the 13:17 K9 binary. Every current binary tested gives 6/10
(default answer path) or 8/10 (`--effort high --think-budget 32`):

- v2fix serve (source `058f074` + the slot/q4d0s patches): 6/10;
- main `target/release` 08:38: 6/10;
- `target-merged/release` 11:41: 6/10;
- K9 `target-sub-k9` 16:52: 6/10;
- `--effort high --think-budget 32` on v2fix: 8/10 (old), 7/10 (q4d0s).

The 13:17 binary is no longer on disk (the K9 `target-sub-k9` was overwritten at
16:52), so the 10/10 cannot be reproduced byte-for-byte this window. The
answer-path flags alone move the old checkpoint by 2 points (6 -> 8), and the
remaining 2 points are a binary/decode-path difference not identified here.
Consequences:

- **A kernel comparison is only valid on one fixed serve binary.** On the
  v2fix serve, old 6 vs q4d0s 7 (default) and old 8 vs q4d0s 7 (high/32): the
  delta is within noise.
- **The absolute 16K gate is not currently met by any checkpoint we can run**
  (old 6-8, q4d0s 6-7). The historical 10/10 is a property of the 13:17
  binary, not of the checkpoint.

The decision rule still applies as written: seed 1 = 7 < 9 -> keep the old
prefill. The q4d0s is not rejected for being worse than old; it is rejected
because it cannot be shown to pass the gate, and the gate's reference binary
must be re-established first.

## 5. 500K status

- **`c31` (q4d0s at 499,995) was not run.** Step 2 requires seed 1 = 10/10;
  it is 7/10.
- The same-questions 500K pair is now measured: old `srv30` **6/10**
  [M, `quality-500k/srv30-500k-16kfixture.md`, 14:56] and v2 `c30` (q4d1)
  **6/10** [M, `c30-500k.md`, 12:55]. The earlier "v2 6/10 beats 4/20" was a
  question-set mismatch; on the same k01-k10 set the two are tied.
- The 475K one-layer projection is **113.4 min** at 2.086 TFLOP/s [M/P,
  `cmd-b.log`]; the whole-wall ratio is 120.4. The 16K prefill time does not
  move this (see §6).

## 6. The 340 s q16d4 prefill and the 16K shape

| run | startup | GPU sum | wall | host gap |
|---|---:|---:|---:|---:|
| q16d3 (old) | 2.69 s | 52,080.9 ms | 63,588.0 ms | 11.5 s |
| q16d4 (q4d0s) | 15.63 s | 221,494.6 ms | 340,421.9 ms | 118.9 s |
| q16d5 (q4d0s) | 2.88 s | 82,584.9 ms | 119,741.6 ms | 37.2 s |

The q16d4 run was contended (startup 5.8x, host gap 10x); q16d5 is closer but
still 1.59x the old GPU sum. The 475K gate says the kernel is faster at the
dominant shape (2.086 vs 1.656 TFLOP/s), and the 16K chunk is 1 of 31, so even a
real 1.6x chunk-0 costs ~0.6 min on a 113-min prefill. It does not change the
projection. The 340 s is contention, not a 16K-shape property.

## 7. Rule and decision

| gate | condition | result |
|---|---|---|
| R0 | build, `spirv-val`, CPU self-tests | PASS |
| R1 | 475K q4d0s max_abs <= 4.17e-7 | **PASS 8.20e-8** |
| R2 | 475K q4d0s ms <= 51,000 | **PASS 46,637.4** |
| R3 | 16K q16d5 >= 9/10 on 3 seeds | **FAIL 7/6/7 = 20/30** |
| R4 | 500K q4d0s k-set >= 6/10 | **not run** (R3 failed) |
| R5 | `--check-ckpt` passes | PASS q16d5 |

**Decision: keep the old prefill.** The default stays `INKLING_ATTN_V2=0`
(commit `f31266c`), and `=2` stays opt-in for experiments. The q4d0s speed is
real but cannot be shipped on a 16K gate that neither it nor the current old
binary passes; the next step is to re-establish the gate on a fixed binary.

## 8. Not claimed / next

- No 500K `c31` run; no q4d0s 500K score.
- The 16K 10/10 is historical (13:17 K9 binary) and not reproduced on three
  current binaries; the current old score is 6-8/10 depending on the answer
  path.
- **Next experiment:** re-establish the 16K gate on one fixed reference binary.
  Either rebuild the K9 13:17 source (the exact commit is not on disk; the K9
  branch at the time) and verify q16d3 10/10, or adopt a new fixed binary and
  re-baseline *both* old and q4d0s on it at 3 seeds. Until the reference is
  stable, a 16K QA cannot rank kernels at n=10.

## 9. Repro

```
$wt='C:\Users\kiash\inkling-500k-wt\v2fix'; $main='C:\Users\kiash\inkling-500k'
cd "$wt\rust-engine"
$env:INKLING_ATTN_V2='2'; $env:CARGO_TARGET_DIR='target-sub-v2fix'
.\target-sub-v2fix\release\prefill-chain.exe "$main\models\Inkling-2-Mini-UD-IQ2_XXS.gguf" `
  --layers 24 --ctx 16384 --visits48 --no-validate --ckpt-tag q16d5 `
  --ids "$main\fixtures\prompt-500k.ids"
.\target-sub-v2fix\release\serve-500k.exe --check-ckpt q16d5
foreach ($seed in '11400714819323198485','13249961062380153450','2611923443488327891') {
  .\target-sub-v2fix\release\serve-500k.exe "$main\models\Inkling-2-Mini-UD-IQ2_XXS.gguf" `
    --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag q16d5 --ctx 16384 `
    --questions "$main\fixtures\qa-gt16k-serve.tsv" --plan "$main\fixtures\serve-500k-expert-plan.txt" `
    --decode 320 --temp 0.6 --top-p 1.0 --skip-fast-check --seed $seed `
    --out "$wt\results\raw\v2fix\qa16k-q4d0s-$seed.md"
  & "$main\.venv-scraper\Scripts\python.exe" "$main\scripts\qa-groundtruth.py" `
    --answers "$wt\results\raw\v2fix\qa16k-q4d0s-$seed.md" --fixture "$main\fixtures\qa-gt16k.json" --gate 10
}
```

Add `--effort high --think-budget 32` to reproduce the 8/10 old / 7/10 q4d0s
regime. The 475K gate: `prefill-attn2.exe --shapes 475k --reps 1 --variants old,q4d0s`.

Artifacts in `results/raw/v2fix/`: `qa16k-summary.txt`,
`qa16k-q4d0s-s{1,2,3}.{md,log,score.txt}`, `control-q16d3-s1.*`,
`control-main-q16d3-s1.*`, `ref-q16d3-s1.*`, `ref-q16d5-s1.*`,
`hi-q16d3-s1.*`, `hi-q16d5-s1.*`, `prefill-q16d5.log`, `check-q16d5.txt`,
`kv48-q16d5-slots.txt`, plus the earlier kernel/slot artifacts
(`v2fix-full.patch`, `cmd-b.log`, `slots.txt`, `check-ckpt.txt`).

## 10-line summary

1. **q16d5 (q4d0s) 3 seeds: 7/10, 6/10, 7/10 = 20/30** [M]; seed 1 fails
   k02/k07/k10. The pre-registered gate (>=9/10) **fails**.
2. Same-binary control: old q16d3 is **6/10** on the v2fix serve, 6/10 on the
   main 08:38 serve, 6/10 on `target-merged` 11:41; the historical 10/10 is
   not reproducible on any current binary.
3. Answer path matters: old q16d3 is 8/10 and q4d0s 7/10 with
   `--effort high --think-budget 32`; the default 0.9/0 gives 6 and 7. The
   same-binary delta is -1..+1, inside noise.
4. **Decision: keep the old prefill** (`INKLING_ATTN_V2=0`); `=2` stays opt-in.
   The 500K `c31` is **not run** (it required seed 1 = 10/10).
5. The 475K kernel gate still PASSES: 46,637.4 ms, 2.086 TFLOP/s, max_abs
   8.20e-8 (1.26-1.34x); the speed is real but not shippable without the 16K gate.
6. 500K same-questions: old `srv30` 6/10 and v2 `c30` 6/10 — a tie; the old
   "6 vs 4/20" was a question-set mismatch.
7. The q16d4 340 s was contention (startup 15.63 s, gap 118.9 s); q16d5 is
   82.6 s GPU / 119.7 s wall, and the 16K chunk is 1/31, so the 113.4 min
   cold-start projection is unchanged.
8. The pass-slot contract stays fixed: q16d5 wrote the manifest and
   `--check-ckpt` found 20/20 slots (29.5 MB).
9. The q16d5 prefill needed `--layers 24 --no-validate` (the first attempt
   defaulted to 4 layers and panicked) and the serve needs the
   `fixtures/prompt-500k.ids` copy plus `--skip-fast-check`.
10. **Next experiment:** re-establish the 16K gate on one fixed reference
    binary (rebuild the 13:17 K9 source or adopt a new fixed binary) and
    re-baseline old and q4d0s at 3 seeds; only then a 500K `c31`.
