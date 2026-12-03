# v2fix: bit-exact v2 prefill and the pass-slot contract

Status 2026-12-03 15:10: **worktree built, q4d0s 475K gate PASS, pass-slot
contract fixed and CPU-proven, 16K q16d5 not run** - the card is held by the
missing-500K cell / K9 (a `serve-500k` PID keeps respawning). No Vulkan binary
was run by this agent this window. The exact q16d5 command is in §5.

This continues the worktree from `docs/v2fix.md` / commit `8a17a44`. The q4d0s
kernel (`DEQ=0` + `BIAS_SERIAL=1`, QPT=4/BK=64) is unchanged; this revision adds
the checkpoint slot contract and records the 475K PASS.

## Verdict

1. **The q16d4 `s41` failure is a loader/prefill slot-set skew, not a missing
   prefill write.** `q16d3` and `q16d4` have **identical 44-file sets**: both
   lack s29, s35, s41, s47 (the four pass slots for the shared 11/17 visits) and
   both have s44-s46 [M, `slots.txt`]. The task's "q16d4 wrote s44-s46, q16d3 did
   not" is not supported by the files.
2. **The visit list reads only 20 pass slots**, exactly the 20 files present in
   both checkpoints. The failing serve's `chain.slots[17]` was `Some` (a
   binary/source skew), so it asked for s41; the old serve's was `None` and
   skipped it. The new contract derives the required set from `make_visits`, so
   the loader no longer depends on the allocation.
3. **The contract is now explicit and named.** Save and load both use
   `required_slots(&visits)` (`!shared && slot >= 24`); the prefill writes
   `kv48-{tag}-slots.txt`; the serve checks it; a missing required slot fails as
   `checkpoint {tag} pass slot sNN (file)` instead of `os error 2`; a `Some` slot
   no visit reads is skipped with a warning.
4. **CPU proof:** `prefill-chain --print-slots` = 20 slots, equal to both
   q16d3's and q16d4's pass-slot files; `serve-500k --check-ckpt q16d4` (and
   q16d3) reads all 20, 29.5 MB; removing s24 from a copy produces the named
   error [M, `slots.txt`, `check-ckpt.txt`].
5. **The q4d0s 475K gate is PASS** [M, `cmd-b.log`, commit `8dce0f9`]: old
   58,767.2 ms, q4d0s **46,637.4 ms**, 2.086 TFLOP/s, cos 1.0, **max_abs
   8.20e-8** (gate 4.17e-7). The bench projects **113.4 min** for a cold 500K
   prefill (1.34x vs 151.7; the whole-wall ratio on the same run gives 120.4,
   1.4 min above the plan's 110-119 band).
6. **The q16d4 prefill's 340 s is contention, not the 16K shape** [M for the
   numbers, P for the attribution]: startup 15.63 s vs 2.69 s (5.8x), host gap
   118.9 s vs 11.5 s, GPU sum 221.5 s vs 52.1 s, while the idle-card 475K rate is
   2.086 TFLOP/s. The 16K chunk is 1 of 31 chunks; even a real 4x chunk-0 would
   add ~4 min, not change the 113-119 min projection.
7. **The 16K q16d5 gate is pending** (card busy). The pre-registered rule is
   unchanged: 16K >=9/10 on 3 seeds, 475K max_abs <=4.17e-7 and <=51,000 ms; the
   last two are PASS.

## 1. Worktree and commits

| | |
|---|---|
| path | `C:\Users\kiash\inkling-500k-wt\v2fix` |
| branch | `v2fix` |
| base | `058f074` |
| commits | `8a17a44` (q4d0s kernel + bench), `595c7f9` (pass-slot contract) |
| main sources | untouched |

Patches in `results/raw/v2fix/`:

- `v2-bitexact-qpt4.patch`: the q4d0s kernel + host `INKLING_ATTN_V2=2` +
  bench (the q4d0s part);
- `slotfix.patch`: the pass-slot contract on top of `8a17a44`;
- `v2fix-full.patch`: both, applies to main at `058f074` with `git apply
  --check` (4 files, 24,770 B).

The kernel SPV is unchanged from the previous revision: `attn_prefill2_q4d0s.spv`
34,760 B, MD5 `7ACC142802B7DF89F61C4638E7989083`; with `BIAS_SERIAL=0` the
patched source still rebuilds the checked-in q4d1 (`290DAF83...`) and q4d0
(`CE5EE46A...`) byte-identically.

## 2. The pass-slot contract (the s41 bug)

`make_visits` (`prefill-chain.rs:2604`) maps:

- pass 0: layers 0..17 use `slot = il`; layers 18..23 use `slot = il`;
- passes 1/2: layers 6..17 use `slot = 24 + (pass-1)*12 + (il-6)`, **except**
  the shared 11/17 visits, which use `slot = il` (`shared = pass > 0 && (il == 11
  || il == 17)`);
- the shared visits read the pass-0 layer cache (`chain.layers[11/17]`), not a
  `slots[]` buffer.

`Chain::new` (`:2672-2690`) allocates `slots[idx]` for `idx in 0..24` with
`il = 6 + idx % 12`, and pushes `None` when `il == 11 || il == 17` ->
idx 5/11/17/23 -> **s29/s35/s41/s47 are never allocated and never read**.

So the save side wrote 20 pass files (plus the 24 layer files and sh11/sh17),
and the load side should read the same 20. The old serve did: its
`chain.slots[17]` was `None`. The failing serve had `slots[17] = Some`, i.e. it
was built from a different slot allocation than the prefill. That is the skew
[P]; the file set is not the problem (`slots.txt` proves q16d3 == q16d4).

The fix removes the dependence on `Option<SlotState>`:

- `required_slots(visits)` returns the sorted, deduped `slot-24` for every
  `!shared && slot >= 24` visit; `Chain::required_slots()` wraps it.
- the prefill's three save sites (chunk 0, per-chunk, serve-exit) and the five
  load sites (prefill reload, verify-bench, decode; serve v3 and q4) all iterate
  this set;
- `save_slot_manifest` writes `kv48-{tag}-slots.txt`; `check_slot_manifest`
  refuses a checkpoint whose manifest differs from the chain's visit set
  (`"prefill and serve binaries disagree - re-prefill or use the matching
  binary"`);
- every load adds `.with_context(|| "checkpoint {tag} pass slot sNN")`, and a
  required-but-unallocated slot bails with the slot name;
- a `Some` slot that no visit reads is skipped with
  `"sNN allocated but not read by any visit"`;
- two CPU gates: `prefill-chain --print-slots` and
  `serve-500k --check-ckpt <tag> [--ckpt-dir ...]` (both return before
  `Gpu::new`).

Proof (`results/raw/v2fix/slots.txt`, `check-ckpt.txt`):

```
required pass slots (20): s24 s25 s26 s27 s28 s30 s31 s32 s33 s34 s36 s37 s38 s39 s40 s42 s43 s44 s45 s46
q16d4 pass-slot files (20): (identical)
q16d3 pass-slot files (20): (identical)
not required (allocation None): s29 s35 s41 s47
checkpoint q16d4: 20 required pass slots present, 29.5 MB
checkpoint q16d3: 20 required pass slots present, 29.5 MB
# negative (s24 removed from a copy):
Error: checkpoint q16d4 pass slot s24 (kv48-q16d4-s24.bin)
Caused by: The system cannot find the file specified. (os error 2)
```

The new prefill writes one extra text file (`kv48-q16d5-slots.txt`); the pass
file set is unchanged.

## 3. Build

```
cd C:\Users\kiash\inkling-500k-wt\v2fix\rust-engine
$env:CARGO_TARGET_DIR = 'target-sub-v2fix'
cargo build --release --bin serve-500k --bin prefill-chain
```

`[profile.release] opt-level = 2` (the repo's O2); 17.59 s for the slot fix,
18.88 s with `--check-ckpt`; warnings only. Binaries:

| binary | bytes |
|---|---:|
| `target-sub-v2fix/release/serve-500k.exe` | 2,917,888 |
| `target-sub-v2fix/release/prefill-chain.exe` | 1,636,352 |
| `target-sub-v2fix/release/prefill-attn2.exe` | 733,184 (475K bench) |

Full build log: `results/raw/v2fix/build-slotfix.log`; q4d0s build/validation is
in `docs/v2fix.md` §2 and `results/raw/v2fix/build.log`.

## 4. The 475K gate (measured, PASS)

`results/raw/v2fix/cmd-b.log` (commit `8dce0f9`), one global layer, 475K shape,
reps 1:

| variant | ms | TFLOP/s | cos | max_abs | projection |
|---|---:|---:|---:|---:|---:|
| v1-old BQ64 | 58,767.2 | 1.656 | 1.0000000 | 0.00e0 | 138.9 min |
| **v2 q4d0s** | **46,637.4** | **2.086** | **1.0000000** | **8.20e-8** | **113.4 min** |
| v2 q2 deq1 vfold k2 | 54,776.6 | 1.776 | 1.0000000 | 4.94e-5 | 130.5 min |

R1 (max_abs <= 4.17e-7) and R2 (ms <= 51,000) are **PASS**; the bench's own
projection is 113.4 min (1.34x), and the whole-wall ratio on the same run gives
120.4 min (1.4 min above the plan's 110-119 band). The q4d0s kernel is faster than old at the
dominant 475K shape, not slower.

## 5. Command A - the 16K q16d5 QA (pending, card busy)

The card is held by the missing-500K cell / K9 (a `serve-500k` PID respawns;
33 GB free is for the CPU side only, the device is the constraint). Run this
when `Get-Process` is clean; the command is the previous one with `q16d5` and
the new `--check-ckpt` preflight:

```
$wt   = 'C:\Users\kiash\inkling-500k-wt\v2fix'
$main = 'C:\Users\kiash\inkling-500k'
cd "$wt\rust-engine"
$env:INKLING_ATTN_V2 = '2'
$env:CARGO_TARGET_DIR = 'target-sub-v2fix'
New-Item -ItemType Directory -Force "$wt\results\raw\v2fix" | Out-Null

# 1) fresh 16K prefill -> kv48-q16d5-* + kv48-q16d5-slots.txt
.\target-sub-v2fix\release\prefill-chain.exe `
  "$main\models\Inkling-2-Mini-UD-IQ2_XXS.gguf" `
  --ctx 16384 --visits48 --ckpt-tag q16d5 `
  --ids "$main\fixtures\prompt-500k.ids"

# 2) CPU preflight: the 20 required pass slots must be present
.\target-sub-v2fix\release\serve-500k.exe --check-ckpt q16d5

# 3) the 10-question QA at three seeds
foreach ($seed in '11400714819323198485','13249961062380153450','2611923443488327891') {
  .\target-sub-v2fix\release\serve-500k.exe `
    "$main\models\Inkling-2-Mini-UD-IQ2_XXS.gguf" `
    --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag q16d5 --ctx 16384 `
    --questions "$main\fixtures\qa-gt16k-serve.tsv" `
    --plan "$main\fixtures\serve-500k-expert-plan.txt" `
    --decode 320 --temp 0.6 --top-p 1.0 --seed $seed `
    --out "$wt\results\raw\v2fix\qa16k-q4d0s-$seed.md"

  & "$main\.venv-scraper\Scripts\python.exe" "$main\scripts\qa-groundtruth.py" `
    --answers "$wt\results\raw\v2fix\qa16k-q4d0s-$seed.md" `
    --fixture "$main\fixtures\qa-gt16k.json" --gate 10
}
```

Cost: one 16K chunk (~62-64 s idle) + ~192 s decode per seed + ~15 s load, so
~12-15 min of card time for all three. Reference: q16d3 (old) 10/10 at seed 1;
q16d2 (v2 q4d1) 5/10.

## 6. Command B - the 475K A/B (already PASS, rerun for the record)

```
cd "$wt\rust-engine"
.\target-sub-v2fix\release\prefill-attn2.exe --shapes 475k --reps 1 --variants old,q4d0s
```

Gate: q4d0s `max_abs <= 4.17e-7` and `ms <= 51,000`. Current: 8.20e-8 and
46,637.4 ms.

## 7. The q16d4 340 s prefill: contention, not shape

| run | startup | GPU sum | wall | host gap | pass files |
|---|---:|---:|---:|---:|---:|
| q16d3 (old, idle) | 2.69 s | 52,080.9 ms | 63,588.0 ms | 11.5 s | 44+2 |
| q16d4 (q4d0s) | **15.63 s** | **221,494.6 ms** | **340,421.9 ms** | **118.9 s** | 44+2 |

The 5.8x startup, the 10x host gap and the 4.25x GPU sum are a co-tenant
signature: the run started while the missing-500K/K9 work was on the card. The
kernel itself is not slow: the idle-card 475K gate is **2.086 TFLOP/s**, 1.26x
the old kernel, and its 16K one-layer rate is q4d0's 533.0 ms (the serial bias
is the old kernel's own bias loop, already in the old 63.6 s run). The 16K shape
is chunk 0 of 31; even a real 4x chunk-0 would add ~4 min to a 113-119 min
prefill, and the 500K projection is charged at the measured 475K rate, so the
340 s does not change the cold-start estimate [M for the tables, P for the
attribution].

## 8. Pre-registered rule

| gate | condition | status |
|---|---|---|
| **R0** | builds, `spirv-val` OK, CPU self-tests PASS | **PASS** |
| **R1** | 475K q4d0s max_abs <= 4.17e-7 | **PASS 8.20e-8** |
| **R2** | 475K q4d0s ms <= 51,000 | **PASS 46,637.4** |
| **R3** | 16K q16d5 >= 9/10 on each of 3 seeds (seed 1 primary) | pending |
| **R4** | 500K q4d0s k01-k10 >= 6/10 (needs srv30 k-set baseline) | pending |
| **R5** | `--check-ckpt <tag>` passes (20 required slots) | **PASS q16d4/q16d3** |

Decision, unchanged from the previous revision:

- R1+R2+R3 with seed 1 = 10/10 -> ship `INKLING_ATTN_V2=2`; the q4d0s prefill is
  the old numbers at 1.26-1.34x.
- seed 1 = 9/10 (no seed below 9, 3-seed total >= 28/30): at plan-50's
  fixed-seed gate, one point under the old 10/10; the speed is worth it only if
  R4 also holds at >= 6/10 (it saves ~28-38 min per cold 500K prefill).
- R1/R2 fail -> keep v2 off; R3 fails on any seed -> do not ship; R5 fails ->
  wrong checkpoint/binary pair, re-prefill.

## 9. Not claimed / next

- **q16d5 was not run this window.** The card was on the missing-500K cell / K9
  (a `serve-500k` PID was live at 14:59 and respawned); no Vulkan binary was
  started by this agent. The exact command is §5.
- The 16K 10/10 for q4d0s is [P] until q16d5 exists.
- The 500K q4d0s prefill and R4 are not run; the 113.4 min is a one-layer
  projection, not a prefill.
- The main-tree sources are untouched; the worktree commit is `595c7f9`.

## 10. Repro

```
git -C C:\Users\kiash\inkling-500k worktree add C:\Users\kiash\inkling-500k-wt\v2fix -b v2fix
git -C C:\Users\kiash\inkling-500k-wt\v2fix apply C:\Users\kiash\inkling-500k\results\raw\v2fix\v2fix-full.patch
glslc --target-env=vulkan1.3 -O -DWG=256 -DQPT=4 -DBK=64 -DDEQ=0 -DBIAS_SERIAL=1 \
  C:\Users\kiash\inkling-500k-wt\v2fix\rust-engine\shaders\attn_prefill2.comp \
  -o C:\Users\kiash\inkling-500k-wt\v2fix\rust-engine\shaders\attn_prefill2_q4d0s.spv
cd C:\Users\kiash\inkling-500k-wt\v2fix\rust-engine
$env:CARGO_TARGET_DIR='target-sub-v2fix'
cargo build --release --bin serve-500k --bin prefill-chain --bin prefill-attn2
.\target-sub-v2fix\release\prefill-chain.exe --print-slots
.\target-sub-v2fix\release\serve-500k.exe --check-ckpt q16d4 --ckpt-dir ..\results\raw\prefill-chain
```


Artifacts: `results/raw/v2fix/{v2-bitexact-qpt4.patch, slotfix.patch,
v2fix-full.patch, attn_prefill2_q4d0s.spv, attn_prefill2.patched.comp,
build.log, build-slotfix.log, bench-plan.txt, slots.txt, check-ckpt.txt,
cmd-b.log, prefill-q16d4.log, copies/}`.

## 10-line summary

1. **Contract bug:** q16d4's s41 is not missing - q16d3 and q16d4 have the same
   44 files (both lack s29/s35/s41/s47); the visit list only reads 20 pass
   slots, and all 20 are present.
2. The failing serve's `chain.slots[17]` was `Some` (binary skew) so it asked
   for s41; the old serve's was `None` and skipped it.
3. **Fix:** required set from `make_visits` (`!shared && slot>=24`) in all save
   and load sites; `kv48-{tag}-slots.txt` manifest; named missing-slot error; a
   `Some`-but-unused slot is skipped with a warning.
4. **CPU gates:** `--print-slots` (20 slots) and `--check-ckpt` (q16d3/q16d4
   20 slots, 29.5 MB; a removed s24 gives the named error).
5. **Build:** worktree `v2fix` commit `595c7f9`, O2, 17.59-18.88 s, serve
   2,917,888 B / prefill 1,636,352 B.
6. **475K gate PASS:** q4d0s 46,637.4 ms vs old 58,767.2, 2.086 TFLOP/s, cos 1.0,
   max_abs 8.20e-8; projection 113.4 min (120.4 whole-wall).
7. **340 s q16d4 is contention**, not the 16K shape: startup 15.63 s vs 2.69 s,
   host gap 118.9 s vs 11.5 s; the idle 475K rate is 2.086 TFLOP/s.
8. The 16K chunk is 1/31; a 4x chunk-0 would add ~4 min, so the 340 s does not
   move the 113-119 min cold-start projection.
9. **Command A (q16d5, 3 seeds, gate >=9/10) is ready but not run** - the card is
   on the missing-500K/K9 cell; exact command in §5.
10. **Next experiment:** run §5 on an idle card (q16d5 + `--check-ckpt` + three
    seeds, ~12-15 min); then R4 (500K q4d0s k-set) if the 16K is green.
