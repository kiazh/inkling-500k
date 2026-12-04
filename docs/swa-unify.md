# Patch B: unify the m=1 SWA decode on `attn_window`

Status: source change + merge + release build + gate commands, 2026-12-03. **No GPU
binary was run**: the card is running a 500K prefill (PID 9660) and the build is
CPU-only. Follows `docs/spec-exactness.md` §5 (patch B), which root-caused the k=4
verify mismatch to the SWA attention kernel substitution: the m=4 pass runs
`attn_window` (one-pass online softmax) while the m=1 reference ran the two-pass
`Attn2` window kernel, and that 1e-5 reassociation is amplified to O(1) by the q4 KV
quantiser and the top-8 router.

Tags: **[M]** measured, **[P]** projected, **[A]** arithmetic.

---

## Merge status

The branch is no longer based on `8c1363e`; master's tip is merged in. The task
named master's HEAD as `11ffeb0`; master advanced while this ran
(`e62852f` → `500a53f` → `2f2405f`), and `11ffeb0` is an ancestor of all three,
so the first merge already carries it and the tip carries the rest.

| commit | what |
|---|---|
| `21cc538` | patch B (the change below) |
| `1de6070` | merge master `e62852f` — v3 SWA window indexing (`ef6829d`), F16 control GEMV (`2aebba7`), early-EOS/JSON (`8a7ed31`), per-j ctrl scratch (`4b20d50`), `--ctrl-diff` (`5275747`), skip-pass2 (`2fea2c9`), v3 container (`2f2fc58`, `c247255`) |
| `4568c06` | merge master `500a53f` (autonomous-log only) |
| `c3b4218` | merge master `2f2405f` (wake-2 log only) — **branch tip** |

**One conflict**, `rust-engine/src/bin/serve-500k.rs`, six hunks, all the same
shape: master added `cd: Option<&CtrlDiff>` to `record_visit` / `record_token`
(`--ctrl-diff`), this branch added `dump: Option<&StageDump>, dump_row` (stage
bisect). Resolved as the **union** (`cd` before `dump`/`dump_row`) with all six
call sites updated: `TokPipe::prepare`, `record_token -> record_visit`,
bench-visits, `--ctrl-diff`, 16K A/B. No shader conflict — this branch only adds
shaders.

Proof, raw in `results/raw/swa-unify/merge-verify.txt`:

- `git diff --name-status master..HEAD`: **31 files, 0 deletions** — 28 new
  shaders, `docs/spec-verify-impl.md`, +7 lines in `docs/spec-verify.md`, and
  `serve-500k.rs` (+1723/−160; the minus lines are this branch's own
  signature/call-site rewrite, see the next bullet).
- Every line master added to `serve-500k.rs` since the fork is in HEAD: **513
  added across 8 commits, 0 lost**. 17 are absent verbatim: 10 are lines master
  itself replaced later (e.g. `V3_VSUM_SPV 5,36 -> 5,40`), and the 7 conflict
  lines are present in union form (counts in the artifact).
- Files this branch did not touch (`prefill-chain.rs`, `f16_gemv.*`,
  `prefill_gemm*`, `gpu.rs`, `Cargo.toml`, `v3-convert.rs`) are **byte-identical
  to master**.
- `git merge-tree --write-tree master HEAD` → `3391c7f…`, exit 0, and that tree
  equals `HEAD^{tree}`: master is an ancestor, so **main fast-forwards with no
  conflicts**.

Caveat: master's HEAD references four v3 shaders it does **not** track
(`attn_vsum_v3`, `v3_append`, `v3_capture`, `window_copy_v3`). They exist
untracked in main's worktree; they were copied into this worktree for the build
but are **not committed**, because tracked copies would make a merge into main
abort on "untracked working tree files would be overwritten". Main should
`git add` them in its own commit.

---

## 1. What changed

One file, four hunks (three code, one comment), `+50 / -18` for patch B alone
(`21cc538`); the merged diff against master is `+1723 / -160` in the same file,
of which the minus lines are this branch's signature/call-site rewrite (§Merge
status).

`C:\Users\kiash\inkling-500k-wt\spec\rust-engine\src\bin\serve-500k.rs` (branch
`spec-verify`, base `201a20f`, working-tree diff saved as
`results/raw/swa-unify/patch-b.diff`).

| # | site | change |
|---|---|---|
| H1 | `record_visit`, SWA branch, now **2497-2515** | default dispatches `LayerGpu::record_attn` (`attn_window`) instead of `attn2.win` (two-pass). `INKLING_SWA_LEGACY=1` restores the old arm for A/B. |
| H2 | `SpecScratch` comment, **3228-3230** | the A/B buffers are layer-selected and the reference may be the window kernel; the old comment said "layer-0 ... two-pass". |
| H3 | `record_visit_spec`, A/B block, now **3700-3723** | the reference is now the *matching* kernel: `attn2.win` on SWA layers, `attn2` (global) elsewhere. Layer selected by `INKLING_SPEC_ATTN_AB=<layer>` (0 = SWA, 5 = global). The old block always called the *global* `Attn2`, whose `per_layer[0]` is `None`, so it dispatched nothing and compared the buffer to itself. |
| H4 | `spec_run`, host A/B report, now **4111-4136** | prints the layer and the count of non-zero reference entries, and says `NOT RUN` when the reference row is all zero, so a vacuous A/B can no longer read as `max_abs 0 cos 1.0`. |

Untouched: the global attention on both paths (`attn_mode 2` → `Attn2`, and `Tp4` for the
m=4 pass), all shaders (`.spv` are the committed ones — `git status` shows only this
`.rs`), the q4 KV append, the window geometry, and every non-SWA path.

## 2. Why it is bit-exact by construction

The two arms now run the *same* kernel (`attn_window.comp`), so only the launch shape
differs, and that shape does not enter the arithmetic:

1. **Same key set, same relative distances.** `window_copy.comp:33-37` builds the compact
   plane with `start = qbase + 1 - 1024`, `len = qlast - start + 1`. With `n_q = 1` (m=1)
   the plane is `[q0-1023 .. q0]`, `len = 1024`; with `n_q = 4` it is
   `[q0-1023 .. q0+3]`, `len = 1027` (`pre_rest_v:2376-2396`, `pre_rest_v4:3516-3536`).
   Row `t` therefore sits at compact index `1023+t` in the 4-row plane and at `1023` in
   its own 1-row plane, and `qkey = qi - kbase` gives the same admitted keys
   `[q0+t-1023 .. q0+t]` and the same `dd = qkey - kk` (`attn_window.comp:135-138,221`).
2. **Chunk-boundary invariance.** The only stateful per-key operations are `mx`, `lx`,
   `acc` (`attn_window.comp:242-260`); they see the same keys in the same ascending order.
   The `BK=128` staging and the `barrier()` between chunks (`:195-264`) touch no fp state,
   so the different `kt` origins (0 vs `t`) cannot change a single accumulator.
3. **Per-query state is private.** All four rows land in the same 16-lane cluster but in
   different `t` slots, each with its own `qreg[t]`, `acc[t]`, `mx[t]`, `lx[t]`
   (`:145-178`); the clustered reduction is per query (`subgroupClusteredAdd(dot+bias,16)`,
   `:239`). No cross-query arithmetic.
4. **Same scale, tau, rel-bias, sink.** `tau_alpha = 0` so `tauv = 1` on every SWA query;
   `sr`/`sinkv` are indexed by `(qi-q0)`, i.e. the same per-row `drc`/`dsink` rows the m=1
   forward computes (`drc`, `dsink` measured `0.00e0` at visit 0).

So the equality is an identity of the instruction stream per query, not a tolerance.

**What does change:** the m=1 path's *numerics*, by exactly the 1e-6 reassociation the
two-pass → online switch implies. That is the point of the patch (it makes the reference
agree with the verifier), but it means the m=1 baseline may move; the decision rule in §5
(G3/G4) decides that.

**What does not change:** the m=4 pass issues the identical command buffer. The pass p50
is unchanged. In `--spec-check` mode the eight m=1 *reference* forwards per pass each lose
3 dispatches per SWA visit (40 visits → 120 per forward), so check-mode wall drops, but
that is harness overhead, not the pass.

## 3. Build proof

```
cd C:\Users\kiash\inkling-500k-wt\spec\rust-engine
$env:CARGO_TARGET_DIR = 'target-sub-a2'
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL = '2'
cargo build --release --bin serve-500k
```

- **Merged tree: success, 0 errors**, 21.41 s, 94 warnings, all in the
  dead-code/unused class (never-read fields, unused locals, `Copy` `mem::forget`,
  the unused `SpecHead::dispatch`); none from patch B or the merge. Log:
  `results/raw/swa-unify/build-merged.log` (`Compiling inkling-gguf` →
  `Finished release ... in 21.41s`).
- Artifact (merged): `target-sub-a2\release\serve-500k.exe`, 2,866,176 B,
  sha256 `F98F63BEBA03621C0E52962338B326CE6DCD9CEBC77B72BB83199AEA1EA39AB4`.
  Source sha256 `EA56A71D5AF78BDE4723D51FD4F80DA8823AF5C7B10D034DF57B80EA44480305`.
  (Pre-merge, patch-B-only build: 17.54 s, 2,658,304 B,
  `B7C1ECC1…F526B1`, log `results/raw/swa-unify/build.log`.)
- The crate has no `[profile.release]`, so plain `--release` is opt-level 3;
  `CARGO_PROFILE_RELEASE_OPT_LEVEL=2` sets **O2** for this build without editing
  `Cargo.toml`. No `RUSTFLAGS`, so no dependency churn.
- `target/release`, `target-serve`, `target-sel` and every other target dir were
  not touched. Nothing was executed.

## 4. Flags

| env | default | effect |
|---|---|---|
| `INKLING_SWA_LEGACY=1` | unset | restores the two-pass `Attn2` window kernel on the m=1 path (the current baseline). One env var, no rebuild. |
| `INKLING_SPEC_ATTN_AB=<layer>` | unset | runs the m=1 reference on the same buffers after the spec attention at that layer and prints `max_abs`, `cos`, `nz`. Use `0` (SWA) and `5` (global). |

`attn2.win` is still constructed (0.1 MB score plane + four pipes) **only** so the layer-0
A/B has a reference kernel to call; the default decode path never dispatches it. With
`INKLING_SPEC_ATTN_AB` unset, the A/B block adds zero commands, so the m=4 pass command
buffer is byte-identical to `201a20f`.

## 5. Gates (run when PID 9660's prefill frees the card)

Set once:

```powershell
$Root = 'C:\Users\kiash\inkling-500k'
$Exe  = 'C:\Users\kiash\inkling-500k-wt\spec\rust-engine\target-sub-a2\release\serve-500k.exe'
$Model = "$Root\models\Inkling-2-Mini-UD-IQ2_XXS.gguf"
$Ckpt  = "$Root\results\raw\prefill-chain"
$Raw   = "$Root\results\raw\swa-unify"
$Spec  = @($Model,'--ckpt-dir',$Ckpt,'--ckpt-tag','srv30','--ctx','499995',
           '--plan',"$Root\fixtures\serve-500k-expert-plan.txt",
           '--questions',"$Root\fixtures\serve-500k-questions.tsv",'--skip-fast-check')
```

`$Exe` points at the O2 build of the **merged** branch
(`target-sub-a2\release\serve-500k.exe`, sha256 `F98F63…`). After main merges, point
`$Exe` at main's build; every command below is unchanged.

### G1 — exactness: 0 mismatches over 256 positions

```powershell
& $Exe @Spec --spec-exact 256 2>&1 | Tee-Object "$Raw\g1-spec-exact.log"
```

64 passes × 4 rows = 256 row comparisons with the oracle drafter (A=3 every pass, so the
pass and the reference always see the same four tokens and the KV prefix stays in sync).
**Pass:** `spec-check: PASS (64 passes x 4 rows matched the m=1 forward exactly)` and zero
`SPEC MISMATCH` / `SPEC EMIT MISMATCH` lines.
**If it fails:** patch B was necessary but not sufficient; go to
`docs/spec-exactness.md` §5.1 (widen the per-visit dump to all 48 visits, `--spec-exact 2`).
The first `>1e-5` buffer names the next defect; `dnorm` at the first `v.shared` visit
implicates the shared-history staging, not attention.

### G2 — the fixed A/B: layer 0 (SWA) and layer 5 (global)

```powershell
$env:INKLING_SPEC_ATTN_AB = '0'
& $Exe @Spec --spec-check 2 2>&1 | Tee-Object "$Raw\g2-ab-layer0.log"
Remove-Item Env:INKLING_SPEC_ATTN_AB
$env:INKLING_SPEC_ATTN_AB = '5'
& $Exe @Spec --spec-check 2 2>&1 | Tee-Object "$Raw\g2-ab-layer5.log"
Remove-Item Env:INKLING_SPEC_ATTN_AB
```

**Pass:** `layer 0 row0: max_abs 0.000e0 cos 1.000000000 nz 3072` **and** the same for
layer 5. `nz 3072` proves the reference actually ran (the old failure mode printed
`max_abs 0` because both buffers were the same buffer).
**Control (same run, proves the harness is live):** with `INKLING_SWA_LEGACY=1` and
`INKLING_SPEC_ATTN_AB=0`, layer 0 must print ≈`6.2e-6` — the defect the patch removes.
Layer 5 is the *first* measurement of whether `Tp4` is exact; it has never been measured.

### G3 — 64-token id check, paired in one window

```powershell
$Tok = @($Model,'--ckpt-dir',$Ckpt,'--ckpt-tag','srv30','--ctx','499995','--no-wht',
         '--plan',"$Root\fixtures\serve-500k-expert-plan.txt",
         '--questions',"$Root\fixtures\serve-500k-questions-1.tsv",'--skip-fast-check',
         '--decode','64','--temp','0','--top-p','1.0','--logits-hash')
& $Exe @Tok --out "$Raw\m1-64-unified.jsonl"
$env:INKLING_SWA_LEGACY = '1'
& $Exe @Tok --out "$Raw\m1-64-legacy.jsonl"
Remove-Item Env:INKLING_SWA_LEGACY
python -c "import json; a=json.load(open(r'$Raw\m1-64-unified.jsonl'))['answer_ids']; b=json.load(open(r'$Raw\m1-64-legacy.jsonl'))['answer_ids']; d=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]; print('n',len(a),len(b),'diff',len(d),'first',d[:8])"
```

This is the canonical 64-token greedy protocol (`scripts/sel-token-ab.ps1` argv), run with
the **same binary** twice: only `INKLING_SWA_LEGACY` differs, so the diff isolates patch B.

**Do not diff against `results/raw/serve-500k/run.jsonl` alone.** That file was rewritten
on 2026-12-03 09:21 and now holds a **128-token** run (`answer_tokens: 128`,
`p50 64.1 ms`, `tok_s 14.8`); it already differs from `HEAD` at index 6. The historical
64-token anchor is `results/raw/token-bank51-verify.txt` (4 GiB bank), a different
protocol. The paired A/B is the only controlled comparison.

**Reading it:** identical ids means patch B is numerically invisible on the m=1 token at
this prompt. A difference is *expected* (1e-6 reassociation over 2,560 SWA visits) and is
not by itself a failure — it moves the decision to G4 and to the operator's baseline call.

### G4 — 3-seed 16K QA, both arms

```powershell
$Qa   = @($Model,'--ckpt-dir',$Ckpt,'--ckpt-tag','q16d1','--ctx','16384',
          '--plan',"$Root\fixtures\serve-500k-expert-plan.txt",
          '--questions',"$Root\fixtures\qa-gt16k-serve.tsv",'--decode','320',
          '--think-budget','32','--temp','0.6','--top-p','1.0','--effort','high',
          '--skip-fast-check')
foreach ($s in '11400714819323198485','13787848793156543929','10723151780598845931') {
  & $Exe @Qa --seed $s --out "$Raw\qa16k-unified-s$s.txt"
  python "$Root\scripts\qa-groundtruth.py" --fixture "$Root\fixtures\qa-gt16k.json" --transcript "$Raw\qa16k-unified-s$s.txt" | Tee-Object "$Raw\qa16k-unified-s$s.score.txt"
  $env:INKLING_SWA_LEGACY = '1'
  & $Exe @Qa --seed $s --out "$Raw\qa16k-legacy-s$s.txt"
  Remove-Item Env:INKLING_SWA_LEGACY
  python "$Root\scripts\qa-groundtruth.py" --fixture "$Root\fixtures\qa-gt16k.json" --transcript "$Raw\qa16k-legacy-s$s.txt" | Tee-Object "$Raw\qa16k-legacy-s$s.score.txt"
}
```

Same seeds, same bank, same fixture, two arms — the 3-seed rule the plan requires.

### Decision rule, stated before the numbers

1. **G1 fails** → keep the unified path behind the flag while the next divergence is
   localized (`spec-exactness.md` §5.1). Do not run G3/G4 yet.
2. **G1 = 0/256, G2 = 0 at both layers, G3 ids identical, G4 unified ≥27/30 and not below
   legacy on any seed** → land patch B as the default; the m=1 baseline is unchanged and
   the verify pass is exact by construction.
3. **G1/G2 pass, G3 ids differ, G4 unified ≥27/30 and no seed below legacy** → land patch
   B as the default *and* re-freeze the 64-token baseline (record the new ids as the
   reference); the verifier gate is G1, not the historical ids.
4. **G1/G2 pass but G4 loses ≥2 points on any seed, or is below legacy on two seeds** →
   default back to `INKLING_SWA_LEGACY=1` (the flag becomes the default, one line) and
   land patch A (`Tp4w`, `docs/spec-exactness.md` §4) as the exactness fix instead.

## 6. What this does and does not fix

- **Does:** removes the only *proven* exactness divergence in the k=4 pass, at zero cost
  to the pass command buffer, and it makes the A/B honest.
- **Does not:** change the pass time. The measured pass is 299.3 ms / 3,560 dispatches
  (`exact4b.log:356,362`); patch B removes 120 dispatches from the **m=1 token**, not from
  the pass. At the m=1 25.8 µs/dispatch that is −3.1 ms/token **[P]**, but `attn_window`
  at `n_q=1` runs 16 clusters of which one is live, so the wall-time sign is a
  measurement — G3 records p50 for both arms and that is the number.
- **Does not:** make 52 ms reachable. The pass is dispatch-bound (84.1 µs/dispatch); the
  union (−288 GEMVs) leaves ~3,272 dispatches in the pass and patch B changes none of
  them, while 52 ms at 3,560 dispatches needs 14.6 µs/dispatch. Exactness is a
  prerequisite, not the speed lever.
- **Does not:** verify `Tp4` (the global four-query two-pass). That is G2's layer-5 line,
  and it is the next thing the gate will settle.

## 7. Rollback

- Runtime: `INKLING_SWA_LEGACY=1` (no rebuild).
- Source: `git -C C:\Users\kiash\inkling-500k-wt\spec checkout -- rust-engine/src/bin/serve-500k.rs`
  (the tree has no other modifications), or apply `results/raw/swa-unify/patch-b.diff`
  in reverse.

## 8. Merge instructions for main

Main (`2f2405f`) is an ancestor of `spec-verify` (`c3b4218`), so the merge is
conflict-free: `--no-ff` keeps the branch visible, `--ff-only` gives a linear history.

```powershell
# main worktree; serve-500k.rs and docs/spec-verify.md are clean there
cd C:\Users\kiash\inkling-500k
git merge --no-ff spec-verify -m "merge spec-verify: exact k=4 verify pass (Tp4), patch B SWA unify"
```

Then build O2 in main's usual target dir and run G1–G4 with `$Exe` pointed at it.
There is nothing to resolve: `git merge-tree --write-tree master HEAD` returns
HEAD's own tree (artifact, §Merge status).

Notes for that merge:

- Main's dirty files (`results/raw/...`, `docs/weight-bytes-2026.md`, the untracked
  v3 shaders) do not overlap the three paths this branch changes
  (`serve-500k.rs`, `docs/spec-verify.md`, the new spec shaders + `spec-verify-impl.md`).
- If a reviewable patch is preferred over a merge, the unit is
  `git diff master..spec-verify` (31 files, 0 deletions) or the two commits
  `201a20f` (spec path) and `21cc538` (patch B), already merged with master.
- Do **not** `git clean -fdx` the spec worktree: the untracked v3 shaders are what
  let master's `include_bytes!` resolve. Main already has them, untracked; it should
  `git add` them in its own commit at some point (that also fixes master's
  build-from-clean-checkout defect).
