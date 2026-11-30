# Regression bisect: 16K QA, q16d1

Date: 2026-11-30. Status: **closed**. First bad commit is `7e57012`; the
full 10/10 -> 7/10 drift is three numerically non-identical kernel
substitutions, not one design change. The three fast paths are now opt-in
and default to the kernels that scored 10/10.

## Result

| question | answer |
|---|---|
| first commit below 10/10 | **`7e57012`** FFN control j=3 moved from the m=1 prefill GEMM to `record_ctrl_v`/`f32_gemv` |
| score on both sides | `242345a` **10/10** -> `7e57012` **8/10** (`k02`, `k10`) |
| is it the whole regression? | **No.** Dense kernels (`012cacd`) and dynk/dynv (`4027218`) are also required. At `012cacd`, dense revert alone is 7/10; all three old paths are **10/10** |
| main 04dd2d9, same binary | all-old **10/10**, all-fast **9/10** (`k02`) |
| dense speed at 500K, m=1 | old 108 ms / 8.47 tok/s, fast 105 ms / 8.55 tok/s. Fast is not slower; the 60 -> 77 ms drift is not explained by dense kernels |

The one-sentence answer: **the regression is accumulated numerical drift
from three kernel substitutions, first crossing below 10/10 at `7e57012`;
the dense multi-row GEMVs are one of the three, not the cause by themselves.**

## Protocol

- Checkpoint: `q16d1` in `results/raw/prefill-chain`, never rebuilt.
- 16K fixture: `fixtures/qa-gt16k.json`, served by
  `fixtures/qa-gt16k-serve.tsv`; budget 32, decode 320, temp 0.6, top_p 1.0,
  effort high, `--no-wht`, seed `0x9e3779b97f4a7c15`.
- Score: `python scripts/qa-groundtruth.py --fixture fixtures/qa-gt16k.json
  --transcript <md> --gate 10`.
- Each SHA built in a worktree with `--target-dir target-serve`; fixtures/prompt-500k.ids
  copied into the worktree because serve reads it unconditionally.
- `DWM` held 4.52 GB of the 10 GB card for most of the session. Runs used
  `INKLING_BANK_GB=1.6`; where the same configuration was measured at the
  default 5 GB bank the failure set was identical (see honesty notes).
- One GPU job: `llama-server` killed on sight; competing GPU runs were
  stopped before each bank build.

## Bisect 1: 3b3dfd6 (10/10) -> 060bf6e (pre-merge)

`git bisect` in `wt-bisect`: good `3b3dfd6`, bad `060bf6e`, default two-pass
attention.

| commit | score | failing ids | note |
|---|---:|---|---|
| `3b3dfd6` | **10/10** | - | D1 era, default two-pass |
| `2fd8a31` | **10/10** | - | docs/attn-refine only |
| `242345a` | **10/10** | - | last good, docs only |
| `7e57012` | **8/10** | `k02`, `k10` | first bad; FFN control j=3 |
| `83d7358` | **8/10** | `k02`, `k10` | docs only, same binary as 7e57012 |
| `81c2b06` | **9/10** | `k02` | docs only |
| `060bf6e` | **9/10** | `k02` | pre-merge main, default two-pass |
| `060bf6e` `--fused` | **7/10** | `k02`, `k05`, `k10` | reproduces the documented pre-merge 7/10 |

`git bisect log`: `results/raw/regression-bisect/git-bisect.log`.

The documented "pre-fused-merge 7/10" is the **fused** arm. The same
pre-merge commit on the default two-pass path is **9/10**, so the table in
the handoff conflated the attention mode with the code drift.

## Controlled proof at 040f157 (same commit, same binary, only j=3 differs)

| env | score | failing ids |
|---|---:|---|
| `INKLING_OLD_FFNCTRL=1` | **10/10** | - |
| default (new j=3) | **8/10** | `k02`, `k10` |

This isolates the first drop to the `record_ctrl_v` j=3 path, not to the
bank layout, the 26 tail slots, or the docs in `7e57012`.

## Bisect 2: 040f157 (old j=3, 10/10) -> 060bf6e (old j=3, 7/10)

Holding `INKLING_OLD_FFNCTRL=1` fixed, `git bisect` gives:

| commit | score | failing ids |
|---|---:|---|---|
| `040f157` | **10/10** | - |
| `4c82baf` | **10/10** | - |
| `d4a511d` | **7/10** | `k01`, `k02`, `k10` |
| `5c7e06a` | **7/10** | `k01`, `k02`, `k10` |
| `012cacd` | **7/10** | `k01`, `k02`, `k10` |
| `060bf6e` | **7/10** | `k01`, `k02`, `k10` |

`fffe8b4` and `4027218` are **not testable from a clean checkout**: they
include shader `.spv` files that `012cacd` adds later. `4027218` also
hard-requires KV basis 1, so it cannot load `q16d1` at all. A shim build of
`4027218` with the five missing `.spv` files from `012cacd` still refused the
checkpoint (`predates the KV WHT rotation (basis 0)`), so `012cacd` is the
first buildable/loadable commit after them. The second bisect therefore
identifies `012cacd` as the first testable bad commit; the code it carries
also includes `4027218`.

`git bisect log`: `results/raw/regression-bisect/git-bisect-oldffn.log`.

## Inside 012cacd: dense alone is not sufficient

`012cacd` is the commit that selects the Q8_0 8-row warp and the
Q6_K/Q5_K/Q4_K 21/28-row `*_gemv_fast` kernels in `dense_mat`. Reverting
**only** that selection (new `INKLING_DENSE_FAST` flag, default off) does not
restore 10/10:

| config at `012cacd`, bank 1.6 | score | failing ids |
|---|---:|---|---|
| old FFN j=3, new dynk/dynv, fast dense | **7/10** | `k01`, `k02`, `k10` |
| new FFN j=3, new dynk/dynv, old dense | **7/10** | `k02`, `k06`, `k10` |
| old FFN j=3, new dynk/dynv, old dense | **6/10** | `k02`, `k05`, `k07`, `k08` |
| old FFN j=3, old dynk/dynv, fast dense | **7/10** | `k01`, `k02`, `k10` |
| **old FFN j=3 + old dynk/dynv + old dense** | **10/10** | - |

The default new-j=3/fast-dense configuration was reported 7/10 (`k01`,
`k02`, `k10`) in the handoff; it was not separately re-run at bank 1.6 in
this session. The measured old-j=3/fast-dense row has the same count and
failure set, and the new-j=3/old-dense row is also 7/10 with a different
failure set.

The 6/10 row is the important one: reverting a subset can make the keyword
count **worse**, because every numerically non-identical kernel changes the
sampled token stream. The count is not monotone in "correctness"; the failure
set is the evidence.

The full restore requires all three pre-change paths:
1. `7e57012` FFN control j=3 -> `l.record_ctrl` (m=1 prefill GEMM).
2. `4027218` dynk/dynv -> prefill GEMM at m=1.
3. `012cacd` dense -> one-WG-per-row Q8/Q6K/Q5K/Q4K GEMVs.

## Main verification (same source, flags only)

At `04dd2d9`, built from the three commits below, bank 1.6, default
two-pass:

| env | score | failing ids |
|---|---:|---|---|
| default (old paths) | **10/10** | - |
| `INKLING_DENSE_FAST=1 INKLING_FAST_DYN=1 INKLING_FAST_FFNCTRL=1` | **9/10** | `k02` |

This is the same binary; only the environment changes. The old defaults
recover the D1-era QA score on current main. This is a single-seed result;
the n=30 measurement below is the decision evidence.

## 3-seed decision (n=30)

Current main `8c38feb` with the three default-old commits, bank 1.6, q16d1,
16K, budget 32, decode 320. Same binary; only the three env flags change.
Seeds:

| label | seed |
|---|---|
| s1 | `0x9E3779B97F4A7C15` = 11400714819323198485 |
| s2 | `0x243F6A8885A308D3` = 2611923443488327891 |
| s3 | `0xB7E151628AED2A6A` = 13249961062380153450 |

| arm | s1 | s2 | s3 | total | union of failures |
|---|---|---|---:|---:|---|
| **all-fast** (`DENSE_FAST=1 FAST_DYN=1 FAST_FFNCTRL=1`) | 9/10 `k02` | 8/10 `k02`,`k05` | 8/10 `k02`,`k08` | **25/30** | `k02`, `k05`, `k08` |
| **all-old** (defaults) | 10/10 — | 7/10 `k02`,`k08`,`k10` | 7/10 `k01`,`k02`,`k10` | **24/30** | `k01`, `k02`, `k08`, `k10` |

Decision rule, fixed before the runs:

> all-fast >= **27/30** and within **2 questions** of all-old -> keep fast
> as default.
> all-fast <= **25/30** -> keep old as default; 11 ms is not worth a real
> quality drop.
> between -> report it and say it is undecided at n=30; do not pick a winner.

**Decision: all-fast is 25/30, in the <=25 bucket, so old stays the default.**
The fast paths remain behind their flags (`INKLING_DENSE_FAST=1`,
`INKLING_FAST_DYN=1`, `INKLING_FAST_FFNCTRL=1`) for re-testing.

The honest qualification is required here: all-old scored **24/30**, one
point *lower* than all-fast. A two-sided Fisher exact on 25/30 vs 24/30 is
**p = 1.0**. The measurement does not show that old is better; it shows the
two arms are indistinguishable at n=30. The rule's absolute threshold, not
a demonstrated quality difference, keeps old. If the rule is revisited, this
is the data point to argue from; do not describe old as the quality winner.

## The boundary, quoted

`k02` ("Who fetched the little princess's workbag...") needs the contiguous
token `Hippolyte`.

`242345a`, 10/10:

> "The answer is that the little Princess Bolkonskaya herself asked him to
> fetch her workbag ... Prince **Hippolyte**'s wife ..."

`7e57012`, 8/10 (`missing hippolyte`):

> "At Anna Pavlovna's soiree, it was Prince **HipHip poly Hippoly** ...
> I need to be exact rather than guess ... There is no explicit fetcher for
> the workbag ..."

`k10` (summary of Andrew/Pierre in the study) needs
`career|profession|guardsman|diplomatist` and a restless/dissatisfied term.

`242345a`, 10/10:

> "In the study, Prince Andrew is **restless and unsettled**; Pierre ...
> tells him he doesn't know whether to become a **guardsman** or an
> aide-de-camp/diplomatic aide ... He says he doesn't like either path ...
> his present life **does not suit him**."

`7e57012`, 8/10 (`missing career|profession|guardsman|diplomatist`):

> "Prince Andrew says that he goes to war because he cannot bear life at
> court; his present life **does not suit him** ... Pierre argues that wars
> are in the nature of men ..."

The model still knows the scene; the sampled text loses the exact keyword
forms. That is why a `cos 1.000000000` kernel A/B cannot predict the gate.

`k05` in the pre-merge fused arm (`060bf6e --fused`, 7/10) fails with
`missing 40000`; its answer talks around the cost without the number. The
fused 7/10 is `k02`, `k05`, `k10`; the two-pass 9/10 is `k02`.

## Speed: the dense kernels are not the 60 -> 77 ms cause

500K decode, `srv30`, decode 64, temp 0.6, fixed seed, `--no-wht`, bank 1.6
(the largest bank that fitted under the 4.52 GB DWM allocation):

| dense selection | p50 | tok/s | cold |
|---|---:|---:|---:|
| old one-WG-per-row | **108 ms** | **8.47** | 228.8 MB/tok |
| fast multi-row | **105 ms** | **8.55** | 237.2 MB/tok |

Fast is ~3 ms **faster** (2.8%), not slower. The m=1 hypothesis did not
hold at 500K.

The same 500K run with the three flags together:

| arm | p50 | tok/s |
|---|---:|---:|
| all-fast | **104 ms** | **8.64** |
| all-old | **116 ms** | **7.86** |

The 12 ms delta is the ~11 ms cost of the three reverts (mostly the FFN
control j=3: 7.9 ms; dense contributes the other way, ~3 ms faster when
fast; dynk/dynv ~0.06 ms). It is not a 60 ms reproduction.

The absolute p50 is bank-constrained: 1.6 GB bank vs the 5 GB bank of the
documented 60 ms run (49 MB/tok cold there, 219-240 MB/tok here). It is not
comparable to 60 ms and is not a claim about main's 77-87 ms.

The 60 ms commit `4027218` still does not build from a clean checkout, and
it cannot load `q16d1` because it hard-requires WHT basis 1. There is no
like-for-like 60 ms binary in the tree. The 77-87 ms drift therefore remains
unattributed to these kernel changes; the measured dense delta points away
from them, and the all-fast/all-old delta is the expected 11-12 ms, not the
missing 17-27 ms. The 60 ms absolute stays unreproducible. Do not invent a
culprit: bank shrink/cache state and co-tenant contention are the next
things to measure, not another kernel revert.

The finding that the dense fast kernels are faster at m=1 too (105 vs
108 ms) is recorded plainly: the speed drift is **not** explained by any of
the three substitutions.

## Fix

Three separate commits on main, each independently revertible:

| commit | default | opt-in |
|---|---|---|
| `7dbe648` | one-WG-per-row dense GEMVs | `INKLING_DENSE_FAST=1` |
| `055f907` | dynk/dynv prefill GEMM at m=1 | `INKLING_FAST_DYN=1` |
| `4c17a2f` | FFN control j=3 prefill GEMM | `INKLING_FAST_FFNCTRL=1` |

`INKLING_OLD_FFNCTRL` is still accepted as the explicit old switch. Main at
`04dd2d9` + these commits is 10/10 on the q16d1 16K gate, bank 1.6.

## The rule

> **A kernel A/B must be run at the shape the token uses (m=1) and gated on
> the QA set, not on cos alone.** `cos 1.000000000` at m=64 says nothing
> about argmax stability at m=1 after 48 visits and 24 layers.

The three substitutions all passed an isolated numerical check
(`cos 1.000000000`, `max_abs` 3.6e-7 to 3.9e-6) and still cost QA points.
The dense A/B was a 64-row shape; the token uses m=1. Measure the shape the
product runs.

## Raw artifacts

`results/raw/regression-bisect/`:

- `d1-3b3dfd6.*`, `2fd8a31499d8.*`, `242345aa5ead.*`, `7e57012d084a.*`,
  `83d73580f867.*`, `81c2b0613640.*` - bisect 1 transcripts and scores.
- `premerge-060bf6e-twopass.*`, `premerge-060bf6e-fused-bank16.*` - the
  two-pass 9/10 and fused 7/10 arms.
- `ffnctrl-old-040f157.*`, `ffnctrl-new-040f157.*` - same-commit j=3 A/B.
- `oldffn-*` - bisect 2; `densegate-*` - the 012cacd reversals.
- `main-allold-04dd2d9-bank16.*`, `main-allfast-bank16.*` - same-binary
  main A/B.
- `token512-olddense-012cacd-bank16.*`, `token512-fastdense-012cacd-bank16.*`
  - 500K speed.
- `git-bisect.log`, `git-bisect-oldffn.log`, `quotes.json`,
  `main-three-flags.diff`, `bisect-driver.log`.

## Honesty notes

- The gate is 10 questions with keyword rules. The prose is degenerate; a
  pass is a keyword hit, not a clean answer. Failure sets, not counts, are
  the primary evidence.
- Bank 1.6 was used because DWM held 4.52 GB. At 012cacd the fast-dense
  configuration was 7/10 (`k01`, `k02`, `k10`) at both 5 GB and 1.6 GB; the
  fused pre-merge arm reproduced the documented 7/10 (`k02`, `k05`, `k10`)
  at 1.6 GB. Bank size did not change the failure set where it was checked.
- `4027218` was tested only with five shim `.spv` files copied from
  `012cacd`; it then refused the basis-0 checkpoint. It is not a clean
  baseline and no score is claimed for it.
- Main moved from `094753c` to `04dd2d9` during the work. The final same-
  binary A/B is on `04dd2d9`; the earlier all-old 10/10 at `094753c` agrees.
- Co-tenant GPU jobs were preempted to keep one bank at a time. The
  contention is recorded in `bisect-driver.log`; no timing claim is made
  from a contended window.
