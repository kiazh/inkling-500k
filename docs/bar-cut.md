# Per-j control scratch: the true barrier count is 480-528, not 336

Status: **stopped before implementation.** CPU/source read-only; no GPU binary
was launched and the card was not touched. Worktree
`C:\Users\kiash\inkling-500k-wt\bar` (branch `bar-cut`, base `8c1363e`) contains
only this document. The main tree and the `swa` / `m1seq` worktrees are
untouched.

The plan says "per-j control scratch (-336), i.e. 7 barriers/visit x 48."
**That is a saving, not a count, and the 7 x 48 is the wrong factorisation.**
The true control path is **480-528 barriers/token**, and the per-j scratch
alone removes **240**; reaching -336 needs the fused gain/forget/apply kernel
as well. A single producer + single consumer barrier per visit (2) cannot
preserve the arithmetic: the five stages are true producer/consumer hazards.
Per the task's stop condition, no code change was made.

---

## 1. The per-j control path

The decode control path is `record_ctrl_v` (`serve-500k.rs:2048-2090`), called
for j=0,1,2 before attention (`:2446-2452`), and the j=3 FFN control after the
FFN (`:2554-2559`). The prefill path uses `record_ctrl`
(`prefill-chain.rs:2308-2342`), same five stages, with a separate barrier for
the `dmix -> dfin` copy.

Per `record_ctrl_v(j)`:

| # | barrier after | producer(s) | consumer(s) | why needed |
|---:|---|---|---|---|
| 1 | `msg_p*[j]` + `dmix->dfin` copy | msg writes `dpost`; copy writes `dfin` | `pair` reads `dfin,dpost`; `down_cur` reads `dfin`; `down_msg` reads `dpost` | true RAW |
| 2 | `pair` + `down_cur[j]` + `down_msg[j]` | pair writes `dinv`; down writes `dctrld,dctrld2` | `add` reads `dctrld,dctrld2`; later `apply` reads `dinv` | true RAW (down -> add); pair -> apply is ordered by later barriers |
| 3 | `add` | writes `dctrld` | `gain[j]`, `forget[j]` read `dctrld` | true RAW |
| 4 | `gain[j]` + `forget[j]` | write `dfn`, `dffnout` | `apply[j]` reads `dfn,dffnout` | true RAW |
| 5 | `apply[j]` | writes `dnq` / `dnk` / `dnv` (j=0..2) or `dfin` (j=3) | next stage (`pre_rest_v` / FFN) | true RAW |

`record_ctrl` (prefill and the default decode j=3) has the same five, plus a
separate barrier after `msg` for j<3 because the copy is its own dispatch: 7
barriers for j<3, 6 for j=3. `record_ctrl_v` merges msg and copy into the first
barrier: **5 for every j**.

### 1.1 The shared buffers

All four j share `dpost`, `dfin`, `dctrld`, `dctrld2`, `dinv`, `dfn`,
`dffnout`, and the `add` pipe; only the output planes `dnq/dnk/dnv/dfin` and
the weight/bias matrices are per j (`CtrlGpu` at `prefill-chain.rs:1517-1527`,
bindings at `:1915-1928`). This is why the j's cannot overlap today: j=1's
`msg` writing `dpost` is a WAR against j=0's `pair`/`down_msg`/`apply` reading
`dpost`, and similarly for `dfin`, `dctrld`, `dctrld2`, `dfn`, `dffnout`,
`dinv`.

---

## 2. The true count

Pass-0 visits do not run the control path; only `v.pass > 0` visits do. The
48-visit schedule is 12 loop layers x 3 passes; the pass-1/2 visits = **24**.
Each pass>0 visit runs the Q/K/V controls j=0,1,2 and the FFN control j=3.

| accounting | barriers/visit | visits | total |
|---|---:|---:|---:|
| `record_ctrl_v` j=0,1,2 (3 x 5) | 15 | 24 | 360 |
| default j=3 via `record_ctrl` (6) | 6 | 24 | 144 |
| outer consumer barrier after the 3 controls (`:2452`) | 1 | 24 | 24 |
| **default total** | **22** | **24** | **528** |
| fast j=3 via `record_ctrl_v` (5), no outer barrier | 20 | 24 | 480 |

The plan's 480 is the fast-j3/no-outer figure. The 1,915 total in the plan
includes this 480; the "336" is **480 - 144**, the saving of the full cut, not
the count. 336 / 48 = 7 is a coincidence of the full-cut saving divided by all
48 visits, not "7 barriers/visit."

What each part can remove:

| change | barriers removed | per token |
|---|---:|---:|
| per-j scratch for j=0,1,2 only, stage-grouped: 3 x 5 -> 5 per visit | 10/visit | **240** |
| fused `gain/forget/apply` (and `add` into it) for j=3: 6 -> 2 | 4/visit | **96** |
| **the plan's full cut** | 14/visit | **336** |
| a single producer + single consumer per visit (20 -> 2) | 18/visit | 432 — **not arithmetically possible** |

### 2.1 Why 2 is not possible, and why scratch alone is 240

The five stages are a **serial chain inside each j**: msg -> pair -> down ->
add -> gain/forget -> apply. A barrier is required after each stage because the
producer writes a buffer the next stage reads. Per-j scratch removes only the
**cross-j WAR** hazards (j+1 overwriting a buffer j still reads); it does not
remove the five within-j RAW hazards. The best a pure per-j scratch can do is
stage-group the three Q/K/V chains:

```
msg+copy j0,j1,j2 -> barrier
pair+down j0,j1,j2 -> barrier
add j0,j1,j2 -> barrier
gain+forget j0,j1,j2 -> barrier
apply j0,j1,j2 -> barrier
```

= 5 per visit for j=0..2, saving 10/visit = **240**. The j=3 chain runs after
the FFN and writes `dfin`; it cannot merge with the j=0..2 group, so it stays 5
or 6 unless its own `add/gain/forget/apply` is fused. The plan's -336 is
therefore **per-j scratch (240) + a fused j=3 (96)**; the fused kernel is a
separate change, not implied by the scratch.

The scratch set is also larger than the plan's "6 x 9 KB." `dfn` and `dffnout`
are 2304 x m x 4 = 9.2 KB at m=1; per j for three controls = 6 x 9 KB = 55 KB,
which is the plan's number. But the same overlap argument requires per-j
`dpost`, `dfin`, `dctrld`, `dctrld2`, and `dinv` too: 3 x (9.2 + 9.2 + 0.26 +
0.26 + 0.26) KB ~= 57 KB, plus the j=3 chain. The full per-visit scratch is
~112 KB, not 55 KB. The extra allocations are small, but the plan's "6 x 9 KB"
understates them.

---

## 3. Conclusion

**Stopped.** The true control barrier count is 480 (fast j=3) to 528 (default
j=3 plus the outer consumer), not 336. The 336 is the saving of the plan's
combined cut. The per-j control scratch alone removes 240; the remaining 96
needs a fused `add/gain/forget/apply` kernel for the FFN control. The requested
"one scratch buffer per visit with a single producer and a single consumer
barrier" would claim 432, but the five within-j RAW hazards make 2 impossible
without fusing the chain, which is a new kernel, not a scratch change.

No code was changed in the worktree; there is no diff to build. The main tree,
`swa`, and `m1seq` are untouched; no `serve-500k` or other GPU binary was run.

### If the 240-barrier scratch-only cut is still wanted

It is sound and quality-neutral:

1. Add per-j (`j=0..2`, and the j=3 chain) `dpost`, `dfin`, `dctrld`,
   `dctrld2`, `dinv`, `dfn`, `dffnout` to `Acts`/`CtrlGpu`; bind
   `record_ctrl_v`'s pipes to the j-specific ranges.
2. In `record_ctrl_v`, hoist the j loop **inside** each stage:
   `for j { msg+copy } barrier; for j { pair+down } barrier; for j { add }
   barrier; for j { gain+forget } barrier; for j { apply } barrier`.
   The j=3 chain stays after the FFN (5-6 barriers), or gets its own fused
   kernel for the last 96.
3. Gate: `INKLING_CTRL_SCRATCH=0` keeps the old serial path; run a 64-token 16K
   A/B on the control outputs (`dnq/dnk/dnv/dfin`) and require `max_abs == 0`
   (the arithmetic per j is unchanged; only the buffer addresses and the
   barrier grouping change). Then 16K QA 10/10 and the 500K paired p50
   (current two-pass 78 ms; fused 71 ms).

Expected: -240 barriers = 240 x 3.7 us = **0.89 ms/token [A]** at the
project's measured barrier floor; the full -336 is 1.24 ms [A] and needs the
fused j=3 kernel. The 500K p50 gate is 78 -> 76-77 ms if the barrier cost is
the only change, but the token A/B is the only thing that can confirm it.

---

# Implementation: per-j control scratch (branch `bar-scratch`, worktree `barscratch`)

Status: **implemented and built, not run.** Base `d83e8d1`. The card is free but other
gates own it; no GPU binary was launched.

## What changed

| file | change |
|---|---|
| `rust-engine/src/bin/prefill-chain.rs` | `CtrlGpu` keeps `msg_q: [Buf; 4]` so the msg pipe can be rebuilt against a different `dpost` |
| `rust-engine/src/bin/serve-500k.rs` | `CtrlScratch` (7 buffers x 3 j, 112 KB), `CtrlPipes` (per-layer pipes + 12 scratch DMats), `build_ctrl_scratch`, `build_ctrl_pipes`, `record_ctrl_grp`, `CtrlDiff`/`ctrl_diff_compare`, `--ctrl-diff`, `INKLING_CTRL_SCRATCH` |

Default is the scratch path; `INKLING_CTRL_SCRATCH=0` runs the old serial path in the same
binary. The j=3 FFN control is untouched: it runs after the FFN mix, reads the `dfin` that
mix wrote, and cannot share the j=0..2 group.

## The grouping, and why every barrier is still a true RAW

```
j=0..2: msg[j] -> dpost[j],  dmix row j -> dfin[j]        -> barrier (RAW: pair/down/apply read both)
j=0..2: pair[j] -> dinv[j],  down_cur -> dctrld[j], down_msg -> dctrld2[j] -> barrier (RAW: add reads the 64-wide pair)
j=0..2: add[j] in place on dctrld[j]                      -> barrier (RAW: gain/forget read dctrld[j])
j=0..2: gain[j] -> dfn[j], forget[j] -> dffnout[j]        -> barrier (RAW: apply reads both)
j=0..2: apply[j] reads dfin/dpost/dfn/dffnout/dinv, writes dnq/dnk/dnv -> barrier (consumer: pre_rest_v)
```

The cross-j WARs are what the scratch removes: `dpost`, `dfin`, `dctrld`, `dctrld2`,
`dinv`, `dfn`, `dffnout`. Nothing else is shared between j's: the weights are per-j, the
output planes are one per j, and `add` is in place on its own `dctrld[j]`.

Hazards checked one by one before writing the code:

- `msg` reads the state blocks and `msg_q`, writes only `dpost` (the pipe binds
  `[s3, s2, dummy, dummy, dummy, msg_q[j], dpost]`) — it does not read `dfin`.
- `pair` reads `dfin,dpost`, writes `dinv`; `down_cur/down_msg` read the same two, write
  `dctrld/dctrld2`. No member of stage 2 reads another's write.
- `add` reads and writes `dctrld[j]`; the shader is one output element per invocation
  reading the same index of two inputs, so in-place is safe within the dispatch (it was
  in place before too).
- `apply` reads `cur = dfin[j]` and `msg = dpost[j]`, which is why those two must be per-j
  and must survive stages 1..5.
- Stage 5 writes `dnq/dnk/dnv`, one plane per j, never aliased.
- The j=3 chain overwrites the shared `dpost/dfin/dctrld/dctrld2/dinv/dfn/dffnout`
  wholesale (stage 1 writes before anything reads), so its behaviour is unchanged.
- `record_ctrl_grp` is entered only when `m == 1` and `dv.ctrl` is non-empty; m>1 falls
  back to the serial path. The scratch DMats are built with `dense_mat`, same kernel
  selection as the shared ones.

## Barrier accounting as emitted

Counted mechanically in the built source (`gpu.barrier(cmd)` inside each function):

| path | barriers per ctrl visit | x 24 visits |
|---|---:|---:|
| before: `record_ctrl_v` x 3 j (5 each) + outer | 16 | 384 |
| after: `record_ctrl_grp` (5) + outer | 6 | 144 |
| **saving** | **10** | **240** |

The j=3 chain (6/visit through `record_ctrl`, or 5 with `INKLING_FAST_FFNCTRL`) and its
share of the 528 are untouched, as the design said.

## `--ctrl-diff`

Runs one real 16K token (`load_ckpt("c0", 16384)`, `record_token` at 16384). At every ctrl
visit it runs the serial path first, copies `dnq/dnk/dnv` to dump slot `[vi][0]`, barriers,
runs the grouped path, copies to slot `[vi][1]`. The control block is pure w.r.t. its
inputs (`dmix` and the four state blocks), so both paths see identical inputs. After the
token the host compares the two slots per visit and plane, byte for byte, and prints
`bits_diff` and `max_abs` (0/0 expected).

Cost when off: zero (one extra bool parameter). When on: the control block runs twice and
48 x 2 x 3 x 9 KB = 2.6 MB is copied.

## Build

```
CARGO_PROFILE_RELEASE_OPT_LEVEL=2 CARGO_BUILD_JOBS=1 cargo build --release --bin serve-500k \
  --target-dir C:\Users\kiash\inkling-500k-wt\barscratch\target-bars
```
`Finished in 21.5s`, 0 errors. (Plain -O3 OOMs rustc on this box, as the task noted.)

## Gates

1. `--ctrl-diff` on the 16K c0 checkpoint: every line `bits_diff 0  max_abs 0.000e+0`,
   last line `... 24 ctrl visits x 3 planes, 0 differ -> PASS`.
2. 64-token 16K transcript identical with the scratch path on vs `INKLING_CTRL_SCRATCH=0`,
   same seed.
3. 500K paired p50: current sustained two-pass 78 ms; expected 78 -> 76-77 ms if the
   measured 3.7 us/barrier floor holds (-240 x 3.7 us = 0.89 ms [A, projected]). Not a claim
   until the A/B reads it.


## G1 fix: `--ctrl-diff` uses the run's checkpoint, not `c0`

The first G1 run panicked before any comparison:

```
checkpoint c0: source stride 1024, target stride 16711, n_keys 16384
thread 'main' panicked at src\bin\serve-500k.rs:394:35:
range end index 1966080 out of range for slice of length 1390592
```

`c0` is a **1,024-key prefix** checkpoint (`kv48-c0-s05.bin` = 1,390,624 B = 32 header
+ 2 x 655,360 K/V + 79,872 history), so `load_ckpt("c0", 16384)` reads row 1,310,720 of a
1,390,592-byte payload. The hardcoded tag was the bug, not the diff.

Fixed in `--ctrl-diff`: it now loads `&ckpt_tag` at `ctx` - the checkpoint the chain was
built for - and records the token at `pos = ctx`, with the embedding token `doc_ids[ctx]`.
For the 16K gate that is `--ckpt-tag q16d1 --ctx 16384`, i.e. exactly the checkpoint the
normal QA run uses. No `c0` reference remains in the mode.

**Cwd note (measured, not a guess):** the engine reads `../fixtures/prompt-500k.ids`
relatively, so a worktree binary must be launched with the *main* `rust-engine` as cwd (or
with that file copied next to the worktree). The corrected command below does that.

### Corrected G1

```powershell
Set-Location C:\Users\kiash\inkling-500k\rust-engine
C:\Users\kiash\inkling-500k-wt\barscratch\target-bars\release\serve-500k.exe `
  ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag q16d1 --ctx 16384 --no-wht `
  --plan ..\fixtures\serve-500k-expert-plan.txt `
  --questions ..\fixtures\qa-gt16k-serve.tsv `
  --skip-fast-check --ctrl-diff
```

Expected: 72 lines (`24 ctrl visits x 3 planes`) each with `bits_diff 0  max_abs 0.000e+0`,
then `ctrl-diff: 24 ctrl visits x 3 planes, 0 differ, worst 0.000e+0 -> PASS`.

Rebuilt at opt-level 2 after the fix: `Finished in 21.53s`, 0 errors.
