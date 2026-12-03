# m=4 speculative verification: implementation status

Branch `spec-verify`, worktree `C:\Users\kiash\inkling-500k-wt\spec`, from HEAD
`8c1363e`. Source and SPIR-V only; **no GPU binary was launched** (serve-500k,
prefill-chain and the shader tools other than `glslc` stayed closed; the card is
held for the SWA bit-exact check). Every number below is either a count from the
code or explicitly marked unmeasured. There is no fabricated timing.

## 0. One paragraph

The m=4 forward, the greedy accept loop, the stub drafter, the conv-history
repair and a `--spec-check` exactness harness are implemented in
`rust-engine/src/bin/serve-500k.rs`. Ten new shaders implement the four-row
dense/dot kernels, the batched head, the split-K four-query attention and the
four-row argmax/softcap. It compiles with
`CARGO_PROFILE_RELEASE_OPT_LEVEL=2 CARGO_BUILD_JOBS=1` (38 s cold, incremental
after that). The resident bank is the weight source; nothing in the m=1 path was
changed, so G1 can still be diffed against `token-bank51-verify.txt`. The one
piece that is **not** the designed kernel yet is the shared expert union: the
four rows' expert FFNs run sequentially on one scratch, which reads 4 x 0.86 GB
instead of the 2.07 GB union and dispatches 384 GEMVs instead of 96. Attention
*did* land as the split-K four-query kernel, not as the dense fallback.

## 1. What compiles

```
cd rust-engine
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL="2"; $env:CARGO_BUILD_JOBS="1"
cargo build --release --bin serve-500k
```

Result: `Finished release profile [optimized]` (warnings only, all pre-existing).
The new SPIR-V files are compiled with
`glslc --target-env=vulkan1.3 -O <name>.comp -o <name>.spv` and are committed
next to their sources.

New shaders:

| shader | role |
|---|---|
| `q8_0_gemv_rows4`, `q6_k_gemv_rows4`, `q5k_gemv_rows4`, `q4k_gemv_rows4`, `f32_gemv_rows4` | the m=1 GEMV shape with four accumulators. Same per-row expression order and same reduction tree, so row j is bit-identical to the m=1 kernel |
| `iq4xs_head_rows4` | one 246 MB head read for four logit rows, same per-row order as `iq4xs_gemv_warp` |
| `attn_fast_rows4` | split-K q4 attention, four queries per key decode (attn_fast launch + attn_prefill2's QPT reuse), per-query causal bound, tau and relative bias |
| `attn_fast_combine_rows4` | four-query partial combine, same sum order per query |
| `softcap_rows`, `argmax_rows` | capped logits and four greedy indices with a row stride |

The audit counter (`m1_note`) will report the remaining `prefill_gemm`
dispatches at m=4: the two dynamic K/V projections and the pass-1/2 FFN control
j=3 stay on the old path on purpose (the default m=1 path uses them and they are
not bit-identical to the fast control). That is also why the design's 12 ms FFN
control term is unchanged at m=4.

## 2. The graph

`record_token_spec` / `record_visit_spec` mirror `record_token` / `record_visit`
with four rows:

- `pre_rest_v4` and `record_ctrl_v4` are the existing m-aware helpers with the
  rows4 dense kernels swapped in. Norms, conv, KV append, ring `window_copy`,
  head_q/head_r and the append all already carried an `n_tokens` parameter and
  are called with 4.
- Global attention: `Attn4::dispatch` (`attn_fast_rows4` + combine), one
  partial set per (head, chunk, cluster), 520 floats per partial (4 maxima,
  4 denominators, 4 x 128 accs). At 500K this buffer is 48.9 MB.
- SWA attention: `LayerGpu::record_attn` with `m=4`, i.e. `attn_window`, which
  already has QPT=8, per-query causal/window bounds and the compact ring plane.
- FFN: depth mix, router rows (`router_top8_rows`, grid 4), then the resident
  bank per row. Per row the kernel stages that row's `dfn` in row 0 and the
  router's ids/gu_scale/eff_w in a spec scratch, runs
  slot_lookup -> gather -> gu -> situ -> dn -> weighted_sum, and copies the
  result into `dmoe[row]`. The bank LRU state is shared across the four rows;
  misses are gathered, so the arithmetic is exact.
- Head: `depth_mix_rows` over the five state buffers directly (no gather
  buffer), `rms_rows_w`, `iq4xs_head_rows4`, `softcap_rows`, `argmax_rows`.
  Only 16 B of indices are downloaded, not four 800 KB logit rows.
- Positions: `pos = q0 + A + 1` after a pass. Global KV is an absolute overwrite;
  the SWA ring has 64 rows of slack for a 4-row write-ahead.

The m=1 path is untouched. `Chain::new` takes `m=4` only when a spec flag is
present, because `Acts` must be four rows wide; the m=1 reference inside
`--spec-check` runs on the same allocation and still uses row 0, so its offsets
and kernels are unchanged.

## 3. The accept loop and the conv repair

```
drafts = stub(x0)                      # x0 repeated, or the oracle in --spec-exact
a      = pass(q0, [x0, d1..dk-1])      # one m=4 command buffer
A      = 0; while A < k-1 and drafts[A] == a[A]: A += 1
emit(a[0..=A]); pos += A + 1; x0 = a[A]
```

The only rollback is the integer `pos`, plus the 3-row short-conv history. The
implementation is a 7-row stack per history target:

```
rows 0..2  snapshot of the target before the pass
rows 3..6  the four batch rows, captured at the visit that writes the target
repair      target[lag] = stack[3 + A - lag]      lag = 0,1,2
```

The repair is pure `vkCmdCopyBuffer`, no kernel. It repairs **184 targets**, not
96: 24 layers x 4 buffers (l.hist), 20 slot states x 4 (pass 1/2 SWA slots) and
2 shared histories x 4. The design's 1.9 MB / 96 copies counted only l.hist and
missed the slot and shared histories. Measured from the layout, the arena is
**8.57 MB**, a pass issues about **1,020 copies / ~15 MB** (184 snapshot +
~284 capture + 552 repair); GPU cost is **unmeasured** and is expected to be
copy-launch bound (~1-2 ms), not the design's 0.02 ms. Batching the repair into
`copy_ranges` dispatches (6 ranges each) is the obvious next reduction.

`record_visit_spec` does not run `hist_step`/`copy_post` at all. No target is
read by a later visit in the same token (the shared K/V passes are read-only and
return from `pre_rest_v` before conv; shared post/FFN is written only by pass 2),
so captures plus the post-pass repair reproduce the m=1 end state, including the
existing quirk that `l.hist` for loop layers ends on pass 2's scratch rows.

`prev` and the block states are the two non-history jobs of `copy_post`; their
shared pipes are one-row-sized, so the spec path issues four-row copies itself.

## 4. `--spec-check` exactness

For each pass the harness runs the **normal m=1 forward four times on exactly
the same input tokens** (snapshot the history, run, restore), then the m=4 pass,
and requires all four argmaxes to be equal. This is the non-circular test of the
pass: same inputs, two paths, token-level equality. It also runs a greedy m=1
chain and requires the accepted prefix to equal it, which tests the loop and the
repair.

Modes:

- `--spec-check N`: constant stub (`x0` repeated), N emitted tokens, both
  references and the exactness assertion.
- `--spec-exact N`: oracle drafts (the greedy continuation), so every pass
  should accept all k-1 drafts; this is the four-row exactness stress.
- `--spec-run N`: no references, stub drafter, pass ms and e2e tok/s only.

One honest caveat: `--spec-check` runs its references on the same `m=4` chain
allocation. The m=1 kernels read row 0 only, so their offsets are unchanged, but
the first card run should also diff the transcript against the baseline file
(G1) to confirm that end-to-end.

## 5. Gates (exact commands)

Run from `rust-engine/` after the build. All use the srv30 snapshot and the
23-token `q_author` prompt, the same inputs as `token-bank51-verify.txt`.

G1 — 64 greedy ids bit-exact vs the baseline:

```powershell
.\target\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt `
  --spec-check 64 --decode 64 --spec-ids ..\results\raw\spec-verify\g1-ids.txt

python -c "import json; a=json.loads(open(r'..\results\raw\serve-500k\run.jsonl').readline())['answer_ids'][:64]; b=[int(x) for x in open(r'..\results\raw\spec-verify\g1-ids.txt').read().strip().split(',')]; print(len(a),len(b),a==b)"
```

Pass: the script prints `64 64 True`, and the run log says
`spec-check: PASS (... rows matched the m=1 forward exactly)`.

G2 — k=4 pass <= 60 ms p50 over 64 passes:

```powershell
.\target\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt `
  --spec-run 64 --decode 64
```

Read `pass GPU submit->idle p50` (the pass command buffer excludes the separate
repair buffer and the drafter). The design's projection is 73 ms; <= 60 is the
gate that keeps the A=0 case a win and is what reopens 50 tok/s if A reaches 2.
With the expert union missing, this pass will be **above** the projection
(4 x expert bytes, 384 expert dispatches); the term table's expert term moves
from 13-16 ms to ~4 x 10.4 ms unless the union lands. Do not read this run as a
falsification of the 73 ms projection; it is a different expert schedule.

G3 — e2e >= 20 tok/s:

```powershell
# same command with --spec-run 64; read "tok/s e2e"
```

The constant stub emits ~1 token/pass by construction (A=0), so this run cannot
pass G3 and is not evidence about the design: G3 needs the n=2 suffix drafter
from `scripts/spec-accept.py`, which is not in this landing. `--spec-exact`
prints the four-tokens-per-pass ceiling for the loop machinery (not a realistic
acceptance), which isolates "does the loop cost more than the bare pass".

## 6. What is not done

1. **The expert union kernel (the single hardest piece).** The bank kernels
   stage one x row in shared and write `y[e * n_rows]`; the four rows have four
   different x rows and 32 (row, expert) pairs, 19.3 distinct per visit. The
   clean kernel is a pair-table dispatch: `pair -> (token row, expert id)`,
   four x rows staged (4 x 2304 floats = 36 KB, or an x-row pointer table in
   shared for the down GEMV), one weight read per distinct expert, `y` per
   (row, expert), then four weighted sums and one m-aware FFN post. It removes
   1.37 GB of redundant expert reads and 288 of the 384 GEMV dispatches. This is
   the remaining work for G2.
2. **Pre-recorded position variants (§2.4 of the design).** The implementation
   records one pass command buffer after the previous A is known, so it does not
   hide ~2 ms of CPU recording behind the 73 ms pass. The variant machinery is
   mechanical (four buffers differing only in `q0'` and the repair's `A`), but
   it is not wired. `--spec-run`'s pass ms excludes recording, so G2 is not
   affected; G3 would be.
3. **The real drafter.** Only the stub and the oracle exist. The n=2 suffix
   copy drafter and its GPU probe are the binding term for tok/s, per the design.
4. **The SWA bit-exactness check.** The card is held for it; no GPU run was made
   here. `--spec-check` compares against the m=1 forward, which uses the
   two-pass SWA path, while the spec path uses `attn_window`. If the first card
   run fails only on SWA layers, that is the pair to bisect first (extend
   `Attn2`'s SWA dispatch to n_q=4 instead of `attn_window`).
5. **Memory.** The spec path adds 48.9 MB of attention partials, 6.4 MB of head
   logits/capped, 8.6 MB of history arena and a few hundred KB of scratch on top
   of the existing 48 MB score plane. The 500K device-local heap has little
   headroom; if allocation fails, free the score plane when the reference path
   is not two-pass, or store the attention partials for two queries at a time
   (2 x KV read, 24.5 MB).

## 7. Diff

`git show --stat spec-verify` (this commit):

- `rust-engine/src/bin/serve-500k.rs`: +~1150 lines, the spec block, the
  accept loop, `--spec-check/--spec-exact/--spec-run/--spec-ids`, and the
  `m=4` activation allocation in spec mode.
- 10 new `.comp` + 10 new `.spv` under `rust-engine/shaders/`.

The existing m=1 functions and all committed SPIR-V are byte-identical to HEAD.

## 8. First card run (2026-12-03): G1 failed, and what it named

Raw: `results/raw/spec-verify/g1.log` (main worktree). 63 passes for 64 emitted
tokens, so A=0 throughout; `pass GPU submit->idle p50 442.8 ms`; 206 mismatches.
The m=4 row 0 matched the m=1 row 0 on most passes, but **rows 1-3 returned the
same argmax as row 0 on every pass**. For example, at the pass starting
pos 500078 with x0 150816, the m=1 rows were 152912 / 196980 / 54 / 145869 and
the m=4 rows were 152912 / 152912 / 152912 / 13. This is a row-collapse
signature, not a random divergence; the first stage to check is the first
attention (visit 0 is SWA).

### 8.1 Fixed: the history snapshot order

`SpecHist::snapshot` copied the target's three slots in forward order
`[t-1, t-2, t-3]` into stack rows 0..2, but the repair assumes the stack is
`[t-3, t-2, t-1]` so that `target[lag] = stack[3 + A - lag]` gives
`[row A, row A-1, row A-2]`. With the forward order, lag 1 read `t-3` instead
of `t-1` for every A, i.e. every repaired history was wrong from the first
pass onwards. The snapshot now writes the slots in reverse order (slot 2 -> row
0, slot 1 -> row 1, slot 0 -> row 2). This is a definite bug and is fixed.

### 8.2 New diagnostics (source only, not yet run)

- `--spec-check N` now downloads the four m=4 logit rows before argmax and
  prints, per row, `max_abs` and `cos` against the corresponding m=1 logit row
  and `max_abs` against m=4 row 0. If the rows are identical to row 0 the
  collapse is in the model state; if they differ, the argmax/head is separate.
- `--spec-stage` dumps nine per-visit buffers (`dnorm`, `dq`, `dk`, `dv`,
  `dattn`, `do`, `dpost`, `dmoe`, `prev`) for the m=4 pass and for the four m=1
  reference tokens at every visit, diffs them on the host, and prints
  `FIRST DIVERGENCE: visit V (layer L pass P) BUFFER row R max_abs ...` plus the
  visit-0 row-collapse numbers. This names the first differing stage in one run.
- `--spec-breakdown` runs the pass at the same position under seven ablation
  masks (`head-only`, `no-attn`, `no-experts`, `no-router`, `no-pre`,
  `no-post`, `no-ffnpost`, `no-copies`) and prints p50 ms for each.
- The pass now reports the history-repair p50 and the bank counters per pass
  (`hits / misses / evictions / cold MB`), which is the decisive number for the
  442.8 ms question.

Commands:

```powershell
# name the stage (one pass, all visits dumped)
.\target\release\serve-500k.exe ... --spec-check 1 --spec-stage
# speed ladder at the 500K position
.\target\release\serve-500k.exe ... --spec-breakdown 1
```

### 8.3 What the SPIR-V already rules out

The compiled `attn_fast_rows4.spv` was inspected directly: the q loads use
`t*n_heads*hd` (four distinct bases), the rel-bias rows use `(t*n_heads+h)*16`,
the tau push members 13..16 are selected per query, and the partial writes are
`pbase + t`, `pbase + 4 + t`, `pbase + 8 + 128*t` for t=0..3. So a gross
"all rows are row 0" bug *inside the new attention kernel* is not present. The
remaining row-collapse candidates are the attention inputs feeding it (the
first visit is SWA `attn_window`) or a state buffer that is not four rows wide.
`--spec-stage` will name it at visit 0.

### 8.4 The 442.8 ms: what to measure first

The pass is 443 ms against the design's 73 ms [P]. The likely dominant terms,
in order, are the per-row expert schedule and its bank behaviour:

- 384 expert GEMVs (4 rows x 96) instead of 96, and four sequential slot
  lookups per visit. The design's "k=4 needs no bank growth" (97.5% of visits
  fit the 26-slot tail) assumed **one union lookup** per visit; four lookups can
  evict each other and stream the misses from the 4.0 GB host store. The m=1
  run measured 42 MB/token cold; a 4x cold term at the same rate is a
  several-hundred-ms term. The new `cold MB/pass` counter confirms or kills
  this on the next run.
- The rows4 dense/loop GEMVs: same 1.7 GB read, 4x the dots; 12-45 ms
  depending on whether the 64-thread, one-WG-per-row shape stays bandwidth
  bound at four accumulators. `--spec-breakdown no-pre/no-post` separates them.
- Split-K attention: 5.23 GB read once, 4x QK/AV; ~25-40 ms.
- History repair: 184 sites x 3 copies, plus the 9-buffer stage dump only when
  enabled; the new `history repair p50` line measures it directly. The repair
  is a separate buffer with a queue-idle wait, so it is not in the 442.8 ms
  pass number.

The union kernel (being built separately) removes the first two: one lookup per
visit, at most 26 slots, 2.07 GB union bytes and 96 GEMV dispatches.

## 9. Stage run: root cause of the "row 1-3" mismatches

The stage run printed:

```
stage visit 0 collapse (rows 1..3 vs row 0): dnorm/1 0.0e0 ... dattn/1 4.7e0 ...
FIRST DIVERGENCE: visit 0 (layer 0 pass 0) dnorm row 1 max_abs 1.257e1 vs m=1
```

The four m=4 `dnorm` rows are identical (correct: the stub drafts are the same
token four times, and layer 0 has no state), while the reference row 1 differed
by 12.57. The cause was in `--spec-check`, not in the model: the "same-input"
reference loop fed each token's **output** back (`input = out`), so it ran the
greedy chain and compared the m=4 draft rows against a reference decoding a
different token. `dnorm` row 1 was the norm of `embed(g0)`, not
`embed(draft0)`. Fixed: the reference now feeds `same[j]` literally; only the
greedy reference (B) feeds its own output back. The per-visit dump and the
logit-row compare remain in place as the exactness proof.

The same run's numbers also answer the speed question: `cold 177.3 MB/pass`
against 42 MB/token in the m=1 baseline, i.e. **4.2x the host-store traffic**,
plus 4x the 96 expert GEMVs. At the baseline's effective cold rate this is the
dominant term in the 457.5 ms pass. That is the per-row slot schedule thrashing
the 26-slot tail; the union kernel (one lookup/visit) removes it.

## 10. Stage run 3: visit-major scan and the visit-0 table

`stage3.log` (one pass, `--spec-stage`): the same-input reference is now fixed
and the pass reports `pass p50 448.6 ms`, `history repair 1.23 ms`,
`expert cold 61.1 MB/pass`, `dispatch 3544 barrier 2979 copy 2310`. The final
logit rows differ from m=1 by `row0 max_abs 1.025e1 cos 0.9487`, row1 8.88 /
0.9443, row2 7.78 / 0.9707, row3 8.09 / 0.9623. The first reported divergence
was `visit 1 dnorm row 0 1.925`.

That scan was buffer-major: dnorm is buffer 0, so it reported visit 1/dnorm
before ever testing visit 0's dattn. `dump_report` now scans visit-major and
prints a visit-0 table of all nine buffers and all four rows against the m=1
reference (`visit 0 vs m=1: dnorm/0 ... dattn/0 ... prev/3 ...`). One run names
the visit-0 dattn/prev numbers.

Reading the cold difference: both logs have the identical bank plan (pin
3.56 GB, tail 26/layer, same 24 expert-byte counts). g1 averaged 177.3 MB/pass
over 63 advancing positions; stage3 is one fresh pass (25 misses/evictions,
61.1 MB). The pass times are 442.8 vs 448.6 ms, a 1.3% difference, so the 3x
cold difference does **not** explain the 443 ms. The +5.8 ms in stage3 is the
`--spec-stage` dump copies (2310 copies in the pass, including 432 dump
copies). The 443 ms is in the kernels/dispatches, not the host cold.
