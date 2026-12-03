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

---

# The expert union: pair table + pair-indexed launch (branch `spec-union`)

Status: **implemented and built, not run.** Base `d945c69`. No GPU binary was launched.

## What changed

| file | change |
|---|---|
| `shaders/spec_pair_table.comp` | 32 pairs -> distinct experts: `n_dist`, `dist_id/cnt/pair`, `pair_dslot`, padded `ids32` |
| `shaders/spec_gu_pair.comp` | IQ2_XXS gu GEMV, body identical to `iq2xxs_gemv_shape28`, indexed by pair |
| `shaders/spec_dn_pair.comp` | Q2_0 dn GEMV, body identical to `q2_0_gemv_dyn_ilp4`, indexed by pair |
| `shaders/spec_situ32.comp` | SiTU over 32 pairs, same math as `situ_rows` |
| `shaders/spec_wsum_rows.comp` | four weighted sums, ascending e, same order as `weighted_sum` |
| `shaders/spec_slot32.comp`, `spec_gather32.comp` | 32-request slot lookup and gather (miss layout `[count][ids 32][slots 32]`); the m=1 8-entry shaders are untouched |
| `serve-500k.rs` | `SpecScratch.pt/ids32/slots32/miss32`, `SpecUnionLayer`, `build_spec_union`, `record_experts_union`, `--expert-union-diff`, `LayerBank.store/gu_ty` |

One unioned visit is seven dispatches instead of 8 per-row launches (gu+dn x 4):
pair table, slot32, gather32 x2, gu (32 x 83), situ (576 WGs), dn (32 x 42), wsum (36 WGs).

## Bit-exactness

The gu and dn bodies are copied verbatim from the per-row kernels; only the
indexing changes: `x` row = `pair >> 3`, `y` = `pair * n_rows`, weights =
`slots32[pair_dslot[pair]] * rows_per_expert`. Every (pair, output row) therefore
runs the same `madd8`/`group2` trees and the same ascending-b 9-partial (gu) or
18-partial (dn) sum as the per-row schedule, so the outputs are bit-identical by
construction, not by tolerance. The situ and wsum keep their per-element order
(ascending e in wsum). The gate compares the four dmoe rows byte for byte.

## The one design deviation, and why

The design doc asks for the four x rows staged (36 KB) with the weights hoisted
into registers across the row loop. That form is bit-exact too, but it costs
either 36 KB + 1 KB of shared (1 workgroup per CU against 64 KB of LDS) or ~96
registers per thread for the 8 ib groups x 2 output rows + gathers. The shipped
gu kernel needs 6 WGs/CU to reach its 108 GB/s; dropping to 1 WG/CU trades the
byte win for a 6x occupancy loss on a kernel that is already bandwidth-bound.

This implementation keeps the shipped kernel's shape and gets the dedup from the
**launch order**: `grid.x = pair (32)`, `grid.y = output block`, so the 32 pairs
of one output block are adjacent in dispatch order and the workgroups that share
a distinct expert read the same 16 KiB tile inside one wave; the later siblings
hit in L2. DRAM fetches per visit fall from 32 expert-tiles to `n_dist` (19.3
measured), while L2 traffic stays at 32. It is the same physical byte reduction
with no register or shared-memory cost, and it is bit-exact trivially because
the kernel is the per-row kernel.

Risk, stated plainly: if the siblings are not co-resident (a smaller L2 slice,
a different scheduling order), the dedup degrades toward the per-row traffic.
The measurement below is what decides; the register-hoist form is the fallback
if it does not.

## Projection (arithmetic, labelled)

| term | per 4-row pass |
|---|---:|
| current expert reads | 2.07 GB |
| union expert reads | 0.86 GB |
| current expert time (2.07 GB at the measured ~50 GB/s) | 41.6 ms |
| union at the same 50 GB/s | 17.2 ms |
| union if L2 dedup only reaches half the siblings | ~29 ms |

`--expert-union-diff` reports the union size indirectly (the pair table's
`n_dist` is not printed yet; the trace-based 19.3 of 32 is from the design doc).
The pass gate is unchanged: `--spec-run 64`, `pass GPU submit->idle p50`.

## Limits

- The union gu kernel is IQ2_XXS (type 16) only. Layers whose gu type is 17/19
  keep the per-row schedule; the same template with `iq2xs_gemv_dyn_fast`'s body
  is the follow-up. `build_spec_union` prints nothing yet, so check the log for
  how many layers were unioned (it is `gu_ty == 16`).
- `--expert-union-diff` compares the four `dmoe` rows, not gu/dn directly. A bit
  difference in gu/dn that cancels exactly in the weighted sum would pass; the
  probability is nil, but it is not a per-stage compare.

## Gate

```powershell
cd C:\Users\kiash\inkling-500k-wt\specunion\rust-engine
.\..\target-specunion\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt `
  --spec-check 1 --expert-union-diff
```

Pass: every `expert-union-diff vNN L.. rows4 bits_diff 0 max_abs 0.000e+0` and
`... 0 differ, worst 0.000e+0 -> PASS`. Then the timing gate is G2
(`--spec-run 64`, pass p50; target <= 52 ms for the expert term to be off the
critical path, <= 60 ms for the pass).

Built with `CARGO_PROFILE_RELEASE_OPT_LEVEL=2 CARGO_BUILD_JOBS=1`, 0 errors
(51 s cold, 27 s incremental).

## Union coverage: IQ2_XS / IQ2_S / IQ1_S pair bodies

The first union landing covered only gu type 16 (IQ2_XXS), i.e. 7 of 24 layers. Three more
pair bodies are now copied verbatim from the shipped per-row kernels, with only the x/y/slot
indexing changed (pair -> x row `pair>>3`, y `pair*n_rows`, weight
`slots32[pair_dslot[pair]]`):

| gu type | body | shape | note |
|---|---|---|---|
| 16 IQ2_XXS | `spec_gu_pair` | 128 thr, 28 rows/WG | already there |
| 17 IQ2_XS | `spec_gu_pair_xs` | 512 thr, 112 rows/WG | new |
| 19 IQ1_S | `spec_gu_pair_1s` | 256 thr, 28 rows/WG | new, no signs buffer |
| else (22 IQ2_S) | `spec_gu_pair_s` | 512 thr, 112 rows/WG | new |

`build_spec_union` now selects by `lb.gu_ty` exactly as `build_bank` does, and requires only
`_grid` (IQ1_S has no signs table). The dn side already selected Q2_0 / NVFP4 by
`down_ty`. Expected coverage line: `spec union: 24/24 layers covered (dn ty 42: 17,
nvfp4: 7)`.

## Projection with full coverage (arithmetic, labelled)

| term | 4-row pass |
|---|---:|
| current expert reads | 2.07 GB |
| union expert reads | 0.86 GB |
| current expert time at ~50 GB/s in-graph | 41.4 ms |
| union expert time at the same rate | 17.2 ms |
| removed | **~24 ms of 442.8 ms (5.4%)** |

The pass then projects to ~419 ms, not 52 ms: the expert union is necessary but it is not
the pass's binding term (attention and the sequential per-row stages are). The L2-dedup
caveat from the first landing still applies: if the 32 sibling workgroups of an output block
are not co-resident, the DRAM saving degrades toward the per-row traffic.
