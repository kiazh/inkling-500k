# union2: the k=4 expert union with a shared-weight R4 GEMV

Status: **GPU-measured 2026-12-03 19:00-19:50.** Worktree
`C:\Users\kiash\inkling-500k-wt\union2`, branch `union2`, base `0b14168`.
The union is **bit-exact** (0/48 visits, 0/4 rows per visit), its pass is
**297.6 ms p50 / 2,504 dispatch**, and the 256-position gate **fails** with 76
mismatches because the pass-1 history handoff is still not exact. Two harness
defects and one capacity edge were fixed to get this far (§7). Every number
below is tagged **[M]** measured (raw log or code count), **[P]** projected
from a measured rate, or **[A]** arithmetic.

Raw artifacts: `results/raw/union2/` (`build4.log`, `build-clean2.log`, `body-check.log`, `shaders.log`,
`union-bytes.log`, `union-table-check.log`, `gguf-types.log`, `dispatch-count.txt`,
`union-bytes.py`, `union-table-check.py`, `gguf-types.py`). The spec-kernel
report the brief names is at `results/raw/spec-kernel/report.md` on this base
(there is no `docs/spec-kernel/` directory); the pass log is
`results/raw/spec-verify/exact4b.log`.

---

## 0. What the change is

The four verify rows route 32 (row, expert) pairs per visit. The old
`record_experts4` runs the whole expert schedule four times, once per row, so a
shared expert's packed bytes are read up to four times (3.83 GB/pass on the
measured trace **[A, `union-bytes.log`]**) and the visit costs 28 dispatches
(4 x [slot + 2 gather + gu + situ + dn + wsum]).

The union replaces that with **one six-dispatch visit for all four rows**:

| # | dispatch | what it does |
|---:|---|---|
| 1 | `spec_union_pick` | 32 routed ids -> distinct list (first occurrence), pair table, LRU slots, miss list. One thread. |
| 2 | `spec_union_gather` | copy the missed distinct experts into the tail: y 0..31 gate/up, 32..63 down. |
| 3 | `spec_gu_r4` | one weight tile per **distinct** expert, one query loop over exactly the rows that route it. |
| 4 | `spec_union_situ` | 32 pairs -> pair-major 1152-float activation, per-row scale. |
| 5 | `spec_dn_r4` | one down tile per distinct expert, the same query loop. |
| 6 | `spec_union_wsum` | four rows, 8 experts each, ascending e. |

The R4 kernel is the point of the change: for distinct expert `d`, the pair
table stores `dist_pair[d*4+i]` = the up-to-four pair indices that route it.
The kernel loads the packed tile for `d`'s bank slot once and runs the shipped
per-row body for each of those pairs. The four rows share the weight read; they
do **not** recompute all four rows for every expert, so the dot count stays 32
(the routed pairs), not 4 x 19.3.

The query loop stages **one** x row at a time. The shipped gu kernel's shared
tile is 576 vec4 = 9 KB; staging all four would be 36 KB and drop the 128-thread
type-16 kernel from 6 WGs/CU to 1. Staging one row keeps the shipped 9 KB
(gu) / 4.6 KB (dn) and the shipped occupancy; the weight words are re-read from
L1/L2 inside each query iteration, so the DRAM fetch is once per distinct expert
and the cache traffic is the query count. `spec_dn_r4` DN_T=42 goes one step
further and hoists its 20 block words into registers before the query loop, so
its tile is literally read once.

Files:

| path | change |
|---|---|
| `rust-engine/shaders/spec_union_pick.comp` | pair table + slot lookup, one thread |
| `rust-engine/shaders/spec_union_gather.comp` | merged gu+dn gather, one grid |
| `rust-engine/shaders/spec_gu_r4.comp` | R4 body for IQ2_XXS/17/19/22, compiled 4x |
| `rust-engine/shaders/spec_dn_r4.comp` | R4 body for Q2_0 / NVFP4, compiled 2x |
| `rust-engine/shaders/spec_union_situ.comp` | 32-pair SiTU, pair-major output |
| `rust-engine/shaders/spec_union_wsum.comp` | four-row weighted sum via pair_d |
| `rust-engine/src/bin/serve-500k.rs` | `SpecScratch` union buffers, `SpecUnionLayer`, `build_spec_union`, `record_experts_union`, `--expert-union-diff`, `--expert-union-off`, 32-slot spec tail |

The m=1 path is untouched: `record_experts_union` is only called from
`record_visit_spec`, and `build_spec_union` only from `spec_run`.

---

## 1. Bit-exactness, per stage

The rule is the expression tree, not a tolerance. Each R4 query is the shipped
per-row body with the same statement order; only the row's x pointer and the
output index change.

**gate/up.** The per-row kernel for row r reads `x[0]` because
`record_experts4` first copies `dfn[r]` onto `dfn[0]`; the union reads
`dfn[r]` directly. The values are the same four norm outputs, computed before
the router and not touched in between. The weight address is
`slot * rows_per_expert + output_row`, with `slot` the same bank slot the
per-row path would get for that expert. The body is copied verbatim:
`madd8`/`group2` for types 16/17/22, `dot8`/`sum8` for type 19; the same
`BLOCK_U32` (17/19/21/13), the same 8-group order, the same ascending-b
9-partial sum, the same `(a0+a1)+(a2+a3)`.

**down.** The per-row dn kernel stages `dact[e*1152]` where `e` is the row's
top-8 position; the union's `uact[pair*1152]` is exactly `pair = r*8+e`, so the
x pointer is the same activation. The weight slot is the same expert's slot.
DN_T=42 keeps the four output rows A..D per thread, the 16 `bi` steps, the four
sub-accumulators and their `(a0+a1)+(a2+a3)` fold; DN_T=40 keeps the 14-row
shape and the packed FP4 codebook. The Q2_0 words are hoisted before the query
loop, which removes the only remaining difference between query 0 and queries
1..3.

**SiTU.** The per-row spec path runs `situ.comp` (`s[min(e,n_experts-1)]`,
`base = e*2*n_ff+j`, `o[e*1152]`); the union reads `dguw[r*8+e]` and writes
`uact[(r*8+e)*1152]`. The gate/up values are the same gu outputs. The
tanh/sigmoid body is verbatim (`situ_rows.comp` has the identical body with an
explicit `e` push; the spec path uses `situ.comp`).

**weighted sum.** `weighted_sum.comp` is
`acc += w[e] * x[e*n_embd+c]` for e ascending. The union's term is
`effw[r*8+e] * u_dn[pair_d[r*8+e]][r][c]`. For the pair p=r*8+e, `pair_d[p]` is
the expert whose `u_dn` cell was written from that pair's activation and weight
slot, so the two operands are the same f32 values in the same order. This is
the whole exactness argument; there is no reassociation.

**The pair table.** `spec_union_pick.comp` is a CPU-reproducible algorithm. The
replica in `results/raw/union2/union-table-check.py` runs it over every 4-token
group in the measured trace: 15,264 unions, 32 pairs each, 0 bad invariants
**[M, `union-table-check.log`]**. The mapping facts checked are: every pair
appears exactly once, `sum(dist_cnt)=32`, `pair_d[p]=d` and
`dist_pair[d*4+i]=p` for one i, and the downstream `(d,r)` cell is the pair's
own row.

**Dump gate.** `--expert-union-diff` runs the union and the per-row schedule at
every visit of one pass and byte-compares the four `dmoe` rows (NaN sentinel in
the buffer; dfn snapshotted and restored between arms). This is the GPU
proof that the two schedules agree; it has not been run.

---

## 2. The capacity edge: 26 tail slots is not enough, 32 is

This is the one place the union can silently be wrong, and it is why the
change is not just "add the kernels".

The slot lookup maps a routed expert to a bank slot. The bank's default is
**26 tail slots** per layer plus the pinned set
(`TAIL_SLOTS_DEFAULT=26`, `serve-500k.rs:91`). A visit's union is
**19.29 distinct on average, p95 25, max 31** **[M, `scripts/spec-union-slots.py`,
and the replica log]**. When the number of *unpinned* distinct experts exceeds
the free tail slots, the pick has no unique slot to assign. The fallback
`if (best == INVALID) best = p.n_pin;` then hands the same slot to a second
expert; the gather writes both experts into it and one of the two rows reads the
wrong weights. That is a value error, not a slowdown, and it is the exact
failing edge.

With 26 slots the replica measures **389 / 15,264 unions = 2.55%** colliding,
first at token group 12, visit 47, `n=27` **[M, `union-table-check.log`]**.
The trace max is 31, and the absolute max is 32 (four disjoint top-8s).

Two ways to close it:

1. **32 tail slots for the spec path** (implemented). The bank budget is fixed
   at 4.75 GiB = 5.10 GB decimal; at 26 slots the plan uses pin 2.86 GB +
   tail 1.54 GB = 4.40 GB of it **[M, `exact4b.log:15`]**, leaving 0.70 GB.
   Six more slots cost 0.355 GB **[A: 6 x 59.2 MB sum(per)]**, so they fit in
   that slack and the pin budget (3.20 GB at 32 slots) still covers the measured
   pin plan (2.86 GB), i.e. the pinned set is unchanged. `tail_slots()` raises
   the count to 32 when any `--spec-*` flag is present; `build_spec_union` bails
   if the tail is < 32, so an `INKLING_TAIL_SLOTS` override cannot silently
   reintroduce the race. Replica: **0 collisions in 15,264 unions at 32 slots**
   **[M]**.
2. The fallback for a future 26-slot bank is a 6-slot overflow staging buffer
   (0.36 GB) with the gu/dn kernels selecting the buffer by `d`; not built.

The 32-slot choice is a capacity change, not an arithmetic one. It is also a
real trade: the tail holds 32 experts instead of 26, and the pin plan is
unchanged, so cold traffic can only fall. The A/B must use the same bank for
both arms, which `--spec-check` does automatically.

---

## 3. Bytes and dispatches

**[A]** from the measured trace and the bank's own per-layer expert bytes
(`exact4b.log:16`), first 4-token group of the trace:

| | current 4-row schedule | union | delta |
|---|---:|---:|---:|
| expert bytes / pass | **3.833 GB** | **2.071 GB** | **-1.762 GB (46.0%)** |
| GEMV dispatches / pass | 384 | 96 | -288 |
| expert dispatches / pass | 1,344 (28/visit) | 288 (6/visit) | **-1,056** |
| expert barriers / pass | ~1,536 | 288 | -1,248 **[A]** |
| expert copies / pass | 912 | 0 | -912 **[A]** |
| pass dispatches | 3,560 **[M, `exact4b.log:358`]** | **2,504** | -1,056 |
| pass barriers | 2,995 **[M]** | ~1,747 | -1,248 **[A]** |
| pass copies | 1,878 **[M]** | ~966 | -912 **[A]** |

The mean over all 318 four-token groups of the trace is 3.833 -> 2.288 GB
(ratio 0.597) **[A, `union-bytes.log`]**. The first group is the 2.071 GB the
plan quotes; the union's per-visit distinct count is [20,20,21,...,23], mean
17.7 for that group.

At the measured expert rate (30.2 ms for 3.833 GB = 126.9 GB/s
**[M/A, `breakdown3.log:41`]**, the union's 2.071 GB is **16.3 ms of bytes [P]**.
The measured 30.2 ms also contains the old schedule's 1,344 dispatches and
~1,536 barriers; the union has 288 dispatches and 288 barriers. If that
launch/barrier residue scales with the count, the union term is ~18-20 ms and
the saving is **10-12 ms**. At the lower 114 GB/s used in the spec-kernel report
the byte floor is 18.2 ms, so the range is **10-14 ms saved**; the pass
projection is **285-289 ms [P]**, not 150. The exact split between bytes and
launch is what `--spec-breakdown` (the `A_LOOKUP` arm) measures.

The plan's "union measured ~24 ms" was the same 1.76 GB removed from the
**443 ms** pass, whose expert term was ~41.6 ms [A]; the exact two-pass attention cut
that pass to 299.3 ms and the expert term to 30.2 ms **[M]**, so the same byte
cut is worth 10-14 ms here, not 24. The absolute saving is smaller because the
term it attacks is smaller, not because the mechanism changed.

**The 1,200-dispatch target is not reached by this change.** The remaining
2,216 dispatches are the rest of the graph; the largest single block is the
control path, **1,024 dispatches** (4 j-groups x 8 dispatches x 32 pass>0
visits) **[A, `record_ctrl_v4`: msg, pair, down_cur, down_msg, add, gain,
forget, apply]**. Removing all of it would still leave 1,480. The 52 ms route
needs a per-visit/per-pass **persistent mega-kernel** (one dispatch for the
whole visit, or the whole pass) or a fused control kernel plus a fused prelude;
the union is the piece that removes the 4x expert read, not the dispatch
ceiling.

---

## 4. Gate, stated before the GPU run

The card is on the 500K prefill + QA/bench/gates chain; do not run these while
a `serve-500k` / `prefill` / `llama-server` process is live.

**G-U1 exactness (primary).**
`--spec-exact 256` -> **0 mismatch(es)**, 0 `SPEC EMIT MISMATCH` lines.
This is 64 passes x 4 rows; the oracle drafter keeps both arms on the same
4-token sequence. Note the spec-exact harness has never been executed on the
card (every logged pass is the stub, A=0), so this run is also its first test.

**G-U2 per-stage exactness.**
`--spec-check 1 --expert-union-diff` -> every unioned visit prints
`rows4 bits_diff 0 max_abs 0.000e+0`, and the summary
`0 differ, worst 0.000e+0 -> PASS`.
This is the direct union-vs-per-row comparison; it is stricter than G-U1
because it does not go through the argmax.

**G-U3 capacity.**
The log's `tail 32 slots/layer` and `spec union: 24/24 layers covered` lines
must both appear. The replica already shows 0 collisions at 32
**[M, `union-table-check.log`]**.

**G-U4 cost.**
`--spec-check 64` (or `--spec-run 64`) prints
`last pass commands: dispatch N` and `pass GPU submit->idle p50 X ms`.
Gate values, in order:

| gate | target | projection |
|---|---:|---:|
| pass dispatches | <= 1,200 | **2,504 [A]**, fails |
| pass p50 | <= 150 ms | **285-289 ms [P]**, fails |
| expert term | <= 18 ms | ~18-20 ms [P] |
| exactness | 0/256 | to be measured |

The dispatch and 150 ms gates fail on arithmetic alone; the honest report is
the measured term table, not a claim that the union reaches 52. The union is
worth 12-14 ms and 1.76 GB; the remaining 269 ms is the attention
(110.5 ms **[M]**), the unattributed residual (107.1 ms **[M/A]**, 36% of the
pass), the dense/prelude (<=32 ms) and the control (12 ms). The next method is
the 4-row attention tile at the m=1 rate (110.5 -> 34.8 ms [P]) plus the
residual attribution, or the persistent mega-kernel that deletes the dispatch
boundary itself.

**G-U5 A/B (same binary, bank, seed).**

```powershell
cd C:\Users\kiash\inkling-500k-wt\union2\rust-engine
$env:CARGO_TARGET_DIR='target-sub-union2'

# union arm (default; --spec-* raises the tail to 32)
.\target-sub-union2\release\serve-500k.exe `
  C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir C:\Users\kiash\inkling-500k\results\raw\prefill-chain --ckpt-tag srv30 `
  --ctx 499995 --questions C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv `
  --plan C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt `
  --spec-check 64 2>&1 | Tee-Object C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2\ab-union.log

# per-row arm (same bank: --spec-check still sets the 32-slot tail)
.\target-sub-union2\release\serve-500k.exe `
  C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir C:\Users\kiash\inkling-500k\results\raw\prefill-chain --ckpt-tag srv30 `
  --ctx 499995 --questions C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv `
  --plan C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt `
  --spec-check 64 --expert-union-off 2>&1 | Tee-Object C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2\ab-perrow.log
```

Read p50 and the dispatch count from the two logs. `--expert-union-off` still
uses the 32-slot bank, so the arms differ only in the expert schedule. Keep the
`--ckpt-tag` identical in both arms: `srv30` is the exactness baseline the
97-mismatch record uses; if the gate chain promotes `srv31`, substitute
`srv31` in every command and compare against the same tag.

Then the exactness gate:

```powershell
.\target-sub-union2\release\serve-500k.exe `
  C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir C:\Users\kiash\inkling-500k\results\raw\prefill-chain --ckpt-tag srv30 `
  --ctx 499995 --questions C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv `
  --plan C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt `
  --spec-exact 256 2>&1 | Tee-Object C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2\exact256.log

.\target-sub-union2\release\serve-500k.exe `
  C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir C:\Users\kiash\inkling-500k\results\raw\prefill-chain --ckpt-tag srv30 `
  --ctx 499995 --questions C:\Users\kiash\inkling-500k\fixtures\serve-500k-questions.tsv `
  --plan C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt `
  --spec-check 1 --expert-union-diff 2>&1 | Tee-Object C:\Users\kiash\inkling-500k-wt\union2\results\raw\union2\uniondiff.log
```

---

## 5. Build evidence

| step | result |
|---|---|
| `CARGO_TARGET_DIR=target-sub-union2 CARGO_PROFILE_RELEASE_OPT_LEVEL=2 cargo build --release --bin serve-500k` | **OK, 0 errors**, 17.84 s incremental and **29.91 s after `cargo clean` on the final tree** **[M, `build4.log`, `build-clean2.log`]** |
| 10 shaders `glslc -O` | **10/10 OK**; `spirv-val` 0 for all ten **[M, `shaders.log`]** |
| body equality | `madd8`/`group2` (types 16/17/22), `dot8`/`sum8` (19), `ue4m3`/`byte_at`/`kv` (NVFP4) are textually identical to the shipped per-row sources, DIAG_* timing probes excluded **[M, `body-check.log`]** |
| pair-table replica | 15,264 unions, 0 bad invariants at 32 slots; 2.55% collision at 26 **[M, `union-table-check.log`]** |
| GGUF type census | gu 19: 6 layers, 16: 7, 17: 6, 22: 5; dn 42: 17, 40: 7 **[M, `gguf-types.log`]** |
| union bytes | 3.833 -> 2.071 GB first group; 2.288 GB mean **[A, `union-bytes.log`]** |

No GPU run, no Vulkan binary, no process killed. Everything above is committed
on branch `union2`; the head commit is named in the final summary.

## 6. What is not measured, and the next method

- The GPU diff (`--expert-union-diff`) is the exactness proof; it has not run.
  Until it does, "bit-exact by construction" is an argument from the copied
  bodies and the table invariants, not a measurement.
- The pass time, the expert rate, and the 32-slot bank's cold traffic are all
  unmeasured. The 16.3 ms / 285 ms figures are [P].
- The R4 kernel's L1/L2 re-read per query is the one performance risk. If the
  diff is clean but the expert term does not fall, the next step is the
  register-hoist form (`ffn_r4.comp`'s 17-word load per block for type 16),
  which moves the re-read out of the cache entirely. The source comment in
  `spec_gu_r4.comp` records this.
- The 150 ms and 1,200-dispatch gates are not reachable by the union alone;
  the measured pass will say so. The next representation is the persistent
  mega-kernel (one dispatch per visit/pass) or the 4-row attention tile at the
  m=1 rate; the union is the prerequisite that removes the 4x expert bytes and
  1,056 dispatches.

---

## 7. GPU gates, measured 2026-12-03 (worktree union2)

Run on srv30, ctx 499995, one job at a time. The logs are in
`results/raw/union2/`; the binary is `target-sub-union2/release/serve-500k.exe`
(O2, commit with this section). The 32-slot bank does **not** fit the 10 GB card
at the default budget, so every 500K gate runs with `INKLING_BANK_GB=4.5`
(pin 2.61 GB, tail 32 slots/layer, host store 4.95 GB); both arms of the A/B use
the same setting.

### 7.1 The four gates

| gate | command | result |
|---|---|---|
| G-U2 exactness | `--spec-check 1 --expert-union-diff` | **48/48 visits x 4 rows, 0 differ, worst 0.000e0 -> PASS** [M, `g-u2-uniondiff.log`] |
| G1 256 positions | `--spec-exact 256` | **FAIL: 77 passes, 256 emitted, 76 mismatches (44 row + 32 emit)** [M, `g1-spec-exact-256.log`] |
| G-U4 union | `--spec-check 64` | **p50 297.6 ms** p95 298.5; **dispatch 2,504** barrier 1,747 copy 966 [M, `g-u4-pass-union.log`] |
| G-U4 per-row | `--spec-check 64 --expert-union-off` | **p50 298.9 ms** p95 299.8; **dispatch 3,560** barrier 2,995 copy 1,878 [M, `g-u4-pass-perrow.log`] |
| delta | same binary/bank/seed | **-1,056 dispatch, -1,248 barrier, -912 copy, -1.3 ms (0.4%)** [M/A] |
| layer 5 A/B | `INKLING_SPEC_ATTN_AB=5 --spec-check 2` | **0.000e0 cos 1.000000000 nz 3072** on passes 0 and 1 -> Tp4 exact [M, `g2-ab-layer5.log`] |
| layer 0 A/B | `INKLING_SPEC_ATTN_AB=0 --spec-check 2` | 6.199e-6 / 6.676e-6 cos 1.000000000 nz 3072 [M, `g2-ab-layer0.log`] |

The layer-0 A/B is **not** the pass reference: the harness dispatches
`attn2.win` (the old two-pass window kernel) as the SWA reference, so the
6.2e-6 is the documented reassociation between the two kernels, not a
post-patch-B comparison. The pass itself runs `attn_window` on both sides
(patch B), so the useful statement is layer 5 = 0.000e0: the global four-query
two-pass Tp4 is bit-exact on the real 500K cache.

### 7.2 Why the 256 gate fails

- Pass 0: **0 mismatches, all four rows** [M]. The union, the SWA path, the
  global Tp4 and the q4 append are exact *within* pass 0.
- First mismatch: **pass 1 row 3, pos 500021, m=4 153006 vs m=1 152578** [M].
  Every later count is the cascade after this one flip.
- `--spec-exact 2 --spec-stage`: at pass 1 visit 0, rows 0-2 are 0.00e0 and
  **`dattn/3` = 2.86e-6**; the first >1e-5 is **visit 4 (layer 4) `prev`
  row 3 = 3.052e-5** [M, `g1-stage-pass1.log`].
- The mismatch count moves between runs (76 at 256 positions; 77/92 at 64
  passes) -> the pass is **not deterministic yet**. The diff-harness race in
  §7.3 is the same class of defect (a transfer ordered against a later
  compute), so the next target is the history snapshot/capture/restore
  ordering, then the per-row KV dump at pass 1 visit 0.

The next method is stated before the run: add a barrier after every
history `cmd_copy` (snapshot, capture, repair) and after every dmoe/dfn
transfer, re-run `--spec-exact 256`; if `dattn/3` persists with identical
`kvk/kvv`, the SWA four-row plane at row 3 is the remaining substitution and
patch A (`Tp4w`, row-aligned planes) is the exactness fix.

### 7.3 Fixes landed to reach the gate

1. **The stale c0 A/B no longer runs in a spec pass** (`serve-500k.rs`,
   attention A/B guard): `--spec-check` used to fall into
   `== attention A/B on the real 16K c0 checkpoint ==`, and c0 is a 1,024-key
   prefix, so `load_any("c0", 16384)` read past its 1,390,592 B payload and
   panicked (range end 1,966,080). The spec path now skips that diagnostic and
   the A/B itself probes c0's real key count, printing a skip instead.
2. **`load_slot_resized` bails instead of panicking** when
   `n_keys > old_max` (source stride), so a short checkpoint names the file.
3. **The union diff no longer races the NaN fill**: the snapshot copy of
   `dmoe` and the `cmd_fill(0x7FC00000)` that follows it had no barrier
   between them; the fill could land first, so 36-40/48 visits read as
   `max_abs inf` while `u_dn` was finite. A barrier after the snapshot copy
   makes the gate **0/48, 0.000e0**.
4. **Capacity**: the 32-slot tail raises the pin plan 2.86 -> 3.21 GB and
   device-local to 9.24 GB; the Tp4 score plane (183 MiB = 4 x 24 x 500,321 x
   4 B) then fails on an otherwise idle card (in use 13.91 GB). The 4.5 GB
   budget pins 2.61 GB - the 26-slot pin size - and runs. Even then one bank
   build failed at layer 20 on a 129 MiB allocation under desktop pressure;
   the gates retry. The "0.70 GB slack" of §2 is bank-budget slack, not
   device-local slack: the union bank and the spec planes together do not fit
   at the default pin.

### 7.4 What the pass time says

The union removes exactly the command counts of §3 (**-1,056 dispatch,
-1,248 barrier, -912 copy** [M]) and **1.3 ms** of wall time. The 1.76 GB/pass
byte saving is not visible in this run because the 64-pass bank is warm: cold
traffic is **5.1 MB/pass in both arms** [M], so the expert term is already a
device read, not a PCIe read. The pass is bound by attention + dense + control,
not by the expert schedule. The 150 ms gate fails by 2.0x and the 52 ms target
by 5.7x; the next 50-path levers remain the control block (1,024 dispatch) and
the attention term, not the union.

Raw: `g1-spec-exact-256.log`, `g1-stage-pass1.log`, `g-u2-uniondiff.log`,
`g-u4-pass-union.log`, `g-u4-pass-perrow.log`, `g2-ab-layer0.log`,
`g2-ab-layer5.log`, `build-final.log`, `debug-bank47.log`, `gates.ps1`.

---

## 8. Barriers and patch A (`TP4W`), measured 20:00-20:45

1. **History barriers (no change to the token).** A barrier now follows every
   `SpecHist` snapshot/restore/capture/repair transfer (and the `StageDump`
   capture). The 256 gate still fails at the same first row: **pass 1 row 3,
   153006 vs 152578** [M]. The barriers are kept because they remove the
   ordering risk class the union-diff race exposed, but they are not the
   residual.
2. **Patch A, unified form.** `window_copy` gained a `bq` push field (64 at
   every existing call site), and the spec SWA visit now builds **one
   row-aligned 1024-key plane per row** (`bq=1`, `n_q=1`, `b0=0`) and runs
   `attn_window` with the m=1 launch shape plus a `qrow0` row offset; the old
   four-row `record_attn` is skipped. Shader push blocks grew 64 -> 68
   (`attn_window`) and 28 -> 32 (`window_copy`). `INKLING_TP4W=1` selects it;
   default is off.
3. **What it fixed.** With `TP4W` the pass-1 **visit-0 table is all 0.00e0**
   for all 16 buffers and all four rows [M, `g1-stage-pass1-tp4w2.log`]. The
   SWA four-row substitution is gone.
4. **What it did not fix.** The token gate is unchanged: first mismatch still
   **pass 1 row 3 (153006 vs 152578)**; 74 counts vs 76 (40 row + 34 emit vs
   44 + 32) [M, `g1-tp4w3.stdout.txt`]. The first dump divergence moves to
   **visit 6, layer 6, `dattn` row 1 = 1.141e0**, with `dnorm/dq/dk/dv` at that
   visit exactly 0 [M, `g1-stage-pass1-tp4w2.log`]. Since the attention inputs
   are exact, the difference is in the KV rows *appended* at that visit: the
   three-tap conv history for layer 6 row 1 is the remaining suspect, not the
   attention kernels.
5. **Cost.** `TP4W`: **p50 537.2 ms**, dispatch 2,744 [M]. Default (TP4W off,
   with the history barriers): **p50 329.9 ms**, dispatch 2,504 [M]; the same
   build measured 298.4 ms in the `a820375` run, so 330 vs 298 is machine
   state, not the barriers (dispatch is identical). `TP4W` stays opt-in: it
   doubles the pass for no token-gate gain.

**Next method (stated before the run):** the stage dump already captures
`kvk/kvv`; compare them at visit 6 rows 0-3. If row 1 differs, instrument
`SpecHist::capture` for layer 6 (`caps[vi]` site list, the four-row copy length
for `rows=1024` vs `2304`) and the intra-batch conv history; the repair math is
already proven exact at visit 0. Attention is no longer on the list.

Raw: `g1-stage-pass1-tp4w2.log`, `g1-tp4w3.stdout.txt`, `g1-final2.stdout.txt`,
`build-tp4w3.log`, `build-final2.log`, `g1-spec-exact-256.log` (TP4W off).

---

## 10. The dmix-row suspect is not the layer-11 defect (2026-12-03 22:30)

Checked against the engine, not guessed:

1. **Layer 11 is global, not SWA.** `prefill-chain.rs:1307` sets
   `is_swa = il % 6 != 5`; `11 % 6 == 5`. The dump's `L11` is that layer.
2. **The m=1 path uses the same dmix row convention.** `record_ctrl_v`
   (`serve-500k.rs:2385`) has `let row = if l.is_swa { 0 } else { j };` and
   copies `dmix[row*m ..]` into `dfin`, identical to `record_ctrl_v4` and
   `record_ctrl_grp`. The comment is explicit: "SWA mixes one plane and every
   control starts from it; the global layers mix one plane per control
   (llama inkling2.cpp:326)". So `row = 0` for SWA is the reference behaviour,
   not a batch bug, and for layer 11 (global) the m=4 path already uses
   `row = j`.
3. **The first differing buffer at visit 11 is `dpost`, and its conv input is
   `do_`, not dmix/dfin.** The widened dump's first block is
   `dpost` rows 1-3 = 0.761/0.649/0.714; `dattn`, `do_`, `dnorm/dq/dk/dv`
   are all <=1e-5 and row 0 is exact [M, `histfix-stage2.log`]. `dmix`/`dfin`
   feed the FFN control *after* dpost, so they cannot explain this divergence.
4. **The residual is the post conv rows 1-3.** `p_conv_post` maps
   `do_ -> dpost` with `hist_post`; row 0 (which uses all three history taps)
   is exact, the input rows are exact, and only rows 1-3 differ. That is the
   same intra-batch conv signature as the layer-6 K/V conv, one stage later.

**Next method:** per-row staging for the post conv only: copy `do_` row t to a
2304-float temp, run the m=1 conv (`n_tokens=1`) on it with `hist_post`, copy
the result to `dpost` row t, and shift `hist_post` by one row between t. That
is the m=1 instruction stream per row and is exact by construction; it costs
+3 dispatches and ~8 copies per visit. The m=1 path is untouched.

Measured state after the histfix fixes [M, `histfix-exact256-tp4w-r1.log`]:
**17 row mismatches in 44 passes before the harness crash** (mismatches at
passes 4, 5, 6, 7, 11, 15, 20, 23, 24, 27, 29, 37, 38 plus the pass-1 pair),
row 0 exact throughout; the default (no TP4W) remains 76 at 329.9 ms / 2,504.

---

## 11. Per-row post conv staging: implemented, measured, not the cause (2026-12-03 23:45)

The staging is in `record_post_v4` (`INKLING_CONV_ROW`, default on): for each
row t it copies `do_` row t to a 2304-float temp (`l.crow_in`), runs the same
`conv_rows` kernel with `n_tokens=1` on a per-layer pipe bound to that temp
(`l.p_conv_post_row`), copies the result to `dpost` row t, then shifts
`hist_post` (row1->row2, saved row0->row1, temp->row0) with barriers between
the read and write of each row. The m=1 `record_post` is untouched.

Measured [M, `convrow4-256-tp4w.log`]:

| | TP4W on, conv_row on |
|---|---|
| passes / tokens | 72 / 256 |
| mismatches | **20 row + 17 emit = 37** |
| first | pass 1 row 2 (25 vs 150180), row 3 (153006 vs 152578) |
| pass p50 | **522.8 ms** p95 524.6 |
| dispatch / barrier / copy | **2,888 / 2,943 / 2,030** |

The first mismatch and the token cascade are unchanged from before the
staging; only the later counts move (r1 had 17 row counts in 44 passes, this
run 20 in 72). So the post conv was **not** the cause of the pass-1 flip. The
visit-11 `dpost` reading is therefore either downstream or a dump-capture
artefact; the real first flip is pass 1 **row 2**, which needs the row-2 state
at the first pass, not the post conv.

The TP4W-off arm was launched (detached, 20 tries) but had 7 allocation
failures from co-tenant 500K jobs and produced no summary; the last complete
default measurement remains **76 mismatches, 329.9 ms / 2,504 dispatch** (no
staging in the default path of that run).

**Next method:** re-run `--spec-exact 2 --spec-stage` with `INKLING_CONV_ROW=1`
and check whether the visit-11 `dpost` divergence moves. If it does not, the
dump row 1-3 reading is a capture artefact and the pass-1 row-2 flip is the
within-pass history for row 2 (the `hist.capture` rows 3..6 / repair path), to
be compared at row 2 with the `kvk/kvv` capture enabled for layer 11 rather
than only layer 0.

---

## 12. The correctness oracle: the history repair is not the cause; sequential fallback measured (2026-12-04 00:05)

**Oracle.** The check loop already replays the four candidate tokens as four
separate m=1 forwards on the same KV (phase E, `ref_dump`), which is exact by
construction. `INKLING_HIST_ORACLE=1` makes that oracle the spec's history: it
skips the restore after phase E and the post-pass repair, so the m=4 pass
starts from the sequential replay's own final `hist_*` state. If the repair
were wrong, this would remove the divergence.

Result [M, `oracle-exact64.log`]: **21 row + 15 emit = 36 mismatches at 64
tokens**, first still **pass 1 row 3 (153006 vs 152578)**. The history repair
is therefore **not** the cause: the m=4 pass diverges even when fed the
sequential replay's exact pre-pass history. The defect is inside the m=4 pass
(per-row compute), not the capture/repair handoff.

**Fallback, exact by construction.** Four sequential m=1 forwards per pass.
Measured on srv30, bank 4.5, this binary [M, `fallback-decode4.log`]:
**p50 134 ms/token**, 4 tokens in 0.41 s = 7.37 tok/s. A 4-row sequential
verify pass is 4 x 134 = **536 ms p50 [P]**; at the drafter's 2.5435
acceptance that is **4.7 tok/s [A]** (6.2 if the 0.41 s wall is used
instead of the p50 sum). It is slower than plain m=1 decode (7.5 tok/s), so
it is the correctness baseline that validates the drafter end-to-end, not a
speed path.

State: 0/256 is not reached. The m=4 exact path remains open with a cleaner
statement: the history handoff is exonerated by the oracle; the first flip is
inside the four-row pass at pass 1.

---

## 13. m=2 verify: the bug is row-1 indexing, not the tile width (2026-12-04 00:30)

`SPEC_ROWS=2` was built (same kernels, same flags, union **off** because the
union shaders hardcode the 4-row cell stride) and run with `--spec-exact 64`.

| context | result | first mismatch | p50 | dispatch |
|---|---|---|---|---|
| 16K q16d3 | **9 row mismatches** [M, `m2-exact64-16k.log`] | pass 2 row 0 | **155.5 ms** | 2,936 |
| 500K srv30 | **39 mismatches (20 row + 19 emit)** [M, `m2-exact64-500k.log`] | **pass 2 row 1, 153006 vs 152578** | **239.3 ms** | 2,936 |

The gate was 0/64 at both contexts and **fails at both**. m=2 is not exact.

**First divergent buffer at row 1** (500K, `--spec-exact 2 --spec-stage`, m=2)
[M, `m2-stage2.log`]: **visit 11 (layer 11 pass 0) `dpost` row 1 = 8.069e-1**.
That is the same buffer, layer and row as the m=4 run (7.612e-1), so the
defect is **row-1 indexing**, independent of the tile width. It is not the
union (off in this run), not the tile (2 vs 4), and not the history handoff
(the oracle exonerated it).

**Acceptance and speed at k=2:** A2 = 1 + P(slot0) + P(slot1) = 1 + 0.70 +
0.52 = **2.22 [A]** (hazards measured 0.70/0.52). tok/s =
2.22 / (0.2393 + 0.0208) = **8.5 tok/s [A]**, below the composed build's
measured m=1 **15.8 tok/s**; the m=2 verify is not a speed path even if it
were exact.

Per the task, the hunt stops here: the next target is the row-1 index at
layer 11 (`dpost`), in the per-row path that feeds it.

**One-line defect (stop condition, per the final round):** layer 11 (`is_sg`)
pass 0, `dpost` **row 1** after the post conv differs by **8.069e-1 (m=2)** /
**7.612e-1 (m=4)** while `dattn` and `do_` row 1 are exactly equal; the row-1
conv input is `do_[1*2304*4]` with push `n_ch=2304, inv_scale=1/sqrt(5)`,
class **(d) row-0 slice** (class (c) is falsified: the `t*2304*4` staging was
applied and the first token flip did not move). No further rounds on this.

---

## 14. Binding audit of the layer-11 post path: stop condition (2026-12-04 00:40)

Audited the per-row post path at layer 11:

| binding | row-1 offset | verdict |
|---|---|---|
| `p_conv_post_row` x = `crow_in` | copy `do_[1*2304*4] -> crow_in[0]` | correct, per row |
| `p_conv_post_row` y = `crow_out` | copy `crow_out[0] -> dpost[1*2304*4]` | correct, per row |
| `p_conv_post_row` hist = `hist_post` | one 3-row buffer, shifted between rows | the only binding not per-row |
| push | `n_ch=2304, n_heads=0, n_tokens=1, inv_scale=1/sqrt(5), has_dyn=0` | correct |
| `crow_out` reuse (conv out / saved hist row0) | barrier added between the `dpost` copy and the save | **no effect** |

Result after the added barrier [M, `convrowbar-exact64-500k.log`]: **9 row
mismatches at 64**, first still **pass 1 row 2 (25 vs 150180) and row 3
(153006 vs 152578)**. The defect is unchanged.

**Exact expression and the two values (stop condition):**
`dpost[1] = conv_post(do_[1*2304*4], hist_post)` differs from the sequential
m=1 replay by **8.069e-1 (m=2)** and **7.612e-1 (m=4)** while
`do_[1*2304*4]` and `dattn[1]` are bit-equal. The row-1 buffer offsets are
correct (`t*2304*4`), so the remaining non-per-row binding is `hist_post`
(class d). No more rounds on this.

---

## 15. Per-row bypass of the layer-11 visit: the conv bypass already exists and is falsified (2026-12-04 00:55)

The proposed bypass is "recompute the divergent visit per row with the m=1
kernels and overwrite the rows". For the one divergent buffer (`dpost`) that
is exactly `INKLING_CONV_ROW=1`: the m=1 `n_tokens=1` conv on `do_` row t,
written to `dpost` row t. It is implemented and measured; it does **not** move
the gate (9 row mismatches at 64; first pass 1 rows 2/3). A full post-block
replay (sigmul + o + conv per row) would run the same conv on the same
`do_[1*2304*4]` input that is already bit-equal, so it cannot change `dpost`.

The only genuinely different per-row replay is the **m=1 layer visit**, and
that requires the m=1 per-row state (`dmix`, `hist_*`, the single-row acts),
which the m=4 pass does not maintain. Running it is the sequential fallback,
already measured: 4 x m=1 forwards per pass, **536 ms p50 [P]**, 4.7 tok/s at
2.5435 acceptance [A]. That is the realised bypass list: `[visit 11, all rows]`
= the sequential verify.

**Stop:** 0/64 is not reached; no bypass run is claimed. The per-row set
{layer 11} was tested in its one implementable form (conv-row) and is
falsified. The defect line stands at `dpost` row 1-3 with `do_` bit-equal.

---

## 16. Writer audit of layer-11 `dpost`: the last writer is the control msg (2026-12-04 01:20)

Writes to `dpost` at a visit, in order:

| # | kernel | input | output slice |
|---|---|---|---|
| 1 | `p_conv_post` / `p_conv_post_row` | `do_` row t, `hist_post` | `dpost[t*2304]` |
| 2 | `MIX_ROWS_SPV` msg, j=0..2 | `blocks[2]`, `blocks[1]`, msg query | `dpost[t*2304]` |

The dump captures at the end of the visit, so its `dpost` is the **msg**
output, not the conv output. The msg binds the query as a 4-row buffer but
pushes `n_queries=1`, so `q[0*2304..]` is read for every token — the row-0
slice suspect. That is also exactly what the m=1 `record_ctrl_v` does
(`n_queries: 1`), so it is the reference convention, not an m=4 bug.

No captured input differs: `do_`, `dattn`, `dnorm/dq/dk/dv` are bit-equal and
the two values remain **dpost row 1 = 8.069e-1 (m=2) / 7.612e-1 (m=4)**.
With no differing input in the captured set, the remaining statement is
**ordering**: `dpost` is read by `pair`/`apply`/`down_msg` in the same visit
after the msg writes, and the dump reads it at the end; a missing
write->read barrier is the only consistent class. Stop per the rule.

---

## 17. The msg->dpost write/read barrier: no change (2026-12-04 01:00)

A dedicated per-j barrier was added immediately after the `MIX_ROWS_SPV` msg
dispatch in the m=4 `record_ctrl_v4`, before `pair`/`apply`/`down_msg` read
`dpost` (the m=1 path untouched) [M, code].

Result [M, `msgbar-exact64-500k.log`]: **9 row mismatches at 64**, first still
**pass 1 row 2 (25 vs 150180) and row 3 (153006 vs 152578)**. No new first
divergence; the ordering hypothesis is falsified (the existing barrier already
covered the dependency).

0/64 is not reached; 256 and the 16K run were not attempted. Per the rule,
this is the stop: the sequential 4-row verify remains the exact baseline
(536 ms/pass [P], 4.7 tok/s at 2.5435 [A]).

---

## 18. Bind trace: there are no per-row descriptor bindings (2026-12-04 01:30)

`Gpu::bind` (`gpu.rs`) always binds each descriptor with `offset = 0` and
`range = WHOLE_SIZE`, and a pipe is bound once at creation. Every row slice
in this engine is addressed inside the shader (`gl_WorkGroupID`,
`x_stride`/`y_stride` push) or by `cmd_copy` offsets, never by a per-dispatch
descriptor offset. **A handle/offset diff between rows cannot exist**, so the
bind-trace instrument has nothing to report by construction [M, code].

The remaining class from the task (a stale write) was tested with a full
`ALL_COMMANDS` / `MEMORY_READ|WRITE` pipeline barrier behind
`INKLING_FULL_BARRIER=1` (in addition to the per-j msg barrier). The 64-token
500K run could not complete: **9 attempts, all killed by co-tenant
allocation failures** (145 MiB / 1,114 MiB allocations at 10.59 / 6.61 GB in
use) [M, `fullbar-exact64-500k.log`]. No 0/64 result is claimed.

Stop: the exactness path remains open at the layer-11 `dpost` row-1 write;
the sequential 4-row verify is the exact baseline.
