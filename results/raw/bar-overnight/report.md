# Barrier census: 500K decode (m=1) and the m=4 spec pass

Scope: CPU-only source + raw-log analysis. **No GPU binary was launched, nothing was
built, no source file was edited.** Tree read: `inkling-500k-wt/spec` @ `201a20f`
(clean; m=4 verify path) and `inkling-500k` @ `17b1166` (main, only for the landed
control-scratch numbers). Date 2026-12-03.

Label convention, used everywhere below:

| tag | meaning |
|---|---|
| **[M]** | measured, with a raw-log or doc line cited |
| **[C]** | counted from the source in this analysis (line refs given) |
| **[A]** | arithmetic on a measured per-barrier cost (not a token measurement) |
| **[P]** | projected, not measured |

The point of this report is that the **[C]** numbers reproduce the **[M]** numbers
exactly, so the per-group split can be trusted even though no new run was made.

---

## 1. Measured totals, with the raw lines

### 1.1 m=1 decode token

`results/raw/spec-verify/breakdown2.log`, three questions, same line each time:

```
breakdown2.log:56   commands/token: dispatch 2912 barrier 1915 (skipped empty 45) copy 89
breakdown2.log:78   commands/token: dispatch 2912 barrier 1915 (skipped empty 45) copy 89
breakdown2.log:99   commands/token: dispatch 2912 barrier 1915 (skipped empty 45) copy 89
breakdown2.log:55   answer 256 tok (255 decode after the first) in 22.20 s = 11.49 tok/s; p50 77 ms p95 80 ms
```

**1,915 emitted barriers/token, 45 more attempted but elided, 2,912 dispatches, 89 copies.**

### 1.2 m=4 spec pass (one command buffer, four rows)

```
exact4.log:362    last pass commands: dispatch 3560 barrier 2995 copy 1878
exact4b.log:358   last pass commands: dispatch 3560 barrier 2995 copy 1878
stage5.log:53     last pass commands: dispatch 3560 barrier 2995 copy 1878
stage6.log:56     last pass commands: dispatch 3560 barrier 2995 copy 2310
stage7.log:56     last pass commands: dispatch 3560 barrier 2995 copy 2406
stage8.log:56     last pass commands: dispatch 3560 barrier 2995 copy 2406
stage9.log:56     last pass commands: dispatch 3560 barrier 2995 copy 2550
ab1.log:55        last pass commands: dispatch 3560 barrier 2997 copy 1881
ab2.log:55        last pass commands: dispatch 3560 barrier 2997 copy 1881
```

**2,995 emitted barriers per pass**, invariant across the dump/stage variants of the
current build; the copy column moves with the `--spec-stage` dump, the barrier column
does not. `ab1`/`ab2` are
**2,997** because `INKLING_SPEC_ATTN_AB` adds the two A/B barriers at
`serve-500k.rs:3693,3697` (and 3 copies). Older build: `stage.log:51` /
`stage3.log:48` read `dispatch 3544 barrier 2979` — 16 fewer of each, exactly
2 per global visit x 8, i.e. the fused split-K `Attn4` (dispatch + combine) that
was still being used before the exact `Tp4` two-pass landed
(`serve-500k.rs:3140-3145`). The current number is 2,995.

Pass cost at those runs: `exact4b.log:356 pass GPU submit->idle p50 299.3 ms`;
`exact4.log:360` 299.9 ms; first card run `g1.log:308` 442.8 ms.

### 1.3 Reconciliation: the counts in this report are exact, not approximate

`gpu.barrier` is elided when nothing has been enqueued since the last barrier
(`gpu.rs:648-655`, `WORK`/`LAST_WORK` counter; skipped calls increment
`BARRIERS_SKIPPED`). Counting every `gpu.barrier(` on each path gives:

| path | attempted [C] | elided [C] | emitted [C] | measured emitted [M] |
|---|---:|---:|---:|---:|
| m=1 token (48 visits + head) | 1,960 | 45 | **1,915** | **1,915** (`breakdown2.log:56`) |
| m=4 spec pass (48 visits + head) | 3,040 | 45 | **2,995** | **2,995** (`exact4.log:362`) |

The 45 elided are exactly three classes, on both paths:

* 20 x the `copy_pre` barrier (`serve-500k.rs:2440`, `:3655`) on the 20 visits whose
  `copy_pre` range set is empty (`build_visit_pipes`, `serve-500k.rs:2235-2257`);
* 24 x the control consumer barrier (`:2455`, `:3669`), which sits immediately after
  the last barrier inside `record_ctrl_v`/`record_ctrl_v4` (`:2091`, `:3438`), i.e.
  adjacent barrier-to-barrier;
* 1 x the first barrier after the last visit (`record_token:2821`,
  `record_token_spec:3797`) — it is also barrier-after-barrier. In m=1 the only code
  between the two is the pass-0 history restore, and that issues no copies because
  `pass0_on` is off unless `INKLING_PASS0_HIST` is set (`prefill-chain.rs:2586`).

The m=1 side prints its own `skipped empty 45` = 20 + 24 + 1, which is the direct
proof of that decomposition. The spec side does not print its skipped counter; the
45 there is **derived** by the same three classes and the exact subtraction
3,040 - 2,995 = 45.

The same enumeration also reproduces the other two counters exactly:

| counter | model [C] | measured [M] |
|---|---:|---:|
| dispatches, m=1 | 2,912 | 2,912 (`breakdown2.log:56`) |
| dispatches, m=4 | 3,560 | 3,560 (`exact4.log:362`) |
| copies, m=1 | 89 | 89 (`breakdown2.log:56`) |

For the copy count that means: 72 control `dmix -> dfin` copies (3 x 24), 8 post
copies on the `il % 6 == 0` visits where a copy replaces the residual-add dispatch
(`serve-500k.rs:2114-2119`), and 9 token-level copies (x0, five head-state gathers,
idx, capped, counters).

Cross-check against the docs: this count puts the m=1 control path at
360 + 144 + 24 = **528**, which is `docs/bar-cut.md:65` and `docs/plan-50.md:380`
("the control path is 528 of 1,915"), and the post-scratch figure
528 - 240 = 288 is `docs/autonomous-log.md:6062`.

---

## 2. Barrier map

### 2.1 The visit schedule (both paths)

`prefill-chain.rs:2471-2504`: 6 prelude layers (il 0-5) + 12 loop layers x 3 passes
+ 6 tail layers (il 18-23) = **48 visits**. `is_swa = il % 6 != 5`
(`prefill-chain.rs:1225`) gives **40 SWA visits, 8 global** (il 5, 11, 17, 23);
`shared` (K/V read-only) is pass>0 on il 11/17 = **4 visits** (`:2489`).

### 2.2 m=1: 1,915 emitted / 1,960 attempted per token [C]

Per-visit variants (barriers in one visit):

| group | SWA p0 | SWA p>0 | global p0 | shared p>0 | code |
|---|---:|---:|---:|---:|---|
| copy_pre | 1 | 1 | 1 | 1 | 2440 |
| depth mix | 1 | 1 | 1 | 1 | 2446 |
| ctrl j=0..2 (3 x 5) | - | 15 | - | 15 | 2066,2078,2080,2088,2091 |
| ctrl consumer (elided) | - | (1) | - | (1) | 2455 |
| norms | 1 | 1 | 1 | 1 | 2333 |
| q/k/v/rel/sink/gate proj | 1 | 1 | 1 | 1 | 2353 |
| SWA/global return when K/V read-only | - | - | - | 1 | 2360 |
| conv k/v | 1 | 1 | 1 | - | 2370 |
| head_k / head_v | 1 | 1 | 1 | - | 2375 |
| KV append | 1 | 1 | 1 | - | 2404 (ring 2386) |
| window copy | 1 | 1 | - | - | 2411 (ring 2392) |
| attention (two-pass) | 4 | 4 | 4 | 4 | 536,540,544,548 |
| post (sigmul, o, conv, add) | 4 | 4 | 4 | 4 | 2104,2107,2112,2121 |
| FFN mix | 1 | 1 | 1 | 1 | 2546 |
| FFN ctrl j=3 (`record_ctrl`) | - | 6 | - | 6 | prefill-chain 2320,2330,2333,2335,2338,2341 |
| router (norm, dmat, top8) | 3 | 3 | 3 | 3 | 2570,2572,2575 |
| slot + gather | 2 | 2 | 2 | 2 | 2588,2593 |
| gu / situ / dn / wsum | 4 | 4 | 4 | 4 | 2601,2608,2616,2622 |
| FFN post (conv, add) | 2 | 2 | 2 | 2 | 2629,2632 |
| hist_step | 1 | 1 | 1 | 1 | 2641 |
| consumer / tail | 1 | 1 | 1 | 1 | 2672 |
| **per visit** | **30** | **52** | **29** | **49** | |

Token totals (20 SWA p0 incl. one without mix, 4 global p0, 20 SWA p>0, 4 shared p>0,
plus 9 barriers in `record_token` at 2794,2821,2829,2834,2836,2840,2843,2845,2849):

| group | barriers/token | % of 1,960 |
|---|---:|---:|
| control j=0..2 (3 x 5 x 24) | 360 | 18.4 |
| attention (48 x 4) | 192 | 9.8 |
| post (48 x 4) | 192 | 9.8 |
| expert GEMV chain gu/situ/dn/wsum (48 x 4) | 192 | 9.8 |
| FFN ctrl j=3 (24 x 6) | 144 | 7.3 |
| router (48 x 3) | 144 | 7.3 |
| slot + gather (48 x 2) | 96 | 4.9 |
| FFN post (48 x 2) | 96 | 4.9 |
| copy_pre | 48 | 2.4 |
| norms | 48 | 2.4 |
| projections | 48 | 2.4 |
| FFN mix | 48 | 2.4 |
| hist_step | 48 | 2.4 |
| tail | 48 | 2.4 |
| depth mix (47 visits) | 47 | 2.4 |
| conv / head_kv / append | 44 each | 2.2 each |
| window copy | 40 | 2.0 |
| control consumer (elided) | 24 | 1.2 |
| token prologue + head | 9 | 0.5 |
| K/V read-only return | 4 | 0.2 |
| **total attempted** | **1,960** | |
| minus 45 elided | **1,915 emitted** | |

### 2.3 m=4 spec pass: 2,995 emitted / 3,040 attempted per pass [C]

Per-visit variants:

| group | SWA p0 | SWA p>0 | global p0 | shared p>0 | code |
|---|---:|---:|---:|---:|---|
| copy_pre (+ `reset_prev` copy on 2 visits, no extra barrier) | 1 | 1 | 1 | 1 | 3655 |
| depth mix | 1 | 1 | 1 | 1 | 3661 |
| ctrl j=0..2 (3 x 5) | - | 15 | - | 15 | 3415,3425,3427,3435,3438 |
| ctrl consumer (elided) | - | (1) | - | (1) | 3669 |
| norms | 1 | 1 | 1 | 1 | 3464 |
| projections (rows4) | 1 | 1 | 1 | 1 | 3482 |
| K/V read-only return | - | - | - | 1 | 3489 |
| conv k/v | 1 | 1 | 1 | - | 3497 |
| head_k / head_v | 1 | 1 | 1 | - | 3502 |
| KV append | 1 | 1 | 1 | - | 3531 |
| window copy | 1 | 1 | - | - | 3538 |
| attention | 1 | 1 | 4 | 4 | 3682 (`attn_window`, 1 barrier) / 3684 (`Tp4`, 4) |
| post (rows4) | 4 | 4 | 4 | 4 | 3551,3554,3559,3568 |
| FFN mix | 1 | 1 | 1 | 1 | 3708 |
| FFN ctrl j=3 (`record_ctrl`) | - | 6 | - | 6 | prefill-chain 2320..2341 |
| router (grid 4) | 3 | 3 | 3 | 3 | 3726,3728,3732 |
| **experts x4 rows (8 each)** | **32** | **32** | **32** | **32** | 3573-3625 |
| FFN post | 2 | 2 | 2 | 2 | 3744,3747 |
| consumer / tail | 1 | 1 | 1 | 1 | 3769 |
| **per visit** | **52** | **74** | **54** | **74** | |

Pass totals:

| group | barriers/pass | % of 3,040 |
|---|---:|---:|
| **experts x4 rows, 8 per row (48 x 32)** | **1,536** | **50.5** |
| control j=0..2 (3 x 5 x 24) | 360 | 11.8 |
| post (48 x 4) | 192 | 6.3 |
| FFN ctrl j=3 (24 x 6) | 144 | 4.7 |
| router (48 x 3) | 144 | 4.7 |
| FFN post (48 x 2) | 96 | 3.2 |
| attention (8 global x 4 + 40 SWA x 1) | 72 | 2.4 |
| copy_pre | 48 | 1.6 |
| norms | 48 | 1.6 |
| projections | 48 | 1.6 |
| FFN mix | 48 | 1.6 |
| tail | 48 | 1.6 |
| depth mix | 47 | 1.5 |
| conv / head_kv / append | 44 each | 1.4 each |
| window copy | 40 | 1.3 |
| control consumer (elided) | 24 | 0.8 |
| token prologue + head | 9 | 0.3 |
| K/V read-only return | 4 | 0.1 |
| **total attempted** | **3,040** | |

Two structural notes that the table makes visible:

1. **Fifty percent of the spec pass's barriers are the four sequential expert rows.**
   `record_visit` at m=1 spends 6 barriers on the whole expert block (slot, gather,
   gu, situ, dn, wsum); the spec path spends 32 because it runs those six stages
   four times on one scratch.
2. **The spec pass is cheaper in attention barriers than m=1** (72 vs 192): SWA uses
   `attn_window` (1 barrier, `prefill-chain.rs:2260`) at m=4 while the m=1 path uses
   the two-pass `Attn2` (4 barriers, `serve-500k.rs:536-548`). Amortised over four
   rows the pass is 749 emitted barriers/token vs 1,915 at m=1 (2.56x fewer) — but
   those four tokens are only collected when A=3; the measured runs are A=0
   (`exact4b.log:355 63 passes, 64 emitted tokens`).

### 2.4 Expert group breakdown (the only group >1,000)

`record_experts4` (`serve-500k.rs:3573-3625`), eight barriers per row:

| # | barrier | producer -> consumer | line |
|---:|---|---|---|
| 1 | after id/weight copies | copy writes `sc.ids8/effw8/guw8`, `dfn` row 0 -> `p_slot` reads | 3582 (r>0), 3587 (r=0) |
| 2 | after `p_slot` | slot table + LRU -> gather reads it | 3593 |
| 3 | after gather_gu/gather_dn | staged weights -> `p_gu` | 3598 |
| 4 | after `p_gu` | `dgu` -> `situ` | 3603 |
| 5 | after `situ` | `dact` -> `p_dn` | 3608 |
| 6 | after `p_dn` | `ddn` -> `p_ws` | 3614 |
| 7 | after `p_ws` | `moe_tmp` -> weight sum done | 3618 |
| 8 | after `moe_tmp -> dmoe[r]` copy | WAR on `moe_tmp` / RAW for r=3 | 3623 |

Every one of barriers 1-7 is a true hazard **because the four rows share one
scratch**: `sc.ids8/effw8/guw8/moe_tmp` (`SpecScratch`, `:3212-3231`),
`acts.dfn` row 0 as the x row (`:3581`), `acts.dgu/dact/ddn`, and above all the
bank's slot table, which `p_slot` mutates on every lookup. Barrier 8 is analysed in
§3 (3 of the 4 are deletable with no new memory).

---

## 3. Redundant vs load-bearing

### 3.1 Already elided, measured (not available as a saving)

| class | count | why redundant |
|---|---:|---|
| `copy_pre` barrier on the 20 empty-range visits | 20/token, 20/pass | no dispatch enqueued; elided by `gpu.rs:648-655` |
| control consumer barrier | 24/token, 24/pass | immediately follows the last barrier of `record_ctrl_v`, i.e. barrier -> barrier |
| first barrier after the last visit | 1/token, 1/pass | barrier after the previous visit's tail; the pass-0 restore is off by default |

Proof: the m=1 log prints `skipped empty 45` = 20 + 24 + 1.

### 3.2 Provably redundant, deletable with no new memory **[C]**

**(a) `hist_step -> copy_post` barrier, `serve-500k.rs:2641` — 44 per token (m=1).**
Between 2641 and the tail barrier at 2672 the only dispatches are the four
`hist_step` kernels (which write `l.hist_k/v/post/ffn`) and `copy_post`, whose range
set is `[fsrc -> prev]` + maybe `[fsrc -> block_out]` + **the hist ranges only on 4
visits** (`build_visit_pipes`, `:2267-2282`: shared && pass==2 for il 11/17, and
`is_sg && pass 0` for il 11/17). `fsrc = dffnout` was already ordered by the
`ffnadd` barrier at 2632. On the other 44 visits there is no read of a `hist_*`
buffer between 2641 and 2672, and 2672 already orders the `hist_step` writes before
the next visit's `conv` reads. Delete on those 44.
*(m=4 has no equivalent barrier: `record_visit_spec` replaces `hist_step`+`copy_post`
with `hist.capture` and a single tail barrier at 3769.)*

**(b) `pair -> down` barrier in `LayerGpu::record_ctrl`, `prefill-chain.rs:2330` —
24 per token, 24 per pass.** `pair` writes only `dinv`; `down_cur` reads `dfin` and
`down_msg` reads `dpost` (for j=3 the copy is skipped, so `dfin` comes from the FFN
mix barrier at `serve-500k.rs:2546` and `dpost` from `msg` behind the barrier at
2320). No member of the group reads another's write. This is the same merge
`record_ctrl_v` already performs (`serve-500k.rs:2067-2078`: "No buffer is written
and read in the group"), and `record_ctrl` is reached with j=3 only
(`serve-500k.rs:2562`, `:3718`).

**(c) `moe_tmp -> dmoe[r]` barrier for rows 0-2, `serve-500k.rs:3623` — 3 per visit,
144 per pass (m=4).** The copy at 3622 reads `sc.moe_tmp` and writes `dmoe` row r.
The next barrier on that path is row r+1's copy barrier (3582/3587), which is
emitted after 3623 and before row r+1's `p_ws`, so it covers both the WAR on
`moe_tmp` and any read of `dmoe` row r. For r=3 the barrier **is** load-bearing:
`p_ffnconv` at 3741 reads `dmoe` and the next barrier is 3744.

### 3.3 Redundant only under a rename (the bar-cut pattern)

**(d) control j=0..2: 15 -> 5 per visit, -240 per token and -240 per pass.**
Already landed on main as `record_ctrl_grp` (`main serve-500k.rs:2204+`,
`INKLING_CTRL_SCRATCH`), measured bit-exact (`24 ctrl visits x 3 planes, 0 differ`)
and 78 -> 77 ms. The spec tree contains no `record_ctrl_grp` (grep: 0 hits), so its
2,995 still pays the 240; the port is mechanical.

**(e) experts x4 rows: 32 -> 8 or 11 per visit, -1,008 to -1,152 per pass.**
The four rows are serialised only by the shared scratch; give each row its own
x-row, `dgu`, `dact`, `ddn`, `moe` and id blocks (~0.6 MB, see §4) and the eight
stages become four-row groups. One extra requirement the ctrl case did not have:
`p_slot` mutates the **bank slot table**, so the four lookups must either (i) run as
one `slot_lookup_rows4` dispatch that walks 4 x 8 experts through the single table
and emits four per-row `off/miss` vectors (8 barriers/visit, no new weight memory),
or (ii) use four per-row slot tables (11 barriers/visit, ~28 MB device:
4 x 26 slots x ~15 KB x 24 layers).

### 3.4 Load-bearing (do not touch)

| group | barriers | hazard |
|---|---:|---|
| attention two-pass (global, m=1) | 4 | scores -> block stats -> vsum -> reduce, each a reduction over the previous output |
| SWA `attn_window` (m=4) | 1 | single dispatch, single consumer |
| post chain | 4 | sigmul -> o GEMV -> post-conv -> residual add, strict RAW chain |
| router | 3 | norm -> router dmat -> top8 |
| slot + gather | 2 | slot table -> gather |
| expert GEMV chain | 4 | gu -> situ -> dn -> wsum |
| FFN post | 2 | conv -> add |
| pre chain | 5-6 | norms -> projections -> head_q/conv -> head_k/v -> append -> window copy |
| depth mix, FFN mix | 1 each | mix -> every consumer in the visit |
| ctrl stages 1-5 (within a j) | 5 | msg+copy -> pair+down -> add -> gain/forget -> apply, all RAW |
| token prologue / head | 9 | fills -> visits; state gather -> head mix -> norm -> head -> softcap -> argmax -> D2H |

---

## 4. Patch shape for the top three groups

All three are gated by "the same dispatches in the same order, one fewer barrier",
so the gate is the existing bit-exact harness: `--ctrl-diff`-style plane compare or
`--spec-check` PASS plus an identical transcript. **No kernel arithmetic changes.**

### Top 1 — `record_experts4` (1,536/pass = 50.5%)

```rust
// serve-500k.rs, SpecScratch (~:3212): add three more row sets
struct SpecRow { x: Buf, dgu: Buf, dact: Buf, ddn: Buf, moe: Buf,
                 ids8: Buf, effw8: Buf, guw8: Buf, off_gu: Buf, off_dn: Buf }
rows: [SpecRow; 4],           // 4 x ~203 KB, 3 new rows ~= 0.6 MB

// record_experts4 (:3573-3625), stage-grouped:
for r in 0..4 { copy dids/deffw/dguw -> rows[r]; copy dfn[r] -> rows[r].x }
gpu.barrier(cmd);                                   // 1  (was 4)
for r in 0..4 { slot(rows[r]) }                     // 1 dispatch (slot_rows4) or 4 serial
gpu.barrier(cmd);                                   // 1  (was 4)
for r in 0..4 { gather_gu(rows[r]); gather_dn(rows[r]) }
gpu.barrier(cmd);                                   // 1  (was 4)
for r in 0..4 { gu(rows[r].x, rows[r].dgu) }
gpu.barrier(cmd);                                   // 1  (was 4)
for r in 0..4 { situ(rows[r].dgu, rows[r].dact) }
gpu.barrier(cmd);                                   // 1  (was 4)
for r in 0..4 { dn(rows[r].dact, rows[r].ddn) }
gpu.barrier(cmd);                                   // 1  (was 4)
for r in 0..4 { ws(rows[r].ddn, rows[r].moe) }
gpu.barrier(cmd);                                   // 1  (was 4)
for r in 0..4 { copy rows[r].moe -> dmoe[r] }
gpu.barrier(cmd);                                   // 1  (was 4)
```

8 barriers/visit with a `slot_lookup_rows4` (grid x1 workgroup looping the 4 rows so
the shared table stays coherent), or 11 with four serialised slot barriers.
**-1,152 or -1,008 per pass.** Independent of the rename: delete the three
`moe_tmp -> dmoe` barriers for r=0..2 at `:3623` (**-144**, §3.2c).

### Top 2 — control path (528/pass and 528/token; 384 of it is j=0..2 + consumer)

```rust
// (a) pure deletion, prefill-chain.rs:2330
 gpu.dispatch(cmd, &cg.pair, ...);
-gpu.barrier(cmd);
 cg.down_cur[j].dispatch(gpu, cmd, m);
 cg.down_msg[j].dispatch(gpu, cmd, m);
 gpu.barrier(cmd);

// (b) port the landed m=1 group, serve-500k.rs:3664
 if v.pass > 0 {
-    for &j in &[0,1,2] { record_ctrl_v4(gpu, cmd, l, dv4, acts, m, j, v.pass); }
-    gpu.barrier(cmd);
+    record_ctrl_grp4(gpu, cmd, l, cp, acts, m, v.pass);  // 5 barriers, stage-grouped
+    gpu.barrier(cmd);                                    // consumer barrier
 }
```

`record_ctrl_grp4` = main's `record_ctrl_grp` (`main serve-500k.rs:2204`) with
`dmat4`/`dense4_or_old` for `down_cur/down_msg`, plus the per-j planes
(`dpost/dfin/dctrld/dctrld2/dinv/dfn/dffnout` x 3 = 112 KB, the exact set in
`docs/bar-cut.md:105-110`). **(a) -24; (b) -240, -0.89 ms [A].** Note (b) is already
in main and measured there; this is a port, not a new experiment.

### Top 3 — `hist_step -> copy_post` (44/token, m=1 only)

```rust
// serve-500k.rs:2635-2645
 if !abl(A_HIST) {
     for h in vp.hist.iter().flatten() { gpu.dispatch(cmd, &h.0, ...); }
-    gpu.barrier(cmd);
+    let post_reads_hist = sh.is_some()
+        && (v.shared && v.pass == 2 || is_sg && v.pass == 0);
+    if post_reads_hist { gpu.barrier(cmd); }
     if let Some((p, push)) = &vp.copy_post { gpu.dispatch(cmd, p, ...); }
 }
```

4 visits keep the barrier (il 11/17 pass 0 and pass 2), 44 drop it. **-44/token.**

---

## 5. Expected milliseconds

Two independent cost models, both from measured per-barrier costs.

**Model A — the NOP-probe floor: 3.7 us/barrier [M].**
`docs/weight-path.md:146-149`: "one extra tiny dispatch in-graph is **2.44 us**, one
dispatch + full barrier is **6.17 us**, so a barrier is **3.7 us** at this graph
shape [M]". Same figure in `docs/plan-50.md:338` (`1,915 x 3.7 us ~= 7.1 ms`) and
`:89` (`2,104/token at 3.7 us`).

**Model B — the landed scratch cut: 0.89 ms / 240 barriers [A], with a [M] e2e pair.**
`docs/bar-cut.md:146` gives `240 x 3.7 us = 0.89 ms/token [A]`;
`docs/autonomous-log.md:6051-6064` reports the landed result:
"G1 24 visits x 3 planes, **0 differ** ... G3 500K paired **scratch 77 ms vs off
78 ms**, transcripts identical ... At 500K it is **1 ms**, inside the 0.89 ms [A]
projection". So Model B's own measured e2e is 1 ms / 240 = **4.17 us/barrier
[M, +-1 ms p50 resolution]**, consistent with 3.7 us.

Model B is a projection that was then measured, so it is the best evidence that
3.7 us is the right multiplier for the full graph. The micro-loop files in the
landed scratch tree are *not* usable as a second constant: the same "old" control
chain reads 0.0058 ms/call in `barscratch/results/raw/m17/ctrl-diff-timed.txt` and
0.1206 ms/call in `barscratch/results/raw/m17/ctrl-diff.txt` for the same
arithmetic (`max_abs=0` in both), i.e. the two timing modes disagree by 20x. Use
3.7 us for in-graph barriers and treat every [A] below as order-of-magnitude on
the pass/token total, not as a per-visit prediction.

| cut | barriers | ms @ 3.7 us [A] | ms @ 0.89/240 [A] | tag |
|---|---:|---:|---:|---|
| m=1: hist barrier (44) + ctrl j=3 (24) | 68/token | **0.252** | 0.252 | [C]+[A] |
| m=4: experts moe_tmp r<3 (144) + ctrl j=3 (24) | 168/pass | **0.622** | 0.623 | [C]+[A] |
| m=4: experts rename 32->11 | 1,008/pass | **3.730** | 3.738 | [C]+[A] |
| m=4: experts rename 32->8 (rows4 slot) | 1,152/pass | **4.262** | 4.273 | [C]+[A] |
| m=4: ctrl scratch port | 240/pass | **0.888** | 0.890 | [C]+[A] |
| m=1: ctrl scratch | 240/token | **0.888** | 0.890 | [M] 1 ms, above |
| **m=4 all of the above** (168 + 1,008 + 240) | 1,416/pass | **5.24** | 5.25 | [A] |
| **m=1 all available today** (68 + 240) | 308/token | **1.14** | 1.14 | [A] |

Context for those numbers, so they are not over-read:

* m=1 token p50 is 77 ms (`breakdown2.log:55`); 1.14 ms is **1.5 %**. The barrier
  term is 1,915 x 3.7 us = 7.1 ms = 9.2 % of the token, of which 308/1,915 = 16 %
  is removable by the cuts above.
* m=4 pass p50 is 299.3 ms (`exact4b.log:356`); 5.24 ms is **1.75 %**. The whole
  3,040-barrier term is 11.2 ms [A] = 3.7 % of the pass. **The barrier group is not
  the binding term of the spec pass** — the four sequential expert reads are
  (`docs/spec-verify-impl.md` §10: 4 x 0.86 GB instead of the union; the union
  kernel, not the barrier merge, is what moves the pass).
* Per emitted token: at A=0 (the measured runs) all 5.24 ms lands on one token; at
  A=3 it is 1.31 ms/token.

---

## 6. What is not claimed, and the gates

1. **Nothing here was run.** Every count is [C] except the two totals in §1 and the
   cost constants in §5. The [C] model is exact (1,960 -> 1,915 and 3,040 -> 2,995,
   and it independently reproduces the documented 528 control barriers), but it is
   still a source count.
2. **The spec pass currently fails exactness** (`exact4b.log:361`,
   `Error: spec-check: 97 mismatch(es)`; `stage10.log` ends in a lost device). Any
   speed work on that path is worth only after G1/G2 pass; the barrier cut does not
   change arithmetic, so it cannot fix or break the mismatch — but it also cannot be
   measured until the pass is correct.
3. **Gate for each patch**: same dispatch sequence, one fewer barrier, then
   (i) a plane-level diff at a control visit (the `--ctrl-diff` pattern), (ii)
   `--spec-check` PASS with an identical 64-token transcript, (iii) a paired p50 on
   the same binary with the cut toggled. The landed scratch cut is the template: it
   was predicted at 0.89 ms [A], measured 1 ms [M], and is bit-exact.
4. **What would falsify the 3.7 us model on this path**: the m=4 pass has 4x the
   work between barriers, so the marginal barrier cost may be lower there (more
   overlap to hide the drain) — the 5.24 ms should be read as an upper bound, and
   the only way to settle it is the paired A/B with `INKLING_*` toggles on one
   binary.
5. **The largest reducible barrier group is not the largest reducible term.** The
   1,536-barrier expert group is worth 3.7-4.3 ms; the expert *bytes* it guards are
   worth tens of ms. If the union kernel lands, the 4-row serialisation disappears
   with it, and this patch becomes moot — sequence the union first.
