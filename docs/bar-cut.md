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
