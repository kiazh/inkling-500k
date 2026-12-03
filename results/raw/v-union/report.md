# V-union at 50%: a wash, 20.30 vs 20.32 ms/token — the V cut is real, the density penalty eats it

Status: CPU-only analysis, 2026-12-03. **No GPU run by this agent, no build, no source edit.** The
timing run cited below (`gather-508.log`, 05:30:42) was produced by a sibling session; this report
only reads it. Every number is tagged **[M]** measured (raw log cited), **[A]** arithmetic from a
measured byte count or rate, **[P]** projected from a measured point, **[S]** speculative. Nothing
here is an end-to-end token. Raw paths are inline and indexed in §8.

## 0. The answer

**Time: a wash.** The 50.8%-density V read has now been measured cold, one index per visit, at
**1.98 ms for 325.1 MB of K+V = 164.5 GB/s** (`gather-508.log`, `interleaved cold`). The same
log's repeated-index sweep row is **1.43 ms / 223.5 GB/s**, and that is the number the current
commit quotes; it is not the token loop, where the eight visits read eight different sets and the
96 MB cache cannot serve the previous one. At the cold rate the scheme is **20.30 ms/token vs the
fused dense path's 20.32 — a 0.1% difference, i.e. a tie.** With the current f32 score plane it is
**21.7, i.e. 1.4 ms slower.** Verdict: **the V-union does not save time at 50% density.** It also
does not lose: it is a tie, and the tie is the arithmetic — see §3.2.

**Quality: the candidate is exact top-u V + exact tail, and it is unmeasured.** Exact captures 1.42
points more mass inside the union than pq at the same density (0.9749 vs 0.9607). But
`attn-refine` runs `exact`/`exact+sink` with `tails = [None]` unconditionally
(`rust-engine/src/bin/attn-refine.rs:961,963`), so exact+tail has never been run. The measured
exact row at 51.4% union passes out_err/cos and **fails** the tail gate: p99 **6.797**, worst
**10.073** against 5 / 8. pq88w + chunk-100 is the only measured V scheme that passes (0.709%,
p99 2.876, worst 4.549), and it does so solely by topping up 1.73% of dropped mass.

**The record is wrong in two places.** (a) "p99 13.31, worst 52.91" in commit `608b9be` and
`docs/autonomous-log.md` are the `attn_ms` and `token_ms` columns; the p99 is **6.797** and worst
**10.073**. (b) Commit `6c3bce6` ("a real -2.8 ms/token, not a wash") uses the 1.43 ms
repeated-index sweep row. The cold operating point in that commit's own log is 1.98 ms, and it
puts the scheme at a tie. Both corrections are arithmetic on the cited CSV/log, not re-runs.

**What is still worth measuring.** Only quality. The timing question is settled enough to stop
spending on it: (1) the 50%-union QA gate has never been run (`--sel-frac 0.30`, §6.2, zero
build); (2) exact+tail is a one-line CPU run (§5.2). If both pass, the case for the V-union is
"same speed as dense, much better than the 11% sparse path" — a quality product, not a speed one.

## 1. What was actually measured at f = 0.30

`results/raw/refine/exact-high.csv`, rows at f = 0.300:

| arm | tail | union | mass | tail mass | total mass | out_err | cos | p90 | p99 | worst | attn_ms | token_ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pq88w | none | 50.76% | 0.9607 | 0 | 0.9607 | 1.357% | 0.999798 | 3.737 | 7.837 | 11.634 | 13.175 | 52.77 |
| **pq88w** | **chunk-100** | **50.76%** | 0.9607 | **0.0173** | **0.9780** | **0.709%** | 0.999958 | 1.697 | **2.876** | **4.549** | 13.175 | 52.78 |
| exact | none | 50.71% | 0.9749 | 0 | 0.9749 | 0.956% | 0.999873 | 2.610 | 6.928 | 10.291 | 13.164 | 52.76 |
| **exact+sink** | **none** | **51.40%** | 0.9756 | 0 | 0.9756 | **0.930%** | 0.999879 | 2.540 | **6.797** | **10.073** | 13.314 | 52.91 |

`attn_ms` 13.314 and `token_ms` 52.91 were transcribed as "p99 13.3, worst 52.9". The p99/worst
columns are 6.797 / 10.073; the row is on one line of `exact-high.log` (`exact+sink   none
0.300`). The exact arm misses the tail gate by 1.36x / 1.26x, not 2.7x / 6.6x.

Three facts drive the rest:

1. **Exact wins inside the union.** At the same ~50.8% density it captures 0.9749/0.9756 of the
   mass vs pq's 0.9607, and its no-tail error is 0.956/0.930% vs 1.357%. Worth +1.4 points of
   captured mass for +1.2% bytes (51.40 vs 50.76 union).
2. **pq wins overall only because of the tail.** 0.9780 total mass beats 0.9756 by 0.24 points,
   and that is the entire 0.22-point out_err gap (0.709 vs 0.930).
3. **The candidate is the intersection, and it does not exist in the data:** exact top-u *plus* a
   tail (§5.2).

## 2. Bytes: 3.49 GB becomes 3.87 GB with the selector the scheme needs

```
K full            72 x 500,000 x 64                    = 2.304 GB
V at u            72u x 500,000 x 64                    = 2.304u
u = 0.5140 (exact+sink, the measured 51.40% row)         = 1.184 GB
                                                total    = 3.488 GB   -> 3.49 GB
```

That matches `results/raw/kv-next/report.md` §3.1 and the `3.48 GB` in the autonomous-log entry.
**It is missing the selector.** Pass B reads V only, so it needs the per-key weights; the only
alternatives are a second K pass (2.56 GB, dead) or a stored weight plane.

| weight store | bytes/token | total | gate |
|---|---:|---:|---|
| f16 scores, 24 heads x 500k x 2 B x 8 visits, write + read | 0.384 GB | **3.87 GB** | over 3.5 |
| f8 scores (same count, 1 B) | 0.192 GB | **3.68 GB** | over 3.5 |
| per-chunk local selection, keep only selected f16 weights (50%) + mask | 0.192 GB | **3.68 GB** | over 3.5; union is local, not global |
| mask only (the memo's `0.03 GB`) | 0.030 GB | 3.52 GB | needs the global threshold before scoring |

The last row is the one the memo priced. A global top-50% threshold cannot be known before all
keys are scored, so "mask only" needs a *stale* or *per-chunk local* threshold. The f16 plane
preserves the measured exact-union semantics and puts the scheme at **3.87 GB, not 3.49**. State
the byte claim with its score plane or not at all. Same for time: 1.40 ms/token for the f16 plane,
0.70 for f8, 0 for a local union.

## 3. Time, per visit and per token

### 3.1 Measured constants

| constant | value | source |
|---|---|---|
| dense fused pass | 2.37 ms, 644.2 MB, 271.8 GB/s | `docs/score-plane.md:15-25` |
| dense fused + reduce | **2.54 ms/visit = 20.32 ms/token** | same |
| dense two-pass | 3.12 ms/visit = 24.96 ms/token | `docs/score-plane.md:20-22` |
| K dot-only phase | 1.24 ms, 320.5 MB, 258 GB/s | `docs/score-plane.md:95` |
| V dense-only phase | 1.51 ms, 320.5 MB, 212 GB/s | `docs/score-plane.md:95` |
| pass A (K + f32 scores) | 1.34 ms, 368.5 MB, 275 GB/s | `docs/score-plane.md:72` |
| dense stream, 640 MB | 2.04 ms, 314.0 GB/s | `gather-508.log` |
| **V read 50.8%, COLD (8 different sets)** | **1.98 ms for 325.1 MB K+V, 164.5 GB/s** | `gather-508.log`, `interleaved cold` |
| V read 50.8%, cold, separate planes | 2.58 ms, 126.0 GB/s | same, `separate` |
| V read 50.8%, repeated index (cache-warm) | 1.43 ms, 223.5 GB/s | same, `interleave u=0.50` |
| V read 11.34%, cold | 0.85 ms for 72.6 MB K+V, 85.4 GB/s | `gather-probe.log` |
| pq88w selector, 8 layers | 4.31-4.34 ms + ~0.3 LUT/thresh | `docs/kv-sparse-engine.md:72-76,121-124` |
| existing sparse attention term | 6.4 + 4.4 + 0.3 = 11.1 ms | `docs/plan-50.md:56-59` |

The 11.34% row is a contended-window number (same log's dense stream 227.0); scaled by
314.0/227.0 it is ~118 GB/s [P]. Both bounds are shown in §3.3.

### 3.2 The three arms, bytes x rate

Per token, 8 global visits. Rates measured; V-50 uses the **cold** 164.5 GB/s, because the token
loop's eight visits are eight different sets.

| line | bytes GB | GB/s | ms | label |
|---|---:|---:|---:|---|
| dense fused K+V | 5.154 | 271.8 | 18.96 | M |
| dense reduce | - | - | 1.36 | M |
| **dense total** | **5.154** | | **20.32** | **M** |
| pass A: K + f16 score write | 2.756 | 275.0 | 10.02 | A |
| V top-50.8%, cold | 1.301 | 164.5 | 7.90 | A on M |
| f16 score read | 0.192 | 275.0 | 0.70 | A |
| stats pass | - | - | 0.88 | M |
| reduce | - | - | 0.80 | M |
| **V-50 total** | **4.249** | | **20.30** | **A** |
| V top-11.34%, cold | 0.291 | 118 | 2.46 | A on P rate |
| **V-11 total** | **3.239** | | **14.86** | **A** |
| dense two-pass, for reference | 5.154 | | 24.96 | M |

(Timing rows use the measured 80 B row geometry, same as the dense 5.154 GB; the 72 B cell in §2
is the unbuilt repacking and would scale both sides by 0.9 at an unmeasured sector efficiency. It
does not change the wash.)

**The arithmetic of the wash.** Removing half of V is worth 4.65 ms/token at the fused 271.8 GB/s.
The remaining half runs at 164.5, not 271.8, and that costs **3.12**. The score plane costs 1.40,
the separate stats pass 0.88, and the cheaper reduce gives back 0.56:

```
4.65 (V bytes) - 3.12 (density) - 1.40 (plane) - 0.88 (stats) + 0.56 (reduce) = -0.19
```

The measured total is 20.30 vs 20.32; the ~0.2 ms residual is dense partials and rounding. The
point is robust: **the density penalty alone is 67% of the gross saving, and the selector (score
plane + stats, net of the reduce credit) is another 37%.** Either one alone would erase the win;
together they make the scheme a tie at best. It is not slow because 50% density is a bad regime —
164.5 GB/s is 52% of the stream, better than the 46% the contended run suggested — it is a wash
because **K is still half the read and the selector puts back what the V cut saves.**

The isolated V phase drops 1.51 → 0.99 ms/visit (4.2 ms/token), which is the "6.3 ms" a
V-only comparison suggests. That comparison is against a V-only kernel at 212 GB/s; the fused path
reads V inside a 271.8 GB/s stream, so the marginal value of the removed bytes is 4.65, not 6.3.

### 3.3 Sensitivity: what would move the sign

| variant | V-50 read/visit | total/visit | ms/token | vs 20.32 | label |
|---|---:|---:|---:|---:|---|
| **cold, 164.5 GB/s (central)** | 0.99 | 2.54 | **20.30** | **-0.02** | A on M |
| f32 score plane (status quo engine) | 0.99 | 2.72 | 21.72 | +1.40 | A |
| no score plane (per-chunk local union) | 0.99 | 2.37 | 18.92 | -1.40 | A, union differs |
| repeated-index 223.5 GB/s (not the token loop) | 0.73 | 2.28 | 18.22 | -2.10 | M, cache-warm |
| 50% read at the dense stream rate 314 | 0.52 | 2.07 | 16.54 | -3.78 | P, unreachable |
| V-11, exact scores | 0.31-0.43 | 1.86-1.98 | 14.86-15.86 | -4.5 to -5.4 | A on P rate |

The sign lives between 18.2 and 21.7 ms, and the honest point is 20.3. A 2 ms win requires the
cache-warm rate (223.5) or no score plane; a 1.4 ms loss is what the current f32 plane produces.

### 3.4 Verdict on time

- **vs dense fused: -0.02 ms/token, 0.1%, a wash.** The 64-66 ms token becomes 64-66 ms.
- **vs the current f32 score plane: +1.40 ms, a loss.**
- **vs K-dense + V-11: 14.86, i.e. the 50% union is 5.4 ms/token slower** for 0.93% vs 5.59%
  no-tail error. If the goal is time, V-11 wins the V-density choice once K is already dense.
- **vs the existing pq-sparse 11.34% path: 6.7-9 ms slower** (11.4 contended / ~9.3 clean). The
  V-union is a quality play, not a time play.
- **The one end-to-end sparse measurement in this repo went the wrong way:** pq88w at 20.84%
  union measured **81 ms vs 77 ms dense** (`README.md:122`), despite an attention-term projection
  of 11.1 vs 25.0 ms. A microbenchmark tie has no chance of surviving this engine. Do not claim
  even the 0.02 ms.

## 4. The two 50% numbers, and which one the token loop sees

| run | dense stream | 50-51% read | rate | condition |
|---|---:|---:|---:|---|
| `sparse-gpu/gather-probe.log` (11-30 02:44) | 227.0 GB/s | 3.05 ms / 320.5 MB | 104.9 | contended window |
| `v-union/gather-100.log` (12-03 05:14) | 314.8 GB/s | 1.43 ms / 320.5 MB | 223.5 | repeated index, 6x |
| **`v-union/gather-508.log` (12-03 05:30)** | **314.0 GB/s** | **1.98 ms / 325.1 MB** | **164.5** | **cold, one index per rep** |

Same shader (`kv_gather.comp`, mtime 11-30 02:41), same mode 3 (interleaved 160 B rows, five
threads, read-only). Three different numbers from the same code.

**Why 1.43 is not the token loop.** The density sweep calls `run()`: six back-to-back dispatches
over the *same* index, min taken. The 325 MB set is 3.4x the 96 MB Infinity Cache, but the last
~96 MB of each rep is still resident for the next, so ~30% of the traffic is cache-served; and
back-to-back dispatches overlap. The operating-point block calls `run_cold()`, which uploads a
**rotated, re-sorted index** for every rep — a different 50.8% subset each time, no reuse. That is
what the token loop does: eight visits, eight different caches, separated by a full layer of work.
Its cold and warm blocks agree (1.98 / 1.97), which is what a working set 3.4x the cache should
do; the 1.43 sweep row is the outlier, not the cold number.

**Why 1.98 is believable.** 164.5 GB/s is 52% of the 314 stream, versus the contended run's 46%
(104.9/227). Interleaving wins 1.30x on the same run (2.58 separate → 1.98 interleaved). Row-thread
is 1.49 ms (218.5 GB/s) but takes the same index repeatedly, so it is the warm case, not a better
layout. Staging is 3.67 ms (read + write + read) — the known loser.

**The 11% row is cache-resident** (72.6 MB < 96 MB): the sweep's 0.42 ms / 173.5 GB/s in the new
logs is an artifact. The honest 11% number is the old cold 0.85 ms / 85.4 GB/s, scaled to clean
clocks ≈118 GB/s [P].

**Threshold.** The scheme ties dense when the V-only read is 0.99 ms/visit (1.98 ms for K+V),
which is exactly where the measurement landed (0.99 / 1.98). A clear win needs ≤0.90 ms V-only
(≤1.80 cold, ≥180 GB/s), and the cold measurement misses it by 9%.

## 5. Quality: exact+tail is the candidate, and it is unmeasured

### 5.1 Mass explains the whole ordering

| arm | union | mass in union | tail mass | total | out_err | p99 | worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| pq88w none | 50.76% | 0.9607 | 0 | 0.9607 | 1.357% | 7.837 | 11.634 |
| exact none | 50.71% | 0.9749 | 0 | 0.9749 | 0.956% | 6.928 | 10.291 |
| exact+sink none | 51.40% | 0.9756 | 0 | 0.9756 | 0.930% | 6.797 | 10.073 |
| **pq88w chunk-100** | 50.76% | 0.9607 | **0.0173** | **0.9780** | **0.709%** | **2.876** | **4.549** |

pq's tail captures 0.0173 / 0.0393 = **44.0%** of the mass it dropped. Apply the same fractional
capture to exact+sink's dropped 0.0244 → +0.0107 → **0.9863 total**, beating pq+tail by 0.8 points
[P]. Apply pq's tail ratios to exact's tail columns (p99 × 0.367, worst × 0.391) → **p99 ≈ 2.49,
worst ≈ 3.94** [P]. Both would clear the incumbent. It is a projection from one mechanism's
measured fractional effect, not a measurement, and §5.2 says why.

### 5.2 The harness never runs exact+tail

```
961: Arm { name: "exact",      exact_sel: true,  sink: false, tails: vec![Tail::None] },
962: Arm { name: "pq88w+sink", exact_sel: false, sink: true,  tails: vec![None, Cov(100), Cov(50)] },
963: Arm { name: "exact+sink", exact_sel: true,  sink: true,  tails: vec![Tail::None] },
```

So "the exact tail fails" is a statement about **exact without a tail**. The one-line CPU
experiment (no GPU, ~126 s) is to add `Tail::Cov(100)` (and `Gain(100)`) to arms 961/963 and
re-run `FGRID=0.30,0.35,0.40`. That is the cheapest decisive quality measurement in this track,
and it has not been done.

What the analyzer measures: `add_key` uses exact weights and exact V rows; `pqs` is used only by
`top_order_pool` for selection (`attn-refine.rs:1316-1317`). So 0.709% is a **ranking-only** error.
The engine's pq path computes weights from the codes, so its real error is larger than any number
in this table. That asymmetry favors the exact-K design.

### 5.3 The gates that apply

**CPU gate** (`results/raw/kv-next/report.md` §3.1, at union ≥50%): out_err ≤1.5%, cos ≥0.9995,
p99 ≤5, worst ≤8, margin_keep ≥0.999; at union ≥63%: out_err ≤1.0%.

| clause | threshold | exact+sink 51.40% | verdict |
|---|---:|---:|---|
| out_err | ≤1.5% | 0.930% | pass |
| cos | ≥0.9995 | 0.999879 | pass |
| p99 | ≤5 | **6.797** | **FAIL** |
| worst | ≤8 | **10.073** | **FAIL** |
| margin_keep | ≥0.999 | 1.027 | pass |
| incumbent (to justify +1.2% bytes) | ≤0.709 / ≤2.876 / ≤4.549 | 0.930 / 6.797 / 10.073 | **FAIL** |

**Engine gate** (`report.md` §4.2): 3 seeds × 10 questions at 16K, `--ctx 16384 --decode 320
--think-budget 32 --temp 0.6 --top-p 1.0`, checkpoint `q16d1`; **≥22/30 total and no seed below
7/10**. Dense is 24/30 on this checkpoint, so the original absolute clause (≥27/30) is unmeetable;
the paired form is the operative one. This gate has **never been run above a 29% union**
(`results/raw/sel-qa-sweep/sweep.txt`: 0.08/0.11/0.15 only; the scripted `f022` arm has no output).

### 5.4 The tail-free fallback: u = 0.63

If exact+tail does not land, raising u passes the tail gate with no new mechanism:

| row | union | out_err | p99 | worst | bytes (72 B cell) | + f16 plane | time @ cold rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| f=0.40 exact+sink | 63.12% | 0.533% | **4.427** | **6.561** | 3.76 GB | 4.14 GB | 22.2 ms |

u=0.631 passes every CPU tail clause with **no tail at all** (1.014 margin). But at the cold
164.5 GB/s the V read is 202 MB/visit = 1.23 ms, so the total is **22.2 ms, 1.9 ms slower than
dense** [A]. So the tail-free fallback is a quality-only option: 3.76-4.14 GB, +1.9 ms, versus
3.5 GB and a tail. The byte target and the tail gate collide at exactly u≈0.50: at 3.5 GB you need
the tail; without it you need 3.76 GB and lose the (already zero) speed case.

(Deployed V is q4 at 72 B/key while the analyzer's exact rows use f16 V, so 0.930%/0.533% are
selection-only errors on top of a codec both arms share. The relative ordering stands; the
absolute numbers are optimistic.)

## 6. What is still worth measuring

### 6.1 The timing question is closed

`gather-508.log` is the run the previous draft asked for, and it answers it: cold 1.98 ms for
325.1 MB K+V, 164.5 GB/s, V-only 0.99 ms, total 20.30 ms/token against dense 20.32. **A wash.**
The command, kept for reproducibility and for the next density point:

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
.\target\release\attn-sparse.exe gather --keys 500000 --union 0.508 2>&1 |
  Tee-Object ..\results\raw\v-union\gather-508b.log
```

Read in this order:
1. `stream one visit dense (640.0 MB): X ms Y GB/s` — window check, require Y ≥ 280.
2. `uniform 11.34%: ... interleaved cold B ms ... warm C ms` — **B is the number**; the "11.34%"
   label is hardcoded (`attn-sparse.rs:720`) and is wrong for any union ≠ 0.1134.
3. `interleave u=0.50` — the repeated-index row. Report it as warm, never as the token estimate.

The only timing measurement that would overturn the wash is a **cold read inside the real
attention kernel** on the 500K bank, because `gather-508` is a standalone probe; but the kernel
would have to find ~32% more bandwidth (223.5 GB/s, the warm row) than the probe at the same
density, and the probe is already the best-case layout (interleaved, no writes, one thread per
sector). Treat the wash as the working assumption.

### 6.2 The quality probe (~15 min, zero build)

The QA gate has never seen a 50% union. `--sel-frac` is plumbed with no clamp
(`serve-500k.rs:4877`, default 0.055), and frac ≈ union/1.69:

```powershell
# for each seed in 11400714819323198485, 2611923443488327891, 13249961062380153450
.\target\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag q16d1 --ctx 16384 --no-wht `
  --plan ..\fixtures\serve-500k-expert-plan.txt --questions ..\fixtures\qa-gt16k-serve.tsv `
  --decode 320 --think-budget 32 --temp 0.6 --top-p 1.0 --effort high --seed <seed> `
  --skip-fast-check --sel-gpu --sel-frac 0.30 --sel-lambda 1.4 `
  --out ..\results\raw\v-union\s<seed>-f030.md
python scripts\qa-groundtruth.py --fixture fixtures\qa-gt16k.json --transcript <out>
```

This is the pq-scored V-50 arm with engine weights: reads K only for the selected rows (2.56 GB
KV instead of 3.84), pays 4.7 ms for the selector, and perturbs the weights as well as the
ranking. It needs no build and answers what the CPU data cannot:

- Does 50% union fix k02/k10? The CPU ranking error falls 1.77% → 0.709% between 29% and 51%
  union (2.5x; 2.64% at 21%), and the QA curve was only measured from 17% to 29%.
- If it **passes** ≥22/30: the V-50 quality case is settled end-to-end, the exact-K build is not
  needed for quality, and the deployment is the existing selector at a larger frac.
- If it **fails on the same k02/k10**: the failure survives a 2.5x error reduction, i.e. it is a
  needle/ranking failure, not a budget failure. Then exact K is the only remaining lever, and
  exact+tail (§5.2) becomes the gate before any build.

## 7. Measured vs projected

| claim | value | label | basis |
|---|---|---|---|
| dense fused attention | 20.32 ms/token | **M** | `score-plane.md:15-25` |
| dense two-pass attention | 24.96 ms/token | **M** | `score-plane.md:20-22` |
| V-50 read, cold | 1.98 ms/visit (K+V), 0.99 V-only | **M** | `gather-508.log` |
| V-50 read, repeated index | 1.43 ms/visit | **M**, not token loop | same log |
| V-50 total attention | 20.30 ms/token | **A** on M | §3.2 |
| V-50 total with f32 plane | 21.72 ms/token | **A** | §3.3 |
| V-11 total with exact scores | 14.86-15.86 ms/token | **A** on **P** rate | §3.2 |
| existing 11.34% sparse attention | 11.1 ms (contended); ~9.3 clean | **M / P** | `plan-50.md:56-59` |
| end-to-end sparse vs dense | 81 vs 77 ms | **M** | `README.md:122` |
| exact/sink quality at 51.4% | 0.930 / 6.797 / 10.073 | **M** | `exact-high.csv` |
| pq+chunk-100 quality at 50.8% | 0.709 / 2.876 / 4.549 | **M** | `exact-high.csv` |
| exact+tail quality | ~0.5 / ~2.5 / ~3.9 | **P** | §5.1, unmeasured |
| scheme bytes at u=0.514 | 3.49 (no plane) / 3.87 (f16) | **A** | §2 |
| u=0.631 tail-free pass | 3.76-4.14 GB, 22.2 ms | **A** | §5.4 |
| 50% union QA | **not measured** | — | §6.2 |

## 8. Evidence index

| item | path / line |
|---|---|
| exact/pq rows at f=0.30, all columns | `results/raw/refine/exact-high.csv`; `exact-high.log` (`exact+sink   none   0.300`) |
| exact curve 7%→44% | `results/raw/refine/refine-c128.csv` (`arm=exact`) |
| exact arms have no tail | `rust-engine/src/bin/attn-refine.rs:961,963` |
| selection vs weights in the analyzer | `attn-refine.rs:1316-1317`, `add_key` |
| fused and two-pass phase costs | `docs/score-plane.md:15-25,67-73,95-97` |
| 50.8% cold and warm gather | `results/raw/v-union/gather-508.log` |
| 100% and sweep rows | `results/raw/v-union/gather-100.log` |
| 50% and 11.34% gather, contended | `results/raw/sparse-gpu/gather-probe.log` |
| old density sweep, 137/105/89/90 | `docs/kv-sparse-engine.md:54-56` |
| selector scan 4.31-4.34 ms / 8 layers | `docs/kv-sparse-engine.md:72-76,121-124` |
| existing sparse attention term 11.1 ms | `docs/plan-50.md:50-62` |
| end-to-end 81 vs 77 ms | `README.md:122` |
| scheme 3.49 GB and the CPU gate | `results/raw/kv-next/report.md` §3.1, §4.3 |
| QA 3-seed rule and argv | `results/raw/kv-next/report.md` §4.2 |
| QA sweep only to f=0.15 | `results/raw/sel-qa-sweep/sweep.txt` |
| `--sel-frac` unclamped | `rust-engine/src/bin/serve-500k.rs:4877` |
| hardcoded "11.34%" print label | `rust-engine/src/bin/attn-sparse.rs:720` |
| p99 13.3 misread | commit `608b9be`; `docs/autonomous-log.md` tail |
| "-2.8 ms/token" from the warm row | commit `6c3bce6`; `gather-508.log` cold line |

## 9. One-line handoff

**The 50% V-union is a wash, measured: cold 1.98 ms/visit at 164.5 GB/s (V-only 0.99), total
20.30 vs dense 20.32 ms/token. The 4.65 ms the halved V is worth is eaten by the 3.1 ms density
penalty plus the 1.4 ms score plane; the current f32 plane makes it 1.4 ms slower, and K-dense +
V-11 is 5.4 ms faster. Stop spending on speed. The remaining case is quality: run exact+tail on
the CPU (one line, 126 s) and the zero-build `--sel-frac 0.30` 3-seed QA before any build.**
