# V-union at 50%: the read saves 6.3 ms/token, the scheme nets 2.2, and one cold number decides the sign

Status: CPU-only analysis, 2026-12-03. **No GPU run, no build, no source edit.** Every number is
tagged **[M]** measured (raw log cited), **[A]** arithmetic from a measured byte count or rate,
**[P]** projected from a measured point, **[S]** speculative. Nothing here is an end-to-end
result. Raw paths are inline and indexed in §8.

## 0. The answer

**Time.** At 50% density the V read is **0.72 ms/visit** (160.3 MB @ 223.5 GB/s [M rate,
A bytes]) against 1.51 ms dense (320.5 MB @ 212 GB/s [M]). That is 6.3 ms/token on the V half
alone. The scheme nets **2.18 ms/token** (20.32 → 18.14 [A]) after the score plane (1.40), the
separate stats pass (0.88) and the split-pass rate (+1.02 for V, -0.56 back on the reduce). It nets
**0.78 ms** if the score plane stays f32, and **-0.92 ms** if the cold 50% rate is the contended
145 GB/s instead of the clean 223.5. Verdict: **faster than dense, but by 4-11% of the attention
term; a wash at the current f32 plane; 7-9 ms slower than the existing 11% sparse path.** The sign
is set by two numbers, not by the byte count: the score-plane width (1.4 ms) and the cold scatter
rate (3.1 ms between 223.5 and 145 GB/s).

**Quality.** The candidate is **exact top-u V + exact tail**, not pq88w — exact captures 1.42
points more mass inside the union at the same density. But **exact+tail is not measured**: the
harness runs `exact` and `exact+sink` with `tails = [None]` unconditionally
(`rust-engine/src/bin/attn-refine.rs:961,963`). The measured exact row at 51.4% union passes
out_err/cos and **fails** the tail gate: p99 **6.797**, worst **10.073** against 5 / 8. pq88w +
chunk-100 is the only measured V scheme that passes (0.709%, p99 2.876, worst 4.549), and it does
so solely by topping up 1.73% of dropped mass — not by ranking better.

**The record is wrong.** "p99 13.31, worst 52.91" in the commit message (`608b9be`) and
`docs/autonomous-log.md` are the `attn_ms` and `token_ms` columns of that CSV row. The measured
p99 is **6.797** and worst is **10.073**. The exact arm misses the tail gate by 1.36x / 1.26x, not
2.7x / 6.6x. Correcting this does not change the verdict (it still fails), but it changes how much
room the tail has to close.

**What decides it.** Two zero-build runs:
1. **Speed, 10 s:** `attn-sparse.exe gather --keys 500000 --union 0.50`, read the **cold**
   interleaved row. Pass ≤1.98 ms for the K+V read (V-only 0.99); hard kill ≥3.14 ms (§6.1).
2. **Quality, ~15 min:** `serve-500k --sel-gpu --sel-frac 0.30` on 3 seeds. The QA gate has
   **never been run above a 29% union**; the 50% union where this scheme lives is untested even
   with the selector that already exists (§6.2).

## 1. What was actually measured at f = 0.30

`results/raw/refine/exact-high.csv`, rows at f = 0.300 (columns reordered for reading):

| arm | tail | union | mass | tail mass | total mass | out_err | cos | p90 | p99 | worst | attn_ms | token_ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pq88w | none | 50.76% | 0.9607 | 0 | 0.9607 | 1.357% | 0.999798 | 3.737 | 7.837 | 11.634 | 13.175 | 52.77 |
| **pq88w** | **chunk-100** | **50.76%** | 0.9607 | **0.0173** | **0.9780** | **0.709%** | 0.999958 | 1.697 | **2.876** | **4.549** | 13.175 | 52.78 |
| exact | none | 50.71% | 0.9749 | 0 | 0.9749 | 0.956% | 0.999873 | 2.610 | 6.928 | 10.291 | 13.164 | 52.76 |
| **exact+sink** | **none** | **51.40%** | 0.9756 | 0 | 0.9756 | **0.930%** | 0.999879 | 2.540 | **6.797** | **10.073** | 13.314 | 52.91 |

`attn_ms` 13.314 and `token_ms` 52.91 were transcribed as "p99 13.3, worst 52.9". The p99/worst
columns are 6.797 / 10.073. The log prints the same row on one line
(`results/raw/refine/exact-high.log`, line beginning `exact+sink   none   0.300`).

Three facts follow, and they drive the rest of this report:

1. **Exact wins inside the union.** At the same ~50.8% density it captures 0.9749/0.9756 of the
   mass vs pq's 0.9607, and its no-tail error is 0.956/0.930% vs 1.357%. The exact ranking is
   genuinely better, worth +1.4 points of captured mass for +1.2% bytes (51.40 vs 50.76 union).
2. **pq wins overall only because of the tail.** 0.9780 total mass beats 0.9756 by 0.24 points,
   and that is the entire 0.22-point out_err gap (0.709 vs 0.930).
3. **So the candidate is the intersection, and it does not exist in the data:** exact top-u
   *plus* a tail. The harness never runs it (§5.2).

## 2. Bytes: 3.49 GB becomes 3.87 GB with the selector the scheme needs

Scheme bytes per token, 72 B/key cell, u = V density:

```
K full            72 x 500,000 x 64                    = 2.304 GB
V at u            72u x 500,000 x 64                    = 2.304u
u = 0.5140 (exact+sink, the measured 51.40% row)         = 1.184 GB
                                                total    = 3.488 GB   -> 3.49 GB
```

That matches `results/raw/kv-next/report.md` §3.1 and the `3.48 GB` in the autonomous-log entry.
**It is missing the selector.** Pass B reads V only, so it needs the per-key weights; the only
alternatives are a second K pass (2.56 GB, dead) or a stored weight plane. Three honest variants:

| weight store | bytes/token | total | gate |
|---|---:|---:|---|
| f16 scores, 24 heads x 500k x 2 B x 8 visits, write + read | 0.384 GB | **3.87 GB** | over 3.5 |
| f8 scores (same count, 1 B) | 0.192 GB | **3.68 GB** | over 3.5 |
| per-chunk local selection, keep only selected f16 weights (50%) + mask | 0.192 GB | **3.68 GB** | over 3.5; union is local, not global |
| mask only (the memo's `0.03 GB`) | 0.030 GB | 3.52 GB | requires knowing the global threshold before scoring |

The last row is the one the memo priced. A global top-50% threshold cannot be known before all
keys are scored, so "mask only" is only reachable with a *stale* or *per-chunk local* threshold.
The f16 plane is the design that preserves the measured exact-union semantics, and it puts the
scheme at **3.87 GB, not 3.49**. State the byte claim with its score plane or not at all.

Selector cost in time is the same argument: 0.177 ms/visit = **1.40 ms/token** for the f16 plane
[§3], 0.70 ms for f8, 0 if the union is local.

## 3. Time, per visit and per token

### 3.1 Measured constants

| constant | value | source |
|---|---|---|
| dense fused pass | 2.37 ms, 644.2 MB, 271.8 GB/s | `docs/score-plane.md:15-25` |
| dense fused + reduce | **2.54 ms/visit = 20.32 ms/token** | same |
| dense two-pass | 3.12 ms/visit = 24.96 ms/token (pass A 1.34 + stats 0.11 + V 1.58 + reduce 0.10) | `docs/score-plane.md:20-22` |
| K dot-only phase | 1.24 ms, 320.5 MB, 258 GB/s | `docs/score-plane.md:95` |
| V dense-only phase | 1.51 ms, 320.5 MB, 212 GB/s | `docs/score-plane.md:95` |
| pass A (K + f32 scores) | 1.34 ms, 368.5 MB, 275 GB/s | `docs/score-plane.md:72` |
| pass B (scores + V) | 1.60 ms, 368.6 MB, 230 GB/s | `docs/score-plane.md:72` |
| dense stream, 640 MB | 2.03 ms, 314.8 GB/s | `results/raw/v-union/gather-100.log` |
| **V read at 50% density** | **1.43 ms for 320.5 MB K+V, 223.5 GB/s** → V-only 0.72 | same, `interleave u=0.50` |
| V read at 50%, separate planes | 1.76 ms, 181.9 GB/s | same, `separate u=0.50` |
| V read at 11.34%, cold | 0.85 ms for 72.6 MB K+V, 85.4 GB/s | `results/raw/sparse-gpu/gather-probe.log` |
| pq88w selector, 8 layers | 4.31-4.34 ms + ~0.3 LUT/thresh | `docs/kv-sparse-engine.md:72-76,121-124` |
| existing sparse attention term | 6.4 + 4.4 + 0.3 = 11.1 ms | `docs/plan-50.md:56-59` |

The 11.34% row is a **contended-window** number: the same log's dense stream is 227.0 GB/s, not
314.8. Scaled by 314.8/227.0 it is ~118 GB/s; I use 118 [P] and show the sensitivity in §3.4.

### 3.2 The three arms, bytes x rate

Per token, 8 global visits. Rates are measured; the V-50 and V-11 rates are the measured density
rates applied to their byte counts.

| line | bytes GB | GB/s | ms | label |
|---|---:|---:|---:|---|
| dense fused K+V | 5.154 | 271.8 | 18.96 | M |
| dense reduce | - | - | 1.36 | M |
| **dense total** | **5.154** | | **20.32** | **M** |
| K full (pass A, incl. f16 score write) | 2.564 | 275.0 | 9.32 | A |
| V top-50% | 1.282 | 223.5 | 5.74 | A on M |
| f16 score plane (write+read) | 0.384 | 275.0 | 1.40 | A |
| stats pass | - | - | 0.88 | M |
| reduce | - | - | 0.80 | M |
| **V-50 total** | **4.224** | | **18.14** | **A** |
| V top-11.34% | 0.291 | 118 | 2.46 | P rate |
| **V-11 total** | **3.239** | | **14.86** | **A** |
| dense two-pass, for reference | 5.154 | | 24.96 | M |

**Where the naive saving goes.** The same 4.224 GB at the fused 271.8 GB/s would be 15.54 + 1.36
= 16.90 ms. The actual is 18.14. The 1.24 ms difference is the V scatter (1.282 GB at 223.5
instead of 271.8 = +1.02) plus the separate stats pass (0.88) minus the cheaper reduce
(0.10 vs 0.17 × 8 = -0.56), plus 0.10 of f16/partials rounding.

The isolated V phase drops 1.51 → 0.72 ms, which is the 6.3 ms/token headline. That comparison is
against a V-only kernel at 212 GB/s; the fused path reads V inside a 271.8 GB/s stream, so the
*marginal* value of the removed 160 MB is 4.72 ms, and the difference (1.6 ms) is the fused V
phase's own inefficiency, which the replacement is not required to beat.

So: **18% fewer bytes, 10.7% less time.** The V cut is real but it is 25% of the KV bytes, and
K is still half the read.

### 3.3 Sensitivity: the two numbers that set the sign

| variant | V-50 read/visit | total/visit | ms/token | vs 20.32 | label |
|---|---:|---:|---:|---:|---|
| **f16 scores (central)** | 0.72 | 2.27 | **18.14** | **-2.18** | A |
| f32 scores (status quo engine) | 0.72 | 2.44 | 19.54 | -0.78 | A |
| no score plane (per-chunk local union) | 0.72 | 2.18 | 17.44 | -2.88 | A, union differs |
| cold scatter at the contended ratio (145 GB/s) | 1.11 | 2.66 | 21.24 | **+0.92** | P |
| V read at the dense stream rate (314.8) | 0.51 | 2.06 | 16.47 | -3.85 | P |
| V-11, exact scores | 0.30-0.43 | 1.85-1.98 | 14.8-15.8 | -4.5 to -5.5 | A on P rate |

The spread is 21.24 to 16.47 ms on the same 3.84 GB of KV. Two terms own it: the weight store
(f16 vs f32 = 1.4 ms) and the cold V rate (223.5 vs 145 = 3.1 ms). Everything else is second
order. Any claim about this scheme that does not name both is not a measurement.

### 3.4 Verdict on time

- **vs dense (fused): 2.18 ms/token faster, 10.7% of the attention term, 3.3% of a 64-66 ms
  token [A].** On the README's own numbers that is 64-66 ms → 61.8-63.8 ms, not a step change.
- **vs the current f32 score plane: 0.78 ms, a wash.**
- **vs the existing 11.34% sparse path: 6.7 ms slower** (11.4 vs 18.1 [M/A]). The V-union is a
  quality play, not a time play.
- **The one end-to-end sparse measurement in this repo went the wrong way:** pq88w at 20.84%
  union measured **81 ms vs 77 ms dense** (`README.md:122`), despite an attention-term projection
  of 11.1 vs 25.0 ms. A 2.2 ms microbenchmark win has never survived this engine before. Do not
  claim the 2.2 ms as a token win until an end-to-end A/B says so.

## 4. The 50% density number: two measurements, 2x apart

This is the empirical crux, so it gets its own section.

### 4.1 The two logs

| run | dense stream | 50% interleaved | ratio to stream | window |
|---|---:|---:|---:|---|
| `sparse-gpu/gather-probe.log` (11-30 02:44) | 227.0 GB/s (2.82 ms) | **3.05 ms, 104.9 GB/s** | 0.46 | contended |
| `v-union/gather-100.log` (12-03 05:14) | 314.8 GB/s (2.03 ms) | **1.43 ms, 223.5 GB/s** | 0.71 | clean |

Same shader (`kv_gather.comp`, mtime 11-30 02:41, before both runs) and the same 160 B-row
interleaved mode 3, five threads per row. The 2.1x difference tracks the 1.39x dense-stream
difference plus a better density ratio. The old number is the one in `docs/kv-sparse-engine.md:54`
and in the autonomous log ("~105 GB/s ... may be a wash"); the new number says the opposite.

### 4.2 What is cache and what is not

- The 50% working set is 320.5 MB K+V per visit, 3.3x the 96 MB Infinity Cache. A repeat read
  cannot be cache-served, so the 1.43 ms is a DRAM number even though the harness takes a
  best-of-6 over the same index. **[M]**
- The 11.34% working set is 72.6 MB and **does** fit in 96 MB. The density sweep's 0.42 ms /
  173.5 GB/s at u=0.11 in the new log is therefore a cache artifact. The honest 11% number is
  the old cold one, 0.85 ms / 85.4 GB/s, scaled to clean clocks ≈118 GB/s. **[M + P]**
- The 100% "cold" block in the new log (3.67 ms) is 1.7x its own warm block (2.21 ms) on an
  identical address set (at u=1.0 the rotated index is the same set). It is a transient, not a
  density effect. Do not use it to discount the 50% number. **[M, contaminated]**

### 4.3 The threshold

The scheme beats dense fused iff the V-50 read is ≤0.99 ms/visit:

```
pass A 1.25 + stats 0.11 + score read 0.09 + reduce 0.10 = 1.55
2.54 - 1.55 = 0.99 ms  (equivalently 160.3 MB at >= 162 GB/s)
```

Measured warm-clean: 0.72 ms, margin 1.37x. If the cold penalty is the contended ratio
(0.46 × 314.8 = 145 GB/s), it is 1.11 ms and the scheme **loses** to dense. The two existing
measurements straddle the threshold: 0.72 passes, 1.11 fails. That is why §6.1 is the decisive
experiment and why no verdict is claimed yet.

## 5. Quality: exact+tail is the candidate, and it is unmeasured

### 5.1 Mass explains the whole ordering

| arm | union | mass in union | tail mass | total | out_err | p99 | worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| pq88w none | 50.76% | 0.9607 | 0 | 0.9607 | 1.357% | 7.837 | 11.634 |
| exact none | 50.71% | 0.9749 | 0 | 0.9749 | 0.956% | 6.928 | 10.291 |
| exact+sink none | 51.40% | 0.9756 | 0 | 0.9756 | 0.930% | 6.797 | 10.073 |
| **pq88w chunk-100** | 50.76% | 0.9607 | **0.0173** | **0.9780** | **0.709%** | **2.876** | **4.549** |

pq's tail captures 0.0173 / 0.0393 = **44.0%** of the mass it dropped. Apply the same fractional
capture to exact+sink's dropped 0.0244 → +0.0107 → **0.9863 total**, which would beat pq+tail by
0.8 points [P]. Apply pq's tail *ratios* to exact's tail columns (p99 × 0.367, worst × 0.391) →
**p99 ≈ 2.49, worst ≈ 3.94** [P]. Both would clear the incumbent. This is a projection from one
mechanism's measured fractional effect; it is not a measurement, and §5.2 says why.

### 5.2 The harness never runs exact+tail

`rust-engine/src/bin/attn-refine.rs`:

```
961: Arm { name: "exact",      exact_sel: true,  sink: false, tails: vec![Tail::None] },
962: Arm { name: "pq88w+sink", exact_sel: false, sink: true,  tails: vec![None, Cov(100), Cov(50)] },
963: Arm { name: "exact+sink", exact_sel: true,  sink: true,  tails: vec![Tail::None] },
```

So "the exact tail fails" is a statement about **exact without a tail**. The scheme's tail has
never been run on the exact arm. The one-line CPU experiment (no GPU, ~126 s) is to add
`Tail::Cov(100)` (and `Gain(100)`) to arms 961/963 and re-run `FGRID=0.30,0.35,0.40`. That is the
cheapest decisive quality measurement in this whole track, and it has not been done.

Also note what the analyzer measures: `add_key` uses the exact weights and exact V rows; `pqs` is
used only by `top_order_pool` for selection (`attn-refine.rs:1316-1317`). So 0.709% is a
**ranking-only** error. The engine's pq path computes weights from the codes, so its real error is
larger than any number in this table. That asymmetry favors the exact-K design.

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

**The gate that decides the candidate:** exact+tail must (a) pass the CPU tail clauses and (b) beat
the incumbent's 0.709 / 2.876 / 4.549. Until (a) is measured, the candidate is a projection.

### 5.4 The tail-free fallback: u = 0.63

If exact+tail does not land, raising u is the other way to pass the tail gate with no new
mechanism. From `exact-high.csv`:

| row | union | out_err | p99 | worst | bytes (72 B cell) | + f16 plane |
|---|---:|---:|---:|---:|---:|---:|
| f=0.40 exact+sink | 63.12% | 0.533% | **4.427** | **6.561** | 3.76 GB | 4.14 GB |
| f=0.50 exact+sink | 73.08% | 0.300% | 2.763 | 4.081 | 3.97 GB | 4.36 GB |

u=0.631 passes every CPU tail clause with **no tail at all**. Cost: 3.76-4.14 GB (over the 3.5
target) and time 19.6 ms (V 202 MB @ 224 = 0.90/visit), i.e. **-0.7 ms vs dense** [A]. So the
byte target and the tail gate collide at exactly u≈0.50: at 3.5 GB you need the tail; without the
tail you need 3.76 GB and give up the speed case. That is the real trade, stated as arithmetic.

(Deployed V is q4 at 72 B/key while the analyzer's exact rows use f16 V, so 0.930%/0.533% are
selection-only errors on top of a codec both arms share. The relative ordering stands; the
absolute numbers are optimistic.)

## 6. The decisive measurements

### 6.1 The timing probe (10 s, zero build)

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
.\target\release\attn-sparse.exe gather --keys 500000 --union 0.50 2>&1 |
  Tee-Object ..\results\raw\v-union\gather-50.log
```

The binary already exists (2026-11-30 05:32) and contains mode 3 (interleaved 160 B rows, five
threads, read-only) and `run_cold` (rotates the index between reps). No build.

**What to read.**
1. `stream one visit dense (640.0 MB): X ms Y GB/s` — **window check.** Require Y ≥ 280. If
   Y < 250 the card is contended, repeat; the 02:44 run at 227 produced the misleading 105.
2. `interleave u=0.50` — warm best-of-6, expect ~1.43 ms / 223 GB/s. Context only.
3. `uniform 11.34%: separate A ms (...) | interleaved cold B ms (...) | warm C ms` — **the
   decisive number is B.** The label is hardcoded (`attn-sparse.rs:720`) and is wrong for
   `--union 0.50`; with this command that block *is* the 50% operating point, 320.5 MB K+V.

**Thresholds** (V-only = B/2, because the block reads K+V; total = 1.55 + V-only, where 1.55 is
pass A 1.25 + stats 0.11 + score read 0.09 + reduce 0.10):

| B (K+V, cold) | V-only | total/visit | ms/token | verdict |
|---:|---:|---:|---:|---|
| ≤1.80 ms | ≤0.90 | ≤2.45 | ≤19.6 | **PASS** — clear win (0.7-2.2 ms) |
| 1.80-1.98 | 0.90-0.99 | 2.45-2.54 | 19.6-20.3 | **MARGINAL** — 0-0.7 ms win; quality-only case |
| 1.98-3.14 | 0.99-1.57 | 2.54-3.12 | 20.3-25.0 | **LOSS** vs fused, still beats the two-pass |
| ≥3.14 ms | ≥1.57 | ≥3.12 | ≥25.0 | **KILL** — loses to both; use u=0.63 or 11% |

The hard kill is B ≥ 3.14 ms; the deployability kill is B ≥ 1.98 ms, because at that point the
scheme no longer beats the fused dense path it would replace. Pre-register this before the run.
Run it twice in one quiet window and report the dense-stream calibration next to it; a single
number without the stream calibration is not usable on this box.

### 6.2 The quality probe (~15 min, zero build)

The QA gate has never seen a 50% union. `--sel-frac` is plumbed with no clamp
(`serve-500k.rs:4877`, default 0.055), and frac ≈ union/1.69, so:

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

This is the pq-scored V-50 arm, with engine weights. It is ~1.7 ms/token faster than the exact
design (it reads K only for the selected rows, so 2.56 GB of KV instead of 3.84, and pays 4.7 ms
for the selector), but it perturbs the weights as well as the ranking. It needs no build, and it
answers the two questions the CPU data cannot:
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
| V-50 read | 0.72 ms/visit | **M** rate, A bytes | `gather-100.log` u=0.50 |
| V-50 **cold** read | **not measured** | — | only warm best-of-6 exists |
| V-50 total attention | 18.14 ms/token | **A** | §3.2 |
| V-50 total with f32 plane | 19.54 ms/token | **A** | §3.3 |
| V-11 total with exact scores | 14.9-15.6 ms/token | **A** on **P** rate | §3.2 |
| existing 11.34% sparse attention | 11.1 ms (contended); ~9.3 clean | **M / P** | `plan-50.md:56-59` |
| end-to-end sparse vs dense | 81 vs 77 ms | **M** | `README.md:122` |
| exact/sink quality at 51.4% | 0.930 / 6.797 / 10.073 | **M** | `exact-high.csv` |
| pq+chunk-100 quality at 50.8% | 0.709 / 2.876 / 4.549 | **M** | `exact-high.csv` |
| exact+tail quality | ~0.5 / ~2.5 / ~3.9 | **P** | §5.1, unmeasured |
| scheme bytes at u=0.514 | 3.49 (no plane) / 3.87 (f16) | **A** | §2 |
| u=0.631 tail-free pass | 3.76 / 4.14 GB, 19.6 ms | **A** | §5.4 |
| 50% union QA | **not measured** | — | §6.2 |

## 8. Evidence index

| item | path / line |
|---|---|
| exact/pq rows at f=0.30, all columns | `results/raw/refine/exact-high.csv`; `exact-high.log` (`exact+sink   none   0.300`) |
| exact curve 7%→44% | `results/raw/refine/refine-c128.csv` (`arm=exact`) |
| exact arms have no tail | `rust-engine/src/bin/attn-refine.rs:961,963` |
| selection vs weights in the analyzer | `attn-refine.rs:1316-1317`, `add_key` |
| fused and two-pass phase costs | `docs/score-plane.md:15-25,67-73,95-97` |
| 50% and 100% gather, clean window | `results/raw/v-union/gather-100.log` |
| 50% and 11.34% gather, contended window | `results/raw/sparse-gpu/gather-probe.log` |
| old density sweep, 137/105/89/90 | `docs/kv-sparse-engine.md:54-56` |
| selector scan 4.31-4.34 ms / 8 layers | `docs/kv-sparse-engine.md:72-76,121-124` |
| existing sparse attention term 11.1 ms | `docs/plan-50.md:50-62` |
| end-to-end 81 vs 77 ms | `README.md:122` |
| scheme 3.49 GB and the CPU gate | `results/raw/kv-next/report.md` §3.1, §4.3 |
| QA 3-seed rule and argv | `results/raw/kv-next/report.md` §4.2 |
| QA sweep only to f=0.15 | `results/raw/sel-qa-sweep/sweep.txt` |
| `--sel-frac` unclamped | `rust-engine/src/bin/serve-500k.rs:4877` |
| hardcoded "11.34%" print label | `rust-engine/src/bin/attn-sparse.rs:720` |
| p99 13.3 misread | commit `608b9be` message; `docs/autonomous-log.md` tail |

## 9. One-line handoff

**At 50% density the V read is 223.5 GB/s, so the V half is worth 4.7 ms/token at the fused rate
and the scheme nets 2.2 ms (18.1 vs 20.3) with an f16 score plane, 0.8 ms with f32, and -0.9 ms if
the cold rate is 145 GB/s; it is 7 ms slower than the existing 11% sparse path. The quality
candidate is exact top-u + tail, which the harness has never run; the measured exact row fails
p99/worst at 6.80/10.07 (not 13.3/52.9). Run the cold 50% gather (pass ≤1.98 ms K+V) and the
zero-build `--sel-frac 0.30` QA before building anything.**
