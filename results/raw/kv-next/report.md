# The next KV representation: the asymmetric 3.5 GB point

Status: CPU-only research memo, 2026-12-03. **No GPU job, no build, no source edit.**
Tags: **[M]** measured (raw log cited), **[A]** arithmetic from a measured byte/time,
**[P]** projected from a measured point, **[S]** speculative. Raw paths are inline and
indexed in §7. Nothing here is an end-to-end result.

## 0. The answer

The only representation in this repo's data that reaches <=3.5 GB/token **and** leaves the
quantity the 16K QA gate is sensitive to — the attention scores — unperturbed is:

**read all of K at the current 4-bit cell (72 B/key), read V for only the top half of the
keys by exact weight (36 B/key), and restore the dropped V mass with the exact V row-sum
(one vector per head, 0.03 GB of scores/mask).**

Byte count: **3.49 GB/token at u_v = 0.50** [A]. Quality reference: **1.269% output error
at a 44.08% exact union** [M, `results/raw/refine/refine-c128.csv`, arm `exact`]. At
u_v = 0.50 the new scheme has the same exact ranking as that row, a larger exact-V set
(50% vs 44%), and an exact-denominator tail instead of renormalisation — so 1.269% is the
number it must beat, not a bound. It avoids both measured QA killers: dropped keys (the selector's k02/k10 failures at
every frac tested, §2.1) and blurred K (WHT's 9/10 -> 6/10 at *lower* MSE, §2.2). What it
does not avoid is the engineering: the DRAM rate of a 50%-density row gather is unmeasured,
and a ~1% V-only perturbation has never been through the 30-sample gate.

The same family's no-selection end is **K 4-bit (72 B) + V 2-bit per-token (34 B) = 3.39 GB**
[A], margin-exact, a pure dense stream, with a measured **16.35% V-only error** [M]
(`docs/ports-kv.md:126`). That is the time-safe, quality-riskier twin.

Everything else that reaches 3.5 GB either perturbs K — the WHT lesson — or does not cut
the read at all (cross-layer sharing, §5.2).

## 1. The arithmetic the target implies

The official dense figure is `500,000 keys x 160 B/key x 64` where `64 = 8 KV heads x 8
global visits`: **5.12 GB/token** (`docs/refinekv-port.md:57-59`,
`docs/attn-bytes-audit.md:236-243`). So:

| target | B/key/head/visit | fraction of dense | multiplier |
|---|---:|---:|---:|
| dense | 160 | 100% | 1.00x |
| **3.5 GB/token** | **109.4** | **68.4%** | **1.46x** |
| project's 3.8 GB *total* (`docs/plan-50.md:31-44`) | <=34 (KV only) | <=21% | >=4.7x |

3.5 GB of KV is a **1.46x cut**, not an 8x one. That is the single most important fact in
this brief: the byte target is mild, and the binding constraint is the QA gate. The repo's
own 3.8 GB target is *total* bytes and is much stricter; at 3.5 GB KV plus 2.81 GB weights
and the 0.77 GB score plane the total is 7.08 GB = 22.1 ms at 320 GB/s [A]. For 20 ms the
score plane must also go. It can: the fused global pass removes it and is measured at
-4.6 ms/token (`docs/attn-bytes-audit.md:188-205`, `:350-366`), and it is currently off only
because the code comment has the two A/B arms swapped (`:94-120`). **Flip `--fused` first;
it is independent of every candidate below.**

A note on the two time targets, because they are not the same problem. At the measured
token-average rate (8.70 GB / 77 ms = 113 GB/s [A]), 38 ms needs 4.3 GB total and 20 ms needs
2.3 GB; at the 320 GB/s peak, 38 ms needs 12.2 GB (already satisfied) and 20 ms needs 6.4 GB.
So 38 ms is a *rate* problem (expert gather, barriers) unless you also halve bytes, and 20 ms
is the byte problem this memo addresses. 3.5 GB of KV is the 20-ms-at-320 budget, nothing
more.

Two structural facts bound what a representation can do:

- **The 8 visits are 4 physical layers**: 5, 11, 17, 23 (`is_swa = il % 6 != 5`). (The
  0/6/12/18 in the brief are the residual-block starts; the global attention layer is the
  *last* layer of each 6-layer block, hence 5/11/17/23.) Layers 11 and 17 are visited three
  times each by the loop, so 4 of the 8 visits are re-reads of the same two caches
  (`docs/attn-bytes-audit.md:292-301`). The loop barrier means pass *p*'s query for layer 11
  does not exist until pass *p-1* has finished layers 12..17, 6..11: "There is no point in the
  graph where two passes' queries for the same layer coexist. The 3x read is inherent to the
  loop, not a scheduling miss" (same section).
- **Cross-pass sharing is already built and does not touch the read.** `-KvShare global`
  takes 48 slots to 44, 8 global cache layers to 4 (`docs/cross-pass-kv.md:64-87`), but each
  of the 8 visits still reads its cache. It is a residency win, and it costs quality:
  PPL +6.15% / +6.27% / +6.39% at 4K/16K/28K, and q8K/q4V recovers only 1.0% of the gap
  (`docs/cross-pass-kv.md:96-110`, `docs/kv-precision.md:13-27`). "More bits preserve the
  wrong content more accurately" is the measured sentence (`kv-precision.md:21-23`).

So: bytes are `160 x union` for a mask, or `sum of per-tensor bits` for a codec. There is no
third knob. The rest of this report is which of those two, and where.

## 2. Why the gate, not the bytes, decides this

### 2.1 Selection loses the needle, and budget does not buy it back

The 16K QA sweep in `results/raw/sel-qa-sweep/` is the decisive measurement. Same binary,
same checkpoint `q16d1`, same 10 questions, same seed `0x9e3779b97f4a7c15`, `--think-budget
32`, decode 320, temp 0.6, top-p 1.0. Dense: **10/10**. `--sel-gpu` at `--sel-frac`:

| arm | score | failure set | p50 |
|---|---:|---|---:|
| dense | **10/10** | - | 58 ms |
| f = 0.08 | 8/10 | k02, k10 | - |
| f = 0.11 | 7/10 | k01, k02, k10 | - |
| f = 0.15 | 8/10 | k02, k10 | **65 ms** |

[M] `sweep.txt`, `dense.score.txt`, `f008.score.txt`, `f011.score.txt`, `f015.score.txt`,
`dense.err` (`p50 58 ms`), `f015.err` (`p50 65 ms`). The curve is **not monotone**: 8 -> 7 ->
8. k02 ("who fetched the workbag") and k10 (the summary) fail at every frac tested. That is
a ranking failure of the pq88w sketch, not a budget failure — and raising the union is also a
*speed* regression at 16K (65 vs 58 ms): the selector's scan, gather and extra dispatches
cost 7 ms against the 0.7 ms of KV a 16K cache holds.

The 3-seed version of the same arm is **20/30 vs dense 24/30** (k02 and k10 fail in all
three selector seeds; it adds k05 and k06) [M] `docs/kv-sparse-engine.md:1019-1026`,
`results/raw/sel-fit/mixture/qa3/`. Pre-registered rule was `>=27/30 and within 2 of dense`
(`scripts/sel-mixture-qa3.ps1`), so the flag stays off. Note the absolute clause is already
unmeetable on this checkpoint (dense itself is 24/30); the operative clause is the paired
delta.

### 2.2 A dense blur is worse than its MSE suggests

WHT is the counter-example that kills every "lower output error therefore fine" argument.
On the same engine data it *improves* storage error 5.26% -> 4.23% and every head improves
or ties, yet the 16K QA goes **9/10 -> 6/10** on three fixed-seed runs [M]
`docs/kv-wht.md:44-64`, `:89-100`. The attributed mechanism is margin flattening: top1-top2
-3.2%, the opposite of the selector's +74% sharpening (`docs/plan-50.md:64-66`). WHT+q4 is
5.44% vs the current q4's 8.14% on the f16 dump [M] `docs/kv-wht.md:194-205`.

So the gate is sensitive to *which* error, not just how much:

| perturbation | output error | margin | 16K QA |
|---|---:|---:|---:|
| current q4_0 K/V | 8.14% vs f16 [M] | 1.00 | 24/30 over 3 seeds [M] |
| WHT + q4 | 4.23-5.44% [M] | **-3.2%** [M] | **6/10** (three runs; ref 9/10) [M] |
| pq88w select 11-12% | 4.4-5.5% [M] | +74% [M] | 20/30 [M] |

(The error and margin columns are 500K/128K-dump numbers; the QA column is the 16K gate. They
are shown together to contrast *structure*, not as one experiment.)

The first row is the headroom proof: the model already runs at 8.14% storage error and passes
most QA. The second row is the warning: a *better* MSE can still lose three questions if it
moves K. **The safe move is to not move K at all, and spend the byte cut on V.**

## 3. Ranked shortlist (max 5)

Ranked by *plausibility of passing the 16K QA gate at <=3.5 GB/token*, with the measured
evidence distance shown. P(pass) is subjective, in the style of `docs/lit-kv-2026.md`.
Ranks 1-2 assume the bit-exact 72 B cell (`docs/attn-bytes-audit.md:367-379`); at the current
80 B cell they are 3.84 and 3.65 GB and miss the target. Rank 3 has its own layout.

| # | representation | built here? | B/key | GB/token | measured quality reference | time path | P(pass) |
|---:|---|---|---:|---:|---|---|---:|
| **1** | **K full 72 B + V top-50% by exact weight + exact V row-sum tail** | **no** (tail machinery exists, two-phase read does not) | 108.6 | **3.49** | 1.269% @44.08% exact union [M] | 50%-density gather: **unmeasured** | 0.40-0.50 |
| **2** | **K full 72 B + V 2-bit per-token 34 B (no selection)** | **no** | 106 | **3.39** | V-only 16.35% [M]; V q4 2.27% [M] | dense stream 237-254 GB/s | 0.20-0.30 |
| **3** | **K 3-bit 56 B + V 3-bit 50 B (KVQuant axes, no selection)** | **no** | 106 | **3.39** | 12.2% joint plain 3-bit [M]; components 6.52/6.91% [M] | dense stream | 0.10-0.15 |
| **4** | **learned per-head V budget (allocation layer on #1/#2)** | **no** | 96-108 | **3.07-3.46** | same family; per-head spread unmeasured | same as parent | 0.35-0.45 |
| **5** | **cross-layer KV sharing (5/11/17/23 -> one)** | **yes, as storage** (`-KvShare`) | 160 | **5.12 (no cut)** | +6.26% PPL on the measured analogue [M] | none | 0 |

### 3.1 Rank 1 — K full, V top-u, exact V row-sum

**Mechanism.** One pass reads every K row at the existing 4-bit precision and computes the
exact scores for all keys; it keeps a compact per-KV-head mask of the **union of the three
query heads' top-u sets** (the same union the current selector reads, sized so the union is
`u` of the pool) and their f16 scores — not the 48 MB f32 score plane. A second pass reads V
only for those rows, and the reducer adds `(sum_all_V - sum_selected_V) * (mass_tail /
count_tail)` — the exact residual mean, already maintained by `kv_rowsum` and already used by
`tail_sel` (`docs/kv-sparse-engine.md:280-292`). The attention distribution is computed from
unperturbed K at each visit; the only approximation is the V average for the keys outside the
union. The exact-arm `union` column below is the same quantity, so the x-axis maps one-to-one.

**Bytes.** K `72 x 500,000 x 64 = 2.304 GB`; V at u=0.50 `1.152 GB`; scores+mask ~0.03 GB
[A] (`72 B` cell from `docs/attn-bytes-audit.md:367-379`; `0.032 GB per B/key` from
`500,000 x 64`). Total **3.49 GB**, 109 B/key. At u=0.45 it is 3.37 GB.

**Dependency.** The 72 B K cell is the bit-exact repacking of the current 80 B cell (same f16
scales, same nibbles; `attn-bytes-audit` §5.2, -0.517 GB). It is not built. With the current
80 B cell, K is 2.56 GB, the same scheme is **3.84 GB**, and it misses the 3.5 GB target.
Ranks 1 and 2 in the table above both assume it; rank 3 does not.

**Evidence.**
- Exact top-44.08% (3-head union, every key scored exactly for the ranking) is **1.269%**
  mean output error, cos 0.999792, p99 8.63, worst 13.10 [M]
  `results/raw/refine/refine-c128.csv` rows `exact,none,f=0.25`; reproduced as 1.269 vs
  published 1.269 in `docs/refinekv-port.md:105`. That row renormalises over the union; the
  scheme here has the same union definition, more exact V (a 50% union vs 44%), and an
  exact-denominator tail, so 1.269% is a conservative reference point, not a bound.
- Exact top-20.66% is 3.414% [M] `docs/refinekv-port.md:104`.
- The tail mechanism is worth 2.9 points at a fixed union: 7.307% -> 4.412% at f=5% [M]
  `docs/refinekv-port.md:115`, `:192`; one global vector is as good as any chunk width
  (frontier monotone 18.4-18.5 B/key, `:16-29`).
- The oracle-mass row explains what a tail can and cannot do: with the true residual mass the
  error is *worse* (5.107% vs 4.297%) because the mean V is not the weight-concentrated V
  [M] `docs/refinekv-port.md:218-227`. In this scheme the dropped mass is ~3.4% at a 44%
  union (mass captured 0.9660, same CSV), so the bias term is small; the first experiment
  must fit the one scalar, not assume lambda=1.
- V is the **safer** side to spend, even though it is not the numerically cheaper one. At
  equal bits V is slightly worse in isolation: q4 2.27% (V) vs 1.89% (K), q3 6.91% vs 6.52%
  [M] `docs/ports-kv.md:116-129`, `:142-149`. But V is downstream of the softmax: a V error
  cannot flatten the top1-top2 margin, which is the measured WHT failure mode. That asymmetry,
  not the MSE, is why the byte cut goes on V.

**First experiment (zero build).** `attn-refine` already has an `exact` arm (exact top-f
selection, no tail; `rust-engine/src/bin/attn-refine.rs:961`) and an env-driven `FGRID`. Run
it above its default ceiling (0.25) on the real 128K dump:

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
$env:PHASE="eval"; $env:THREADS="8"; $env:CHUNKSZ="200000"
$env:FGRID="0.30,0.35,0.40,0.45,0.50"; $env:OUTNAME="exact-high"
.\target\release\attn-refine.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\refine
```

Read `results/raw/refine/exact-high.csv`, rows `arm=exact, tail=none`, columns
`union,out_err,cos,p90,p99,worst,margin_keep`. **Do not use that file's `gb_token` column**:
it charges `union x 160` and omits the first full-K pass. The scheme's bytes are
`(72 + 72*union) x 0.032` GB.

**Gate.** At the row whose union first reaches 50%: `out_err <= 1.5%`, `cos >= 0.9995`,
`p99 <= 5`, `worst <= 8`, `margin_keep >= 0.999`. At union >= 63%: `out_err <= 1.0%`. Then
and only then build `--vfrac 0.50 --vtail rowsum` and run the 3-seed QA (§4.2).

**Failure mode.** (a) The 128K dump is document-reading; the 16K gate is answer generation,
and if the V tail is regime-sensitive the number will move. (b) At 50% density the V read is
half-dense: the measured 90 GB/s gather is an 11%-density number (`docs/plan-50.md:50-62`),
so the token saving at 50% is somewhere between 0 and 10 ms and must be benchmarked before it
counts. (c) If the dropped mass at u=0.5 is >5% rather than ~2%, the one-vector V tail will
not carry it and the row is dead at 3.5 GB.

### 3.2 Rank 2 — K full, V 2-bit, no selection

**Mechanism.** Leave K and the entire score path bit-identical. Quantise V to 2 bits with a
per-token scale (KIVI's V axis, the best measured 2-bit V layout: 16.35% vs 21.23% for
per-block, `docs/ports-kv.md:126-129`), fuse the dequant into `attn_vsum`. One pass, no mask,
no second pass, no index buffer — it composes with the already-measured fused path.

**Bytes.** 72 + 34 = 106 B/key = **3.39 GB** [A]. If per-channel V (40 B) is used instead:
3.58 GB, over the target.

**Evidence.** V isolated at q2 is **16.35%**; q3 is **6.91%**; q4 is **2.27%** [M]
`docs/ports-kv.md:116-129`. K is untouched, so the measured attention margin is exactly 1.000
at that layer by construction (V is downstream of the softmax). The current q4 cache runs at
8.14% total error and passes 24/30, which is the only reason a 16% V-only error is worth a
slot at all.

**First experiment.** `attn-ports` already produces the V-only isolated table
(`PHASE=refine`, `KVSUB=v`, `docs/ports-kv.md:116`). The new measurement is the QA, not the
error: build the V-2bit read/write path and run §4.2. Gate `>=22/30` and no seed worse than
dense-2.

**Failure mode.** 16.35% V noise is 2x the current total cache error. If the gate is roughly
proportional to error, that costs 4-6 questions. It is margin-neutral but not answer-neutral,
and the downstream layers see the perturbed hidden state. This is the candidate to run only
if rank 1's CPU gate fails.

### 3.3 Rank 3 — uniform 3-bit K+V with KVQuant axes

**Mechanism.** Port KVQuant (arXiv 2401.18079): per-channel K quantisation **before RoPE**,
per-token V, 1% outlier channels kept at higher precision. No selection, no training, dense
stream.

**Bytes.** K 56 B (3-bit + per-32 scale) + V 50 B (3-bit + per-token scale) = 106 B/key =
**3.39 GB** [A]; the no-scale floor quoted in the lit doc is 3.07 GB
(`docs/lit-kv-2026.md:134-135`).

**Evidence.** KVQuant reports **+0.07 PPL at 3-bit** and +0.33 at 2-bit (LLaMA-7B, WikiText-2,
4K) [paper, `docs/kv-sota.md:22-27`, `:83`]. On our data, per-channel 3-bit is **6.52%** for K
isolated and per-token 3-bit is **6.91%** for V isolated [M] `docs/ports-kv.md:103-129`;
plain uniform 3-bit RTN was **12.2%** joint [M] `docs/lit-kv-2026.md:149`. The per-channel
axis is a real gain at equal bits in our own data: 1-bit per-channel is 41.64% at 32 B vs
83.09% per-block at 48 B [M] `docs/kv-codec-trained.md:89-101`.

**First experiment.** Build `--kv-bits 3` with the KVQuant axes, then §4.2. A cheaper
pre-screen is `attn-ports` with `KVSUB=kv` and a 3-bit per-channel axis on the 16K f16 dump;
gate isolated K and V each `<=7%` and `margin_keep >= 0.98`.

**Failure mode.** This is the one that moves K. Every measured QA loss here has been a K-side
effect (WHT at lower MSE), and 12.2% joint is 1.5x the current q4 error. The byte case is
excellent; the quality case is the weakest of the three. Treat as a stack after rank 1, not a
first bet.

### 3.4 Rank 4 — learned per-head V budgets

**Mechanism.** In rank 1/2, give each of the 8 KV heads its own `u_v` (or its own V bit
width) from a calibration pass, instead of one global budget.

**Bytes.** K 2.304 GB + V at mean `u=0.42` = 0.97 GB -> **3.27 GB**; at mean 0.35 -> 3.11 GB
[A]. Or, for rank 2, 4 heads at 2 bits and 4 at 3 bits: `72 + (4x34 + 4x50)/8 = 114 B/key`
= 3.65 GB (over) — the pure V-budget version on rank 1 is the useful one.

**Evidence.** The per-KV-head query spectra differ by 2-4x in concentration: condition number
231-1124, top-10 energy 39.7-82.5%, diagonal max/min 10.9-368.7 [M]
`docs/kv-sparse-engine.md:471-483`. The worst pair in the whole KV-representation study is
head-local (t=25, h=0 at 16.9% error at a 25% per-head budget, i.e. 58% union) [M]
`docs/novel-kv.md:123-127`, which is both the reason a budget could help and the reason it may
not.

**First experiment.** Same run as §4.1, but emit per-head `out_err` vs union (a 10-line
extension of the CSV, no new kernel). Gate: if the `u` needed for 1% error varies by <1.3x
across the 8 heads, drop the idea; if >=2x, the byte gain is real.

**Failure mode.** A head that needs the needle cannot be given a smaller budget, and the 16K
failures are single-key. Eight thresholds add kernel state for at most ~0.2 GB.

### 3.5 Rank 5 — cross-layer KV sharing (5/11/17/23)

**Mechanism.** Store one KV for the four global layers (or merge them, MiniCache-style) and
reconstruct per-layer corrections.

**Bytes.** **5.12 GB — no read cut** [A]. Sharing changes storage, not traffic: each of the 8
visits reads its cache. CLA says it explicitly — "CLA has no direct effect on the memory
bandwidth consumed by the attention mechanism in each decoding step, because even shared KV
cache layers must be separately re-read from main memory in each attention layer"
(arXiv 2405.12981 §2, quoted in `docs/kv-sota.md:40-46`).

**Evidence.** The measured analogue is cross-*pass* sharing: 44 slots, 4 global layers,
PPL +6.26% at 16K and q8K/q4V does not recover it (+6.20% vs +6.26%) [M]
`docs/cross-pass-kv.md:96-110`, `docs/kv-precision.md:13-27`. The cross-layer version is
worse-conditioned: the query metrics of different global layers are near-orthogonal, HS
0.02-0.12 [M] `docs/kv-sparse-engine.md:562-574`. A fused multi-layer read is the only way it
could cut bytes, and it needs two layers' queries to coexist — the same barrier that forbids
fusing the 3 passes (`docs/attn-bytes-audit.md:299-301`).

**Verdict.** Cannot meet the target by construction. Do not spend a slot on it.

## 4. The recommended first experiment

**One experiment, two stages. Stage 1 is CPU-only, zero build, ~5 minutes, and it kills or
qualifies the whole family before any kernel work.**

### 4.1 Stage 1 — the exact-union curve above 44%

Command in §3.1. Why this is the right first measurement: it is the *only* existing
instrument that selects with exact scores against a real dense reference at the union the byte
target implies. The default grid stops at f=0.25 (44.08%, 1.269%); the three points we need
are 50/57/63%, and they are one env var away.

Pass: at union 50%, `out_err <= 1.5%`, `cos >= 0.9995`, `p99 <= 5`, `worst <= 8`,
`margin_keep >= 0.999`; at union 63%, `out_err <= 1.0%`.

Kill: if union 50% is `>3%`, the V-half read is no better than the pq selector's 5.48% at 16K
and the family is dead at 3.5 GB; go to rank 2 (V 2-bit) or rank 3.

Why 1.5%: the current q4 cache already runs at 8.14% error and passes 24/30, while the
selector at 5.48% lost 4/30 — so the gate is not a smooth function of error, but 1.3-1.5% is
the only measured regime close enough to dense to be worth a QA run. This is a judgement
threshold, stated as one.

### 4.2 Stage 2 — the 16K QA, same-seed dense comparison

Pre-register the rule before the run. The existing rule in `scripts/sel-mixture-qa3.ps1`
(`>=27/30 and within 2 of dense`) is unmeetable on this checkpoint because dense itself is
24/30; use the paired form: **arm >= 22/30 total (dense 24/30 minus the 2-question tolerance)
and no seed below 7/10**. Three seeds
`11400714819323198485`, `2611923443488327891`, `13249961062380153450`; 10 questions;
`--ctx 16384 --decode 320 --think-budget 32 --temp 0.6 --top-p 1.0`; checkpoint `q16d1`;
fixture `fixtures/qa-gt16k.json`, questions `fixtures/qa-gt16k-serve.tsv`.

The arm's argv is the `$argv` block in `scripts/sel-mixture-qa3.ps1` with the selector flags
replaced by the new `--vfrac 0.50 --vtail rowsum` (K path unchanged), e.g.:

```powershell
.\target-sel\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag q16d1 --ctx 16384 --no-wht `
  --plan ..\fixtures\serve-500k-expert-plan.txt --questions ..\fixtures\qa-gt16k-serve.tsv `
  --decode 320 --think-budget 32 --temp 0.6 --top-p 1.0 --effort high `
  --seed <seed> --skip-fast-check --vfrac 0.50 --vtail rowsum `
  --out ..\results\raw\kv-next\s<seed>-vasym.txt
```

Then score with `python scripts\qa-groundtruth.py --fixture fixtures\qa-gt16k.json
--transcript <out>` (the driver already does this). Report the failure set per seed, not just
the count: k02/k10 are the needles that separate "budget" from "ranking".

### 4.3 Stage 3 (only if 1 and 2 pass) — the 500K rate at 50% density

`attn-sparse gather` with a 50%-density index list (the existing file is the 11.34% list) on
the 500K geometry; the existing measured point is 0.78 ms/visit at 11.34%
(`docs/plan-50.md:50-54`). Gate: `<=1.6 ms/visit` (dense is 2.82).
If it is 3 ms, the mask saves bytes on paper and loses time; rank 2 (dense codec) becomes the
deployment.

## 5. Named candidates considered and rejected

### 5.1 Per-query-conditioned fit (the AM doc's only open shape)

**Rejected for this target, not for all time.** The fit does not cut bytes: at a fixed union
it cuts error, and bytes are `160 x union` regardless. At 3.5 GB the union is 68%, where the
exact arm's measured 1.269% at 44% projects to ~1% [P] — there is nothing for a fit to
recover. The fit only becomes the question when the union must fall below ~20%, i.e. a
<=1.0 GB KV budget.

If that target ever arrives, the evidence is against the current calibration:
- AM as specified is 16.8% error at 12% union vs the per-query arm's 3.07% at 11.2% —
  5-6x worse, and beta's gain saturates at ~1.5-2.2 points because the normalised output
  cancels a global weight (`docs/attn-matching.md:16-31`, `:47-55`).
- The reference ratio is the structural gap: 384 queries per KV head against 14,660 retained
  keys, `n/t = 0.026`, three orders of magnitude below the paper's `n/t = 17-80`
  (`docs/attn-matching.md:73-81`).
- Held-out operator estimation needs thousands of rows: 381 rows gives a LOO whitening
  mismatch of 229.8 against a matched 128; 19,638 rows gives 130.2 [M]
  `docs/kv-sparse-engine.md:967-978`.
- A 10% change in the calibration set moved one query 4x [M] `docs/kv-sparse-engine.md:838-857`.

The right instrument if it is ever revisited is the 6,144-query continuation dump
(`fixtures/attn-match-192k.txt`), as the AM doc says. It is not this target.

### 5.2 RefineKV / Multipole chunk centroids

Already built and measured; the verdict is that the *mean V and its mass* are the useful part
and the cluster hierarchy is not. Chunk width 16 -> 4096 keys falls monotonically 48.2 -> 18.4
B/key at equal error (`docs/refinekv-port.md:16-29`). One vector wins:
4.412% at 11.34% union, 18.2 B/key [M] `docs/refinekv-port.md:30-38`. The scheme in §3.1 is
the same tail, but with K never dropped and V selected by exact weight instead of a chunk mean.

### 5.3 CISA, RazorAttention, AM, pass elimination, WHT, 2/3-bit RTN, trained VQ

Closed with raw logs (this brief; `docs/cisa-prescreen.md`, `docs/razor-prescreen.md`,
`docs/attn-matching.md`, `docs/kv-wht.md`, `docs/kv-codec-trained.md`,
`docs/kv-sparse-engine.md` §11). Do not re-run; see §6.

### 5.4 Lossless / entropy coding

Passes the QA gate by construction (bit-exact logits) but cannot be evaluated for time on
this box: the decoder would have to run at the read rate. A 1.46x lossless ratio on 4-bit
nibbles that are already near-uniform is **[S] unlikely**, and the decode cost is fatal at
3.5 GB/token. Not a candidate.

### 5.5 V temporal delta coding

Adjacent-token V is correlated, so a delta + 3-bit code could beat absolute 3-bit at equal
bytes. But random access to key *j* requires decoding all deltas since the last keyframe;
with keyframes every 32 keys the read does 32x the decode work, which is worse than the byte
saving. **Rejected on access pattern [S]**, before quality. (Group-wise deltas are just a
different block scale, i.e. already in the codec.)

## 6. Do not re-run

1. **pq88w `--sel-gpu` at the tested fracs 0.08/0.11/0.15 on the 16K QA.** Measured 8/7/8
   of 10 with k02/k10 failing at every frac; 65 ms p50 vs dense 58 ms.
   `results/raw/sel-qa-sweep/`.
2. **The 3-seed selector QA (`sel-mixture-qa3`).** 20/30 vs 24/30, rule says off.
   `results/raw/sel-fit/mixture/qa3/`.
3. **Attention Matching.** 3-8x worse at equal union; beta saturates; C_v overfits. Do not
   re-run as specified. `docs/attn-matching.md`.
4. **CISA / RazorAttention / pass elimination.** Closed with logs; pass elimination is QA
   4/10 (this brief).
5. **WHT on K.** Lower MSE, 9/10 -> 6/10. `docs/kv-wht.md`.
6. **Plain 2-bit and 3-bit RTN, uniform.** 23.6% and 12.2% joint. `docs/lit-kv-2026.md:147-149`.
7. **Dense trained VQ at 8/12 B/key.** 85.19% / 99.88% error, attention collapse
   (`docs/kv-codec-trained.md:25-31`, `:85-107`).
8. **Cross-pass KV sharing for speed.** +6.26% PPL, no read cut.
9. **The alpha mixture sweep.** Best 5.884% mean / 7.192% worst, fails 4.5; the curve is
   non-monotone and one alpha step moved a query 3.9x (`docs/sigma-mix.md:410-441`).
10. **Per-head top-256 / 0.2% budgets.** 23.6% error at the oracle; the cache is not that
    concentrated at 128K (`docs/novel-kv.md:69-93`).

## 7. Evidence index

| claim | raw / doc |
|---|---|
| 5.12 GB = 500K x 160 x 64 | `docs/refinekv-port.md:57-59`, `docs/attn-bytes-audit.md:236-243` |
| 8 visits = 4 layers, 4 re-reads, no fusion | `docs/attn-bytes-audit.md:292-301` |
| two-pass 5.971 GB, score plane 0.776 GB | `docs/attn-bytes-audit.md:188-205` |
| fused -4.6 ms, sign inverted in comment | `docs/attn-bytes-audit.md:94-120`, `:350-366` |
| 72 B cell, -0.517 GB bit-exact | `docs/attn-bytes-audit.md:367-379` |
| exact top-44.08% = 1.269% | `results/raw/refine/refine-c128.csv`; `docs/refinekv-port.md:105` |
| exact top-20.66% = 3.414% | `docs/refinekv-port.md:104` |
| tail 7.307 -> 4.412 at f=5% | `docs/refinekv-port.md:115`, `:192` |
| chunk width monotone, one vector wins | `docs/refinekv-port.md:16-29` |
| oracle mass is worse (5.107%) | `docs/refinekv-port.md:218-227` |
| lambda table, optimum 1.4x super-key | `docs/refinekv-port.md:245-256` |
| QA 20/30 vs dense 24/30 | `docs/kv-sparse-engine.md:1019-1026`; `results/raw/sel-fit/mixture/qa3/` |
| 16K frac sweep 8/7/8 | `results/raw/sel-qa-sweep/{sweep.txt,dense.score.txt,f008.score.txt,f011.score.txt,f015.score.txt}` |
| 16K p50 58 vs 65 ms | `results/raw/sel-qa-sweep/dense.err`, `f015.err` |
| WHT 8.14 -> 5.44%, QA 6/10 | `docs/kv-wht.md:15-27`, `:89-100` |
| V isolated q4/q3/q2 = 2.27/6.91/16.35% | `docs/ports-kv.md:116-129` |
| K isolated q4/q3 = 1.89/6.52% | `docs/ports-kv.md:142-149` |
| plain 3-bit 12.2%, 2-bit 23.6% | `docs/lit-kv-2026.md:147-149` |
| KVQuant +0.07 PPL at 3-bit | `docs/kv-sota.md:22-27`, `:83` |
| per-head spectra 231-1124, 39.7-82.5% | `docs/kv-sparse-engine.md:471-483` |
| cross-pass +6.26%, q8K/q4V no help | `docs/cross-pass-kv.md:96-110`, `docs/kv-precision.md:13-27` |
| CLA no bandwidth benefit | `docs/kv-sota.md:40-46` |
| LOO 381 vs 19,638 rows | `docs/kv-sparse-engine.md:967-978` |
| AM 16.8% @12%, n/t=0.026 | `docs/attn-matching.md:16-31`, `:73-81` |
| mixture 5.884/7.192 fail | `docs/sigma-mix.md:410-441` |
| non-KV 39.6 ms, 4.07 GB/50.7 ms | `docs/kv-sparse-engine.md:176-195` |
| 20 ms = 6.4 GB total | `docs/plan-50.md:31-44` |
| QA argv / score script | `scripts/sel-mixture-qa3.ps1` (`$argv` block), `scripts/qa-groundtruth.py` |

## 8. One-line summary for the handoff

**At 3.5 GB the bytes are not the problem; the scores are. Read all of K at 72 B, read half
of V by exact weight at 36 B, restore the dropped V with its exact row-sum: 3.49 GB, a
bit-exact score path, and a measured 1.269% reference at the neighbouring union. Measure the
exact-union curve to 63% on the CPU before building anything; if it holds, the only remaining
question is 30 QA samples.**
