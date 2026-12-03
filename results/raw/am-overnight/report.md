# The 4.66 GB global-KV term: what can still be cut without failing QA

Status: CPU/source analysis only, 2026-12-03. No GPU job, no build, no source edit.
This report **replaces** an earlier draft that planned an Attention Matching build.
AM is closed (`docs/attn-matching.md:1-5`) and is not re-opened here.

Every number carries a raw path and a line, or is labelled `[P]` (projected) or `[A]`
(arithmetic on measured bytes). Where the repo has no measurement, this says so.

---

## 0. The term, and two arithmetic corrections that change the target

The dense global KV read at 500K is **8 visits x 500K keys x 8 KV heads x 160 B/key**
in the engine's container = **5.12 GB/token**. The same term at llama.cpp's 144 B/key
is **4.655 GB** (`results/raw/loop-bytes.txt:43-47`: 4,608 MB global + 47.186 MB SWA).
The two figures in the docs are the same quantity in two containers:

| container | B/key K+V | dense read | source |
|---|---:|---:|---|
| engine q4 (80 B + 80 B planes) | 160 | **5.10-5.12 GB** | `docs/kv-wht.md:252-256`, `docs/kv-sparse-engine.md:20` |
| llama.cpp q4 (72 B + 72 B) | 144 | **4.59-4.66 GB** | `results/raw/loop-bytes.txt:43-47` |

**Correction 1 — the "2.4 GB at 5% union" row is wrong by 9.4x.**
`docs/plan-50.md:72` and `docs/attn-bytes-audit.md:400` both say the sparse lever is
"5.12 -> ~2.4 GB at a 5% union". 5% of 5.12 GB is **0.256 GB**, not 2.4 GB; 2.4 GB
corresponds to a **46.9%** union. The measured anchor is 11.34% union -> **0.581 GB**
(`docs/kv-sparse-engine.md:20`), i.e. 0.0512 GB per point of union. At 5% union the
read is 0.256 GB and the saving is 4.86 GB, not 2.72 GB. Nothing in the repo reads
2.4 GB at 5%; the row should not be quoted.

**Correction 2 — cross-pass KV sharing is already in the engine and is not a byte cut.**
`rust-engine/src/bin/prefill-chain.rs:2493` sets `shared = pass > 0 && (il == 11 || il == 17)`,
so the Rust engine already maps the second and third visits of the two global core
layers onto the pass-0 slot. It halves the KV **footprint** (4.66 -> 2.33 GB) and does
not change the **read**: eight visits still read eight 576 MB slots. This is CLA's own
statement of the mechanism (`docs/kv-sota.md:40-46`: "even shared KV cache layers must be
separately re-read ... in each attention layer").

**Consequence.** The 5.12 GB term has *already* been cut to 0.581 GB by the sparse path
(`results/raw/sel-gpu/dense-1.txt:15` vs `sel-gpu-2.txt:15`: 99 ms / 8.35 GB vs 84 ms /
4.07 GB per token). The bytes question is answered. **The only open question is quality**,
and that is why this report ranks mechanisms by their QA evidence, not by their GB.

---

## 1. Ranked table: every KV-bytes mechanism in the repo

`read` is GB/token at 500K for the mechanism's native operating point; `delta` is against
the 5.12 GB engine dense read. `err` is the repo's own output-error metric
(`||out_sparse - out_dense|| / ||out_dense||`, defined at `docs/sigma-mix.md:44-60`).
`QA` is the 16K 3-seed gate (`fixtures/qa-gt16k.json`, budget 32) where it exists.

| # | mechanism | read GB/tok | delta | measured quality | QA | verdict | raw citation |
|---:|---|---:|---:|---|---|---|---|
| 1 | **pq88w + 1-vector tail @ 20.84% union** (f=0.10) | **1.067** | **-4.05** | **2.580% mean**, p90 5.26, p99 10.79 | **not run at this point** | **OPEN — the experiment** | `docs/refinekv-port.md:190` |
| 2 | pq88w + tail @ 11.34% union (f=0.05) | 0.581 | -4.54 | 4.412% mean (128-q CPU); engine 4.40/5.03/6.92 | **20/30** vs dense 24/30 | **blocked here**; sanctioned retry <=30% union | `docs/refinekv-port.md:187`; `results/raw/sel-fit/mixture/qa3/` |
| 3 | AM per-key bias @ 5% union | 0.256 | -4.86 | 25.03% mean, p99 101.2 | none | **CLOSED** | `results/raw/attn-match/frontier-128q.csv:22` |
| 4 | CISA chunk index @ 12.5% | 0.64 | -4.48 | 12.368% (mass-oracle chunk 7.691%) | none | **CLOSED** | `docs/cisa-prescreen.md:67,70` |
| 5 | Squeezed k-means centroids @ 12.5% | 0.64 | -4.48 | 10.746% | none | **CLOSED** (loses to pq88w 5.507%) | `docs/cisa-prescreen.md:68-69` |
| 6 | k=4 exact verify amortization | 1.28/token | -3.84 | 97 argmax mismatches, 299.3 ms/pass | n/a (exactness broken) | **OPEN, implementation bug** | `results/raw/spec-verify/exact4b.log` tail |
| 7 | 2-bit KV RTN | 2.05 | -3.07 | **23.6% end-to-end** | none | **CLOSED** | `docs/lit-kv-2026.md:148` |
| 8 | RotateKV 2-bit (outlier-aware) | 2.05 | -3.07 | never run on our data | none | **OPEN, untested** | `docs/lit-kv-2026.md:142,246-251` |
| 9 | RazorAttention head split (4/8 heads) | 2.56 | -2.56 | 21/24 heads carry >=52% remote mass | none | **CLOSED** (layer 5) | `docs/razor-prescreen.md:71-76` |
| 10 | 3-bit KV RTN | 3.07 | -2.05 | **12.2% end-to-end** | none | **CLOSED** | `docs/lit-kv-2026.md:149` |
| 11 | Pass elimination (early exit after pass 1) | 3.97 + 0.69 GB weights | -1.15 (KV only) | convergence never measured | none | **OPEN, model change** | `docs/loop-reuse.md:282-287` |
| 12 | **72 B KV cell (drop 8 B padding)** | **4.60** | **-0.517** | **bit-exact by construction** | expected identical | **OPEN, zero quality risk** | `docs/attn-bytes-audit.md:367-376` |
| 13 | Per-head V scale ("WHT V per-head") | 4.67 | -0.43 | +0.02 mean but p99 21.0 vs 16.6 | none | not recommended (tail) | `docs/kv-wht.md:200,258-260` |
| 14 | WHT rotation (quality-only, not bytes) | 5.12 | 0 | storage err 4.23% vs 5.26% | **6/10** vs 9/10 | **CLOSED** | `docs/kv-wht.md:53-55,95-101` |
| 15 | Cross-pass KV sharing | 5.12 read / 2.56 footprint | 0 | +6.27% PPL (gate <=10%) | none | **already implemented** | `docs/cross-pass-kv.md:9-14`; `prefill-chain.rs:2493` |
| 16 | Trained dense codec 12 B/key | 0.38 | -4.74 | 99.88% (VQ collapse) | none | **CLOSED** | `docs/kv-codec-trained.md:91` |
| 17 | Per-head key budget (non-uniform f) | 4.82 (-6%) | -0.30 | 4.308% at 8.54% union vs 4.054% at 9.06% | none | marginal, open | `docs/kv-codec-trained.md:159-160` |

Rows 1-2 are the same mechanism at two operating points; that is the whole point of §3.

---

## 2. What each row actually rests on

### 2.1 Sparse selection (rows 1-2) — the only -4 GB with a sub-3% measurement

The best measured selector on this model is pq88w (Sigma_q-whitened 8-bit PQ, 8 B/key
sketch) plus **one (kbar, vbar, count) tail vector per KV head per layer**, lambda 1.4.
It is measured on the real 128K dump, layer 5, 128 queries, and it is the only selector
that has a full frontier:

| f | union | B/key (exact + tail) | GB/tok | token ms [P] | err mean | p90 | p99 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.04 | 9.28% | 14.8 | 0.475 | 43.66 | 5.086% | 9.71 | 19.56 |
| 0.05 | 11.34% | 18.2 | 0.581 | 44.11 | **4.412%** | 8.45 | 17.36 |
| 0.06 | 13.35% | 21.4 | 0.684 | 44.55 | 3.898% | 7.50 | 15.57 |
| **0.10** | **20.84%** | **33.3** | **1.067** | **46.20** | **2.580%** | **5.26** | **10.79** |

Source: `docs/refinekv-port.md:186-190`. The same table's drop-tail control is 7.307% at
11.35% union (`:186`), so the tail term is worth 2.9 points — the largest single quality
win measured anywhere in the KV track.

The chunk-width sweep proves the tail is a *bulk* term and needs only one vector per head
(`docs/refinekv-port.md:143-154`): 256-key chunks reach 12.46% effective union at the same
4.56% error, one vector per KV head reaches 11.59%, 4096 keys 11.52%. Spending bytes on
more centroids buys 0.9% of union (`:132-136`).

**The engine's own selector is worse than the analyzer, and the size of the gap is not
established.** Three held-out 500K answer tokens read 4.37% @12.07%, 4.87% @12.12%, 7.00%
@12.85% (`docs/kv-sparse-engine.md:522-524`, mean 5.41%). Those are *three single queries*
against the analyzer's *128-query mean* of 4.412% with p90 8.45 — 7.00% is inside the
analyzer's own p90. They are therefore consistent with per-query variance, not proof of an
implementation gap. Any claim that "the engine is 1 point behind the analyzer" is not
supported by these artifacts.

**The QA failure is real and pre-declared.** Three seeds, 10 questions, 30 samples:

| seed | dense | `--sel-gpu` |
|---|---|---|
| `0x9E37...C15` | 10/10 | 6/10 (k02,k05,k08,k10) |
| `0x243F...8D3` | 7/10 (k02,k08,k10) | 7/10 (k02,k08,k10) |
| `0xB7E1...A6A` | 7/10 (k01,k02,k10) | 7/10 (k02,k06,k10) |
| **total** | **24/30** | **20/30** |

Raw: `results/raw/sel-fit/mixture/qa3/*.score.txt` (six files) and
`qa3-console.log:22-29`. Rule stated before the run: `>=27/30` and within 2 of dense keeps,
`<=25/30` keeps it off (`scripts/sel-mixture-qa3.ps1:10-11`). It reads **off**.

**But the rule was only ever evaluated at one operating point.** All six QA runs used
`--sel-frac 0.055` (`s11400714819323198485-sel-ans.err:75` etc.), which is 11.4-13.6%
union. The frontier says error falls to **2.580% at 20.84% union** — below every gate the
project has ever stated (4.0% at 11.34%, 4.4% at <=8%, 4.5% mean in the sigma gate). The
closure text itself permits this: "Union cap for any future retry: <=30%" (`docs/plan-50.md:378-379`).

### 2.2 Low-bit KV (rows 7, 8, 10) — mostly closed, one untested wrapper

Plain 2-bit (RTN) is **23.6%** end-to-end and plain 3-bit is **12.2%**
(`docs/lit-kv-2026.md:148-149`; also `docs/autonomous-log.md:4313-4315`). The storage
frontier agrees: WHT+q3 is 11.94% at 112 B/key, WHT+q2 is 42.41% at 80 B/key
(`docs/kv-wht.md:198-205`). Caution on the citation: **neither 23.6% nor 12.2% points to a
raw artifact**; both appear only in summary docs. Treat them as measured-but-unarchived.

The one 2-bit variant that has never been run here is RotateKV (channel-reordered FWHT +
pre-RoPE grouped-head rotation + sink-aware protection; published <0.3 PPL at 2-bit on
LLaMA-2-13B). `docs/lit-kv-2026.md:246-251` explicitly separates it from our failed plain
2-bit. It is a bytes-only cut and multiplies with any selector, so it is the natural second
stack — but it needs a kernel and a CPU simulation first, and it does not help this week.

### 2.3 Head split (row 9) — measured dead on the only profiled layer

RazorAttention/DuoAttention need a bimodal head population. On layer 5 at 128K it is a
plateau: mean remote mass 0.801, median 0.915, **21 of 24 heads >= 0.52**, only 3 heads
below 0.50 (`docs/razor-prescreen.md:71-76`). The best binary split is 2 full heads (9.1%)
or 3 (13.2%); there is no threshold that reaches 4/8 heads. Closed **for layer 5**; the
doc leaves the other seven global layers open (`:95-98`), but with 21/24 heads at >=52% the
prior is poor and the architecture already separates local context into 40 SWA layers.

### 2.4 Chunk selectors (rows 4, 5) — dominated by per-key pq88w

At 12.5% union on the same dump and evaluator: CISA 12.368%, Squeezed centroids 10.746%,
mass-oracle chunks 7.691%, exact top-k oracle 7.769%, **pq88w 5.507%**
(`docs/cisa-prescreen.md:67-71`). The chunk-mean representation is the limit, not the index
query: even an oracle over true group mass is 1.9x over the 4.0% gate at 12.5%. Closed.

### 2.5 WHT (row 14) — the calibration lesson, not a byte lever

WHT improves every reconstruction metric (engine probe 4.23% vs 5.26% mean, p99 14.50 vs
18.57, 24/24 heads; `docs/kv-wht.md:53-55`) and loses 3 QA points (6/10 vs 9/10,
`docs/kv-wht.md:95-101`). The mechanism is measured: it flattens the top1-top2 margin by
3.2% of the reference (`docs/kv-wht.md:320-328`). It is 0 B/key. Closed as a byte lever;
closed as a default.

This is the single most important constraint on everything above: **a representation that
reconstructs KV better on every metric can still lose answers.** Any candidate that changes
the *keys' scores* must be QA'd; only a bit-exact change escapes that.

### 2.6 Cross-pass sharing and precision (row 15)

Global-only sharing: PPL 8.3848 -> 8.9100 (+6.27%) at 16,384 tokens and 8.5989 -> 9.1488
(+6.39%) at 28,672, against a <=10% gate; 32K global KV 324 -> 162 MiB; 32K decode
30.44 -> 31.14 tok/s (`docs/cross-pass-kv.md:9-14,96-110`). Raising precision does not
recover the loss: q8K/q4V is 8.9048 (+6.20%), q8/q8 is 8.8860 (+5.98%), all inside a
+/-0.23 stderr band (`docs/kv-precision.md:93-101`). **Closed as a quality fix; and it is
already implemented in the Rust engine, so it cannot be "landed" again.**

### 2.7 k=4 verify (row 6) — exact in principle, broken in practice

The only mechanism that cuts KV bytes *without touching the representation*: one read for
four tokens, 4.66 -> 1.17 GB/token (`docs/plan-50.md:531-539`). It is exact if verification
is exact, so it cannot fail QA. It currently fails exactness: `results/raw/spec-verify/exact4b.log`
reports **97 argmax mismatches**, row cos 0.956-0.987 vs m=1, p50 **299.3 ms/pass**,
1.17 tok/s e2e (down from 206 mismatches in `g1.log:310`). This is an implementation bug in
the four-row path, not a representation limit — but at 299 ms/pass it is 5.8x the 52 ms
gate, so it is not a KV lever this week.

---

## 3. The single most promising still-open mechanism

**pq88w + one tail vector per KV head, at `--sel-frac 0.10` (union ~20.8%), QA-swept.**
It is open because the QA gate has only ever been evaluated at 11.4-13.6% union, while the
measured frontier continues down to 2.580% at 20.84%.

### 3.1 The arithmetic

| quantity | at f=0.055 (QA'd, failed) | at f=0.10 (proposed) | source |
|---|---:|---:|---|
| union | 11.34-13.6% | **20.84%** | `docs/sigma-mix.md:33-34`; `docs/refinekv-port.md:190` |
| read GB/token | 0.581 | **1.067** | 0.0512 GB per union point, measured at 11.34% |
| delta vs 5.12 GB | -4.54 | **-4.05** | [A] |
| error, 128-query CPU mean | 4.412% | **2.580%** | `docs/refinekv-port.md:187,190` |
| p90 / p99 | 8.45 / 17.36 | **5.26 / 10.79** | same |
| bytes/token, whole model | **3.81** (measured 4.07) | **8.35 - 5.12 + 1.067 = 4.30 GB** | [A]; `docs/plan-50.md:224` [M] |
| attention, gather at 90.5 GB/s | 6.4 ms | **11.8 ms** | `docs/kv-sparse-engine.md:35` [M rate] |
| plus selector scan | 2.02 ms | 2.02 ms | `docs/kv-codec-trained.md:112` [M] |
| attention total vs dense 24.5 ms | -16.1 ms | **-10.7 ms** | [P] |

The trade is explicit: **+0.49 GB (2-5 ms) buys 1.8 points of error.** That is the
cheapest quality insurance available anywhere in this repo, and it is the opposite of the
WHT mistake (which bought error with no bytes and lost QA).

### 3.2 Why this and not RotateKV

RotateKV saves more bytes (5.12 -> 2.05) but requires a new kernel, a CPU 2-bit simulation,
and it stacks *on top of* selection rather than replacing it. The union sweep needs **no
code change at all** — `--sel-frac` already exists (`serve-500k.rs:4875-4876`,
`SEL_FRAC_DEFAULT: f32 = 0.055` at `:597`), the fit cache already exists, and the scorer
already exists. It is the only lever in the table that can be decided in one GPU-hour.

### 3.3 The exact first experiment

Stage 0 — confirm the operating point on the *engine*, one visit, no QA (5 min):

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
$env:INKLING_SEL_QDUMP='..\results\raw\sel-fit\qdump-500k-c30.bin'
$env:INKLING_SEL_QDUMP_SKIP='1000,1500,2000,3000,4000,5000'
$env:SEL_DUMP='..\results\raw\sel-fit\mix-q\ans-t4000'
$env:SEL_DIAG='1'
.\target-sel\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c30 --ctx 499995 --no-wht `
  --questions ..\fixtures\qa-gt16k-serve.tsv --bench-sel --sel-frac 0.10 `
  --sel-lambda 1.4 --sel-fit-cache ..\results\raw\sel-fit\mix2\engine-ans --sel-refit
```

Read the printed `union`, `out err`, `margin`, `p_tail`. Gate for stage 0: out err <= 3.5%
and p_tail <= 0.20 at the printed union. If the engine cannot reproduce the analyzer's
2.580% within ~1 point, stop and fix the selector before spending the QA.

Stage 1 — the 3-seed QA (6 runs, ~25 min at 240-277 s/run, `qa3-console.log:1-20`):

```powershell
# scripts/sel-mixture-qa3.ps1, line 115: add the flag to the selector arm only.
$selExtra = @('--sel-gpu', '--sel-fit-cache', $Cache, '--sel-frac', '0.10')
```

Everything else stays byte-identical to the 20/30 run: same `q16d1` checkpoint,
`fixtures/qa-gt16k-serve.tsv`, `fixtures/qa-gt16k.json`, decode 320, budget 32, temp 0.6,
top-p 1.0, seeds `11400714819323198485`, `2611923443488327891`, `13249961062380153450`,
`--no-wht`, same expert plan.

Score each transcript with the existing scorer:

```powershell
python scripts\qa-groundtruth.py --fixture fixtures\qa-gt16k.json --transcript <out>.txt
```

Gate (unchanged, pre-declared): sel **>=27/30** and within 2 of dense -> keep the flag;
**<=25/30** -> off; between -> undecided. Do **not** move this threshold after seeing the
numbers. Report the union and the per-seed failure sets with the score.

What a pass looks like: 27-30/30 with the dense arm at 24/30 and the failures overlapping
(k02 is dense's own failure in all three seeds, `qa3-console.log:22-27`).
What a fail looks like: the same k02/k05/k06/k10 retrieval-rank failures as the 20/30 run
even at 2.58% mean error — which would prove the mean-error instrument still cannot predict
QA, and would retire the whole selector family rather than one operating point.

### 3.4 Do this at the same time (zero risk, additive)

Land the **72 B KV cell** (`docs/attn-bytes-audit.md:367-379`). The 80 B cell is four
`[f16 scale in the low half of a u32][16 B nibbles]` = 20 u32, and **8 B of every 20 are
never read** (`attn_scores.comp:53`, `attn_vsum.comp:77`). Packing the four f16 scales
separately gives 72 B/key:

```
8 B x 8 KV x (500,114 x 8 visits + 1,024 x 40) x 2 tensors = 0.517 GB/token
0.517 GB at 237 GB/s = 2.18 ms   [A]
```

Gate: `max_abs = 0` (not cos 1.0) on a real 500K visit, because the f16 bits and nibbles are
unchanged. This is the only *arithmetic-neutral* KV saving left, it needs no QA run in
principle, and it is additive with any selector. Blast radius is wide (`q4_append`,
`q4_build`, `attn_scores`, `attn_vsum`, `attn_fused4`, `attn_prefill2_q4d1`, `window_copy`),
so it is a careful change, not a quick one.

---

## 4. Closed — do not re-run

| mechanism | why closed | where |
|---|---|---|
| Attention Matching (per-key beta, C_v refit) | 3-8x worse than pq88w; 25.03% at 5% union vs 4.41% for pq88w at 11.34% | `docs/attn-matching.md:1-45`; `results/raw/attn-match/frontier-128q.csv:20-22` |
| Plain 2-bit KV | 23.6% end-to-end | `docs/lit-kv-2026.md:148` |
| Plain 3-bit KV | 12.2% end-to-end | `docs/lit-kv-2026.md:149` |
| WHT rotation (plain) | 6/10 vs 9/10 despite -33% storage error | `docs/kv-wht.md:95-101` |
| CISA chunk index | 12.37% at 12.5%; oracle chunk 7.69% | `docs/cisa-prescreen.md:67,70` |
| Squeezed centroids | 10.75% at 12.5%, loses to pq88w | `docs/cisa-prescreen.md:68-69` |
| RazorAttention head split (layer 5, 128K) | 21/24 heads are retrieval; max 3 local heads | `docs/razor-prescreen.md:71-76` |
| Dense 12 B/key codec | 99.88%, attention collapses (entropy 7.10 -> 1.16) | `docs/kv-codec-trained.md:91,104-107` |
| Model-weight SVD basis | flat spectrum; r32 45.7% at 16 B with +78.6% margin loss | `docs/kv-codec-trained.md:215-219` |
| Per-layer KV precision as a quality fix | q8/q8 recovers 4.6% of the sharing loss for +43% bytes | `docs/kv-precision.md:93-101` |
| Cross-pass KV sharing as a byte lever | already implemented; no read-traffic change | `prefill-chain.rs:2493`; `docs/kv-sota.md:40-46` |
| Loop weight reuse / wavefront | illegal schedule, proven | `docs/loop-reuse.md:158-185` |
| 32K head candidate list | no cheap bound; every norm includes all 201,024 rows | `docs/head-candidates.md:1-14` |
| SWA window-copy removal | 0.111 GB = 0.7 ms, ranked below the above | `docs/attn-bytes-audit.md:381-396` |

The selector itself is **not** on this list. It is closed at `--sel-frac 0.055` by a rule
whose own text licenses a retry at <=30% union.

---

## 5. Honest gaps

1. **There is no scored 500K QA result anywhere.** The only 500K QA run
   (`results/raw/qa-500k/qa-500k-dense-s11400714819323198485.out`) emits degenerate text
   ("War War and Peace War and Peace by Leo BOOK SIX: 1812 ...") and contains **no score
   line**; the 500K greedy transcripts are equally degenerate in both arms of the
   `sel-gpu` A/B (`results/raw/sel-gpu/dense-1.txt:11`, `sel-gpu-2.txt:11`). Every QA claim
   in this repo is a 16K claim. The 20-question 500K product gate exists as a script
   (`scripts/qa-500k-ab.ps1`) and has never produced a number.
2. **The 2-bit/3-bit figures have no raw artifact path.** They are quoted in
   `docs/lit-kv-2026.md:148-149` and `docs/autonomous-log.md:4313-4315` only.
3. **Only layer 5 of the 8 global layers has ever been profiled** (AM, CISA, Razor,
   Squeezed, the selector frontier all use `results/raw/sparse-128k-final/dump`, `il=5`).
   Per-layer variation is unmeasured, and the WHT result is a single-layer result.
4. **The "2.4 GB at 5% union" arithmetic in `plan-50.md:72` and
   `attn-bytes-audit.md:400` is wrong by 9.4x** and should be corrected before it is used
   to rank anything.
5. **The engine's selector error and the analyzer's are not the same quantity** (3 single
   queries vs a 128-query mean). Nobody has run the engine's `--bench-sel` across a query
   set wide enough to compare them.

---

## 6. One-line answer

The 4.66 GB term is already cut to 0.581 GB by pq88w + the tail vector; the blocker is QA
at one operating point. The still-open move is to spend 0.49 GB to take the same selector
to 20.8% union (2.580% measured error) and re-run the pre-declared 3-seed QA — and to land
the bit-exact 72 B cell for a free 0.517 GB regardless of how that sweep lands.
