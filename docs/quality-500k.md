# 500K quality: srv31 is a chunk-0 checkpoint, and what that does to the gate

Written 2026-12-03 by agent D, CPU only, while the card ran the 128K prefill
(which finished at 12:15; no Vulkan binary was run by this agent). Every number
is labelled **[M]** measured, **[P]** projected from a measurement, or **[A]**
algebraic / static (code read). Raw artifacts are in `results/raw/quality-500k/`;
scripts are `scripts/quality_*.py`. All checkpoint reads are read-only.

This supersedes the 2026-11-29 needle-harness note previously at this path; that
text is preserved verbatim at
`results/raw/quality-500k/legacy-quality-500k-2026-11-29.md`.

## Verdict

1. **`srv31` is not a 500K checkpoint.** It is the chunk-0 image of the fresh v2
   prefill: keys 0..16,383 are real, keys 16,384..499,994 are all-zero K and V.
   `valid_prefix = 16,384` of `n_keys = 499,995`, zero fraction **96.72%**
   [M, `kv_diff.json`]. The QA harness loaded it at `ctx 499,995`
   (`checkpoint srv31: source stride 499995, target stride 500390, n_keys
   499995` [M, the QA `.err` load line) and attended over 483,611 zero keys.
   **All ten of the 10Q answers and 19 of the 20 20Q answers lie outside the
   16,384 tokens that are actually present** [M, `fixture_positions.json`]. The
   0/10 and 1/20 are void as quality evidence: they measure the file, not the
   model.
2. **The 128K 8/10 now in the review brief is the same artifact.** Its
   transcript says `tag srv128, document 131072 tokens`
   (`results/raw/qa-500k/srv128-16k.md`), and `srv128` has **16,384 valid keys
   of 131,072** (114,688 zeros) [M, `quality_ckpt_guard.py`]. Same ten
   questions and same first-16K content as the 10/10 arm, only 114,688 zero
   keys added: **10/10 -> 8/10 with name corruption -> 0/10** is a padding
   dose-response, not a context curve [M]. The complete v2 128K checkpoint
   (`c7`, 12:15) was overwritten at 12:37 by the old-kernel 128K run before it
   was ever scored.
3. **The complete fresh v2 500K checkpoint already exists and has never been
   scored.** The same run wrote `kv48-c30-*` at 11:32 (499,995 valid keys); the
   complete 128K checkpoint on disk now is `kv48-c7-*` from the 12:37
   old-kernel run (131,072 valid keys). `srv31`, `srv128` and `srv128o` are all
   chunk-0 images of those runs [M].
4. **The v2 prefill's KV is not different from the old prefill's in any way that
   would hurt retrieval.** Slot 0 (SWA ring) and slot 5 (first global visit) are
   **byte-identical over all 499,995 keys** between the four-day-old `srv30` and
   the fresh `c30` [M]. The chunked append is byte-exact: `c15`/`c23` equal
   `c30` over 262,144/393,216 keys, K and V [M]. The deep global slots do
   diverge (s11 cos 0.9964, s17 0.9918, s23 0.9599) but the **same divergence
   exists at 16K** (s11 0.9975, s17 0.9935, s23 0.9921), where the 16K gate is
   green (10/10 two-pass in the review brief; 9/10 is plan-50's reference) and
   the v2 arm is the numerically better of the two arms on the 48-visit check
   (1.133e-2 vs 1.236 max_abs) [M].
5. **q4 KV error does not grow with N.** Applying the measured q4 score error
   (std 0.2723) to the real 500K layer-23 Q/K/V gives **5.34% output error per
   visit** first-order, 7.43% with a Monte-Carlo draw, against **5.26% measured
   at 16K** [M first-order / P noise model]. The number of top-1 flips grows
   with N, but each flip is cheap because the 500K softmax is flat.
6. **The only clean 500K datum remains `srv30` 4/20**, and its pattern is
   category-driven, not distance-driven: passes at token 3,564, 200,300,
   213,343 and 499,806; failures at 22,655 and 213,662 too [M]. The 500K
   softmax at layer 23 carries top-1 p = 3.5% and top-10 mass = 10.4% versus
   15.1%/29.9% at 16K [M], i.e. ~4x less weight per evidence token. That is a
   graded range effect consistent with 4/20; it is not a mechanism that turns
   9/10 into 0/10.

## 1. What the slot files are

`kv48-<tag>-sNN.bin` is `INKP48` + a 2-plane q4 cache. `save_parts`
(`prefill-chain.rs:3763-3781`) writes the **whole** `kcache`, not
`compact_kv`, so every checkpoint is `max_keys` rows regardless of how many
chunks have run. The valid prefix is recovered from the K plane (a q4 row is
all-zero iff its scale halfword is zero) by bisection [M]:

| tag | file written | n_keys | valid prefix | zero frac | what it is |
|---|---|---:|---:|---:|---|
| `srv30` | 11-29 06:46 | 500,507 | 500,507 | 0 | complete old prefill |
| `srv31` | 12-03 09:36 | 499,995 | **16,384** | **0.9672** | chunk 0 of the fresh run |
| `c7` (500K) | 12-03 09:48 | 499,995 | 131,072 | 0.7379 | chunk 8 — **overwritten 12:15** |
| `c15` | 12-03 10:12 | 499,995 | 262,144 | 0.4757 | chunk 16 |
| `c23` | 12-03 10:48 | 499,995 | 393,216 | 0.2136 | chunk 24 |
| `c30` | 12-03 11:32 | 499,995 | 499,995 | 0 | **complete fresh v2 500K** |
| `srv128` | 12-03 12:02 | 131,072 | **16,384** | 0.8750 | v2 128K chunk 0 |
| `c7` (v2 128K) | 12-03 12:15 | 131,072 | 131,072 | 0 | complete v2 128K — **overwritten 12:37** |
| `srv128o` | 12-03 12:23 | 131,072 | **16,384** | 0.8750 | old-kernel 128K chunk 0 |
| `c7` (old 128K) | 12-03 12:37 | 131,072 | 131,072 | 0 | **complete 128K on disk now** (same name) |
| `q16d1` | 11-29 22:22 | 32,768 | 16,384 | 0.5000 | the 16K reference arm |
| `c0oldb`/`c0v2b` | 11-30 02:14 | 32,768 | 16,384 | 0.5000 | 16K old/v2 kernel A/B |

Three facts follow directly [M]:

- `srv31`'s first 16,384 K rows are **byte-identical** to the 500K `c7`'s first
  16,384 (`byte_ident_frac = 1.0`, checked at 12:10 before the 128K run
  overwrote `c7`), i.e. `srv31` is exactly the chunk-0 image of the same run,
  not a failed or partial prefill.
- `c15` and `c23` are **byte-identical** to `c30` over their valid prefixes, K
  and V (`same_run_prefix.json`). The chunked append is exact; there is no
  chunk-boundary corruption in the global caches.
- The 500K `c7` was **overwritten by the v2 128K run** at 12:15, and the v2
  128K `c7` was **overwritten by the old-kernel 128K run** at 12:37: two
  collisions in 22 minutes, because chunk checkpoints are named `c{N}` with no
  run namespace (`prefill-chain.rs:5024`). The 500K lineage survives as `c15`,
  `c23`, `c30`; the 128K lineage on disk is the old-kernel `c7`.

## 2. `srv31`: proof, mechanism, and the attention cost

**Why it happened [M/A].** The chunk-0 save uses `--ckpt-tag`
(`prefill-chain.rs:4856`) and the per-chunk loop hardcodes `c{c}`
(`:5024`), so a run launched with `--ckpt-tag srv31` writes
`kv48-srv31-*` at chunk 0 and `kv48-c7/15/23/30-*` afterwards. The file is
full-size (the whole cache is written), the `INKP48` header has no valid-key
field, and the loader derives the stride from the file size
(`serve-500k.rs:609-611`). A chunk-0 file is therefore indistinguishable from a
complete one. The 09:36 creation time matches chunk 0; the 11:32 log line
`checkpoint c30: 2619.03 MB` is the completed run [M].

**What the model saw [M].** 16,384 real keys out of 499,995 = **3.28% of the
document**; the remaining 96.72% are zeros. In the 10Q subset every answer is at
token 22,655..499,806, i.e. outside the loaded prefix; in the 20Q only `r03`
(3,564) is inside. The transcript is exactly a model reading a 16K excerpt:
"it doesn't match the scene in this excerpt", "I don't have any text provided
for that passage", "in this passage there isn't any black dress and weepers"
[M, `qa-500k-dense-srv31-*.out`]. The single 20Q pass is consistent with `r03`
(answer at 3,564, the only one inside the prefix), but its per-question record
was overwritten by the 10Q rerun (the output name has no question count), so the
identity is inferred, not measured [M overwrite / P identity].

**The attention is also corrupted, not merely truncated [P].** On the real
layer-5 dump (96 queries, 16,384 keys, real bias), adding 482,587 far zero keys
and turning the last 1,024 into score-only rows (the srv31 composition) gives:

| arm | top-1 p | top-10 mass | output scale | rel err vs 16K | p95 | cos min |
|---|---:|---:|---:|---:|---:|---:|
| 16K real, tau16 | 0.1515 | 0.2992 | 1.000 | - | - | - |
| + 482,587 far zeros | 0.1451 | 0.2759 | 0.704 | 29.6% | 98.9% | 0.319 |
| **srv31: + 482,587 far + 1,024 near zeros** | 0.1451 | 0.2759 | **0.496** | **51.6%** | 99.9% | **-0.091** |

The far-zero arm is a mean over rows: rows whose real-key denominator is already
large are unaffected, so the mean top-1 barely moves, while the mean output
scale loses 30% and the per-row direction error reaches 29.6% mean / 98.9% p95.
Adding the near-window zeros on top halves the output and takes the worst-row
cosine negative. This is a secondary effect: the primary fact is that the
document is absent. Either way, no conclusion about v2, q4 or the model can be
drawn from a run on this file.

**The dose-response is measured, and it is the review brief's "context curve"
[M].** Two of these caches hold the same ten questions and the same first-16K
content; the 500K row holds the same 16K of content but the 10Q set, whose
answers are all outside it:

| cache | real keys | zero keys | questions | result |
|---|---:|---:|---|---|
| `q16d1` (16K prefill) | 16,384 | 0 | k01-k10 | **10/10** (review brief; plan reference 9/10) |
| `srv128` (v2 128K chunk 0) | 16,384 | 114,688 | k01-k10 | **8/10**, name corruption [M, review brief 98746ab] |
| `srv31` (v2 500K chunk 0) | 16,384 | 483,611 | 10Q n01..s01 | **0/10**, all answers outside |

The middle row is the clean single-variable A/B: identical content and questions
to the 10/10 row, only 114,688 zero keys added. The model loses two points and
corrupts names — "Anna Anna Mikhaylov Drubetskaya", "BolkonBolskya", "HipHip hip
HiphipHipHyp hiphip" [M, `srv128-16k.md`]. That is the same signature as the
srv30 looping and the srv31 "not in this excerpt", one step further. The 500K
row changes the question set (all ten answers are outside the prefix), so it adds
content absence to the padding; it is not a third point on the same curve.

## 3. Fresh v2 vs old prefill, on the same keys

`srv30` (old, 2026-11-29) vs `c30` (fresh v2, 2026-12-03), dequantised q4,
every 251st key, all 8 heads [M, `kv_diff.json`]. `srv30`'s file carries 500,507
rows (its allocation stride; the loader resizes to its own target), so the
comparison is over the 499,995 document rows:

| slot | what | K byte-ident | K cos mean | K rel mean | V cos |
|---|---|---:|---:|---:|---:|
| s00 | SWA ring (1,088 keys) | **1.0000** | 1.0000 | 0.00% | 1.0000 |
| s05 | global, pass 0 layer 5 | **1.0000** | 1.0000 | 0.00% | 1.0000 |
| s11 | global, shared 11 | 0.0001 | 0.9964 | 7.46% | - |
| s17 | global, shared 17 | 0.0000 | 0.9918 | 12.51% | - |
| s23 | global, last visit | 0.0000 | 0.9599 | 28.08% | - |

The s23 difference is **not** a shift or a reorder [M, `slot23_probe.json`]:

- lag sweep on dequantised K, head 0: lag 0 cos **0.9616**, lag +1 0.5868,
  lag +512 0.2723, lag ±16,384 0.218/-0.376. No off-zero peak.
- norm-profile correlation (a per-token scalar that is stable across layers):
  0.795 at lag 0, 0.03-0.06 at lag ±1/±2/±512/±1024. The order is correct.
- per-key cos is uniform (mean 0.96, 0.63% of rows below 0.9, none below 0.5).
- norms: srv30 s23 median 22.488 with 55.1% at the clip cap; c30 s23 median
  22.633 with 76.7% at the cap. Same scale, more clipping in the fresh arm.

**The same divergence is present at 16K, where the 16K gate is green [M].**
`c0oldb` vs `c0v2b` (identical prompt, old vs v2 kernel, 16,384 keys):

| slot | K cos | K rel | V cos | V rel |
|---|---:|---:|---:|---:|
| s05 | 1.0000 (byte) | 0.00% | 1.0000 | 0.00% |
| s11 | 0.9975 | 6.52% | 0.9961 | 8.02% |
| s17 | 0.9935 | 11.11% | 0.9901 | 13.43% |
| s23 | 0.9921 | 11.77% | 0.9997 | 1.41% |

So the divergence is consistent with the propagation of the v2 kernel's ~1e-6
attention reassociation through layers 6-23, not a long-context bug: the 16K A/B
flips only `INKLING_ATTN_V2` and reproduces the same depth profile. It is larger
at 500K (28% vs 12% at s23), which is the one reason to keep the c30 QA and the
stage-write diff as closing tests, but 16K QA is green with the same mechanism.
The SWA ring/chunk boundary is clean: s00 is byte-identical in both arms and the
ring check passed in both 16K arms (`2.050e-5`, cos 1.0).

## 4. q4 KV at 500K: measured, and flat in N

Real 500K attention geometry, engine Q (`qdump-500k-c30` slot 7 = layer 23,
slot 0 = layer 5; 64 queries spread over the dump) against the real `c30` K
plane, far 498,971 keys, tau 1.4111 [M, `attn_geometry.txt`]:

| layer | top-1 gap med | gap p10 | top-1 p | top-10 mass | rows with gap < q4 err (0.2723) | top-1 in first 16K | in last 16K |
|---|---:|---:|---:|---:|---:|---:|---:|
| 23 | 0.410 | 0.069 | 0.0349 | 0.104 | **41.7%** | 29.8% | 5.0% |
| 5 | 0.329 | 0.051 | 0.0446 | 0.130 | 45.9% | 7.0% | 1.6% |

Top-1 flips are therefore frequent, but they are cheap: the top-1 carries 3.5%
and the top-10 10.4%. Injecting the measured q4 score noise into the **real**
500K layer-23 scores gives [M first-order, P noise model; 32 queries,
`q4_noise_500k.txt`]:

```
attention output norm 3.1398, mean V norm 1.4179, ratio 2.2144; sum p^2 7.72e-03
rel err first-order mean 5.34% p95 12.62%
rel err MC           mean 7.43% p95 15.23%  cos 0.9981
```

against the 16K measurement of 5.26% mean / 12.36% p95 [M, `qk-cap/kv_error.txt`].
The error is the same size at 500K as at 16K. It is a real perturbation — it is
the largest single numerical term in the decode math — but it does not grow
with N in output terms, so it cannot be the term that separates 9/10 from 0/10.
The participation ratio is ~130 keys (`1/sum p^2`), consistent with top-10 mass
10.4%.

## 5. The one clean 500K datum: `srv30` 4/20

`srv30` is complete, and its s00/s05 are byte-identical to the fresh `c30`, so
it is a valid 500K document cache. Its result, with the fixture's recorded
answer positions [M, `fixture_positions.txt`]:

| id | category | answer token | srv30 | srv31 (invalid cache) |
|---|---|---:|---|---|
| n01 | named-action | 213,343 | **PASS** | FAIL |
| n02 | named-action | 499,806 | **PASS** | FAIL |
| n03 | named-action | 200,300 | **PASS** | FAIL |
| n04 | named-action | 344,822 | FAIL | - |
| n05 | named-action | 405,861 | FAIL | - |
| p01 | place | 213,662 | FAIL | FAIL |
| p02 | place | 22,655 | FAIL | FAIL |
| p03 | place | 287,414 | FAIL | FAIL |
| p04 | place | 58,130 | FAIL | - |
| p05 | place | 236,497 | FAIL | - |
| num01 | numeric | 22,724 | FAIL | FAIL |
| num02 | numeric | 308,129 | FAIL | FAIL (PASS in srv30's 10Q) |
| num03 | numeric | 223,676 | FAIL | - |
| num04 | numeric | 232,183 | FAIL | - |
| r01 | relationship | 28,042 | FAIL | FAIL |
| r02 | relationship | 25,710 | FAIL | - |
| r03 | relationship | 3,564 | **PASS** | - |
| s01 | summary | 191,134 | FAIL | FAIL |
| s02 | summary | 213,279 | FAIL | - |
| s03 | summary | 384,789 | FAIL | - |

Three observations [M]:

- **Not distance.** At ~200-213K two named-action questions pass and a place and
  a summary question fail; at 22K a place and a numeric question fail; the
  near-window fact at 499,806 passes. Long-range retrieval demonstrably works at
  287K back (n01) and fails at 22K back (p02).
- **Category.** All 4 passes are named-action or a relationship fact that a
  model trained on the novel can plausibly know; all low-salience place and
  numeric specifics fail. The 95% interval on 4/20 is roughly 2-8/20, so this
  is a pattern, not a per-category rate; E7 (no-document control) is what would
  separate retrieval from memory.
- **Regime noise is ±1-2 points.** `num02` passes in the 10Q run at 09:21 and
  fails in the 20Q run at 11:58 on the same checkpoint and seed [M]. Any
  10Q-vs-20Q or run-vs-run difference below 2 is not a result.

The 16K gate is not a 500K-range control: every `qa-gt16k` answer is at token
2,971..15,393 with the query at 16,384, i.e. **≤13.4K back** [M,
`fixtures/qa-gt16k.json`]. It exercises global attention, but only at the
distance a 16K context can offer.

## 6. Attribution, ranked

| rank | cause | verdict | evidence | label |
|---:|---|---|---|---|
| 1 | the checkpoint is a chunk-0 image | **sufficient, closed** | valid prefix 16,384/499,995; byte-identical to the same run's c7 prefix; 96.72% zeros; all ten 10Q answers outside; attention output scale 0.50 and rel 51.6%; the measured 10/10 -> 8/10 -> 0/10 padding dose-response | M (coverage), P (attention cost) |
| 2 | fixture / serving regime | **sets the noise floor (±1-2), not the level** | num02 flips between runs; exact-keyword scoring; all answers inside the document; the 16K gate's distances are ≤13.4K | M/A |
| 3 | effective range at 500K | **live, best remaining mechanism for 4/20** | 500K top-1 p 3.5% and top-10 10.4% vs 15.1%/29.9% at 16K; 8 global layers vs 40 SWA-1024; but passes at 200-213K and 499.8K show no hard cliff | M geometry, P causal |
| 4 | q4 KV error growth | **not the cliff** | 5.34% per visit at 500K vs 5.26% at 16K; flat softmax makes flips cheap; the 16K gate is green with the same q4 KV | M first-order, P noise model |
| 5 | a v2 prefill defect at long context | **no evidence; residual risk only at s23** | s00/s05 byte-identical; chunk append byte-exact to 393,216 keys; the s11/17/23 divergence also exists at 16K where QA is green | M (KV), open (end-to-end 500K) |

The "context curve" in the review brief (16K 10/10, 128K 8/10, 500K 0/10) is
therefore the rank-1 padding dose-response on a constant 16K of content, not
evidence for rank 3. The range question survives only for the *complete*
`srv30` cache, where retrieval does work at 287K back (n01) and fails at 22K
(p02).

Two claims are **not** made: that 4/20 is the model's 500K ceiling (no c30 or
128K datum), and that the four `srv30` passes are retrieval rather than
parametric memory (no no-document control has been run; the srv31 transcript's
"I don't have any text provided for that passage" argues against pure memory,
but it saw a different, 16K excerpt).

## 7. Discriminating experiments, with gates fixed in advance

Bytes are the checkpoint/shared-memory cost and the card time. All QA uses the
fixed seed `11400714819323198485`, `--decode 320`, the same scorer.

| # | experiment | bytes / cost | expected | gate and decision rule |
|---|---|---|---|---|
| **E1** | **score `c30`** (complete fresh v2 500K), 20Q then 10Q | 0 prefill; 2.62 GB ckpt read; 506 s card [M, srv31 run] | the clean v2 datum | **≥18/20**: fresh v2 500K is good; srv31 was the file; the 4/20 is the old checkpoint or range. **9-17**: real but below product gate; per-question diff vs srv30 decides. **≤4**: no gain from the current prefill; (b)/(c) stay open. Pre-registered; run before any re-prefill. |
| **E2** | **score `c7` at 128K** (the complete 128K on disk now; it is the old-kernel arm since 12:37 - the v2 128K was overwritten) with the 16K fixture `k01-k10` | 0 prefill; 730 MB ckpt; ~500 s card | answers now 115.7-128.1K back; the 16K gate was 9-10/10 at ≤13.4K; the quoted 8/10 is `srv128` (chunk 0), not this | **≥9/10**: global retrieval works to 128K; the 500K loss is scale. **7-8**: marginal knee. **≤6**: knee below 128K; then place probes at 32K/64K. Guard must pass first. |
| **E3** | 256K prefill + the same `k01-k10` + the six 20Q questions with answers <256K | prefill ~39 min [M, 16 chunks 09:33-10:12]; ckpt ~1.4 GB; QA ~500 s | a point on the range curve | **≥8/10** at 256K: range ≥256K, 500K loss is the last octave. **≤6**: knee in 128-256K. |
| **E4** | **higher-precision K at 128K**: f16 K (256 B/key) or q8 K (144 B/key) | +0.74 GB (f16) / +0.27 GB (q8) device; 1 day kernel; QA 500 s | q4 per-visit error 5.3% → <1% | **not buildable today**: `serve-500k` reads only q4_0 80 B K rows; K9 (`--fast1`) exists but its append path is unimplemented, so answer tokens are invisible to it (plan-50 wake-4 addendum). Needs either K9 append or an f16 K row reader in `attn_scores`/`attn_window`/`attn_prefill2`. Gate: 10Q score +≥2, or per-visit rel <1%; **no change → q4 exonerated, (c)/(d) carry it**. |
| **E5** | **v2-off 128K vs v2 128K**: the old-kernel 128K prefill is already done (`c7`, 12:37); re-prefill the v2 128K (13.5 min) under a namespaced tag, then QA both and diff s23 | 13.5 min prefill + 730 MB; two QA runs ~1000 s | if v2's reassociation matters, s23 changes and QA moves | **QA delta ≥2 or s23 cos <0.95**: v2 implicated; then the 500K v2-off (152 min [M]) is justified. **No delta**: (b) closed at 500K too; do not spend the 152 min. The old-128K QA also serves as E2. |
| **E6** | **stage-write diff at 16K vs llama.cpp** (patch exists, `results/raw/qk-cap/qk-dump.patch`) | 11 MB dumps; one 16K chunk 52-90 s | the only external check of layer 23 | Apply, run `serve-500k --ckpt-tag q16d1 --ctx 16384 --decode 8` with `INKLING_STAGE_WRITE`. Gate: Q/K/V/R cos ≥0.9999 and sink max_abs ≤1e-3 at **layer 5 and layer 23**; q4 K exact. Layer 5 pass + layer 23 fail → the divergence is upstream (routing/FFN), not the clip. |
| **E7** | **no-document control** for the 4 passes | one QA run, ~5 min | distinguishes retrieval from memory | ask the same 20Q with an empty/tiny document. **≥3/20** → the srv30 passes are parametric memory and the fixture must move to non-canonical text; **0-1/20** → the 4/20 is document-conditioned. |

Order: **E2 first** (zero prefill; it corrects the 8/10 that is currently being
quoted as a 128K result), then **E1** (zero prefill; the product gate), then E6
(one 16K chunk), then E3, then E7, then E5/E4. E2 is the single next experiment
because it is the one result whose current value is known to be wrong.

```
# E1: the complete fresh v2 500K, both fixtures, same seed
pwsh scripts/qa-500k-ab.ps1 -CkptTag c30 -GateCount 20 `
     -QuestionsFile fixtures/qa-500k-serve.tsv `
     -FixtureFile fixtures/qa-groundtruth-500k.json -Arms dense
pwsh scripts/qa-500k-ab.ps1 -CkptTag c30          # the 10Q gate, same seed

# E2: the complete 128K, 16K fixture. qa-500k-ab.ps1 hardcodes --ctx 499995
# (line 73), so this needs a -Ctx parameter (harness only, no engine change).
pwsh scripts/qa-500k-ab.ps1 -CkptTag c7 -Ctx 131072 -GateCount 10 `
     -QuestionsFile fixtures/qa-gt16k-serve.tsv -FixtureFile fixtures/qa-gt16k.json -Arms dense
```

The gate file defaults to the 10Q subset (`fixtures/qa-500k-gate.tsv`); the 20Q
run above is the whole `qa-500k-serve.tsv`. Both are needed: the 10Q is the
number that has been quoted, the 20Q is the wider sample.


## 8. Patch design: make a chunk image impossible to load

No engine source is edited here. The defect is in the checkpoint contract, and
it is worth three small hunks plus the guard that already exists.

**P1 — write the valid-key count into the header.**
`prefill-chain.rs:3763-3781` (`save_parts`): add `valid: usize`, write it as
`u32` at header bytes `28..32` (currently zero), and bump the magic to
`INKP49` or keep `INKP48` with `0 = unknown` for old files. Callers:
`:4865/:4867` (chunk 0) pass `chunk.min(maxk)`; `:5031/:5033` (chunk c) pass
`q0 + mc`; `:4893/:5039` slot saves pass the slot's valid count;
`serve-500k.rs:7417-7431` passes `n_keys`. `load_parts`
(`prefill-chain.rs:3783-3800`) ignores the field, so the resume path is
unaffected.

**P2 — refuse to load an image at a larger ctx.**
`serve-500k.rs:606-639` (`load_ckpt`) and `:562-604` (`load_ckpt_v3`): after
`old_max` is derived (`:611`), read `valid`; if `0 < valid < n_keys`, bail with
`"checkpoint {tag}: chunk image, {valid} of {old_max} keys; refusing ctx
{n_keys}"`. This is the exact check that would have turned the 0/10 into a
startup error.

**P3 — make the operator tag the final state.**
`prefill-chain.rs:5024`: `let tag = if c + 1 == n_chunks { user_tag } else {
format!("c{c}") };` (keep the `c{N}` copies for resume). And prefix every
checkpoint name with the run's `n_keys`, e.g. `kv48-{n_keys}-{tag}-sNN.bin`, so
the 128K run cannot overwrite the 500K `c7` (it did at 12:15 [M]). If renaming
is too invasive, at minimum write the final chunk under the user tag.

**P4 — harness guard, written.**
`scripts/quality_ckpt_guard.py <tag> --ctx N` bisects the valid prefix of
slots 0/5/11/17/23 and exits 2 on a chunk image. It reports `srv31` and
`srv128` as `chunk image (1 x 16384 + 0)` and `c30` as PASS in ~1 s each
[M]. `qa-500k-ab.ps1` should call it between `load` and the first question;
this is a one-line addition for whoever owns the harness.

## 9. Reproduce

```
.\.venv-scraper\Scripts\python.exe scripts/quality_kv_diff.py
.\.venv-scraper\Scripts\python.exe scripts/quality_slot23_probe.py
.\.venv-scraper\Scripts\python.exe scripts/quality_zero_dilution.py
.\.venv-scraper\Scripts\python.exe scripts/quality_fixture_positions.py
.\.venv-scraper\Scripts\python.exe scripts/quality_500k_geometry.py
.\.venv-scraper\Scripts\python.exe scripts/quality_500k_q4noise.py
.\.venv-scraper\Scripts\python.exe scripts\quality_ckpt_guard.py c30 --ctx 499995
.\.venv-scraper\Scripts\python.exe scripts\quality_ckpt_guard.py c7 --ctx 131072
```

Raw outputs: `results/raw/quality-500k/kv_diff.{json,txt}`,
`slot23_probe.json`, `same_run_prefix.json`, `oldv2_16k_slots.json`,
`zero_dilution.{json,txt}`, `fixture_positions.{json,txt}`,
`attn_geometry.{json,txt}`, `q4_noise_500k.{json,txt}`, `ckpt_guard.txt`.
CPU only; no Vulkan binary was run.

## 10-line summary

1. `srv31` is the chunk-0 image: 16,384 real keys of 499,995, 96.72% zero,
   byte-identical to the first 16,384 rows of the same run's `c7` [M].
2. The QA loaded it at `ctx 499,995` (stride from the file size) and attended
   over 483,611 zero keys; all 10 10Q answers and 19/20 20Q answers are outside
   the 16,384 tokens present [M]. The 128K 8/10 in the review brief is the same
   artifact (`srv128`, 16,384 real keys of 131,072); the measured 10/10 -> 8/10
   -> 0/10 is a padding dose-response, not a context curve [M].
3. The complete fresh v2 500K checkpoint is `c30` (11:32, 499,995 keys); the
   complete 128K on disk is the old-kernel `c7` (12:37, 131,072 keys). The v2
   128K `c7` (12:15) was overwritten by the old run before it was scored [M].
4. Fresh v2 vs old `srv30`: s00 and s05 are **byte-identical over all 499,995
   keys**; s11/s17/s23 differ by cos 0.9964/0.9918/0.9599, with no lag peak and
   the correct key order [M].
5. The same deep-slot divergence exists at 16K (0.9975/0.9935/0.9921), where
   the 16K gate is green and the v2 arm is the numerically better of the two
   arms, so it is layer-6+ numerical propagation, not a long-context prefill
   bug [M].
6. The chunked append is byte-exact: `c15`/`c23` equal `c30` over
   262,144/393,216 keys, K and V [M].
7. At the real 500K geometry q4 score noise produces 5.34% per-visit output
   error (7.43% MC) vs 5.26% at 16K: q4 does not grow with N and is not the
   cliff [M/P].
8. The 500K layer-23 softmax is flat — top-1 3.5%, top-10 10.4%, ~130 effective
   keys, 42% of rows with a top-1 gap below one q4 error — so the evidence mass
   per token is ~4x lower than at 16K [M]; that is the best remaining mechanism
   for the clean `srv30` 4/20, and it is graded, not a cliff [P].
9. `srv30`'s 4/20 is category-driven, not distance-driven (passes at 3.5K, 200K,
   213K, 499.8K; failures at 22K), with a measured ±1-2 point run-to-run swing
   (num02) [M]; the 16K gate only ever tests distances ≤13.4K [M].
10. **Next experiment: score the complete 128K `c7` at `ctx 131,072` with the
    `k01-k10` fixture (guard passes; 730 MB read, ~500 s card) — the 8/10 now
    quoted is the 16K-of-131K chunk image. Then score `c30` at 499,995 with the
    same 20Q fixture and seed. Both are pre-registered in §7; do not re-prefill
    500K before those two numbers exist.**
