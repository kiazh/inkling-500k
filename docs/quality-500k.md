# 500K quality: the v2 prefill changes a trajectory the model amplifies

Written 2026-12-03 by agent D, CPU only, while the card ran the K9 debug. No
Vulkan binary was run. Every number is labelled **[M]** measured, **[P]**
projected from a measurement, or **[A]** algebraic / static (code read). Raw
artifacts are in `results/raw/quality-500k/`; scripts are `scripts/quality_*.py`;
all checkpoint reads are read-only.

This revision supersedes the 2026-11-29 needle-harness note at this path (kept at
`results/raw/quality-500k/legacy-quality-500k-2026-11-29.md`) and replaces the
top of the previous revision with the 16K kernel A/B. The earlier `srv31`
chunk-0 finding and the q4-at-500K measurement still stand; they are summarised
in §8.

> **Audit correction, 2026-12-03 evening [M].** The QA harness was audited
> against the raw transcripts. The short version, full table in
> `docs/qa-500k-audit.md`:
> - **No truncation** in `c30`/`srv30`: `max_keys` is `ctx + longest question
>   + decode + 32` = 500,386/500,390; 0/70 `end_pos` exceed it; the checkpoints
>   hold 499,995 valid keys. The context is the whole document.
> - **All 30 answers are present verbatim** in `prompt-500k.txt`; no loss is
>   an absent answer.
> - The machine counts are **6/10 (`c30`), 6/10 (`srv30`), 4/20**; a
>   quote-verified adjudication gives **6/10, 5/10, 4/20**. The 20Q exists only
>   for `srv30`; there is no `c30` 20Q run, so "identical on the 20Q" is
>   unmeasured. The 6/6 k-set tie
>   is three scoring errors cancelling (`k02` false fail and `k08` false pass
>   in `c30`; `k03` false pass in `srv30`), not an answer-level tie. The 20Q
>   keeps its count by swapping `n01` (false pass: it asserts Nesvitski) for
>   `r01` (false fail: "VerVera was the elder").
> - **The 16K 10/10 is not reproducible on current binaries.** Same `q16d3`
>   checkpoint, same seed: 10/10 on the 13:17 K9 binary, 6/10 on
>   v2fix/main/K9-16:52, 8/10 with `--effort high`; q16d5 is 7/6/7 across
>   seeds. The transcripts do not record the binary hash, so the 16K→500K
>   comparison is not same-binary and the 500K k-set (all needles in the first
>   3.2% of the context) is a primacy-zone test, not a 500K-wide test.
> - "q4 does not grow with N" is **[P]**: the 5.34% is the 16K-measured
>   σ=0.2723 projected onto the real 500K geometry, not a measured 500K
>   q4-vs-f32 error. The flat softmax itself is **[M]** (top-1 p 3.5%,
>   top-10 mass 10.4%, 42% top-1 flips).
>
> The §1 5/10-vs-10/10 A/B below is a historical-binary measurement. The
> current 16K reference is 6-8/10 on current binaries, so the 500K 6/10 is not below
> it. The product decision (old prefill) is unchanged, but its 16K margin is
> 4 points, not 5, and the absolute gate is not currently met by either arm.

## Verdict

1. **The v2 prefill is a reproducible 16K QA regression: 5/10 vs 10/10.** Same
   tree (the runs are 8 minutes apart, before the default flip), same prompt,
   same seed, same fixture; only `INKLING_ATTN_V2` differs (`q16d2` = v2,
   `q16d3` = old) [M, `qa-q4-16k.md` vs `qa-q4-old-16k.md`, re-scored with
   `scripts/qa-groundtruth.py --fixture fixtures/qa-gt16k.json`].
   The failures are k02, k05, k06, k07, k10; k05 and k06 are content errors
   (no 40,000; "ten" instead of "twenty"), the others are keyword misses inside
   degenerate stutter that both arms show [M].
2. **The old path is deterministic and stable.** `q16d1` (old, 2026-11-29) and
   `q16d3` (old, 2026-12-03, `INKLING_ATTN_V2=0`) are **byte-identical in all 44
   slots**, K, V and all four f32 history buffers [M, `kernel_ab_16k.json`].
   The 10/10 is not luck; it is a reproducible checkpoint.
3. **The v2 is not wrong per op.** The 475K one-layer check is 1.7e-6 max_abs
   against f64 [M, `docs/prefill-attn.md` §10.3]; at 16K slot 5 (the first global
   visit) the K/V are **byte-identical** [M]. What differs is the *trajectory*.
4. **The divergence starts at the first global visit and grows with depth.**
   Slots 0-5 are byte-identical; slot 6's conv histories already differ by
   7.0%/6.9% (hk/hv) and 15.0%/11.6% (hp/hf); K rel grows 0.001% (s6) -> 5.6%
   (s10) -> 6.95% (s11) -> 11.98% (s17) -> 13.02% (s23) [M]. The step at s6, with
   s5 exact, is the signature of a discrete top-8 router flip in the FFN that
   follows the first global attention [P, inferred from the step shape; router
   ids are not stored].
5. **Same-query replay, real 16K Q:** the attention output is identical at layer
   5, 3.1-3.7% rel at layer 11, 5.0-5.7% at 17, and **10.2% at 23** (p95 25.3%,
   cos 0.992, min 0.861) [M, `attn_replay_16k.txt`]. That is the same order as
   the q4 KV error (5.26%) that the 10/10 gate tolerates, and the same-query
   score delta (std 0.23-0.44, max 5.2) is the same order as q4's score error
   (0.27).
6. **At 500K the same replay is larger:** layer 17 6.7% rel (cos 0.9964), layer
   23 **25.0% rel** (p95 53.8%, cos 0.965, min 0.583) [M,
   `attn_replay_500k.txt`]. The v2's deep KV differs more at 500K than at 16K.
7. **The 500K "c30 6/10 vs srv30 4/20" is not a controlled comparison.** c30's
   6/10 is the *16K fixture* (k01-k10) on a 500K document; srv30's 4/20 is the
   *500K fixture* (n01-s03). The controlled 500K cell, old srv30 on k01-k10, has
   never been run [M for both scores, A for the mismatch].
8. **Fix: make the v2 arithmetic bit-identical to the old kernel and keep the v2
   schedule.** `DEQ=0` restores v1's exact dequant dot (measured 5.07e-7 at
   16K / 4.17e-7 at 475K, "exact" in the screen) and a new `BIAS_SERIAL=1`
   restores v1's lane-0 bias reduction. The patch compiles
   (`attn_prefill2_q4d0s.spv`, 28,912 B) and applies cleanly
   (`v2-bitexact.patch`). Expected cost: q4d0 measured 533.0 ms at 16K and
   47,209.7 ms at 475K vs 506.1/45,051.6 for q4d1 and 706.4/59,269.1 for old, so
   **1.26-1.33x over old with the old numbers** [M for q4d0's speed/cos, P that
   the serial bias costs only a few percent].

## 1. The 16K A/B, per question

`q16d2` (v2) vs `q16d3` (old), `fixtures/qa-gt16k.json`, fixed seed, decode 320,
scored by `scripts/qa-groundtruth.py` [M]:

| id | category | q16d2 (v2) | q16d3 (old) | c30 (v2, 500K doc) | c7 (old, 128K doc) |
|---|---|---|---|---|---|
| k01 | named-action | PASS | PASS | **FAIL** | PASS |
| k02 | named-action | **FAIL** (hippolyte) | PASS | **FAIL** | PASS |
| k03 | place | PASS | PASS | PASS | PASS |
| k04 | place | PASS | PASS | PASS | PASS |
| k05 | numeric | **FAIL** (40000) | PASS | PASS | PASS |
| k06 | numeric | **FAIL** (20; said ten) | PASS (twenty) | **FAIL** (said 16) | PASS |
| k07 | relationship | **FAIL** (pierre) | PASS | PASS | PASS |
| k08 | relationship | PASS | PASS | PASS | PASS |
| k09 | named-action | PASS | PASS | PASS | PASS |
| k10 | summary | **FAIL** | PASS | **FAIL** | **FAIL** |
| | | **5/10** | **10/10** | **6/10** | **9/10** |

Two things the table says that the headline does not [M]:

- k05 and k06 are genuine content losses: q16d2 answers "ten" where the passage
  says "twenty", and never produces 40,000; c30 answers "16" on k06. The old arm
  gets both at 16K and 128K.
- k02 is a keyword miss inside a stutter that **both** arms show ("HipHip
  hipHip…", "HippolyHippolyte…"). The name-corruption symptom is model-wide; the
  v2 does not introduce it. The scorer difference is real but partly keyword
  luck in a 320-token degenerate stream.

k10 fails in both v2 runs and in the old 128K run; it is the weakest summary
rubric, not a kernel fingerprint.

## 2. q16d2 vs q16d3: where the state diverges

Both files are 16,384 valid keys of 32,768 rows (the half-empty tail is the
allocation stride). K/V are q4; the four history buffers are f32 and hold the
last 3 tokens of the loop state at the chunk boundary [M, `kernel_ab_16k.json`]:

| slot | what | K byte-ident | K cos | K rel | hk rel | hv rel | hp rel | hf rel |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s00-s04 | SWA layers | 1.000 | 1.00000 | 0.000% | 0 | 0 | 0 | 0 |
| s05 | **global, 1st visit** | **1.000** | **1.00000** | **0.000%** | 0 | 0 | 0 | 0 |
| s06 | SWA | 0.998 | 1.00000 | 0.001% | 7.0% | 6.9% | 15.0% | 11.6% |
| s07 | SWA | 0.961 | 0.99999 | 0.031% | 6.8% | 9.6% | 15.2% | 11.5% |
| s08 | SWA | 0.458 | 0.99988 | 0.528% | - | - | 18.1% | 16.3% |
| s10 | SWA | 0.000 | 0.99791 | 5.65% | - | - | 19.4% | 25.4% |
| s11 | **global, shared** | 0.502 | 0.99715 | 6.95% | - | - | - | - |
| s13 | SWA | 0.000 | 0.99188 | 12.3% | - | - | 20.3% | 32.4% |
| s17 | **global, shared** | 0.501 | 0.99244 | 11.98% | - | - | - | - |
| s23 | **global, last** | 0.501 | 0.99047 | 13.02% | 7.0% | 0.1% | 14.4% | 10.9% |

(The 0.5 K-byte identity at s11/s17/s23 is the all-zero tail half; the cos/rel
columns are over valid rows only.)

The shape of this table is the whole finding:

- The first global visit (s05) writes **exactly the old K/V**. Its input is the
  output of layers 0-4, all SWA, unchanged by the v2.
- The *next* slot's history jumps to 7-15% while its K is still 99.8%
  byte-identical. The only thing between s05's K and s06's history is layer 5's
  attention output (1e-6 different) and layer 5's FFN. A continuous map would
  keep the relative difference at ~1e-6; a 7-15% step means a discrete decision
  changed — the top-8 router [P].
- After that the difference grows monotonically with depth: 6.95% at s11, 12%
  at s17, 13% at s23, and 14-18% through the pass-1/2 slots.

`q16d1` vs `q16d3` is 1.000 in every one of the 44 slots and every history buffer
[M]. So the old path reproduces across four days of engine changes; the v2 is
the only perturbation in this A/B.

## 3. Same-query attention replay

The engine's own post-clip Q (`qdump-16k-q16d1`, 8 slots [5,11,17,11,17,11,17,23])
held fixed; only K/V swapped between q16d2 and q16d3. The far 15,360 keys have
bias exactly 0, so no bias table is needed and the comparison is exact over 94%
of the keys [M, `attn_replay_16k.txt`]:

| slot | layer | output rel | p95 | cos | dscore std | dscore max |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 5 | **0.000%** | 0.000% | 1.000000 | 0.0000 | 0.0000 |
| 1/3/5 | 11 (passes 0/1/2) | 3.70/3.29/3.09% | 8.2/7.3/7.0% | 0.9991/0.9993/0.9993 | 0.252/0.234/0.226 | 3.16/2.78/2.65 |
| 2/4/6 | 17 (passes 0/1/2) | 5.65/5.13/5.02% | 13.1/12.3/11.9% | 0.9977/0.9981/0.9982 | 0.417/0.406/0.399 | 5.16/5.10/4.78 |
| 7 | 23 | **10.18%** | 25.3% | 0.9923 | 0.444 | 5.07 |

The q4 reference is 5.26% per visit with score error std 0.2723 and max 2.245
[M, `qk-cap/kv_error.txt`]. The v2-vs-old score delta at layers 11-23 is
therefore **the same order as q4's**: the "1e-6 kernel" has become a
q4-sized perturbation by the deep layers, for the same query.

At 500K the same held-Q replay on the two complete checkpoints gives [M,
`attn_replay_500k.txt`, 4 queries, far 498,971 keys]:

| slot | layer | output rel | p95 | cos | cos min | dscore max |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 17 | 6.68% | 19.4% | 0.9964 | 0.970 | 12.38 |
| 7 | 23 | **24.97%** | 53.8% | 0.9649 | 0.583 | 7.95 |

So the kernel's seed is context-independent (1e-6), but its *consequence* grows
with depth and context: 10% at 16K layer 23, 25% at 500K layer 23. That is why
the same kernel can look better at 500K and worse at 16K: the trajectory it
lands on is a different draw, not a different accuracy.

## 4. The kernel diff: what is actually different

`attn_prefill2.comp` (v2, compiled `q4d1`) vs `attn_prefill.comp` (old, QPT=4,
BK=128). Both are one workgroup per head per 64/32-query block, 16-lane
clusters, 8 dims per lane, online softmax, sink in the denominator, same
`AttnPush`, same host dispatch (`prefill-chain.rs:2332-2384`). The differences
that change values are only two, both in the **score path** [M, source read]:

1. **DEQ=1 nibble-space dot** (`attn_prefill2.comp:191-202`):
   `dot = dk*(Σ n_j q_j - 8 Σ q_j)` instead of v1's
   `dot = Σ (dk*(n_j-8)) q_j` (`attn_prefill.comp:227-230`). Algebraically
   identical; numerically it cancels ~8:1 in f32, which is where the 1.7e-6
   max_abs comes from. DEQ=0 compiles v1's exact form.
2. **Cross-lane bias** (`:183-190`): v2 computes one product per lane from a
   pre-divided `sr = r/scale` and lets the cluster add sum the 16 products;
   v1 sums the 16 products serially on lane 0 from raw `r` and divides by
   `scale` (`attn_prefill.comp:231-241`). Same algebra, different reduction
   order, ~1e-4 in the score.

Everything else is schedule, not arithmetic: QPT 2 vs 4, BK 64 vs 128, and the
`SPLIT` segments `[0,qbase-1024)`, `[..,qbase)`, `[qbase,qlast]` which visit
every key in the same increasing order with the same bias/causal predicate. The
softmax update and the V accumulate are byte-for-byte the same sequence
(DEQ=0 / VFOLD=0). So with DEQ=0 and the serial bias, the per-query arithmetic
should be **bit-identical** to the old kernel while keeping the v2 schedule.

Why the 475K one-layer test could not see this: it measured a *single visit with
the same input state*. The v2 is used at **8 global visits** (pass 0 layers
5/11/17/23 and passes 1/2 layers 11/17). Each is followed by the rest of its
pass — up to 23 more layers, every one with a top-8 router — so the 1e-6 seed is
re-amplified at every visit. The 16K QA is the first test that runs the whole
48-visit graph.

## 5. The 500K numbers: what is comparable

| run | kernel | document | question set | score |
|---|---|---|---:|---:|
| q16d1 | old | 16K | k01-k10 | 10/10 |
| q16d3 | old | 16K | k01-k10 | 10/10 |
| q16d2 | v2 | 16K | k01-k10 | **5/10** |
| c7 | old | 128K | k01-k10 | 9/10 |
| c30 | v2 | 500K | k01-k10 | **6/10** |
| srv30 | old | 500K | 10Q n01..s01 | 4/10 |
| srv30 | old | 500K | 20Q n01..s03 | 4/20 |
| srv31 | v2 | 500K chunk-0 | 10Q / 20Q | 0/10 / 1/20 (void) |
| **srv30** | **old** | **500K** | **k01-k10** | **6/10** (measured 2026-12-03 14:56) |

The missing row is now measured: on the same questions (k01-k10) at 500K,
old `srv30` is 6/10 and v2 `c30` is 6/10. Under the audit's quote-verified
adjudication it is 6/10 vs 5/10, and the one-cell difference is `k03` (srv30
says "Anatole Kuragin's house near Moscow" without asserting Moscow as the
place of Bezukhov's death). The 6/6 machine tie is three scoring errors
cancelling — `c30` `k02` false fail + `k08` false pass, `srv30` `k03` false
pass — not an answer-level tie. Neither number is evidence that the v2 is
better at 500K; the two arms fail different questions (`c30`: k01,k06,k10;
`srv30`: k01,k02,k08,k10) and the k-set is all in the first 3.2% of the
context. The 16K "10/10" reference is also not reproducible on current
binaries (same `q16d3` = 6/10; 8/10 with effort high), so there is no clean
length delta in this table at all. See `docs/qa-500k-audit.md`.

The v2's 500K KV is not close to the old one: the same-query replay at layer 23
is 25% rel (cos 0.965, min 0.583) and s23's K is 28% rel from srv30 [M]. So the
v2's 6/10 is a different trajectory, not the old cache with a small fix.

## 6. Patch design: bit-exact v2 arithmetic

Patch: `results/raw/quality-500k/v2-bitexact.patch` (applies cleanly with
`git apply --check`; the modified sources are kept beside it as
`attn_prefill2_q4d0s.comp` and `prefill-chain.q4d0s.rs`; the SPIR-V compiles:
`glslc -DWG=256 -DQPT=2 -DBK=64 -DDEQ=0 -DBIAS_SERIAL=1` -> 28,912 B). No main
source was edited.

**P1 - shader.** `rust-engine/shaders/attn_prefill2.comp`:
- add `BIAS_SERIAL` (default 0) after the KEYS2 block (:74);
- in `KEY_WORK` (:183-190), when `BIAS_SERIAL=1`, compute the 16 bias products
  serially on lane 0 from raw `r` and divide by `p.scale`, exactly as
  `attn_prefill.comp:231-241`;
- stage raw `rq` in `sr` when `BIAS_SERIAL=1` (:344).
Compile `rust-engine/shaders/attn_prefill2_q4d0s.spv` with
`-DDEQ=0 -DBIAS_SERIAL=1` (the build output goes in `rust-engine/shaders/`, where
the `include_bytes!` expects it). With
`DEQ=0` the dot is v1's `deq8` + 8-FMA expression (:203-209), the V path is
v1's `deq8` (:238-242), and the softmax sequence is unchanged.

**P2 - host.** `rust-engine/src/bin/prefill-chain.rs`:
- add `ATTN2X_SPV` beside `ATTN2_SPV` (:95-98);
- select by `INKLING_ATTN_V2`: `0`/unset = `ATTN64` (old, 16K 10/10), `1` =
  `ATTN2` (q4d1, the 5/10 trajectory), `2` = `ATTN2X` (q4d0s) at the m>1 branch
  (:2076-2088). The m==1 decode branch still uses `attn_prefill_1`.

**Gates, in order:**
1. dattn byte compare at 16K: `INKLING_ATTN_V2=2` vs `0`, max_abs **0**. If the
   compiler keeps the FMA order, this is exact; if not, require cos >= 0.99999.
2. 16K QA >= **9/10** on k01-k10 (expect 10/10 if exact).
3. 475K one-layer: max_abs <= **4.17e-7** (q4d0's measured value) and time
   <= **51 s** (1.16x over old's 59.27 s; q4d0 is 47.21 s, q4d1 45.05 s).
4. 500K c30-style QA >= **6/10** on the k-set (the patched variant reproduces
   the old trajectory, so this number is the old trajectory's k-set score; run
   srv30 on the k-set first, §10).

If gate 1 is not exact, the remaining difference is the compiler's FMA
scheduling, not the source; the QA gate still decides.

## 7. Product decision

**Stay on the old prefill.** The oldest known-good 16K checkpoint is `q16d1`
(2026-11-29 22:22); it is byte-identical to `q16d3` (2026-12-03, `V2=0`), and
both are 10/10. The 500K checkpoint is `srv30` (2026-11-29 06:46), the only
complete old-prefill 500K cache.

Reasons:
- The only controlled A/B (same document, same questions, same seed) is 16K:
  old 10/10 vs v2 5/10 [M]. That is a five-point regression on the project's
  regression gate.
- The 500K "6/10 vs 4/20" is not a controlled comparison (different question
  sets); the v2's 500K KV is 25% different at layer 23 from the old one [M], so
  the 6/10 is a different trajectory, not a demonstrated gain.
- The v2's only clean win is speed: 1.316x at 475K. The bit-exact variant
  recovers 1.26-1.33x with the old numbers, which is the right way to take it.

The default in the tree is already v2 off (commit `f31266c`), which matches this
recommendation. Do not re-enable `INKLING_ATTN_V2=1` for the product; use `=2`
only after gates 1-3.

## 8. What still stands from the previous revision

- **`srv31`/`srv128` were chunk-0 images.** `srv31` = 16,384 valid of 499,995
  (96.72% zeros); `srv128` = 16,384 of 131,072. Their 0/10, 1/20 and 8/10 are
  void; the complete checkpoints were `c30` and `c7` [M, `kv_diff.json`,
  `ckpt_guard.txt`]. The old-prefill 500K `srv30` is complete [M].
- **The projected q4 error does not grow with N [P]; the 500K softmax itself is
  flat [M].** The same 500K layer-23 geometry with the *16K-measured* q4 score
  noise gives 5.34% per-visit output error (7.43% MC) vs 5.26% measured at 16K.
  σ=0.2723 is imported from `qk-cap/kv_error.txt` (`quality_500k_q4noise.py:38`);
  this is a first-order projection over the real 500K p_i/V_i, not a measured
  500K q4-vs-f32 error. The geometry is [M]: top-1 p 3.5%, top-10 mass 10.4%,
  top-1 margin 0.410, and the top-1 key flips 42% under that σ. Calling this
  "q4 does not grow" without the 500K reference overstates it.
- **Tag collisions cost a checkpoint.** The 128K v2 `c7` (12:15) was overwritten
  by the old-kernel 128K run at 12:37; the 500K `c7` was overwritten by the v2
  128K run at 12:15 [M]. The checkpoint-contract patch (write the valid-key count
  into the `INKP48` header at `prefill-chain.rs:3763-3781`, refuse a chunk image
  in `serve-500k.rs:606-639`, name checkpoints by `n_keys`) is still open; the
  full text is in commit `1af47e3` §8, and `quality_ckpt_guard.py` is the
  stopgap that catches a chunk image in ~1 s.
- **The v2 at 128K is unmeasured.** Its complete `c7` was overwritten before it
  was scored; only the old 128K `c7` 9/10 exists. The v2's 500K replay (§3) is
  the only longer-context measurement.

## 9. Reproduce

```
.\.venv-scraper\Scripts\python.exe scripts/quality_kernel_ab.py
.\.venv-scraper\Scripts\python.exe scripts/quality_attn_replay.py
.\.venv-scraper\Scripts\python.exe scripts/quality_attn_replay_500k.py
.\.venv-scraper\Scripts\python.exe scripts/qa-groundtruth.py `
  --answers results/raw/k9-apply/qa-q4-16k.md --fixture fixtures/qa-gt16k.json --gate 10
.\.venv-scraper\Scripts\python.exe scripts/qa-groundtruth.py `
  --answers results/raw/k9-apply/qa-q4-old-16k.md --fixture fixtures/qa-gt16k.json --gate 10
git apply --check results/raw/quality-500k/v2-bitexact.patch
```

Raw: `kernel_ab_16k.{json,txt}`, `attn_replay_16k.{json,txt}`,
`attn_replay_500k.{json,txt}`, `v2-bitexact.patch`,
`attn_prefill2_q4d0s.{comp,spv}`, `prefill-chain.q4d0s.rs`,
`c30-500k.md`, `c7-128k.md`. CPU only; no Vulkan binary was run.

## 10-line summary

1. q16d2 (v2) 5/10 vs q16d3 (old) 10/10, same binary/prompt/seed/fixture; fails
   k02,k05,k06,k07,k10; k05/k06 are real content errors, k02/k07 are keyword
   misses in stutter both arms show [M].
2. q16d1 (11-29) and q16d3 (12-03, V2=0) are **byte-identical in all 44 slots**
   and all histories: the old 10/10 is deterministic, not luck [M].
3. q16d2 vs q16d3: slots 0-5 exact; slot 6 histories jump to 7-15%; K rel grows
   0.001% (s6) -> 6.95% (s11) -> 11.98% (s17) -> 13.02% (s23) [M].
4. Same-query replay: layer 5 0.000%, layer 11 3.1-3.7%, layer 17 5.0-5.7%,
   layer 23 10.2% (p95 25.3%, cos 0.992) [M]; that is q4-sized, not 1e-6.
5. At 500K the same replay is layer 17 6.7%, layer 23 25.0% (cos 0.965,
   min 0.583); the v2's deep KV differs more, not less, at 500K [M].
6. The only value-changing source differences are DEQ=1's nibble-space dot and
   the cross-lane bias reduction; everything else is QPT/BK/SPLIT schedule [M/A].
7. The first jump is at slot 6 with slot 5 exact: a discrete top-8 router flip
   after the first global visit, re-amplified at 8 global visits [P].
8. Fix: `DEQ=0` + `BIAS_SERIAL=1` -> `attn_prefill2_q4d0s.spv` (compiles,
   28,912 B), host `INKLING_ATTN_V2=2`, patch applies cleanly; expected
   1.26-1.33x over old with the old numbers [M/P].
9. "c30 6/10 vs srv30 4/20" was not comparable (k-set vs n-set). The missing
   cell is now measured: old `srv30` on k01-k10 at 500K is **6/10**, equal to
   `c30` by machine and 5/10 vs 6/10 under adjudication (one borderline `k03`).
   The 6/6 tie is not an answer-level tie; the k-set is all in the first 3.2%
   of the context. The 16K reference is 6-8/10 on current binaries, not 10/10,
   so the product case is the 16K 4-point gap (6 vs 10), not a 500K delta.
10. **Next experiment: freeze one binary and stamp its hash/build/effort into
    every transcript; run q16d3, q16d5, c30, srv30 on that binary with 3 seeds
    x 30Q; add a 60Q position-stratified fixture (0-10/40-60/90-100%); build an
    f32 layer-23 500K reference so σ_q4(500K) is measured, not imported; and
    make the scorer assertion-aware (the two false passes, k08 and n01, hide
    model errors). The old "score srv30" cell is done; it did not make the
    500K comparison valid because the binary was not held fixed.**

## 11. Harness audit (2026-12-03 evening)

`docs/qa-500k-audit.md` is the adversarial re-read of the same raw outputs:
per-question presence and position, the truncation arithmetic, the 16K
reproducibility table, and the quote-verified corrected scores. Scripts:
`scripts/qa_audit_500k.py` (table + truncation) and
`scripts/qa_stutter_experiment.py` (the rejected blanket stutter fold); JSON:
`results/raw/quality-500k/qa-audit.json`. CPU/read-only; no engine change, no
Vulkan run. The audited claims: 6/10 vs 6/10 by machine, 6/10 vs 5/10
adjudicated; 4/20 by machine and by adjudication with n01/r01 swapped; no
truncation; (a)=0, (b)=2, (c)=22, (d)=0 across 24 machine loss-events; the
16K 10/10 is a historical binary, and today's same-binary 16K is 6-8/10 [M].

## 12. The coding context: one 128K checkpoint served at 32K/64K/128K

### 12.1 The slot/ctx contract, measured `[M]`

A checkpoint slot file is `INKP48` header + `2 * NKV * stride * 80` B of q4 K/V +
`79,872` B of conv history (`s05` layout). `stride` is the document length the
slot was written with; the served `--ctx` may be **shorter** (resize down) and
must never be longer. Sizes read from disk (`results/raw/quality-500k/ckpt_contract.txt`):

| tag | `s05` bytes | stride keys | `s11` bytes | SWA slot keys |
|---|---:|---:|---:|---:|
| `q16d3` | 42,022,944 | 32,768 | 41,943,072 | 1,088 |
| `c7` | 167,852,064 | **131,072** | 167,772,192 | 1,088 |
| `c30` | 640,073,504 | 499,995 | 639,993,632 | 1,088 |
| `c0` | 1,390,624 | **1,024** | 1,310,752 | 1,088 |

`c7` is a complete 128K old-prefill checkpoint (131,072 valid keys); `c0` is a
1,024-key prefix, not a 16K checkpoint. Serving `c7` at 32K/64K/128K is a resize
down and needs `--ctx <= 131,072`; the 10-question envelope adds 167 rows
(question 39 + 128 decode), so the target stride is `ctx + 167 + 32`.

### 12.2 Three failure modes, one missing check `[M]`

1. **Slice panic.** `load_slot_resized` copied `n_keys * 80` B from
   `p[kvh * old_max * 80 ..]`; when `n_keys > old_max` the range end ran past the
   payload (the spec A/B hit this at range end 1,966,080 on the 1,024-key `c0`).
   Now `check_slot_span` bails with the file name and the allowed `--ctx`.
2. **Uninitialised tail.** The target stride is `max_keys = ctx + envelope`, so
   rows `[ctx, max_keys)` were never written by the load. They are only read if a
   ring append lands past `ctx`; the loader now zeroes that tail for K, V and the
   v3 V (cost: 76-199 rows per head at these contexts, < 0.5 MB of upload).
3. **`--load-only` never loaded.** The flag returned before `load_any`, so a
   "load passes" probe proved only the bank. It now runs the checkpoint load and
   prints the stride, and the stale 16K fast-attention A/B probes `c0`'s real
   1,024-key stride and skips instead of aborting the run.

Measured with the fixed binary: `c7` at 32,768 loads
`source stride 131072, target stride 32844, n_keys 32768` in 2.2 s, 730.31 MB;
`c0` at 16,384 now prints
`checkpoint c0: ctx 16384 > checkpoint stride 1024 ... use --ctx <= 1024` and
exits 1 without a panic. Commit `95f01f9`.

### 12.3 Why the context is nearly free up to 128K `[A/M]`

Global KV read per token is `8 visits x ctx x 8 KV heads x (80 B K + 80 B V)`:

| ctx | global KV / token | ms at 320 GB/s | measured p50 (given) |
|---|---:|---:|---:|
| 16K | 167.8 MB | 0.52 | 55 ms |
| 32K | 335.5 MB | 1.05 | - |
| 64K | 671.0 MB | 2.10 | - |
| 128K | 1.342 GB | 4.19 | 59 ms |
| 500K | 5.243 GB | 16.4 | 57 ms |

The 16K -> 128K delta is 1.174 GB, **3.7 ms at 320 GB/s**; the measured
delta is **+4 ms** (55 -> 59 in the given table). The token is dominated by the
7.56 GB of expert weights and the dense/head path, not by attention, so the
128K product is not a slower product: it is the same token plus one KV sweep.
The 500K 57 ms in the same table is consistent with flatness (it is lower than
128K only because it is a different run/mode, not because 500K is cheaper).

The checkpoint resize is what makes 32K/64K possible from one 128K artifact:
`c7` loads `source stride 131072` into target strides 33,092 / 65,860 / 131,396
at 32K/64K/128K (`results/raw/quality-500k/load{32,64,128}k-attn2.log`), 730.31 MB
each, 6-16 s. One artifact, three products.

### 12.4 The m=1 table (10 k-questions, decode 128, temp 0, effort high) `[M]`

Two columns are needed: the *given/gate* numbers were taken with decode 320 on
an idle card; the fresh column is this session's binary
(`67F5124B...865E`, 2,913,280 B, built 21:22) on a card shared with 1-3 other
agents, so its absolute speed is an upper bound.

| ctx | ckpt | p50 (gate/decode 320) | p50 (fresh) | TTFT | QA (10Q) | loader |
|---|---:|---:|---:|---:|---:|---|
| 16K | q16d3 | 55 ms / 15.23 tok/s | 150 ms / 6.4 (contended) | 5.1 s | **7/10** (k02,k08,k10) | 32768->16583 |
| 32K | c7 | - | **112 ms / 8.45 tok/s**, p95 121 | 4.4 s | partial 1/2 (k02 fail) | 131072->32964 |
| 64K | c7 | - | 105 ms at tok 29 (run killed) | 3.9 s | not run | 131072->65860 |
| 128K | c7 | **59 ms / 14.52 tok/s** | - | 1.9 s | **9/10** (k10) | 131072->131396 |
| 500K | c30/srv30 | 57 ms / 17.0 tok/s | - | - | 6/10 | 499995->500386 |

The 128K 9/10 is `c7-128k.md` re-scored on the k-fixture; the 16K 10/10 is the
same-era historical binary (the current binary is 7/10 at temp 0/decode 128), so
the same-protocol 128K cell is still missing. The 32K/64K 10Q runs were killed
by peers' full-bank serves (each 10.7 GB; the box holds one) or by the agent
server restarting (twice); the per-question runner is left resumable.
`results/raw/quality-500k/m1-one-qa.log`.

The fresh p50 is **2x the given numbers even when p95 is flat** (32K: p50 112,
p95 121; cold 16.7 MB/tok), so it is machine state (clocks / a shared card), not
jitter. The 32K->64K delta is -7 ms, i.e. no context growth: the 1.0 GB extra KV
is 3 ms at 320 GB/s. What is usable is decided by the QA, not by the byte model.

### 12.5 Where the product is usable

- **16K is below the coding floor.** A 7/10 retrieval score and a 30-40 token
  question already consume the whole allowance of a small agent turn.
- **32K is the floor**: one 128K artifact resizes to 32K, loads in 16 s, and the
  token is context-flat. The 32K QA cell is the only open gate.
- **64K is comfortable** for a file + diff + tool output.
- **128K is the product context**: the complete c7 scores 9/10 (within 1 of the
  16K 10/10) at 59 ms/given, and the token's KV term is +4 ms over 16K. The
  device-local budget is ~7.3 GB (chain 2.07 + bank 5.1 + scores), inside the
  9.88 GB heap; the 11.18 GB "allocated" includes the 4 GB host-visible store.
- **500K is not the coding product**: 6/10 and a 5.2 GB KV sweep; it stays a
  research cell.

Next, in order: (1) finish the 32K/64K 10Q QA on an idle card (the runner is
resumable); (2) make the fast control path (`INKLING_FAST_FFNCTRL=1` or fused at
<=128K) the default, because the fresh 105-112 ms is the slow control path; (3)
if the 32K QA is >=6/10, ship 32K-128K on one c7 artifact.

### 12.6 One controlled sweep, one binary, back to back `[M]`

The 16K/32K/64K/128K cells above used the slow FFN-control path; the 500K rows
were `INKLING_FAST_FFNCTRL=1`. That mode difference is now removed: one binary
(`AF3D9E42AB8C1B0AB91F48A9579827B257CD6E0B1948365134F63C74873F298D`, 2,959,872
B, built 22:45:40 from HEAD `84a16f2` + the then-uncommitted session edits), one
GPU lock, five cells back to back, identical flags: `INKLING_FAST_FFNCTRL=1`,
`--fused`, `--skip-fast-check`, temp 0, decode 128, one question (k01), same
plan. Every cell reports **first answer token 371**, so the prompt is identical.

| ctx | p50 ms | p95 ms | tok/s | TTFT ms | cold MB/tok | stride |
|---|---:|---:|---:|---:|---:|---|
| 16K (q16d3) | 102 | 104 | 9.52 | 3912 | 14.8 | 32768->16580 |
| 32K (c7) | 102 | 105 | 9.50 | 3930 | 18.0 | 131072->32964 |
| 64K (c7) | 103 | 106 | 9.42 | 3950 | 14.5 | 131072->65732 |
| 128K (c7) | 106 | 108 | 9.20 | 4065 | 16.0 | 131072->131268 |
| 500K (srv30) | 118 | 119 | 8.27 | 4501 | 10.2 | 500507->500191 |

**Slope.** Least squares over all five: **101.2 + 3.38 ms per 100K tokens**;
16K-128K only: **3.66 ms/100K**. The KV model is 10,240 B/key x 100K = 1.024 GB
per 100K, i.e. **3.20 ms/100K at 320 GB/s**. The 16K->128K delta is **+4 ms**
(model 4.19 ms for 1.34 GB); the 16K->500K delta is **+16 ms** (model 15.5 ms for
4.95 GB). **The slope matches the model; the context is flat within noise.** There
is no hidden context read that the mode difference was masking.

**The 45 ms prediction did not happen, and it is not the context term.** The
constant is **101 ms**, not 55: fast control + fused did not recover the
historical base. So 128K is 106 ms (9.20 tok/s), not ~45; the 59 ms and 57 ms rows
are not reproducible on this binary/machine (a 2x base-term difference, flat p95
104-108, so not contention inside a cell). The 128K row in the README is not
updated to 45 ms; the current measurement is 106 ms and should replace 59 ms only
with that caveat.

## 2026-12-03 23:10 - SealKV sink: 6% of the q4 error, head-selective; 16K sink 6/10; 500K blocked [M]

CPU-first sink probe. 16K layer-5 f16 truth (16,160 keys, 48 queries) and the
two surviving 500K Q dumps (c30, srv30) x the matching q4 K. Full tables:
`results/raw/quality-sink/sink-report.md`, `sink_perhead.{json,txt}`,
`sink_error_share.{json,txt}`.

- Mass: 16K first 16 keys 1.96% (uniform 0.099%), first 128 2.83% (0.792%),
  last 1024 29.02% (6.34%), top-1 in first 128 14.6%. 500K layer 5: first 16
  5.4-6.3% (uniform 0.0032%), first 128 9.1-9.8% (0.026%), top-1 in first 128
  41-45%; layer 23 1.8-1.9% / 3.5-3.7% / 23-27% [M].
- Error: replacing the first 16/128 keys with f16 removes 5.99%/6.16% of the
  q4 output error; the last 1024 removes 6.71% (proportional to its 6.34%
  cache share). SealKV's 1.5% -> 38% is not this model: ours is 0.79% -> 6.16%
  (7.8x, not 25x). Per head h12 64.4%, h22 22.8%, h13 23.6%, h14 18.6%,
  h11 9.1%; 12 of 24 heads ~0 [M].
- 16K gate: the opt-in layer-5 f16 sidecar (cos 0.994 vs the checkpoint,
  rel 10.95% = q4 error) scores **6/10** (k02/k05/k08/k10), no +1 over the
  binary's 6-8/10 reference. 500K arms failed at device allocation (11.9-12.8
  GB in use by other jobs; 500K needs 13.12 GB), so the 500K gate is not
  measured [M].
- Implementation: `INKLING_SINK` branch in `attn_scores.comp`/`attn_vsum.comp`,
  f32 sidecar, default off; layer 5 only because the current prefill's
  layer-11/17/23 K does not match the old checkpoints (cos 0.16) [M/A].
- Decision: the sink is real but a 6% effect, not the 500K lever; the recent
  window is proportional, not an error outlier. The 500K mass concentration
  (9.8% on 0.026% of keys, 41% top-1) is the one reason to run the 500K arm in
  a quiet window. Next: 500K layer-5 sink on a matched checkpoint, then the
  prefill state/head, not the sink.

### 12.7 The 2x base-term regression: `attn_window` as the m=1 SWA default `[M]`

Every 16K-500K cell in 12.6 was 101-118 ms. A same-window flag matrix at 128K,
decode 32, one prompt (first answer token **371** everywhere), same binary
`AF3D9E42...F298D`:

| cell | flags | p50 | p95 |
|---|---|---:|---:|
| A | mode2, slow ctrl | 144 | 147 |
| B | `--fused`, slow ctrl | 122 | 133 |
| C | mode2, fast ctrl | 133 | 134 |
| D | `--fused`, fast ctrl (the 12.6 config) | 112 | 114 |
| J | mode2, fast ctrl, `INKLING_SWA_LEGACY=1` | 61 | 63 |
| K | `--fused`, fast ctrl, `INKLING_SWA_LEGACY=1` | **45** | **47** |

No flag pair without `INKLING_SWA_LEGACY` recovers the record; with it, the fast
path is back (45 ms, TTFT 1.81 s, 21.0 tok/s). The matrix is not a machine-state
story: the same window ran old binaries at 128K/decode 32:

| binary | built | SHA-256 | p50 |
|---|---|---|---:|
| target-sub-b2 (09:22) | 09:22 | `3E7F8926BD10...` | **44** |
| target-merged (11:41) | 11:41 | `D400CBAEF3E4...` | 114 |
| bisect 2aebba7 (09:28) | 23:15 | `C9C8C06B...` | **44** |
| bisect 1de6070 (09:41) | 23:14 | `C3C1A75B...` | 114 |
| bisect e209a2b (09:52) | 23:13 | `D0E70155...` | 114 |
| current AF3D9E42 | 22:45 | `AF3D9E42...` | 112-144 (45 with legacy) |

The culprit is **`21cc538` "spec: patch B unifies the m=1 SWA decode on
attn_window"**, merged to main at `e209a2b` (09:52): it replaced the m=1 SWA
decode (`attn2.win`, two-pass window) with `LayerGpu::record_attn`
(`attn_window`, built for the m=4 verify pass) **by default**, keeping the old
path behind `INKLING_SWA_LEGACY=1`. The 2aebba7 build (09:28, before patch B) is
44 ms; 1de6070 (09:41, patch B's first parent merge) is 114. The two arms differ
only by that kernel.

**Corrected product number [M]**: 128K = **45 ms / 21.0 tok/s**, TTFT 1.8 s,
p95 47, with `INKLING_SWA_LEGACY=1 INKLING_FAST_FFNCTRL=1 --fused`; the default
`attn_window` path is 112 ms. The 56-59 ms record was this legacy path (the
sweep's 102-118 was the regressed default). 500K with the legacy path is
projected at **~60 ms** [P] (45 + 15.5 ms KV slope); the confirm cell was
blocked by the `integrate` lock. The 32K/64K legacy cells are projected 46/48
[P]; only 128K is measured on the fast path.

## 2026-12-04 — V40 at 500K: blocked on the capture path (no `.v40` sidecars for srv30)

The 500K V40 arm is **not measurable today**: the engine's v3 f32 capture is sized
`NKV x max_keys x 128 x 4` (**8.2 GB** for the four global layers) and saves only
`chunk` = 16,384 rows (`prefill-chain.rs:1919,4887`). The 500K prefill itself is
**151.7 min** (31 chunks, measured), so the §13.5 one-shot command was wrong. The fix is a
streaming capture (cap = chunk, per-chunk append, assemble) plus a 32K validation; after it,
`v40_pack.py --convert` and the 10Q A/B (`qa-500k-gate.tsv`, gate >=6/10, bytes <=7.4 GB).
Today's combined cell is the IQ4_XS arm: **6/10**, 95.0 ms, **8.18 GB/token** (`integrate`
931ec4b). V40 would be **6.90 GB** [A]; the 16K V40 probe is 6.402 vs q4 8.121 [M].

**Update 19:05 — capture running.** The 500K f32 V capture for `srv30v3` started at 19:02
(streaming, 61 x 8192 chunks, ~160 min ETA; `results/raw/decv/capture-progress.txt`). The
`.v40` sidecars and the IQ4_XS+V40 500K A/B (gate >=6/10, <=7.4 GB) follow the capture; no
V40 500K number is claimed yet.
