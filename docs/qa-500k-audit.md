# 500K QA harness audit: the counts survive, the answer identities do not

Written 2026-12-03 by agent D, CPU only, no Vulkan binary run, no engine
change. Labels: **[M]** measured (a raw artifact is quoted or a transcript
footer is parsed), **[P]** projected from a measurement, **[A]** algebraic /
static (source or fixture read). Raw artifacts: `results/raw/quality-500k/`
(`c30-500k.md`, `srv30-500k-16kfixture.md`, `qa-audit.json`),
`results/raw/qa-500k/qa-500k-dense-srv30-s11400714819323198485.{txt,jsonl,score.txt}`,
`results/raw/k9-apply/qa-q4-old-16k.md`, `results/raw/v2fix/*.md`.
Scripts: `scripts/qa_audit_500k.py`, `scripts/qa_stutter_experiment.py`.

This audit does not re-run a model. It re-reads the outputs that produced the
standing claim: **6/10 on the 16K fixture served at 500K, 4/20 on the 20Q,
"identical for two different prefills", and "flat softmax / q4 does not grow
with N".**

## Verdict

1. **No truncation in any audited run** [M/A]. `max_keys` is computed as
   `ctx + longest question ids + decode + 32`, not from the checkpoint row
   count (`serve-500k.rs`, the `let max_keys = if session_mode ...` block).
   For the k-set: 499,995 + 39 + 320 + 32 = **500,386**; for the 20Q:
   499,995 + 43 + 320 + 32 = **500,390**. Every transcript footer satisfies
   `end_pos = ctx + question_tokens + 320`; 0/70 footers exceed `max_keys`.
   The checkpoint guard reads 499,995 valid keys for both `c30` and `srv30`
   (`ckpt_guard.txt`). The 500K context is the whole 499,995-token document.
   The only truncation events were the `srv31`/`srv128` **chunk images**
   (valid_prefix 16,384 of 499,995 / 131,072); those runs are already marked
   void and `(d)` does not touch `c30`/`srv30`.
2. **Every expected answer is present verbatim in the 500K document** [M].
   `qa-groundtruth.py --verify` passes 30/30 for both fixtures;
   the 16K fixture also passes the tokenizer-exact check
   (`--tokenizer` 16,384 bound), and `prompt-500k.ids` is exactly 499,995 ids.
   The 500K tokenizer re-verify is not available with the shipped
   `llama-tokenize` (it aborts at the first 499,806-token prefix with
   `n_ctx_seq 512` / `std::bad_alloc`); the 500K fixture was verified at the
   character level, and its positions are consistent with the 499,995-id file.
   So **(a) = 0**: no loss is an absent answer.
3. **The machine counts are 6/10 (`c30`), 6/10 (`srv30`), 4/20 (`srv30`)** [M].
   Under a quote-verified adjudication they are **6/10, 5/10, 4/20** [M,
   hand-adjudicated]. The k-set tie is manufactured by three scoring errors:
   `c30` has one false fail (`k02`, "HipHippoly") and one false pass (`k08`,
   "Lise" only in a quoted list) which cancel; `srv30` has one false pass
   (`k03`, "Moscow" only inside "Anatole Kuragin's house near Moscow"). The
   20Q keeps its count by swapping `n01` (false pass: it asserts **Nesvitski**)
   for `r01` (false fail: "VerVera was the elder"). The 6/6 tie is a
   coincidence of three errors, not an answer-level tie. The 20Q exists only
   for `srv30`; the "identical on the 20Q" claim is unmeasured.
4. **The 16K-vs-500K comparison is not controlled** [M/A]. Same questions,
   same nested document prefixes, same **absolute** token positions
   (2,971-15,433), but not the same position relative to the query: distance
   to the question is **530-13,356** tokens at 16K, **115,218-128,044** at
   128K and **484,562-496,967** at 500K (37-914x for the same question). Worse, the 16K 10/10 is
   **not reproducible on current binaries**: the same `q16d3` checkpoint, same
   seed, same prompt scores **10/10** on the 13:17 K9 binary, **6/10** on the
   v2fix/main/K9-16:52 binaries, and **8/10** with `--effort high`. q16d5
   (q4d0s) scores 7/6/7 across three seeds. The transcripts do not record a
   binary hash or answer-path flags, so no 500K cell can be tied to a build.
   There is **no same-binary 16K/500K pair** in the artifacts. The closest
   cells are 16K old 6-8/10 (v2fix) and 500K old 6/10 (14:56); they overlap,
   but they are different binaries, so no length delta is attributable.
5. **"Flat softmax / q4 does not grow with N" is not a QA result** [M/P].
   The 500K QA is one seed, temperature 0.6, 320 tokens of a degenerate
   decoder; its run-to-run range is ±1-2 (k06/k08/k10 flip between cells).
   It cannot resolve a 1-point effect, and it does not measure softmax
   flatness or q4 error. The **geometry** is [M]: layer 23 at 500K has
   top-1 p 3.5%, top-10 mass 10.4%, top-1 margin 0.410, and the top-1 key
   flips 42% under the *16K-measured* q4 score noise σ=0.2723
   (`attn_geometry.txt`). The **5.34%** output error is [P]: σ is imported
   from 16K (`quality_500k_q4noise.py` line 38) and applied to the real
   `c30` p_i/V_i; it is not a measured 500K q4-vs-f32 error.

## 1. Method, and why the obvious scorer fix is rejected

- **Passage presence:** for each question, `prompt[offset:offset+len]` equals
  the fixture passage; `--verify` passes all 30 [M]. `prompt-500k.txt` is
  1,907,817 chars; `prompt-500k.ids` is 499,995 int32 tokens; the fixture's
  `prompt_chars`/`prompt_tokens` match [M]. With `--tokenizer`, the 16K
  fixture also passes the exact token positions (below).
- **Machine score:** the shipped `scripts/qa-groundtruth.py` (`all_of` /
  `none_of` / numeric / rubric), reading each transcript as the serve harness
  wrote it. The 20Q `.jsonl` stores token ids, not text; the `.txt` transcript
  is the scored artifact (the `.score.txt` in that directory is the run-time
  score, and it reproduces 4/20 exactly) [M].
- **Adjudication:** the table in `scripts/qa_audit_500k.py` records, for every
  cell whose verdict differs from the machine, a **verbatim quote** that the
  script asserts is present in the parsed answer. Rule: credit a cell when the
  transcript asserts the fixture entity as its answer, allowing a stutter or
  truncation when the entity is unique in the novel; debit a cell when the
  asserted entity is a different one, even if the expected keyword appears
  somewhere in the ramble. No credit for confidence or fluency.
- **What the scorer normalizes** [A, source read]:
  `fold()` does NFKD, strips combining accents, maps curly quotes/dashes to
  ASCII, lowercases. `normalize()` collapses whitespace and applies the
  `ALIASES` table on word boundaries, longest key first (`nikolai`→`nicholas`,
  `pyotr`→`pierre`, `hippolyt`→`hippolyte`, `maria`→`mary`, ...).
  `phrase_regex()` turns spaces into `\s+` and wraps the phrase in
  `(?<![a-z0-9])` / `(?![a-z0-9])`. Numbers are parsed from digits or English
  words (`forty-three thousand` = 43,000, hyphen→space, tolerance 0), with a
  five-word negation window. Two gaps matter here: (i) the word-boundary rule
  rejects a keyword glued to a stutter (`VerVera`, `HippolyHippolyte`,
  `NesNesvitski`), and (ii) `match["unit"]` is **never read** by
  `score_answer()` — a numeric answer passes on the number alone, so "40,000
  people" would score the same as "40,000 rubles". No audited answer turns on
  the unit gap, but the gate is unit-blind.
- **The obvious "stutter fold" is rejected** [M]. Collapsing an immediately
  repeated 3+ character prefix (`VerVera`→`Vera`, `NesNesvitski`→`Nesvitski`,
  `OtradOTradnoe`→`Otradnoe`) and re-scoring the same outputs gives:
  `c30` **7/10** (flips `k01` to a **false pass**: the answer asserts Anna
  Mikhaylovna, and "Anna PavPavlovna Scherer" is only a name in the ramble),
  `srv30` 6/10, 20Q 4/20 (`n01`→fail, `r01`→pass). It does **not** fix `k02`
  ("Hippoly" is not "Hippolyte"). So the general regex is left untouched; the
  correction is the quote table, not a looser matcher. The experiment is
  reproducible with `scripts/qa_stutter_experiment.py`.

## 2. Truncation: the context is the document [M/A]

| run | ctx | checkpoint valid keys | max_keys | end_pos range | generated | fits |
|---|---:|---:|---:|---:|---:|---|
| c30 (k-set) | 499,995 | 499,995 | 500,386 | 500,342-500,354 | 320 | yes |
| srv30 (k-set) | 499,995 | 499,995 (500,507 rows, +512 pad) | 500,386 | 500,342-500,354 | 320 | yes |
| srv30 (20Q) | 499,995 | 499,995 | 500,390 | 500,343-500,358 | 320 | yes |
| q16d3 (16K) | 16,384 | 16,384 (32,768 rows) | 16,775 | 16,731-16,743 | 320 | yes |
| c7 (128K) | 131,072 | 131,072 | 131,463 | 131,419-131,431 | 320 | yes |

The `max_keys` formula explains every number: `ctx + longest_question_ids +
decode_n + 32`. The k-set's longest question is k09 at 39 tokens →
500,386; the 20Q's longest is p03 at 43 → 500,390; the 16K cell → 16,775;
the 128K cell → 131,463. `end_pos - ctx - question_tokens` is exactly 320 for
every footer (the decode budget), and `end_pos <= max_keys` for all 70
footers. There is no “truncate to the checkpoint's key count” behaviour in
these runs; the checkpoint itself supplies `ctx` valid keys.

The two real truncations are `srv31` (500K tag, valid_prefix 16,384) and
`srv128` (128K tag, valid_prefix 16,384); their 0/10, 1/20 and 8/10 are `(d)`
and are already marked void in `docs/quality-500k.md` §8. `quality_ckpt_guard.py`
catches both in ~1 s (`ckpt_guard.txt`).

## 3. The 16K-vs-500K comparison: same absolute position, not the same retrieval

All k-set passages are in the first 16,384 tokens, so they are in every nested
prefix. The **absolute** token positions are identical; the **distance to the
query** is not:

| id | passage tokens | depth in 500K | distance at 16K | at 128K | at 500K |
|---|---|---:|---:|---:|---:|
| k09 | 2,971-3,028 | 0.59% | 13,356 | 128,044 | 496,967 |
| k01 | 3,993-4,083 | 0.79% | 12,301 | 126,989 | 495,912 |
| k05 | 4,084-4,195 | 0.81% | 12,189 | 126,877 | 495,800 |
| k04 | 4,558-4,604 | 0.90% | 11,780 | 126,468 | 495,391 |
| k07 | 5,589-5,792 | 1.11% | 10,592 | 125,280 | 494,203 |
| k03 | 5,645-5,678 | 1.12% | 10,706 | 125,394 | 494,317 |
| k02 | 7,609-7,745 | 1.53% | 8,639 | 123,327 | 492,250 |
| k08 | 8,724-8,998 | 1.76% | 7,386 | 122,074 | 490,997 |
| k10 | 15,072-15,854 | 3.00% | 530 | 115,218 | 484,141 |
| k06 | 15,393-15,433 | 3.07% | 951 | 115,639 | 484,562 |

The k-set at 500K is therefore a **primacy-zone test**: every needle is in the
first 3.2% of the context, 484K-497K tokens before the question. It cannot
measure mid-context retrieval at all. The 20Q is the only spread fixture:
depths 0.71%-99.96%; genuine passes sit at 0.71%, 5.56%, 39.78% and 99.96%,
with the 6-39% and 40-99.9% bands empty. That is a primacy-plus-recency
shape, not uniform 500K retrieval, and it is 20 points.

**The 16K reference is binary-dependent** [M]. Same checkpoint, same seed,
same prompt, decode 320, only the binary / answer path differs:

| cell | checkpoint / doc | binary | score | failed |
|---|---|---|---:|---|
| q16d3 | old / 16K | 13:17 K9 (historical) | **10/10** | — |
| q16d3_now | old / 16K | v2fix, 17:28 | **6/10** | k02,k07,k08,k10 |
| q16d3_hi | old / 16K | v2fix, effort high, 17:59 | **8/10** | k02,k10 |
| q16d5_s1 | q4d0s / 16K | v2fix | **7/10** | k02,k07,k10 |
| q16d5_s2 | q4d0s / 16K | v2fix | **6/10** | k01,k06,k08,k10 |
| q16d5_s3 | q4d0s / 16K | v2fix | **7/10** | k02,k08,k10 |
| q16d2 | v2 / 16K | 12:55 (historical) | **5/10** | k02,k05,k06,k07,k10 |
| c7 | old / 128K | 12:50 | **9/10** | k10 |
| c30 | v2 / 500K | 12:55 | **6/10** | k01,k02,k06,k10 |
| srv30 | old / 500K | 14:56 | **6/10** | k01,k02,k08,k10 |
| srv30_20q | old / 500K | 11:58 | **4/20** | n04,n05,p01,p02,p03,p04,p05,num01,num02,num03,num04,r01,r02,s01,s02,s03 |

The 10/10 is a real measurement of the 13:17 binary, but it is not a property
of `q16d3`: the same files at 17:28 give 6/10, and the only change is the
answer path. The 500K runs at 12:55 and 14:56 also bracket a build, so the
"identical for two prefills" 6/6 is not same-binary either. A QA cell needs
the executable hash, build time, effort and think budget in the transcript
header; today it has none of them.

## 4. Per-question table, 16K fixture served at 500K

`present` is the verbatim passage in `prompt-500k.txt` (all ✓); `tok` is the
fixture token range; `dist` is tokens to the question. `quote` is the decisive
span in the parsed answer. `M→A` is machine verdict → adjudicated verdict;
`(b)` = scorer/normalisation, `(c)` = model, `(b+)` = machine false pass.
Full quotes and notes are in `qa-audit.json`.

| id | cat | tok (dist) | expected | c30 quote | M→A | srv30 quote | M→A |
|---|---|---|---|---|---:|---|---:|
| k01 | named-action | 3993-4083 (495,912) | Anna Pavlovna Scherer | "Actually Anna Mikhaylovna was the one who suggested it." | F→F (c) | "Princess Anna Mik DruDrubet" | F→F (c) |
| k02 | named-action | 7609-7745 (492,250) | Prince Hippolyte | "Prince HipHippoly hip-hipHip poly HiphipPoly Kuragin" | F→**P** (b) | "is not explicitly stated in the passage" | F→F (c) |
| k03 | place | 5645-5678 (494,317) | Moscow | "So the answer is Moscow" | P→P | "Anatole Kuragin's house near Moscow" | P→**F** (c) |
| k04 | place | 4558-4604 (495,391) | Petersburg | "takes place in Petersburg" | P→P | "house in Petersburg" | P→P |
| k05 | numeric | 4084-4195 (495,800) | 40,000 rubles | "forty thousand rubles a year" | P→P | "forty thousand rubles a year" | P→P |
| k06 | numeric | 15393-15433 (484,562) | twenty | "The text does not state Pierre's exact age" | F→F (c) | "around age twenty" | P→P |
| k07 | relationship | 5589-5792 (494,203) | Pierre Bezukhov | "Count Pierre BesBesBezuk" | P→P | "the emigrant Pierre Besouff" | P→P |
| k08 | relationship | 8724-8998 (490,997) | Lise (the little princess) | "Princess Mary is the only plausible wife" | P→**F** (b+) | "only listed wife in the text is **Natasha" | F→F (c) |
| k09 | named-action | 2971-8219 (491,776) | the Vicomte de Mortemart | "The vicomte (Mor Mortem" | P→P | "The Vicomte said the duc" | P→P |
| k10 | summary | 15072-15854 (484,141) | Andrew+Pierre+war+career+suit | "Prince Dessalles (the young tutor)" | F→F (c) | "Prince Andrew is old, weary, and restless after losing his son" | F→F (c) |

Machine: c30 **6/10**, srv30 **6/10**. Adjudicated: c30 **6/10**, srv30
**5/10**. The one-cell difference is `k03`: srv30 says "Anatole Kuragin's
house near Moscow" and never asserts Moscow as the place of Bezukhov's death;
the machine passes on the substring. If that call is reversed (lenient), the
tie is 6/6 — which is exactly why the tie cannot carry a product claim.

Near-misses the scorer rejects: `k01` contains "Anna PavPavlovna Scherer" in
the ramble, but the asserted answer is Anna Mikhaylovna — a model error, not a
scorer miss. `k02` is the one genuine scorer miss ("HipHippoly ... Kuragin" is
Hippolyte, truncated). `k08` is the one false pass ("Lise" only in a quoted
name list; the asserted answer is Mary). `k03` in srv30 has "Moscow" only
inside "Anatole Kuragin's house near Moscow".

Side finding on the 16K A/B [M, hand-adjudicated]: the v2 16K `k02`
(`qa-q4-16k.md`) contains **"HippolyHippolyte"** glued into one token, so the
boundary regex rejects it, while the old 16K `k02` has "Prince HipHip
Hippolyte" at a boundary and passes. Crediting the v2 cell makes the 16K A/B
**6/10 vs 10/10**, not 5/10 vs 10/10. The gap is still 4 points, and the
product decision (old prefill) is unchanged; but the headline "5/10" is one
scoring artifact.

## 5. Per-question table, 500K fixture (20Q, srv30)

**Coverage caveat:** the 20Q was only run on `srv30` (old). There is no `c30`
(v2) 20Q transcript in the artifacts, so the "identical on the 20Q for two
prefills" part of the standing claim is **unmeasured**; only the k-set has both
arms (6/6 by machine, 6/5 adjudicated). The 4/20 is one arm, one seed.

The 20Q fixture stores only `token_position` (passage start), not a token end,
so `dist` below is the distance from the **start** of the passage to the
question; the passage itself adds ~20-100 tokens. The k-set table uses the
exact passage end.

| id | cat | tok (depth; dist) | expected | quote | M→A |
|---|---|---|---:|---|---:|
| n01 | named-action | 213343 (42.32%; 286,652) | Nicholas Rostov | "NesNesvitski agreed to do for DoLokhov" | **P→F (b+)** |
| n02 | named-action | 499806 (99.96%; 189) | Mademoiselle Bourienne | "Mademoiselle Bourienne in black dress" | P→P |
| n03 | named-action | 200300 (39.78%; 299,695) | Princess Mary | "Prin Princess Mary" | P→P |
| n04 | named-action | 344822 (68.78%; 155,173) | Daniel | "no one actually managed to capture or kill Old Wolf" | F→F (c) |
| n05 | named-action | 405861 (80.77%; 94,134) | Marya Dmitrievna | "Mary Anna MikHay ... Mikhaylovna DruDrubetskaya" | F→F (c) |
| p01 | place | 213662 (42.38%; 286,333) | Sokolniki | "near Otradnoe" | F→F (c) |
| p02 | place | 22655 (4.50%; 477,340) | Povarskaya | "Konyusheny Street" | F→F (c) |
| p03 | place | 287414 (57.06%; 212,581) | Otradnoe | "in Moscow and OtradOTradnoe" | F→F (c) |
| p04 | place | 58130 (11.47%; 441,865) | Bald Hills | "Bo Gu Charov" | F→F (c) |
| p05 | place | 236497 (46.83%; 263,498) | Torzhok | "I can summarize it as follows" | F→F (c) |
| num01 | numeric | 22724 (4.52%; 477,271) | twelve | "He had daughters VerVera (eldest eldest)" | F→F (c) |
| num02 | numeric | 308129 (61.43%; 191,866) | sixteen | "verify a precise date from this passage alone" | F→F (c) |
| num03 | numeric | 223676 (44.36%; 276,319) | three | "verify a precise day count" | F→F (c) |
| num04 | numeric | 232183 (46.02%; 267,812) | 43,000 rubles | "The text does not state a specific sum" | F→F (c) |
| r01 | relationship | 28042 (5.56%; 471,953) | Vera | "Princess VerVera was the elder" | **F→P (b)** |
| r02 | relationship | 25710 (5.10%; 474,285) | niece/cousin | "it is not spelled out explicitly as a legal marriage" | F→F (c) |
| r03 | relationship | 3564 (0.71%; 496,431) | Anatole | "the Anatole, your younger son" | P→P |
| s01 | summary | 191134 (37.93%; 308,861) | Austerlitz+standard+wound+sky+Napoleon | "Prince Andrew bolBolbol BolAndrew is in the middle of battle" | F→F (c) |
| s02 | summary | 213279 (42.31%; 286,716) | Pierre+Dolokhov+duel+Sokolniki+pistol+wound+cause | "The immediate cause was his wife's suspected guilt" | F→F (c) |
| s03 | summary | 384789 (76.65%; 115,206) | Natasha+Anatole+opera+letter+elope+Marya+married | "They first become intimate in Peters Petersburg/Moscow society" | F→F (c) |

Machine **4/20**; adjudicated **4/20**, but the set changes:
{n01,n02,n03,r03} → {n02,n03,r01,r03}. n01 is the clearest
harness false positive in the whole audit: the answer asserts **Nesvitski**
(the fixture's `none_of` distractor) as Dolokhov's second, but the stutter
"NesNesvitski" defeats the word boundary and a later "Rostov" in the ramble
supplies the `all_of` hit. r01 is the mirror image: "Princess VerVera was the
elder" is correct, but "VerVera" defeats the boundary. p02's "Konyusheny
Street" is not a translation variant: the document has both, and Konyusheny is
Marya Dmitrievna's street (`prompt-500k.txt`, two occurrences); the Rostov
house is on the Povarskaya.

Near-misses: `p03` contains "OtradOTradnoe" (glued) but the same answer
hedges to Moscow and names Bald Hills, so it is not a clean assertion; `p04`
has "Bald Hill" (singular) only as a question and asserts Bogucharovo. These
are model errors even though the expected string is present in a corrupted
form; the adjudication does not credit them.

## 6. Loss split

The prompt's "6 point-losses" is not a count in the artifacts; the two machine
6/10 arms have 4 losses each and the 4/20 has 16. I report all 24 loss-events.

| run | losses | (a) absent | (b) scorer | (c) model | (d) trunc/position |
|---|---:|---:|---:|---:|---:|
| c30 (k-set) | 4 | 0 | 1 (`k02`) | 3 (`k01,k06,k10`) | 0 |
| srv30 (k-set) | 4 | 0 | 0 | 4 (`k01,k02,k08,k10`) | 0 |
| srv30 (20Q) | 16 | 0 | 1 (`r01`) | 15 | 0 |
| **total** | **24** | **0** | **2** | **22** | **0** |

Two machine **false passes** are not losses but inflate the counts: `c30 k08`
("Lise" in a quoted list, asserted answer Mary) and `srv30_20q n01`
(Nesvitski). One borderline pass (`srv30 k03`) becomes a loss under the strict
reading. Corrected totals: **c30 6/10, srv30 5/10, 20Q 4/20**; corrected loss
split **0 (a) / 0 (b) / 25 (c) / 0 (d)**. The harness errors are gone; every
remaining loss is the model.

The gate is met exactly: the two (b) losses (`k02`, `r01`) are ≥2, and there
are zero (d) losses in the audited runs, so the correction is the quote-verified
adjudication table in `scripts/qa_audit_500k.py`, applied to the same raw
outputs without a GPU; the shipped regex is unchanged (the blanket fold was
rejected). The correction does not raise the headline: the 6/6 tie becomes 6/5
(one borderline cell), and the 20Q stays 4/20 with two identities swapped.

## 7. What the harness does not measure

- **Flat softmax:** measured by `attn_geometry.txt` on real `c30` Q/K/V
  [M]: layer 23, 64 queries, 498,971 far keys, top-1 p 3.5%, top-10 mass
  10.4%, top-1 margin 0.410, `H` 0.50, top-1 flip 42% under σ=0.2723. That is
  a diffuse attention distribution. It is not measured by the QA score.
- **q4 error growth with N:** σ=0.2723 is measured at 16K
  (`qk-cap/kv_error.txt`) and imported into the 500K geometry
  (`quality_500k_q4noise.py` line 38). The 5.34% first-order / 7.43% MC is a
  projection over the real 500K p_i/V_i, not a 500K q4-vs-f32 measurement
  [P]. To make it [M], build an f32 (or high-precision) K/V reference for one
  layer at 500K and measure the score error directly. The §8 bullet in
  `docs/quality-500k.md` now says "the projected first-order error does not
  grow", not "q4 does not grow".
- **Uniform 500K retrieval:** the k-set is all in the first 3.2%; the 20Q has
  20 points and a U-shaped pass pattern. Neither is a position-stratified
  curve. The 6/10 is a primacy-zone score, not a 500K-wide score.

## 8. Next

1. **Freeze a binary and stamp it.** Add the `serve-500k.exe` SHA-256, build
   time, `--effort`, `--think-budget`, `--fast1`/`--fused` and sampler to the
   transcript header. Re-run `q16d3`, `q16d5`, `c30`, `srv30` on that one
   binary; until then no cross-length delta is attributable to KV.
2. **3 seeds × 30Q, report mean and range**, not one count. The observed
   seed range is 6-8/10 on the same checkpoint; a 1-point claim needs at
   least 3 seeds and a paired comparison.
3. **Position-stratified fixture (60Q):** 20 needles at 0-10%, 20 at 40-60%,
   20 at 90-100%, each with the same answer type; score the curve, not one
   aggregate. The current 20Q already suggests primacy+recency.
4. **Measure σ_q4 at 500K** on layer 23 with an f32 reference, or run the
   q4-vs-f32 score error on a 500K qdump; then the "does q4 grow" question
   becomes [M] instead of [P].
5. **Scorer:** add an assertion-aware pass (expected entity in the final
   sentence, or after "answer is") and a stutter-aware `none_of` only; do not
   ship the blanket stutter fold (it creates `c30 k01`). The two false passes
   (`k08`, `n01`) are more damaging than the two false fails because they
   hide model errors.
6. **Keep the checkpoint guard** and add the binary hash; the srv31/srv128
   chunk images are the only (d) events and they are already caught.

## 10-line summary

1. Truncation: none in the audited runs; `max_keys` = ctx + longest question
   + 320 + 32 = 500,386 (k-set) / 500,390 (20Q); 0/70 end_pos exceed it [M/A].
2. Answers present: 30/30 passages verbatim; `prompt-500k.ids` = 499,995;
   (a) = 0 [M].
3. Machine scores: c30 6/10, srv30 6/10, 20Q 4/20 [M].
4. Adjudicated: c30 6/10, srv30 5/10, 20Q 4/20; the 6/6 tie is three scoring
   errors cancelling, not an answer-level tie [M hand-adjudicated].
5. Loss split: 24 machine loss-events = 0 (a) / 2 (b: k02, r01) / 22 (c) /
   0 (d), plus 2 machine false passes (c30 k08, n01) [M].
6. The 16K 10/10 is not reproducible: same q16d3 = 6/10 on current binaries,
   8/10 with effort high; q16d5 = 7/6/7 across seeds [M].
7. Same absolute passage positions (2,971-15,433), different distance to the
   query (530-13,356 at 16K vs 484,562-496,967 at 500K): the k-set is a
   primacy-zone test, not a 500K-wide test [M/A].
8. "Flat softmax" is [M] geometry (p1 3.5%, top-10 10.4%, 42% top-1 flips);
   "q4 does not grow with N" is [P] (σ imported from 16K), not measured at
   500K [M/P].
9. Corrected score: 6/10, 5/10, 4/20; no better-model claim, and the 16K
   product gate is currently 6-8/10, not 10/10 [M].
10. Next: freeze/stamp one binary, 3 seeds × 30Q, 60Q position-stratified,
    f32 layer-23 reference for σ_q4(500K), assertion-aware scorer [A].
