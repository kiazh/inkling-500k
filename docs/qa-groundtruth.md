# Ground-truth Q&A for the 500K War and Peace prompt

Status: built and mechanically verified on 2026-11-29. CPU only; no model
inference and no GPU work.

Artifacts:

- `fixtures/qa-groundtruth-500k.json` -- 20 questions, each with verbatim
  supporting passage(s), character offset, document depth and exact token
  position.
- `fixtures/qa-gt16k.json` and `fixtures/qa-gt16k.tsv` -- 10-question sibling
  for the first 16,384-token prefix (`unb16`).  Every passage and token
  position is inside the bound.
- `scripts/qa-groundtruth.py` -- scorer, verifier and `--self-test` for both
  sets.  Use `--fixture` to select one.
- `scripts/build-qa-groundtruth.py` -- regenerates the 20-question fixture.
- `scripts/build-qa-gt16k.py` -- regenerates the 16K fixture and TSV.
- This document.

## Why this set exists

The 500K server test used four ad-hoc questions and a human judgement of
whether an answer "sounded right". `fixtures/questions-500k.json` is a
different instrument: it splices 18 synthetic facts into the novel at
5/25/50/75/95% depth and asks where they are. That measures needle retrieval,
not reading comprehension of the actual document.

This set asks about the novel that is actually in `fixtures/prompt-500k.txt`.
Every expected answer is supported by a passage copied byte-for-byte from that
file, and the expected answer string or rubric is checked against the passage
by `--verify`. A question without a verified passage is not in the set.

## What the prompt actually contains

`fixtures/prompt-500k.txt` is 1,907,817 ASCII characters and 499,995 tokens
(Project Gutenberg #2600, Louise and Aylmer Maude translation). It contains
**Books One through Ten** and stops in the middle of Book Ten, in the scene
where Princess Mary is at the window after her father's funeral, followed by
the summary instruction:

> Write a detailed, accurate summary of the document above. Include the main
> characters, the setting, and the central events.

Consequences for the question set:

- The battle of Borodino, Prince Andrew's death, the epilogue, and the
  Pierre/Natasha and Nikolai/Marya marriages are **not in the prompt**.
  Questions about them would test memory of the novel, not reading of the
  document, so they are excluded.
- The last usable passage is at 99.96% depth. One question (n02) is deliberately
  placed there, so the set exercises the far end of the context rather than
  clustering in the first half.
- Depth coverage is 0.71% to 99.96%; token positions are exact prefix counts
  from `llama-tokenize`, not character estimates.

At 16K only the first 16,384 tokens (62,248 characters, about 3.3% of the
prompt) are in context. The 20-question set is therefore invalid for `unb16`:
almost every question is outside the prefix, so its failures say nothing about
the model. Use the 16K sibling below instead.

## The 16K sibling set (`unb16`)

`fixtures/qa-gt16k.json` and `.tsv` contain 10 questions whose supporting
passages lie entirely within the first 16,384 tokens. The boundary was
verified two ways: detokenizing the first 16,384 ids from
`fixtures/prompt-500k.ids` yields exactly `prompt[:62248]`, and tokenizing that
62,248-character prefix yields exactly 16,384 tokens. The last passage ends at
token 15,854, so there is no boundary-edge ambiguity.

| id | category | question | answer | tokens | depth |
|---|---|---|---|---|---|
| k01 | named-action | Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya? | Anna Pavlovna Scherer | 3,993-4,083 | 0.79% |
| k02 | named-action | Who fetched the little princess's workbag at Anna Pavlovna's soiree? | Prince Hippolyte | 7,609-7,745 | 1.53% |
| k03 | place | In which city was Count Bezukhov dying? | Moscow | 5,645-5,678 | 1.12% |
| k04 | place | In which city did Anna Pavlovna's opening soiree take place? | Petersburg | 4,558-4,604 | 0.90% |
| k05 | numeric | How much did Anatole cost Prince Vasili each year? | 40,000 rubles | 4,084-4,195 | 0.81% |
| k06 | numeric | How old was Pierre when he returned to Moscow from abroad? | twenty | 15,393-15,433 | 3.07% |
| k07 | relationship | Who was the illegitimate son of Count Bezukhov? | Pierre Bezukhov | 5,589-5,792 | 1.11% |
| k08 | relationship | Who was Prince Andrew Bolkonski's wife? | Lise (the little princess) | 8,724-8,998 | 1.76% |
| k09 | named-action | Who told the story of the Duc d'Enghien at Anna Pavlovna's soiree? | the Vicomte de Mortemart | 2,971-3,028; 8,093-8,219 | 0.59% |
| k10 | summary | Summarize the conversation between Prince Andrew and Pierre in Andrew's study. | Andrew asks Pierre about his career choice; Pierre has not decided. Pierre criticizes the war against Napoleon, and Andrew says he is going because the life he is leading here does not suit him. | 15,072-15,854 | 3.00% |

Category counts: 3 named-action, 2 place, 2 numeric, 2 relationship, 1 summary.

Memorisation risk is recorded per question in the fixture. Low: k02 (workbag),
k05 (40,000 roubles), k06 (age twenty), k09 (Vicomte de Mortemart). Medium:
k01, k03, k04, k10. High: k07 (Pierre's illegitimacy) and k08 (Lise as
Andrew's wife), because both are central family facts a model could know from
the novel. They are marked rather than dropped because the prefix states them
outright; the low-risk questions are the stronger 16K evidence.

The prefix is Book One chapters I-VI and the start of VII. Natasha, the Rostov
name day, Bald Hills, Otradnoe, Austerlitz, Borodino and the epilogue are not in
it, so no question asks about them. The two setting questions use Moscow (where
Count Bezukhov is dying) and Petersburg (the soiree); the political talk also
names Paris, Genoa, Lucca, France, Austria and Russia, but only in passing. The
two numeric facts worth asking are Anatole's 40,000-rouble annual cost and
Pierre's return at age twenty; the text also says the company split into three
groups, but that is a decorative count, not a fact worth a gate.

Verification:

```powershell
python scripts/qa-groundtruth.py `
  --fixture fixtures/qa-gt16k.json `
  --verify `
  --tokenizer build\llama-b12810-xkv\build-vulkan\bin\llama-tokenize.exe
```

The verifier prints `token bound: start < 16,384; passage end <= 16,384` and
fails if any passage starts at or after 16,384, ends after 16,384, or if the
stored `token_pos`/`token_end` disagree with a fresh prefix count. Current
result: `VERIFY OK`, all 10 questions, all passages inside the bound.

Score a 16K transcript with:

```powershell
python scripts/qa-groundtruth.py `
  --fixture fixtures/qa-gt16k.json `
  --transcript results/raw/serve-500k/qa-gt16k.md `
  --gate 10
```

The default fixture remains the 20-question 500K set, so `--fixture` is
required for the 16K gate. `fixtures/qa-gt16k.tsv` is the compact
`id/category/question/answer/token_pos/depth` view for harnesses that do not
read JSON.

The 16K set is deliberately small and early-book. It tests whether the model
read the prefix rather than reciting the novel; it cannot test retrieval at
depth. The 20-question set remains the long-context gate.


## The 20 questions

Answers below are the canonical answers; the fixture also stores the distractor
rules and the exact `answer_rule`. Name aliases and the number-word parser live
in the scorer. Depth and token position are for the first supporting passage.

| id | category | question | answer | depth | token |
|---|---|---|---|---|---|
| n01 | named-action | Who agreed to be Dolokhov's second in his duel with Pierre Bezukhov? | Nikolai (Nicholas) Rostov | 42.32% | 213,343 |
| n02 | named-action | Who comes to Princess Mary in a black dress and weepers and kisses her head? | Mademoiselle Bourienne | 99.96% | 499,806 |
| n03 | named-action | Who had hung the little gold icon round Prince Andrew's neck? | Princess Mary | 39.78% | 200,300 |
| n04 | named-action | Who finally caught the old wolf after Karay failed to hold it? | Daniel | 68.78% | 344,822 |
| n05 | named-action | Who intercepted Anatole's note to Natasha and locked Natasha in her room? | Marya Dmitrievna (Akhrosimova) | 80.77% | 405,861 |
| p01 | place | In which place did Pierre and Dolokhov fight their duel? | Sokolniki (forest) | 42.38% | 213,662 |
| p02 | place | On which street was the Rostovs' Moscow house? | Povarskaya Street | 4.50% | 22,655 |
| p03 | place | What was the name of the Rostovs' country estate where Prince Andrew visited Count Ilya Rostov in 1809? | Otradnoe | 57.06% | 287,414 |
| p04 | place | What was the name of Prince Nicholas Bolkonski's country estate? | Bald Hills | 11.47% | 58,130 |
| p05 | place | At which post station was Pierre stranded on his way to Petersburg after the duel? | Torzhok | 46.83% | 236,497 |
| num01 | numeric | How many children had Countess Rostova had? | twelve | 4.52% | 22,724 |
| num02 | numeric | How old was Natasha when her mother said, "At your age I was married"? | sixteen | 61.43% | 308,129 |
| num03 | numeric | How many days after the little princess's death was she buried? | three | 44.36% | 223,676 |
| num04 | numeric | How much did Nicholas Rostov owe Dolokhov after the card game? | 43,000 rubles | 46.02% | 232,183 |
| r01 | relationship | Which of the Rostov daughters was the elder? | Vera | 5.56% | 28,042 |
| r02 | relationship | What was Sonya's relationship to the Rostov family? | She was the count's niece (Natasha's cousin). | 5.10% | 25,710 |
| r03 | relationship | Which of Prince Vasili Kuragin's sons was the younger? | Anatole | 0.71% | 3,564 |
| s01 | summary | Summarize what happens to Prince Andrew at the battle of Austerlitz. | Andrew seizes the standard and leads the battalion forward; he is hit and falls, sees the lofty sky, and Napoleon later looks down at him. | 37.93% | 191,134 |
| s02 | summary | Summarize the duel between Pierre and Dolokhov and its immediate cause. | Pierre challenges Dolokhov after an insult and suspicion of Helene's guilt; they fight with pistols at Sokolniki, and Pierre wounds Dolokhov. | 42.31% | 213,279 |
| s03 | summary | Summarize the Natasha-Anatole episode: how they meet, what they plan, and why it fails. | Natasha meets Anatole at the opera; he sends her a letter and they plan to elope, but Marya Dmitrievna stops it and Anatole is already married. | 76.65% | 384,789 |

Category counts: 5 named-action, 5 place, 4 numeric, 3 relationship, 3 summary.

## How the questions were chosen

1. **Passage first, question second.** Candidate events were located in the
   prompt, then a question was written only if a contiguous passage stated the
   answer explicitly. The excerpt had to be copy-pasteable from the file.
2. **Unique anchor.** The builder requires each start marker to occur exactly
   once. If a name or phrase was too common, a longer anchor was used. The
   builder aborts rather than guessing an offset.
3. **The answer must be in the passage.** `--verify` re-parses the stored
   passage and requires every keyword group or numeric value to be present.
   The only exception is a relation that is explicitly derivable from the
   passage: Sonya is called the count's niece, which makes her Natasha's
   cousin; Anatole is called "your youngest" to Prince Vasili, whose other son
   is Hippolyte.
4. **Stratify by type and position.** The set spans 0.71% to 99.96% depth.
   There is at least one question in each of the early, middle and late parts
   of the document, including one in the final 1,000 characters.
5. **Prefer low-salience specifics.** The set asks for the second, the
   mourner who appears at the very end, the icon, the huntsman who finally
   takes the wolf, the person who intercepts the note, the post station, the
   exact debt, and the exact numbers and ages. These are less likely to be
   recalled from a summary of the novel than "who wins at Austerlitz" or "who
   marries Natasha".

Examples of candidates that were rejected:

- "Who wrote War and Peace?" -- author knowledge, not document reading.
- "Was Prince Andrew wounded at Borodino?" -- the prompt stops before the
  battle of Borodino; a model could answer from memory and never read the
  document.
- "Who does Pierre marry?" -- the epilogue is absent.
- "What is the opening sentence?" -- pure verbatim recall, not comprehension.
- "How many guns were at Borodino?" -- not stated in the prompt.
- "Who is the old prince?" -- ambiguous between several old princes.

## Did this avoid extractive bias?

Partly. Ten of the twenty questions have a one-word or short-phrase answer
(five named-action, five place). That is deliberate: short answers are the only
ones that can be scored exactly without a judge, so they form a hard floor.
The other ten are the counterweight:

- Four numeric questions require an exact count, age, duration or amount. One
  of them (num01) is elliptical in the source ("she had had twelve") and needs
  the surrounding sentence to resolve.
- Three relationship questions require family structure and birth order, not
  a string lookup: the elder daughter, the count's niece, the younger son.
- Three summary questions use conjunctive rubrics rather than exact strings.
  A one-line "it is about war and peace" fails because it lacks the required
  specific elements. A good answer must combine several facts from different
  parts of the episode.

The set is still biased toward facts that survive tokenisation and keyword
matching. A model that copies a nearby sentence can pass a named-action
question without understanding it. The summary rubrics reduce that risk but do
not eliminate it; see the limitations below.

**Memorisation remains the largest caveat.** War and Peace is a public-domain
novel and is almost certainly in the model's pretraining data. Low-salience
details (Daniel, Bourienne, Torzhok, the icon, the 43,000-rouble debt) make
memorisation less likely than questions about Austerlitz or Napoleon, but they
do not make it impossible. The only clean control is a document the model has
never seen; this set is the best available control for the real prompt, not a
contamination-free benchmark.

## Verification

Run:

```powershell
python scripts/qa-groundtruth.py --verify
```

This checks, for every question:

- the prompt length matches the fixture;
- every passage is byte-for-byte identical to
  `prompt[offset : offset + len(passage)]`;
- every keyword group or numeric answer is present in the supporting
  passage(s);
- the recorded depth equals `offset / len(prompt)`;
- IDs are unique, the schema fields are present, and token positions are in
  range.

For exact token positions, pass the tokenizer:

```powershell
python scripts/qa-groundtruth.py --verify `
  --tokenizer build\llama-b12810-xkv\build-vulkan\bin\llama-tokenize.exe
```

That recomputes the prefix token count for all 20 primary offsets and requires
an exact match. The current fixture was built this way; observed result:

```text
VERIFY OK: every passage is verbatim; every answer is supported;
positions and depths are consistent.
```

`scripts/build-qa-groundtruth.py` is the generator. It uses unique start/end
markers, copies the passage, computes the depth and token position, and writes
the JSON. Re-run it after changing the prompt; never hand-edit offsets.

## Scoring a transcript

The scorer accepts three transcript formats and auto-detects them:

1. **Markdown** in the style of the existing serve-500k transcripts:

   ````markdown
   ## n04 - Who finally caught the old wolf after Karay failed to hold it?

   ```
   Daniel caught the wolf.
   ```
   ````

2. **TSV**, one answer per line:

   ```text
   n04	Daniel caught the wolf.
   ```

3. **JSONL**:

   ```json
   {"id": "n04", "answer": "Daniel caught the wolf."}
   ```

Exact command for a full 20-question transcript:

```powershell
python scripts/qa-groundtruth.py `
  --transcript results/raw/serve-500k/qa-groundtruth.md `
  --gate 20
```

Write the transcript to that path (or substitute your own). The headings must
use the IDs from the table above (`n01` ... `s03`); a transcript that still uses
the old `q_pierre` IDs will score 0/20 because none of the IDs match. The
default fixture is the 20-question set. For the 16K sibling, add
`--fixture fixtures/qa-gt16k.json --gate 10` and use the `k01` ... `k10` IDs.

For a TSV or JSONL file, use `--answers` (or `--transcript`; both are accepted):

```powershell
python scripts/qa-groundtruth.py `
  --answers results/raw/serve-500k/qa-groundtruth.tsv `
  --gate 20
```

Output is one line per question with `PASS`/`FAIL` and the missing or forbidden
terms, followed by:

```text
score: 20/20  gate: 20  PASS
```

Exit code is 0 only when the number of passes is at least `--gate`. The default
gate is all questions, so a full run must be 20/20 to pass. Use a lower gate
only for a deliberately partial run, and report it as partial. `--json` emits a
machine-readable summary. A single answer can be checked with:

```powershell
python scripts/qa-groundtruth.py --id n04 --answer "Daniel"
```

### Self-test

```powershell
python scripts/qa-groundtruth.py --self-test
```

The self-test covers both fixtures. The 500K block has 68 answer cases plus one
negated role-swap probe; the 16K block has 31 answer cases plus two
out-of-prefix probes. It covers known-good answers, known-bad answers, truncated
strings, negated distractors, alias forms (`André`, `Pyotr`, `Maria`), number
words, and partial summary rubrics. Current result:

```text
self-test 500K: 68 cases, 0 mismatches
false-positive probe (role-swapped, negated): FAIL
self-test 16K: 31 cases, 0 mismatches
16K false-positive probe (later-novel character): FAIL
16K false-positive probe (out-of-prefix estate): FAIL
self-test total: 102 cases, 0 mismatches
```

The two 16K probes are the point of the sibling set: `Natasha Rostova` for
Prince Andrew's wife, and `Bald Hills` for where Count Bezukhov is dying. Both
are plausible only from later text or general knowledge, and both must fail.

## Scorer rules

- **Normalisation.** Unicode NFKD, accents stripped, lowercased, typographic
  quotes and dashes folded, whitespace collapsed. Matching is whole-word:
  `Rostov` does not match `Rostova`, and `Princess Mar` does not match
  `Princess Mary`.
- **Name aliases.** A closed table maps common Russian/French/English forms:
  `Andrei`/`André` -> `Andrew`; `Pyotr`/`Peter` -> `Pierre`;
  `Nikolai`/`Nikolay` -> `Nicholas`; `Maria` -> `Mary`; `Liza` -> `Lise`;
  `Sofia` -> `Sonya`; `Danilo` -> `Daniel`; `Annette` -> `Anna Pavlovna`;
  `Dolokhoff` -> `Dolokhov`; `Bezukov` -> `Bezukhov`; and similar.
- **Numbers.** Digits and English number words are parsed:
  `43,000`, `forty-three thousand`, and `forty three thousand` all yield
  43000. Ordinals are not parsed, because "Dolokhov's second" is a person, not
  the number 2. Extra numbers in an answer are ignored.
- **Negated distractors.** `none_of` terms fail an answer only when they occur
  without negation. The scorer recognises `not`, `never`, `no`, `without`,
  `cannot`, contractions, `rather than`/`instead of`, `not X but Y`, and
  auxiliary negation immediately after the term (`Nesvitski was not ...`).
  Thus `It was not Nesvitski, but Rostov` passes the Rostov question, while
  `Nesvitski was Dolokhov's second` fails it.
- **Rubrics.** Each group in `all_of` is conjunctive. Every group must match at
  least one alternative, and all groups must be present. A partial summary
  fails. There is no partial credit in the gate; the per-question output shows
  which groups were missed.
- **Source verification is not answer scoring.** The verifier checks the
  supporting passages without applying answer-side negation. A novel passage
  can legitimately contain "he would take no part" or "I don't speak of
  Anatole"; those are not model answers.

`none_of` is deliberately sparse. A source passage can mention the other
second, the other place, or the wrong suitor for contrast; over-forbidding
would reject correct answers that explain the contrast. The self-test includes
both a plain distractor failure and a negated-distractor pass.

## What the scorer cannot catch

This is a lexical gate, not a judge. Known gaps:

1. **Role inversion with all keywords present.** "At Austerlitz Andrew
   watched as Napoleon seized the standard; Napoleon was wounded and saw the
   sky" contains every required term and would pass, although the actions are
   attributed to the wrong person. The scorer checks presence, not grammatical
   subject.
2. **Relational inversion.** "At the opera Natasha and Anatole planned to
   elope after his letter; Marya Dmitrievna helped them and Sonya stopped it;
   Anatole was already married" contains all seven rubric groups and would
   pass, even though the roles are reversed.
3. **Keyword salad.** A list of the required words in a non-answer sentence can
   pass. The summary rubrics are recall-oriented; they do not prove that the
   model constructed a correct causal chain.
4. **Negation is heuristic.** Long-distance negation, double negatives,
   negation inside a relative clause, and quantifier `no` ("no one") can be
   misread. The scorer handles the forms in the self-test, not English
   negation in general.
5. **Alias coverage is closed.** An unusual transliteration or an epithet
   ("the little princess" for Lise) can fail even when the answer is correct.
   Add aliases deliberately, with a self-test case.
6. **Numbers lack units.** The numeric questions accept a bare correct value.
   "43,000 kopecks" passes the rouble question because 43000 is present.
   Extra numbers are ignored, so a correct number in a wrong context can pass.
7. **Correct paraphrases can fail.** A summary that says "affair of honour"
   without "duel", or "he spirited her away" without one of the listed
   elopement phrases, may fail. The synonym lists reduce this but cannot cover
   every phrasing.
8. **Rubrics can be gamed.** A model that has seen the rubric could emit the
   keywords without reading the passage. The set does not defend against an
   adversary who knows the answer key.
9. **Translation dependence.** The passages and answers are tied to the Maude
   translation. A model quoting a different translation may use different
   names or wording.
10. **Memorisation.** As above: the novel is famous. The low-salience choices
    help, but they do not prove that the model read the prompt.
11. **Depth is not uniform.** There is one question at 99.96% and no question
    in the 81-99% band. The set proves far-end access but is not a uniform
    depth curve; use the synthetic needle set for a depth sweep.
12. **The gate is binary per question.** A mostly correct answer with one
    missing required element fails. That is intentional for a gate, but it
    means the score understates partial understanding.
13. **The 16K set is a prefix test, not a long-context test.** All ten
    questions live in the first 16,384 tokens. Passing it proves the model read
    the opening, not that it can retrieve at 500K. The famous opening is also
    more exposed to memorisation than the low-salience details in the 20K set;
    the 16K probes reject Natasha and Bald Hills, but a model could still know
    the workbag, the 40,000 roubles or the Vicomte de Mortemart from
    pretraining.

Use the set as a regression gate and a floor, not as a claim of comprehension.
When a transcript fails, read the answer and the supporting passage; the
scorer's missing/forbidden list is a pointer, not a verdict.

## Reproducing the fixture

```powershell
python scripts/build-qa-groundtruth.py
python scripts/qa-groundtruth.py --verify `
  --tokenizer build\llama-b12810-xkv\build-vulkan\bin\llama-tokenize.exe
python scripts/build-qa-gt16k.py
python scripts/qa-groundtruth.py `
  --fixture fixtures/qa-gt16k.json `
  --verify `
  --tokenizer build\llama-b12810-xkv\build-vulkan\bin\llama-tokenize.exe
python scripts/qa-groundtruth.py --self-test
```

The builders check that every start marker is unique and that every end marker
follows it; the 16K builder also refuses any passage that ends after character
62,248 or token 16,384. If the prompt changes, rebuild; do not patch offsets by
hand.

## Files and ownership

- `fixtures/qa-groundtruth-500k.json` -- the 20-question answer key and
  passages.
- `fixtures/qa-gt16k.json`, `fixtures/qa-gt16k.tsv` -- the 10-question 16K
  sibling.
- `scripts/qa-groundtruth.py` -- scoring, verification, self-test for both
  fixtures.
- `scripts/build-qa-groundtruth.py` -- 20-question fixture generator.
- `scripts/build-qa-gt16k.py` -- 16K fixture and TSV generator.
- `docs/qa-groundtruth.md` -- this document.

No GPU was used. No model inference was run. The only executable dependency
for exact token positions is the existing CPU `llama-tokenize` binary and the
existing GGUF; `--verify` without `--tokenizer` does not need either, but the
16K set still checks its stored `token_pos`/`token_end` against the 16,384
bound.
