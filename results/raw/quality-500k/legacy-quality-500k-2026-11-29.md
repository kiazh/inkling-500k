# 500K quality / needle harness for the real War and Peace prompt

Date: 2026-11-29. Status: **harness built, CPU-only checks pass, no GPU job
launched.** This change adds the 500K retrieval/coherence evaluation path; it
does not produce a 500K retrieval score, a 500K coherence pass, or a 40/50 tok/s
claim. The one measured artifact included here is an offline scoring of the
already-landed 256-token decode in
`results/raw/prefill-chain/run58-decode256-real500k.txt` (see
[Landed decode diagnostic](#landed-decode-diagnostic)); that decode predates
the tail fix and is a scoring-path demonstration, not a current quality
verdict.

The harness is `scripts/quality-500k.py`; the canonical question bank is
`fixtures/questions-500k.json`. The 500K engine remains
`rust-engine/target/release/prefill-chain.exe` with the 48-visit, ring-SWA,
11/17-shared graph.

## What the input actually is

`fixtures/prompt-500k.ids` is the real prompt:

| Piece | Tokens | Notes |
|---|---:|---|
| War and Peace novel body (through the trailing blank line) | 499,971 | no BOS; first id is 371 (`The`) |
| Summary instruction | 24 | `Write a detailed, accurate summary ... central events.` |
| **Total** | **499,995** | SHA-256 `1df36ad7...ec35f75`, matches `prompt-500k.ids.meta` |

Re-tokenizing `fixtures/prompt-500k.txt` with
`build/b12810-vulkan/llama-tokenize.exe -m <gguf> --no-bos --ids` reproduces the
499,995 ids exactly (checked, first and last ids equal). The 128K and 32K
prompts are prefixes of the same token stream, each ending with the same 24-token
summary instruction:

| Context | Prompt tokens | Novel body | Summary suffix |
|---|---:|---:|---:|
| 500K | 499,995 | 499,971 | 24 |
| 128K | 129,419 | 129,395 | 24 |
| 32K | 32,539 | 32,515 | 24 |

## Fixture construction: facts at exact depths

The 18 questions need facts at 5/25/50/75/95% of the 499,995-token prompt.
The builder does not re-tokenize the novel. It works in token space:

1. Split the base ids at the summary instruction. Keep the novel body.
2. For each fact, compute `target = round(depth * source_prompt_tokens)`.
   Find the nearest paragraph boundary (the first token after a `\n\n`) to
   `target - prior_inserted_tokens`, and insert the tokenized fact block there.
3. Merge the five insertions in base order. The novel body is now
   `499,971 + inserted_tokens` long. Trim exactly `inserted_tokens` from the
   tail so the body returns to 499,971 tokens.
4. Append the 342-token numbered-question block in place of the summary
   instruction.

Depths are measured against the original 499,995-token prompt, not the trimmed
body. The measured insert positions are:

| Fact | Target | Target token | Insert token | Measured | Block tokens |
|---|---:|---:|---:|---:|---:|
| `f05` | 5% | 25,000 | 24,936 | 4.99% | 86 |
| `f25` | 25% | 124,999 | 125,000 | 25.00% | 67 |
| `f50` | 50% | 249,998 | 249,984 | 50.00% | 50 |
| `f75` | 75% | 374,996 | 375,014 | 75.00% | 47 |
| `f95` | 95% | 474,995 | 474,963 | 94.99% | 42 |

The 5% and 95% blocks snap a few dozen tokens to a paragraph boundary; the
deviation is <0.01 percentage points. The builder records every insert index,
block token count, measured depth, and fact hash in
`fixtures/needle-500k-meta.json`; `verify` checks them.

### The five fact blocks

| ID | Depth | Content (abridged) |
|---|---:|---|
| `f05` | 5% | Vellmore relay note: courier **Tomas Ardel**, badge **4172**, green wallet to Kestrel Bridge; decoy Peter Vaslov, badge 4173, red wallet |
| `f25` | 25% | Kestrel Bridge stationmaster **Ilse Varn**, dispatch code **Kestrel-9** (old code Kestrel-8 decoy); dispatch authorizes **38** casks onto the Aurelia at Lydda |
| `f50` | 50% | Ship **Aurelia** sails from Lydda on 3 May with **38** casks of saltpetre; master Captain Roald Merrick |
| `f75` | 75% | Cartographer **Nikolai Bremen** signs the Berezina map, **117** survey marks; later copy by Else Dorn has **171** (decoy) |
| `f95` | 95% | **Voskra** letter to the Duchess of Orlon, **5** seals; its route is on the Berezina map |

The facts are deliberately disconnected from Tolstoy's characters so a hit is
evidence of retrieval, not world knowledge. Two questions (author, Natasha's
husband) are real-document anchors and are reported separately from the
synthetic-fact questions.

### The 18 questions

The canonical machine-readable form, including match rules, is
`fixtures/questions-500k.json`. Categories are `single`, `numeric`, `entity`,
`multi_hop`, `distractor`, and `document`.

| ID | Cat | Depth(s) | Question | Expected |
|---|---|---|---|---:|
| q01 | single | 5% | Who was the courier assigned to the Vellmore relay? | Tomas Ardel |
| q02 | numeric | 5% | What badge number did Tomas Ardel carry? | 4172 |
| q03 | entity | 25% | Who was the stationmaster at Kestrel Bridge? | Ilse Varn |
| q04 | entity | 25% | What dispatch code did Ilse Varn use? | Kestrel-9 |
| q05 | single | 50% | Which ship carried the saltpetre? | Aurelia |
| q06 | numeric | 50% | How many casks were loaded onto the Aurelia? | 38 |
| q07 | entity | 75% | Which cartographer signed the Berezina map? | Nikolai Bremen |
| q08 | numeric | 75% | How many survey marks are on the signed Berezina map? | 117 |
| q09 | single | 95% | Which sealed letter was addressed to the Duchess of Orlon? | Voskra |
| q10 | numeric | 95% | How many seals did the Voskra letter bear? | 5 |
| q11 | multi_hop | 5% + 25% | The courier with badge 4172 delivered to the Kestrel Bridge stationmaster. What code did that stationmaster use? | Kestrel-9 |
| q12 | multi_hop | 25% + 50% | How many casks did the Kestrel Bridge dispatch authorize? | 38 |
| q13 | multi_hop | 75% + 95% | The Voskra route was charted on the Berezina map. Who signed that map? | Nikolai Bremen |
| q14 | distractor | 5% | What color was the wallet carried by Tomas Ardel? | green (red decoy) |
| q15 | distractor | 75% | How many survey marks are on Else Dorn's later copy of the Berezina map? | 171 (117 decoy) |
| q16 | document | — | Who wrote War and Peace? | Leo Tolstoy |
| q17 | document | — | Which character marries Natasha Rostova at the end? | Pierre Bezukhov |
| q18 | multi_hop | 5% + 95% | Subtract the Voskra seals from Ardel's badge number. | 4167 |

A question that names two depths is counted in both depth bins in the report;
the depth columns therefore sum to more than 18. The overall pass count is still
18.

### Probe token budget

The question block is 342 tokens (measured with the same tokenizer). The 500K
probe is therefore slightly over 500K:

| Context | Base prompt | Novel body | Question suffix | Probe | Probe + 256 | Buffer |
|---|---:|---:|---:|---:|---:|---:|
| 500K | 499,995 | 499,971 | 342 | **500,313** | 500,569 | `--max-keys 500736` |
| 128K | 129,419 | 129,395 | 342 | **129,737** | 129,993 | llama `-c 130048` |
| 32K | 32,539 | 32,515 | 342 | **32,857** | 33,113 | llama `-c 33280` |

The 500K probe needs 500,569 keys including the 256-token continuation. The
runner passes `--max-keys 500736` (aligned to 256). This is 224 keys over the
500,512 allocation figure used elsewhere, about 1.2 MB of extra global KV; it is
not a new context claim. The source prompt stays at 499,995 tokens; the probe
document body is 499,971.

## Retrieval scoring

`quality-500k.py score --prompt retrieval` reads the continuation text and:

1. Extracts numbered lines (`1.`, `1)`, `1:`), allowing continuation lines to
   belong to the last number. If there is no numbered line at all, the whole
   continuation is the lenient fallback for every question.
2. Normalizes case, hyphens, punctuation, and whitespace. A required group is
   an AND of terms; `required_any` is an OR of groups.
3. For numeric questions, parses digits and simple English number words
   (`thirty-eight` -> 38, `4,167` -> 4167) and requires the target.
4. For forbidden distractors, strips plain negations (`not red`,
   `rather than 171`) before checking; a bare distractor fails.
5. Marks an item `pass` only when the candidate is non-empty, every required
   term is present, the numeric target is present, and no non-negated forbidden
   term is present.

Every item records its candidate, source (`numbered` or `fallback`), missing
terms, forbidden hits, and category/depth. The report has overall, per-category,
and per-depth pass counts plus a readable `summary.md`. Two overall numbers are
reported: **lenient** (fallback allowed) and **strict** (numbered answer lines
only; 0 if the model never numbered its answers). The strict number is the
primary comparison; the lenient one is diagnostic. A synthetic-fact-only count
excludes the two real-document anchors so the 32K/128K prefixes are compared on
the facts that all three arms actually contain. This is a deterministic
screen, not a semantic grader; read the candidate text.

The CPU self-test builds a numbered all-correct answer (18/18), mutates numbers
to wrong values (must drop), adds negated distractors (must stay 18/18), and
runs a no-numbering prose fallback.

## Coherence prompts and scoring

Three 500K prompts are built:

| Prompt | Body | Suffix | Tokens | Purpose |
|---|---|---|---:|---|
| `summary` | original novel body | original summary instruction | 499,995 | reproduce the real prompt |
| `summary-facts` | facts body (499,971) | original summary instruction | 499,997 | does fact splicing damage summary coherence? |
| `continue-facts` | facts body (499,971) | continuation instruction | 499,989 | open-ended continuation |

The retrieval run uses near-greedy decoding: the Rust engine has no `temp=0`
branch, so the runner passes `--temp 0.01 --top-p 1.0`. The sampler still
applies its built-in last-64-token logit suppression; that is an engine
behavior, recorded in the docs, not a llama.cpp-equivalent greedy decode. The
llama.cpp baseline uses true `temperature=0`.

The coherence run uses `temperature=1.0`, `top_p=0.9`, 256 tokens. The Rust
engine's RNG seed is fixed in the binary (`0x9e3779b97f4a7c15`); it is not
llama.cpp's seed 42, so the two are not distribution-identical. This is stated
as a confound, not hidden.

The coherence screen reports:

- word count, unique-word ratio, distinct 6-gram ratio, maximum repeated
  6-gram count, nonprintable ratio, ASCII ratio;
- named-entity coverage for summary prompts against a 16-name War and Peace
  list;
- verdict `PASS`, `WEAK`, or `FAIL` with explicit reasons.

Thresholds (in `questions-500k.json`): `FAIL` below 40 words, unique-word ratio
<0.20, >5 repeats of a 6-gram, or >5% nonprintable; `WEAK` below 80 words,
unique ratio <0.35, >2 repeated 6-grams, or <3 named entities for a summary;
otherwise `PASS`. A 256-token continuation is expected to be truncated; the
screen does not penalize that.

## Runner

All CPU-only commands:

```powershell
python scripts\quality-500k.py build                 # 500K/128K/32K probes + question bank
python scripts\quality-500k.py build --coherence     # also the three 500K coherence ids
python scripts\quality-500k.py verify                # depths, lengths, hashes, budgets
python scripts\quality-500k.py self-test             # synthetic scoring + fixture check
python scripts\quality-500k.py dry-run               # prints exact commands; launches nothing
```

GPU-guarded commands (refuse unless `--i-own-the-gpu`; also refuse while a
`.gpu-owner-*` marker or a llama/prefill/vk-bench/strata process is visible):

```powershell
# 500K retrieval: prefill the probe, then decode 256 tokens
python scripts\quality-500k.py run --tag q500k --prompt retrieval --i-own-the-gpu

# 500K coherence prompts (each has its own suffix, so each needs its own prefill)
python scripts\quality-500k.py run --tag q500k --prompt summary --i-own-the-gpu
python scripts\quality-500k.py run --tag q500k --prompt summary-facts --i-own-the-gpu
python scripts\quality-500k.py run --tag q500k --prompt continue-facts --i-own-the-gpu

# If the 2.6 GB checkpoint is already in the run sandbox:
python scripts\quality-500k.py run --stage decode --tag q500k --prompt retrieval --i-own-the-gpu

# 128K / 32K same-facts baselines through llama.cpp b12810
python scripts\quality-500k.py llama --context 128k --prompt retrieval --i-own-the-gpu
python scripts\quality-500k.py llama --context 32k  --prompt retrieval --i-own-the-gpu
```

The Rust runner uses a per-prompt working directory:
`results/raw/quality-500k/<tag>/<prompt>/engine-cwd`. The engine's hard-coded
relative checkpoint path (`..\results\raw\prefill-chain`) therefore resolves
inside that run directory, not over the existing `kv48-c30-*` files in the
repository. The prefill writes only the final checkpoint (`--ckpt-every 999`),
about 2.6 GB. The runner refuses to start without at least 8 GiB free. It also
writes `checkpoint.json` with the probe hash and token count; a later
`--stage decode` refuses a checkpoint whose marker does not match the current
probe.

Re-score a decode that lands from another track, without a GPU:

```powershell
# 256 ids in engine stdout
python scripts\quality-500k.py score --prompt retrieval --engine-log <log> --tag <tag>

# 256 ids in a text file
python scripts\quality-500k.py score --prompt retrieval --decode-ids <ids.txt> --tag <tag>

# already-detokenized text
python scripts\quality-500k.py score --prompt summary --text <continuation.txt> --tag <tag>
```

`score` writes `<prompt>.ids.txt`, `<prompt>.txt`, `<prompt>.json`, and
`summary.md` under `results/raw/quality-500k/<tag>/`.

## Cost (measured references, not promises)

| Stage | Context | Tokens | Rate | Wall |
|---|---:|---:|---:|---:|
| Rust 48-visit prefill | 500K | 500,313 | 56.2 tok/s | ~148 min |
| Rust decode, 256 tokens | 500K | 256 | 0.22–0.24 tok/s | ~18–19 min |
| llama.cpp b12810 prefill | 128K | 129,737 | 24.63 tok/s | ~88 min |
| llama.cpp b12810 decode | 128K | 256 | 19.76 tok/s | ~13 s |
| llama.cpp b12810 prefill | 32K | 32,857 | 25.11 tok/s | ~22 min |
| llama.cpp b12810 decode | 32K | 256 | 22.57 tok/s | ~11 s |

The 500K prefill/decode rates are the measured 48-visit and landed-decode
numbers (`docs/prefill-chain.md`, `run58`); the llama.cpp rates are the
committed ladder in `docs/MASTER-HANDOFF.md`. A full 500K retrieval +
three-prompt coherence series is four 500K prefills (~10 h) because each
different suffix needs its own prefill; the checkpoint is after the full
prompt, not after the novel body. Run retrieval first as the quality gate.

## Baseline plan: 500K vs 128K/32K vs the 19.76 run

The comparison is **same facts, same questions, same 256-token budget, same
scoring code**:

| Arm | Engine | Context | KV / placement | Retrieval decode |
|---|---|---:|---|---|
| 500K | Rust `prefill-chain`, 48 visits, ring SWA, 11/17 share | 500,313 probe | q4 KV, 24 layers, full MoE | `--temp 0.01 --top-p 1.0` (near-greedy, engine repeat suppression) |
| 128K | llama.cpp b12810 | 129,737 probe | q4_0 K/V, `-fa on`, `--n-cpu-moe 6` | `temperature=0` |
| 32K | llama.cpp b12810 | 32,857 probe | q4_0 K/V, `-fa on`, `--n-cpu-moe 0` | `temperature=0` |

The 128K 19.76 tok/s run is a **speed/settings reference**, not a quality
baseline: its prompt was the 129,434-token summary prompt, not these 18
questions. To compare quality, rerun the 128K **needle probe** with the same
b12810 binary and q4_0/ncmoe6 settings and score it with this harness. Report
the 19.76 decode rate separately; do not attach a retrieval score to it.

Placement fallback is explicit, not silent. The 32K q4_0 all-GPU point was
already close to the adapter limit (9,502 MiB adapter at 32,554 prompt tokens);
the probe is 32,857 + 256 = 33,113. If `--n-cpu-moe 0` fails allocation, rerun
32K with `--n-cpu-moe 2` and record it as a separate arm. The 128K arm stays at
`--n-cpu-moe 6`; if 129,993 tokens fails, record the failure and try
`--n-cpu-moe 8` as a separate arm. Never mix placements inside one comparison.

Gates (proposed before the run, not results):

1. **500K retrieval:** at least 14/16 synthetic-fact questions; no depth bin
   below 60% of its questions (for example 3/5 or 2/3). The two real-document
   anchors (author, Natasha's husband) are reported separately and do not count
   toward this gate, because a 32K prefix cannot contain the novel's ending.
2. **Relative:** 500K within 2 questions of 128K on the same facts. If 128K
   also fails, the failure is the model/task, not the 500K representation.
3. **Coherence:** `summary` is `PASS` (not `WEAK`/`FAIL`); `summary-facts`
   stays within 10% of `summary` on unique-word ratio and repeated-6-gram
   counts, and is not `FAIL`.
4. **Speed:** report 500K decode tok/s from the same run; no 40/50 claim.

If the 500K retrieval score is low, the next levers are, in order: (a) verify
the head/checkpoint path with a 16-token CPU-vs-GPU check of the decoder at the
probe tail; (b) run the same probe at 128K through the Rust engine to separate
500K representation loss from engine decode loss; (c) change the sampler (true
argmax, no last-64 suppression) before blaming the KV; (d) inspect the four
global visits' key coverage at 95% depth; (e) move to a retrieval/sparse
attention path if the dense 500K read is the bottleneck. None of these is a
claim that 500K is impossible.

## Landed decode diagnostic

`results/raw/prefill-chain/run58-decode256-real500k.txt` contains a 256-token
continuation from the real 499,995-token summary prompt, sampled by the Rust
engine at `--temp 0.7 --top-p 0.9` (the engine's native sampler, not this
harness's coherence settings). It was scored offline, CPU-only:

```powershell
python scripts\quality-500k.py score --prompt summary `
  --engine-log results\raw\prefill-chain\run58-decode256-real500k.txt `
  --tag landed-run58 --out-dir results\raw\quality-500k\landed-run58
```

Result: **FAIL** — 250 words, unique-word ratio 0.024, repeated 6-gram 236x,
no named entity; the continuation is `The the the the ... Cha Cha Cha ...`.
Artifacts: `results/raw/quality-500k/landed-run58/summary.json`,
`summary.txt`, `summary.md`.

This is a measured diagnostic of the landed decode, not a retrieval result and
not the harness's official coherence run (different sampler settings). It says
the current 256-token path degenerates on the summary prompt; it does not say
the 500K KV is empty. **run58 predates the tail fix reported in
`docs/autonomous-log.md`** (the corrected 500K prefill, `run69`, was in
progress at the time of this commit and had no decode yet), so this is a
scoring-path demonstration, not a current quality verdict. The next measurement
is the corrected 500K prefill/decode, then the retrieval probe with the
harness's near-greedy setting, then a true-argmax/no-repeat sampler comparison.

## What is not claimed

- No 500K retrieval pass count, no 500K coherence pass, no 500K quality result
  from this change; the GPU runs have not happened.
- No 40 tok/s, no 50 tok/s, no 500K decode improvement.
- No claim that the 19.76 tok/s 128K run is a retrieval/quality baseline.
- No claim that the 342-token question suffix, the near-greedy sampler, or the
  fact splicing is neutral. The controls are: same facts at 128K/32K, the
  original summary prompt, and a facts-summary prompt.
- No semantic grading. The retrieval screen is term/number matching; the
  coherence screen catches degeneration, not meaning.

## Files

| Path | Committed? | Purpose |
|---|---|---|
| `scripts/quality-500k.py` | yes | builder, verifier, runner, scorer |
| `docs/quality-500k.md` | yes | this document |
| `fixtures/questions-500k.json` | yes (force-added; `fixtures/` is ignored) | canonical 5 facts + 18 questions + coherence rules |
| `fixtures/needle-500k-meta.json` | yes (force-added) | measured insert indices, hashes, budgets |
| `fixtures/needle-128k-meta.json` | yes (force-added) | same-facts baseline metadata |
| `fixtures/needle-32k-meta.json` | yes (force-added) | same-facts baseline metadata |
| `fixtures/needle-500k.ids`, `.txt` | no (generated) | 500K probe |
| `fixtures/coherence-500k-*.ids`, `.txt` | no (generated) | coherence prompts |
| `results/raw/quality-500k/landed-run58/` | yes (small text/json) | offline score of the landed 256-token decode |
