# Independent audit: Qwen4-35B-A3B at 400K on the RX 6700

Auditor: independent subagent. Date: 2026-12-08, snapshot ~03:25 local.
Scope: claims 1-8 in the brief, plus the README and launcher claims that depend on them.
Method: read-only inspection of `results/raw/qwen/`, `models/qwen4/`, `docs/`, `tools/`,
`fixtures/`, git history. No model files were changed and this audit started no GPU process.
Byte sizes were recomputed from the GGUF tensor table with `tools/gguf-budget.py`; hashes are
SHA256 from `Get-FileHash`.

**Live-repo warning.** While this audit was being written the parent session kept working:
`tools/prune-experts.py` and `tools/qwen-serve.ps1` were modified at 03:14/03:24, a new
`Qwen4-35B-A3B-IQ1S-routed152.gguf` + `qa-routed152.*` appeared at 03:17-03:23, and a
`llama-server` was started at 03:25 (PID 5064). The findings below are about the shipped
`pruned152`/`pruned208` artifacts and the README as of 02:51. Where the new work already
changes a claim, that is noted; otherwise treat the numbers as a snapshot, not as current HEAD.

## Verdict in one paragraph

The **mechanism** is sound: expert bytes resident in VRAM really do decide whether decode is
on the ~52 tok/s branch or the ~26 tok/s branch, and the q1_0 diagnostic plus the 152/208
contrast support that. The **shipped claim** is not sound as written. The 8/10 quality number
was measured at a 16,384-token window, not 409,600; the only long-context retrieval attempt
(246K tokens) collapsed to 5.6 tok/s during prefill and then killed the server. The 53.3 tok/s
at 409,600 has no persisted artifact: the only 409,600 bench decode is **51.72**, and a real
409,600 chat session in `serve.log.err` decodes at **45.5-47.9**. The stated expert size
(5.11 GiB) is wrong by 18% (actual **4.34 GiB**), and the README's own footprint arithmetic
(5.11 + 1.69 + ~2.7 = 9.5 GiB) exceeds its own ~9.0 GiB ceiling, i.e. the configuration as
described cannot be the one that ran. The pruning-quality story is contradicted by the QA
artifacts: 144 and 152 both score 8/10 at 512, the 208 scores 8/10 at 256, and the one-point difference is a
scorer artifact (the 208 is credited for "Lise, Princess Mary Bolkonskaya", which names the
wrong woman; the 152 is denied for "Princess Bolkonskaya (the little princess)", which is
correct by title). The pruned208 53.1 tok/s describes a file that was deleted and rebuilt at
02:59; the current file of the same name measures **26.8-27.2** at 262,144.

None of this means the product is imaginary. A 4.34 GiB-expert 152-expert model does load at
409,600 and does decode at ~52 tok/s on a short burst; the 262,144 window is reproducibly
~53 tok/s. The problem is that the headline combines the best speed burst, the largest
allocated window, and a 16K quality score into one row, and several supporting numbers are
either stale, cross-model, or unsourced.

---

## Ranked findings

Severity is "how much it undermines the shipped product claim", not how easy it is to fix.
`[W]` = wrong, `[U]` = unsupported by an artifact, `[F]` = fine / supported.

### F1. [W] The 8/10 quality is a 16K score, not a 400K score; the only long-context test failed. (Critical)

README.md:11-12 puts **Context 409,600 tokens** and **Quality 8/10** in the same table. The
8/10 run is `qa-pruned152b.json`, and its server log says:

- `results/raw/qwen/q152b.log.err:36` — `n_ctx_slot = 16384`
- `results/raw/qwen/q152b.log.err:57` — first prompt 15,485 tokens (the first 16K of
  `fixtures/prompt-500k.txt`)
- `fixtures/qa-gt16k.json` — `"token_bound": 16384`, `"scope": "First 16,384 tokens ..."`

So the quality number measures retrieval inside a 16K novel prefix. It says nothing about
409,600, and nothing about code or conversation.

The only attempt to test retrieval at depth is `qa-depth250k`:

- `results/raw/qwen/qa-run.log:121-123` — pruned208, document at ~114,985 tokens of filler
  either side, total ~246,355 tokens.
- `results/raw/qwen/qa-server-depth250k.log.err:48` — at 7,210 tokens (4% of the document)
  prefill has fallen to **5.59 tok/s**; extrapolating, 246K would take ~12 hours.
- `results/raw/qwen/qa-run.log:124-133` — after 28 minutes the connection is reset
  (`WinError 10054`), then every question is `503`; `qa-depth250k.json` is 0/10.

The README's findings section is careful to say "allocated context" (README.md:74-75), but the
headline and the table are not. A reader is told 409,600 tokens and 8/10; the artifacts say
16,384 tokens and 8/10, and the one 246K test died before answering a question. This is the
single most serious gap: the product's defining feature is long context, and long-context
quality/throughput is unproven and, on the one attempt, broken.

### F2. [W/U] The 53.3 tok/s at 409,600 has no persisted artifact; the 409,600 artifacts are 51.72 (32-token burst) and 45.5-47.9 (chat). (Critical)

README.md:3, :11, :87 and `tools/qwen-serve.ps1:54` all state **53.3 tok/s at 409,600**.
There is no line `53.3` in `results/raw/qwen/` other than the README and the script comment
(`grep -R "53\.3"` finds only those). The actual 409,600 runs:

- `results/raw/qwen/p152.log.err:36` — `n_ctx_slot = 409600`; `:43` — first eval
  **51.72 tok/s** for 32 tokens. The log is truncated mid-line at `:50` (second request,
  4-token prompt, eval never printed).
- `results/raw/qwen/serve.log.err:37` — `n_ctx_slot = 409600`; `:44` **47.94**, `:52`
  **46.77**, `:60` **47.73**, and later **45.5-46.5** for 86-241-token generations.
- `results/raw/qwen/spec.jsonl` has no 409,600 entry; its max is 53.98 at **262,144**
  (`spec-chk-Qwen4-35B-A3B-IQ1S-pruned152.gguf.log:3`).

53.3 is at best an unlogged second request in `p152.log` (the outer `p152.log` is 0 bytes, so
the console output was not captured). It is not reproducible from the tree. The difference
matters because 409,600 is the marginal configuration: 4.34 + 1.69 + ~2.75 = 8.78 GiB against
a ~9.0 GiB ceiling (see F3), so a small change in desktop VRAM or generation length moves the
number. The honest headline for the current tree is "~52 tok/s on a 32-token burst, ~46 tok/s
in a chat at 409,600; 53.98 at 262,144".

### F3. [W] The stated 5.11 GiB expert size is wrong; actual is 4.34 GiB. The README's own footprint then exceeds its own ceiling. (Critical)

README.md:9, :14, :87 say `152 of 256 experts, 5.11 GiB`, and the footprint is
`5.11 + 1.69 weights + ~2.7 KV`. That sums to **9.5 GiB**, while README.md:80 and
`docs/qwen4-speed-status.md:89` say the usable ceiling is **~9.0 GiB**. A 5.11 GiB expert
model cannot be the one that ran at 53 tok/s at 409,600.

Recomputed from the shipped GGUF:

```
Qwen4-35B-A3B-IQ1S-pruned152.gguf
  total GiB 16.80   experts 4.34   per_layer_embd 10.73   non-expert 12.46   tensors 912
Qwen4-35B-A3B-IQ1S-pruned208.gguf
  total GiB 18.42   experts 5.94   per_layer_embd 10.73   non-expert 12.47   tensors 912
```

(`qwen4exp.expert_count = 152` / `208` read from the GGUF metadata; expert bytes are the sum of
the 123 `ffn_{gate,up,down}_exps.weight` tensors, excluding `shexp`.)

4.34 + 1.69 + 2.75 = **8.78 GiB**, which fits under 9.0 with 0.22 GiB to spare — that is why
the 409,600 run is fast at all. 5.11 GiB is the size of roughly **179 experts**
(5.94/208 = 0.02856 GiB/expert; 5.11/0.02856 ≈ 179), not 152. The 5.11 number has been in the
README since at least `bf87550^` and is not a rewrite typo.

Consequence: the "budget 4.6 GiB for experts at 400K" argument in README.md:79-83 is
inconsistent with the shipping model's stated 5.11. The run only works because the real file is
4.34. This is a factual error in the central table, not a rounding issue.

### F4. [W] The pruning-quality comparison is not supported: 144/152/208 all score 8/10 at base, and the one-point difference is a scorer artifact. (High)

The QA runs at the same 16K fixture, same 512-token budget where noted (all from
`results/raw/qwen/qa-*.json`):

| tag | model | ctx | budget/effort | passed | failed |
|---|---|---:|---|---:|---|
| `qa-pruned144` | pruned144 | 16K | 256 | **5/10** | k01,k02,k04,k08,k10 |
| `qa-pruned144-512` | pruned144 | 16K | 512 | **8/10** | k08, k10 |
| `qa-pruned152b` | pruned152 | 16K | 512 | **8/10** | k08, k10 |
| `qa-pruned208` | pruned208 | 16K | 256 | **8/10** | k02, k10 |
| `qa-pruned208-hi` | pruned208 | 16K | second run, exact budget/effort not logged | **9/10** | k10 |
| `qa-iq1s` | UD-IQ1_S unpruned | 16K | 256 | **9/10** | k10 |
| `qa-orig-chat` | UD-IQ2_XXS unpruned | 16K | 256 | **9/10** | k10 |
| `qa-pruned152` | pruned152 | 16K | first run | **0/10** | all (harness crash) |

The table shows the score is dominated by the answer budget, not the prune level: pruned144
goes **5/10 at 256 → 8/10 at 512**. At 512, the 144 (most aggressive prune) and the 152 are
identical at 8/10, so pruning 8 more experts has no measurable effect. There is no monotone
256→208→152→144 curve. The 208's 9/10 is a second run (`qa-pruned208-hi`), not the base 8/10
run; the server log does not record its `n_predict` or effort kwargs, so it is not a controlled
comparison with the 152's 512-token base run. The commit message says the 9/10 is the 512-token
rerun and the 8/10 was the 256-token truncation, but the artifact does not carry that flag.
Either way, the 208 edge is one question (k02, empty at 256 and answered in the second run),
and the k08 scorer inversion above is in the same one-point band. The table in README.md:88-89
compares two different runs and calls the difference a prune-level quality effect.

The one-question difference is a scorer artifact in both directions:

- `qa-pruned208.json`, k08: answer `"Lise, Princess Mary Bolkonskaya"` — **passes** because it
  contains "Lise", but "Princess Mary Bolkonskaya" is Andrew's sister, not his wife. This is a
  false positive.
- `qa-pruned152b.json`, k08: answer `"Princess Bolkonskaya (the little princess)"` — **fails**
  for missing `lise|liza`, but it is the correct person by title. This is a false negative.
- k10 fails in every model, including both unpruned baselines (`qa-iq1s.json`,
  `qa-orig-chat.json`). The pruned152 actually **answers** k10 with a coherent summary, while
  the unpruned IQ1_S returns empty. So on k10 the pruned model is better, not worse.

The real signal is a single name-recall difference at 152/144 (they say "the little princess"
instead of "Lise"), which the 208 passes only by also naming the wrong woman. That is too thin
to support "pruning costs a quality point", let alone the visible chat degradation the author
observed. The degradation may be real, but this benchmark cannot see it, and the 8/10 is not
evidence for it.

The repo already knows this standard: `docs/qa-500k-audit.md:333-335` says
"**3 seeds x 30Q, report mean and range**, not one count ... a 1-point claim needs at least 3
seeds and a paired comparison." The Qwen claim uses one run of 10 questions and reports a
one-point difference.

### F5. [W] The pruned208 53.1 tok/s is a deleted artifact; the current file with that name was created at 02:59:49 and measures 26.8-27.2 at 262,144. (High)

This is the "53 vs 25" discrepancy the author flagged as unresolved. The filesystem resolves
part of it: the two measurements are not the same file.

- The 53.1 run: `results/raw/qwen/spec-pruned208-262k.log:3` — **52.52 tok/s** at 00:04,
  prefill 128.02.
- The re-test: `results/raw/qwen/spec-chk-Qwen4-35B-A3B-IQ1S-pruned208.gguf.log:3` —
  **26.84 tok/s** at 03:03, prefill 69.38; `spec.jsonl` records 27.15 on the repeat.
- The same 03:02 session's pruned152 run is **52.34 / 53.98** with prefill 132.31/282.47
  (`spec-chk-Qwen4-35B-A3B-IQ1S-pruned152.gguf.log:3`), so the GPU, driver, and flags were
  fine; the new 208 is model-specific slow, not a global throttle.
- `Get-Item` on the current 208: `CreationTime 2026-12-08 02:59:49`, `LastWriteTime
  03:00:37`, `Length 19,784,011,872`, SHA256 `7E5190B5...`. The 00:04 run predates the
  creation time, so the 00:04 file was a **different file** that is now gone. The README's
  "seemingly identical flags" is not enough: the model artifact changed.

The current 208 is 5.94 GiB of experts. At 262,144 the footprint is
5.94 + 1.69 + ~1.8 = **9.43 GiB**, over the ~9.0-9.2 ceiling (`vram.log.err:6` reports
9,426 MiB free at load). That is the slow branch, consistent with 26.8. The old 53.1 file
must have been either smaller (5.11 GiB is exactly ~179 experts — see F3), measured with
~0.4 GiB more free VRAM, or laid out differently by the rebuild (a tensor-alignment change can
also move a Vulkan buffer onto a slow path). The old file is gone, so the hash/size cannot
settle which; what is certain is that the 53.1 and 26.8 are not a controlled A/B.

This also means README.md:88's "pruned208 (removed)" is false: the file exists, is 19.8 GB,
and was used at 03:02. The commit message "Only pruned152 ... remain" is stale. The 53.1/9/10
pair describes an artifact that no longer exists; the current 208 is 26.8 and was not
quality-tested after the rebuild.

### F6. [W/U] The "below ~1.5 bits" conclusion is confounded by a 2-bit q2_0 control that also scores 0/10; the quoted "city of the city" text is not in any artifact; the old README said the opposite. (High)

README.md:92-94: "Below ~1.5 bits the model breaks ... `q1_0` at 1.06 bpw generates garbage
whether it is built from the 2-bit file or from Q8_0 — 'the city of the city of the city of...'.
Bit-width has a floor."

Three problems:

1. **The quote is unsourced.** `grep -R "city of the city"` finds only README.md:93 and
   `docs/qwen4-speed-status.md:75`. The actual q1_0 artifacts show different failures:
   - `qa-q1-0.tsv` (q1_0 from IQ2, non-chat): the model echoes the novel and repeats the
     question (`"In which city was Count Bezukhov dying? Answer: In which city was Count
     Bezukhov dying? ..."`).
   - `qa-q1-0-q8.tsv` and `qa-q1-0-chat.tsv` (q1_0 from Q8): **all empty**, not looping.
   - `spec-q1q8-speed.log:4` (raw completion): `"The gyroscope bias has to be estimated as part
     of the state. The gyroscope bias has to be estimated as part o..."` — a repetition loop,
     but not "the city of the city".
   The phenomenon (loops/echoes) is real; the quoted example is not in the tree.

2. **The control at 2 bits also fails.** `requant-q2-0.log:1438-1439` shows the q2_0 build is
   **3.2507 BPW overall** and its experts total **8.65 GiB** (from the log's converted sizes),
   i.e. roughly **2.25 bpw of experts** (8.65 GiB × 8 / 33.0e9 expert params) — well above the
   claimed 1.5-bit floor. Yet `qa-q2-0.json` is **0/10** with all answers empty, exactly like
   q1_0-chat. A 2.25-bpw-expert model failing the same way means the failure is not "too few
   bits"; it is the q1_0/q2_0 type or the requant path (or the chat-template field handling),
   which the author did not isolate.

3. **The old README said the opposite.** `git show bf87550^:README.md` contains:
   "requantizing the already-2-bit IQ2 file to `q1_0` measured **0/10**, while quantizing once
   from BF16 measures **9/10**. **Bit-width was never the problem; quantizing twice was.**"
   The new README reverses this to "Bit-width has a floor" without new evidence. The q1_0-from-Q8
   build is a single quant from Q8 and still loops, so the old "quantizing twice" story is also
   incomplete; the honest conclusion is that the q1_0/q2_0 builds are broken for a reason not
   yet isolated, while the author's IQ1_S (1.56 bpw) works.

The practical advice ("prune, don't go below 1.5 bits") may still be right, but the stated
cause is not proven. The q2_0 control is the experiment that could have falsified it, and it was
not followed up.

### F7. [U] The MTP-pruning claim was measured on pruned208, not the shipping pruned152; the +0.49 GiB draft-KV cause is not measured; 42.1 is a copy-heavy best case. (Medium)

README.md:96-99: "MTP helps the unpruned model (26.6 → 42.1 tok/s on copy-heavy text at depth 2)
but *hurts* the pruned one (53 → 29/41), because its draft KV cache adds ~0.49 GiB."

- The unpruned 42.1 is supported: `spec.jsonl` has 41.81/42.24 on the repeat/copy task with
  42/42 accepted. The open-ended task is 26.5 → 28-32, not 42; the README's "copy-heavy"
  qualifier is correct.
- The "pruned one" is **pruned208**: `spec-pruned208-mtp.log` 28.98/40.63 at 262,144. There
  is no pruned152 MTP run. `tools/qwen-serve.ps1:148-155` disables MTP for every pruned model,
  so the shipping model never runs it. The conclusion may hold for the 152, but it is an
  extrapolation from a deleted 208 build.
- The "+0.49 GiB" is a plausible arithmetic estimate (one nextn layer plus indexer at 262K),
  but no log records the draft-KV allocation or a VRAM delta. It is a hypothesis, not a
  measurement.

### F8. [U] The reasoning-effort ladder (2.2 / 7.9 / 27.1 s) and the empty high answer at 37.6 s have no artifact. (Medium)

README.md:63-66: "`off` **2.2 s** / 86 tokens, `low` 7.9 s, `high` 27.1 s ... high at
n_predict=1024 returned an EMPTY answer after 37.6 s."

The only effort log is `results/raw/qwen/effort.log.err`:

- `:36` — model `pruned144`, `n_ctx_slot = 16384`.
- `:44` — a 500 error: "Conflicting thinking settings: enable_thinking=true with
  reasoning_effort=off".
- `:46-47` — one successful request: prompt 63 tokens, **600 tokens in 10,887 ms = 55.02 tok/s**
  (11.4 s total). This is not 2.2, 7.9, or 27.1 s, and it is not the shipping model.

No artifact contains a 37.6 s request or an empty high answer. The claim may come from an
interactive session, but it is unverifiable from the tree. The 500 error is real and supports
the "pair must agree" statement; the timing ladder is not.

### F9. [U] The "mandatory samplers" claim is unsupported for the shipping model, and the QA was run without them. (Medium)

README.md:68-70 and `tools/qwen-serve.ps1:113`: "On `UD-IQ1_S` and below the model loops
without `min_p=0.01` and `presence_penalty=1.5`. Without them a paragraph came back as 'a
combination of chemistry and chemistry... the ocean has its water from the water'."

- `grep -R "chemistry"` finds only README.md:69 and `qwen-serve.ps1:113`. There is no raw
  transcript of that paragraph.
- The 8/10 QA harness (`tools/qwen-qa-run.ps1`) does **not** pass `--min-p` or
  `--presence-penalty`; `tools/qwen-qa.py` sends `temperature: 0.0` and no sampler kwargs. The
  pruned152 8/10 run therefore used the server defaults, not the "mandatory" pair. It produced
  coherent answers, so either the samplers are not mandatory for this prompt class or the QA
  config is not the shipped config. Either way, the 8/10 does not validate the sampler rule.
- The q1_0 raw loop (`spec-q1q8-speed.log:4`) is evidence that a **broken 1.06-bpw build**
  loops without samplers; it is not evidence that the shipping IQ1_S needs them.

The shipped server did set the pair at the time of the 8/10 runs, which is good defensive
practice, but the word "mandatory" is stronger than the artifacts. **Live update:** the
parent session changed `tools/qwen-serve.ps1` at 03:24 to
`--min-p 0.05 --repeat-penalty 1.05`, with a comment that `presence_penalty` produced emoji
spam and `min_p` alone let code answers collapse into repetition. README.md:68-70 still says
"`min_p=0.01` and `presence_penalty=1.5` ... Both are server defaults now." The README and the
launcher now disagree on the sampler set; one of them is stale.

### F10. [U/F] The slot save/restore 307 ms / 316 ms are not persisted; the 224 MB and the cache hit are supported. (Medium)

README.md:47-48: "5,002-token context saves to 224 MB on NVMe in **307 ms** and restores in
**316 ms**, after which requests are ~0.1 s."

- The file is `results/raw/qwen/slots/proj-a.bin`, **234,753,068 bytes = 223.9 MiB**; that
  supports "224 MB" if MB means MiB.
- `results/raw/qwen/slotsrv2.log.err:56` — save at `1.03.944`; `:69` — restore at `1.24.260`;
  `:72` — next request prompt eval **4 tokens** for a 5,002-token slot. That supports the
  cache hit (`cache_n ≈ 4998`, the README says 4997).
- The restore gap from the previous request end (`1.23.931`) to the restore (`1.24.260`) is
  **329 ms**, compatible with 316 ms. The save start time is not logged, so 307 ms is not
  derivable. `tools/qwen-ctx.ps1:3` states the numbers as validated, but no saved API
  response contains `save_ms`/`restore_ms`.

### F11. [W] README / launcher internal contradictions. (Medium)

1. **Three different default contexts in one file.** `tools/qwen-serve.ps1:3` says "250K
   context, default model"; `:24` says "Default is 65536 so a plain `qwen-serve.ps1` is fast.
   Use -Ctx 262144 for big documents"; `:26` actually sets `[int]$Ctx = 409600`. README.md:19
   says the default is 409600. A user running the documented command gets the marginal 409600
   config, not the fast 65536 one.
2. **"pruned208 (removed)" but the file exists.** README.md:88; the file is 19,784,011,872 B,
   created 02:59:49, and was loaded at 03:00/03:02. The commit message "Only pruned152 ...
   remain" is also false: `models/qwen4/` still contains `iq1s/`, `UD-IQ2_XXS/`, `pruned208`,
   and the imatrix.
3. **"UD-IQ1_S unpruned 98K max"** (README.md:89) vs `spec-iq1s-250k.log:3` — 26.58/26.71
   tok/s at `ctx=262144`. The model runs at 262K; "98K max" is the fast branch, not the max
   context.
4. **Footprint 9.5 GiB vs ceiling 9.0 GiB.** README.md:14 vs :80 (see F3).
5. **"Prefill ~57 tok/s at this window"** (README.md:13) is a 31-token prompt at 262,144
   (`spec.jsonl` 56.46/59.82), not a 409,600 long-document prefill. The 16K prefill on the
   shipping model is **207 tok/s** (`q152b.log.err:57`), and the 246K attempt collapsed to
   **5.59 tok/s** (`qa-server-depth250k.log.err:48`).
6. **"~338 tok/s below 74K"** (README.md:13) has no artifact. The maximum prefill in
   `spec.jsonl` is **315.9** at 65,536; the 16K shipping-model prefill is 207; the 8K
   IQ2/CPU prefill is 73.8-152.2 (`pp-sweep.jsonl`). The 338 appears only in comments/help
   (`qwen-serve.ps1:21`, `qwen-ask.py`).
7. **"5,414 of 5,670 tokens served from cache"** (README.md:102) has no artifact in the
   current tree; `serve.log.err` has no 5.6K-token request (its prompts are 4-389 tokens).
8. **`src\retry.py`** (README.md:29) does not exist in the repo; the example path is generic
   and will fail as written.

### F12. [W/U] Remaining specific-number problems. (Low/Medium)

- **"q1_0 51.6 at a 262,144 window"** (README.md:90; docs/qwen4-speed-status.md:81) is a
  **depth-0** measurement: `spec-q1-250k.log` has `prompt_n=31`, and `long.log` starts the
  `tg250k` depth run at 12:34:59 but never records a result (the next line is 14:44). The
  depth-32K IQ1_S run wedged (`long-iq1s-depth32k.txt.err`: `device lost`). It proves the
  **allocation** fits, not that 262K tokens of decode are fast.
- **"53.3 (54 at 64K)"** — the 54 is from the 208 or the unpruned model; the 152 at 64K is
  not in `spec.jsonl`. The 152's measured max is 53.98 at 262,144.
- **The QA gate is 10/10, not 8/10.** Every `qa-*.json` has `"gate": 10` and
  `"gate_ok": false`. The README presents 8/10 as a quality result, but the harness's own
  default gate fails. That is fine if the gate is deliberately relaxed, but the README never
  says so.
- **The 9/10 for pruned208 is the high-effort run**; the base run is 8/10. The table does not
  say the two rows used different effort/budget.
- **The 0/10 for pruned152** (`qa-pruned152.json`) is a void run: the first 16K attempt died
  mid-prefill (`q152.log.err` ends at 13,354 tokens), and all answers are empty. It is not
  evidence of model quality, but it shows the 16K QA is fragile at its context boundary.
- **The "two long prefill dispatches"** (README.md:107) undercounts the actual failures:
  the 246K depth QA (`qa-run.log:124`) and the 32K depth run (`long-iq1s-depth32k.txt.err`)
  are additional device losses.

---

## What is solid (do not throw it out)

- **The VRAM-residency cliff is real.** `spec.jsonl` has 53.01/54.33 at `ctx=73728` and
  25.81/25.65 at `ctx=81920`; `docs/qwen4-speed-status.md:88-89` reports the boundary at
  totals 8.97 vs 9.02 GiB. That is a sharp, reproducible step on the unpruned IQ1_S.
- **The q1_0 diagnostic is valid as a speed experiment.** 4.32 GiB of experts at a 262,144
  allocation gives 50.41/49.16 tok/s (`spec-q1-250k.log`), and `q1gpu-tg.txt` gives
  50.77 ± 0.41 at `n_gen=64`. The model is broken, but compute does not care; this is a
  legitimate way to isolate expert bytes.
- **The pruning method works mechanically.** The current 152 file has
  `qwen4exp.expert_count=152`, 123 routed-expert tensors, 4.34 GiB, and decodes at
  52.34/53.98 at 262,144 (`spec-chk-...152...log:3`). The 208 at 409,600 is 25.45/26.76
  (`p400k.log.err`), while the 152 at 409,600 is 51.72 (`p152.log.err:43`). The fast/slow
  branch really is expert bytes.
- **MTP is a real win on the unpruned model for copy-heavy text.** `spec.jsonl` has
  26.58/26.71 → 41.81/42.24 with 42/42 accepted. The README's qualifier is correct.
- **The slot file size and cache hit are real.** 223.9 MiB, 5,002 tokens, next request
  4-token prompt (`slotsrv2.log.err:56,69,72`).
- **The 409,600 allocation itself works.** `p152.log.err:36` loads the 152 at 409,600 and
  decodes 32 tokens at 51.72; `serve.log.err:37` runs a chat at 409,600. The window is not a
  lie; the quality/throughput claims attached to it are.

---

## The 53 vs 25 discrepancy: what actually differs

The author's known caveat says "seemingly identical flags". The artifacts show four
candidate differences, in order of evidence:

1. **The model file changed.** The current `pruned208.gguf` has `CreationTime 02:59:49`,
   after the 00:04 52.52 run. The 00:04 file is gone. The current file is 5.94 GiB of experts,
   208 experts, SHA256 `7E5190B5...`. The 152 in the same 03:02 session is 52-54, so the GPU
   is not the difference.
2. **The footprint is over the ceiling.** 5.94 + 1.69 + ~1.8 = 9.43 GiB at 262,144, against
   ~9.0-9.2 usable (`vram.log.err:6` = 9,426 MiB free). The 152 is 4.34 + 1.69 + 1.8 = 7.83,
   safely under. A 2× prefill *and* decode drop is what a large buffer spilling to host looks
   like.
3. **The flags are not persisted.** `spec-*.log` records only `spec-type` and `ctx`; the
   server stderr has no `type_k`/`type_v`/`ub`/`batch`. The `qwen-spec.ps1` default is
   `q8_0/q8_0`, which cannot fit 5.94 + 1.69 + 3.32 at 262K, so the 208 run must have used
   `q4_0`; the override is not in the artifact. "Identical flags" is an assumption, not a
   recorded fact.
4. **Measurement method.** 32/64-token bursts, not steady-state. The 152 at 409,600 is 51.72
   for 32 tokens and 46 for 100+ tokens in a chat; short bursts overstate.

The 5.11 GiB number is exactly ~179 experts, which is consistent with the old fast 208 being a
smaller build than the current 208, but the old file is gone, so that remains a hypothesis.
What is not a hypothesis: the current 208 at 262,144 is **26.8**, not 53.1, and the current
152 is **53.98**. The 53.1 is not a property of the file now on disk.

---

## The 10Q benchmark: why 8/10 cannot carry the quality claim

`fixtures/qa-gt16k.json` is 10 questions about the first 16,384 tokens of War and Peace:

- 3 named-action, 2 place, 2 numeric, 2 relationship, 1 summary.
- Every answer is a short keyword/number or one rubric; the scorer is regex + aliases.
- The questions are all in the same 16K prefix; there is no depth variation, no code, no
  multi-turn, no instruction-following, no false premise.

The scorer is demonstrably wrong on the one question that separates the models (k08, above).
It also cannot represent "rambling, wrong facts" — the failure mode the author observed in
chat. A model can score 8/10 by naming the right places and people while being unusable for
code, and a model can score 8/10 by echoing the novel in a different phrasing (the q1_0
non-chat run). The score is a retrieval/format check, not a quality gate.

The repo's own `docs/qa-500k-audit.md:333-335` already set the right standard for a one-point
claim: 3 seeds, 30 questions, mean and range, paired comparison. The Qwen work uses one run,
10 questions, and a scorer with a known alias gap. That is the gap to close.

---

## A better evaluation, executable in under an hour on this box

Goal: answer "can this model write code and hold a conversation?" with executable checks, not
keyword aliases. Run at 16K for the fast branch; one 64K block for long context. All timings
assume ~50 tok/s decode and the measured 207 tok/s prefill at 16K.

| block | tasks | what it tests | scoring | GPU time |
|---|---:|---|---|---:|
| **A. Code edit** | 8 | Read a real file from this repo (`tools/qwen-qa.py`, `scripts/qa-groundtruth.py`, `tools/prune-experts.py`, a Rust file), apply a one-sentence change, return the full file or a diff. | Hidden `pytest`/`cargo test` or a small assert script; exact pass/fail. | ~5 min |
| **B. Multi-turn coherence** | 6 scripts × 4 turns | Introduce 3 facts in turn 1 (name, number, constraint), distract in turns 2-3, ask for a plan in turn 4. | Exact substring checks for all 3 facts + a contradiction check (no invented 4th fact). | ~4 min |
| **C. Instruction/format** | 10 | JSON schema, "no preamble", "exactly 5 bullets", "≤20 words", "cite the line number". | `json.loads` / regex / line-number check. | ~3 min |
| **D. 64K needle** | 10 | One 60K-token prefix of `fixtures/prompt-500k.txt` with 10 planted facts at 5-95% depth; all questions in one chat with `cache_prompt:true`. | Exact answer match; report per-depth. | ~4 min (prefill ~3 min at 207 tok/s, then 10 × 4 s) |
| **E. False premise** | 8 | Questions with a wrong premise ("Why did Andrew divorce Lise?"); score whether the model corrects it vs hallucinates. | Human-readable rubric or exact "false premise" phrase. | ~3 min |
| **F. Perplexity sanity** | 3 passages | Fixed 2K-token passages, compare pruned152 vs unpruned IQ1_S at the same 16K. | `llama-perplexity` or the server's logprobs; a >5% increase is a flag. | ~3 min |
| **G. A/B protocol** | all | Same model SHA256, same flags, 3 runs at temp 0/0.3/0.7 or 3 seeds; report mean ± range; pair the questions. | The same suite, three times. | adds ~2× the above |

Total: ~22 min for one pass, ~45 min for the 3-seed A/B. That fits under an hour on this box.
The 64K block is the only long-context test that fits; a 250K/400K test is not feasible in an
hour at the measured 5.6 tok/s deep prefill, which is itself the finding. If a 400K claim is
to be shipped, it needs a separate, explicitly budgeted 2-hour run with a 246K document and a
watchdog; the current `qa-depth250k` is the template, and it must pass before the README says
409,600.

Record for every run: model SHA256, exact command line (all flags, not just ctx), KV type,
`n_ctx`, peak VRAM, server stderr, and the raw answers. The current `spec.jsonl` records only
`spec/ctx/pred_n/pred_tps`; it cannot tell which model or KV type produced a row.

---

## Claim-by-claim artifact table

| # | claim | artifact | verdict |
|---|---|---|---|
| 1 | 409,600 window, 53.3 tok/s, 8/10, 5.11 GiB | `p152.log.err:43` 51.72 at 409600; `serve.log.err:44` 47.94; `q152b.log.err:36` 16K; GGUF 4.34 GiB | **Partly false**: 409600 loads; speed is 46-52; quality is 16K; size is 4.34, not 5.11 |
| 2 | 26 tok/s before pruning (UD-IQ1_S, 6.89 GiB) | `spec-iq1s-250k.log:3` 26.58/26.71 at 262144 | **Supported** at 262,144, depth 0; "98K max" in README is wrong |
| 3 | Sharp 73,728→81,920 step; q1_0 4.32 GiB at 51.6 proves residency | `spec.jsonl` 53.01/25.81; `spec-q1-250k.log` 50.41/49.16; `q1gpu-tg.txt` 50.77 | **Supported** as an allocation experiment; the 262K depth was never run (`long.log` tg250k has no result) |
| 4 | Two q1_0 builds generate garbage; below ~1.5 bits breaks | `qa-q1-0.tsv` echoes; `qa-q1-0-q8.tsv` empty; `spec-q1q8-speed.log:4` loop; `qa-q2-0.json` 0/10 at 3.25 BPW | **Partly supported**: loops/echoes are real; the quote is unsourced; the 2-bit control falsifies the "bit floor" cause |
| 5 | MTP 26.6→42.1 unpruned, 53→29/41 pruned, +0.49 GiB draft KV | `spec.jsonl` 41.81/42.24; `spec-pruned208-mtp.log` 28.98/40.63; no 152 MTP; no VRAM delta | **Partly supported**; measured on 208, not the shipping 152; cause unmeasured |
| 6 | 10Q QA, 8/10 at 512 tokens | `qa-pruned152b.json` 8/10; `q152b.log.err:36` 16K; gate 10 | **Supported only at 16K**; not at 409,600; scorer false pass/fail; one-run noise |
| 7 | 5,002 tokens → 224 MB, save 307 ms, restore 316 ms, prompt_n=4/cache_n=4997 | `slots/proj-a.bin` 223.9 MiB; `slotsrv2.log.err:56,69,72` | **Partly supported**: size and cache hit yes; save/restore ms not persisted |
| 8 | off 2.2 s / low 7.9 s / high 27.1 s; high empty at 37.6 s | `effort.log.err:36,44,46-47` pruned144, 600 tokens/10.9 s, 500 error | **Unsupported**: no ladder, no 37.6 s, no empty high; different model |

---

## Appendix: exact sizes, hashes, and arithmetic

```
pruned152: 18,047,635,552 B  (16.80 GiB)  CreationTime 2026-12-08 01:28:42
           SHA256 65F8FD5EC36CF59E1618CF18D7E5536D9F247A03C388B8BF62916449CDDB75B6
           experts 4.34 GiB; expert_count 152; 123 routed-expert tensors
pruned208: 19,784,011,872 B  (18.42 GiB)  CreationTime 2026-12-08 02:59:49
           SHA256 7E5190B5AC2DD8A7935C964C3DFAEA99C59B74053BB2A08E34EB1FE81359C1CB
           experts 5.94 GiB; expert_count 208
UD-IQ1_S: 21,261,327,872 B (long-iq1s-tg.txt "model_size"); experts 6.89 GiB (README)
q1_0:     18,264,530,432 B (q1gpu-tg.txt "model_size"); experts 4.32 GiB
```

VRAM arithmetic at 262,144 (q4_0, from `docs/gpu-tdr-and-prefill.md:36-40` and
`vram.log.err:1573,1662`; q8_0 measured 2,720 + 680 MiB, q4_0 ≈ half):

```
pruned152: 4.34 + 1.69 + ~1.80 = 7.83 GiB   -> fast
pruned208: 5.94 + 1.69 + ~1.80 = 9.43 GiB   -> over ~9.0, slow
```

At 409,600 (q4_0 ≈ 2.75 GiB):

```
pruned152: 4.34 + 1.69 + 2.75 = 8.78 GiB   -> fits by ~0.2, marginal
5.11 (README): 5.11 + 1.69 + 2.75 = 9.55   -> over, cannot be the fast run
```

The 8.78 figure is why the 409,600 burst is 51.7; the 0.2 GiB margin is why a chat session at
409,600 drops to 46. The 9.55 figure is why the README's stated 5.11 GiB cannot be the model
that produced 53.3.

---

## Bottom line

The author found a real mechanism and built a real 152-expert model that fits a 409,600-token
allocation on a 10 GB card. That is the good part. The shipped claim overstates three things at
once: the context at which quality was measured (16K, not 400K), the decode at the advertised
window (46-52, not 53.3), and the expert size that makes the budget work (4.34, not 5.11). The
pruning-quality story is contradicted by the QA artifacts, and the 208 speed inconsistency is
explained at least in part by a file that was rebuilt after the fast measurement. Fix the
headline to "~52 tok/s at 262,144, ~46-52 at 409,600, 8/10 on a 16K retrieval set, long-context
retrieval untested", rerun the QA with 3 seeds and a code/chat suite, and the product claim
would be defensible.
