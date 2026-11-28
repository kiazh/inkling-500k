# Speculative decoding at 128K: design, oracle ceiling, and measurement

Status: complete (2026-11-27 late), **Track B parked**. The 4K wall-time
measurement is decisive; the 128K spec runs were canceled on that evidence and
the GPU was returned to Track A/G. This file is the deliverable. No 40/50 claim.

## 0. Question and gate

Can a long-context draft deliver **>= 2 accepted tokens per target verification
pass** on Inkling 2 Mini at 128K, and what wall-time speedup does that give?

Original gate from `docs/AUTONOMOUS-24H.md`: mean accepted length (1 + accepted
draft tokens per verification step) must be >= 2.0. If it stays below 1.5, stop
Track B. That gate is for speculative decoding as a **standalone** lever.

Revised Track B rule (2026-11-27 late): 1.48-1.50 accepted tokens/pass is below
the standalone 2.0 gate but may still work as a **multiplier after sparse KV**.
Do not park it on acceptance alone. Measure wall time vs plain decode at 4K and
128K:

- **keep as a multiplier if wall-time speedup >= 1.25x**;
- **park it with evidence if speedup < 1.15x**.

The 500K question is separate: does the patched `n_rs_seq` rollback avoid a full
4.6 GB KV copy per draft, or does it still checkpoint the cache? If it copies the
full KV, spec decode is dead at 500K in llama.cpp and only a Rust batched
multi-token verify kernel (one KV read for K+1 queries, prefix truncation instead
of rollback) is viable.

Existing evidence: the old-format DSpark screen reported mean accepted length 2.44
at 4K but was 20.7% slower (30.54 vs 38.53 tok/s); that drafter is not the
mainline format, so the number is invalid for mainline (section 1.1). The
mainline README reports only ~1.1-1.2x with n_max=5. ngram decoders produced zero
drafts with the default 12-token key and 48-token draft. This work re-tests
ngram/suffix drafts with short keys and short drafts, where the acceptance
actually lives, and at 128K where the target is not bandwidth-saturated at 4K.

## 1. Design

### 1.1 Draft method

Training-free suffix decoding (prompt lookup / PLD family), matching the whole
128K prompt plus every accepted output token:

- At each step, after the target samples token `s`, take the last `n` tokens
  (`n = 2..4`) as the lookup key.
- Find earlier occurrences of that key in the context (prompt + accepted output).
- Choose the continuation with the highest count over occurrences
  (`ngram-map-k4v`; llama.cpp's frequency selector) or the most recent
  occurrence (`ngram-map-k`).
- Draft up to `K` tokens after the matched key.

No draft model, no training, no extra weights. The drafter cost is a CPU hash
lookup over the context (microseconds to a few ms), so the design is attractive
only if verification is cheap enough.

Rejected alternatives:

- EAGLE-3 / OWL: both need a trained draft head conditioned on target hidden
  states. The model is available only as a 2-bit GGUF; there is no PyTorch
  checkpoint or hidden-state export path on this box. Training a draft head is
  out of scope for 24h and would violate "prefer training-free first".
- DSpark: trained draft. The existing 4K screen used
  `models/atomic/dspark-Inkling-2-Mini-Q8_0.gguf`, which is the old root/Unsloth
  drafter format, not the mainline format. Mainline DSpark needs PR #32218 at
  head e4b1cb531 and `Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file`
  (503,889,952 B, sha256 3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0),
  renamed to .gguf. The old 48.4% screen is therefore invalid for mainline.
  The mainline README reports only **1.1-1.2x** with `--spec-draft-n-max 5`, and
  says n_max=2 can be slower than no drafter. Not re-tested here: the format
  mismatch invalidates the old number, the mainline build/drafter download is a
  separate GPU run, and the README's ceiling is already below the 2x gate.
- Token recycling: stores rejected draft tokens and re-proposes them. On this
  trace the rejected drafts are continuations of suffix matches; the suffix
  oracle below already includes every continuation that exists in the context.
  Recycling can only add drafter-invented tokens, not target-observed ones, so
  it cannot beat the suffix ceiling on the same context.

### 1.2 Draft length and verification batching

One target forward over `K + 1` tokens: the just-sampled token plus `K` draft
tokens. The server samples at each of the `K + 1` positions and accepts the
longest matching prefix, plus the bonus token at the first mismatch.

`K` is constrained by the model's recurrent rollback window. `inkling2_loop`
has a hybrid memory: attention KV plus a small recurrent state. Stock b12810
sets `n_rs_seq = 0` for ngram drafts, so **any** ngram draft triggers a full
context checkpoint (`spec_ckpt.update_tgt`) before verification. At 128K that
is a ~1.2 GB KV copy per step. The checkpoint is the blocker, not the draft.
DSpark escaped it only because its type sets `n_rs_seq = n_max = 3`.

Patch (private fork, `research/spec-long/llama-src`): `need_n_rs_seq()` now
returns at least 8 when an ngram spec type is enabled. The recurrent state
buffer is 3.66 MiB per slot (measured from the b12810 log: 4 slots = 14.62 MiB
at DSpark n_rs_seq=3), so 8 slots cost ~33 MiB. The attention KV is unchanged.
This makes `K <= 8` eligible for bounded rollback with no checkpoint.

### 1.3 Memory cost

| Item | Cost |
|---|---|
| Draft index (n=2/3 keys over 130K tokens) | a few MB host RAM, O(context) |
| Recurrent rollback slots (n_rs_seq=8) | ~33 MiB VRAM |
| Extra KV for K+1 verification tokens | K+1 cells per layer, < 1 MiB |
| Draft model | 0 |

The verification batch does not allocate a second KV cache. It writes K+1 rows
and rolls back the rejected suffix.

### 1.4 Expected acceptance: offline oracle on the real 128K trace

**Sampling.** The offline trace below is the existing 128K run at temperature 0.
Small quants loop at temp 0, so every new acceptance run uses the deployment
sampling settings from the Mainline support note: **temp 1.0, top_p 1.0,
top_k 0, min_p 0**. The greedy oracle is therefore an upper bound: at temp 1.0 a
point-mass ngram draft is accepted with probability equal to the target's
probability for that token, which is below 1 even when the draft is the argmax.
The measured numbers in section 3 are the ones that decide the gate.

Before spending GPU time, the acceptance ceiling was computed offline from the
exact greedy trace of the existing 128K run
(`results/raw/cold-128k-q4-ub256-ncmoe6`): prompt 129,434 tokens (War and Peace,
template applied), 256 generated tokens, temperature 0. The trace is the
target's own argmax path, so prefix-match acceptance is exact for greedy
verification. Raw scripts and data: `research/spec-long/`.

Most-recent suffix drafter (the best implementable recency selector), key >= 2:

| K | fire rate | mean len per verification pass | mean len per step | draft token accept |
|---:|---:|---:|---:|---:|
| 2 | 57.5% | 1.466 | 1.268 | 23.3% |
| 3 | 57.3% | 1.483 | 1.277 | 16.1% |
| 4 | 57.5% | 1.490 | 1.282 | 12.2% |
| 8 | 57.7% | 1.497 | 1.286 | 6.2% |

Frequency selector (idealized `ngram-map-k4v`, all occurrences counted):

| K | key n | fire rate | mean len per verification pass | mean len per step |
|---:|---:|---:|---:|---:|
| 4 | 2 | 57.6% | 1.483 | 1.278 |
| 8 | 2 | 57.6% | 1.503 | 1.290 |
| 8 | 3 | 27.1% | 1.493 | 1.133 |
| 8 | 4 | 12.2% | 1.290 | 1.035 |

Cheating ceiling (for each step, scan every key occurrence and keep the draft
with the longest accepted prefix; uses future knowledge, not implementable):

- fire rate 27.1%, mean len **2.638** per verification pass, **1.443** per step.

Interpretation:

1. A real prefix-selecting suffix drafter tops out at **~1.50 per verification
   pass** and **~1.29 per generation step** on this workload. That is below the
   2.0 gate and at the 1.5 stop line.
2. The information needed for 2.6 exists in the 128K context, but selecting the
   right occurrence requires future knowledge or a trained ranker. The
   frequency and recency selectors both leave ~1.1 accepted tokens on the table.
3. Gating by match length does not rescue it: matches of length 3 have mean
   len 1.55, length 4 1.29, length 5 1.29, length 6 1.00 (most-recent selector,
   K=8). Long matches are rare and not more accurate on this prose trace.
4. Even the cheating 2.638 fires on only 27% of steps, so the throughput
   relevant number is 1.443 tokens per step, not 2.638 per pass.

This is a prose summarization/thinking trace. The MLSys 2026 study reports the
same pattern: n-gram SD is generally weak except for code editing. A copy/quote
task would look better; the program's 500K target is a summary, so the copy case
is not the deployment workload. The trace does look repetitive at the text level
(the 1,000-character thinking block loops back to "Book One: 1805"), but the
repetition is paraphrastic: the generated 256 tokens contain no exact 8-token
repeat, and the longest exact token repeat is 4 tokens. Suffix drafts need
token-exact repeats, so visual repetition is not enough.

## 2. Wall-time model at 128K

Plain decode on the existing 128K run: **50.61 ms/token, 19.76 tok/s**
(ncmoe6, ub256, q4 KV, 8 threads).

A `K+1` verification pass is not free. On this box at 128K:

- dense weights are read once per pass (shared by the batch);
- active experts are selected per token, and 6/24 expert layers run on the CPU,
  so the expert bytes scale roughly with the batch size (union of 8 experts per
  token);
- the Vulkan attention kernel reads the 128K KV once per query, so attention
  scales with `K+1`;
- there is no tree verification; the draft is a single chain.

The 4K all-GPU DSpark screen shows the same effect without any 128K confound:
plain 25.95 ms/token; 4-token verification with mean len 2.44 -> 32.75 ms/token,
i.e. **79.9 ms per pass vs 25.95 ms plain (3.08x)**. Mean len 2.44 still lost
(30.54 vs 38.53 tok/s). A verification pass costs roughly `K+1` token-costs on
this backend, not one shared weight read.

Let `P0 = 50.61 ms` be the plain cost of one token/pass and `Ps` the measured
cost of one spec pass. Let `a` be the accepted draft tokens and `v` the number
of verification passes, `p` the plain steps. Then:

```
generated      = p + v * (1 + mean(a))
passes         = p + v = generated - accepted_drafts
tokens/pass    = generated / passes
speedup        = tokens/pass * P0 / Ps
```

The server's `mean len` is conditional on verification passes (`1 + mean(a)`);
the throughput number that decides the wall time is `tokens/pass` over all
passes, because the 43% no-match steps are plain decode.

Two bounds bracket the outcome:

- Perfect weight sharing, only attention scales (`P0 = 46 + 4.6`):
  Ps(3) ~ 64 ms; with 1.48 conditional and 57% fire, tokens/pass ~1.27 ->
  **~1.00x**. The extra attention queries eat the accepted tokens.
- No weight sharing, using the measured 4K scaling (pass = 3.08x plain for
  K=3): Ps(3) ~ 156 ms, tokens/pass 1.27 -> **0.41x**. Strongly negative.

The CPU expert path puts the truth near the second bound; the 4K DSpark screen
already measured 3.08x for a 4-token pass. Even the best case is only break-even
because 43% of steps find no suffix match. The 4K measurement below decided it.

**Break-even is above 2.** If a `K+1` pass costs `c*(K+1)` plain token-costs with
`c ~ 0.77` (3.08x for 4 tokens), then a spec pass at K=3 needs mean accepted
length > 3.08 to break even, not 2.0. The program's 2.0 gate is necessary but not
sufficient on this backend. A prefix draft that tops out at 1.5 cannot win even
if verification were free of expert re-reads.

## 3. Measured results

All new runs use temp 1.0, top_p 1.0, top_k 0, min_p 0, seed 42.

### 3.1 4K wall time (all GPU)

Server: `-c 4608`, `-ngl 99`, `-fa on`, q4_0 K/V, `-ub 256`, `--n-cpu-moe 0`.
Prompt `fixtures/prompt-4k.txt` (3,843 tokens after the template), 256 generated
tokens, temp 1.0. One cold control saves the prompt-only slot; spec configs
restore it (`cache_n = 3839`, only 4 prompt tokens re-evaluated).

| run | config | tok/s | ms/token | mean len | tokens/pass | ms/pass | speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| stock plain | no spec, stock build | 36.30 | 27.55 | 1.00 | 1.000 | 27.55 | 1.00 |
| control | k4v, min_hits 65000 | 35.18 | 28.42 | 1.00 | 1.000 | 28.42 | 1.00 |
| k4v-k3 | k4v, n=2, m=3 | **4.79** | 208.96 | **2.05** | 1.213 | 252.5 | **0.136** |
| k4v-k3 fixed | fixed draft length 3 | 2.84 | 351.53 | 2.07 | 1.219 | 425.0 | 0.081 |

`mean len` is the server's conditional metric (1 + accepted/verification step).
`ms/pass = predicted_ms / (predicted_n - accepted_drafts)`.

Two early 4K runs (`4k-stock`, `4k-plain`) measured 3.4-3.5 tok/s and are
**excluded**: an orphaned Track A `llama-server` (PID 3588) was still holding the
GPU. The clean stock run (`4k-stock-clean`) is 36.30 tok/s. The clean control is
35.18 tok/s. The 128K attempt at 9:32 was also stopped after 2 min because a live
Track A 128K server (PID 12468) was already running; two 128K models cannot share
the 10 GB card. The queued 128K configurations were canceled after the 4K park
decision (section 3.2).

**Blocker: Vulkan graph reallocation, not draft cost.** The k4v-k3 log has **67
`sched_graph_realloc` events in 256 tokens** (`nodes ~12,000`, `n_diff` increasing
every pass). The verify batch alternates between 1 (no match) and `draft+1`, and
the draft length is adaptive, so the Vulkan scheduler rebuilds the graph and
pipelines on each shape. The measured draft time is only **0.56 ms total**
(`dur(b,g,a) = 0.298, 0.562, 0.035 ms`), and the full-KV checkpoint is zero; the
53 s of eval time is the graph rebuild, not attention or experts.

A fixed-draft-length patch (force `m` tokens, remove the `n_accepted` shortening)
did not help: the batch still alternates 1 and m+1, and the run got worse (2.84
tok/s, 0.081x). The patch is reverted. Stock llama.cpp cannot measure the
intrinsic verify cost at batch 1 on this Vulkan backend.

**Intrinsic evidence.** The only fixed-graph 4-token verification measurement on
this box is the 4K all-GPU DSpark run: 25.95 ms/token plain, 79.9 ms per 4-token
pass (**3.08x**), mean len 2.44 -> 30.54 tok/s, **0.81x** vs plain. The drafter
format affects acceptance, not the target's 4-token pass cost. A suffix drafter
with mean len 2.05 at the same 3.08x pass cost projects to
`2.05 / 3.08 = 0.67x`. Both the measured stock path (0.136x) and the best-case
intrinsic projection (0.67-0.81x) are below the 1.15x park threshold at 4K.

### 3.2 128K wall time (ncmoe6): canceled on the 4K evidence

The 128K control/spec runs were queued but **not executed**. The first attempt at
9:32 was stopped after 2 min because a live Track A 128K server (PID 12468) was
already using the GPU; two 128K models cannot share the 10 GB card. The 4K result
then met the park rule (0.136x stock, 0.67-0.81x best-case intrinsic, both
<1.15x), so the queued 128K configurations were canceled and the GPU was left to
Track A/G. No 128K wall-time number is claimed.

Why the 128K number would not change the verdict: 128K adds a larger per-query KV
read (1.2 GB q4 at 128K, 4.6 GB at 500K) and 6 CPU expert layers, both of which
scale with the K+1 verification batch. The 4K all-GPU pass already costs 3.08x
plain with a fixed graph; 128K can only be worse. The 128K acceptance ceiling
from the offline oracle is 1.48-1.50, below the 3.08x break-even.

The planned configs (for the record): control (k4v, min_hits 65000, never
drafts), mapk-k3, mapk-k8, k4v-k3, k4v-k8, all with a prompt-only slot and
`cache_n = 129434`.

### 3.3 500K rollback bytes: does a draft copy the 4.6 GB KV?

Code path: the server calls `ckpt.update_tgt(...)` (a full context-state copy)
only when `use_ckpt_tgt` is true:

```
use_ckpt_tgt = ctx_tgt_seq_rm_type == FULL ||
               (ctx_tgt_seq_rm_type == RS && draft.size() > llama_n_rs_seq(ctx_tgt))
```

The private patch sets `n_rs_seq >= 8` for ngram drafts, and the maximum ngram
draft is 8, so `draft.size() > n_rs_seq` is false. `llama_memory_recurrent::seq_rm`
for a bounded rollback only calls `set_rs_idx(seq_id, rollback)`; it does **not**
copy state. The attention KV `seq_rm` frees cells (metadata) and the next forward
writes the accepted K+1 rows. The full-KV copy is skipped by construction.

Instrumentation: the patched server logs `spec rollback: draft=... n_rs_seq=...
checkpoint_bytes=0 kv_data_copy=0` for every draft, and
`spec ckpt: ... checkpoint_bytes=...` if a full checkpoint is ever taken. The
4K k4v-k3 log has **43/43** draft passes with `checkpoint_bytes=0
kv_data_copy=0`. The 128K run was canceled, but the condition depends only on
`draft.size() <= n_rs_seq`, not on context length, so the 500K behavior is the
same.

Result: **the patched rollback does not copy the 4.6 GB KV.** The full-KV copy
path is skipped by construction; the recurrent rollback is an index change
(`set_rs_idx`), and the attention rollback frees cells (metadata). The next
forward writes the accepted K+1 rows, which is the same write a plain decode of
those tokens would do. At 500K the cost is the per-query KV read in the current
attention kernel plus the expert reads, not a 4.6 GB checkpoint. Spec decode is
not dead at 500K from checkpoints; it is limited by the verify pass cost.

Caveat: if a future draft length exceeds `n_rs_seq`, the full checkpoint returns.
Keep `K <= n_rs_seq` (8 in this patch).

## 4. Combined projection with sparse KV

Use measured numbers only. The 500K baseline is:

| component | measured |
|---|---:|
| attention, q4 KV 4.608 GB | 17.5-18.1 ms |
| experts, two passes | 9.25 ms |
| dense/other | ~5.7 ms |
| measured serial floor | 33.8 ms = 29.6 tok/s |

Track A's sparse-KV target is attention ~8 ms at 500K. Then:

- **no spec**: 8 + 9.25 + 5.7 = 22.95 ms = **43.6 tok/s** (projection, not a run).

With 1.5 accepted tokens/pass and a batched verify kernel, three cost models:

| model | pass cost | per token | tok/s |
|---|---:|---:|---:|
| pass cost = one plain token (KV read once, dense and expert reads shared) | 22.95 ms | 15.3 ms | **65.4** |
| experts scale with K+1, dense/attention shared | 8 + 1.5*9.25 + 5.7 = 27.6 ms | 18.4 ms | **54.3** |
| attention also scales per query (stock llama.cpp, no batched kernel) | 1.5*8 + 1.5*9.25 + 5.7 = 31.6 ms | 21.1 ms | **47.4** |

All three are above 45 tok/s **if** 1.5 accepted tokens/pass survives at temp 1.0
and the verify kernel is batched. The measured 4K multiplier S replaces 1.5:

| source of S | S | 500K projection (43.6 * S) |
|---|---:|---:|
| measured stock b12810, 4K k4v-k3 | 0.136 | 5.9 tok/s |
| best-case intrinsic, 4K DSpark fixed-graph scaling | 0.67-0.81 | 29-35 tok/s |
| break-even for 45 tok/s | 1.032 | 45 tok/s |

The measured and best-case multipliers are both below 1.032. The combined
projection is **below 45 tok/s**, so the >=45 condition is not met. These are
projections, not runs. No 40/50 claim until an end-to-end 500K run.

## 5. Integration plan for the Rust engine

**Not applicable.** The combined projection is below 45 tok/s and the measured
4K wall-time speedup is 0.136x (<1.15x). Track B is parked with evidence. The
500K rollback question is resolved positively (no full-KV copy), but the verify
pass cost, not the rollback, is the blocker.

If a future batched kernel changes the cost, the requirements would be:

1. Batched multi-token attention: one KV page read for K+1 query rows with a
   causal mask, not K+1 passes.
2. KV prefix truncation: on a rejected suffix, decrement the sequence length and
   reuse the pages; never checkpoint or copy the KV.
3. Draft source: suffix/PLD index over the token history (n=2..4, frequency
   selector), CPU-side, updated on accept; 1.5 accepted tokens/pass ceiling.
4. Verification/acceptance: sample the target at each of the K+1 positions,
   accept the longest prefix, truncate the rest, keep the bonus token; temp 1.0.
5. A stable graph for both plain and verify batch shapes; no per-step Vulkan
   graph rebuild, or no speedup is possible.
6. Gate speculation per step on a suffix hit; 43% of steps have no match.

## 6. Verdict

**Track B is parked.**

- 4K wall time, clean all-GPU: plain **36.30 tok/s**, `ngram-map-k4v` n=2 m=3
  **4.79 tok/s = 0.136x**, mean len 2.05, tokens/pass 1.213. 67 Vulkan
  `sched_graph_realloc` events in 256 tokens; draft time 0.56 ms total.
- Fixed-draft-length mitigation: 2.84 tok/s = 0.081x. Reverted.
- Best-case intrinsic (fixed-graph 4K DSpark pass scaling 3.08x): 2.05/3.08 =
  **0.67x**; DSpark's own mean len 2.44 was **0.81x**. Both <1.15x.
- 500K rollback: **zero-copy**. 43/43 drafts logged `checkpoint_bytes=0,
  kv_data_copy=0`; recurrent rollback is `set_rs_idx`, attention rollback frees
  cells. The 4.6 GB KV is not copied at 500K.
- Combined with sparse KV attention at 8 ms: no-spec 43.6 tok/s; measured
  S=0.136 -> 5.9; best-case intrinsic 0.67-0.81 -> 29-35. **Below 45**, so the
  >=45 integration path is not met.

**llama.cpp spec is not usable on this Vulkan backend at batch 1. Only a native
Rust multi-token verify kernel could realize the 1.48-1.50 accepted/pass oracle,
and only after sparse KV.** The checkpoint blocker is solved by the
`n_rs_seq >= K` patch; the remaining blocker is the verify pass cost: per-step
Vulkan graph rebuild plus per-token expert/KV reads. The Rust kernel would need
one KV read for K+1 queries, prefix truncation without rollback, shared expert
reads across the batch, and a stable graph for both plain and verify shapes. That
is a separate project; this track stops here.

No 40 or 50 tok/s claim is made. The no-spec sparse-KV 43.6 tok/s is a component
projection, not an end-to-end run.
