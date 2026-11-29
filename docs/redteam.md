# Red-team review: what the 500K quality failure could actually be

Status: 2026-11-29, independent reviewer, **CPU only, no GPU job run, nothing executed on
the device.** Every claim below is tagged:

- **[C]** read in code or GGUF metadata at the cited line
- **[M]** measured, artifact named
- **[I]** inference from [C]/[M], not itself measured
- **[?]** could not confirm; says exactly what would confirm it

I did not edit `docs/MASTER-HANDOFF.md`. I read it, `autonomous-log.md`, `serve-500k.md`,
`lever-audit.md`, `prefill-attn-analysis.md`, `chat-500k.md`, `qa-groundtruth.md`,
`quality-500k.md`, the uncommitted raw transcripts under `results/raw/serve-500k/` and
`results/raw/prefill-chain/`, `results/ref-logits/`, the shaders, `serve-500k.rs`,
`prefill-chain.rs`, `graph48.rs`, `attn4k-test.rs`, and llama.cpp's
`src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`, `src/llama-graph.cpp`,
`src/llama-kv-cache.cpp`.

---

## 0. Summary of the finding

The docs contain a large, careful body of work on *making the model fast* and almost no
work on *proving the model is the same model*. Every "correctness" number in the repo is
engine-GPU against engine-CPU, written from the same reading of the same shader contract.
The one genuine external comparison — the greedy token at position 0, `149877` in the
engine vs `1513` in llama.cpp (`MASTER-HANDOFF.md:866`) — **disagrees**, and that
disagreement was attributed to "drift in pass 1" and never localised.

A llama.cpp CPU reference for the first 512 raw document ids now exists
(`results/ref-logits/llama-b12810-cpu-fa.*`, created this session): **top-1 at position 511
is token 198495 ("GVII"), logit 23.62, margin 6.17 over the runner-up** [M]. llama.cpp's own
flash-vs-no-flash A/B changes the argmax at 6/512 positions with a worst |Δlogit| of 0.42
[my count, [M]], so 198495 is a ~15σ discriminator, not a tie.

**The engine has never produced that number.** Until it does, "the forward pass is
mechanically correct" is unfalsified, not established, and every long-context hypothesis in
the docs is being tested against an unknown baseline.

The rest of this document is the ranked mechanism list, the weakest elimination, and the
one experiment.

---

## 1. What has not been checked that would show up exactly this way

The constraint set is: **correct at ctx=1, identical failure at 4,095 and 500,000,
llama.cpp correct on the same weights.** Ranked by how well each fits *and* by whether any
existing measurement touches it.

### Rank 1 — The forward pass is already wrong at position 511, and there is no measurement of it

Fit: total. A hidden state that is close-but-wrong cannot retrieve a fact from 200K tokens
away, while the LM head's broad next-token statistics survive and keep the output fluent.
This is the only hypothesis that needs no extra mechanism: it is what the failure looks
like when the residual stream is 99.9% right.

Evidence, all of it already in the repo:

- `MASTER-HANDOFF.md:866` **[M]**: at a one-token context the head gives greedy `149877`
  (" de") where llama.cpp gives `1513` ("tech"). The top-5s overlap, so this is a near
  miss, not a different model — but the argmax is wrong at the *first* token.
- `MASTER-HANDOFF.md:866` **[M]**: "First drift is pass 1 (cos 0.99897 vs pass 0
  0.99978), the control/message path." The drift is in the loop machinery, i.e. exactly the
  part that is 3x repeated and therefore the part whose error is amplified most.
- `MASTER-HANDOFF.md:864` **[M]**: "worst layer-out 6.87e-5" and
  `MASTER-HANDOFF.md:463` **[M]**: "Seven downstream stage diffs from 1-2 q4 byte flips
  remain (worst 9.4e-2), **quantization sensitivity, not wiring**." A 9.4e-2 stage diff
  is ~1,400x the 6.87e-5 the graph is validated at. It has a label, not an explanation.
- All of `M9`-`M18` compares GPU to a CPU reference in `layer-seq.rs` / `layer-attn.rs`
  written from the same shader contract. A shared misreading of the contract passes
  every one of them. That is not a defect of the tests; it is a limit of them, and the
  docs do not state it.

Where it would live: the 48-visit chain in `serve-500k.rs` (`record_visit`,
`record_ctrl_v`), or the depth-mix state set (Rank 3), or a driver miscompile (Rank 7).

Why it fits "identical at 4K and 500K": a per-visit error is per-visit. It does not care
how long the context is.

Why it is not on the eliminated list: it has never been measured. The eliminated list
contains *tokenization*, *detokenization*, *template*, *NaN*, *file hash*, and *the quant*.
None of those is the forward pass.

**Kill it with one number** (§3).

### Rank 2 — `tau` is the only position-dependent term in the model and no validated path ever ran it

The model has **no RoPE** (`inkling2_loop.rope.dimension_count = 0` [C, my GGUF dump]).
The only position dependence is (a) the 16×1024 relative-bias table, which is distance-only
and clamped at 1024, and (b) a log-scaled query multiplier:

```
tau(pos) = 1 + 0.1 * ln(max(1, (pos + 1) / 8192))
Qcur *= tau ; Rcur *= tau        (global layers only)
```

from `inkling2.cpp:283-286, 365-366` [C], with `log_scale_floor = 8192`,
`log_scale_alpha = 0.1` in the GGUF [C].

Two properties make this the best-fitting *positional* mechanism:

1. **`tau(0)` is exactly 1.0 for any value of the floor.** `ln(max(1, 1/floor)) = ln(1) = 0`.
   So a wrong floor, a wrong alpha, an integer division, or a clamp in the wrong place is
   **exactly invisible at ctx=1 and wrong at every position ≥ 1** — which is the observed
   signature, with no appeal to context length at all.
2. **It has never been executed in any validated graph.** `graph48.rs:1926` passes
   `tau: 1.0` hardcoded; `attn4k-test.rs:240` sets `let tau = 1.0f64`. The 38 tok/s graph,
   the M9-M18 validations and the 4K attention test all run with tau disabled. The only
   code that computes it is `serve-500k.rs:451, 1270, 1677` and `prefill-chain.rs:443`, and
   `TAU_ALPHA` there is a **hardcoded 0.1** [C], not the GGUF's `log_scale_alpha`
   (`0.10000000149011612`).

Consequence for the argument in the docs: the claim "tau only matters above 8,192, so the
4K reproduction clears it" is only true if `tau_of` is correct. That has never been
printed. If `tau_of` is wrong, the 4K run is evidence *for* a tau bug, not against one.

At 500K, tau = 1.411, i.e. **every global-layer attention logit is multiplied by 2.0**
(tau²). With a 30.0 output softcap compressing the head, a 2x attention sharpening at 8 of
48 visits is more than enough to convert "retrieve a fact" into "emit the document's
marginal".

Where: `serve-500k.rs` `TAU_ALPHA` / `tau_of`; `attn_scores.comp:26,81-83`;
`attn_prefill.comp` `tauv[t]`.

### Rank 3 — The depth-mix state set and order

llama.cpp builds the attention mix as `mix(blocks, cur, attn_res_query)` where

```cpp
mix_stack(list)  = [norm(list.back()), ..., norm(list.front())]     // reversed
states           = concat(mix_stack(blocks), mix_stack({cur}))      // cur LAST
```

(`inkling2.cpp:192-205`, `:330` [C]). Serve builds
`mix_srcs = [x0, prev, extras...]` with `x0` **first** (`serve-500k.rs:986-996` [C]).
llama.cpp's attention mix has `cur` (the layer input) last; serve's first source is `x0`,
and `prev` (the previous layer's output) is second.

If those orders disagree, *every* attention and FFN input is a softmax-weighted blend of
the wrong states. The head then sees a mixture of block outputs rather than the final one:
fluent, plausible, contentless. And no engine test can catch it, because `layer-seq.rs`'s
CPU reference was written from the same reading.

This is **not** context-gated, so it cannot by itself explain the 4K/1 asymmetry. It is
ranked here because (a) it produces exactly the symptom, (b) it is completely untested
against an external oracle, and (c) it is a 10-minute check (dump `acts.dmix` for layer 6
on the 512-id prompt and compare to llama.cpp's `inpSA`, which `cb()` already exposes).

### Rank 4 — SWA ring / window boundary at 1024, and a reachable non-ring append

`WINDOW_CAP = 1088` (`prefill-chain.rs:46` [C]); the model window is 1024
(`attention.sliding_window = 1024` [C]). The decode path re-bases the SWA query:

```rust
let n_keys = if self.swa { n_keys.min(1024) } else { n_keys };
let (qpos, tau) = if self.swa { ((n_keys.max(1) - 1) as u32, 1.0f32) } else { ... };
```
(`serve-500k.rs:448-451` [C])

That is correct **iff** `window_copy.comp` linearised exactly the last 1024 absolute keys
with the query last. It computes `start = (qbase+1 > 1024) ? qbase+1-1024 : 0` and
`sk = (start + j) % max_keys` [C], which is consistent with the ring being written at
`abs_pos % max_keys`.

The reachable defect is the `ring` flag:

```rust
pre_rest_v(..., mkeys, v.pass > 0, l.is_swa && mkeys == WINDOW_CAP, v.shared, ak, av, wc, ...)
                            ^ring                  ^kv_ro
```
(`serve-500k.rs:1252` [C])

`ring` (which selects `key = key0 + t` **mod max_keys** in `q4_append_rows.comp` [C]) is
gated on `mkeys == WINDOW_CAP`, where `mkeys` is derived from the **allocated buffer size**,
not from the model. `load_slot_resized` is used for `slot % 6 == 5` and for 11/17 [C], so
the allocation can differ from 1088. If it does, a SWA visit takes the `ring: 0` branch,
which computes `ob = ((head * max_keys + (q0+t)) * 4 + blk) * 5` with `q0 = 4095` and
`max_keys = 1088` — an index ~1.9 MB past a 1.36 MB cache. That is a silent out-of-bounds
write into the arena, per visit, per token.

[?] I could not confirm that `mkeys != WINDOW_CAP` ever happens; the `kv_ro` early return is
`v.shared`, not SWA, so the branch is reachable. One `eprintln!` at load closes it.

Fit if it fires: threshold at exactly 1024 (the first rung above it is 4,095), 40 of 48
visits, silent, and invisible to every cos check ever run because those checks either ran at
≤1024 keys (`blk.0 SWA, 8 tokens`; `blk.5 global, 8 tokens`) or compared two decode kernels
with each other.

### Rank 5 — `attn_scores` has no window check and no causal check

`attn_scores.comp` has no `window` and no `key <= query_pos` test; it trusts
`n_keys = q0 + 1` and the linearised buffer [C]. It is safe today only because
`record_visit` passes `n_keys = q0 + 1` and the SWA buffer is pre-truncated. Any refactor
that passes a full-cache `n_keys` (which is the natural thing to do when the pass is
folded into pass A) silently makes the softmax non-causal, i.e. the model reads the answer
ahead. That would *improve* QA, so it is not the current failure — but it is a live
trap on the exact line that will next be edited.

### Rank 6 — `mix`/head tail with a padded state list

`serve-500k.rs:990` pads `bsrc` to 5 slots with `acts.dummy` and relies on
`MixPush6.n_states` to stop the shader reading them [C]. For layers whose true state count
is < 5, a duplicated `dummy` in the denominator shifts every depth-mix weight. Context-free,
but it biases the head input, which is the contentless half of the symptom.

### Rank 7 — Driver miscompile

`attn_prefill.comp` carries a comment recording a live driver bug: *"this driver dropped the
false arm of the ternary in the unrolled loop and reused the previous key's score"* [C], and
the workaround is a separate `score = -1e30` assignment. Shaders of that exact shape are
`attn_scores` (unrolled 16×), `attn_vsum` (unrolled 8×), `mix_rows` (16×),
`iq4xs_head2/3`. This is the one failure class that source review cannot find, and it is not
context-gated. The mitigation is a hash of every kernel's output across two independently
compiled `.spv`s (`-O` vs `-O0`), which the repo does not do.

### Rank 8 — The quality evidence itself is not readable as evidence

This is not a mechanism, but it gates Ranks 1-7, and it is the reason the docs' elimination
list looks longer than it is.

| rung | what was actually run | why it cannot support the conclusion |
|---|---|---|
| 4K (`qa4-4k.txt` header) | `decode 160, **greedy**` [M] | `docs/chat-500k.md:128` records the model card: *"temperature 0 makes this family loop inside its thinking"*, and the engine still applies `REPEAT_DAMP` (positive logits /1.1, `prefill-chain.rs:1545`) which llama.cpp's `repeat_penalty = 1.000` run did not. The 4K "reproduction" is measured in the one mode the author says is broken. |
| 16K (`qa16k-b0.md`) | 320 tokens, **all inside `<|content_thinking|>`**, no `<|content_text|>` block, cut mid-word at "The text from CHAPTER" [M] | `think_budget` defaults to 0 (`serve-500k.rs:2374`) and the forced transition requires `> 0` (`:2906`) [C]. All ten questions were scored on unfinished reasoning traces against an answer key. The 3/10 measures the scorer, not retrieval. |
| 16K A/B ("wrapped document") | 16,399 ids vs llama.cpp's 15,802 [M, the log's own retraction] | different documents (≈620 tokens apart), so "wrapping does not help" has no control. |
| 500K | `run58`, **pre-tail-fix** [M] | the tail bug (0a2) dropped every token above m≈1,820 in eight shaders. The 500K "contentless" evidence predates the fix. |
| checkpoint tags | `c0` means "document 1 token" in `france-*` and "document 4095 tokens" in `qa4-4k` [M] | tags are reused; no transcript pins a checkpoint SHA. |

Also note the engine half of the 16K A/B ran `Inkling-2-Mini-Unbound-v3-IQ2_XS-500K-BF16sink.gguf`
while `llama16k-base-gen.txt` does not name its model [M]. At ctx=1 those two files behave
*measurably differently* in the same engine: base degenerates to
`"Paris Paris ?????parisParis?????Par�s PARISPARS"` after the correct answer, Unbound v3
emits a clean `<|content_text|>Paris<|end_message|><|content_model_end_sampling|>`
[`france-fixed.txt`, `france-unbound.txt`, M]. "llama.cpp answers with the same weights" is
therefore not established for the run that produced 3/10.

---

## 2. Which elimination is weakest

**"Long-context mechanisms are eliminated because the failure reproduces at 4K."**

Three independent reasons, in increasing order of severity:

1. **The 4K run is greedy.** `qa4-4k.txt` line 5: `decode 160, greedy`. `chat-500k.md:128`
   says temp 0 is the known-degenerate mode for this model family, and the engine adds a
   1.1 positive-logit divisor that llama.cpp's 16K reference run did not use. A greedy run
   that loops "inside its thinking" is not evidence about attention.
2. **The 4K rung is not pinned.** The tag `c0` names a 1-token document in `france-*` and a
   4,095-token document in `qa4-4k`. There is no recorded 4K run with (model SHA, sampler,
   prompt SHA) together, so "4K" is a claim, not a checkpoint.
3. **The elimination requires a property of the engine that has never been measured.**
   To use 4K to clear tau you need `tau ≡ 1.0` below 8,192 *in this implementation*. Every
   path that was ever validated hardcodes tau to 1.0 (`graph48.rs:1926`,
   `attn4k-test.rs:240`), and the only live implementation uses a hardcoded `TAU_ALPHA`
   rather than the GGUF's `log_scale_alpha`. Printing `tau_of(p)` for
   `p ∈ {0, 1, 100, 1023, 1024, 4095, 8191, 8192, 16384, 500000}` settles it in one minute
   with no GPU, and must return exactly `1.0` below 8,191.

**Second weakest, and the one that does the most damage: "correct at ctx=1".**
"The capital of France is Paris" is a *memorised* two-token answer with a very large margin.
It survives a ~1-logit perturbation anywhere in a 48-visit, 2.8 GB-per-token chain. The
engine's own logit dump already contradicts it: at a one-token context the argmax is
`149877` against llama.cpp's `1513` (`MASTER-HANDOFF.md:866`). "Answers Paris" is a recall
test with no sensitivity; it should not be load-bearing in any elimination.

**Third: "the quant is fine because llama.cpp answers with the same file."** True for the
base `-UD-IQ2_XXS` (SHA `2f953a44…c544`, verified). Not true for the engine runs that
produced the quality numbers, which used the locally requantised `Unbound-v3` file whose
`PPL/KL`, `base-equal logits` and `thinking tokens` are all listed as **"not yet run"**
(`MASTER-HANDOFF.md:1084`). The engine's *only* clean-model quality evidence is the
`france` prompts.

---

## 3. The single cheapest experiment that could falsify the leading hypothesis

**One run. One token id. No new code.**

llama.cpp's reference already exists for the first 512 raw ids of `prompt-500k.ids`
(no chat template, no question — a pure next-token prediction, so the comparison cannot be
confounded by prompt assembly, sampling or tokenization):

```
results/ref-logits/llama-b12810-cpu-fa.top32.tsv
  rank 1   token 198495  logit 23.6216469  "GVII"      <- position 511
  rank 2   token 198353  logit 17.4506264  "GVI"        margin 6.171
```

`llama-b12810-cpu-fa.argmax.tsv` gives the same id at `pos 511`; the flash/no-flash A/B
disagrees at only 6 of 512 positions with |Δlogit| ≤ 0.42, so this position is robust to
everything except a real forward-pass difference.

Run the engine on the identical ids and read its last-token top-1:

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin prefill-chain
.\target\release\prefill-chain.exe `
  --model ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ids ..\results\ref-logits\prompt-512.ids `
  --ctx 512 --visits48 --no-validate
```

**Look for the line `prefill last-token logits top10:` (same format as
`results/raw/prefill-chain/run67-probe-token1000.txt`) and read the first entry.**

- **`198495` at ≈23.6 → the forward pass is faithful to 512 tokens.** Rank 1 and Rank 3 are
  dead, the 4K greedy hypothesis becomes the leading one, and the next step is the 1,024 /
  1,025 pair to test Rank 4.
- **anything else → the engine is already wrong at 512 tokens**, which is below the SWA
  window, below tau's floor, below every long-context mechanism in the docs. Every
  elimination in `quality-500k.md` that rests on "the forward pass is correct" is void, and
  the bug hunt moves to the 48-visit chain and the depth mix, not to context length.

If it fails, bisect in the same one-number metric — it is 12 cheap runs and it localises the
bug to a prefix length and a visit index simultaneously:

| axis | values | what the first mismatch tells you |
|---|---|---|
| prefix length | 8, 32, 128, 512, 1,024, 1,025 | ≥1,024 → SWA/ring (Rank 4); ≤32 → template/embedding/head; monotone → numeric drift |
| visit depth (`--layers`) | 1, 2, 6, 12, 24, 48 | the first visit index whose output diverges is the layer to diff |

The `--layers N` flag already exists in `prefill-chain`, and `ref-logits-dump.exe` already
writes `.argmax.tsv` per position, so the second axis needs no new tooling either.

---

## 4. What I could not confirm

- Whether the `ring: 0` SWA append branch is ever reached (Rank 4). It requires
  `mkeys != WINDOW_CAP` for an SWA slot. One `eprintln!` of `(il, is_swa, mkeys, ring,
  kv_ro)` per layer at load answers it.
- Whether the depth-mix order in `serve-500k.rs:986` matches `mix_stack`'s reversal
  (Rank 3). `acts.dmix` must be dumped and compared to llama.cpp's `cb(inpSA)` tensor for
  the same prompt. I did not have a checkpoint for either.
- Whether `tau_of` matches the reference formula (Rank 2). This is a pure arithmetic check
  and should have been a unit test from the day tau was written.
- Whether any shader is miscompiled (Rank 7). The `attn_prefill` workaround proves the
  compiler is capable of it; nothing in the repo recompiles a kernel two ways and hashes
  the output.
- I did not run the engine, so I have no new measurement of the model. My only new
  measurement is the llama.cpp flash/no-flash argmax disagreement count (6/512, worst
  |Δlogit| 0.42), computed from the two `.argmax.tsv` files.

## 5. Non-claims

- No 4K, 16K or 500K quality number is produced or revised here.
- No claim that any specific line is the bug. Ranks 1-7 are an ordered list of things that
  would look exactly like this and that no existing measurement excludes.
- The 198495 reference is llama.cpp b12810, CPU, `n_ctx = 512`, `n_batch = n_ubatch = 512`,
  `flash_attn = auto`, from `results/ref-logits/llama-b12810-cpu-fa.meta.json`. It is a
  next-token id, not a claim about quality.
- No tok/s claim of any kind.
