# llama.cpp reference diff: inkling2 forward pass vs `rust-engine`

Read-only source comparison, CPU only, no inference run. Date: 2026-11-29.

## Which reference copy

| copy | mtime | `inkling2.cpp` | verdict |
|---|---|---:|---|
| `build/llama-b12810/src/models/inkling2.cpp` | 11-27 17:40 | 23614 B | **used as the reference** |
| `build/llama-master/src/models/inkling2.cpp` | 11-27 17:05 | 23661 B | differs only in `TENSOR_NO_SCALE` plumbing and one `nullptr` arg |
| `build/llama-patched/...` | 11-27 06:31 | 23614 B | same bytes as b12810 |
| `build/llama-chunked-pr/...` | 11-27 07:42 | 22146 B | older, missing `attn_sink_proj`, do not use |
| `build/llama-b12810-xkv/...` | 11-28 18:50 | 29351 B | **local KV-synthesis experiment**, not a reference |
| `build/inkling2.cpp` | 11-27 04:54 | 23133 B | early draft, no `control()`/`mix()` |

`llama-b12810` is the reference because it is the only copy in the tree that (a) carries the
`INKLING_STOP_PASS` / `INKLING_PRELUDE_ONLY` hooks that `docs/engine-graph.md:946-970` says
were added for the bisection, and (b) carries the per-expert `.scale` machinery
(`llama-model.cpp:2007-2022`, `llama-graph.cpp:2024,2039-2046`). `llama-master` is a
near-identical sibling; where a line number differs by the two-line delta I cite the b12810
number. `llama-b12810-xkv` is excluded: it is a closed-loop 2:1 KV-synthesis prototype, not
the model as trained.

Our side: `rust-engine/src/bin/prefill-chain.rs` is the whole engine (202 KB) and is
`include!()`d by `serve-500k.rs:28`; the serving path is
`serve-500k.rs:1470 record_token` -> `:1207 record_visit` -> `prefill-chain.rs` bodies plus
`serve-500k.rs` overrides. Shaders under `rust-engine/shaders/*.comp` are the actual math.

Hyperparameters were read from `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` and match every
constant the engine hardcodes: `layer_norm_rms_epsilon` 1e-6, `log_scale_alpha` 0.1,
`log_scale_floor` 8192, `qk_clip` 22.627417, `relative_clip` 8.0, `relative_extent` 1024,
`relative_length` 16, `sliding_window` 1024, pattern `il%6!=5`, `attn_res.block_size` 6,
`situ_beta` 4.0, `situ_linear_beta` 25.0, `expert_weights_scale` 8.0,
`final_logit_softcapping` 30.0, `loop.count` 3, `loop.start` 6, `loop.end` 18,
`loop.gate_rank` 64, `shortconv.l_cache` 4. No hyperparameter mismatch exists.

## The nine items

| # | item | llama-b12810 | ours | verdict |
|---|---|---|---|---|
| 1 | the 3-pass loop | `inkling2-loop.cpp:94-115`, `:26,:32,:112` | `prefill-chain.rs:2350-2383`, `:2623-2632`, `:2773-2781` | **MATCH** |
| 2 | `control()` / mix | `inkling2.cpp:263-272` | `control_apply_inv.comp:22-31`, `pair_inv_rows.comp:24-37`, `prefill-chain.rs:1114-1125`, `:2901-2919` | **MATCH** |
| 3 | the 5 state buffers | `inkling2.cpp:319,398-403,409`; `inkling2-loop.cpp:96-109` | `prefill-chain.rs:1311,1336-1337,1975-1987,2350-2383` | **MATCH** (registers); persistent state **DIFFER**, see D2 |
| 4 | attention, rel bias, tau, clips | `inkling2.cpp:282-286,359-390`; `llama-kv-cache.cpp:2138`; `llama-graph.cpp:3328-3329` | `attn_scores.comp:69-83`, `attn_prefill.comp:231-249`, `attn_window.comp:228-240` | **MATCH** |
| 5 | SWA boundary | `llama-hparams.h:566-577` (`p1-p0 >= n_swa`); `inkling2.cpp:55` | `window_copy.comp:36-37`; `attn_window.comp:221`; `attn_window.comp:193` | **MATCH** |
| 6 | shortconv | `inkling2.cpp:210-260`; `ggml-cpu/ops.cpp:10124` | `conv_rows.comp:37-59` | **MATCH** |
| 7 | SiTU | `llama-graph.cpp:2730-2742` | `situ_rows.comp:41-46` | **MATCH** |
| 8 | final norm + head + softcap | `inkling2.cpp:440-468` | `HeadGpu` `prefill-chain.rs:1453-1543`; `softcap.comp:14-23` | **MATCH** |
| 9 | expert routing | `llama-graph.cpp:2569,2594-2627,2024,2039-2046`; `ggml-cpu/ops.cpp:8834-8840` | `router_top8_rows.comp:37-66`; `prefill-chain.rs:1066-1073` | **MATCH** (tie-break differs, D6) |

Nothing in items 1-9 differs in a way that changes the math. The behavioural differences are
all in **persistent state and in the control fan-out**, which the nine-item list does not cover.
They are D1-D6 below.

## Item detail (the checks behind each MATCH)

1. **Loop.** llama: `cur = prelude` and `blocks = prelude_blocks` at every pass start
   (`inkling2-loop.cpp:108-109`); the message is built once per pass from the previous pass's
   blocks after the first core block plus that pass's output (`:106-107`, `:113`). Ours:
   `reset_prev: Some(1)` at `il == 6` restores `prev = blocks[0]` = end of prelude
   (`prefill-chain.rs:2366,2623-2629`), so `cur` re-enters the core from the prelude output in
   all three passes, and `extras` reproduce the exact state set per layer and pass (checked
   layer by layer against `blocks` growth at `inkling2.cpp:398-399`: 2 states at il 6, 3 at
   7-11, 4 at 12, 5 at 13-17, 4 at 18, 5 at 19-23, and the same 4 for the head). 48 visits on
   both sides. Mix is a softmax over the state set, so the set is what matters, and the sets
   are equal.
2. **control.** Both normalise `[x; m]` jointly over 2*n_embd with eps 1e-6, project with
   `Wd[2n,64]`, `tanh` both gates, and evaluate `x - tanh(Wf z) x + tanh(Wg z) m`. Concat order
   is `x` first: `load_loop` splits `wd[r*4608 .. +2304]` as `cur` and `[+2304 ..]` as `msg`
   (`prefill-chain.rs:1114-1125`), which is `[x; m]` (`inkling2.cpp:265`). Our kernel folds the
   normaliser out (`inv` applied after the down projection, `control_apply_inv.comp:6-7`) which
   is exact because the down projection is linear in the normaliser.
3. **State registers.** `x0`=embedding, `blocks[0]`=end of prelude (out5), `blocks[1]`=out11,
   `blocks[2]`=out17, `state4`=out11 of pass 1, `state5`=out17 of pass 1, `prev`=current layer
   output. All six are zero-filled at every token start (`serve-500k.rs:1476-1479`) and rebuilt
   inside the token, exactly like llama's per-graph `blocks` vector. The head mix reads
   `[x0, blocks0, blocks1, blocks2, prev]` = `{emb, out5, out11_p2, out17_p2, out23}`
   (`serve-500k.rs:1493`) which is llama's `blocks + cur` at `inkling2.cpp:441`. MATCH.
   What persists across tokens is only KV and shortconv state, and that is D2.
4. **Attention.** Relative index = `pos_q - pos_k`, clamped to `extent` and mapped to the
   zero-padded column: `llama-kv-cache.cpp:2138` and `inkling2.cpp:376` (pad +1) versus
   `attn_scores.comp:69-71` (`dd = query_pos - key`, `dd < extent`). tau is `1 + alpha ln(max(1,(pos+1)/floor))`
   on **token positions** (`inkling2.cpp:282-286`) and multiplies Q and R
   (`:364-367`); ours computes it from the token index in the kernel
   (`attn_prefill.comp:167-170`) and applies `(dot*scale + bias) * tau`
   (`attn_scores.comp:81-83`), which is algebraically `tau*dot*scale + tau*bias`. MATCH.
   `qk_clip` and `relative_clip` are L2-norm **clips**, not scales, on both sides:
   `clip()` = `t*x/max(|x|,t)` (`inkling2.cpp:165-172`) versus
   `f = min(1, cap/max(norm,cap))` (`head_norm_rows.comp:50-53`). MATCH. K gets no per-channel
   scale on both sides (`nullptr` at `:360` vs the `ones` buffer at `prefill-chain.rs:1725`).
5. **SWA.** Visible iff `p1 - p0 < n_swa`, i.e. 1024 keys **including** the current one
   (`llama-hparams.h:575`) and ours `if (qkey - kk >= 1024u) continue;`
   (`attn_window.comp:221`), with the compact window starting at `qbase+1-1024`
   (`window_copy.comp:36`). The ring is indexed by absolute position modulo the cache size on
   both sides (`q4_append_rows.comp:88-91`; llama cell ring). MATCH.
6. **Shortconv.** `out[t] = (x[t] + sum_k w[k] x[t-3+k]) * inv`, `k=3` the current token, so
   taps are **oldest-first in the weight index**; `ggml_ssm_conv` is `sum_j x[t+j] w[j]` over
   `[past(3), cur]` (`ggml-cpu/ops.cpp:10124`), the same pairing. Dynamic taps: `lag` 0 pairs
   with the current token on both sides (`inkling2.cpp:243-253` vs `conv_rows.comp:54-57`).
   Residuals are added pre-scale, `1/sqrt(n_conv+1)` = 1/sqrt(5) for SWA, `1/sqrt(2*n_conv+1)`
   = 1/3 for global (`inkling2.cpp:256` vs `prefill-chain.rs:2048`). MATCH.
7. **SiTU.** `beta*tanh(g/beta)*sigmoid(g)` on the gate half, `lb*tanh(u/lb)` on the up half,
   multiplied; `lb>0` branch taken; same halves of the merged `gate_up` (`n_ff` split at
   `llama-graph.cpp:2661-2671` vs `situ_rows.comp:40-46`). MATCH.
8. **Head.** mix -> RMS norm (eps 1e-6, weight) -> lm_head (IQ4_XS, F32 accumulate) ->
   `cap*tanh(x/cap)` once -> drop the padded vocabulary (`inkling2.cpp:441-464` vs
   `prefill-chain.rs:1490-1500`, `softcap.comp`). The only `1/sqrt(d)` factors are the mix
   scale `1/sqrt(2304)` and the attention scale `1/sqrt(128)`, present on both sides. MATCH.
9. **Routing.** `sigmoid(logits)`, selection on `sigmoid + bias`, weights from the *unbiased*
   sigmoid, top-8, renormalise by `sum + 1e-20`, then `*8.0`
   (`llama-graph.cpp:2569,2594-2627`) versus `router_top8_rows.comp:37-66`. The per-expert
   `ffn_*_exps.scale` is applied after the expert matmul on both sides
   (`llama-graph.cpp:2039-2046` via `get_w_scale`; ours folds `down_scale` into the sum weight
   `eff_w` and `gu_scale` into the SiTU kernel, which is the same scalar product). MATCH.

## Differences that are not in the nine items

### D1 - SWA layers in passes 1 and 2 receive only the Q control (K and V are not controlled)

* llama: `inkling2.cpp:330-335` applies `control(inputs[j], message(LOOP_CTRL_Q+j), ...)` for
  `j = 0,1,2`, then `:337-340` normalises the three *now different* vectors with the one
  `attn_norm` weight. So in a looped pass a SWA layer computes
  `K = Wk(norm(control(x, msg_k)))` and `V = Wv(norm(control(x, msg_v)))`.
* ours: `serve-500k.rs:1238-1244` and `prefill-chain.rs:2647-2652` dispatch
  `if l.is_swa { &[0] } else { &[0,1,2] }`; `record_pre_rest` then normalises `dnq` once
  (`prefill-chain.rs:2001-2005`, `p_norm_swac`) and Q, K, V, gate, rel and sink all read
  `dnorm`, which **aliases** `dnq` (`prefill-chain.rs:1367-1368`). K and V therefore read
  `norm(control(x, msg_q))`.
* consequence: in 20 of the 48 visits (10 SWA layers x 2 controlled passes) the layer reads and
  writes keys and values from a state gated by the wrong controller, so the loop's second and
  third look at the context happens in the wrong subspace.
* implementation note for the fix: for SWA the base must be `dmix` row 0 for all three
  controls, but `record_ctrl` copies row `j` (`prefill-chain.rs:2216-2219`) while SWA `dmix` has
  only one row; the copy must be pinned to row 0 for SWA, and the three results need three
  norm pipes (all three currently land in the same aliased buffer).

### D2 - layers 11 and 17 share one KV cache and one conv state across all three passes

* llama: 48 cache slots (`inkling2-loop.cpp:26,32`), one per (pass, layer) visit
  (`:112`), weights shared but state not ("each cache slot keeps its own KV and conv state",
  `post_arch_tensors`, `:66-69`).
* ours: `prefill-chain.rs:2368-2369` sets `shared = pass > 0 && (il == 11 || il == 17)` and
  `slot = il`, so passes 1 and 2 of those layers use the pass-0 slot. `record_visit` then sets
  `kv_read_only = v.shared` (`serve-500k.rs:1251-1252`), which skips the K/V projections, the
  conv and the cache append (`prefill-chain.rs:2023-2026,2040-2043`), and reloads the conv
  history from `shared_hist` (`serve-500k.rs:1028-1030,1043-1047`) where only pass 2 writes the
  post/FFN history back (`:1067-1076`).
* consequence: the two global layers of the core, the only visits inside the loop that can reach
  the whole prefix, attend with pass-0 K/V in passes 1 and 2 and never get a per-pass recurrent
  state; 4 of 48 visits have the wrong global attention input and 4 more run with a conv history
  that is one token stale (two for the post/FFN taps).

### D3 - the KV cache is q4_0 for both K and V

* ours: `q4_append_rows.comp:78-97` stores `d = mx/-8` plus 4-bit quads, 20 B per 32 values per
  key per KV head; every attention kernel dequantises that. `dump_scores` and the two-pass
  decoder both read the quantised cache.
* llama: the cache holds the cache type (`type_k`/`type_v`, F16 by default); the inkling2 code
  path itself is dtype-agnostic (`inkling2.cpp:388-390`).
* consequence: K and V carry ~4-bit error. Local (SWA) attention survives it; the global layers
  that average over 16K-500K keys accumulate it, which suppresses rare content tokens and leaves
  the fluent prior. This is a deliberate memory decision, not a bug, but it is a real divergence.

### D4 - the shortconv history is not advanced for chunk sizes 2

* ours: `prefill-chain.rs:2703` calls `record_hist_step` only `if m == 1`; the batched copy at
  `:2191-2200` and `:2321-2325` runs only `if m >= 3`.
* llama: `convolve` always stores the last `n_conv-1` rows of the window
  (`inkling2.cpp:233`, `build_conv_state_store`).
* consequence: a prefill chunk of exactly 2 tokens leaves all 24 layers' 4-tap histories stale
  for the next chunk. A chunk of 1 is correct, a chunk >= 3 is correct.

### D5 - sampling differs from llama.cpp's defaults

* ours: `temp` defaults to 0.6 and `top_p` to 1.0 (`serve-500k.rs:2357-2358`), and
  `sample_logits` applies a 1.1 repetition penalty to every token emitted in the last 64 steps
  (`prefill-chain.rs:1545-1552`) before top-p.
* llama: temperature from metadata (this file says 1.0), penalty off unless the user sets it.
* consequence: the sampler suppresses exactly the content words the model just produced (names,
  numbers, quoted phrases) and adds 0.6-temperature noise, which biases the transcript toward
  generic fluent phrasing. This is a candidate explanation that is independent of the forward
  pass.

### D6 - top-8 tie-break

* llama: `std::sort` with a comparator that looks only at the value
  (`ggml-cpu/ops.cpp:8834-8840`), so exact ties are resolved by an unstable sort, i.e.
  unspecified.
* ours: lowest expert index wins (`router_top8_rows.comp:51`).
* consequence: none in practice (exact f32 ties between distinct experts are measure-zero); it
  does mean a bit-exact A/B on a tie cannot be reproduced.

### D7 - `Visit::bank` is dead code (documentation hazard, not a difference)

`prefill-chain.rs:2335` and `:2361` set `bank: Some((3,2)) / Some((5,4))` but nothing reads the
field. The messages are actually produced by `CtrlGpu::msg_p1/msg_p2`
(`prefill-chain.rs:1848-1857`, dispatched at `:2213-2214`). The values happen to be the correct
ones (`{out17_p0, out11_p0}` and `{out17_p1, out11_p1}`), so behaviour matches
(`inkling2-loop.cpp:106-107`), but the dead field makes the file look like it implements the
llama `bank` when it does not. Anyone auditing this path will mis-read it.

## Ranked: most likely to cause "fluent but contentless" over a document prefix

1. **D1, the missing K/V control on SWA layers in passes 1-2.** 20 of 48 visits compute K and V
   from a state gated by the Q controller. The loop is the mechanism by which this model re-reads
   the context; breaking two of its three passes removes the second and third reading while
   leaving the residual stream, the norms and the head intact, which is exactly
   "grammatical, on-topic, no document content".
2. **D2, layers 11 and 17 sharing KV and conv state across passes.** These are the only visits
   inside the loop that can see the whole prefix. In passes 1 and 2 they read pass-0 keys and
   values, so long-range retrieval runs twice in the wrong subspace, and their post/FFN conv
   history is one token behind.
3. **D3, q4_0 K and V.** Error grows with the number of keys averaged. It does not change what
   the model is trying to say, it removes the fine detail (names, numbers, quotations) that a
   document question needs, at exactly the depth where the answer lives.
4. **D4, conv history at chunk size 2.** Only fires if the prefill chunking produced a 2-token
   chunk; verify the chunk schedule before spending time here.
5. **D5, sampling.** Independent of the forward pass, cheap to test (set `--temp 0`, drop the
   penalty), and able to make a correct forward pass look contentless.
6. **D6, tie-break.** No practical effect; listed for completeness.

## What is now eliminated (do not re-check)

Checked line by line and equal: the 3-pass loop and its 48 visits; what `cur` resets to; the
depth-mix state set per layer and per pass, including the head; joint `[x; m]` RMS in `control`
and the sign of the forget term; relative-bias index origin, clamp and zero pad; tau argument,
base, units and the point at which it multiplies the score; `qk_clip` and `relative_clip` as
norm clips; the SWA window boundary and inclusivity; the ring index; the 4-tap conv taps, their
order and the `1/sqrt(k)` residual scale; SiTU; the final norm, the head, the single softcap;
top-8 selection, the unbiased-weights rule, the `1e-20` renormalisation, the 8.0 scale and the
per-expert `.scale` application. All 20 hyperparameters in the GGUF match the hardcoded
constants.

Note on `docs/engine-graph.md:75-80`: it says llama.cpp applies the per-expert scales via
`build_lora_mm_id -> ggml_mul(res, s)`. That is correct for b12810
(`llama-graph.cpp:2024,2039-2046`) but there is no such call in `llama-master`, whose
`get_w_scale` path predates it. The claim holds only for the b12810 copy.

## Next gates (CPU-only, no GPU needed to design)

* D1: add the two missing `record_ctrl` dispatches for SWA (base pinned to `dmix` row 0, three
  norm pipes), then diff 64 greedy tokens against HEAD. A hash change is expected; the gate is
  whether a 16K QA fixture improves, not whether the hashes change.
* D2: give slots 11 and 17 their own `SlotState`, drop `shared`, and re-run the same 64-token
  diff. Memory cost is 2 layers x 2 passes x (K+V) at `max_keys`, which is the reason it was
  shared; check the budget before promising it.
* D3: the existing `--cache-type` path, if any, or a q8_0 append kernel, would separate
  "quantisation" from "architecture" in one run.
* D5: `--temp 0` plus penalty off is a one-flag control for the sampler hypothesis.
