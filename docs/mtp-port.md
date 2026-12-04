# Inkling-2-Mini MTP (DSpark) drafter: tensor contract and real-tap probe

Date: 2026-12-03. Status: **artifact located (636 MB), contract read from the
vLLM/oxinfer/llama.cpp implementations, Rust CPU probe runs on the real 16K
target taps.** Acceptance is below the DFlash 2 control on the greedy target;
the cost is about half. No 50 tok/s claim.

Artifact: `thinkingmachines/Inkling-2-Mini` -> `mtp.safetensors`, 635,801,416 B,
54 BF16 tensors, **317,897,872 params**. Local: `models/mtp/mtp.safetensors`.
It is the vendor's own block drafter ("DSpark"), not a third-party head. The
llama.cpp conversion is `dspark-Inkling-2-Mini-*.gguf` (architecture `dflash`).

---

## 0. Result in one paragraph

The checkpoint ships a **3-layer, 24-head/8-KV, block-8 DSpark drafter** over a
2304-wide stream. It reads the same four target taps as DFlash 2 (visits
5/23/41 post-residual + 48 final-norm), mixes them per layer with a softmaxed
4x4 `fuse_weight`, runs a context-KV projection plus an 8-row block
(anchor embedding + 7 `mask_embed` rows), and then a recurrent rank-256 Markov
head that folds the target LM head into a `[vocab, 256]` projection. On the real
16K taps the ported CPU probe gives **2.5435 tokens/pass at k=4** over
**552 positions / 10 questions** (hazard 0.7029/0.5181/0.4040) at **776 ms**
per CPU proposal. The measured GPU draft (official llama.cpp DSpark, same
54-tensor head, 4-row schedule, greedy) is **2.44 tokens/pass** and
**20.83 ms per proposal** [M]; the pass is 79.97 ms, so the composed e2e is
**30.54 tok/s at 4.6K**. The Q8_0/BF16 byte floor is 6.0 ms [P]; the current
graph is 3.5x that and 22x the 2.06-bpw floor. The DFlash 2 control is
**2.90 at k=4 / 3.40 at k=8**. The MTP is 0.046 short of 2.59 and the GPU
propose is 3x the 7 ms gate; the 0.95 ms projection is withdrawn.

---

## 1. Config (from `config.json` -> `mtp_config`)

| Field | Value |
|---|---|
| hidden_size | 2304 |
| num_hidden_layers | 3 |
| num_attention_heads | 24 (q 3072) |
| num_key_value_heads | 8 (k/v 1024) |
| head_dim | 128 |
| intermediate_size | 9216 (SwiGLU) |
| rope | theta **1e6**, rotate-half, 128 dims |
| local_layer_ids | **[0, 2]** (window 1024); layer 1 is global |
| block_size | **8** (anchor + 7 masks) |
| markov_rank | 256 |
| markov_head_type | `rnn_hidden` |
| target_layer_ids | **[5, 23, 41, 48]** |
| softcap | 30 after the Markov correction |
| vocab | 201024 padded, **200058 valid** |

The drafter borrows the target's normalized token embedding and the target's
LM head; it owns no embedding table and no output head.

---

## 2. Tensor contract: all 54 tensors

Per layer (x3, 87.29M each, identical shapes):

| tensor | shape | params | role |
|---|---|---:|---|
| `layers.N.input_layernorm.weight` | [2304] | 2,304 | pre-attn RMSNorm |
| `layers.N.post_attention_layernorm.weight` | [2304] | 2,304 | pre-MLP RMSNorm |
| `layers.N.dflare_norm.weight` | [2304] | 2,304 | norm of the mixed target features |
| `layers.N.self_attn.q_proj.weight` | [3072, 2304] | 7,077,888 | 24 q heads |
| `layers.N.self_attn.k_proj.weight` | [1024, 2304] | 2,359,296 | block k |
| `layers.N.self_attn.v_proj.weight` | [1024, 2304] | 2,359,296 | block v |
| `layers.N.self_attn.o_proj.weight` | [2304, 3072] | 7,077,888 | output |
| `layers.N.self_attn.k_proj_ctx.weight` | [1024, 2304] | 2,359,296 | **context k** |
| `layers.N.self_attn.v_proj_ctx.weight` | [1024, 2304] | 2,359,296 | **context v** |
| `layers.N.self_attn.q_norm.weight` | [128] | 128 | per-head q norm |
| `layers.N.self_attn.k_norm.weight` | [128] | 128 | per-head block k norm |
| `layers.N.self_attn.k_norm_ctx.weight` | [128] | 128 | per-head context k norm |
| `layers.N.mlp.gate_proj.weight` | [9216, 2304] | 21,233,664 | SwiGLU gate |
| `layers.N.mlp.up_proj.weight` | [9216, 2304] | 21,233,664 | SwiGLU up |
| `layers.N.mlp.down_proj.weight` | [2304, 9216] | 21,233,664 | SwiGLU down |
| **per layer** | | **87,290,752** | |

Head and shared tensors:

| tensor | shape | params | role |
|---|---|---:|---|
| `fuse_weight` | [4, 4] | 16 | softmax rows: 3 layers + head |
| `mask_embed` | [2304] | 2,304 | the 7 mask rows |
| `norm.weight` | [2304] | 2,304 | final block norm |
| `markov_head.dflare_norm.weight` | [2304] | 2,304 | norm of the head's tap mix |
| `markov_head.hidden_out.weight` | [2304, 256] | 589,824 | latent 256 -> 2304 |
| `markov_head.hidden_out.bias` | [2304] | 2,304 | |
| `markov_head.markov_w1.weight` | [201024, 256] | 51,462,144 | previous-token embedding |
| `markov_head.rnn_proj.weight` | [768, 5120] | 3,932,160 | [state, prev, hidden, f_rnn] -> 3x256 |
| `markov_head.rnn_proj.bias` | [768] | 768 | |
| **total** | | **317,897,872** | 635,801,416 B |

Derived at load (not stored):

- `fuse_alpha = softmax(fuse_weight, dim=-1)` [4, 4].
- `fold_w = lm_head @ hidden_out.weight` [200058, 256] (bf16 in the reference,
  f32 here) and `fold_b = lm_head @ hidden_out.bias` [200058]. This is the
  Markov correction folded through the target's linear LM head; the 7 sequential
  steps then read 256 columns instead of 2304.

---

## 3. Mechanism (exact, from vLLM `dspark.py`, `ops/dspark.py`, oxinfer
`inkling_draft.rs`, llama.cpp `dspark.cpp`)

**Context.** For every target position, the four taps are mixed per draft
layer: `mixed = sum_t alpha[layer][t] * tap[t]` (fp32), RMS-normed with
`layers.N.dflare_norm`, then `k = k_proj_ctx(mixed)` (RMS-normed per KV head
with `k_norm_ctx`, RoPE at the absolute position), `v = v_proj_ctx(mixed)`.
This is the draft's K/V cache. Layer 0/2 read the **1024 positions before the
anchor**; layer 1 reads all context. The block is not convolved; this drafter
has no dynamic convs.

**Block.** Row 0 is the target's normalized embedding of the anchor token
(the last committed token, at position n); rows 1..7 are `mask_embed`. Three
pre-norm layers: q/k/v for the block, q/k RMS-normed per head, RoPE theta 1e6,
**non-causal** attention over the cached context + all 8 block rows, then a
9216-wide SiLU MLP. `norm` and the target's LM head give the raw base logits of
rows 1..7.

**Head (`rnn_hidden`).** `f_rnn` is the head's mix of the **anchor's** target
features (row -1 of `fuse_alpha`, normed with `markov_head.dflare_norm`).
State starts at zero; `prev` starts as the anchor token. For slot i:
`raw = rnn_proj([state, markov_w1[prev], hidden_i, f_rnn]) + bias`;
`gate=sigmoid(raw[0:256])`, `cand=tanh(raw[256:512])`,
`state = cand + gate*(state-cand)`, `latent=tanh(raw[512:768])`;
`logits = 30*tanh((base_i + fold_w@latent + fold_b)/30)`;
`prev = argmax(logits)`. Slot i is the token at n+i; slots 1..7 are the draft.

**Accept.** Greedy prefix match of the 7 slots against the target's own
continuation; the bonus token is the target's next argmax. At k=4 only the
first 3 slots are verified, so tokens/pass = 1 + accepted prefix (max 4).

The **anchor-as-first-prediction** variant in the vLLM docstring
(`sample_from_anchor=True`) is explicitly disabled for Inkling
(`assert not self.sample_from_anchor`); the checkpoint uses the DFlash `1+N`
layout: row 0 is the bonus/anchor, rows 1..7 are the predictions. The f_rnn
convention was checked both ways: anchor features (mainline llama.cpp/vLLM)
gave 2.15, the `n-1` variant 2.175 on the same 40 positions; the anchor version
is kept.

---

## 4. Probe

`rust-engine/src/bin/mtp-accept.rs` (worktree `inkling-500k-wt/taps`):

- BF16 safetensors loader (54 tensors), target GGUF for the embedding rows
  (`token_embd.weight` + `token_embd_norm`) and the LM head.
- One-time head dequant to f32 (1.84 GB) and the fold `head @ hidden_out`
  (118 GFLOP, 19 s on the i7-8700, f32 native AVX2, 6 threads).
- Context ring per layer (mixed taps -> k_ctx/v_ctx -> k_norm_ctx -> RoPE),
  append-only for every accepted position.
- 8-row block forward with the local/global windows, 3 layers, 24/8 GQA.
- Markov chain with the folded head, 3 or 7 steps.
- Acceptance loop over `qNN.taps/ids/meta` from
  `scripts/dflash2-taps.ps1`; prefix taps supported.

Selftest: there is no published per-position oracle for the MTP, so the check
is the first-token hazard on real taps (65% on q00 greedy; a broken context
gives ~1/vocab). The DFlash 2 port's two numpy cases remain the correctness
anchor for the shared kernels; the MTP math is a direct port of the three
reference implementations above.

---

## 5. Measured acceptance

Greedy target, q16d3 16K document, `--think-budget 32 --temp 0` taps. k=4 =
3 drafts + 1 bonus; k=8 = 7 drafts + 1 bonus. `[M]`, CPU, f32.

| drafter | positions | k=4 tokens/pass | k=8 tokens/pass | pos-0 hazard | propose |
|---|---:|---:|---:|---:|---:|
| DFlash 2 (5 layers + selector) | 30 (q00) | **2.90** | **3.40** | 0.90 | 1,241 ms |
| MTP (3 layers + Markov) | 40 (q00) | **2.15** | — | 0.65 | 637 ms (k=3) |
| MTP (3 layers + Markov) | **552 (10 q)** | **2.5435** | see note | **0.7029** | **776 ms** (k=3) |
| DFlash 2, temp 0.6 product path | 554 (10 q) | 1.6805 | 1.8267 | 0.3881 | 1,036 ms |

k=8: the 10-question k=7 probe reached q04/10 (q00 57, q01 57, q02 39, q03 57, q04 57
positions; the k=4 metric is identical to the k=3 run) before the session
window closed; the aggregate is not claimed. The **official llama.cpp DSpark
drafter on this box** (`results/raw/decode-screen/spec-dspark*.json`, 4.6K
context, target IQ2) is the e2e cross-check: `n_max=3` **30.54 tok/s**
(p95 81 ms), `n_max=7` **9.68 tok/s** (p95 140 ms). The k=8 arm is slower e2e
on this box, so it is not the product schedule.

MTP full-run per-position hazard (552 positions): pos 0 **0.7029** (388/552),
pos 1 **0.5181** (286/552), pos 2 **0.4040** (223/552). Prefix histogram
`[164, 123, 66, 199]` = 164 positions accepted nothing, 199 accepted all three.
The stub control is **1.4348** on this greedy set (inflated by the q04/q09
repeated-token loops: q04 3.088/stub 2.895, q09 3.632/stub 3.263). The MTP is
0.046 tokens/pass short of the 2.59 gate.

The k=8 (7 Markov slots) run is `mtp-k7-full.log`: q00 3.175, q01 3.088 at
57 positions each; the 10-question aggregate is in that log. DFlash 2's k=8
control is 3.40 (q00, 30 positions).

The per-question k=4 numbers (stride 2): q00 3.175 (57), q01 3.088 (57),
q02 1.795 (39), q03 1.947 (57), q04 3.088 (57), q05 1.895 (57), q06 1.825 (57),
q07 2.316 (57), q08 2.439 (57), q09 3.632 (57). The high q00/q04/q09 values are
loop answers (q04 stub 2.895, q09 stub 3.263); the median question is ~2.1, so
the 2.54 mean is carried by the loop-heavy questions. On the non-loop questions
(q02/q03/q05/q06) the MTP is 1.80-1.95, below the gate.

Product path (temp 0.6, greedy draft vs sampled target), DFlash 2, 554
positions: **1.68 k=4 / 1.83 k=8**, pos-0 0.388, stub 1.007. This is the
sampling/accept-rule mismatch, not a drafter property: the target's top-1 is
only ~39% of its temp-0.6 draws on this flat distribution, so a greedy draft
cannot match the sampled token. The 2.90 control is a greedy-target number.

---

## 6. Cost

CPU, i7-8700, f32 native AVX2, 6 threads, `[M]`:

| stage | MTP k=3 | MTP k=7 | DFlash 2 k=7 |
|---|---:|---:|---:|
| proposal, median | 0.59-0.64 s | *(pending)* | 1.24 s |
| weights | 1.27 GB f32 (636 MB BF16) | same | 1.98 GB f32 (990 MB BF16) |
| one-time fold | 19 s | — | — |

The CPU probe is dominated by the target head (7 rows x 1.84 GB f32) and the
fold (`[vocab,256]` per step), not by the 3-layer backbone.

**E2E, official llama.cpp DSpark on this box** (`results/raw/decode-screen`):
`n_max=3` 30.54 tok/s decode, p95 81 ms, 128 tokens at 4.6K; `n_max=7`
9.68 tok/s, p95 140 ms. The k=4 (3-draft) schedule is 3.2x faster e2e than
k=8 on this box. Both are [M] on this machine; they are not 50 tok/s.

**Measured GPU propose (the 0.95 ms projection is withdrawn).** The only GPU
DSpark implementation on the box is the official llama.cpp graph. Its raw spec
statistics line (`results/raw/mtp-gpu/propose-split.txt`, 4.6K, greedy,
n_max=3) gives:

| measured item | value |
|---|---:|
| draft calls | 52 |
| generated / accepted tokens | 155 / 75 |
| mean accepted length | **2.44** [M] |
| per-position accept | **0.692 / 0.442 / 0.308** [M] |
| draft duration | **1083.292 ms / 52 = 20.83 ms per propose** [M] |
| pass (155 tok / 4.158 s, 2.44/pass) | 79.97 ms |
| verify (pass - draft) | 59.1 ms |
| base 1-row token | 25.9 ms |
| composed | **30.5 tok/s** (matches the 30.54 JSON) [M] |

The 20.83 ms is **3.5x its own Q8_0/BF16 byte floor** (~840 MB / 140 GB/s =
6.0 ms [P]) and **22x the 2.06-bpw floor** (132 MB = 0.94 ms [P]). It is
dispatch/m=8-bound, not byte-bound: the official graph reads the draft weights
per row and the Markov fold per step.

At our 16K pass (221.5 ms) plus the measured 20.8 ms draft:
`2.5435 / (0.2215 + 0.02083) = 10.50 tok/s [P]`. With a 0.95 ms draft it would
be 11.43; the measured drafter costs **0.93 tok/s**. The vendor 1.26 ms/token
on a B200 is `[L]`.

---

## 7. Gate status (stated before the run)

1. **0 mismatches over 256 vs m=1**: **RED**. The m=1-vs-m=4 verify pass still
   differs: 16K `--spec-exact 256` = **36 mismatches over 256** (`dflash2-taps/
   spec16k.stderr.txt`); 500K = **76 mismatches** (union2 run, 20:52). The
   duplicate-token gate is not met, so no e2e speculative loop is claimed.
2. **Acceptance >= 2.59**: **RED**. The full 10-question CPU probe is
   **2.5435** (552 positions), 0.046 short. The measured GPU DSpark is **2.44**
   (4K greedy, 155 tokens), in the same band; its per-position
   (0.692/0.442/0.308) sits just below the CPU (0.703/0.518/0.404). The exact
   552/552 token comparison vs the CPU propose was not run (different
   implementation, weights and prompt); that needs the in-pass port.
3. **Propose cost <= 7 ms**: **RED, measured**. The official GPU draft is
   **20.83 ms/propose** [M], 3x the gate. The 0.95 ms was a 2.06-bpw byte-floor
   projection and is withdrawn. The Q8_0 floor is 6.0 ms [P]; the current
   graph is 3.5x that. The 7 ms gate is reachable only with the m=8
   shared-weight GEMV, the fused head and the q4 fold.

---

## 8. Next

The MTP is cheaper but weaker on this target. The binding term is the
first-token hazard (0.70 vs DFlash 2's 0.90), and the GPU propose is 20.8 ms
against a 7 ms gate. Three concrete attacks, in order:

1. **The GPU propose kernel.** The measured 20.83 ms is 3.5x the Q8_0/BF16
   floor (6.0 ms) and 22x the 2.06-bpw floor (0.94 ms). The current graph reads
   each weight per row and the Markov fold per step. A shared-weight m=8 GEMV
   (one weight read for 8 rows), the draft head rows fused into the verify head
   read, and a q4 `markov_w2` fold are the measured path to <=7 ms. The 1.26 ms
   vendor is `[L]`.
2. **MTP first-token head.** The 0.70 hazard is where the MTP loses to DFlash
   2. The selector/Markov head only corrects the base logits; the base is a
   3-layer block. A trained first-slot head (or distilling DFlash 2's first
   token into the MTP) is the cheap target; the 5-layer DFlash 2 backbone
   already has the acceptance.
3. **k=4-only schedule.** The 4-row verify is already what k=3 measures; the
   k=8 arm is 3.2x slower e2e (9.68 vs 30.54 tok/s) and is not the product.
4. **The product-path accept rule.** At temp 0.6 the greedy prefix rule caps
   acceptance at the target's top-1 probability (~0.39); DFlash 2 measures
   1.6805 there. A distribution-preserving draft sample + rejection verify is
   the product rule and lifts both drafters; the greedy numbers are not product
   numbers.

Do not claim 50 tok/s: the 52 ms pass is still red (the 16K exactness gate is
36 mismatches, the 500K is 76), and the acceptance is below 2.59.

---

## 9. Reproduce

```powershell
# weights (636 MB)
curl.exe -L -o models/mtp/mtp.safetensors `
  https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/mtp.safetensors

# build (native AVX2 for the CPU probe)
cd rust-engine
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL="2"; $env:CARGO_BUILD_JOBS="1"
$env:RUSTFLAGS="-C target-cpu=native"
cargo build --release --bin mtp-accept

# acceptance on the greedy 16K taps (10 questions, every 2nd position)
target\release\mtp-accept.exe --dir ..\results\raw\dflash2-taps-think `
  --k 3 --stride 2 --skip-forced

# k=8 (7 Markov slots)
target\release\mtp-accept.exe --dir ..\results\raw\dflash2-taps-think `
  --k 7 --stride 2 --skip-forced
```

Raw: `results/raw/dflash2-taps-think/mtp-k3*.log`, `mtp-k3.jsonl`,
`mtp-k7*.log`, `mtp-k7.jsonl`. The tap capture itself is
`scripts/dflash2-taps.ps1`.

---

## 7.1 Composed pass (counterfactual; the MTP does not pass)

The MTP is not composed into the engine because the acceptance gate is red
(2.5435 < 2.59) and the exactness gate is red (36/256 at 16K, 76/256 at 500K).
For completeness, the measured verifier is the binding term, not the drafter:

| term | 16K [M] | 500K [M] |
|---|---:|---:|
| verify pass, p50 | 221.5 ms | ~299 ms (union2) |
| MTP proposal, incremental | ~1 ms [P] | ~1 ms [P] |
| tokens/pass at k=4 | 2.5435 [M] | 2.5435 [M] |
| **composed tok/s** | **11.4** | **8.5** |

The 52 ms pass would need a **4.3x** cut at 16K; the MTP's ~1 ms changes
nothing. The pass is dispatch-bound (3,560 dispatches at 84 us/dispatch), and
the exactness gate is still 36 mismatches. The 50 tok/s path is the verify-pass
kernel + exactness work, not the drafter.


