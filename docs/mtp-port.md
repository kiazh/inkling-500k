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



---

## 10. Full A(k) on the 552 positions (Dec 4, CPU, no card)

Same 10-question / 552-position / stride-2 / skip-forced greedy set as the
2.5435 k=4 number.  The probe now uses the **vendor pre-folded** `markov_w2`
from `models/atomic/dspark-Inkling-2-Mini-Q8_0.gguf` (BF16 [200058,256] +
F32 bias), the HF layers as BF16, and the target head as IQ4_XS; A(4)
reproduces 2.5435 to **-0.011**, so the fold swap is neutral.  Raw:
`results/raw/dflash2-taps-think/mtp-k7-q*.log`, `mtp-agg.txt`.

| k | A(k) | 95% CI | cap |
|---|---:|---|---:|
| 4 | **2.5326** | [2.4285, 2.6367] | 3 drafts |
| 6 | **2.9221** | [2.7706, 3.0736] | 5 drafts |
| 8 | **3.2138** | [3.0168, 3.4107] | 7 drafts |

Prefix histogram (accepted drafts): `[166, 121, 70, 79, 17, 14, 9, 76]`
(n=552).  The 76 positions that accepted all 7 are the loop answers
(q04 A8 5.37, q09 6.51); the non-loop questions are 1.82-2.91.

Conditional per-slot hazard `p_j = P(slot j | slots < j matched)`:

| slot j | reach_j | reach_j/n | p_j |
|---:|---:|---:|---:|
| 0 | 552 | 1.0000 | **0.6993** |
| 1 | 386 | 0.6993 | 0.6865 |
| 2 | 265 | 0.4801 | 0.7358 |
| 3 | 195 | 0.3533 | 0.5949 |
| 4 | 116 | 0.2101 | 0.8534 |
| 5 | 99 | 0.1793 | 0.8586 |
| 6 | 85 | 0.1540 | 0.8941 |

The k=4 A uses slots 0-2, k=6 slots 0-4, k=8 slots 0-6.  The unconditional
slot match `q_j` (the earlier "0.70/0.52/0.40") is the prefix reach, not the
hazard: q0 0.6993, q1 0.4801, q2 0.3533, q3 0.2101, q4 0.1793, q5 0.1540,
q6 0.1540.  Stub A(4) = **1.4348** (the q04/q09 loops inflate it).

### 10.1 Slot-0 arms

**(a) temp-0.6 sampling / exact rejection.**  The MTP's slot-0 probability of
the target's greedy token at T=0.6 is **q0 = 0.6848** [M] (mean over 552),
below the argmax hazard p0 = 0.6993.  With the measured later hazards the
exact-rejection slot-0 arm gives A(8) **3.168** [P] — a small loss, not a gain.
A longer first-slot candidate list: recall@1 0.6993, @8 0.8587, @32 0.9167,
@64 0.9402, @128 0.9565, @256 **0.9692** [M].  The optimistic upper bound
(tree verify, same later hazards) is A(8) **4.068** at top-256, 4.028 at
top-128, and **4.166 with a perfect slot-0** — **below the 4.2 gate**.  The
slot-0 fix alone cannot reach 4.2 because the later hazards cap the tail.

**(b) DFlash 2 slot 0 + MTP slots 1+.**  On q00's first 30 stride-2 positions
(the same positions), the DFlash 2 slot-0 is 24/30 = 0.80, the MTP hybrid
gives **A(4) 2.600, A(6) 2.767, A(8) 2.800** [M] [2.266, 3.334], while the
DFlash 2 alone on those positions is **2.567 / 2.999** and the MTP alone on
q00 is **3.158 / 3.439**.  The hybrid is **worse than either**: replacing the
MTP's slot-0 token breaks its Markov state chain (the hybrid p1/p2 fall to
0.625/0.60 from the MTP's 0.851/0.900).  It is not a viable cheap fix.

**(c) Neither moves the gate.**  A(6)=2.922 and A(8)=3.214; the 95% upper
bounds 3.074 and 3.411 are below 4.2.  The binding terms are the overall
drafter (later slots on non-loop text) and the loop-heavy per-question spread,
not slot 0 alone.  The DFlash 2 control's 2.90/3.40 is q00's **consecutive**
30 positions; on q00's stride-2 30 the DFlash 2 is 2.567/2.999 [M], so the
2.90/3.40 is not a like-for-like stride-2 control.

### 10.2 Gate and the 50 arithmetic

Gate stated before the numbers: **A(6) or A(8) >= 4.2** with the target's
greedy tokens accepted.  **RED**: A(8)=3.214 [3.017, 3.411]; A(6)=2.922
[2.771, 3.074].  Even a perfect slot-0 candidate list is capped at 4.166.

At the measured A(8)=3.214, the task's 12.8 GB pass at 133 GB/s (96 ms) gives
**33.5 tok/s**, not 50.  50 tok/s at that pass would need A=4.8 (the vendor
[L] number), or a 64 ms pass (200 GB/s) at A=3.21.  The acceptance
multiplier, not the pass bandwidth, is the binding term at this state.

### 10.3 Next

1. **A like-for-like DFlash 2 A(k) on the 552 stride-2 positions.**  The
   2.90/3.40 control was consecutive q00; the q00 stride-2 sample is
   2.567/2.999.  This decides whether the MTP is actually behind the 5-layer
   drafter on the same positions.
2. **A trained later-slot head (slot 3 especially, p3 0.595; and the non-loop
   questions 1.8-2.9).**  The slot-0 head is not the only lever; a tree/verify
   candidate list at slot 0 alone cannot reach 4.2.
3. **The product-path accept rule** (T=0.6 distribution-preserving) remains
   separate; the greedy numbers here are not product numbers.
4. **0/256** is unchanged RED (36 at 16K, 76 at 500K); no e2e claim.


## 11. Exact rejection at T=0.6 on the 554-position fixture: A(8) 1.974, gate RED

Fixture: the 10-question / 552-position 16K fixture, temp 0.6, decode 128,
`--skip-forced` (the 9 forced end-of-thinking steps excluded), stride 2.  The
target's T=0.6 distribution `p_i` is the softmax of the dumped per-step logits
(`results/raw/dflash2-t06-logits`, 1.17 GB); the drafter's `q_i` is the
teacher-forced MTP chain on the same target prefix (`qNN.qlogits`, 7 rows x
200058 f32, 2.89 GB, manifest with sha256 in `dflash2-t06-qlog`).  The dump
reproduced all 10 `qNN.ids` bit-for-bit against `dflash2-taps-t06` (sha256),
so it is the same trajectory.

Rule: accept draft `x` with `min(1, p(x)/q(x))`; on reject sample the residual
`max(0, p-q)` and stop the block.  The output law is exactly `p`; the expected
accepted drafts at slot `i` are `a_i = 1 - TV(p_i, q_i)` and
`A(k) = 1 + sum_{i<k-1} prod_{j<i} a_j`.  This is the measured estimate [M];
the residual/conditional terms are exact only under the usual per-slot
independence, which the prefix conditioning makes an approximation.

| k | A(k) rejection | 95% CI | greedy-draft control (same p) |
|---:|---:|---|---:|
| 2 | 1.5082 | [1.4761, 1.5403] | 1.3339 |
| 3 | 1.7569 | [1.7024, 1.8113] | 1.4856 |
| 4 | **1.8713** | [1.8024, 1.9402] | 1.5578 |
| 6 | 1.9563 | [1.8716, 2.0410] | 1.6119 |
| 8 | **1.9742** | [1.8846, 2.0638] | 1.6282 |

Per-slot acceptance / hazard (1-a) / median a:

| slot | a_i | hazard | median |
|---:|---:|---:|---:|
| 0 | 0.5082 | 0.4918 | 0.5205 |
| 1 | 0.3908 | 0.6092 | 0.2582 |
| 2 | 0.2972 | 0.7028 | 0.1009 |
| 3 | 0.2727 | 0.7273 | 0.0705 |
| 4 | 0.2407 | 0.7593 | 0.0365 |
| 5 | 0.2386 | 0.7614 | 0.0272 |
| 6 | 0.2274 | 0.7726 | 0.0334 |

Per-question A(8): 1.903, 1.760, 1.953, 2.148, 1.785, 1.820, 2.294, 1.779,
2.619, 1.728 (q00-q09); the spread is the same loop-heavy pattern as §10.

**TV check: GREEN.** The exact-rule output pmf vs `p` over the first 100
distributions is max **5.55e-17**, mean 5.70e-19, and a 100-token empirical
rejection sample at q00/pos0 has TV **0.0021** (binomial noise ~0.05).

**Gate: RED.** A(8) 1.974 [1.885, 2.064] is far below 3.6.  Slot 0 is the
best slot (0.508) and slots 2-6 collapse to 0.23-0.30; a perfect slot 0 caps
A(8) at **2.55**, a perfect tail caps it at **4.56** - both slots 0 and 1-2
must improve, not one.  Note the shipping graph currently has 3 `ARGMAX` in
the propose, i.e. greedy drafts; 1.974 is the value **with a T=0.6-sampled
draft**.  The greedy-draft control is 1.628, so implementing the sampled
draft is worth +0.35 A by itself.

At the new 9.14 ms draft (§12) the clean pass is `2.44 / 33.9 = 72.0 ms`, so
50 tok/s needs A=3.60 exactly and A=1.974 gives **27.4 tok/s**.  The cost cut
did not move the 50 wall: acceptance is now the only binding term.

## 12. Draft cost: Q4_K_M 9.14 ms, 213 dispatches, head-bound

Paired clean screens (same config, greedy, n_max=3, 4.6K):

| draft | file | dur/call | decode | p95 |
|---|---:|---:|---:|---:|
| Q8_0 + BF16 fold | 0.47 GB | 20.83 ms | 30.54 tok/s | 81 ms |
| Q4_K_M | 0.21 GB | **9.14 ms** | **33.90 tok/s** | 72.1 ms |

**Gate `propose <= 10 ms`: GREEN** (9.14), by the Q4 pack, not by a fused
kernel.  Acceptance was unchanged on the 128-token screen: 75/155, 2.44,
per-pos (0.712, 0.442, 0.288) vs Q8 (0.692, 0.442, 0.308).

The 11.7 ms gap is **not** the fold bytes (Q8 fold 307 MB -> Q4 86 MB would be
~1.7 ms at 133 GB/s; the byte floors are 5.63 vs 3.46 ms including the shared
246 MB head).  Under `GGML_VK_PERF_LOGGER` both drafts run at ~24 ms/call and
the difference vanishes, so the clean gap is a **VRAM-fit cliff** (7.90 GB
target + 0.47 GB draft + KV/compute vs 10.2 GB free).  Q4 fits; Q8 streams.

Perf-logger attribution of one steady Q4 propose - **213 dispatches**, 16.57 ms
serialized (clean wall 9.14), top 3: **shared target head 6.95 ms (42%)**,
**3 MTP layers 4.12 ms (25%)**, **ARGMAX x3 1.96 ms (12%)**; then attention
1.75 (11%) and the Markov fold 0.68 (4%).  The fold is only 3 matvecs at
n_max=3, so the "per-slot fold reads" hypothesis is wrong at this block size;
the shared 246 MB `iq4_xs` head is the dominant term.  Dispatch overhead is
only 1.23 us x 213 = 0.26 ms, so a megakernel alone cannot reach 7 ms.

**Path to 7 ms [P]:** two-stage ARGMAX + T=0.6 sampling fused into the fold
epilogue (1.2 -> 0.2, also implements the sampled draft) + persistent fold
rows in LDS across the 3 Markov steps (0.7 -> 0.3) + denser layer GEMV
(-0.5-0.8) = 6.8-7.3 ms.  Head batching with the verify graph (-2, one 7-row
read) is the stretch to ~5.  The Q8_0 layer kernel is faster than q4_K here
(1.71 vs 2.43 ms FFN), so a mixed Q8-layer/Q4-fold pack is the next test.

## 13. Next

1. Re-measure §11 with the **Q4_K_M** weights (q4_K dequant of w1/w2 in the
   probe): the 1.974 is BF16/Q8-fold; the shipping fold is 4.65 bpw.
2. Fuse the sampling tail and replace the 3 ARGMAX with T=0.6 sampling - it
   is both the rule implementation and a ~1 ms cut.
3. Persistent-fold + layer-fusion kernel to 7 ms; then head batching.
4. Train/distill the Markov head at T=0.6 on the 554 positions; the measured
   0.49/0.61 first-two-slot hazard is the binding term for 50 tok/s.

## 14. Draft LM-head vocabulary prune (d2t): 64k blocks, A -0.34%, cost unmeasured

The technique [L, `tools/inference-optimisation-skill`]: prune the draft's LM
head to the most-used vocabulary blocks; the target still verifies the full
vocabulary, so the output law is unchanged.  The fork already supports it:
`dflash.cpp` creates an optional draft `output.weight` of
`{n_embd, n_vocab_draft}`, and when a `d2t` I64 tensor is present,
`build_logits` scatters the draft logits to the full vocabulary with `-inf` on
cold rows (and `build_dspark_markov_head` scatters the Markov bias the same
way).  No C++ change was needed; the draft GGUF carries the pruned tensors.

**Coverage.**  Sample: 14,352 emitted target tokens, 1,651 distinct, from the
three `qa-500k-dense*.jsonl` transcripts (exact `answer_ids`) plus the 30 tap
sequences (greedy + T=0.6).  Hot sets are the top N/256 contiguous 256-id
blocks; rows are copied verbatim (IQ4_XS head row 1224 B, Q4_K fold row 144 B),
so pruning is lossless for the surviving rows.

| budget | blocks | hot ids | emitted cov | 554-pos cov | draft argmax hot | A(4) | A(8) | greedy acc slots |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8k | 32 | 8,058 | 71.27% | 68.28% | 87.18% | 1.3775 | 1.3590 | 0.17793 |
| 16k | 64 | 16,250 | 82.66% | 79.06% | 91.28% | 1.5653 | 1.5821 | 0.18953 |
| 32k | 128 | 32,634 | 93.17% | 92.73% | 97.89% | 1.7683 | 1.8175 | 0.20191 |
| **64k** | **256** | **65,402** | **99.14%** | **98.89%** | **99.54%** | **1.8650** | **1.9675** | **0.20835** |
| none | 782 | 200,058 | 100% | 100% | 100% | 1.8713 | 1.9742 | 0.20784 |

A is the exact-rejection acceptance at T=0.6 with q renormalized over the hot
rows; the output law remains p.  64k costs **-0.34% A8** and changes the
greedy accepted count by **+2/3878** slots (a cold full-vocab argmax is
sometimes replaced by a hot token the target accepts).  32k costs -7.9% A8,
so it fails "acceptance unchanged".  The 64k coverage is sample-limited: the
broad sample used only 349 of 782 blocks, so 256 blocks cover 99.1%, not 100%;
a general corpus needs a wider hot list (code/multilingual blocks are absent).

**Pruned GGUF** (`scripts/build-pruned-draft.py`, 273.4 MiB vs 204.2 Q4):
`output.weight` IQ4_XS [2304, 65402] 80.1 MB; `markov_w2.weight` Q4_K
[256, 65402] 9.4 MB; `markov_w2.bias` F32 0.26 MB; `d2t` I64 0.52 MB;
`markov_w1` stays full [256, 200058] because it is indexed by the full token
id.  The target head is untouched.

**Propose split.**  Before: 9.14 ms clean, 213 dispatches.  The perf logger's
16.57 ms block is head 6.95 (42%), 3 MTP layers 4.12 (25%), ARGMAX x3 1.96
(12%), attention 1.75 (11%), fold 0.68 (4%), rest ~1.1; the logger inflates
the many small ops, so the head's clean share is between 3.84 and 6.95 ms.
After 64k prune [P]: head rows 32.5% -> 2.25 ms, fold 32.7% -> 0.22, d2t
fill/scatter ~0.1, everything else unchanged; projection **4.4-6.5 ms**.  The
`<=5 ms` gate is **not measured**.

**The GPU A/B attempted before the pass-window stop is invalid.**  On the
Nov 28 static build the draft is 17.03 ms/call (vs 9.14 on the Nov 27
shared-lib deploy), so the binary confounds the prune by 1.9x.  In that same
window hot32 ran 7.43 ms/call (a 2.3x draft cut) but its target was contended
(prefill 49 vs 140 tok/s) and hot64 was killed by the watchdog before its
statistics.  The fast Nov 27 deploy (`llama.dll` + `ggml-vulkan.dll`) predates
`d2t`; the fast shared-lib build must be rebuilt with it.  No server is
running and none will start until the 500K pass window is released.

**Draft length at 500K.**  A(k+1) from the 552-position T=0.6 curve; pass =
74.3 ms anchor + 88.23 ms/extra row (74.3 = 500K single-row p50, 339 = the
measured 4-row pass) [M endpoints, P interpolation]; draft = 9.14 + 0.6(k-3).

| drafts k | A(k+1) | pass ms | draft ms | tok/s |
|---:|---:|---:|---:|---:|
| **1** | 1.5082 | 162.5 | 7.94 | **8.85** |
| 2 | 1.7569 | 250.8 | 8.54 | 6.78 |
| 3 | 1.8713 | 339.0 | 9.14 | 5.38 |
| 4 | 1.9291 | 427.2 | 9.74 | 4.41 |

k=1 wins by +65% over k=3; a through-origin pass model also gives k=1, and at
4.6K k=1 still wins at T=0.6 (29.2/26.5/23.1/20.1).  The low T=0.6 acceptance,
not the context, makes the first draft the only one that pays.

**Next.**  (1) Rebuild the fast Nov 27 shared-lib configuration with `d2t`,
then run one clean baseline-vs-hot64 screen (propose ms, acceptance, p95) when
the pass window is released.  (2) Measure the 500K pass at 2/3/5 rows to
replace the 88.2 ms interpolation.  (3) The 64k hot list is sample-limited;
extend the frequency corpus before shipping.
