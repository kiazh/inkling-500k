# QSA port: what Qwen3.8-Flash-Next's sparse attention is, and what survives on Inkling

Date 2026-11-29. Follows the finding in `docs/engine-survey.md` (`511acf4`): Strata 0.1.39
runs Qwen3.8-Flash-Next 125B at 476,820 context on one 4090 at 122.0 tok/s, reading
"~2K selected positions" instead of the prefix.

Method: their repo and the model's own technical report, not summaries; then one CPU
measurement on our real 128K dump to test whether the same budget would work on Inkling.
No GPU job. All quotes are from the sources named in §7.

**Answer in three lines.**

1. **QSA is the model, not the engine.** It is Qwen3.8-Flash-Next's trained attention:
   a 4-head MQA indexer scores 4-token micro-blocks, a per-query top-512-block selection
   (2,048 tokens) feeds an *exact* softmax. Qwen trained it with 2B tokens of indexer
   distillation plus **200B tokens of sparse continued pretraining** at 256K.
2. **It cannot be bolted onto Inkling at 2K.** Measured on our own dump with an *oracle*
   that knows the true attention mass: at QSA's budget the layer-shared set at QSA's block
   granularity gives **49% mean output error** at 0.4% of keys (the 500K-equivalent budget)
   and **30%** at 1.6% (our dump's scale); even a per-head oracle is 19% / 12%. QSA works
   because its softmax was trained to be that concentrated, and because 36 of its 48 layers
   hold a full-prefix recurrent state.
3. **The port is the token-granular selector we already measured — not the 2K, and not the
   block.** Block granularity is a *gather* trick with a measured price: in the per-KV-head
   shape it needs ~2x the KV bytes for the same error (oracle: 7.41% at 12.7% of keys
   block-granular vs 5.37% token-granular), which cancels the 1.5 ms it saves on the scan.
   Token-granular pq88w at 500K: 1.32 GB/token versus 4.61 GB today.

---

## 1. What QSA actually is

### 1.1 The selection: a learned block scorer, top-k on blocks, exact softmax after

From the Qwen3.8-Flash-Next technical report (§2.1.2, Eqs. 12-19):

- The indexer is **MQA with 4 query heads and 1 shared key head**, 128 dims, partial RoPE
  on 64 of them. Keys are projected once, then **average-pooled over non-overlapping blocks
  of r = 4 tokens**, RMSNormed, and RoPE'd at the block's *first* position.
- Score for query i, block b: `I_ib = sum over 4 heads of ReLU(q_i^h . k_b)`, and `-inf`
  unless the block is fully observed (`p_b + r - 1 <= i`). **No softmax, no 1/sqrt(d), no
  learned per-block bias in the published form** (the engine accepts an optional bias; this
  model's formula has none).
- `B_i = TopK_{K_B}({I_ib})` with `K_B = ceil(K/r) = ceil(2048/4) = 512` blocks. Selected
  blocks expand to token indices and are truncated to K = 2,048 tokens; **the tail tokens of
  the final incomplete block are always included**.
- Core attention is then an **exact softmax over the selected set only**. Strata's kernel
  header is explicit: "A cell that is not gathered does not exist for `qsa_attend`, which is
  how the top-k mask is realised: the source fills the kq mask with -inf". There is no
  fusion, no centroid, no approximation inside the attention itself.

Model card, same numbers: "Indexer Structure: MQA with 4 Query Heads and 1 Shared Key Head
... Budget: **512 blocks or 2048 tokens**"; "Rather than selecting individual tokens for
processing, QSA operates at the micro-block level."

**One set per query token, shared by all 24 query heads.** The score sums over the indexer's
4 heads before the top-k, so the union across heads is exactly 2,048 tokens — not 8x or 24x
that. (This kills one of the four hypotheses in the brief, §2.)

Strata adds one optimisation of its own: MTP reuses the top-k indices across speculative
steps (the model card and Tech Report §2.1.2 both say so), and their decode selection is a
4-pass radix select over blocks "each weighted by its cell count".

### 1.2 Trained, not post-hoc — and what the training was

Tech Report §2.1.2, "Training Details":

- **Stage 1, dense distillation.** The full-sequence attention distribution (summed over
  teacher heads, L1-normalised, **max-pooled to block granularity**) is distilled into the
  indexer by KL: `L_KL = D_KL(a_hat_i || softmax(I_i))`. Indexer only, 1,000 steps, lr 1e-3,
  8 sequences of 256K per step ≈ **2B tokens**.
- **Stage 2, sparse training.** The indexer selects top-K_B blocks, the backbone attends
  only to them (plus the tail), and **the whole backbone and the indexer are trained jointly
  for 8,000 steps at lr 2.5e-5, 96 sequences of 256K per step ≈ 200B tokens**.
- Fig. 4: the QSA and full-attention LM-loss curves sit on top of each other with a
  per-step gap "on the order of 1e-4".

So the answer to "does it need architecture support" is yes, and the support is a CPT
budget, not a flag. The indexer is a new module with its own weights (`indexer.q_proj`,
`indexer.k_proj`); every full-attention layer in the backbone *and in the MTP module* is
replaced by QSA. `ref` geometry in Strata's header: `n_head 24, n_head_kv 2, head_dim 256,
n_rot 64, idx_n_head 4, idx_dim 128, idx_block 4, idx_top_k 2048`.

### 1.3 What the selection costs, and how it scales

Three independent numbers, all from their repo:

| Source | Number | At |
|---|---|---|
| `qsa.hpp` (per-token path, before the block kernels) | 0.1-0.2 ms **per QSA layer per token** | 32K |
| `qsa_select.hpp` (the same, stated as a phase) | "1-2 ms of a decode token" (12 layers) | 32K |
| `QSAROWS.md` micro-bench, `qsa_block_scores` | 47.2 us (2080 Ti) / 73.4 us (3060) **per layer** | 131K |
| `QSAROWS.md`, 12 QSA layers | 0.57 ms (2080 Ti) / 0.88 ms (3060) per token | 131K |

**It scales linearly with context**, because the scorer is one warp per (query, block) over
`n_kv / 4` blocks: 32,769 blocks at 131K, 5.7x that at 750K. And it costs bytes: indexer
keys are 512 B per block per layer, fp32, i.e. **128 B per token per layer = 1.5 KiB per
token over the 12 QSA layers = 732 MB read per token at 477K**. That is 15x the selected KV
it feeds (50 MB fp16 / 14 MB at q4).

Their own bench table lets us check that arithmetic against a measurement. Decode falls from
**129.8 tok/s at 119,233 tokens to 122.0 at 476,820** (7.704 -> 8.197 ms/token). The slope is
**0.493 ms / 357,587 tokens = 1.38 ns per token of context**. An fp32 indexer scan of
1,536 B per token-of-context at ~1.1 TB/s predicts 1.4 ns. The residual context-dependence
of their "flat" decode **is** the indexer scan, and it is fp32 — which is why the survey is
right that it is *nearly* flat (a 6% drop 120K -> 480K) and wrong that it is free.

### 1.4 Quality versus full attention, and where

Tech Report Table 2 (8 short-context benchmarks: MMLU-Pro, SuperGPQA, MATH, GSM8K, BBH,
MMMLU, EvalPlus, MultiPL-E): full attention 75.9 avg, QSA **76.8**. Seven of eight at or
above the dense baseline.

Tech Report Table 3 (long context):

| | RULER ≤128K | 128-256K | 256-512K | 512K-1M | MRCR 128K | 256K | 512K | 1M | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Full Attn | 99.84 | 99.81 | 97.65 | 90.08 | 97.14 | 94.20 | **30.66** | **20.71** | 78.76 |
| w/ QSA | 99.89 | 99.62 | 98.95 | **93.00** | 95.98 | 93.00 | **40.53** | **26.44** | **80.93** |

Two things matter there. QSA is not worse at any length — it is *better* past 512K, because
a 2K exact softmax over well-chosen blocks beats a dense softmax whose mass has been spread
thin by RoPE extrapolation. And **both** collapse on MRCR at 512K-1M (30.7 and 40.5 out of
100): 2K positions do not make 1M easy, they make it possible.

Tech Report also states the kernel-level speedup at 1M: **7.6x prefill, 4.9x decode versus
dense attention**, and that prefill's indexer cost is O(n²/r) instead of O(n²) because keys
are compressed by r before scoring.

---

## 2. The conflict with our own measurement, resolved by measurement

Our 500K softmax is not sparse: 18 of 24 heads have 180K-500K keys above 1e-6 weight, the
top 64K keys hold only 17-73% of the mass, and 1-1e-7 needs all 245 blocks
(`docs/MASTER-HANDOFF.md`, "Top-k V sum rejected by measurement"). Exact top-k cannot hold
cos ≥ 0.99999.

If that is true, how can 2,048 positions work for them? The brief lists four hypotheses.
Three are ruled out by their own code and paper, and the fourth is confirmed — with a second
cause they do not advertise.

**Ruled out: "selection is per-head, union ≫ 2K".** The indexer sums over its 4 heads before
the top-k (Eq. 15-16; `qsa_index` in `qsa.hpp`: `score[j] = bias + sum_h Relu(dot(...))`).
One set of 2,048 tokens per query token per layer, shared by all 24 query heads.

**Ruled out: "they approximate rather than select".** Core attention is an exact softmax
over the gathered cells; unselected cells get weight exactly zero (`qsa.hpp` PROPERTY 8
reference). The compression is in the *scorer* (4-token pooling, 128-dim MQA), not in the
attention.

**Ruled out: "their quality is lower and they report the gap".** Table 2 and Table 3 above:
no gap at 262K, a gain past 512K.

**Confirmed: their model was trained so its softmax is genuinely concentrated.** Stage 1
distils the dense distribution into the indexer, Stage 2 spends 200B tokens teaching the
backbone to live on 512 blocks. A dense-trained model's mass is spread; a QSA-trained
model's is not, by construction.

**The second cause, which the survey missed: 36 of the 48 layers carry the whole prefix.**
The model card's layout is `12 x (3 x (Gated DeltaNet -> MoE) -> 1 x (QSA -> MoE))`. The
technical report says it plainly: "Decode is dominated by memory traffic, which is why the
GDN layers keep a fixed-size recurrent state". So the 2K softmax is *not* the model's only
memory of the prefix — it is the exact-retrieval layer on top of a linear recurrent state
that sees everything. Inkling has no such layer: 8 global visits plus 40 sliding-window
visits at 1,024 tokens (`docs/AUTONOMOUS-REPORT.md`, engine phase table). Our 8 global
layers are the *only* full-context path, which is exactly why their softmax is dense.

### The measurement: an oracle at QSA's budget, on our dump

New binary `rust-engine/src/bin/attn-qsa-oracle.rs`. On the real 128K dump (layer il=5, 128
queries, 129,152 keys, 3,072 query-head pairs, same q4 dequant and same bias as
`attn-readsel`), it ranks keys by the **true softmax mass** — an oracle no learned selector
can beat — reads the top-K, and computes the exact renormalized output error per head.

Four arms: `shared` (one set per query, all 24 heads — QSA's structure), `blocks4` (the same
but whole 4-token blocks — QSA's granularity), `per-kv` (one set per KV head), `per-head`
(one set per query head, the absolute ceiling). A fifth, `kv-blk4` (per-KV-head, whole
blocks — the shape we would ship), is measured in §3.2a because it answers a different
question.

| budget | read % | arm | mean err | p90 | worst (t,h) | mass captured |
|---:|---:|---|---:|---:|---:|---:|
| 512 | 0.40% | shared | **42.63%** | 75.18% | 161.56% (56,15) | 23.8% |
| 512 | 0.40% | blocks4 | **49.10%** | 85.46% | 232.98% (117,15) | 17.2% |
| 512 | 0.40% | per-kv | 25.19% | 45.64% | 119.27% (50,3) | 38.9% |
| 512 | 0.40% | **per-head** | **19.00%** | 35.31% | 79.31% (110,3) | 46.6% |
| 2048 | 1.59% | shared | 25.44% | 45.51% | 112.03% (28,4) | 35.5% |
| 2048 | 1.59% | blocks4 | 30.08% | 52.33% | 123.51% (124,4) | 27.8% |
| 2048 | 1.59% | per-kv | 15.28% | 28.79% | 73.88% (47,0) | 53.3% |
| 2048 | 1.59% | **per-head** | **11.60%** | 22.80% | 58.26% (47,0) | 61.2% |
| 8192 | 6.34% | shared | 14.50% | 25.99% | 63.74% (28,4) | 50.8% |
| 8192 | 6.34% | per-head | 6.01% | 12.94% | 37.27% (25,0) | 76.7% |
| 16384 | 12.69% | shared | 10.21% | 18.24% | 43.67% (47,0) | 60.6% |
| 16384 | 12.69% | per-head | 3.83% | 8.93% | 27.43% (25,0) | 84.4% |
| 32768 | 25.37% | shared | 6.38% | 11.32% | 31.20% (25,0) | 72.6% |
| 32768 | 25.37% | **per-head** | **2.03%** | 5.13% | 16.90% (25,0) | 91.5% |
| 65536 | 50.74% | per-head | 0.70% | 1.93% | 7.03% (25,0) | 97.2% |

Three readings of that table:

1. **The tool reproduces our published anchors**, so the oracle is measuring the same thing
   `attn-readsel` measures: per-head 25.37% -> 2.03% here versus 2.07% own-set / 1.22%
   union at 25% in `docs/read-sparse.md`; per-head 12.69% -> 3.83% versus the interpolation
   between the 3.36% (10%) and 2.30% (15%) rows.
2. **QSA's budget fails on this model by a wide margin, and no selector can rescue it.**
   At 2,048 tokens the *oracle* gives 25% mean error token-granular and 30% at QSA's block
   granularity in QSA's own structure, and 12% even with an independent set per head. Our
   measured error at the smallest working point (10% per head, 23.06% union, 4.82% with the
   pq88w sketch) is 4.82%; at 0.4% of keys the curve is off the chart in the wrong direction.
3. **The dump is 129K, so 2,048 tokens is 1.59% of keys — 3.9x more generous than the same
   budget at 500K (0.41%).** The 0.40% row is the honest analogue of Strata's 477K run on a
   model like ours: 42.6% error shared / 19.0% per-head oracle. The 500K number would be
   worse, not better.

**Verdict on the four hypotheses:** (1) trained sparsity — confirmed, that is the mechanism;
(2) they eat a quality loss — false, they report none and two benchmark tables agree;
(3) per-head union ≫ 2K — false, one shared set per query; (4) approximation/fusion — false
for the attention, true for the architecture (36 GDN layers hold the prefix). Our model
differs on both axes that matter: no trained indexer and no linear global state.

---

## 3. The port decision

### 3.1 Post-hoc QSA at 2K on Inkling: no

Not "expensive", not "risky" — measured at 25% output error for the structure QSA uses, with
perfect knowledge of the mass. Nothing we can build post-hoc beats an oracle.

### 3.2 What is portable, and it is worth having

**(a) Micro-block scoring and block-granular gather — measured, and it loses at r = 4.**
QSA's r = 4 pooling exists to cut the indexer's O(n²) to O(n²/r). On our side it would attack
two measured problems at once:

- the *selector scan*: 2.02 ms/token at 500K for pq88w (`docs/read-selector.md`), 32x the
  scan of a 4-token block sketch, ALU/latency-bound at a measured 127 GB/s;
- the *gather*: the only measured sparse gather is 34 GB/s, latency-bound on one workgroup
  reading 25% keys (`docs/read-sparse.md`). A 4-token block makes every selected key 4
  consecutive rows (4 x 128 B per head at q4), which is the difference between scattered and
  strided.

**The price, measured in the shape we would ship (new `kv-blk4` arm, one set per KV head,
whole blocks, oracle-ranked):**

| budget | read % | per-KV token-granular | per-KV block-granular | penalty |
|---:|---:|---:|---:|---:|
| 2048 | 1.59% | 15.28% | 19.12% | +3.84 |
| 8192 | 6.34% | 8.18% | 10.74% | +2.56 |
| 16384 | 12.69% | 5.37% | 7.41% | +2.04 |
| 32768 | 25.37% | 3.00% | 4.60% | +1.60 |
| 65536 | 50.74% | 1.12% | 2.31% | +1.19 |

So at our quality point the block design needs **~2x the KV bytes** (12.7% token-granular is
5.37%; block-granular reaches 5.37% only near 22-25%). That is +1.06 GB and +4.2 ms at
255 GB/s, against 1.5 ms saved on the scan. **Token granularity wins on time by ~2.7 ms**,
and the block arm also carries a heavy tail (a p99 of 26-30% and a worst pair of 86% at
16K-65K, where one head's mass straddles block boundaries).

The reason is structural, and it is the same reason QSA works: **block alignment is trained,
not assumed.** QSA's Stage-1 target is the dense distribution **max-pooled to blocks**
(Tech Report Eq. 17), so the model learns to put mass in contiguous blocks. Ours never did,
so a 4-token block spends 3 slots on neighbours that carry nothing.

Keep the micro-block as **plan B for the gather only**: if a contiguous block gather measures
>=2x the scattered rate, the 4.2 ms is recoverable; otherwise the chunked token gather
(K4 in `docs/read-selector.md`) is the design.

**Reconciliation with `read-selector.md`'s "block means do not rank keys".** That result
(blk64/blk128 candidate recall 0.31-0.39, 14.6-17.8% output error) is about 64- and 128-token
blocks ranked by a raw mean with no whitening. A 4-token block is a different object: the
oracle penalty is 1.2-3.8 points, not 10+. But "not catastrophic" is not "free": the table
above shows it costs 2x the bytes at the operating point, which is the opposite of what the
survey's mechanism-harvest row assumed.

**(b) The r-compressed prefill scorer.** Prefill is 90% global attention at ~35% of its issue
ceiling (`docs/engine-survey.md`). Scoring 4-token blocks first and running exact attention
only on selected blocks is O(n²/r) for the scoring term — the same 4x Qwen gets. On our
152-minute 500K prefill that is a structural cut, not a tile-tuning one. Same quality caveat
as (a), and the same gate.

**(c) Index reuse across speculative steps.** Strata reuses the top-k ids for all MTP drafts.
At 500K the selector is 2 ms/token; reusing one selection for a 4-token verify window makes
it 0.5 ms/token. This is free and orthogonal to everything else.

### 3.3 Bytes at 500K, side by side

All per token, q4 KV, 8 global visits for Inkling, 12 QSA layers for Flash-Next. The last
column is against Inkling's dense 4.61 GB; Flash-Next's own dense read at 477K would be
3.30 GB (476,820 x 2 KV heads x 256 dims x 2 x 0.5625 B x 12 layers), so QSA is ~4.4x
against its own baseline and our pq88w design is 3.5x against ours.

| | selector scan | KV read | attention total | vs our dense |
|---|---:|---:|---:|---:|
| Inkling today (dense) | — | 4.61 GB | **4.61 GB / 25.3 ms** | 1.0x |
| Inkling + pq88w 10% per head, token-granular (measured quality 4.82%, 23.05% union) | 0.256 GB | 1.06 GB | **1.32 GB / 6.2 ms** | 3.5x |
| Inkling + a block-granular selector at the same 5.37% error (measured penalty, §3.2a) | 0.064 GB | ~2.1 GB | **~2.2 GB / ~8.7 ms** | 2.1x |
| Strata / Flash-Next QSA at 477K (measured) | 0.73 GB (fp32) | 0.05 GB (fp16) | **0.78 GB** | 5.9x |

Two things fall out of that table and they change the story we told ourselves:

- **A trained sparsifier does not buy a smaller read; it buys quality at the same read.**
  Strata reads 0.73 GB of indexer keys to avoid reading its own dense KV (3.30 GB at 477K,
  12 layers) — and 94% of its attention traffic is the scan, not the selection. Our
  untrained pq88w design reads 1.7x more bytes than QSA at the same context (1.32 vs
  0.78 GB: the same order of magnitude), because our sketch is 8 B/key where their indexer
  is 128 B/token, but our KV term is 23% of a dense prefix where theirs is 0.4%.
- **The 2K budget is not where their bytes come from.** Their selected KV is 50 MB/token
  (14 MB at q4); ours at 23% union is 1.06 GB. Selecting 2K positions on our model would cut
  the KV term 20x — but the measured error at that budget is 25-30%, so the win is not
  purchasable without the 200B-token CPT.

### 3.4 What it would cost to make Inkling genuinely 2K-sparse

Not a fine-tune. Qwen's own recipe, applied to us:

1. **Add the module.** 4-head MQA indexer, 128 dims, partial RoPE, per 8 global layer: new
   `q_proj`/`k_proj` weights, ~1.6M params per layer, ~20M total. Cheap.
2. **Stage 1, distill the indexer from the dense distribution.** 1,000 steps x 8 x 256K ≈
   2B tokens of forward pass with the teacher's softmax materialised at block granularity.
3. **Stage 2, joint sparse training.** 8,000 steps x 96 x 256K = **200B tokens**, backbone
   and indexer together, lr 2.5e-5. On one 4090 at the measured 3,411 tok/s prefill that is
   58.6M seconds of forward pass = 679 days; with backward, ~5.6 years. At 10x that
   throughput, forward plus backward is still ~200 days of one card. This is a datacenter job, and it changes the
   weights: every quality number we have measured would have to be re-earned.
4. **The structural half is not optional.** With 40 of 48 layers on a 1,024-token window,
   Inkling has no layer that carries the prefix. Qwen's 2K softmax works *because* 36 layers
   hold a recurrent state. Making Inkling 2K-sparse without converting those 40 layers to
   something with global state would remove the only full-context path — the oracle table is
   what that looks like (49% error at 0.4%).

**Against the distilled student we already costed** (`docs/lever-audit.md` §, `weight-reduction.md`):
1-pass same-width student, 1,430 MB weights + 2,328 MB KV = 3.76 GB/token = 14.7 ms at
255 GB/s = **68 tok/s modelled**, gate PPL within +2% at 4K/32K, cost 20-50B tokens of
distillation. That is 100x less training than QSA's CPT and it is the only costed path to
50+.

The two compose, and this is the useful synthesis:

| path | traffic at 500K | token time | tok/s | training | evidence |
|---|---:|---:|---:|---|---|
| today (measured) | 5.1 GB | 78 ms | **11.55** | none | measured, p50 76 ms |
| + pq88w-blk4 sparse read | 1.13 GB + 1.43 GB resident weights | ~57 ms | **~17.5** | none | 4.82% at one layer; gather unbuilt |
| distilled student only | 3.76 GB | 14.7 ms | **68** | 20-50B tok distill | modelled |
| student + sparse read | 2.03 GB | ~8.0 ms | **~125** | both | modelled, two unproven steps |

The sparse read alone moves 11.55 -> ~17.5 tok/s by removing 20.6 ms of a 78 ms token. The
student is what reaches 68. **Neither is 50 on its own merits without the other, and the
student's 2.33 GB of KV is 45% of its traffic — which the sparse read is the only thing that
touches.** That is the case for building the gather now rather than waiting for the student.

### 3.5 What we should not take from this

- **"Train an indexer."** 200B tokens, on a model whose 40 window layers would also have to
  change. Out of scope, and the student beats it on cost by 100x.
- **"2K is enough if the selector is good."** Measured false at 0.4% and 1.6% with an
  oracle. The selector's quality is not the binding term; the model's mass distribution is.
- **"Their decode is flat, so attention no longer scales."** It scales at 1.38 ns per token
  of context (their own two measurements), because the indexer scan is O(n). It is cheap
  next to expert traffic, not free.

---

## 4. Gates

1. **Chunked token gather (the decision point).** 4,096-key chunks, dequant q4 K in shared
   memory, exact dot, accumulate V, at a 23% union. Gate: **>=200 GB/s on the 6700** versus
   the 34 GB/s scattered measurement. If this does not pass, the sparse read stays a
   projection and the student is the only path to 50+.
2. **Block gather A/B, only if gate 1 fails.** A contiguous 4-row block gather against the
   chunked token gather above. Gate: **>=2.0x** the token gather's rate, which is the ratio
   the measured 2x byte penalty requires to break even (§3.2a). Pass makes the micro-block
   the design; fail retires it.
3. **Block-pooled pq88w sketch, if gate 2 passes.** Pool K over 4 adjacent keys before the
   whitened PQ sketch, select blocks per KV head. Gate: <=6.4% mean at <=25% union — the
   oracle says 4.60% for a perfect block selector at 25.4%, and the sketch costs ~1.5-1.8
   points against the oracle at equal bytes (pq88w 4.82% vs 3.00%). One `attn-select2` mode.
4. **One 128K needle run, dense vs pq88w at 23% union.** Gate: same answer, and
   attention-output error <=5.5% on a second layer (11 or 17 — everything here is il=5).
5. **Index reuse across the verify window.** Gate: selection time per *accepted* token
   falls 4x, no quality change on the 128K harness. Free, do it either way.

## 5. Limits of this document

- One layer (il=5), 128 queries, one dump, one model. The oracle curve is attention-output
  error, not task quality; 4.82% output error at 23% union has never been run end to end.
- The 500K columns are projections from the 128K dump except Strata's, which is measured.
- The oracle is a *selection* ceiling, not an end-to-end ceiling: a perfect selector at 2K
  still leaves the model to do the rest, and our 25% figure is the attention term alone.
- Strata's indexer size at 477K (0.73 GB/token) is arithmetic from `qsa.hpp`'s 128 B/token/
  layer, cross-checked against their decode slope (1.38 measured vs 1.4 predicted ns/token);
  it is not a byte counter from their run.
- The `kv-blk4` arm bounds a **block selector**, not a block-pooled **sketch**. The sketch's
  own cost is the pq88w-vs-oracle gap (4.82% vs 3.00% at ~25% union), which is why gate 3
  uses 6.4% rather than 4.60% as its target.
- The oracle ranks by the mass of the *same* query it evaluates, so it is a per-query oracle.
  A real selector only sees the query through an 8 B/key sketch; the oracle's advantage is
  exactly what `read-selector.md` measures (1.5-1.8 points at this operating point).

## 6. Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-qsa-oracle
.\target\release\attn-qsa-oracle.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\qsa-oracle
```

Runtime ~3 min on the i7-8700, 6 threads, CPU only. The self-check is the 25.37% block of
the table: per-head 2.03% mean (published 2.07%), and the 12.69% row at 3.83% (between the
published 3.36% at 10% and 2.30% at 15%).

## 7. Sources

Primary, in order of weight:

- Qwen3.8-Flash-Next technical report (28 pp): https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf
  - §2.1.2 Eqs. 12-19 (indexer, block scores, top-k), "Training Details" (2B + 200B tokens), Fig. 4 (loss gap 1e-4), Table 2 (75.9 vs 76.8), Table 3 (RULER/MRCR), Table 4 (MTP index reuse), §1 "Efficiency" (7.6x prefill / 4.9x decode at 1M).
  - Local text extract: `research/qsa/tech-report.txt` (pdftotext-equivalent, pypdf).
- Model card, architecture and budget: https://huggingface.co/Qwen/Qwen3.8-Flash-Next
- Model config (the numbers in §1.1 are from these keys: `indexer_budget: 2048`, `indexer_compress_ratio: 4`, `full_attention_interval: 4`, `indexer_n_heads: 4`, `indexer_kv_heads: 1`): https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json
- Strata engine, selection geometry and kernel contract: https://github.com/Niko1221/Strata/blob/main/engine/include/strata/kernels/qsa.hpp
- Strata engine, block scorer and radix top-k: https://github.com/Niko1221/Strata/blob/main/engine/include/strata/kernels/qsa_select.hpp
- Strata, measured kernel cost at 131K (`qsa_block_scores` 47.2/73.4 us per layer): https://github.com/Niko1221/Strata/blob/main/docs/QSAROWS.md
- Strata, measured 477K run and the 2K statement: https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-10-04-community-4090-32gb-ram-512k/README.md
- Strata, how it works (GDN mixers, KV streaming, 262K native): https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md
- Strata, detail and settings (kv q4_0, `--kv-resident 32768`): https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md

Our own, reconciled:

- `docs/read-sparse.md` — per-head exact/q2/q1 union curve; anchors reproduced here.
- `docs/read-selector.md` — pq88w 8 B/key, 4.82% at 23.05% union, 2.02 ms scan; block
  means rejected at 64/128 tokens.
- `docs/MASTER-HANDOFF.md` — "the 500K softmax is not sparse" (18/24 heads, top 64K 17-73%),
  phase table (global attention 24.2 ms of 78.1).
- `docs/lever-audit.md` — the 3.76 GB / 68 tok/s distilled student.
- `docs/engine-survey.md` §2, §4 row 1 — the finding this document chases.
- Raw: `results/raw/qsa-oracle/qsa-oracle-128k.txt`; analyzer
  `rust-engine/src/bin/attn-qsa-oracle.rs`.
