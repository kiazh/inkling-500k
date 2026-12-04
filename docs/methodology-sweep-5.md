# Methodology sweep 5 — state-correct verification, sampled drafts, output-fitted KV

Date: 2026-12-04. Scope: sources not present in `results/raw/research/sweep4.jsonl`
(729 records; exact normalized arXiv base id / repository or issue URL dedupe).
The 29 source records and evidence notes are in `results/raw/research/sweep5.jsonl`.
No GPU was used. Reported source-system numbers are **[L]**, not project measurements.

## Binding context and evidence rule

The active gates supplied for this sweep are: verification 329.9 ms / 2,504 dispatches
(target 52 ms), 76 mismatches in appended-KV intra-batch 3-tap conv history rows 1–3;
native MTP k4 acceptance 2.175 at 586 ms proposal, sampled/top-1 acceptance about 0.39;
V block-mean error 44–52%, sparse V needs 83% blocks for 7.17% output error, and attention
is near-cancellation (removing 0.094% mass changes output 7.17%); 500K QA 6/10, top-1
3.5%, ~130 effective keys; m=1 8.70 GB/token (KV 5.1 GB, weights 2.811 GB, control 12 ms).
These are the task's supplied project measurements [M], not remeasured here.

Labels: [M] project measurement explicitly supplied above; [L] source-reported result
(never presented as our result); [P] projection; [A] proposed mechanism or untested
hypothesis. A pre-registered gate is a falsifiable next experiment, not a claim of success.
For papers without a directly transferable metric, the record states that limitation.
Search-source citation snippets are treated as leads; where an exact result is not visible,
we do not invent one.

## Highest-value ports (ordered by binding term)

### 1. Batched verify as speculative state transactions

**Port: row-local state tape + accept-prefix commit.** The key correction is to treat each
candidate row as a state transition with its own conv history, appended KV, and recurrent
state snapshot; verification computes all rows, but only the accepted prefix commits. For
the 3-tap conv, row *r* must read the two preceding committed/within-batch inputs for that
row, not a shared end-of-batch history. Rejection restores the boundary snapshot, not a
recomputed approximation. This attacks the known rows 1–3 mismatch directly [A].

Newly found systems evidence includes Bole's hybrid-attention tree verification, the
Colibri state rollback notes, and the Tree Speculation implementation write-up, which
explicitly describe selecting recurrent/convolution/KV state by accepted path. Their
architectures differ; the transferable abstraction is path-indexed state and delayed commit.
Other papers on speculative verification and uncertainty-adaptive stopping support reducing
wasted rows, but do not fix a bad conv state.

**Gate G1 [M target]:** on a fixed captured input, compare row-wise conv outputs, per-row
history, appended KV, and target argmax against serial m=1 for 256 positions; require 0
mismatches and exact (bitwise) conv history for rows 0–3. Then require verify <=52 ms and
<=800 dispatches. Before speed, the correction must reduce the 76 mismatches to zero.
Command to add/run: `cargo run --release --bin spec-verify -- --state-tape --check-serial --positions 256 --dump-mismatch results/raw/research/sweep5-g1.jsonl`;
timing follow-up: `cargo run --release --bin spec-verify -- --state-tape --bench --rows 4 --runs 5`.

### 2. Drafter acceptance: sample correctly, measure TV, train for the true loss

Classic speculative sampling accepts a draft token with `min(1,p/q)` and, on rejection,
draws from normalized `(p-q)+`; the emitted token preserves target distribution exactly.
Therefore “sampled acceptance” is not permission to relax the ratio. It is an exact alternative
to greedy-match scoring, and its expected acceptance is overlap `sum min(p,q)=1-TV(p,q)`.
The useful draft objective is distributional closeness on the actual post-prompt contexts,
not top-1 hit rate alone. New EARS proposes uncertainty-conditioned acceptance thresholds;
this is **not** distribution-preserving as described, so port its uncertainty *measurement*
only unless a proof establishes exact correction. BitMTP couples low-bit drafting and MTP;
Gated-LoRA MTP is a lightweight learned-head lead. No paper's reported speed/acceptance is
local [L].

**Gate G2:** CPU replay, 32 fixed prompts × 256 positions. Compare the empirical output
distribution with target `p` using exact accept/residual correction; require zero greedy
mismatch in greedy mode, sampled TV <=0.01 at 100k seeded draws per selected context, and
mean accepted prefix >=2.59 at k=4. Draft proposal <=7 ms measured separately; verify remains
<=52 ms. Command: `python scripts/spec-accept.py --mode exact-sampled --prompts 32 --positions 256 --draws 100000 --seed 20261204 --json results/raw/research/sweep5-g2.jsonl`.
If no probability vector is available from the native MTP head, first export logits; do not
substitute relaxed acceptance.

### 3. V and output-anchored KV calibration

OptR directly minimizes post-W_O attention output error through the full quantization and
attention path; KVarN measures error propagation and uses variance-normalized scaling;
RateQuant allocates rate by attention sensitivity. Together they support calibration against
the actual output, with per-key V reconstruction selected by impact on `W_O(sum p_i V_i)`,
not block MSE. Near-cancellation makes a universal mass threshold invalid: preserve signed
contributions and fit the *aggregate output* residual. The 0.094%/7.17% observation [M] means
metrics must include per-head worst-case, margin/rank, and task QA, not only average cosine.

**Gate G3:** fit codecs on a fixed even-token calibration split and evaluate untouched odd
tokens / held-out prompts; output relative error <=1.0% mean, <=3.0% p99, <=5% worst head at
the same byte budget, with top-1/top-10 margin loss <=2%, and no lower score than q4 on the
fixed 3-seed QA. First test layer-5 dump then full 16K. Command: `python scripts/kv-output-fit.py --split even-odd --objective post-wo --codec per-key-residual --heldout odd --report-margin --seed 20261204 --json results/raw/research/sweep5-g3.jsonl`.

### 4. Error feedback / residual coding

Error feedback is promising only if the residual is cheap to store and its correction is
fitted in output space. A per-key base code plus sparse signed residuals can spend bits on
keys whose V contribution is cancellation-sensitive; diffusion of a shared residual across
keys is risky because the softmax weights change per query. This is a testable representation,
not an assumption that temporal error feedback automatically transfers to an immutable cache.

**Gate G4:** on the same held-out queries, compare dense q4, q4+per-key residual, and q4 plus
block-mean residual at identical total bytes; require <=1% mean / <=5% worst output error,
<=2% margin loss, and <=10% additional bytes over q4. Command:
`python scripts/kv-output-fit.py --codec q4-plus-residual --residual-budget 10pct --compare q4,q4-blockmean --heldout odd --report-margin --json results/raw/research/sweep5-g4.jsonl`.

## Source ledger (29 new distinct records)

| # | Source | What was measured / mechanism | Term and gate |
|---:|---|---|---|
| 1 | Bole, arXiv:2608.01651 | [L] Hybrid-attention tree speculation; exact verification and state-explosion treatment; paper evaluation, not our conv layout. | Verify state tape; G1 |
| 2 | Tree Speculative Decoding on Split ANE+GPU, HF blog | [L] Qwen3.8-27B split-device tree; path commit coordinates recurrent state, conv, KV remap and tap features. | Verify accepted-prefix commit; G1 |
| 3 | Colibri speculative docs | [L] Documents per-row recurrent snapshots and pointer-swap rollback after rejection. No benchmark claim used. | Conv/history mismatch; G1 |
| 4 | EARS, arXiv:2512.13194 | [L] Proposes uncertainty-adaptive rejection threshold to reduce random rejects; exactness is not established by the retrieved evidence. | Acceptance; only use uncertainty features, G2 |
| 5 | BitMTP, arXiv:2610.28500 | [L] Combines low-bit drafting with MTP; reports speculative-only decoding and throughput in its own Bonsai setup. | Draft cost/acceptance; G2 |
| 6 | OptR, arXiv:2608.02691 | [L] Fits per-head rotations through INT2 attention to minimize post-W_O output error. | Output-fitted V/K; G3 |
| 7 | KVarN, arXiv:2606.03458 | [L] Evaluates error accumulation and attention-output reconstruction; variance-normalized scale reduces reported error vs RTN/KIVI. | Calibration + feedback; G3/G4 |
| 8 | Don't Waste Bits, arXiv:2604.04722 | [L] Adaptive KV bit allocation; attention fidelity is the design objective. Exact project-compatible metrics not retrieved. | Per-key/per-layer precision; G3 |
| 9 | RateQuant, OpenReview iMKJmbumOJ | [L] Attention-aware rate-distortion allocation distinguishes key score perturbation from value readout. | Per-key V bits; G3 |
| 10 | OSCAR llama.cpp discussion #24112 | [L] Discussion frames quantization around preserving attention behavior, not raw cache MSE; no local result. | Output-space calibration; G3 |
| 11 | vLLM issue #63942 / PR #63913 | [L] Reports rejection sampling omitted from profiling path; points to rejection-path accounting as a systems hazard, not algorithm evidence. | Drafter/propose timing; G2 |
| 12 | vLLM RFC #31483 (EARS) | [L] Implementation discussion proposes uncertainty-adjusted threshold; does not override exact speculative sampling invariant. | Sample acceptance correctness; G2 |
| 13 | vLLM issue #13196 | [L] Reports seed-insensitive rejection sampler behavior; useful stochasticity/regression test. | Sample RNG correctness; G2 |
| 14 | SGLang issue #53271 / PR #53285 | [L] Adaptive spec steps=0 had candidate dtype mismatch; shows edge-case path needs explicit test. | Verify edge case; G1 |
| 15 | vLLM-Ascend issue #7807 | [L] Reports block_verify rejection-sampling correctness concern and disabling workaround. | Verify/reject logic; G1/G2 |
| 16 | SGLang issue #9877 | [L] Asks whether draft probability vectors are sampled; exposes greedy-vs-sampled implementation contract. | Native MTP sampling; G2 |
| 17 | 1Cat-vLLM issue #656 | [L] Reports silent sampled-draft corruption at batch >2; acceptance rate alone can mask wrong output. | Distributional test; G2 |
| 18 | Transformers assisted generation docs | [L] Describes assistant-token verification and candidate generation contract; no Inkling throughput claim. | Draft/verify interface; G1 |
| 19 | vLLM speculative decoding docs | [L] Documents rejection sampler and draft-probability handling in production serving. | Exact sampled acceptance; G2 |
| 20 | SGLang speculative decoding docs | [L] Describes tree/spec paths and runtime controls; informs test matrix, not a speed port. | Batch and variable rows; G1/G2 |
| 21 | TensorRT-LLM speculative decoding docs | [L] Documents draft/target verification and acceptance controls. | Timing breakdown; G2 |
| 22 | NVIDIA NeMo AutoModel speculative example | [L] Shows training-time decode-eval of draft acceptance; mechanism is optimize/evaluate on realized acceptance. | Lightweight learned head; G2 |
| 23 | Medusa repository | [L] Multiple prediction heads propose candidates; tree verification amortizes target pass. | Trained heads / proposal structure; G2 |
| 24 | EAGLE-3 repository | [L] Feature-level draft training and decode evaluation; proposal hidden features rather than a second full model. | Draft <=7 ms; G2 |
| 25 | Hydra repository | [L] Sequentially conditioned draft heads target acceptance improvement over independent heads. Its source paper reports up to 1.31x over Medusa and 2.70x over AR [L]; not an RX 6700 result. | Acceptance >=2.59; G2 |
| 26 | Sequoia, arXiv:2402.12374 | [L] Tree construction/verification trades tree width/depth against acceptance and compute. | Variable row count; G1/G2 |
| 27 | SpecInfer, arXiv:2305.09781 | [L] Parallel speculative branches verified in one target pass; source baseline for batched verification. | Dispatch count / batched verify; G1 |
| 28 | Speculative Sampling, arXiv:2302.01318 | [L] Exact accept/reject correction using `min(1,p/q)` and residual `(p-q)+`. | Distribution exactness; G2 |
| 29 | Accelerating LLM Decoding, arXiv:2211.17192 | [L] Formalizes lossless speculative sampling and acceptance/rejection correction. | Acceptance invariant; G2 |

## Closures and interpretation

- Do **not** port uncertainty-relaxed acceptance as-is: it changes the target distribution
  unless accompanied by a valid correction. Keep exact rejection sampling as the contract.
- Do not treat source throughput numbers as RX 6700 predictions. CUDA/ANE/Apple results are
  [L], and our current pass is dispatch-bound with a known state bug [M].
- Dense V reconstruction error and attention mass are insufficient acceptance criteria under
  near-cancellation. Optimize the projected attention output, hold out queries, and report
  margin and worst head.
- Error feedback is open only as a per-key/output-fitted residual experiment; generic block
  means are contradicted by the supplied local measurements [M].

## Next queries

1. `("convolution history" OR "conv state") speculative decoding tree accepted prefix`
2. `speculative decoding hybrid model convolution rollback row state GitHub`
3. `multi-token prediction trained draft head acceptance latency output sampling`
4. `KV value quantization output-aware per-query cancellation residual`
5. `KV cache error feedback quantization online residual attention output`
6. `post-WO attention output loss KV cache calibration held-out query`
7. `rejection sampling speculative decoding sampler bug accepted prefix`
8. `per-key value quantization code residual attention cancellation`
