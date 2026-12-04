# Deep sweep 1 — stateful verify ordering and multi-row decode

Research snapshot: 2026-12-04. No GPU work was run. This is a ranked transfer
report, not a claim that external timings predict RX 6700 timings.

## Decision summary

1. **W1: isolate writer ordering before changing arithmetic.** The project’s
   latest audit says `dpost` has a conv writer followed by `MIX_ROWS_SPV` msg
   writers; the dump sees the latter, and `pair/apply/down_msg` consume it in
   the same visit. The next experiment should capture each writer boundary and
   place the required Vulkan write→read dependency at the actual consumer edge.
   SpecLA supplies a compatible architectural principle: recurrent transitions
   are topology ordered, and only ready chain boundaries may execute in
   parallel. It does not establish this project’s defect.
2. **W2: attack attention work distribution, not just bytes.** The project’s
   measured m=4 pass is 58 GB/s versus m=1 152 GB/s; attention scores and
   `vsum` account for 65% of bytes, with one thread doing twelve serial
   128-term dots and one workgroup/SM on a 48 KB tile [M]. Split the reduction
   across independent key/head/row tiles, then combine with a fixed reduction
   tree. Benchmark m=2,4,8 and preserve an m=1-equivalent arithmetic path as
   the correctness oracle.
3. **Draft head: no external acceptance result is portable without the same
   target, taps, candidate schedule, and evaluation positions.** Train a small
   head from existing taps offline; gate on the full 10-question set and
   end-to-end draft cost, not token acceptance in isolation.

## Baseline and labels

- **[M]** Project inputs from `docs/plan-50.md` Wake 11 and
  `docs/union2.md` §§13–16: exactness target 0/256 (current historical result
  17/256 at 500K in Wake 11); m=4 verify 12.8 GB/pass, 58 GB/s; m=1 152 GB/s;
  CPU k=4 acceptance 2.5435 and official GPU drafter acceptance 2.44; GPU draft
  cost 20.83 ms. The desired comparison includes 3.21 acceptance and 52 ms
  target from the supplied project wall statement, but these are not newly
  measured here.
- **[M]** `union2.md` §13: m=2 is not exact; first divergence visit 11 / layer
  11, `dpost` row 1, value delta 0.8069; m=4 delta 0.7612. §14 says the
  per-row conv barrier had no effect. §15 says a conv-row bypass did not fix
  the mismatch. §16 identifies the later control-msg writer as the last
  `dpost` writer; the dump is after that write.
- **[M]** `results/raw/spec-kernel/report.md` §3.2–3.5 models four-row dense,
  expert, head and control costs; it is prior CPU/code analysis, not a fresh
  GPU measurement.
- **[A]** Gates below are pre-registered proposals. All cited external
  performance figures are [L], local measurements [M], and porting judgments
  [A].

## Ranked techniques

### 1. Dependency-correct state commit and chain scheduling (W1; highest)

**Claim / mechanism [L].** SpecLA (2026) treats linear-attention state as a
recurrent transition, rather than as independent rows: chain decomposition
allows parallel execution only after a chain boundary state is ready; compact
verification factors enable accepted-state recovery, and delayed update
reduces commit-boundary work. The paper reports 1.80–7.11× chain-decomposed
hybrid-verification microbenchmark speedup, 2.74–4.28× accepted-state recovery
latency reduction from factor reuse, and 1.15–1.44× from delayed update, on
NVIDIA H100 / GDN-1.3B [L]. These are paper-specific, not a prediction for this
GPU.

**Transfer [A].** Model each candidate row as a state transition with explicit
pre-state, produced state, and commit point. First instrument `dpost` after
`p_conv_post`, after each `MIX_ROWS_SPV` msg launch, and at the first
`pair/apply/down_msg` read. Check command-buffer barriers and resource access
masks at that exact edge. Then compare serial m=1 state lineage against
batched lineage. Do not “fix” a recurrent state by shifting the final state
after rejected rows; rejected transitions must not contaminate the accepted
prefix. This is consistent with the project’s earlier history-repair
exoneration (`union2.md` §12) and is not proof that the msg edge is the cause.

**Applicability.** W1 direct; W2 only if explicit dependency edges can later be
coalesced without serializing unrelated rows. No reliance on a batched GEMM
matching serial floating-point accumulation.

**Pre-registered gate [A].** At 64-token diagnostic: each intermediate
`dpost` writer/read agrees with serial reference at the intended stage; then
0/64 mismatch, followed by 0/256 at the full target test, with TP4W enabled
and disabled and three identical runs. If no stage first diverges, stop calling
the issue a barrier defect and inspect operand indexing / state lineage.

**Command.** Use the project’s exactness harness:
`cargo run --release --bin serve-500k -- --help` to confirm current flags, then
rerun the documented `--spec-exact 4 --spec-stage` 64-token case and the
existing 256-case command from `docs/union2.md` / `results/raw/spec-verify`.
No new command-line flags are assumed by this report.

**Sources.** [SpecLA paper, §§1, 4.3, 5, 6](https://arxiv.org/html/2607.16673v1);
local writer audit `docs/union2.md` §§13–16.

### 2. Split-K / multi-query attention with deterministic combine (W2; high)

**Claim / mechanism [L].** FlashDecoding++ identifies flat decode GEMMs and
synchronized partial-softmax updates as underutilization/overhead sources; it
uses split work and adaptive dataflow. Its paper reports results on its tested
NVIDIA configurations, not this AMD Vulkan backend. AMD’s 2026 MI450 Gluon
decode guide likewise describes distributing long-context KV work across
programs and merging partial attention outputs; the MI450 results are not
portable hardware numbers.

**Transfer [A].** Partition each of the four query rows’ long key span into
independent chunks. Each chunk computes a numerically stable partial
(max, normalizer, weighted-value) tuple; a fixed, documented tree combines
tuples. This raises independent workgroups and removes the twelve serial
128-term dots from a single thread’s dependency chain. Preserve exact key
order inside each chunk; first test FP32 partials and a fixed combine tree
against the current serial kernel. Sweep chunk lengths and workgroup sizes
before fusing.

**Applicability.** W2 direct; W1 only as an explicit warning that parallel
reduction changes summation order and therefore cannot be presumed bit-exact.
The project’s score and `vsum` terms total 8.29 GB (+), 65% of traffic [M].

**Pre-registered gate [A].** For m=2,4,8 at 500K: pass correctness on the
attention-only stage (report max ULP and argmax equality), then whole-pass
exactness remains 0/256; measure at least 5 warmed p50 passes. Primary
performance gate: m=4 attention effective bandwidth ≥150 GB/s and complete
pass ≤105 ms; no candidate accepted if output differs from the serial oracle.
These are targets, not existing results.

**Command.** Run the existing 500K spec-stage/attention benchmark harness and
its `--help`-documented flags; record shader hash, dispatch dimensions, p50 and
raw logs under `results/raw/`. Compare against the recorded m=1/m=4 logs. Do
not treat an H100 or MI450 paper command as runnable on RX 6700.

**Sources.** [FlashDecoding++](https://arxiv.org/html/2311.01282), abstract
and kernel-design sections; [AMD MI450 decode guide](https://rocm.blogs.amd.com/software-tools-optimization/gluon-attention-decode-mi450/README.html);
local byte and schedule audit `docs/plan-50.md` Wake 11 and
`results/raw/spec-kernel/report.md` §3.1.

### 3. Fixed-tree reductions and batch-invariance probes (W1 guardrail)

**Claim / mechanism [L].** GPU floating-point addition is non-associative;
changing a reduction tree can alter results even with identical inputs.
NVIDIA’s CCCL determinism article describes a fixed hierarchical tree as a
deterministic alternative to unordered atomic accumulation. Thinking Machines’
batch-invariance analysis demonstrates that a batched matrix operation can
produce a different result for one row than a separately executed row when
kernel tiling/reduction changes. Neither source establishes that this project’s
shader uses atomics or that its `dpost` mismatch is a reduction mismatch.

**Transfer [A].** Keep a diagnostic matrix of the same input row evaluated
alone, as row 0/1/2/3 in a batch, and with each candidate tile width. For
`MIX_ROWS_SPV`, inspect atomics, subgroup reductions, FMA contraction, and
dispatch barriers; force fixed-order accumulation only in the diagnostic
variant. This distinguishes scheduling-dependent reduction differences from
the current candidate cause (writer ordering/indexing).

**Applicability.** W1 diagnostic; W2 combine must use a fixed tree if
repeatability is required. Bitwise serial equivalence may require preserving
serial order and thus limit parallelism; decide by measurement, not assertion.

**Pre-registered gate [A].** Identical input and shader hash produce identical
output across 100 repeats; batch row 1 matches its standalone result at every
captured intermediate. If standalone and batch differ, record the first
instruction-level reduction boundary; do not accept tolerance-only success
for the exactness gate.

**Command.** Add a diagnostic-only repeat loop to the existing spec-stage
capture invocation; archive standalone and batched raw tensors and report
first differing index / ULP. No GPU run was performed for this research.

**Sources.** [CCCL determinism](https://developer.nvidia.com/blog/controlling-floating-point-determinism-in-nvidia-cccl/);
[batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).

### 4. Train a compact head from existing taps, but optimize accepted length
(W1/W2 opportunity; gated by measurement)

**Claim / mechanism [L].** Medusa trains additional prediction heads while
freezing a target model; EAGLE uses target hidden states to draft and its
published acceptance depends on target/model/evaluation setup. SpecLA’s
target-aligned drafter likewise explicitly aims to avoid proposals that waste
stateful verification. These methods support the mechanism, not an expected
acceptance number for Inkling.

**Transfer [A].** Train a small shared bottleneck/head on already captured
tap activations and next-token labels; predict slot 0..k−1 with a
conditional/shared representation instead of independently applying a full
vocabulary projection at every step. Train on the exact 10Q/552-position
distribution plus held-out positions and coding-shaped examples. Optimize
expected accepted length per total draft+verify time, with a penalty for
candidates whose verification requires state work but are unlikely to pass.
Keep the current MTP head as the control.

**Applicability.** W1 through candidate topology/state cost; W2 through smaller
draft cost and fewer useless rows. Project context: measured A(8)=3.2138 [M]
in Wake 10, official GPU acceptance 2.44 [M] in Wake 11, GPU draft 20.83 ms
[M]. A perfect slot 0 was projected at only 4.166 [A] in the prior log, below
the stated 4.2 gate; therefore slot-0-only is not a sufficient plan.

**Pre-registered gate [A].** On the full 10Q/552-position protocol, report
A(4/6/8), per-question values and bootstrap CI. Require A(8) ≥4.2 and GPU
draft ≤7 ms without decreasing exact target output; otherwise reject as a
route to the 52 ms target even if raw top-1 accuracy improves. Report
coding-shaped subset separately from loop-heavy examples.

**Command.** Reuse the CPU tap/acceptance workflow cited in
`docs/plan-50.md` Wake 10 and `docs/autonomous-log.md` “Full A(k) on the 552
greedy positions”; run GPU timing only under the project’s GPU lock and
watchdog, after the explicit no-GPU research phase.

**Sources.** [Medusa](https://arxiv.org/abs/2401.10774); [EAGLE-3 training
guide](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/eagle-speculative-decoding);
[SpecLA](https://arxiv.org/html/2607.16673v1).

### 5. Recurrent hybrid verification as a topology-aware DAG, not a flat batch
(W1 architecture; later)

**Claim / mechanism [L].** Recent SpecLA and LumoTree work treats hybrid
attention/recurrent verification as path- or chain-dependent: independent
branches can run in parallel only after required recurrent boundary states
exist. This differs from simply stacking m rows into a matrix operation.
SpecLA’s reported tests are H100/GDN-1.3B and cannot be projected to this model.

**Transfer [A].** After W1 is exact, represent candidate token transitions as
a small DAG. Batch only nodes sharing an available pre-state; maintain
path-local convolution/recurrent state, and commit only the accepted path.
For linear chains, compare serial recurrence with chain decomposition; for
trees, cache compact per-edge state factors rather than full snapshots if
measured memory traffic justifies it. This is a larger redesign than fixing
the present writer edge.

**Applicability.** W1 direct; W2 conditional—the extra state bookkeeping may
erase weight-sharing benefits. Acceptance must be reported on the same
candidate schedule; papers’ acceptance statistics are not comparable to the
project’s 552 positions.

**Pre-registered gate [A].** First require 0/256 exactness and no rejected
branch state leakage. Then at equal candidate budget, require accepted tokens
per wall-clock second to beat serial fallback and the current m=4 route;
report state bytes, verification latency, draft latency, and acceptance
separately.

**Command.** Prototype on CPU/reference traces first using the existing
spec-stage captures and accepted-path history oracle; only schedule GPU
measurement after the 0/256 gate. Sources:
[SpecLA](https://arxiv.org/html/2607.16673v1);
[LumoTree](https://arxiv.org/html/2609.23900);
[Bole](https://arxiv.org/html/2608.01651v1).

## Runtime/source audit and limitations

The requested runtime comparison is deliberately mechanism-level: vLLM’s
Mamba model API documents recurrent model state, while upstream speculative
decode supports multiple verifier/drafter modes; SGLang’s KDA backend exposes
`conv_state`, recurrent `state`, and state indices; TensorRT-LLM documents
speculative decoding but public search did not yield a source-level,
cross-version guarantee for hybrid-state commit ordering; llama.cpp and MLX
also lack a verified source-level guarantee in the sources collected for this
round. Do **not** infer that these engines share one rollback/update order.
Before borrowing a runtime implementation, pin a commit and trace: (1) when
candidate rows update convolution/recurrent state, (2) what is snapshotted,
(3) how rejection restores/commits only the accepted prefix, (4) barriers
between state writers and consumers. The project’s measured oracle remains
the authority.

Useful entry points:

- [vLLM Mamba API](https://docs.vllm.ai/en/v0.11.2/api/vllm/model_executor/models/mamba/):
  model state interface; version-specific documentation.
- [SGLang KDA backend source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/linear/kda_backend.py):
  explicit `conv_state`, recurrent state and indices in kernel arguments.
- [TensorRT-LLM speculative decoding overview](https://github.com/NVIDIA/TensorRT-LLM):
  feature-level reference only; no state-ordering claim made here.
- [llama.cpp source tree](https://github.com/ggml-org/llama.cpp) and
  [MLX source tree](https://github.com/ml-explore/mlx): not treated as evidence
  for hybrid rollback semantics absent a verified source path.

## Immediate experiment order

1. **W1 capture:** instrument both `dpost` writers and first readers; inspect
   synchronization/access masks between each. Run standalone-versus-batched
   inputs. Gate 0/64, then 0/256.
2. **W2 kernel microbench:** attention-only m=1/2/4/8, independent KV chunks,
   fixed-tree combine. Record effective bandwidth, occupancy, registers/shared
   memory, p50 and exactness. First gate ≥150 GB/s for m=4 without relaxing
   correctness.
3. **Draft head CPU experiment:** tap-based conditional head, same 552 positions;
   report per-question A(k), CI, and coding subset. No conclusion based on
   two loop-heavy questions.
4. **Only after gates:** GPU draft latency and end-to-end pass; compare
   accepted tokens per second, not acceptance alone.

No GPU measurements were run for this report. External claims [L] retain
their original hardware context; project values [M] are cited historical
measurements; all proposed mechanisms and gates are [A].
