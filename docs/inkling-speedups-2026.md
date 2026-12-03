# Inkling speedups, December 2026: mechanism audit

Date: 2026-12-03. Scope: three public artifacts that claim speed for Inkling 2 Mini,
read against our engine state.

Our state at time of writing: the k=4 verify pass is **implemented but measured at
442.8 ms (6.7x the 66 ms m=1 pass) with 206 argmax mismatches**. The target is a
**correct k=4 pass at <= 52 ms** with a drafter at **~2.59 tokens/pass**. Everything
below is judged against that target, not against vendor marketing.

Evidence tags: **[M]** measured and published by the source, **[A]** arithmetic from
published numbers, **[S]** speculation / extrapolation, explicitly labelled.

| # | Item | Real mechanism | Raises tokens/pass? | Cuts the 1.70 GB dense read? | Verdict for us |
|---|---|---|---|---|---|
| 3 | DFlash 2 | 495M block-diffusion drafter, 4 aux target hidden taps | **Yes** (only item that does) | No, adds ~0.45 GB/pass | **Port.** Only path to 2.59 tok/pass |
| 1 | oMLX LoopCD | Logit contrast between zero-loop and full-loop prediction | No | **No, it adds a postlude pass** | Quality lever only; ~2-4 ms if fused as m=2 |
| 2 | Unsloth 0.1.923 | Small-ubatch dense attention, loop graph dedupe, DSpark depth 2 | Only via DSpark (already rejected here) | No | Nothing to port |

---

## 1. oMLX LoopCD

Sources read: oMLX release notes v0.8.4 (2026-11-26); PR #5640 and its full diff
(`omlx/patches/inkling2/loopcd.py`, `omlx/patches/inkling2/model.py`);
arXiv 2610.02185 abstract and HTML.

### 1.1 What it actually does

It is **(d): a logit-space contrast between the model's zero-loop and full-loop
predictions**, applied at sampling time. It is not (a) pass skipping, not (b)
cross-token pipelining, and not (c) a loop-state cache. The oMLX implementation is
unambiguous:

```python
# model.py, enable_loopcd
coda = range(args.loop_core.stop, args.num_hidden_layers)   # the 6 postlude layers
self.model._reference_visits = tuple((idx, 0) for idx in coda)

# model.py, __call__
elif idx == self._core_start and prelude is None:
    if loop_pass == 1:
        first_pass = (h, blocks)          # capture state ENTERING the loop, pass 1

if visit == self.num_visits:
    out = self._readout(h, blocks)        # normal 48-visit logits
    h, blocks = first_pass                # rewind to the pre-loop state
```

So the reference is not "the end of loop pass 1". It is **the state produced by the
prelude alone, before any core pass executes**, replayed through the 6 postlude
layers and the LM head a second time. The normal 48-visit forward runs to
completion first; then the model rewinds `h` and runs 6 extra visits
(`loop_pass = 0`) on that early state, reusing the **same KV cache rows** because
the position is unchanged. That KV reuse is why the cost is 9-13% and not +100%.

The combine, verbatim from `loopcd.py`:

```python
final, reference = (tanh(x/30)*30 for x in (final, reference))   # softcap 30
weight = 0.5 * (1.0 - _top_two_margin(softmax(final)))            # MAX_STRENGTH=0.5
guided = final + weight * (final - reference)
# then: restore the total control-token probability mass (ids >= 199998),
# and optionally zero the weight inside thinking blocks (id 200008)
```

Properties:
- Adaptive strength: confident tokens (large top-2 margin) get weight -> 0;
  uncertain tokens get up to 0.5.
- Control tokens (`>= 199998`, i.e. tool/block markers) keep their **total** mass
  equal to the unguided distribution; the ordinary-token distribution still moves.
- Thinking blocks can be excluded entirely (recommended by the authors for coding
  agents).

### 1.2 What it saves

**Nothing. It costs one postlude + head pass and a second cache.**

- Release notes v0.8.4: "decode is 9-13% slower with it on"; "it runs the final
  layers twice, so it is slower and uses more memory" (the shipped UI string).
- The 1.70 GB dense term is *increased*, not reduced: 6 coda layers (~0.19 GB),
  their KV rows at 500K (~0.64 GB), and a second 0.25 GB head read. At our measured
  142 GB/s that is ~7.6 ms, i.e. +11% of a 66 ms token — consistent with oMLX's
  9-13% on a different stack. [A]

### 1.3 Is it exact?

**No.** It changes the next-token distribution on purpose. It is contrastive
decoding, not a re-scheduling of the same function. The control-token
renormalisation preserves the *total* control mass, not the distribution. Nothing
in the paper or the code claims bit-exactness.

The paper's separate claim — that LoopCD guidance lets you **halve the number of
recurrent loops** while matching full-depth unguided quality, saving 22.5-48.2% of
forward FLOPs — is a *different operating point* and was measured on Ouro-2.6B,
Huginn and two other looped families, **not on Inkling**. For a 3-pass model the
reduction is 3 -> 2, i.e. 33% of core passes, not 50%. oMLX does not ship that
mode, and the paper reports no Inkling number. Treat the pass-halving route as an
unmeasured quality bet, not as a speedup.

### 1.4 Portability to Rust/Vulkan, single token

It is a **schedule change plus one small kernel**, no training:

1. Keep the prelude output `h_preloop` (we compute it already) for the current
   token.
2. After the normal 48 visits, run the 6 postlude layers again on `h_preloop`, at
   the same position, against the **same KV rows**, then the head.
3. Combine logits with the 30-tap tanh, the margin weight, the control-mass
   correction and the thinking mask. ~30 lines of CPU/GPU code.

The interesting part for us: oMLX runs this as a **separate 6-layer pass**. Our
engine can instead run the postlude with **two query rows** (the looped row and the
pre-loop row), which shares the postlude weight read and the KV read. The extra
cost then collapses to one extra row of attention ALU on 6 visits plus one extra
head row — call it **2-4 ms**, not 7.6 ms. [A] That is a genuine advantage of our
graph, but it is still a *net cost*.

It cannot help the 442.8 ms / 206-mismatch problem. It is downstream of a correct
verify pass.

### 1.5 Gate

- Only after mismatch = 0 and k=4 <= 52 ms.
- Timing gate: 2-row fused postlude adds <= 3 ms to a 52 ms pass.
- Quality gate (the real purpose): 64-prompt A/B, greedy, same seeds, on our
  IQ2_XXS target. oMLX measured ARC-Challenge 69.62 -> 71.93 acc_norm (1,172 q)
  and HumanEval 152 -> 155 of 164 on oQ4e + MTP [M]. Reproduce direction, not the
  exact delta, at 2.06 bpw.
- Kill criterion: any regression on our 10-question QA set, or > 4 ms.

---

## 2. Unsloth v0.1.923-beta

Sources read: release v0.1.923-beta (published 2026-11-23); the Inkling 2 Mini
guide's "Inference optimizations" and "DSpark" sections; the pin-commit messages in
`unslothai/llama.cpp` that make up the bundled `b12649-mix-c7059d6` build.

### 2.1 What changed

The release is a **Desktop/app release wrapping a patched llama.cpp**, not a quant
release. The 1.9x claim is decode vs **mainline llama.cpp b12649**, tg1024, on
UD-Q4_K_XL with F16 KV [M]:

| GPU | New Unsloth | Mainline | Ratio |
|---|---:|---:|---:|
| B200 | 110.77 | 68.00 | 1.63x |
| RTX PRO 6000 | 125.24 | 81.35 | 1.54x |
| A100 40GB | 67.02 | 45.02 | 1.49x |
| L4 | 42.88 | 35.84 | 1.20x |
| T4 (5 MoE layers on CPU) | 23.90 | 19.71 | 1.21x |
| gfx1151 Linux | 32.78 | 24.15 | 1.36x |
| gfx1151 Windows | 25.65 | 13.74 | **1.87x** |

"Up to 1.9x" is the last row. The mechanism list, from the pin commits:

- **Dense attention for 2-8 token ubatches** (#405/#431). This is the verify-batch
  path: a small dense kernel instead of a masked/score-plane path.
- **Inkling 2 graph dedupe / graph fold** (#386/#419) — deduplicates the nodes the
  3 loop visits emit.
- **Quantized K/V banded attention + shared banded mask** (#378/#386/#399). Fixes
  Q4_0/Q8_0 KV costing *more* memory than F16 because of 256-value block padding.
- **Short-conv fusion with the recurrent state read in place** (#462).
- **One MoE cache entry per expert weight for looped layers** (#421).
- **DSpark speedups**, and depth 2 as the default (`--spec-draft-n-max 2`).

### 2.2 What is not there

- **No 2-bit dequant change.** No IQ2 kernel, no new GEMV shape, no fused MoE
  representation change in the release notes or the pin commits.
- The benchmarks are on **Q4_K_XL** and repeat the same ordering on **Q2_K_XL**
  (B200 69.67 -> 113.90), which is what you would expect if the gain were
  graph/schedule, not quant-specific. [A]
- "1.9x faster" in the release body also appears as "processes **prompts** up to
  1.9x faster when every expert fits" — that is prefill, a different claim from the
  decode table.

### 2.3 What it is worth on our 1.70 GB dense read

**0 ms.** None of these mechanisms changes the bytes of the dense term. Their
expert-cache-per-weight idea is already equivalent to our 26-slot per-layer bank,
which persists across the 3 loop visits of the same layer.

The only transferable item is DSpark: 1.24x/1.17x greedy, 1.13x/1.11x at T=1,
0.4 GB Q8_0 drafter, depth 2 optimal ("the third draft token is rarely accepted")
[M]. We already tested DSpark here and it was negative on prose; their own depth-2
result matches our k=4 suffix measurement of A=0.46.

There is one useful *diagnostic* coincidence: "dense attention for 2-8 token
ubatches" is precisely the kernel shape our 442.8 ms k=4 pass needs. That is not a
port of their code; it is confirmation that the small-ubatch attention path is the
right thing to fix.

### 2.4 Gate

None. No code to port, no bytes to save. Do not spend a GPU run on this item.
If anything is borrowed, it is the *category* of fix in §3.7, not the patch.

---

## 3. DFlash 2

Sources read: `incoai/Inkling-2-Mini-DFlash2` config and safetensors header (all 81
tensors enumerated); the reference implementation `z-lab/dflash` `dflash/model.py`
(MIT); llama.cpp PR #33073 (merged 2026-11-26) and `src/models/dflash2.cpp`;
the DFlash 2 blog (per-position hazard table); oMLX `speculative/dflash/*` and its
integration doc; GGUFs from `maternion/` and `gufo-org/`.

### 3.1 Artifact and licence

- Weights: **Apache-2.0**. Code: **MIT**.
- **494,983,424 parameters**, BF16, file 989,975,616 bytes (990 MB).
- Not a standalone model: no `embed_tokens`, no `lm_head`. It borrows the target's
  embedding table (with Inkling's `embed_norm`) and the target's output head.
- Paths that exist today: SGLang (`--speculative-algorithm DFLASH`), vLLM, Splash,
  **llama.cpp** (`--spec-type draft-dflash2`, merged), Ollama, **oMLX/MLX**. GGUFs
  exist from 300 MB (Q4_K_M) to 1.0 GB (BF16). It is **not** mlx-vlm-only.

### 3.2 Architecture, exactly

| Part | Value |
|---|---|
| Backbone | 5 x Qwen3 layer, hidden 2304, 32 heads / 8 KV, head_dim 128, SwiGLU 6912 |
| Per layer | q 4096x2304, k/v 1024x2304, o 2304x4096, MLP 3x6912x2304, 2 dynamic convs = 74.05M |
| Attention | symmetric sliding window **2048**, non-causal within the 8-token block |
| Block | 8 (anchor + 7 masks), mask token id **200056** |
| Dynamic conv | 2 taps, group 16, `kernel_projection` 2304->576 + `base_kernel` [2,2,2304], applied before attn and before MLP |
| Context fusion | `fc` 9216->2304 (21.23M) then RMSNorm |
| Selector | 2 codebooks 201024x256 (51.46M each) + hidden proj 2304->256 (0.59M), top-k 16, rank 256 |
| Logits | target head, softcap 30 applied **after** the selector correction |
| Total | 5x74.05 + 21.23 + 103.5 = 494.98M |

First gate: `token_embd_scale` + `embed_norm`. llama.cpp PR #33073 adds
`model.embed_norm.weight` copied from the target because "the draft borrows the raw
target embeddings, Inkling norms them before its first layer". A conversion that
misses it gives **zero acceptance** (the maternion card warns exactly this).

### 3.3 Inputs: which target hidden states

`target_layer_ids = [5, 23, 41, 48]`, counted in **loop visits**, not unique layers.
With 48 visits (6 prelude + 3x12 core + 6 postlude):

- **5** = output of the last prelude layer,
- **23** = pass 2, core layer 5 (visits 18-29 are pass 2),
- **41** = pass 3, core layer 11 (last core visit),
- **48** = the **final-norm output** (llama.cpp validates that the list ends at
  `num_layer_visits`; the converter raises otherwise).

They are concatenated to 9216, projected by `fc` to 2304, RMSNormed, and used as the
K/V context for all 5 draft layers. Per [`dflash/model.py`]:
`k = cat([k_proj(target_hidden), k_proj(noise)])`, same for `v`; the block queries
attend over context + block. The draft has **no KV of its own for context**; its
cache is the projected context K/V, one ring per layer.

So the engine must expose four residual rows per accepted position, including one
mid-loop (visit 23) and one at the final norm. Everything else is standard.

### 3.4 What tokens/pass it actually achieves

Published [M], model card, H200, BF16 target, block 8 (7 drafts), temp 1.0,
<= 4096 new tokens, mean completion tokens per verification step:

| GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench |
|---:|---:|---:|---:|---:|
| 4.96 | 4.97 | 4.80 | 4.88 | 3.90 |

**What is not published: acceptance at 500K, acceptance at 2.06 bpw, and the
per-position hazard for Inkling.** No public source reports any of the three. The
draft's cost is context-independent (window 2048), but its *acceptance* at depth is
not measured publicly, and a quantized target can only reduce draft/target agreement.

The best public substitute is the DFlash 2 blog's per-position table for a
**5-layer** drafter (Qwen3-4B, GSM8K), conditioned on all earlier positions being
right [M]:

| position | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recall@1 | 85.4 | 80.3 | 79.4 | 78.3 | 77.5 | 75.9 | 72.9 |
| Recall@16 | 99.5 | 97.3 | 94.8 | 92.6 | 90.8 | 89.4 | 87.8 |

Acceptance = 1 + sum of the cumulative products. Check: 1 + 3.2756 = 4.2756,
which is exactly the 4.27 the blog reports [A]. For a 4-position verify:

```
k=4: 1 + (0.854 + 0.686 + 0.545 + 0.426) = 3.51 tokens/pass
k=5: 3.84      k=8: 4.28 (matches published)
```

DFlash 2's selector adds +0.34 over base DFlash at T=0 on this table (4.27 -> 4.61)
[M], so k=4 with the selector is ~**3.8**. Scaling to Inkling's published 4.96
(3.96 accepted vs 3.28, x1.21) gives ~**4.0** [A/S].

**Conclusion for the 2.59 target:** a DFlash-class drafter at k=4 is projected at
3.5-4.0 tokens/pass on published curves, i.e. 35-55% above the 2.59 requirement.
That is a projection from a different model, not a measurement on ours. The 2.59
target is not demanding by DFlash standards; the risk is entirely in the domain
shift to a 2.06 bpw target, not in the drafter's capacity.

### 3.5 Cost on our engine

| Item | Bytes/pass | ms at 142 GB/s |
|---|---:|---:|
| Draft weights @ 2.06 bpw | 127.5 MB | 0.90 |
| Selector codebooks @ 2.06 bpw | 26.5 MB | 0.19 |
| Target head, 8 rows (read again for the draft) | 246 MB | 1.73 |
| Draft context K/V ring, 5 x 2048 x 2048 fp16 | 42 MB | 0.30 |
| Feature ring (fused 2304-wide, 2048) | 9.4 MB | 0.07 |
| **bytes total** | **~0.45 GB** | **~3.2** |

ALU: 5 layers x 8 positions x 74.05M x 2 = 5.9 GFLOP, plus 8 x 201024 x 2304 x 2 =
7.4 GFLOP for the head, plus the selector lattice (negligible). On this card that is
2-4 ms if it overlaps with the byte stream. Realistic total: **4-7 ms per pass**,
i.e. 8-13% of a 52 ms verify. That is the same relative overhead DFlash 2 reports
("around 1% added cycle latency") only on hardware whose verifier is ~10x cheaper
per pass than ours; the *relative* cost is higher here and must be budgeted.

At 52 ms verify + 6 ms draft:
- 2.59 tokens/pass -> **44.6 tok/s**
- 3.5 tokens/pass -> **60.3 tok/s**
- 4.0 tokens/pass -> **68.9 tok/s**

Today's path, for contrast: 1.46 tokens/pass at 73 ms = 20.0 tok/s [M/P].

### 3.6 What the engine has to add

1. **Three capture taps + final norm**, at visits 5, 23, 41, 48. Writes ~37 KB per
   accepted position. The visit index must be computed over the *loop schedule*,
   not the unique layer list; visit 23 is pass 2 layer 5.
2. **`fc` + `hidden_norm`** 9216->2304, once per accepted position.
3. **Draft graph**: 5 layers of q/k/v/o + SwiGLU + two 2-tap grouped dynamic convs,
   symmetric SWA-2048 attention over [context ring | block], non-causal within the
   block.
4. **Context K/V ring** per layer, append-only, 2048 slots, rolled back on rejection
   (llama.cpp needed PR #32045 for exactly this).
5. **Selector**: target head over 8 rows -> top-16 per position -> rank-256
   bilinear score -> greedy walk with a sequential dependency of 8 steps.
6. **Accept**: greedy prefix match + the bonus token from the target's last verified
   row (our existing rule). Distribution-preserving sampling is optional; greedy is
   enough for us and avoids carrying `q`.
7. **Rollback**: trim draft ring and target KV to the accepted length.

No training is required *if* the checkpoint transfers. If acceptance collapses on
the IQ2 target, the fallback is to train/adapt the selector only (2.6M params) on
our target's hidden states, which is far cheaper than retraining the 5-layer
backbone.

### 3.7 Why this also explains the 442.8 ms / 206 mismatches

Not a claim, a hypothesis with a test. Our own `docs/spec-verify.md` says the k=4
pass must (a) use the m=1 GEMV shape with 4 accumulators, one workgroup per 28 rows,
**not** `prefill_gemm` (24 WGs at m=4), and (b) use `dispatch_fused`, which reads
K/V once with the online softmax in registers, **not** a per-query score plane
(`Attn2::dispatch` writes 48 MB per visit; replicating it per query adds 1.15 GB and
3x the QK/AV ALU). 442.8 / 66 = 6.7x is the shape you get from falling into both:
4 separate weight streams and 4 score planes. The 206 mismatches point at the same
place: a per-query causal bound. The line to check is the one in
`shaders/attn_prefill2.comp:181`:
`if ((KK) > qbase + cl*Quint(QPT) + uint(t)) continue;` — with `qbase` per query,
not per block.

Cheapest discriminating test: run the k=4 pass with rows 1-3 forced to the **same
token as row 0** and require all four logit rows to match the m=1 logits bit-exactly.
That separates stride/mask bugs (mismatch) from drafter quality before any acceptance
number is trusted. A 20% mismatch rate would corrupt any tokens/pass measurement.

### 3.8 Gate

1. **Correctness, before anything else**: duplicate-token k=4 vs m=1, 0 mismatches
   over 256 positions.
2. **Speed**: k=4 <= 52 ms. If the fused path lands at the documented 68-73 ms
   first, the remaining 16-21 ms is the `dispatch_fused` + 4-accumulator GEMV work,
   not a new research problem.
3. **Acceptance**: run the 300 MB Q4_K_M GGUF draft (or requantize to 2.06 bpw)
   against our target on 32 prompts, count tokens/pass at k=4 and k=5.
   Go if >= 2.59, kill if < 2.0 after the selector is enabled.
4. **Memory**: draft 127 MB + codebooks 27 MB + rings 51 MB = 205 MB. Our device
   budget is 9.39 GB against a 13.5 GB working set at 500K, so this must come out of
   the expert bank or KV, not from free VRAM. Check before building the graph.

---

## 4. What is not knowable from public sources

- DFlash 2 acceptance on Inkling at **any** context beyond 4096 tokens, at 500K, or
  at 2.06 bpw. Only the five benchmark means at block 8 on H200 BF16 exist.
- DFlash 2's **per-position hazard for Inkling**. The 3.51@k=4 figure is arithmetic
  on a Qwen3-4B table, not an Inkling measurement.
- Whether IQ2_XXS hidden states are close enough to the BF16 states the drafter was
  trained on. This is the single largest risk and is a one-day measurement.
- LoopCD's effect on Inkling at 500K, or at 2.06 bpw. oMLX measured ARC/HumanEval
  on oQ4e with MTP; nothing at depth.
- The exact kernel diff inside Unsloth's `b12649-mix-c7059d6` binary. The pin
  commits name the upstream PRs, but the tagged `unslothai/unsloth` repo contains
  the app, not the ggml kernels, and no commit in v0.1.923-beta touches dequant.

## 5. Order of work

1. Fix the k=4 verify pass (mismatch 0, then <= 52 ms). Nothing else can be
   measured until the verifier is correct.
2. DFlash 2 acceptance on our target. This is the only item that can produce
   2.59 tokens/pass, and the only one worth GPU time this week.
3. LoopCD, only as a quality lever, only after (1) and (2), and only in the fused
   m=2 postlude form.
4. Unsloth: no action.
