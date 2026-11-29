# Lever audit: legality first, then the prefill share and the 20 ms budget

Status: 2026-11-29. **CPU-only analysis. No GPU job was run** (the card is owned by
another job). Every number is tagged:

- **[M]** measured, with the artifact named
- **[Mod]** modelled from measured components (arithmetic on measured bytes/rates)
- **[S]** speculative / unbuilt / unmeasured

Sources read, not re-derived: `docs/MASTER-HANDOFF.md` 0a2, `docs/serve-500k.md`,
`docs/loop-reuse.md`, `docs/cross-pass-kv.md`, `docs/kv-precision.md`,
`docs/read-selector.md`, `docs/sparse-kv.md`, `docs/weight-reduction.md`,
`docs/prefill-attn.md`, `docs/prefill-chain.md`,
`results/raw/prefill-chain/run69-real500k-fixed.txt`,
`build/llama-b12810/src/models/inkling2.cpp`.

The measured graph used throughout: 499,995 context, 13.30 tok/s, p50 65 ms [M].

---

## 0. Verdicts

| # | Lever | Legal? | Exact? | Value | Status |
|---|---|---|---|---|---|
| 1 | Cross-pass projection sharing | **illegal** | - | **0 ms** | delete from the plan |
| 2 | 32K head candidate list | legal | greedy-conditional; **not** exact under sampling | **-2.26 ms [M]** on the M17 graph, -5.0 [Mod] on the 65 ms head | keep, gate recall |
| 3 | Lower-precision / block-scaled KV | legal | not exact | **negative**: 32.9% output error at 36 B/key [M] | closed |
| 4 | Batch the 8 global visits into one launch | legal | exact | **~0 ms** (each visit is already 202-211 GB/s of 255) | drop |
| 5a | Cross-pass KV read halving | **illegal** (serial chain) | - | **0 ms** reads (storage only) | drop; measured +2.3% at 32K proves it |
| 5b | K/V repack 80 -> 72 B (drop pad) | legal | **exact** | **-2.5 ms [Mod]** | build |
| 5c | Vector-load / 8-key unroll the two attention passes | legal | **exact** | **-4.7 ms [Mod]** (rate 202 -> 255) | build |
| 5d | pq88w per-head selection at 23% union | legal | approximate (4.82% err) | -17.4 to -18.7 ms [Mod], 0 if the gather is <90 GB/s [S] | the only path past ~26 tok/s; gather unbuilt |
| 5e | Retrieval on block means / pages | legal | approximate | 14.6-17.8% error at a 20-25% budget [M] | rejected |

Ceiling: **~38.5 ms / 26 tok/s with exact dense KV**, **~26.6 ms / 37.6 tok/s if the sparse
gather works at the 255 GB/s ceiling**. 20 ms is not reachable at 500K on this card with
this model. Section 3 gives the exact byte argument, section 5 the only configuration
that does reach 50.

---

## 1. Task 1 - legality audit

### 1.1 Cross-pass projection sharing: ILLEGAL. Value 0. Delete it.

**Answer to the question asked: the loop passes a *different* hidden state into every
looped layer on every pass.** Therefore q/k/v/rel/sink/gate outputs differ per pass and
no projection can be shared.

Evidence, from the graph itself:

1. `inkling2-loop.cpp:99-113` resets the residual stream at the top of each pass:
   `cur = prelude` (i.e. `X6`) and `blocks = prelude_blocks`. So the *raw* input to
   layer 6 is the same tensor on all three passes. That is the only repetition in the
   loop, and it stops at the first control tap.
2. `inkling2.cpp:330-335`: before any projection, every attention input is replaced by
   `control(inputs[j], message(LOOP_CTRL_Q+j), ...)`, and `inkling2.cpp:410-412` does the
   same to the FFN input. `control()` (`inkling2.cpp:263-273`) computes
   `x' = x - tanh(Wf z)*x + tanh(Wg z)*m` with `z = Wd * rms_norm([x; m])`.
   `m` is the pass message from `mix(bank, bank_out, msg_query)`, and `bank_out = Y_{p-1}`
   (`loop-reuse.md` section 2, lemma). Different pass, different `m`, different `z`,
   different `gain`/`forget`, different `x'`.
3. `inkling2.cpp:345-347`: `x'` is then RMS-normalised and fed to `wq`/`wk`/`wv`/
   `attn_rel`/`attn_sink_proj`/`wqkv_gate`. Every one of those six GEMVs is a linear map
   of a *different* input on each pass.
4. For layers 7-17 the pre-control input is not even the same tensor: it is the residual
   stream produced by the previous layer of the same pass, which is itself downstream of
   the different message.

The gate rank does not rescue it. `ctrl_down` is a 64-wide bottleneck per (cur, msg) half
(`down_cur` 64x2304, `down_msg` 64x2304, `gain` 2304x64, `forget` 2304x64 - the four F32
matrices fixed in `bd18671`). The message enters through 64 numbers, but `gain` and
`forget` are full 2304-wide vectors and the output is `x' = (1-f)*x + g*m`, which is
nonlinear in `z`. Knowing `z_p` exactly does not give `x'_q`; and `z` itself differs
because it normalises `[x; m]`.

**The one invariant quantity in the whole loop** is layer 6's *attention* depth mix:
`mix(blocks=[input_0], cur=X6, attn_res_query(6))` (line 324) is the same three (or one,
for SWA) vectors on all three passes, because the block push at line 399 happens after
attention and `blocks` is reset to `prelude_blocks` at the pass boundary. The FFN mix at
layer 6 is already different: it runs on the layer's attention output (line 409). The
attention mix is timed at **0.0 ms** in the phase table (`serve-500k.md`, "mix 0.0").
Sharing it is legal, exact, and worth nothing.

So the "~4-5 ms" attributed to this lever is **zero**. The 1.5 GB/token of dense weight
traffic stays at 1.5 GB/token. It is read three times because the *input* is different
three times, not because the schedule is lazy. `docs/MASTER-HANDOFF.md:184` and
`:188-189` and `docs/integration-plan.md:71` inherit this number; this document
supersedes it (the handoff file itself is not edited, per instruction).

The nearest legal relative - visit-aware weight residency - is already disproved:
`loop-reuse.md` section 3, reuse distance is 11 layer visits and 1.2-1.8 GB against an
80 MB Infinity Cache.

### 1.2 Head candidate list (32K): legal, exact only for greedy, recall unmeasured

Facts:

- The head is 201,024 x 2,304 at 4.25 bpw = **246.05 MB**, and the phase table puts the
  head phase at **~6 ms** [M]. A 32K row subset is **40.11 MB** [M arithmetic], i.e.
  16.3% of the rows.
- **Measured value**: -2.26 ms on the M17 26.03 ms graph, where the full head was
  2.70 ms at 91 GB/s and the list is 0.44 ms [M] (`weight-reduction.md` 2.2/2.4). On the
  current 65 ms graph, if the ~6 ms head is dequant-bound at the same rate, the same 84%
  row cut is **-5.0 ms** [Mod]. The honest bracket is -2.26 [M] to -5.0 [Mod]; do not
  quote 5 as measured.
- **Exactness.** Greedy argmax is exact *iff the argmax token is in the list*. That is a
  recall property of the list, and **it has never been measured** -
  `weight-reduction.md:61` records the lever as "Prior only; recall unmeasured". The
  proposed gate is argmax recall >= 99.5% and top-5 recall, on 4K/32K/500K logit dumps.
  Until that dump exists, the list is an approximation with an unknown error.
- **Under sampling it is not exact even in principle.** The engine samples at temp 0.7 /
  top-p 0.9 (`serve-500k.md`). Renormalising over 32K of 201K rows changes the
  partition function; the tail is truncated, not skipped. The gate is KL <= 0.02 nats,
  which is also unmeasured. So: exact-for-greedy (conditional), biased-for-sampling.
- **Build cost.** The list is a *static row subset*, so building it is a compaction:
  read 246 MB, write 40.1 MB, once per model load (or once per request if it is built
  from the prompt unigram, which is a 201K-bin count over <=500K tokens plus a 40 MB
  gather - sub-100 ms on this CPU). Per position is not meaningful: to choose a list per
  position you would need all 201K logits first, which is the thing being avoided. The
  list is per load or per request, never per token.
- **The prior is document-shaped, not generation-shaped.** The real 499,995-token prompt
  has only 14,448 distinct tokens and its top-16k unigram covers 100% of occurrences
  [M] (`weight-reduction.md` 2.2), so a 32K list is plausible for document QA and says
  nothing about what the model wants to emit next.

Verdict: keep as a cheap, exact-if-gated lever worth -2.26 [M] to -5.0 [Mod]. It does not
change the ceiling.

### 1.3 KV precision: closed in both directions. The 2.5 bits/value premise is off by 2x.

**The engine's KV is not 2.5 bits/value.** It is 80 B per key *per plane*, K and V
separately, so **160 B per key per visit for 256 values = 5.0 bits/value** [M].
`Attn2::new` binds the score pipe to `kcache` and the V pipe to `vcache`
(`serve-500k.md` "Task 2"), and the visit reads `8 x 500K x 80 B` of K plus the same of
V = **640 MB** [M]. The 80 B is exactly `4 blocks x 20 B`, block = `[f16 scale][16 B nibbles]
[2 B pad]`: 64 B of payload, 8 B of f16 scales, **8 B of pure padding** per 128-dim key.

Headroom, downwards: **none.**

- A 2-bit search copy used as the actual weights (36 B/key, 2.25 b/value) produces
  **32.9% output error** [M] (`sparse-kv.md:61`, "q2 top 25% keys but q2 weights, no q4 K
  read": relerr 0.329, cos 0.922).
- The 500K softmax is **not sparse** [M] (`serve-500k.md` Task 2c: 18 of 24 heads have
  180K-500K keys above 1e-6 weight; reaching 1-1e-7 needs all 245 blocks; top-64K keys
  hold 17-73% of the mass). A non-sparse softmax is exactly the case where V
  quantization error accumulates over 500K terms instead of being carried by a few large
  weights. Sparsity would have made 2-bit V viable; it is measured absent.

Headroom, upwards: **worthless.** q8K/q4V recovers 1.0% of the cross-pass PPL gap for
+21.7% KV bytes; q8/q8 recovers 4.6% for +43% [M] (`kv-precision.md`). The +6.3% sharing
loss is representational, not numerical.

Headroom, sideways: **10% of the bytes, exact.** Removing the 2 B pad per 20 B block takes
80 -> 72 B/key (the same 72 B the llama.cpp q4_0 accounting already uses: 576 MB/visit
[M] in `read-selector.md`). 640 -> 576 MB/visit, 5.12 -> 4.608 GB/token. That is
**-2.5 ms at the measured 202 GB/s and -2.0 ms at 255** [Mod] - the repack is a byte cut,
so it saves less the faster the kernel already is. The scales can be spilled to
a separate SoA array (8 B/key) so the payload is 2 clean 32 B sectors per key instead of
2.5.

Verdict: KV precision is a closed axis. The remaining KV lever is byte *layout* and
request *shape*, not bits per value.

### 1.4 Batching the 8 global visits into one launch: ~0 ms

- Each visit reads 640 MB in 3.02-3.16 ms = **202-211 GB/s of the 255 ceiling (79-83%)**
  [M]. That is already a streaming kernel, not a launch-bound one.
- The visit already contains 44.4 dispatches and 37.6 barriers inside one command buffer
  [M] (`serve-500k.md` Task 2a). At ~5 us per dispatch the whole 8-visit dispatch set is
  ~1.8 ms of *issue* cost, but it overlaps GPU execution inside a single submit; the
  measured evidence that it is not exposed is that removing entire passes moved the
  visit by 0.1 ms (fold-stats-into-pass-A: 3.26 -> 3.16 ms [M]).
- Batching 8 visits joins 8 *different* KV slots (5, 11, 17, 23), so there is no shared
  byte to amortise. `cross-pass-kv.md` shows 11 and 17 are stored once, but the three
  visits to slot 11 happen 11 layer evaluations apart in a serial chain, and the slot is
  640 MB against an 80 MB Infinity Cache. Deferring the three attentions to one pass over
  K/V is impossible: layer 11 pass 0's output feeds layer 12 pass 0.
  **This is the same argument that kills cross-pass weight reuse, applied to KV.**

So the 5 ms that *is* available in attention is not batching, it is request efficiency:
80 B per key spans 2.5 32 B sectors, so a per-key load rounds to 3 sectors (20% fetched
and discarded) unless the thread reads 8 keys at once, and the score pass issues 20 word
loads per key. The measured precedent for the fix is the V sum: an 8-key unroll with 16
loads in flight took it 3.78 -> 1.50 ms (42 -> 107 GB/s) [M].
A `uvec4`-vectorised, 8-key-unrolled score pass is the lever, not a bigger launch.

### 1.5 Every legal way to read less than 640 MB per visit

Baseline: **5.12 GB/token** = 8 visits x 640 MB [M].

| Option | Bytes/token | ms @202 | ms @255 | Delta vs 25.3 | Exact? | Evidence |
|---|---:|---:|---:|---:|---|---|
| dense today | 5.12 GB | 25.3 | 20.1 | 0 | yes | [M] |
| cross-pass sharing (11/17) | **5.12 GB** | 25.3 | 20.1 | **0** | yes | [M] 32K decode +2.30%, not +16% |
| K/V repack, no pad | 4.608 GB | 22.8 | 18.1 | **-2.5** | yes | [Mod] |
| + `uvec4` / 8-key unroll (rate 255) | 4.608 GB | 18.1 | 18.1 | **-7.2** | yes | [Mod] |
| pq88w 23.05% union | 1.18 GB | 5.8 | 4.6 | **-19.5 / -20.7** | no, 4.82% err | [M] err, [S] gather |
| + selector scan | +8 B/key | +2.02 | +2.02 | **-17.5 / -18.7** | no | [M] err, [Mod] bytes |
| pq88w 49.25% union | 2.52 GB | 12.5 | 9.9 | **-12.8 / -15.4** | no, 1.80% err | [M] err |
| + scan | +2.02 | | | **-10.8 / -13.4** | no | |
| q2 36 B/key weights | 1.18 GB | 5.8 | 4.6 | -19.5 | no, 32.9% err | [M] closed |
| block-mean / page retrieval | 20-25% pages | | | -? | no, 14.6-17.8% err | [M] rejected |
| cross-*layer* KV share (11 vs 17) | - | - | - | **0** | no | [S] and strictly worse than cross-pass |

Notes that matter for the plan:

1. **Cross-pass sharing saves zero read bytes.** It halves *storage* (2.56 -> 1.28 GB
   global) and that is worth having for the 500K fit, but the 32K A/B measured +2.30%
   decode where a read halving would have given +16% [M]. The handoff's own line
   (`MASTER-HANDOFF.md:17-20`) already says this; it has not been reflected in the
   "sparse KV buys 5-8 ms" arithmetic.
2. **The selector scan is 2.02 ms per token for all 8 visits, not per visit.**
   `read-selector.md:268-269` derives it from bytes: `8 heads x 500K x 8 B = 32 MB/layer`
   -> 0.25 ms/visit -> 2.02 ms for 8. `serve-500k.md` "Task 3" and
   `MASTER-HANDOFF.md:163` multiply it by 8 again ("2.02 ms x 8 = 16.2 ms") and then
   conclude sparse KV buys only 5-8 ms. That is an 8x unit error. With the correct
   accounting, pq88w at 23% union is **~6.2 ms of attention** (2.02 scan + 4.16 gather
   at 255), which is the number `read-selector.md:217` and
   `integration-plan.md:70` already use. **The sparse lever is 3x bigger than the
   handoff says, and its risk is entirely in the gather, not in the scan.**
3. **The gather is the whole risk.** The only measured sparse gather is **34 GB/s**
   (one workgroup, 25% contiguous) [M]. 1.18 GB at 34 GB/s is 34.7 ms: worse than dense.
   At 255 GB/s it is 4.6 ms. The gate is a measured >= 200 GB/s gather at a 23% union,
   and nothing else about the sparse path is worth building before that number exists.
4. Union gather is a random-access stream, and this card's Infinity Cache is 80 MB
   against a 1.18 GB working set, so 255 GB/s is the optimistic end. If the gather lands
   at 150 GB/s, the 23% path is 2.02 + 7.9 = 9.9 ms, still -15 ms. It only dies below
   ~90 GB/s.

---

## 2. Task 2 - the prefill share, from `run69-real500k-fixed.txt`

Inputs: 31 chunks of 16,384 tokens (chunk 30 = 8,475), per-chunk GPU and wall times
[M]. Chunk 30 is normalised to a 16K equivalent (x1.933) because the attention term
scales with queries per chunk; all fits below use normalised values, and the raw totals
are quoted alongside. History at chunk `c` is `16384*c`.

Raw totals from the log: wall **9,103.3 s = 151.7 min**, GPU **8,502.3 s**, 499,995
tokens, 54.9 tok/s [M]. The five checkpoint writes (13.16 + 13.86 + 20.93 + 13.86 +
13.98 = 75.8 s) are inside the per-chunk walls, i.e. inside the 151.7 min, contrary to
the "excluded from tok/s" note in `prefill-chain.md:47`; they are 0.8% and immaterial.
Chunk 0 also carries the 13.2 s checkpoint write and a 4.8 s reload, which explains most
of its +47 s residual below.

### Fit

`T(c) = W + A * history`, ordinary least squares, history in millions of tokens:

| fit | W (s/chunk) | A (s per Mtoken of history) | R^2 | attention | share of 151.7 min |
|---|---:|---:|---:|---:|---:|
| wall, all 31 | 29.8 | **1.113** | 0.9525 | 8,478 s | **141 min (93%)** |
| GPU, all 31 | 11.0 | **1.108** | 0.9533 | 8,442 s | 141 min |
| wall, 0-15 | 58.5 | 0.928 | 0.9771 | 1,826 s | - |
| GPU, 21-30 | 42.2 | **1.100** | **0.9999** | 4,595 s | 91% of those chunks |

The slope is stable: 1.108 over all 31 chunks vs 1.100 over the clean last ten
(R^2 = 0.9999), i.e. **18.2 s per additional 16K block of history** [M]. The residual
structure is a *level* shift at chunk 21, not a slope change: chunks 16-20 sit up to 89 s
below the line (worst at c20) and chunk 21 jumps +136 s where the line predicts +18.2 s.
Residual range over all 31 chunks: -89 to +47 s, rms 36 s. A step-dummy fit absorbs the
shift with S = 118 s and drops A to 0.81, but that model is **rejected**: the attention
kernel alone requires A >= 0.90 (below).

Independent lower bound on the attention term. `prefill-attn.md` measures the batched q4
flash kernel at **1.795-1.815 TFLOP/s** [M]. The 8 global visits over 500K causal
pairs are `8 x 2 x 2 x 24 x 128 x (500K^2/2)` = 1.229e16 FLOP -> **6,867 s = 114.4 min**
at that rate. That is a floor on the attention term of the whole prefill, and it already
excludes the rel-bias work, the SWA visits and any rate loss from the 16K-query tiling.
A = 6,867 / 7.619 Mtok = **0.901** s/Mtoken minimum.

So A lies in **[0.90, 1.11]** s/Mtoken, and the attention share of the 151.7 min is
**114-141 min (75-93%)**. The log fit's 1.113 is the best single estimate; the kernel
measurement proves it cannot be much lower.

### What 2x faster prefill attention saves

Half of 114-141 min = **57-71 min**, i.e. the 500K prefill goes from 151.7 min to
**81-95 min** (54.9 -> 88-103 tok/s) [Mod, over a measured kernel rate].

The 2x is credible, not hopeful: the kernel runs at 17% of the RX 6700's 10.6 TFLOP/s
FP32 peak, is instruction-issue bound at 5-6 TFLOP/s, and sits at ~30% of that bound
[M] (`prefill-attn.md` section 4). The named steps - 8-lane clusters with 16 dims per
lane (double the FMA per reduction), lane-0 exp plus broadcast, double-buffered key
staging - are all local to the inner loop, and none of them changes the math contract.
Bench gate: >= 3.4 TFLOP/s at M=256, 500K keys, cos >= 1.0 vs the current kernel.

Note what this does *not* buy: prefill is 151.7 min once. At 13.3 tok/s a 256-token
answer is 19 s. Prefill reuse (the resident c30 checkpoint, TTFT 5.7-6.4 s [M]) beats
a 2x prefill speedup by ~700x for repeat questions (6.4 s of TTFT instead of 75 min of
saving). A 2x prefill is worth having for the cold first question, nothing more.

---

## 3. Task 3 - what 20 ms actually requires

20 ms = 50 tok/s = **5.1 GB/token at 255 GB/s with zero non-byte latency**.

### The budget, from the measured 65 ms

| component | now | floor | basis of the floor | tag |
|---|---:|---:|---|---|
| global attention, dense | 25.3 | **18.07** | 4.608 GB (repacked, no pad) at 255 GB/s | [Mod] on [M] bytes |
| global attention, pq88w 23% | 25.3 | **6.18** | 2.02 scan + 4.16 gather at 255 GB/s | [Mod], gather [S] |
| ctrl (fixed) | 2.62 | 2.62 | latency chain, 8 dispatches / 6 barriers x 32 | [M] |
| FFN bank | 8.1 | 4.55 | 920 MB at 202 GB/s (now 114 GB/s) | [Mod] |
| dense projections q/gate/k/v/rel/sink | 9.0 | 5.88 | ~1.5 GB at 255 (now ~200) | [Mod] |
| copies + barriers | 3.3 | 2.0 | 1195 copies; full fusion measured at 5-7 ms, not 30 | [M]/[Mod] |
| head | 6.0 | 0.44 | 32K list at the measured head rate | [M]+[Mod] |
| O projection | 1.9 | 1.33 | 340 MB at 255 | [Mod] |
| SWA attention | 2.1 | 2.1 | 40 x 53 us, window 1024, at the floor | [M] |
| rest | 3.0 | 1.5 | | [Mod] |
| unexplained (table sums to 61.3 vs p50 65) | 3.7 | 0 | | [M] |
| **total** | **65.0** | **38.5** | **26.0 tok/s** | |
| **total with pq88w** | | **26.6** | **37.6 tok/s** | |

Every "floor" column assumes the kernel hits the *card's* streaming rate with the *same*
bytes. None of them assumes a new representation.

### The byte argument, which is the whole answer

- Zero KV, zero head, zero overhead: the weights alone (1.5 GB dense + 0.92 GB experts +
  0.246 GB head = 2.67 GB) are **10.5 ms at 255 GB/s**.
- Dense KV is **4.608 GB even with the padding removed** = 18.1 ms at 255 GB/s. Adding the
  weights gives 7.28 GB = **28.6 ms = 35 tok/s as an absolute asymptote** with this model
  and dense KV, at 100% bandwidth efficiency and zero latency anywhere.
- Measured reality is 79-83% efficiency on attention, 114 GB/s on the expert bank, and
  ~9.8 ms of tail phases that are latency chains, not bandwidth: ctrl 2.62 + copies 3.3 +
  SWA 2.1 + O 1.33 + head 0.44.

**50 tok/s is not reachable at 500K on this card with this model.** The ceiling with
exact dense KV is **~38.5 ms / 26 tok/s**; with the sparse path working at the 255 GB/s
ceiling, **~26.6 ms / 37.6 tok/s**.

The arithmetic that closes it: at 20 ms, after the 6.18 ms sparse attention there are
13.8 ms left for everything else. Those components sum to **20.4 ms** at their floors
(FFN 4.55 + projections 5.88 + ctrl 2.62 + copies 2.0 + head 0.44 + O 1.33 + SWA 2.1 +
rest 1.5). So 50 tok/s needs another **6.6 ms of cuts out of phases that are already at
the streaming rate or already a latency chain**, on top of a 23%-union selector with a
4.82% error that has never been measured at 500K. There is no legal lever in the plan
that produces those 6.6 ms.

The binding constraint is not KV bytes any more: it is the non-attention phases plus
18.1 ms of exact dense attention. Sparse KV at 23% union removes the attention term and
leaves the rest, which is why the composite projection in `integration-plan.md` is wrong
in the other direction: it uses a correct 6.18 ms attention but a 16.25 ms "non-attention
floor" that is only "experts 9.25 + dense 7.0" and therefore omits ctrl (2.62), copies
(3.3) and SWA (2.1) - 8.02 ms of measured phases. Corrected, 20.17 + 8.02 = **28.2 ms =
35.5 tok/s**, not 49.6. Question the head too (6.0 ms measured, and the row subtracts a
head-list saving, so it may or may not be inside the 16.25) and the composite is
34.2 ms / 29.2 tok/s.

### The quality trade that would be required, and whether the selector supports it

For 50 tok/s, attention must be <= 3.75 ms at a zero-cost scan (20.8% of 4.608 GB at
255 GB/s). The measured best is **23.05% union at 4.82% mean error** (+2.02 ms scan) [M,
one layer, 128 queries, 129,152 keys]; the closest point that could hit 3.75 ms is
f=8%, which needs a better sketch than pq88w and was never measured.

What the measured selector does support: **23.05% union / 4.82% mean / 16.67% p99 /
27.84% worst pair** at f=10%, held out 4.76%/23.24%, scan 2.02 ms [M]. That buys
attention 25.3 -> 6.65 ms [Mod], i.e. 46.4 ms / 21.6 tok/s with nothing else changed, and
~26.6 ms / 37.6 tok/s if every other phase is also at its floor. It does not buy
50, and it is one layer of one 128K dump.

Extra risk that no doc has priced: the error is measured at **128K**, but the selector is
applied at **500K**, where the softmax is measurably flatter (18/24 heads spread over
180K-500K keys). A flatter softmax means a fixed top-10% captures *less* mass at 500K
than at 128K, so 4.82% is a lower bound at the target context. [S] The right measurement
is a 500K dump, and it does not exist.

---

## 4. Ranked legal levers, with value

Ordered by value per unit of build risk. "Value" is against the measured 65 ms.

| rank | lever | value | tag | gate |
|---|---|---:|---|---|
| 1 | **pq88w selection + union gather at 23%** | **-17.4 to -18.7 ms** (25.3 -> 7.9/6.6) | [Mod] on [M] err and bytes; gather [S] | measured gather >= 200 GB/s at 23% union, then <= 5% error vs dense on the 500K harness |
| 2 | K/V repack 80 -> 72 B + `uvec4` / 8-key unroll | **-2.5 ms alone, -7.2 ms with the rate at 255** | [Mod], precedent [M] (V sum 2.5x) | cos 1.0 vs current at 16K; measured >= 240 GB/s |
| 3 | Head 32K candidate list | -2.26 [M] / -5.0 [Mod] | [M]/[Mod] | argmax recall >= 99.5% on 4K/32K/500K dumps; KL <= 0.02 nats for temp 0.7 |
| 4 | FFN bank to 202 GB/s (Q2_0 ILP4 already built, untimed in-graph) | -3.55 ms | [Mod], isolation [M] 267.7 GB/s | in-graph slope, cos 1.0 |
| 5 | Dense projections to 255 GB/s | -3.1 ms | [Mod] | unlikely: these are already graph48 kernels at 99-178 GB/s; do not build before 1-4 |
| 6 | ctrl 2.62 -> ? | 0 | [M] fixed | closed |
| 7 | batch the 8 visits | 0 | [M] 202-211 GB/s | closed |
| 8 | cross-pass projection sharing | 0 | illegal, section 1.1 | deleted |
| 9 | cross-pass KV read halving | 0 | illegal, section 1.5 | deleted |
| 10 | lower-precision KV | negative | [M] 32.9% error | closed |
| 11 | block-mean retrieval | negative | [M] 14.6-17.8% error | closed |

Two frames, both true, do not mix them:

- **Incremental from the measured 65 ms with levers 1-4 only**: 65.0 - 17.4 (sparse at the
  measured 202 GB/s gather) - 5.0 - 3.55 = **39.1 ms = 25.6 tok/s** [Mod]. (The repack is
  inside lever 1's gather term, so it does not add again; if the sparse path fails,
  substitute lever 2's -7.2 and get **49.3 ms = 20.3 tok/s**.)
- **All components at their floor simultaneously** (section 3 table): **26.6 ms = 37.6
  tok/s** with sparse, **38.5 ms = 26.0 tok/s** dense. That frame assumes the projections
  and the FFN bank both reach the card's streaming rate, which nothing has measured.

So the honest target for the current build order is **~25.6 tok/s**, with a stretch to
**~37.6** only if every floor is hit.


---

## 5. What would have to change for 50 tok/s at 500K

Not a schedule, a representation, or a kernel: **the model**. 50 tok/s at 500K needs
<= 5.1 GB/token at 255 GB/s with ~zero latency, and the 3-pass model needs 2.67 GB of
weights plus 4.6 GB of KV before it does any arithmetic.

The only configuration already costed that reaches it: the **1-pass same-width distilled
student** - 24 visits, 1,430 MB of weights, 2,328 MB of dense KV, 2.63B token-active
params - **3.76 GB/token = 14.7 ms at 255 GB/s = 68 tok/s** [Mod]
(`weight-reduction.md` 4.1, `MASTER-HANDOFF.md:588-594`). Add the 32K head list and it is
1,224 MB + 2,328 MB = 3.55 GB = 13.9 ms. That is the only 50+ path on this card, and it
is a training project (20-100B tokens on 8-16 H100s, $1.5k-18k raw), not an inference
patch. The untrained 2-pass model is +72.8% PPL and is not a fallback.

Interim, and worth more than any tok/s lever: **prefill reuse**. The resident c30
checkpoint answers a new question in 5.7-6.4 s TTFT instead of 151.7 min + 19 s [M].
That is 1,400x on repeat questions, and it is already built.

---

## 6. Corrections this audit makes to other docs

1. `MASTER-HANDOFF.md:184,188-189` and `integration-plan.md:71`: cross-pass projection
   sharing is illegal and worth 0, not 4-5 ms.
2. `MASTER-HANDOFF.md:163` and `serve-500k.md` "Task 3": the pq88w scan is 2.02 ms per
   **token** (8 visits), not per visit. The "16.2 ms selector" is an 8x unit error;
   `read-selector.md:268` and `:217` have the correct accounting. Sparse KV is worth
   ~-18 ms, and its risk is the gather (34 GB/s measured, 255 assumed), not the scan.
3. `integration-plan.md:65-72`: the 16.25 ms "non-attention floor" omits ctrl, copies and
   SWA (8.02 ms of measured phases). Corrected composite: **28.2 ms / 35.5 tok/s**, not
   49.6 (and 34.2 ms / 29.2 tok/s if the 6.0 ms head is also outside the 16.25).
4. The task brief's "80 B/key for 256 values = 2.5 bits/value": the engine reads 160 B per
   key per visit (K and V planes of 80 B each) = **5.0 bits/value**, of which 10% is
   padding. There is no precision headroom to spend; there is 10% of layout waste to
   reclaim.

## 7. Non-claims

- No GPU job was run. Nothing here is a new measurement of the engine.
- The 38.5 ms / 26.6 ms floors are arithmetic over measured bytes and measured rates, at
  the card's peak streaming bandwidth. They are not runs and they are optimistic by
  construction (each assumes its kernel reaches 255 GB/s).
- The 500K quality of the pq88w selector is unmeasured; 4.82% is a 128K, one-layer,
  128-query result.
- No 40 or 50 tok/s claim at 500K. The measured end-to-end number remains 13.30 tok/s at
  p50 65 ms.
