# Flint and LexiEngine at ~500K: where their time goes, and the three gaps that are ours

Date 2026-11-29. Web research plus source reading. **No GPU run in this document.**
Question: two engines run this exact model at ~500K and are 3-5x faster; what are they
doing that we are not?

Every number is tagged **[M]** measured by someone (with the artifact named), **[A]**
arithmetic from a measured byte count or a published rate, or **[S]** speculative.

Sources read:

| Source | What | Pinned |
|---|---|---|
| `kaiwencui/flint` | full CUDA/PTX source, 2 commits, 2 stars, 0 issues, last push 2026-11-24 | `e407bae` (also `e5bbb8e`) |
| `benchmarks/bench_results_4090_v22.json`, `_v23.json`, `_4090_1m_v21.json`, `_v14.json` | machine-readable receipts **including Flint's own HBM counter** | same |
| `W61k3r/LexiSuite-Releases` wiki `Benchmarks` (rev 28), `LexiEngine-Inkling-2` (rev 8) | closed-source engine; wiki is the only published description | versions `45f8ce5`, `d484004`, `8f6f542` |
| `docs/decode-53.md`, `docs/engine-graph.md`, `docs/500k-feasibility.md`, `docs/qsa-port.md`, `docs/spec-decode.md` | our own measured numbers | `bd18671`, `8927eaa` |

---

## 0. The answer first

**The 3-5x is not VRAM capacity and it is not scheduling. It is the card's DRAM
bandwidth, and Flint reports it in its own stats line.**

Flint's `[flint stats]` prints `hbm=<GB/s> (<%>peak)` computed from *active bytes read per
target forward pass* — the same accounting discipline item 10 of `docs/engine-survey.md`
asked us to adopt. At 521,763 tokens, `benchmarks/bench_results_4090_v22.json` reports:

```
decode=67.1 tok/s (itl p50=14.77ms p99=15.53ms)
hbm=544.3 GB/s (54.0% peak)  active_w=3.618 GB  vram=19935/24082 MiB
```

That line decomposes exactly. 544.3 GB/s x 14.77 ms = **8.04 GB per token**. Their
`active_w` is 3.618 GB, so KV is 4.42 GB — which is 8 slots x 2 planes x 521,763 tokens x
8 heads x 66 B = 4.42 GB to three digits. At 1M the same identity holds: 499.6 GB/s x
25.04 ms = 12.51 GB, of which 3.62 GB weights + 8.89 GB KV. **Their byte counter is
internally consistent to 0.1%, so it is usable as a measurement, not a claim.**

Our 65 ms token is 8.35 GB: 5.12 GB of global KV (`docs/decode-53.md` §3), 0.77 GB of
score-buffer round trip (same section, buffer size from the run log), 2.47 GB of weights
(`docs/engine-graph.md`, M12 byte split).

So the two engines read the **same number of bytes per token**:

| | bytes/token | of which weights | of which KV | achieved | % of peak | ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Flint** @521,763 | **8.04 GB** [M] | 3.618 GB [M] | 4.42 GB [A] | 544.3 GB/s [M] | **54.0%** of 1008 | 14.77 [M] | 67.1 [M] |
| **LexiEngine** @523,264 | ~8.8 GB [A] | ~3.8 GB [A] | 5.02 GB [M] | ~348 GB/s [A] | **~36%** of 960 | 25.3 [A] | 39.5 [M] |
| **ours** @499,995 | **8.35 GB** [M/A] | 2.47 GB [M] | 5.89 GB [M] | 128 GB/s [A] | **40.0%** of 320 | 65.0 [M] | 13.3 [M] |

The gap to Flint factors exactly into three terms:

```
65.0 ms = 14.77 ms x 3.15 (bandwidth 1008/320) x 1.35 (efficiency 54.0%/40.0%) x 1.04 (bytes 8.35/8.04)
        = 14.77 x 4.40 = 65.0            closure 100%
```

Three consequences, all of which cut against the framing in the brief:

1. **"More VRAM lets them keep more experts resident" is worth at most 1.3 ms of our 65.**
   Our cold expert traffic is 11.0-16.6 MB/token at 12.7 GB/s = 0.87-1.31 ms
   (`docs/ports-flint.md` §3.2). Flint and Lexi stream *nothing*: per-token host traffic
   is a position word in and a token id out. Their zero versus our 1.3 ms is 2% of the gap.
2. **Our KV representation is already better than both.** 5.0 bpw against Flint's 4.125 and
   Lexi's 4.5, and our weights are 32% smaller than Flint's per token (2.47 vs 3.618 GB).
   We read fewer bytes than Flint. Byte count is not where we lose.
3. **We are more efficient per byte than LexiEngine** (40.0% of peak vs ~36%) and within
   26% of Flint (40.0 vs 54.0). The engines are not smarter at moving bytes. Flint's edge
   over us in efficiency is 1.35x; Lexi's is negative.

**Therefore: the honest answer to "what are they doing that we are not" is "running on a
card with 3.15x the memory bandwidth."** That term is not actionable. The 1.35x efficiency
term is actionable and is Gap 2 below. But the term that actually reaches 3x is **bytes**,
and neither of them has had to solve it — which is why neither has a sparse 500K KV path,
and why that is the one thing we can have that they do not.

---

## 1. Where their time goes

### 1.1 Flint: one published Amdahl fit, and a per-context ITL table

Flint is the only one of the two that publishes a decomposition. From the README, first
section of "Architecture":

> Fitting BF16 (15.60 ms / 14.16 GB), FP8 (8.23 ms / 7.09 GB), and W4A16 (5.07 ms /
> 4.03 GB) on RTX 4090 gives `ITL(W) ≈ 0.78 ms + W / 955 GB/s` — all three custom GEMVs
> sustain ~955 GB/s (94.7% of GDDR6X peak) above a 0.78 ms (27.8 µs/layer) fixed
> non-GEMV floor.

That is a two-parameter roofline model, fitted on three points, for the **dense**
Qwen2.5-Coder-7B engine where every weight is read. It reproduces all three points to
within 0.02 ms. It is the cleanest published phase model of either engine.

For Inkling they publish only per-context ITL p50 (`benchmarks/bench_results_4090_v22.json`,
`_4090_1m_v21.json`, README Track 2C). Reproduced as a table, with the marginal rate I
derive from consecutive points:

| context | ITL p50 [M] | tok/s [M] | ΔITL / 1K tokens [A] | marginal KV rate [A] |
|---:|---:|---:|---:|---:|
| 128 | 6.67 ms | 150.0 | — | — |
| 16,384 | 7.44 ms | 134.3 | 47 µs | 174 GB/s |
| 65,536 | 8.43 ms | 118.5 | 20 µs | 410 GB/s |
| 131,072 | 9.25 ms | 106.8 | 13 µs | 630 GB/s |
| 260,852 | 11.05 ms | 89.7 | 14 µs | 585 GB/s |
| 521,763 | 14.77 ms | 67.1 | 15 µs | 546 GB/s |
| 1,048,107 | 25.04 ms | 39.8 | 17 µs | 482 GB/s |

Marginal KV rate = 8,192 B/token/1K (8 global visits x 8 heads x 2 planes x 64 B) divided
by the ΔITL. The steady-state figure is **~480-550 GB/s of KV, 48-55% of peak**, which
matches the HBM counter independently. The 16K point is steeper because 40 windowed slots
are still being filled.

**The number that matters to us is the intercept: 6.67 ms at 128 tokens.** That is 139 µs
per visit for all 48 visits of weights, controllers, norms, short convs, router, gate and
sink. Our equivalent, from the phase table, is 39.7 ms / 48 = **827 µs per visit**. Even
after subtracting the 1.6 ms of weight streaming implied by 3.618 GB / 955 GB/s, Flint's
per-visit non-bandwidth cost is ~64 µs. We are **5-13x** worse per visit on work that
moves no bytes.

### 1.2 LexiEngine: no phase table published

The wiki documents a `LEXI_INKLING_PROFILE=1` switch — "waits after every stage and
records device time per stage (slower; not a speed figure)" — and publishes **no numbers
from it**. There is no per-kernel or per-phase table anywhere in the wiki. The only
published timing is end-to-end prompt and generation rate per depth. Stated plainly: for
question 1, LexiEngine has no answer we can use, and any phase attribution for it would be
our arithmetic, not their measurement.

### 1.3 Ours, re-cut into three buckets

`docs/decode-53.md` and `docs/engine-graph.md`:

| bucket | ms | bytes | GB/s | % of 320 |
|---|---:|---:|---:|---:|
| KV read (5.12 GB) + score round trip (0.77 GB) | 25.3 | 5.89 GB | 233 | 73% |
| weights: dense projections 9.0 + FFN 8.1 + O 1.9 + head 2.2 + SWA 2.1 | 23.3 | 2.47 GB | 106 | 33% |
| moves no bytes: copies 3.3 + ctrl 2.6 + unprofiled residual ~10 | **15.9** | ~0.1 GB | ~6 | 2% |
| total | **65.0** | 8.35 GB | 128 | 40% |

**24% of our token moves no bytes at all.** That bucket is 12x Flint's whole non-bandwidth
floor scaled to 48 visits (~1.3 ms). It is the single most anomalous number in this
document, and it is the one both competitors say they solved in the *opposite* direction
from the obvious one (§4).

---

## 2. Decode schedule

| | Flint | LexiEngine | ours |
|---|---|---|---|
| **Unit of submission** | one `cudaGraphExec` per token shape, replayed; separate graphs for MTP draft and M=8 verify (`inkling2_forward.cpp`, `ensure_mtp_graphs`) | one recorded Vulkan command buffer per token shape, **replayed**, not re-recorded (`LEXI_INKLING_REPLAY`, `LEXI_INKLING_STEP_POSITION`) | one command buffer, 48 visits, recorded once (`docs/engine-graph.md` M11) |
| **Commands per token** | ~19-20 launches/visit x 48 ≈ **900-960** (counted from `run_forward`; the code's own comments give the deltas: −80 for the fused attention GEMV, −96 for the fused 3-controller pair, −48 per fused blend, −48 for wo+sconv) | **1,340 dispatches, 55 copies, 892 barriers, dependency depth 893** [M, `LEXI_INKLING_DEPS=1`, 2026-11-21] | **2,112 dispatches** [M, `docs/MASTER-HANDOFF.md:127`], 268 copy commands after batching (`decode-53.md` §4, measured 0.0 ms change) |
| **Position handling** | device pointer `d_pos_ptr` / `d_decode_pos_` read in-kernel, so the graph is position-invariant | device word; "a token's commands are the same at every position" | recorded per token |
| **Host syncs per token** | zero ("CUDA-graphed zero-host-sync") | none on the device path; logits read back after the pass | 1 (fence + wait) |
| **Dynamic rendering** | n/a (CUDA) | not described; standard render passes | not used |
| **Indirect dispatch** | no | no | no |
| **Persistent kernels** | **measured and rejected.** `--megakernel` 1 launch for 28 layers + head + argmax: identical output, sanitizer-clean, **178.1-184.7 tok/s vs 197.4-197.9 for the graph** — 120-reg pressure costs more occupancy than graph gaps cost time | **measured and rejected.** Fusing a visit's small steps into one workgroup-per-token kernel: +0.05 ms before the batched-loads change, **−0.2 ms after**; fusing further **−1.35 ms** | not attempted |
| **Measured dispatch latency** | not published | **"dependent dispatches are only about 1 us apart here: a small step's cost is its own critical path, not the dispatch"** [M] | **assumed ~5 µs**, never measured (`MASTER-HANDOFF.md:127`: "2112 dispatches x ~5 us = ~10 ms") |

Two things follow.

**Neither engine uses any of the exotic mechanisms in the brief.** No indirect dispatch, no
`vkCmdDrawIndirect` MoE, no dynamic rendering trick, no persistent workgroups. Both tried
the fusion direction and both measured it losing. The mechanism they actually use is
duller: **one replayed graph, position on the device, and a small number of large
dispatches per visit.**

**Our 5 µs dispatch assumption is 5x Lexi's measured 1 µs, and we have never measured
ours.** If we are at 1 µs, 2,112 dispatches are 2.1 ms and the ~10 ms residual is
something else entirely. If we are at 5 µs, 10.6 ms of the token is command overhead and
Lexi's structure is worth ~8 ms. This is a one-afternoon measurement and it decides Gap 2,
so it is the first gate in §7.

---

## 3. Resident vs streamed

| | Flint | LexiEngine | ours |
|---|---|---|---|
| model on device | 15.04 GiB of a 14.51 GiB pack (16 GB mode) [M] | 17.62 GB [M] | 8.35 GB weights, 4-5 GiB expert bank resident |
| KV on device | 8.25 GiB at 1M, all of it [M] | 5.02 GB at 524,288 [M] | 2.62 GB at 500K |
| host→device **per token** | **0** | **0** ("Nothing is moved to system memory") | **11.0-16.6 MB** cold experts |
| host→device per token, ms | 0 | 0 | **0.87-1.31 ms** [A at 12.7 GB/s] |
| cold start | 0.72-2.2 s (one `cudaMalloc` + 4-thread double-buffered pinned DMA) | 13.1 s at 524,288 [M] | 152 min prefill |
| host RAM | 535 MiB RSS | not published | 16 GB box, expert bank + page file |

The expert-streaming story we have been telling ourselves is worth **2%** of the gap. What
VRAM actually buys them is not residency of experts; it is that they never have to think
about bytes. Flint can afford 4.125 bpw KV and 3.618 GB/token of weights because 8.04 GB
at 544 GB/s is 14.77 ms. We cannot.

---

## 4. Tricks: what they do, and what they measured and threw away

The rejected list is worth as much as the adopted list, because three of the items in the
brief are on it.

| Mechanism | Flint | LexiEngine | verdict for us |
|---|---|---|---|
| **Per-visit projection fusion** | one launch for **all 6-8 attention projections on all 48 visits** (`launch_inkling_fused_attn_gemv_fp8`); one for the 3 controller down-GEMVs; one for the 3-stream blend-RMSNorm; one for wo+sconv — **−272 launches/token** total | "a visit's three input norms and its key and value history updates run as one dispatch" (`LEXI_INKLING_BATCH_SMALL`), **−104 dispatches and barriers** | **adopt.** We dispatch each projection separately (`serve-500k.rs` `record_visit`) |
| **Packed 4-bit → value decode** | `lop3.b32 %0,%1,0x000F000F,0x43004300,0xEA` + one `hfma2` gives two BF16 values per instruction, **no int→float convert, no compare/select** (`unpack_2nib_bf162`) | 8-nibble table in one constant instead of compares and selects: **plain decode 60.4 → 64.5 tok/s at 4,096 (+6.8%)**, measured | **adopt.** Our head is 137 GB/s and `engine-graph.md` M12 says it is "instruction-bound on the nibble dequant, not bandwidth-bound" |
| **Compact unique-expert MoE** | `launch_inkling_moe_compact_nvfp4_w13` — "reads each unique active expert ONCE, 0 atomicAdd, 0 spills" | the (token, route) pairs naming the same expert are taken by one workgroup that reads each row once | **adopt.** Our gate/up is 118 GB/s, down 82 GB/s (`AUTONOMOUS-REPORT.md` M14) |
| **Split-K attention with a tiny merge** | 64-split decode, partials `[16,24,64,128]` f32 = **786 KB**; separate 1-warp kernel does the LSE merge, **one** inverse WHT, gate and sink | up to 128 chunks of ≥256 keys, one workgroup per (KV head, chunk), then a merge dispatch of ≤129 records | we split ~1,954 ways per head but **write the full score matrix** (48.1 MB/visit, §5) |
| **WHT-rotated 4-bit KV** | 128-pt orthonormal Hadamard, per-head BF16 scale, 66 B/head/token/plane | same rotation, 72 B/head/token/plane (q4_0 layout) | measured on our f16 dump: −20.3% relative output error at equal bytes (`docs/ports-flint.md` §1.4) |
| **KV snapshot** | 521,724-token snapshot: 4.19 GiB saved in 1.30 s, loaded in 0.73-0.75 s, TTFT 1.97-2.04 s, 3/3 NIAH | checkpoint of the 3 conv rows + 1,024-token window rows, 47 MB to system memory | TTFT only, not tok/s. We have a 2.62 GB checkpoint and 5.7 s TTFT already |
| **Fused router + top-k** | **lost 12.7 tok/s.** "Parallel 32-SM Router (empirically beats 1-block 1024-thread fused router by +12.7 tok/s)" | 2 dispatches (logits, then top-k) | **do not do it** |
| **Persistent megakernel** | **lost 19.3 tok/s** (§2) | **lost 0.2-1.35 ms** (§2) | **do not do it** |
| **Indirect / GPU-driven dispatch** | only in prefill (`inkling_moe_build_tiles_kernel` builds tile metadata on device, then a grouped GEMM) | no | not the gap |
| **Speculative verify** | M=8 verify as its own graph: **151.3 → 349.6 tok/s at 16K (2.31x)** at 20.5% draft acceptance, 256/256 bit-identical | 39.5 → **46.8 tok/s (+18%)** at 523,264, verify length 8 below 131K and **4 beyond** | see Gap 1 discussion — it substitutes for sparse KV, it does not compound with it |
| **KV shared across a verify window** | **no.** decode grid is `dim3(n_kv_heads, splits, M)` with `blockIdx.z = m`; block *m* reads its own copy of the key blocks | **built, off by default, never measured.** `LEXI_INKLING_ATTN_RUN_BLOCKS=1`: "one workgroup per head and chunk takes each block of 256 keys for every token of the run before the next block, so a block's rows come from memory once for the run" | **nobody in this comparison has this on.** See §7 Gap 1 |

---

## 5. Their attention kernel versus ours

| | Flint decode | Flint prefill | LexiEngine decode | ours |
|---|---|---|---|---|
| grid | `(8 KV heads, 64 splits, M)` x 128 threads | `(24 Q heads, ceil(M/128))` x 256 threads | one workgroup per (KV head, chunk), ≤128 chunks of ≥256 keys, + merge | `(n_keys/256, 8 KV heads)` = 15,632 wg, + reduce, + V pass, + V reduce |
| query rows per KV fetch | **3** (GQA=3, one warp per Q head) | **128** | 3 (GQA=3) → 16/32 in prefill | 3 |
| key block | 16 tokens x 2 blocks staged per iteration | 64 | 256 | 256 |
| Q/K/V precision | 4-bit codes → BF16x2 via `lop3`, **f32 accumulate** | BF16 via `mma.m16n8k16`, f32 acc | q4_0 72 B rows, WHT, **f32 acc** | q4 20 B/32 block → f32, **f32 acc** |
| K and V planes | separate (`k_cache`, `v_cache`), 64 B each | separate | separate, 72 B each | separate, 80 B each |
| score materialisation | none — online softmax in registers, 4 split partials/head | none — in-register | none — sums in registers across blocks | **full matrix written and re-read: 24 heads x 500,846 keys x 4 B = 48.1 MB per visit, 0.77 GB/token** |
| inverse WHT | once per head, in the merge kernel | once per tile, in the epilogue | once, in the merge | none |
| bank-conflict control | — | `STRIDE=136` (128+8 pad) | 59 KB smem for 32-query variant | — |
| occupancy artefact | `0` spills, `0` stack frame | 60.4 KB smem, `0` spills, 8 warps | not published | not published |

Two observations.

**Both use f32 accumulation.** Neither uses fp16 or fp8 accumulation in attention. There is
no precision trick to copy here; the brief's hypothesis is wrong on both engines.

**Our score round-trip is unique to us and costs 3.3 ms.** 0.77 GB of the 8.35 GB token is
a buffer that neither competitor has. Flint writes 786 KB of partials; Lexi writes ≤129
records. We write and re-read the whole 24 x 500,846 score plane once per global visit.
`decode-53.md` §3 counts it honestly ("with the score round-trip the engine is at 232.7 of
255 = 91%") and then treats it as immovable. It is movable: it exists because our decode is
two passes, not because the algorithm needs it.

---

## 6. Evidence quality

**Flint.** Two commits, two stars, zero issues, one author, first push 2026-11-24 (five days
before this document) — there is no development history, no PR discussion and no issue
tracker to mine. The README is the author's own claim. Two things make the numbers usable
anyway: (a) the receipts are machine-readable JSON in the repo and include the engine's own
HBM counter, which reconciles with an independent byte calculation to 0.1% at both 512K and
1M; (b) the source is present and the claims are checkable against it — every fusion delta
in the README appears as a comment at the call site, and the megakernel/fused-router
regressions are recorded as measurements rather than omitted. Weaknesses: **one run per
cell, no repeats, no variance, and the 4090 rows are from a rented Vast.ai instance
(`Vast.ai 62247673`, `62267384`)**, so clock and thermal state are uncontrolled. Treat
±5% as the noise floor, and treat the 67.1 vs 71.9 tok/s spread at 512K as that noise
rather than as two configurations.

**LexiEngine.** Closed source; the wiki is the only description and the licence is
proprietary. Every Inkling row is **one run**, and the wiki says so twice ("each value is
one run", "both are single runs on a box that drifts about 3% between runs"). The strength
is candour: it reports where llama.cpp beats it (4 of 19 comparisons), a known
out-of-memory fault, and the exact memory plan. It also states that the run-length-8
attention kernel — the one mechanism in this document that would matter most to us — **is
off by default and unmeasured on the 7900 XTX**.

**Ours.** The 65 ms token is a p50 over a recorded 499,995-key run with a three-question
protocol that reproduced to 13.00-13.23 (`decode-53.md`, baseline table). The 2.47 GB
weight figure comes from a build measured at 37.4 tok/s (`AUTONOMOUS-REPORT.md` M14), not
from the 65 ms build; the byte split is model-derived and should be stable, but it has not
been re-measured on the shipping graph. The 10 ms residual is **unprofiled, not measured**.

---

## 7. The three gaps

Ranked by measured milliseconds available, not by how interesting they are. The ceiling
matters: at today's 8.35 GB and 100% of 320 GB/s the token is 26.1 ms = **38 tok/s**. No
amount of kernel work gets past 38 tok/s. 3x requires fewer bytes.

### Gap 1 — the KV read is 5.12 GB and 70% of the token; a measured selector cuts it 3.5x

**Size: 25.3 ms → 6.2 ms. Largest single term in the token.**

`docs/qsa-port.md` §3.3 already contains the measurement:

| | selector scan | KV read | attention total | vs dense |
|---|---:|---:|---:|---:|
| Inkling today, dense | — | 4.61 GB | **4.61 GB / 25.3 ms** | 1.0x |
| Inkling + pq88w 10% per head, token-granular, **measured quality 4.82% output error, 23.05% union** | 0.256 GB | 1.06 GB | **1.32 GB / 6.2 ms** | 3.5x |
| Inkling + block-granular at equal 5.37% error | 0.064 GB | ~2.1 GB | ~2.2 GB / ~8.7 ms | 2.1x |

Token-granular wins on both quality and time; block granularity is untrained on this model
and needs 2x the bytes for the same error. The selector scan is 0.256 GB, 5% of what it
saves.

The mechanism is not novel — Strata and ktransformers both do it — but **neither Flint nor
LexiEngine does, and neither needs to**, because 5 GB of dense KV at 544 GB/s is 8 ms for
them. That is the asymmetry to exploit: our bandwidth forces a representation change that
makes us faster per byte than either.

**Concrete change.** Ship the pq88w selector as a new `kv-blk4`-adjacent arm: one set per KV
head, token-granular 10%, exact renormalised softmax over the selected 23% union, selector
scan fused into the existing attention dispatch's first pass. Keep the fallback: if the
scan is more than 15% of the attention time it is being done wrong (measured 2.02 ms/token
at 500K for the full pq88w scan, `docs/read-selector.md`).

**Gate.** (a) NIAH 3/3 at 499,995 and 32K PPL within +1% of dense — **4.82% one-layer output
error currently fails the +1% bar, so this gate is the whole risk**; (b) in-graph attention
phase ≤ 9 ms (from 25.3); (c) selector scan ≤ 2.5 ms measured in-graph. If (a) fails, the
fallback is the verify-sharing variant below, which has no quality risk but a 1.4x ceiling.

**Fallback if the quality gate fails: read the KV once for several queries.** Flint's decode
grid gives every verify row its own copy of the key blocks (`blockIdx.z = m`), and Lexi's
run-block kernel that shares them across a run is off and unmeasured. Rewriting
`attn_fast3`/`attn_scores`/`attn_vsum` block-major — one workgroup per (KV head, chunk),
key block staged once in LDS, the run's query rows looped *inside* the block loop, one
online-softmax state per query in registers, one split partial per (query, head, chunk) —
divides the 5.12 GB by the run length. With K=2 and our measured suffix-draft ceiling of
1.466 accepted per pass (`docs/spec-decode.md` §1.4) the pass costs 5.12 GB KV once +
2.02 GB experts (20 distinct vs 8) + 1.55 GB dense/head = 8.69 GB for 1.466 tokens =
**5.93 GB/accepted token, 1.41x**. It does *not* compound with Gap 1: after the selector
the KV term is 1.32 GB and amortising it saves 0.8 ms while the expert multiplicity costs
1.1 GB. **Verify and sparse KV are substitutes, not multipliers.** Note also that our
measured 4K spec result (−20.7%, 30.54 vs 38.53 tok/s) does not transfer: at 4K there is no
KV to amortise and only the multiplicity cost remains, which is exactly what that
measurement saw.

### Gap 2 — the non-attention 39.7 ms, of which 15.9 ms moves no bytes

**Size: 39.7 ms → 28 ms if we reach Flint's 54% of peak (1.35x on the token).**

Three separate deficits, all with a competitor measurement attached:

1. **The MoE is at 26-37% of peak.** Gate/up 104 µs/visit at **118 GB/s**, down 145 µs at
   **82 GB/s** (`AUTONOMOUS-REPORT.md` M14). At 2.5 bpw the expert bytes are already at the
   floor (920 MB/token, 0.95 GB predicted), so this is pure kernel efficiency. Flint's
   fix is `moe_compact_nvfp4_w13`: build the compact unique-expert list on device, one
   dispatch reads each distinct expert's `w13` once for all its routed slots, zero atomics,
   zero spills. Lexi's is the same idea at workgroup granularity.
2. **The 4-bit decode is instruction-bound, not bandwidth-bound.** Lexi measured **+6.8%
   whole-engine decode** from replacing compare/select nibble decode with an 8-entry table
   in one constant, at 4,096 tokens where attention is free. Flint gets two BF16 values per
   instruction from `lop3.b32` + `hfma2` with a magic BF16 bias. Our head runs at 137 GB/s
   and the audit already concluded "instruction-bound on the nibble dequant". On gfx1030
   the portable form is a byte-pair LUT (256 entries x 2 values, 1 KB, L1-resident) indexed
   by the packed byte, with the block scale folded into the entry at load time — no
   compare, no select, no int→float.
3. **The 15.9 ms that moves nothing.** 2,112 dispatches at an *assumed* 5 µs is 10.6 ms;
   Lexi measures **1 µs** for dependent dispatches on RADV and concludes "a small step's
   cost is its own critical path, not the dispatch", then *lost* time when it fused small
   steps into one workgroup per token. So the fix is not fusion, it is (i) fewer barriers,
   (ii) genuinely independent commands issued side by side, (iii) one replayable recorded
   buffer with the position on the device. Lexi's whole 1,340-dispatch token spends 1.3 ms
   on dispatch.

**Concrete change.** (a) Measure dependent-dispatch latency on our driver with a
two-dispatch ping-pong at 1, 4, 16, 64, 256 dispatches, and A/B the token with a
no-barrier recording (Lexi ships exactly this as `LEXI_VK_FLOOR_NO_BARRIERS=1`, "results
wrong by design"). This is a two-hour job and it decides whether 10 ms is real. (b) Fuse the
four attention projections and the three controller GEMVs into one dispatch each, as Flint
does. (c) Replace per-value nibble arithmetic with the byte-pair LUT in the MoE and head
kernels.

**Gate.** Dispatch latency measured and published (kills or confirms the 10 ms). Then: MoE
in-graph phase ≤ 6 ms (from 12.6), head ≤ 2.0 ms in-graph (already 2.19), whole decode
≥ 18 tok/s before any byte change. Bit-identical logits on all of them; Lexi and Flint both
report identical output for their fusion work and so should we.

### Gap 3 — 0.77 GB of score round-trip and 8 B of every 80 B of KV padding

**Size: 25.3 ms → 20.9 ms. Bit-exact, no quality gate, land it first.**

The score buffer (§5) is 0.77 GB/token and exists only because our decode is two passes.
Flint's 786 KB and Lexi's ≤129 records are the target shape: keep the online-softmax state
in registers through a two-stage split-K and write only `(m, head, split, 128 dims)`
partials. Separately, `decode-53.md` §2 already audited 8 B of every 80 B as unused padding
and priced it at −2.5 ms; it needs a layout migration (`[head][key][16 data u32]` +
`[head][key][2 scale u32]`, 72 B, both 4-byte aligned) touching eleven call sites plus the
on-disk checkpoint.

**Concrete change.** Rewrite the global decode as `scores -> partials -> merge` with 64
splits (matching Flint's `d_split_o_` shape, 786 KB) instead of `scores -> full matrix ->
V-sum -> reduce`; then migrate the KV record to 72 B.

**Gate.** Bit-identical attention output against the current kernel on the 16K chain
(tolerance 0, as `decode-53.md` used for the head rewrites); in-graph attention phase
−3.3 ms for the score change and −2.5 ms for the layout; 1,000-token hash equality on the
500K checkpoint before the layout lands, because it invalidates `srv30`.

### Not a gap — do not spend time here

| candidate | why not |
|---|---|
| **VRAM capacity / more experts resident** | our cold expert traffic is 0.87-1.31 ms of 65. Flint and Lexi stream 0. Maximum recoverable: 2%. |
| **Launch count as such** | 2,112 vs 1,340 is 1.6x, not 5x, and Lexi's own 1,340 cost 1.3 ms. Measure the latency first; the count is not the problem. |
| **Persistent kernels / megakernels** | both measured it and both lost (Flint −19.3 tok/s, Lexi −0.2 to −1.35 ms). |
| **Fused router + top-k** | Flint measured **−12.7 tok/s**; their parallel 32-SM router is the fast form, which is what we already do. |
| **fp16 / fp8 attention accumulation** | neither engine does it. Both accumulate f32. |
| **Indirect dispatch / `vkCmdDrawIndirect` MoE** | neither uses it in decode. Flint's only GPU-driven dispatch is prefill tile metadata. |
| **KV snapshots** | buys TTFT (1.97 s vs our 152 min) and nothing at decode. Real, but a different document. |

---

## 8. What the ladder pays

Arithmetic from measured rates, applied in order. `rate` is the achieved fraction of
320 GB/s; `bytes` is per token unless stated.

| step | bytes | rate | ms | tok/s | gain | basis |
|---|---:|---:|---:|---:|---:|---|
| today | 8.35 GB | 40% (128 GB/s) | 65.0 | 13.3 | — | [M] |
| **+ Gap 3** (drop scores, 72 B KV) | 7.07 GB | 40% | 55.2 | 18.1 | 1.36x | [A] |
| **+ Gap 2** (54% of peak, Flint's efficiency) | 7.07 GB | 54% (173 GB/s) | 40.9 | 24.5 | 1.84x | [A] |
| **+ Gap 1** (pq88w 10%/head, attention 25.3 → 6.2) | 3.28 GB | 54% | 19.0 | 52.7 | 3.96x | [A], quality-gated |
| **Gap 1 fallback instead** (verify K=2, 1.466 accepted) | 5.93 GB/accepted | 54% | 34.3/pass → 23.4 | 42.7 | 3.2x | [A], no quality risk |

Two calibrations on those projections.

- **The ceiling of the current representation is 38 tok/s** (8.35 GB at 100% of 320 GB/s,
  26.1 ms). The Gap 1 row exceeds it only because Gap 1 changes the byte count. Nothing
  else in this document can.
- **Gap 1's 52.7 tok/s would be 6.0x LexiEngine's efficiency per byte** (5.6 GB/s of
  effective bandwidth per GB of token against their 0.94). That is the point: on a
  320 GB/s card the only way to be fast is to need fewer bytes, and we have already
  measured the representation that does it at 4.82% error. The gap to 3x is not a
  scheduling gap. It is a quality gate.

---

## 9. Sources

- Flint README, `src/inkling2_forward.cpp`, `src/inkling2_engine.hpp`,
  `src/kernels/inkling2_wht.cu` — `https://github.com/kaiwencui/flint` @ `e407bae`
  (2026-11-24), first commit `e5bbb8e`.
- Flint receipts with the HBM counter: `benchmarks/bench_results_4090_v22.json`,
  `bench_results_4090_v23.json`, `bench_results_4090_1m_v21.json`,
  `bench_results_4090_v14.json`.
- LexiEngine benchmarks: `https://github.com/W61k3r/LexiSuite-Releases/wiki/Benchmarks`
  (rev 28, 2026-11-29), versions `45f8ce5` and `d484004`.
- LexiEngine Inkling runtime, memory plan, command structure, switches:
  `https://github.com/W61k3r/LexiSuite-Releases/wiki/LexiEngine-Inkling-2` (rev 8).
- Our numbers: `docs/decode-53.md` (65 ms phase audit), `docs/engine-graph.md`
  (§M11-M14, the 2.47 GB byte split and the 4K profile), `docs/500k-feasibility.md`
  (320 GB/s peak), `docs/qsa-port.md` §3.2-3.3 (the selector table), `docs/spec-decode.md`
  §1.4 (the suffix-draft acceptance ceiling), `docs/ports-flint.md` (expert traffic,
  WHT measurement). Commits `bd18671`, `8927eaa`.
