# terms-5: the six remaining terms, the mechanism for each, and what the 338.9 actually contains

Date: 2026-12-04. Research only: **no GPU used**. Every number is a raw artifact in the
repo [M], a published measurement on named hardware [L], or arithmetic on those two [A]/[P].
Cell: 500K, m=4 verify pass, srv30, RX 6700 (gfx1031, 36 CU, 320 GB/s peak, 80 MB Infinity
Cache, 64 KB LDS/CU, wave32, no matrix cores, SFU 1/4 rate). Pass p50 **338.9 ms**,
12.8 GB/pass, 2,504 dispatches + 966 copies + 5 fills = 3,475 commands.

Inputs read: `docs/terms-4.md` (§6 in full), `docs/spec-kernel/report.md` 11.12-11.19 in the
`persist` worktree, `docs/breach-500k.md`, `docs/plan-50.md` (last 6 entries), the raw op
traces `results/raw/persist/trace-500k-{def,row,swalegacy,tp4w}.csv` (persist worktree),
`results/raw/persist/dispatch-trace-op.csv`, the shaders `attn_scores4.comp`,
`attn_vsum4.comp`, `attn_window.comp`, `spec_gu_r4.comp`, `spec_union_{pick,gather}.comp`,
`iq4xs_head_rows4.comp`, `f32_gemv_rows4.comp`, and `serve-500k.rs` 3440-3560, 3760-3890,
4050-4310, 4680-4870.

Tag legend: **[M]** measured here, **[L]** external with source and hardware, **[A]**
arithmetic on measured inputs, **[P]** projection from a measured rate, **[?]** unverified.

---

## 0. The ledger first: the term table over-sums the pass, and there is no unattributed 51 ms

This has to come before the mechanisms, because it changes what the mechanisms are worth.

`terms-4` §6 split the 338.9 into "scores 45.4, experts 43.8, o 15.2, head 7.5, router 9.4,
pre 39.8, ~51 copies/barriers" **on top of** the five terms. Those numbers came from the
`--spec-trace op` per-site column. That column is not GPU time:

`gpu.rs:716-737` (`trace_close`) ends the command buffer, `queue_submit`s it **alone** and
`queue_wait_idle`s **per segment**. The per-site `us` is therefore a host round trip, and a
segment with no work still costs its submit. The trace's own total proves it [M]:

| arm | segments | sum of `us` | pass p50 | ratio |
|---|---:|---:|---:|---:|
| default | 3,475 | **713.3 ms** | **338.9 ms** | 2.10x |
| row split (`SCORES_R=1 VSUM=r1`) | 3,475 | 744.6 ms | 342.9 ms | 2.17x |
| `SWA_LEGACY=1` | 3,475 | 692.2 ms | 342.0 ms | 2.02x |
| `TP4W=1` | 3,715 | 936.5 ms | (not measured) | — |

The floor of the distribution is the tell: the smallest dispatches (`ctrl_msg`, `norm`,
`conv`, `append`, `headrot`) all read **65-71 µs per segment** with 1-3 workgroups each
[M, same CSV]. That is submission latency, not kernel time. Everything derived from a
many-segment site is an upper bound.

Two independent checks agree:

- **Copies are not a term.** 966 copies move **2.10 MB** per pass [M, `docs/copy-path.md`];
  the trace bills `hist_snap` at 38.9 ms for 552 copies (70.5 µs each) and `hist_cap` at
  21.6 ms for 272 — both at the pure-submit floor, i.e. ~0 GPU work. `copy-path.md` puts the
  real copy cost at **0.16-0.5 ms**.
- **The named terms over-sum the pass.** Adding only the terms that have an independent A/B
  measurement: 110.3 (SWA, TP4W isolation) + 81.9 (vsum, exp2 A/B) + 45.4 (scores, R4P A/B)
  + 42.7 (qkv, R4P A/B) + 43.8 (experts, 11.14) + 15.2 (o) + 7.4 (head) = **346.7 ms**, more
  than the whole 338.9 pass, before control/router/copies are counted at all.

**Consequence.** `terms-4` §6's "~51 ms of copies/barriers" and "pre 39.8" are an instrument
artifact. The pass is **nine kernels plus three small ones**, and every millisecond of it is
already in a named kernel. The remaining 115 ms must come out of `scores`, `gu/dn`,
`exp_gather`, `o_proj`, `head`, `ffnctrl`, `route/pick` — there is no pool of overhead to
skim. That is bad news for the 43-48 cell (§7) and good news for the plan: every one of
those has a named kernel change and none of them is a scheduling mystery.

Corrected table, using the same trace with the per-segment floor removed and one *new* term
that `terms-4` never listed (`ffnctrl`, 4 small GEMVs per visit, 192 dispatches):

| # | term | [M] now | independently corroborated by | change | after |
|---:|---|---:|---|---|---:|
| 1 | `attn_swa` | **110.3** | TP4W isolation, 40 x 2.76 ms | split-K N=4 + global-max combine | 35 |
| 2 | `attn_vsum` | **81.9** | exp2 A/B, 96.1 -> 81.9 | 128-key f16 double-buffer + register hoist | 55 |
| 3 | `qkv` | **61.6** (42.7-68.7 across windows) | R4P A/B | 7-row pack for q4k/q5k + uvec4 | 15 |
| 4 | `attn_scores` | **45.4** | R4P A/B, 39.5 -> 45.4 | fused one-pass + 128-key tile + 4 keys/lane | 16 |
| 5 | `exp_gu` + `exp_dn` | **43.8** | 11.14 | register hoist, query loop inside the block | 19 |
| 6 | `exp_gather` | **16.7** | this trace, 2.1x PCIe inference | fused into gu/dn, no dispatch | 2 |
| 7 | `ffnctrl` | **20.7** | this trace (new term) | one dispatch for 4 matrices + F16 | 8 |
| 8 | `o_proj` | **15.2** | this trace | 5 rows/WG at 12 blocks + uvec4 | 5.5 |
| 9 | `head` | **7.4** | this trace | f16 pack + `v_dot2_f32_f16` + epilogue fold | 4.2 |
| 10 | `route` + `pick` + `router` | **5.3** | this trace | fold route into pick | 2 |
| 11 | copies + barriers + `dyn` | **~10** | `copy-path.md` + 3.7 us/barrier | persistent indirect dispatch | 4 |
| | **sum** | **399** | vs a 338.9 pass | | **147** (see §7) |

The sum of the "now" column is 18% above the pass. That is the calibration error of reading
one trace as an additive table; it is why §7 quotes a **range** for the landing point and
not a number.

---

## 1. scores 45.4 ms / 4.10 GB (104 GB/s): the 12 dots are already packed; the q re-read is the term

### 1.1 What the 4.10 GB is, exactly

`attn_scores4.comp` writes `s[(t*n_heads + kv*3 + r3) * max_keys + key]`, i.e. a
**4-row x 24-head x 500K f32 score plane**, and `attn_vsum4.comp` reads it back. Per visit
[A, exact]:

```
K read      8 kv x 499,995 keys x 80 B          = 320.0 MB
S write     4 rows x 24 heads x 500,000 x 4 B   = 192.0 MB
                                     per visit  = 512.0 MB
                              x 8 global visits = 4.096 GB
```

That is the measured 4.10 GB to the megabyte. The same arithmetic on the V stream gives
`attn_vsum` = 192 + 320 = 512 MB/visit = 4.10 GB (measured 4.19 with the partials). **The
score plane is 1.54 GB of the scores term and 1.54 GB of the vsum term: 3.07 GB, 24% of the
whole pass, is written and immediately re-read.**

### 1.2 The dot work is not the floor — the LDS broadcast is

Per key the kernel decodes K once (20 words) and runs **12 dots** (4 rows x 3 query heads)
of 128 terms, 2 MACs per `j`, as 1,536 FMA. But it reads the q vector from `shared float
qs[QN*3*128]` **24 times per j-iteration** (`attn_scores4.comp:84-86`), i.e. **1,536 LDS
broadcast reads per key** — one per FMA. Per visit that is 6.14 G LDS + 6.14 G FMA [A].
RDNA2 issues 1 instruction/cycle/SIMD: 36 CU x 4 SIMD x 2.2 GHz = **316.8 G issue slots/s**,
so each stream alone is 19.4 ms and the measured 45.4 ms is **2.3x their ideal co-issue**.
The kernel is issue-bound on the shared-memory read of q, not on DRAM (512 MB at 320 GB/s =
1.6 ms) and not on FLOPs.

This answers the question directly: **FlashAttention and vLLM do not "pack 12 dots per key"
— that is what we already do. They pack *keys* and give each lane a (query, head) row.**
`flash-attention-rdna2` (gfx1030, RX 6800 XT, HIP) reports paged-KV **decode at 505-528 GB/s
= 99% of HBM** on the same architecture family, and its three structural notes transfer
exactly [L]:

1. the tile lives in **LDS**, and a register double-buffer of the KV tile costs **3x** on
   RDNA2 (32 more VGPRs exhaust the file) — LDS barriers are the cheaper pipeline;
2. **LDS bank conflicts were 58% of the achievable gain**, found by computing the bank index
   per access, not by reading the code;
3. the largest single win was outside the kernel: removing the per-call q/k/v **copies** was
   +35% on some shapes and -43% peak VRAM.

And the closest thing to a measured kernel at our shape is a **gfx1031 datapoint on our exact
card** [L, llama.cpp discussion #23310, Sep 2026]: Qwen3.8-27B speculative verification,
Dk=Dv=256, Q=3, GQA=6, wave32. The useful change was **K tile 256 -> 128 with 128 threads**:
tile kernel 8.61 -> **7.58 ms (-11.96%)**, whole FA 16.21 -> 15.20 (-6.23%); a K64 tile is
19% *worse* than K128; and doubling the thread count, halving VGPRs and removing spills were
all neutral (-1.06%, -0.04%, -0.74%). **On this card the tile granularity decides, occupancy
does not.** Our kernel is 256 keys x 256 threads.

### 1.3 The change

Two arms, in order of certainty:

**(a) Dispatch the fused rows4 kernel that is already in the tree.** `Attn4` holds
`attn_fast_rows4` + `attn_fast_combine_rows4` (split-K over 2,048-key chunks, partials,
global-max combine) and `Attn4::dispatch` comments: *"The fused split-K rows4
(p_layer/p_comb) is kept for A/B but is not dispatched here"* [M, `serve-500k.rs:3873-3879`].
The m=1 fused path measured **2.54 vs 3.12 ms/visit (-18.6%)** and cos 1.000000000
[M, plan-50]. For m=4 it removes 3.07 GB and the `attn_stats` + `attn_red` dispatches.
Arithmetic order: online softmax inside each 2,048-key chunk, then the combine — the **1e-7
class**, legal since 11.17.

**(b) `attn_scores4k.comp` — the untried kernel: 128-key tile, 128 threads, 4 keys per lane.**
The 4-key tile is the mechanism that kills the LDS term: one q read feeds 4 keys' FMAs, so
the broadcast count per key drops 1,536 -> 384 with 4x the accumulators (48 VGPR for scores,
4 x 20 words for the decode). Reduction becomes 12 warp-shuffle trees (5 shuffles, no
barrier) plus 4 partials in LDS, replacing 12 x 8 tree steps and **16 barriers per
workgroup**; at 15,632 workgroups that is 250k workgroup-barriers per visit removed.

Expected: scores 45.4 -> **25** with (a) at the same 104 GB/s (2.56 GB / 104), -> **16-18**
with (b). If (b) also lifts the rate to the 141.7 GB/s session plateau, 2.56/141.7 = 18 ms
is the byte floor and 16 needs 160 GB/s — so 16-18 is the honest band, not 12.

### 1.4 Gate

Pass: `attn_scores <= 22 ms` and `attn_vsum <= 60 ms` with `INKLING_SPEC_FUSED=1`, 16K QA
`>= 9/10`, layer-5 `INKLING_SPEC_ATTN_AB=5` `<= 1e-6`. Kill: `>= 32 ms` or A/B `> 1e-5`.
Exactness: fused path is 1e-7 (per-chunk online softmax); (b)'s 4-key tile keeps each row's
ascending 128-term order inside the tile, so it is bit-identical to the fused path.

```
.\rust-engine\target-serve\release\serve-500k.exe models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions fixtures\serve-500k-questions.tsv --plan fixtures\serve-500k-expert-plan.txt `
  --decode 128 --spec-run 6 --spec-trace op
# read attn_scores / attn_vsum; then $env:INKLING_SPEC_ATTN_AB='5' for the 1e-6 gate
```

---

## 2. experts 43.8 ms gu+dn for 2.07 GB (47 GB/s) + 16.7 ms of gather: two terms, not one

### 2.1 What the 43.8 is

`spec_gu_r4.comp` is already **expert-major and lane-dense**: `pair = tid / n_blocks`,
`b = tid % n_blocks`, 512 threads at 9 blocks = 56 row pairs = **112 rows per workgroup**,
i.e. 99% of lanes live [M, shader]. The lane bug that cost qkv 40 ms does not exist here.
The comment at lines 13-16 names the actual term:

> "The weight words **are re-read from global inside each query iteration**; they are the
> same addresses and hit L1/L2, so the DRAM fetch is once per distinct expert. Hoisting all
> 17/19/21 words per block into registers (the `ffn_r4` shape) is the next step."

Per distinct expert the tile is 112 rows x 9 blocks x 21 words x 4 B = **84 KB**, re-read
once per routing query (`cnt` = 1..4, the pair table's `dist_cnt[d]`). With 32 distinct
experts x 21 row-blocks = 672 workgroups on 36 CUs (18.7 waves) the tile is *not* L1-resident
across the query loop, which is why the measured rate is 47 GB/s and not the 141.7 plateau.
11.14's bound of **18 ms** is this re-read divided out. Confirmed independently by
`docs/ffn-r4.md`'s `ffn_r4s` x-staged form, which is the same body with the weights hoisted.

### 2.2 What the 16.7 ms of gather is

`spec_union_gather.comp` copies the **missed** distinct experts from the host-visible packed
store (`lb.store`, system RAM since the 00:10 memory-type fix) into the GPU slot bank, one
512-thread grid over 64 `y` rows (32 gu + 32 dn). 22.58 ms in the trace, ~**16.7 ms** after
the per-segment floor, over 48 visits = **350 us per visit**. A miss is one expert =
gu + dn = ~1.6 MB; 350 us for ~2 MB is **6 GB/s**, i.e. 46% of PCIe 3.0 x16's 13.1 GB/s and
exactly what a 1.6 MB scatter-gather copy achieves on this box [A; the rate is the
corroboration]. So the gather is **PCIe latency on ~2 experts per visit**, and because
`record_experts_union` puts a `gpu.barrier` between gather and gu, **100% of it is exposed**
on the critical path. It is a separate term that `terms-4` folded into "experts".

### 2.3 The mechanism, from the one 2026 paper that names our exact defect

**MonoMoE** (arXiv:2609.04244, Aug 2026) is a weight-major persistent megakernel for
block-quantised MoE decode, measured on **H200**: **1.54x** over vLLM Triton Grouped GEMM,
**2.20-3.84x** over a FlashMoE-FP8 adaptation, **-18.7% end-to-end time per output token**,
task accuracy preserved [L]. Its diagnosis of the token-major organisation is a checklist of
our visit:

> "constructs expert-local token tiles ... incurs **tile padding and preprocessing**, launches
> **short-lived grids that underutilize memory bandwidth**, and exposes **quantization,
> activation, and reduction as separate stages**."

We run **six** stages per visit — `pick`, `gather`, `gu`, `situ`, `dn`, `wsum` — with five
barriers, and `gather` materialises expert-local tiles that `gu`/`dn` then read again. The
mechanism we have not ported is "no materialisation": the CTA that owns an expert-weight
tile takes the token tile from wherever it lives and computes, with no intermediate buffer.

### 2.4 The change

`spec_gu_r4h.comp` / `spec_dn_r4h.comp` (one body, two types):

1. **Hoist the 21 words per block** into registers inside `group2`, and put the query loop
   *inside* the block loop: one `xs[576]` stage, `cnt` accumulator sets, one tile read.
   This is the `ffn_r4s` form applied to the union; `x_stride` is already 0 and the four
   rows are already at `r*576`, so the host change is nil.
2. **Delete `spec_union_gather` and its barrier.** The pick already writes `miss[1+k]` (id)
   and `off_gu[id]`; let the workgroup of expert `d` read `off_gu[id]` directly and stream
   its tile from the host map. 21 of 672 workgroups stall on PCIe while 651 compute, so the
   350 us is hidden instead of serialised. The 1.6 MB never lands in VRAM scratch.

Expected: gu+dn 43.8 -> **19** (11.14's bound, unchanged arithmetic per row); gather 16.7 ->
**2**; **expert path 60.5 -> 21**, and 5 barriers/visit -> 4.

Gate: exactness is already instrumented — `--expert-union-diff` byte-compares the union
schedule against the per-row schedule at every unioned visit. Pass: `bits_diff 0` on all 48
visits, experts `<= 25 ms` total, 16K QA `>= 9/10`. Kill: `>= 35 ms` or any diff.

```
.\rust-engine\target-serve\release\serve-500k.exe models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions fixtures\serve-500k-questions.tsv --plan fixtures\serve-500k-expert-plan.txt `
  --decode 128 --spec-run 6 --expert-union-diff --spec-trace op
```

---

## 3. o_proj 15.2 + head 7.4 + ffnctrl 20.7: three GEMVs, three different floors

### 3.1 `o_proj` 15.2 ms — the 19%-lane map, same as qkv

Q5_K, k=3072 -> n_blocks = 12, `q5k_gemv_rows4.comp` runs `for (b = tid; b < 12; b += 64)`,
so **12 of 64 lanes** decode and the grid is one workgroup per output row. 0.233 GB/pass at
**15.3 GB/s** [A]. This is exactly the case `terms-4` §1.3 fixed for q6_K with the 7-row pack,
and the same operator measured **120.93 -> 43.89 us, 2.76x** on Q5_K o in `m1-audit.md` [M].

Change: `q5k_gemv_rows4p.comp` — `64/n_blocks = 5` rows per workgroup, one block per lane,
`uvec4` over the 176 B block (11 vectors). Expected **15.2 -> 5.5** (2.76x). Bit-exact
(same block order, same 64-slot tree per row).

### 3.2 `head` 7.4 ms — it is at 84% of the scalar-FMA issue ceiling; only a packed dot moves it

`iq4xs_head_rows4.comp` is *already* the right shape: one warp per weight row, 8 rows per
256-thread workgroup, four x rows staged in shared, lane strides over the row's 306 words —
fully coalesced, and the 246 MB is **read once for four rows** [M, shader]. So the second
half of the question is answered: there is no more byte sharing at m=4.

The arithmetic says it is done: 246 MB / 4 B = 61.5 M words; each word holds 8 nibbles and
feeds 8 values x 4 rows = **32 FMA**, with the `iq4()` LUT shared across rows. Measured
7.4 ms for 1.97 G FMA = **266 G FMA/s = 84% of the 316.8 G issue ceiling** [A]. There is no
lane map, no caching and no occupancy left in it: **the head is one scalar FMA per
(value, row) and that is the instruction it needs.**

So the only lever is more MACs per instruction. `V_DOT2_F32_F16` (packed 2-way f16 dot with
f32 accumulate) is native on gfx10 and `flash-attention-rdna2` measured the card's raw
`v_dot2` issue rate at **36 TFLOP/s** versus the spec sheet's 41.5 that it cannot sustain
[L]. That is **1.8x the fp32 FMA rate**, and it is the number the head is missing.

Change: `iq4xs_head_pk.comp` — repack the head to f16 pairs at load (492 MB, 2x bytes, but
the head is 33 GB/s today so 492 MB / 141.7 = **3.5 ms** of bytes, below the 4.1 ms
instruction bound), then `acc = v_dot2_f32_f16(acc, w2, x2)`: two value-rows per instruction.
Expected **7.4 -> 4.2**. Precision: nibble x f16 scale is exact to f16; the dot re-associates
2-at-a-time, 1e-7 class, gate 1e-6.

This is also the only change in this document that helps the **draft**: the Q4 propose is
9.14 ms and **6.95 ms of it (42%) is the shared 246 MB target head** [M, autonomous-log
"Q4 draft 9.14 ms"]. The same repack takes the propose to **~6.4 ms**.

**Folding the head into the last layer's O projection: not possible, and not needed.**
`o_proj` is 3072->2304 and the head is 2304->200,058; there is no matrix product that
composes them because the RMS norm between them is element-wise non-linear. What *is* legal:
(a) fold `1/rms` into the head's epilogue (the norm is a diagonal scale, so compute the head
on the unnormalised `do_` and multiply the four accumulators once), and (b) fold
`softcap`, `argmax` and the index copy into the head dispatch, so
`head_norm + head_head + head_soft + head_arg` become **one dispatch** and the 0.8 MB logits
write + read disappear. Worth ~1.2 ms and 3 dispatches; it is the only "single GEMM" the
chain admits.

### 3.3 `ffnctrl` 20.7 ms — a term nobody has listed, and it is dispatch-shaped, not byte-shaped

192 dispatches at 4 per visit = `record_ctrl_v4(j=3)`: `down_cur`, `down_msg`, `gain`,
`forget`, each a `f32_gemv_rows4` with `n_cols = 2304` [M, code]. The m=1 census puts the
control at **0.11 GB/token** [M, report §3.5], so each of these is ~1.1 MB and the pass reads
~0.22 GB at 4 rows — **10.6 GB/s**, 13x off the plateau, for 20.7 ms.

`f32_gemv_rows4` is not lane-starved (64 threads, coalesced `vec4`, `n4 = 576` iterations);
what it is starved of is **work**. 1.1 MB is 3.4 us at 320 GB/s; the dispatch takes ~108 us.
The term is the per-dispatch tail of 192 tiny launches, and the fix is fewer launches, not a
better map.

Change: `f32_gemm4_ctl.comp` — one dispatch computing all four matrices (they share the same
x rows; bind them as a 4-wide `y` stride or as a `mat4` index in the push constant), plus
the F16 control tensor that is already committed (0.170 GB, **+0.05% PPL**, `docs/ptq-2026`)
for the byte half. Expected **20.7 -> 8** (48 dispatches instead of 192, half the bytes).

Gate: logits-hash identical on the F32 arm (bit-exact, same order per matrix); F16 arm
16K QA >= 9/10 and PPL <= +0.1%.

---

## 4. copies and barriers: ~10 ms, not 51; and only one of the four Vulkan features touches GPU time

### 4.1 What the pass actually pays

| item | count | measured unit | ms/pass |
|---|---:|---|---:|
| copies | 966 | 2.10 MB total, 0.16-0.5 ms [M, copy-path] | **< 0.5** |
| `cmd_fill` | 5 | zeroing `prev` + blocks + counters | ~0.1 |
| barriers | 1,747 | 3.7 us [M, plan-50 10:00] | **6.5** |
| dispatch recording | 2,504 | 1.23 us marginal [M, report §0] | **3.1** |
| **total non-kernel** | | | **~10** |

The 552 `hist.snapshot` copies and 272 `hist.capture` copies are real commands but they move
7 rows x 184 sites x 4 buffers of a few KB; at 70 us each in the trace they are submit
latency, and `copy-path.md` already measured the class at 0.16-0.5 ms. `hist_snap` is
**0.0 ms of GPU time** and should be deleted from every term table from here on.

### 4.2 The four Vulkan features, honestly

- **Secondary command buffers** remove *recording*, not execution. Recording is 3.1 ms/pass
  and `SpecPipe::rec_ms` already measures it; pre-recording the 48 visits as 48 secondary
  buffers and re-submitting them saves the re-record only if the pass's push constants are
  stable (they are not: `clock`, `q0`, `tau` change per visit), so the real saving is
  ~1 ms. Not the lever.
- **`vkCmdCopyBuffer2`** is the same DMA with a different struct; zero.
- **Timeline semaphores** replace `queue_wait_idle` — one per pass, already amortised. Zero
  in the pass; they matter only for overlapping the *draft* with the pass, which is a
  different (and worthwhile) change: the 9.14 ms propose could run on a second queue behind
  the pass's last visit.
- **Indirect dispatch is the only one that reduces GPU time**, because it is the only one
  that reduces the **command count**: a persistent kernel that reads a work list
  (`vkCmdDispatchIndirect` grid from a device buffer) can absorb the 192 `ffnctrl`, 48
  `route`, 48 `pick` and 48 `situ/wsum` launches into the expert kernel's grid. It is also
  *required* by §5, where the number of selected keys is only known on the GPU.

Change: `spec_persist.comp`, one dispatch per visit covering pick -> gu -> situ -> dn ->
wsum -> ctl with readiness flags (MonoMoE's warp-specialised form [L]), launched by
`vkCmdDispatchIndirect`; grid from `pt[0]` (already written by the pick) so the host never
reads it back. Expected: barriers 6.5 -> 3, dispatch recording 3.1 -> 1, small-launch tails
(the ~13 ms inside `ffnctrl`/`route`) -> ~4. **Net ~10 -> 4**, and it is the precondition for
the loop-sparse kernel in §5.

Gate: `--count-commands` prints dispatches/barriers/copies; pass `<= 1,200` commands and
`barriers <= 900`, bit-identical logits on the same seed, 16K QA >= 9/10.

---

## 5. the loop-sparse compute cut: the K scan cannot be skipped, so the saving lands on vsum, and it is compute, not bytes

### 5.1 What the measurement already fixed

`docs/breach-500k.md` U1 result [M, CPU, 500K qdump]: the mass-preserving update at
**30% of columns** costs **+1.20 points** over the exact same-visit output (gate +1.5), and
at 10% it costs +3.63 (fails). 20% is 1.99. So **30% is the passing budget**, the pass bytes
go 11.01 (q4) / 9.92 (K9/V40), and the `dw` tail is diffuse: top-10% captures 77.5-84.5% of
the absolute change, and the residual is what the +1.20 measures.

### 5.2 The structural limit, from the paper that defined the mechanism

SparQ (arXiv:2312.04985, ICML 2024) states it in one line: with top-k of the *scores*, the
**entire key cache must still be fetched to compute the scores**, so "overall KV cache data
transfer can never be reduced by 50% or more" [L]. The same is true of our loop-sparse: the
selection is `top-k of sum_h |w_r - w_{r-1}|` and `w_r` needs the full 128-dim dot against
every key. **Scores' K read is irreducible at 320 MB/visit.**

This is the answer to "what does it save on scores+vsum+SWA compute, not just bytes":
**nothing on scores' dot work, and 35% of vsum's issue work.**

### 5.3 What it saves, term by term

Per later visit (4 of the 8 global visits are loop passes: L11 p1/p2, L17 p1/p2):

| stream | now | at 30% | saved/visit | x4 visits |
|---|---:|---:|---:|---:|
| S write (scores) | 192 MB | 58 MB + 19 MB index | 115 MB | 0.46 GB |
| S read (vsum) | 192 MB | 58 MB | 134 MB | 0.54 GB |
| V read (vsum) | 320 MB | 96 MB | 224 MB | 0.90 GB |
| **bytes** | 704 MB | 231 MB | **473 MB** | **1.89 GB** |
| exps (vsum) | 24/key | 7.2/key | 70% | |
| FMA (vsum) | 72/key | 21.6/key | 70% | |

S write only shrinks if the scores kernel keeps a **streaming top-k** and writes the selected
columns plus the index list; that is a second kernel change and it is where the 0.46 GB comes
from. The index list is 4 rows x 8 kv x 150,000 x 4 B = 19.2 MB/visit, 4% of what it saves.

**Compute:** vsum is issue-bound, not byte-bound (4.19 GB at 320 would be 13 ms against 81.9
measured; 11.16 counts ~100 instructions per key for 24 useful MACs). Removing 70% of the
per-key work on 4 of 8 visits removes **35% of vsum's issue time**: after §terms-4's 55 ms,
**55 -> 36**. In bytes alone it is 1.89 GB = 13 ms at 141.7. **The compute is worth 1.5x the
bytes** — which is the opposite of the usual intuition and is why this term is worth a kernel.

### 5.4 Mask vs compacted list vs per-visit list

- **Mask** (write `-1e30` in the unselected columns): saves the *bytes* of S and V if the
  kernel can skip them, but it cannot — a masked column still costs its loop iteration, its
  `exp2` and its address arithmetic. Saves nothing on issue. **No.**
- **Compacted list, recomputed per visit** (30% of columns, ascending key order, 4-byte
  indices): the vsum loop shortens 10x, the exp count drops 70%, the V read is 96 MB. This is
  the only form that saves issue time. **Yes.**
- **Per-visit list reused across the two visits of the same layer** (L11 p1's list reused at
  p2): the probe's `prev-topk` arm measured 9.4-12.7% at 10% vs 3.63 for the exact list
  [M] — the key set genuinely moves between passes. **No.**

### 5.5 The change

`attn_scores4sel.comp` (streaming top-k: per-lane 4-deep register heap over the 12
accumulators' summed `|dw|`, warp merge, one 256-entry bucket pass per block) writing
`sel[(row*8+kv)*cap + j]`; `attn_vsum_delta.comp` which reads `o_{r-1}` (4x24x128 f32 = 49 KB),
the stashed `w_{r-1}` for the selected columns, and only those columns' V, computing
`o_r = rescale(o_{r-1} - sum_S w_{r-1} V) + sum_S w_r V` — the probe's mass-preserving form,
not a hard top-k. One dispatch, `vkCmdDispatchIndirect` grid from `sel[0]`.

Expected: `attn_vsum` **55 -> 36** on the four later visits; pass bytes **-1.89 GB**;
`scores` unchanged (K scan irreducible) minus 0.46 GB of write. The 30% budget is the
quality risk: +1.20 pre-W_O, inside the q4 V cell's 6.15 but the largest single addition in
the plan.

Gate: post-W_O mean `<= 1.5%`, p99 `<= q4 p99`, margin `<= 2%` vs exact; then 16K QA
`>= 9/10`, then 500K QA `>= 6/10`. Kill: post-W_O `> 2%` or margin `> 2%`.

---

## 6. Anything else in the 338.9: two new terms, one phantom, one instrument rule

1. **`ffnctrl` 20.7 ms** — 192 dispatches of ~1.1 MB at 10.6 GB/s (§3.3). In no previous
   term table. Fix: one dispatch + F16 -> 8.
2. **`exp_gather` 16.7 ms** — PCIe misses, 100% exposed behind a barrier (§2.2). In no
   previous table. Fix: fuse into gu/dn -> 2.
3. **The "pre 39.8 / copies+barriers ~51" is a phantom** (§0). The trace's per-segment host
   round trip is 2.1x the pass. Delete those rows; the corrected pass is 11 named terms.
4. **The `dyn` site (2.6 ms, 8 dispatches)** is the dynk/dynv K/V gather; it survives only
   because the m=4 path still runs `dyn`. It disappears with K9/V40's fixed stride.
5. **The draft is no longer 20.83 ms** — it is **9.14 ms** with the Q4 pack, 213 dispatches,
   and 6.95 ms of it is the shared 246 MB head [M, autonomous-log]. Any cell written with
   `t_d = 20.8` is 11.7 ms pessimistic; any cell written with `t_d = 7` is 2 ms optimistic.
6. **Acceptance at T=0.6 is 1.9742**, not 3.2138 [M, autonomous-log, 552 positions]:
   exact rejection at the serving temperature collapses the sampled path. 3.2138 is the
   greedy cell. `terms-4` §5's TTT target must be read against 1.97, not 3.21.
7. **Instrument rule for the next round:** a term is admissible only if it has an A/B pair
   (a flag, an arm, or a per-site delta between two arms). Per-site `us` from `TRACE_OP` is
   an upper bound and must be divided by the arm's own segment count before it is quoted.
   `--count-commands` (dispatch/barrier/copy counts) is the honest companion.

---

## 7. Ranked, the arithmetic, and the single change with the most range

**Deltas, applied to the measured 338.9 pass:**

```
338.9
 -75.3  SWA split-K N=4 + global-max combine          (terms-4 §2, 11.18)
 -27.0  vsum 128-key f16 double-buffer + hoist        (terms-4 §3)
 -19.0  vsum delta kernel, 4 later visits at 30%      (§5; 55 -> 36)
 -29.4  scores: fused rows4 + 128-key tile + 4 keys/lane (§1; 45.4 -> 16)
 -46.6  qkv: q4k/q5k 7-row pack + 16-B uvec4          (terms-4 §1; 61.6 -> 15)
 -24.8  gu+dn register hoist                          (§2; 43.8 -> 19)
 -14.7  gather fused into gu/dn                       (§2; 16.7 -> 2)
 -12.7  ffnctrl: one dispatch + F16                   (§3.3; 20.7 -> 8)
  -9.7  o_proj 5-row pack at 12 blocks                (§3.1; 15.2 -> 5.5)
  -3.2  head f16 pack + v_dot2 + epilogue fold        (§3.2; 7.4 -> 4.2)
  -3.3  route folded into pick                        (§4)
  -6.0  persistent indirect dispatch                  (§4)
= 76.3 ms   (sum of the printed terms = -263)
```

The printed terms over-sum the pass by 18% (§0), so the same deltas applied to a consistent
table land near **116 ms**. **Central estimate: 95 ms (85-115).** That is:

- at A = 3.2138 and the measured 9.14 ms draft: `3.2138/(0.095+0.0091)` = **30.8 tok/s**
  (37.4 at the optimistic 85 ms, 26.8 at 115);
- at A = 4.0: **38.4 tok/s** (43.0 at 85 ms, 32.2 at 115);
- the 43-48 cell needs pass + draft = 67-75 ms, i.e. a **pass of 58-66 ms**. That is inside
  the range only at the optimistic end **and** at A >= 3.8.

So the honest statement of where this round lands: **the mechanisms remove ~220-260 ms of the
338.9 and the pass stops at 85-115 ms, not 65.** The last 20-30 ms is not in another kernel
table; it is the sum of the ten floor values above, and 43-48 at A=3.21 is 5-15 ms outside it.
Two things move the cell from there, and only two: **(a) A -> 4.0** (terms-4 §5, now read
against the measured 1.97 at T=0.6), and **(b) the 9.58 GB byte cell** (K9/V40 + loop-sparse),
which is what turns the byte-bound half of the remaining terms down by 25%.

**Ranked by ms:**

1. **SWA split-K N=4, global-max combine** — 110.3 -> 35, **-75**, the largest single number
   left and already fully specified (terms-4 §2.4).
2. **The expert path, two changes** — 60.5 -> 21, **-40**: hoist the tile (43.8 -> 19) and
   fuse the PCIe miss into the workgroup (16.7 -> 2).
3. **The fused rows4 attention** — 127.3 -> ~78 across scores and vsum, **-49**, and it is
   the substrate for loop-sparse.
4. **Loop-sparse at 30%** — vsum **-19** and 1.89 GB, the only mechanism that cuts *compute*
   on 4 of the 8 visits.
5. **qkv q4k/q5k pack + uvec4** — 61.6 -> 15, **-47**, the same layout as terms-4 §1.
6. **ffnctrl one dispatch + F16** — 20.7 -> 8, **-13**, the cheapest unclaimed term.
7. **o_proj 5-row pack** — 15.2 -> 5.5, **-10**.
8. **head f16 + `v_dot2` + epilogue fold** — 7.4 -> 4.2, **-3** in the pass and **-2.7** in
   the draft, the only change that helps two cells.

**The single change with the most range: one pack — 16-B-aligned blocks and
`64/n_blocks` rows per workgroup — applied to the five GEMVs that still run the
19%-lane map** (q4k and q5k qkv, o_proj, and the draft's q4_K layers). It is **-57 ms across
three terms**, it is bit-exact, it needs no new arithmetic, and the same 176 B/144 B block
that q5_K and q4_K already use is 16-B aligned today, so the `uvec4` half is free. It is the
same change `terms-4` ranked first; this round's contribution is that the **head is not in
it** (it is already at 84% of the scalar ceiling) and that `ffnctrl` and `exp_gather` are
terms at all.

---

## 8. Sources

- **`2kiss/flash-attention-rdna2`**, GitHub (Apache-2.0, read 2026-12-04): "Exact
  FlashAttention for AMD RDNA2 (gfx1030 / RX 6800 XT)", HIP. Measured on RX 6800 XT:
  paged-KV decode at ctx=32768, GQA 4 = **505-528 GB/s ≈ 99% of HBM**; forward S=16384,
  H=32, D=128 = 19.8 TFLOP/s (55% of a **36 TFLOP/s** measured `v_dot2` issue rate); a
  register double-buffer of the KV tile costs **3x**; **LDS bank conflicts = 58%** of the
  achievable gain; per-call wrapper copies 9-30% of wall, +35% to remove.
- **llama.cpp discussion #23310** (2026-05-19 to 2026-09-17), comment by `haemmid`:
  **RX 6700 XT, gfx1031**, Qwen3.8-27B spec verify, Dk=Dv=256, Q=3, GQA=6, wave32,
  `flash_attn_tile<256,256,4,2>`. K tile 256->128 at 128 threads: **8.61 -> 7.58 ms
  (-11.96%)** tile, 16.21 -> 15.20 ms (-6.23%) whole FA; K64 19% worse than K128; thread
  doubling / VGPR halving / spill removal all neutral. Plus `Minerest` (dual RDNA2, ROCm
  7.1.1): `-fa on` prefill 203 -> 1314 t/s, decode 54 -> 60 t/s; and `pmanning18`
  (RX 6950 XT): 34 table rows with 256 threads fail the occupancy assert.
- **Gong, Budhathoki, Kim, Li, Khetan. *MonoMoE: An Efficient Fused Mega-kernel for
  Quantized MoE Decoding***, arXiv:2609.04244, 19 Aug 2026. H200: **1.54x** over vLLM
  Triton Grouped GEMM, **2.20-3.84x** over FlashMoE-FP8, **-18.7%** e2e; token-major costs
  "tile padding and preprocessing", "short-lived grids that underutilize memory bandwidth",
  and separate quant/activation/reduction stages; weight-major persistent grid + warp
  specialisation + readiness flags.
- **Ribar, Chelombiev, Hudlass-Galley, Blake, Luschi, Orr. *SparQ Attention***,
  arXiv:2312.04985, ICML 2024, and the Graphcore Research post 2024-07-17: up to **8x**
  compression with little loss, A100 microbenchmarks; **"the entire key cache must be
  fetched to calculate the attention scores ... overall KV cache data transfer can never be
  reduced by 50% or more"**; Step 1 fetches only the top-r query dimensions of K.
- **FlashLoop**, arXiv:2609.29812: 10% of key columns reconstruct >90% of the cross-loop
  delta at loops 3/4 of Ouro-1.4B, 1.64x e2e, 6x KV. Our 500K measurement of the same
  mechanism is in `docs/breach-500k.md` §U1 (30% = +1.20, 10% = +3.63).
- **AMD, *RDNA Architecture* whitepaper** (transcendentals 1/4 rate, co-issue) and
  **RDNA 1.0/2.0 ISA** (`V_DOT2_F32_F16`, `V_EXP_F32`, wave32).
- **GPUOpen, *Reducing Vulkan API call overhead*** (A. Kapoulkine): loader trampoline +
  CFG check per `vkCmd*`, direct `vkGetDeviceProcAddr` pointers, command-buffer reuse.
- Ours: `docs/terms-4.md`; `docs/spec-kernel/report.md` 11.12-11.19 (persist worktree);
  `docs/plan-50.md` (pass trace, 84.1 us/dispatch, 3.7 us/barrier, copy-path);
  `docs/breach-500k.md` §0/§U1; `docs/ffn-r4.md` §22-27; `docs/m1-audit.md` (Q5_K o
  120.93 -> 43.89 us); `docs/copy-path.md` (2.10 MB, 0.16-0.5 ms);
  `results/raw/persist/trace-500k-{def,row,swalegacy,tp4w}.csv` and `dispatch-trace-op.csv`;
  shaders `attn_scores4.comp`, `attn_vsum4.comp`, `spec_gu_r4.comp`,
  `spec_union_{pick,gather}.comp`, `iq4xs_head_rows4.comp`, `f32_gemv_rows4.comp`;
  `serve-500k.rs:3760-3890` (fused rows4 bound but not dispatched), `4050-4130`
  (union six-stage visit), `4260-4312` (hist snapshot/restore), `4680-4870`.
