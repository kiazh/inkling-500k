# terms-4: the five measured terms, the best known mechanism for each, and the kernel change we have not tried

Date: 2026-12-04. Research only: **no GPU used**. Every number below is either a raw
artifact already in the repo [M], a published measurement on named hardware [L], or
arithmetic on those two [A]/[P]. Current cell: 500K, m=4 verify pass, srv30, RX 6700
(gfx1031, 36 CU, 320 GB/s peak, 80 MB Infinity Cache, 64 KB LDS/CU, wave32, SFU 1/4
rate). Pass p50 in the measuring window **338.9 ms**; 12.8 GB/pass = 37.8 GB/s.

Inputs read: `docs/plan-50.md` (last 6 entries), `docs/spec-kernel/report.md`
11.12-11.19 in the `persist` worktree, `docs/ffn-r4.md` 22-27, `docs/breach-500k.md`,
`docs/autonomous-log.md` tail, and our shaders.

Tag legend: **[M]** measured here, **[L]** external with source, **[A]** arithmetic on
measured inputs, **[P]** projection from a measured rate, **[?]** unverified.

---

## 0. The arithmetic of the five terms, before the mechanisms

| # | term | now [M] | effective rate | best mechanism | expected after | Δpass |
|---:|---|---:|---:|---|---:|---:|
| 1 | qkv dense GEMV | 68.7 ms (0.40 GB) | **5.8 GB/s** | 16 lanes per 256-block, m in registers; 16-B-aligned blocks | **15-20 ms** | -50 |
| 2 | SWA window | 106.4-110.3 ms (1 MB × 40) | **0.4 GB/s** | split-K over keys + partial-softmax combine, one copy per visit | **35-40 ms** | -70 |
| 3 | vsum | 81.9 ms (4.19 GB) | **51 GB/s** | double-buffered weight tile, exp issued under the FMA | **55 ms** | -27 |
| 4 | draft propose | 20.83 ms | **3.5x byte floor** | 8-row block sharing + fold-in-register; q4 pack (in flight) | **8-9 ms** | -12 |
| 5 | acceptance | A(8) 3.2138 | cap 4.17 | fine-tune the 56 M Markov head with TTT + temp-matched KL | **3.8-4.0** | — |

Sum of the four time deltas: -159 ms, i.e. **338.9 -> ~180 ms**. At A=3.21 that is
`3.21/(0.180+0.008) = 17.1 tok/s`; at A=4.0, `21.3`. **This is not 43-48 and the
document says so in §6.** The five terms are the rate half of the problem; the 43-48
cell additionally needs bytes 12.8 -> 9.58 GB, the pass at ~147 GB/s, and the ~120 ms
of scores + experts + o/head/control/router to fall by the same treatment.

The three shapes that recur: (a) we spread *k* over one lane and *m* over registers,
which is backwards at m=4; (b) we stage a chunk in 48 KB of LDS and get one workgroup
per CU; (c) we recompute a weight per key instead of holding it in a register.

---

## 1. qkv 68.7 ms / 0.40 GB = 5.8 GB/s: dense low-bit GEMV lane mapping at m=4

### 1.1 What the kernel does now

`q6_k_gemv_rows4.comp:36-49`: one workgroup per **output row**, 64 threads, and

```
for (uint b = tid; b < p.n_blocks; b += 64u)   // n_blocks = 9 for a 2304 row
```

so 9 of 64 threads live (14%), each decoding all 9 blocks (53 words each) and
applying them to **four** x rows (`a0..a3`, lines 61-78). The four-row sharing of the
read is correct; the lane map is not. At m=1 the same 9 lanes do 9 blocks × 1 row, at
m=4 they do 9 blocks × 4 rows, which is exactly the 3.4x measured (68.7 vs 20.4) [M,
spec-kernel 11.14]. The first fix landed: `q6_k_gemv_rows4p.comp` packs
`64/n_blocks = 7` rows per workgroup, one block per lane, 63/64 lanes live, and moved
qkv **68.7 -> 42.7 ms (-37.9%)** [M, persist 11.19]. That is 9.4 GB/s, still 33x below
the card's 315 GB/s ladder and 20x below our own m=1 GEMV.

### 1.2 The mechanism, from two systems that solved it

**llama.cpp `mul_mat_vec_q` (the RDNA-tuned one).** For Q6_K the type traits are
`qk = QK_K = 256`, `qi = QK_K/(4*QR6_K) = 32`, `VDR_Q6_K_Q8_1_MMVQ = 2`
(`vecdotq.cuh:624`, `common.cuh:1259-1262`). The dispatch:

```
kbx = tid / (qi/vdr)        // 16 threads per 256-value block
kqs = vdr * (tid % (qi/vdr))
blocks_per_iter = vdr * nwarps * warp_size / qi   // = 2 blocks per iteration at 1 warp
```
[L, `ggml/src/ggml-cuda/mmvq.cu:738-741, 836-840`]

and on the GCN/RDNA table, `ncols_dst = 4` with Q6_K selects **nwarps = 1** and
`rows_per_cuda_block = nwarps` = 1 row per block [L, `mmvq.cu:511-521, 653-658`]. The
accumulators are `tmp[ncols_dst][rows_per_cuda_block]` [L, `mmvq.cu:830`] — **m in
registers, k across 16 lanes**, the transpose of our map. A 32-lane warp then covers 2
blocks = 512 weights = 336 B per instruction group, contiguous. The inner product is
`dp4a` on an **int8-quantised activation** (Q8_1), i.e. 4 MACs per instruction
[L, `vecdotq.cuh:1079-1101`].

Measured effect on our architecture family: llama.cpp Vulkan, **RX 6800 XT (RDNA2,
512 GB/s), 7B Q4_0, tg128 = 91.59 tok/s** = 3.82 GB × 91.59 = **350 GB/s** of weight
traffic [L, llama.cpp Vulkan thread #10879; [A] for the bytes]. That is the same
driver stack and the same kernel family, on a card of the same generation.

**Marlin.** Tiles are pre-shuffled offline into **16×64** blocks laid out contiguously,
each thread loads **16 contiguous bytes = 8 int4 weights**, 8 threads consume a
128-byte cache line, and the warp splits **K** while multiple warps accumulate partials
of the same output tile [L, arXiv:2408.11743 §3.4 "Maximizing Loading Bandwidth",
"Warp Layout"; pipeline depth P=4]. On an A10 this gives **3.9x over FP16 at batch
16-32** and 2.8x end-to-end in vLLM at batch 16 [L, §1, §5]. Marlin's own roofline
statement is the one that applies to us: at 4 bits a modern GPU is weight-load-bound
up to batch ~50, so at m=4 **bytes are read once and the only question is whether the
lane map spends them at line rate**.

**Our own precedent for alignment.** `ffn-r4` built the same tensor at 68 B and at
80 B stride; the 80 B (16-B-aligned, `uvec4`) arm measured **249.9 GB/s vs 141.5** on
the same bytes +17.6% [M, `docs/ffn-r4.md` §1-2, §11]. The lesson transfers exactly:
a 16-B-aligned block read with `uvec4` buys 1.7-1.8x, and q4_K (144 B) and q5_K
(176 B) are **already** 16-B aligned, so for them the `uvec4` load is free today.

### 1.3 What it changes in our number

- Bit-exact and free: apply the 7-rows/WG pack to `q4k_gemv_rows4` and
  `q5k_gemv_rows4` (9 blocks each, same 7 rows), which 11.19 names as the missing
  half. Bound 68.7 -> **~25 ms** [P, 11.19's own statement].
- Free for q4_K/q5_K: replace the scalar `u32` block reads with `uvec4` (144 B = 9,
  176 B = 11 vectors). For q6_K repack 212 -> **224 B** (56 words, 16-B aligned,
  +5.7% bytes) and load 14 `uvec4`. Precedent 1.77x on the same access count [M].
- Floor arithmetic: 0.40 GB at 250 GB/s = **1.6 ms**; even the existing m=1 kernel
  (`q6_k_gemv_fast`, one 212 B block per lane, 28 rows/WG) runs at 195.9 GB/s
  [M, ffn-r4 §25], i.e. 4 rows × 0.40 GB / 195.9 = **8.2 ms with no new code at all**.
  The fact that the m=4 kernel is 5x slower than four m=1 launches is the headline.

### 1.4 The concrete change we have not tried

`q6k_pack224` + `q6_k_gemv_rows4v.comp`: 224 B blocks, `uvec4` staging into registers,
lane `tid % 9` = block, `tid / 9` = row, 7 rows/WG, four accumulators per lane.
Second arm: the llama.cpp map with m still in registers — `q6_k_gemv_rows4x16.comp`,
16 lanes per 256-block (`kqs = 2*(lane%16)`, `kbx = lane/16`), 4 blocks per 64-thread
iteration, 4-row accumulators, 16-lane tree per row. That one is 100% lanes live on 8
of 9 blocks instead of 98% on all 9, but its per-instruction span is 64 B contiguous
inside a block instead of 212 B per lane — the coalescing half of the win.

### 1.5 Gate

Pass: qkv `<= 25 ms` with `INKLING_DENSE_R4P=1`, then `<= 15 ms` with the pack, both
with 16K QA `>= 9/10`; kill at `>= 35 ms` (i.e. no better than the landed pack).
Exactness: the 1e-6 class (row expression order unchanged) or 0.000e0 for the repack
arm, which changes no arithmetic.

```
$env:INKLING_DENSE_R4P=1
.\rust-engine\target-serve\release\serve-500k.exe models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions fixtures\serve-500k-questions.tsv --plan fixtures\serve-500k-expert-plan.txt `
  --decode 128 --spec-run 6 --spec-trace op
```

Read `qkv` from the op trace; the pass p50 must also not regress.

---

## 2. SWA 110.3 ms for a 1 MB window, 40 visits: window decode at 4 queries

### 2.1 What the measurements already settled

- n_q=4, 24 WGs: **2.76 ms/visit**, 0.69 ms/query, 40 visits = 110.3 ms [M, 11.12].
- n_q=1 per row (TP4W), 4 dispatches + 4 copies: 1.16 ms/dispatch but **4.64 ms per
  visit**, 1.7x worse per query, total 325.2 ms of SWA [M, 11.18].
- z=row, 4 WGs of n_q=1: 2.64 ms/dispatch, worse again [M, 11.15].
- So the **1,024-key scan is the invariant**, n_q=4 amortises it best, and no
  row-parallel shape helps. `window_copy` × 4 is what made TP4W's total 613 vs 465 ms
  traced [M, 11.13].

### 2.2 The mechanism: split-K over keys with a partial softmax

This is FlashDecoding's shape [L, Dao/Haziza/Massa/Sizov, Stanford CRFM, 2023-10-12].
The measured table on an A100 (CodeLlama-34B head shape, one attention call):

| requests × context | FlashAttention | FlashDecoding |
|---|---:|---:|
| 256 × 256 | 391 µs | **63 µs** |
| 16 × 4K | 402 µs | **57 µs** |
| 1 × 64K | 2,301 µs | **64 µs** |

[L, crfm.stanford.edu/2023/10/12/flashdecoding.html, reproduced with the split-count
heuristic in `flash_api.cpp`]

The 256×256 row is our shape almost exactly: 64K keys of cache spread over many
short requests, i.e. plenty of *queries* but only 2 KV heads per GPU, and split-K buys
**6.2x** there; at one request it buys 36x. The reason is not the math, it is CTA
count: FlashAttention gives one CTA per (request, head, query tile), and the FA2 paper
says the forward pass is efficient only above ~80 blocks on a 108-SM A100
[L, arXiv:2307.08691 §3.3]. Our SWA is 24 CTAs on 36 CUs = 0.67 waves, so a third of
the card is idle *and* each CTA walks 1,024 keys serially.

The split count: FA2's heuristic assumes **2 CTAs per SM**, scores every split count
up to 128, and picks the smallest count within **85%** of the best occupancy score
[L, `flash_api.cpp`, described in the CRFM post's §3 table: 1 request -> 8 blocks ->
24 splits; 8 requests -> 64 blocks -> 3 splits]. For us: 24 CTAs, 36 CUs, 2/SM = 72
slots, so the rule picks **N=3-4**, which is exactly the bound 11.18 states (110 ->
~35 ms at N=4).

The combine is not free and the literature quantifies it: at 1,024 keys the
synchronised partial-softmax update is **18.8% of attention time** on A100
[L, FlashDecoding++, MLSys 2024, §1/§6.3.3]. Their fix is a *unified* max so the
combine becomes a weighted sum instead of a rescale. We already have that: our
`stats[h*2]` is the final max, so `exp(s - m_final)` needs no correction — the vsum
pass is already FlashDecoding++-shaped. The combine kernel for SWA must do the same:
write `(l_j, acc_j)` per split with the **global** max from the single-scan stats, so
the merge is `acc = Σ acc_j`, `l = Σ l_j`, no exp in the merge at all.

The second mechanism is the copy. vLLM never compacts a sliding window: it keeps a
block table, frees blocks once they fall wholly below `num_computed - window + 1`,
and fills the freed entries with a `null_block` so the kernel's tile can straddle the
window start [L, vLLM `docs/design/hybrid_kv_cache_manager` "Case 1", and the V1
block-table doc]. One documented trap that applies directly to a q4 ring: a tile that
straddles the window start must be *masked*, and a masked NaN still propagates
(`0 × NaN`) after the block is reused, which is why they null the table entry
[L, vllm PR #60767]. If we go to a ring buffer, the wrap must be handled as two
ranges, not by relying on the mask.

### 2.3 What it changes in our number

- N=4 split: scan 2.76 -> 0.69 ms/visit, combine ~0.1-0.2 ms (96 CTAs × 520 floats
  = 200 KB, one small pass), so **~0.85-0.9 ms/visit = 34-36 ms** for 40 visits.
- One `window_copy` per visit instead of four: TP4W's traced delta was 148 ms over
  240 added commands, i.e. ~0.6 ms per copy; removing 3 of 4 copies saves ~1.8 ms per
  visit only in the TP4W shape, but it is what makes the per-row arm viable as a
  *fallback* if the combine misses its gate.
- Bits: split-K changes the summation order, ~1e-7 relative. 11.17 already accepted
  the 1e-7 class (gate 1e-6 + 500K QA 6/10), so this is legal now and was not before.

### 2.4 The concrete change we have not tried

`attn_window_splitk.comp`: one workgroup per (head, split), `n_q=4` kept, 4 splits of
256 keys, same per-key expression order inside a split, partials
`(l_j, acc_j[4][128])` with the **global** max passed in as a push constant (no
per-split rescale), plus `attn_window_combine.comp` with one workgroup per head doing
4 sums. 96 CTAs at launch, 24 at combine. This is *not* the z=row arm (which
multiplied the scan) and *not* TP4W (which multiplied the copy).

### 2.5 Gate

Pass: SWA `<= 40 ms` at 500K, 16K QA `>= 9/10`, layer-5 A/B `<= 1e-6` vs default.
Kill: `>= 70 ms` (less than half the win) or A/B `> 1e-5`.
Stretch: `<= 25 ms` with the combine fused into the last split via an atomic
`l`-counter (only if the combine shows up in the trace).

```
.\rust-engine\target-serve\release\serve-500k.exe models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions fixtures\serve-500k-questions.tsv --plan fixtures\serve-500k-expert-plan.txt `
  --decode 128 --spec-run 6 --spec-trace op
# read attn_swa; then INKLING_SPEC_ATTN_AB=5 for the 1e-6 gate
```

---

## 3. vsum 96.1 -> 81.9 ms for 4.19 GB: softmax/exp on RDNA2

### 3.1 The instruction budget, corrected

`attn_vsum4.comp:26` stages `wsh[2*4*3*512]` = **48 KB** of f32 weights, so exactly
**one workgroup per CU**; line 56 computes `exp(scores - m)` per key per (kv, q head,
row) and lines 88-110 read each weight back from LDS for the FMA. Per key per kv head:
**24 exp + ~72 fma + one 16 B V decode**, as 11.16 counted.

RDNA2's SFU is **1/4 rate** and non-transcendental instructions co-issue with it
[L, AMD RDNA Architecture whitepaper, slide 8: "Transcendental instructions are 1/4
rate (like GCN); non-transcendental instructions can execute in parallel"]. On a
32-wide SIMD an FMA retires a wave32 in 1 cycle, a transcendental in ~4. So per key
the 24 exps cost ~96 issue cycles and the 72 FMAs ~72: **exp is 57% of the key and it
is serialised with the FMA by the barrier at line 191**.

That model predicts the two measurements we have:
- `exp` -> `exp2(x*1.4427)` removed 24 FMULs per key and measured **96.1 -> 81.9 ms
  (-14.8%)** [M, 11.18]. 24 muls out of ~100 issue slots is 24%; half of that landed,
  consistent with the barrier splitting stage and consume.
- chunk 8192 -> 512 (62 -> 977 chunks, 3,908 WGs) gained **5 ms** [M, 11.15]: the
  kernel is not chunk-parallelism-bound, so the residual is per-key issue at one
  WG/CU.

So "the SFU is the ceiling" is right in the *issue-slot* sense, not in the throughput
sense: 740 M exps at 1.38 T/s would be 0.5 ms. What costs 96 ms is 24 SFU issue slots
per key that cannot overlap the FMA because of the barrier and the LDS round trip.

### 3.2 What the literature says is and is not a win

- **exp2 vs exp: no SFU win, one mul saved.** GLSL `exp2` is `v_exp_f32`; `exp`
  is `v_exp_f32` after a multiply. We already banked the multiply. There is nothing
  left in the choice [L, RDNA ISA: `V_EXP_F32` is "Base 2 exponentiation"; GFX10 ISA
  doc].
- **Packed f16 exp is not a 2x.** `V_EXP_F16` exists on gfx10 and LLVM exposes
  `llvm.amdgcn.exp2` for f16 [L, RDNA 1.0 ISA p.88; LLVM AMDGPUUsage]. But it is a
  scalar half op, not `V_PK_*`; packed ops on RDNA2 cover FMA/ADD/MUL/MIN/MAX only.
  No 2-exps-per-instruction spelling. [L/A]
- **Polynomial exp is a wash.** A degree-3 exp2 needs range reduction + 3-4 FMA +
  ldexp ≈ 6 full-rate ops vs one 1/4-rate op = 4 cycles. Break-even, and it loses
  0.51 ULP. Not a lever. [A]
- **f16 weights in LDS** halve the 48 KB to 24 KB (2-3 WGs/CU) and halve the LDS
  traffic; FlashAttention's decode keeps `p` in registers and never round-trips it
  through shared memory at all [L, arXiv:2307.08691 §3.3 and `flash_fwd_kernel.h`
  decode path: softmax on the fragment, `acc += p * V` from registers]. That is the
  real mechanism: **the weight must not leave the register file**.
- **FA2's decode tile** for hd=128 is 64×128 with 4 warps and 2 CTAs/SM
  [L, FA2 arXiv:2307.08691 §3.3 for the 2-CTA/occupancy argument; the 64×128/4-warp
  tile is the shipped `flash_fwd_launch_template.h`]. Two CTAs per SM is the
  occupancy target our 48 KB stage forbids.

### 3.3 What it changes in our number

Two changes, multiplicative:
1. **Shrink and double-buffer**: two weight tiles of 128 keys × 12 (row,head) × f16
   = 2 × 6 KB = **12 KB**, so 4-5 WGs/CU instead of 1, and stage chunk n+1's exps
   while chunk n's FMAs run. The SFU (96 cycles) then hides under the FMA + decode
   (~110 cycles): per-key cost ~max instead of sum.
2. **Keep the 12 weights for a key in registers** for the 8-key unroll (the `u += 8`
   loop already batches 8): 12 f16 in 6 registers, read once from LDS, used for 2
   dims × 12 accumulators. Removes 24 LDS reads per key.

Bound: 4.19 GB at 141 GB/s = 30 ms of bytes, and 94.6 G MAC at 6.6 T FMA/s = 14 ms;
they overlap, so **~45-55 ms** is the floor at this shape. 81.9 -> **55 ms** [P].

### 3.4 The concrete change we have not tried

`attn_vsum4p.comp`: `chunk_keys = 128`, `wsh` as `float16_t` double-buffered with a
`subgroup`-level producer/consumer split (warp 0 of each 2-warp group computes the 12
exps for the next chunk while warps 1-3 accumulate the current one), weights hoisted
into registers per 8-key group, V decoded from global with the existing 8-key unroll.
This is not chunk 512 (tried, neutral) and not the exp2 change (landed); it is the
overlap and the register hoist.

### 3.5 Gate

Pass: vsum `<= 60 ms`, 16K QA `>= 9/10`, A/B `<= 1e-6` (unchanged arithmetic order
inside a chunk). Kill: `>= 75 ms`. Also record the exp-free control: a build with
`w = 0.001 * s` instead of `exp2` — if the time does not move, the SFU was not the
term and the next round should stop spending on it.

```
.\rust-engine\target-serve\release\serve-500k.exe models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions fixtures\serve-500k-questions.tsv --plan fixtures\serve-500k-expert-plan.txt `
  --decode 128 --spec-run 6 --spec-trace op
$env:INKLING_SPEC_VSUM="r1"   # the row-split control, 86.1 ms, for the A/B
```

---

## 4. Draft 20.83 ms/propose: fusing a 3-layer draft + head

### 4.1 What the draft is

317.9 M params in 54 BF16 tensors: 3 layers × 87.29 M (q 3072, kv 1024, SwiGLU 9216),
plus the rank-256 Markov head (markov_w1 51.5 M, rnn_proj 3.9 M, hidden_out 0.59 M)
[L, `docs/mtp-port.md` §1-2, from the vendor checkpoint]. Measured on the official
llama.cpp DSpark path at k=4, greedy: **2.44 tokens/pass, 20.83 ms/propose**, Q8/BF16
byte floor **6.0 ms** [M, `docs/mtp-port.md` §0]. It runs a **4-row** schedule
(anchor + 3 masks), not the block-8 the model defines.

### 4.2 What fusion actually buys, and what it does not

- CUDA-graph launch cost on an H100 is **1.3 µs** vs 2.1 µs on a stream; the Hazy
  megakernel removes the boundaries entirely and gets **78% of memory bandwidth,
  <1 ms for Llama-1B, 1.5x over SGLang with graphs on** [L, Hazy Research
  "Look Ma, No Bubbles", 2025-05-27].
- But the follow-up measurement is the one that matters: default kernels + CUDA
  Graphs + PDL recover **98%** of the megakernel's speed on H100, and Together AI
  deleted its megakernels [L, Together AI, 2026-11-16; secondary summary at
  agentspulse.github.io/tutorials/megakernel-vs-cuda-graphs, tag [?] on the exact
  percentage]. **Graph fusion is worth ~2% once the kernels are good.**
- Our own marginal dispatch cost is **1.23 µs** [M, spec-kernel report §0]. A propose
  is ~300 dispatches, i.e. **0.37 ms = 1.8% of 20.83 ms**. Fusing the 3 layers into
  one launch cannot find 14 ms. The 6.0 ms floor is bytes; 20.83 is 3.5x it.

So the 14 ms is the same disease as §1 (one lane per block, f32 accumulate, 4-row
schedule, Q8 weights), plus the unfold: the Markov head's 7 sequential steps each
re-read a `[vocab, 256]` fold (51 MB at Q8) — 7 × 51 MB = 0.36 GB, which alone is
2.5 ms at 141 GB/s and is why the byte floor is 6.0 and not 2.4.

### 4.3 The mechanism from the trained-head systems

EAGLE's draft is **one decoder layer, <1 B params (0.24 B for 7B), 70 k ShareGPT
dialogues, trained in 1-2 days on 4×A100-40G — and 1-2 days on a single RTX 3090 node
for 7B/13B/33B** [L, arXiv:2401.15077 §4 "EAGLE boasts low training costs"]. Medusa-1
trains only the heads, **5 hours on one A100-PCIe, 60 k ShareGPT samples, 2 epochs**
[L, arXiv:2401.10774 §2.2.1]. So the industry's draft cost anchor is: a 0.24 B draft
must cost well under one target forward, and the training is hours-to-days on one
consumer/prosumer card, not a cluster.

At 0.318 B and 4 bits the draft is 0.16 GB; on our card at 141 GB/s that is
**1.1 ms**, and at 250 GB/s **0.6 ms**. Even with the fold re-read 7× it is under
3 ms. A 20.83 ms propose is 7-20x the arithmetic floor.

### 4.4 What it changes in our number

**Amendment (same day, co-tenant work in the tree).** The q4 draft is no longer
untried: `results/raw/mtp-gpu/quantize-q4.log` packs the drafter to **204.23 MiB /
4.65 bpw** (a mixed q4_K/q6_K recipe, 6.2 s) and `results/raw/mtp-gpu/spec-q4/
summary.md` measures the composed 4.6K cell at **33.9 decode tok/s vs 30.54** before
[? untracked, single cell, no propose_ms line]. So the q4 half of the item below is in
flight and its e2e delta is +11%. What is still untried is the R=8 row sharing and
the fold-in-register Markov chain.

- q4 the draft (Q4_K on the 3 layers, Q8 or q4 on the fold): floor 6.0 -> **~3.0 ms**
  [P; the co-tenant pack is 4.65 bpw, so 6.0 × 4.65/8.25 ≈ 3.4 ms].
- Use the **block-8 rows as the m dimension** in one GEMV pass (R=8, not R=4): the
  weight bytes are read once for 8 rows instead of twice for 4+4, halving the weight
  term again. This is `ffn_r4`'s mechanism at R=8; the 8 rows already exist.
- One command buffer for the 3 layers + head: **-0.4 ms**, not -14.
- Bound: 0.16 GB at 200 GB/s = 0.8 ms of weights + 0.36 GB fold at 200 = 1.8 ms +
  fixed ~2 ms = **7-9 ms**, i.e. the 7 ms gate is reachable with the gate's own
  arithmetic [P].

### 4.5 The concrete change we have not tried

`draft_r8.comp` — a q4_K GEMV with 8 row accumulators and the 16-lane/block map from
§1.4, plus the 7 Markov steps fused into one kernel with the rank-256 state carried in
registers (today each step re-reads the `[vocab, 256]` fold). The q4 repack itself is
being run by a co-tenant; R=8 and the fused Markov chain are not.

### 4.6 Gate

Pass: proposal p50 `<= 9 ms`, A(8) `>= 3.1` (unchanged), sample TV `<= 0.01`,
greedy parity 0/256. Kill: `>= 14 ms` or A(8) `< 3.0`.

```
.\rust-engine\target-serve\release\serve-500k.exe models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions fixtures\serve-500k-questions.tsv --plan fixtures\serve-500k-expert-plan.txt `
  --decode 64 --spec-stage --spec-run 6
# propose_ms is printed by --spec-stage; acceptance by scripts/spec-accept.py
```

---

## 5. Acceptance 3.2138 against a 4.17 cap: trained draft heads

### 5.1 Where the 3.21 comes from

A(4)=2.5326, A(6)=2.9221, A(8)=**3.2138** over 552 greedy positions; slot-0 hazard
**0.7029**; a perfect slot 0 caps A(8) at **4.17**; DFlash-2's slot-0 is 0.90
[M, `docs/breach-500k.md` §3, `docs/autonomous-log.md` 8637]. The vendor MTP is 0.046
short of the 2.59 DFlash-2 control at k=4 [M, mtp-port §0]. Rejection-sampling accept
at temp 0.6 is being measured; the lossless projection at temp 0 was 3.168 vs 3.2138
[M, autonomous-log 8651].

### 5.2 What the trained-head literature achieves, per slot

| system | draft | τ / A | per-slot α (α0..α4) | hardware |
|---|---|---:|---|---|
| EAGLE-1 | 1 layer, 0.24 B | 3.62-3.98 | 0.82/0.77/0.72/0.69/0.71 | A100, T=0 |
| EAGLE-2 | + dynamic tree | 4.70-4.98 (7B), 4.48 (70B) | — | A100, T=0 |
| EAGLE-3 | + TTT, multi-layer feats | **6.13-6.65** (13B/70B) | — | H100, T=0; 5.42-5.45 at T=1 |
| HASS | EAGLE-2 + harmonised obj/context | +8-16% τ over EAGLE-2; 4.84-5.35 at T=1 | — | H800 |
| Medusa-1 | 5 heads on frozen backbone | 2.2x speed | — | 1×A100, 5 h |
| Hydra++ | sequential heads | 2.5-2.7x, 1.3x over Medusa | — | 1×A100-40G |

[L, arXiv:2401.15077 Table 8 for the per-slot α; arXiv:2406.16858 for EAGLE-2 τ;
arXiv:2503.01840 Table 1 for EAGLE-3; arXiv:2408.15766 Table 3/Fig. 8 for HASS;
arXiv:2401.10774 and arXiv:2402.05109 for Medusa/Hydra]

Three mechanisms in that table, in order of what they buy:

1. **Training-time test (TTT)** — feed the draft its *own* previous predictions during
   training instead of the target's tokens, so it learns to recover from its own
   drift. EAGLE-3's τ 4.83 -> 6.62 at T=0 on Vicuna-13B is +37%, and it is the only
   one of the three that moves the *later* slots. That is exactly our failure: our
   slots 1-7 are a Markov chain fed by its own output.
2. **Temperature-harmonised objective (HASS)** — train on the target's *sampled*
   distribution at the serving temperature, not argmax. At T=1 EAGLE-2 drops to
   τ 4.40 on 7B; HASS holds 4.92 and is +8-16% over EAGLE-2 at both temperatures.
   Our acceptance is being measured at temp 0.6, so a head trained only at greedy
   is being scored off-distribution.
3. **A dedicated slot-0 predictor** — Medusa's head 0 is a single linear map from the
   final hidden state to the next token; EAGLE's α0 is 0.82. Ours is 0.70 and the cap
   says everything above 4.17 is closed until slot 0 moves [M].

### 5.3 Can the rank-256 Markov head be fine-tuned instead of retrained?

Yes, and the literature is explicit about the recipe. EAGLE freezes the target and
trains only the feature-level draft on target features with a smooth-L1 feature loss
plus a token-level KL; Medusa freezes the backbone and trains only the heads, 5 hours
on one A100 for 60 k samples. Our trainable set is **56 M params** (markov_w1 51.5 M +
rnn_proj 3.9 M + hidden_out 0.59 M), 1/4 of an EAGLE layer, and the *frozen* part is
the vendor's 262 M three-layer trunk.

Cost on one 10 GB card [A]: the expensive part is the frozen target forward that
produces the four taps, not the head. 20 M training tokens × 2 × 2.4 GFLOP ≈ 96 PFLOP;
at ~13 TFLOPS fp32 (no tensor cores on RDNA2) that is ~2 h of forward, plus the
backward through 56 M params, ~1 h, plus the 7-step TTT unroll (7× the head forward but
the head is 56 M) — **4-8 h for 20 M tokens, 6-12 h for 50 M**. Data already exists as
the 4-tap dumps (`scripts/dflash2-taps.ps1`); we do not need ShareGPT.

The fine-tune targets, in order: (a) α0 via a head-0 that reads only the final norm
and the anchor embedding (Medusa head 0), (b) TTT on slots 1-7 with the sampled
distribution at temp 0.6 (HASS objective), (c) keep `fold_w` frozen and let
`hidden_out` move so the fold stays a matmul.

### 5.4 What it changes in our number

A(8) 3.21 -> **3.8-4.0** [P]: EAGLE-2-class τ on 7B is 4.7-4.98 at T=0 and 4.4 at
T=1; our cap with a perfect slot 0 is 4.17, so 4.0 is the realistic ceiling until the
later slots move with TTT. At 9.58 GB / 167 GB/s + 7 ms draft:
`4.0/(0.0574+0.007) = 62 tok/s` arithmetic cell; at the measured 147 GB/s and 8 ms:
`4.0/(0.065+0.008) = 55`. **Acceptance is the cheapest multiplier we have**: +0.25 A
is +4 tok/s at the 50-cell bytes, for a 6-hour training run with no kernel risk.

### 5.5 The concrete change we have not tried

A `mtp-train` binary (CPU/GPU, torch-free if possible): loads `mtp.safetensors`, the
frozen 4-tap dumps and the target's LM head; trains `hidden_out + rnn_proj + markov_w1`
with `L = KL(p_target(T=0.6) || p_draft) + λ·smoothL1(feature)` and TTT unroll 7;
exports the same 54-tensor layout so the engine loads it unchanged. Nothing in the
repo trains the head today (`scripts/spec-accept.py` only *measures* it).

### 5.6 Gate

Pass: A(8) `>= 4.0` on the 552 positions, proposal `<= 9 ms`, sample TV `<= 0.01`,
greedy parity 0/256, 16K QA `>= 9/10`. Kill: A(8) `< 3.5` after 50 M tokens.

```
python scripts\spec-accept.py --ids results\raw\mtp-gpu\propose-split.txt --k 8
python scripts\spec-accept.py --ids results\raw\mtp-train\propose-t68.txt --k 8
# then the 16K screen and the 500K QA cell
```

---

## 6. What the five do not do

338.9 - (50 qkv + 70 swa + 27 vsum + 12 draft) = **~180 ms**, i.e. 17.1 tok/s at
A=3.21 and 21.3 at A=4.0. The 43-48 cell is `3.21/(9.58/R + 0.007)`; that needs
**R = 147 GB/s and a 65 ms pass**, which means the remaining 180 - 65 = 115 ms must
also fall: scores 45.4 (already 104 GB/s, but its 4.10 GB is the loop-visit count),
experts 43.8 (11.14 bounds the register hoist at 18), o 15.2, head 7.5, router 9.4,
pre 39.8, and ~51 ms of copies/barriers. Our five terms are 44% of the pass, not all
of it, and no arrangement of them reaches 43-48 alone. Stating that here so the next
round does not mistake the five for the whole equation.

---

## 7. Ranked, and the single change with the most range

1. **qkv: 16-B-aligned pack (q6_K 224 B, uvec4) + q4_K/q5_K 7-row pack + uvec4.**
   68.7 -> 15-20 ms, bit-exact (or 1e-6), and the *same layout* is used by `o`, the
   head and the draft, so one repack pass touches four terms. **This is the single
   change with the most range: ~50 ms here, ~70 ms across the pass and the draft, with
   no quality risk and no new arithmetic.**
2. **SWA split-K N=4 with a global-max combine**: 110 -> 35 ms, 1e-7 class, the only
   lever left on the scan (11.18 already proved row-parallel is a dead end).
3. **vsum double-buffered 128-key f16 tile**: 81.9 -> 55 ms; also run the exp-free
   control to settle whether the SFU is the term or the barrier is.
4. **draft R=8 + fused Markov chain**: 20.83 -> 8-9 ms; the q4 pack is already in the
   tree (co-tenant, 33.9 vs 30.54 e2e at 4.6K), fusion is worth 2%, so do not spend a
   week on the graph.
5. **TTT + temp-0.6 fine-tune of the 56 M Markov head**: A 3.21 -> 3.8-4.0, 4-8 h on
   one card, the largest tok/s per engineering hour of the five.

---

## 8. Sources

- llama.cpp `ggml/src/ggml-cuda/mmvq.cu` (lines 511-521, 653-658, 738-741, 830,
  836-840) and `vecdotq.cuh` (624, 1079-1101), `common.cuh` (1259-1262);
  `ggml-org/llama.cpp` master, read 2026-12-04. QI6_K = QK_K/(4·QR6_K) = 32.
- llama.cpp Vulkan performance thread #10879 (RX 6800 XT, 7B Q4_0, tg128 = 91.59 t/s).
- Frantar, Castro, Chen, Hoefler, Alistarh. *MARLIN*, arXiv:2408.11743, §3.4
  (16×64 tiles, 16 B/thread, warp-K split, P=4), §5 (A10 3.9x, vLLM 2.8x).
- Dao, Haziza, Massa, Sizov. *Flash-Decoding*, Stanford CRFM, 2023-10-12 (256×256
  391->63 µs, 1×64K 2301->64 µs; `flash_api.cpp` heuristic, 2 CTAs/SM, 85% rule).
- Dao. *FlashAttention-2*, arXiv:2307.08691, §3.3 (decode tile 64×128, 4 warps,
  ~80 blocks for 108 SMs, 2 CTAs/SM).
- *FlashDecoding++*, MLSys 2024 (synchronised partial softmax = 18.8% of attention at
  1,024 keys; unified max).
- vLLM, `docs/design/hybrid_kv_cache_manager` Case 1, V1 block-table docs, PR #60767
  (null blocks for sliding window, masked-NaN trap).
- AMD, *RDNA Architecture* whitepaper, slide 8 (transcendentals 1/4 rate, co-issue);
  *RDNA 1.0 ISA* p.88 (`V_EXP_F16`), `V_EXP_F32` "base 2 exponentiation".
- Li et al. *EAGLE*, arXiv:2401.15077, §4 and Table 8 (0.24 B draft, 70 k dialogues,
  1-2 days 4×A100 / one 3090 node; per-slot α).
- Li et al. *EAGLE-2*, arXiv:2406.16858; *EAGLE-3*, arXiv:2503.01840 Table 1
  (τ 4.83 -> 6.62 with TTT; 6.13-6.65 on 13B/70B).
- *HASS: Harmonized Speculative Sampling*, arXiv:2408.15766, Table 3 and Fig. 8
  (+8-16% τ over EAGLE-2 at T=0 and T=1; 2.81-4.05x on H800).
- Cai et al. *Medusa*, arXiv:2401.10774, §2.2.1 (5 h, 1×A100, 60 k ShareGPT);
  Ankner et al. *Hydra*, arXiv:2402.05109 (2.5-2.7x, Hydra++ 2.70x).
- Hazy Research, *Look Ma, No Bubbles*, 2025-05-27 (1.3 µs graph launch, <1 ms
  Llama-1B, 78% BW, 1.5x over SGLang); Together AI, 2026-11-16 (graphs + PDL recover
  98% of the megakernel).
- Ours: `docs/plan-50.md` (pass trace), `docs/spec-kernel/report.md` 11.12-11.19
  (persist branch), `docs/ffn-r4.md` §1-2/§25, `docs/mtp-port.md` §0-2,
  `docs/breach-500k.md` §3/§8.
