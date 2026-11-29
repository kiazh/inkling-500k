# Chunked prefill M2-M6: real 500K prompt, 48 visits, 500K decode

## M6 addendum (2026-11-29): real 499,995-token prompt, 54.9 tok/s prefill, 500K decode

### Critical correction: grid-tail bug in eight elementwise shaders

`fill_zero`, `add`, `sigmoid_mul`, `gather_rows`, `scatter_add_rows`,
`situ_rows`, `add_rows`, and `control_apply_inv` used
`gl_GlobalInvocationID.x` while `grid64` launches a 2D grid capped at 65,535
workgroups on X. Above `m*2304 > 4,194,240` (`m > ~1,820`) the tail tokens were
never processed: dmoe zeroing, residual adds, sigmoid gating, and control
applies silently skipped them. The 2K MoE probe showed the last token failing
(cos 0.936) while all early tokens matched; at 512 and below it passed.

The fix computes `wg = gl_WorkGroupID.y*gl_NumWorkGroups.x + gl_WorkGroupID.x`
and `i = wg*gl_WorkGroupSize.x + gl_LocalInvocationID.x` in all eight shaders.

**Consequence:** every pre-M6 long-context prefill result at m > ~1,820 is
invalid. The M5 500K 56.2 tok/s run skipped those tails; the corrected 500K
prefill is **54.9 tok/s**. The 16K 4-layer 4,495 tok/s and 24-layer 449 tok/s
timings were also on the pre-fix graph and are historical, not correctness-valid.
The 16-token CPU validations were below the cap and remain valid. All numbers
below use the fixed shaders.

### Real prompt

`fixtures/prompt-500k.txt` is the real Project Gutenberg War and Peace text with
a final “Write a detailed, accurate summary…” instruction. `llama-tokenize`
(the model's GPT-2/inkling2 tokenizer) returns **499,995 tokens**; the first
tokens are “The Project Gutenberg EBook of War and Peace…” and the last are the
summary instruction. The IDs were saved as `fixtures/prompt-500k.ids`
(SHA-256 `1df36ad70385d7b079aec9801ee87d0674f9ab38b9666a512bd36e4feec35f75`).
`--ids` feeds these real IDs; `--max-keys 500507` reserves 512 positions for
decode.

### Corrected 500K prefill

31 chunks of 16K, true 48 visits, SWA ring, 11/17 share, 48-slot checkpoints:

- wall **9,103.3 s = 151.7 min = 54.9 tok/s**, GPU sum 8,502.3 s
- device **8.63 GB**; checkpoint c30 **2,621.66 MB**
- ring boundary at 16,374: **2.05e-5, cos 1.0**
- final 16-token CPU check on this binary: **all 48 visits cos 1.0, 0 top-8
  mismatches**, worst max_abs 1.477e-2 (known blk.3 q4 cluster)
- late chunks: 85.6 s at chunk 1, 151.7 s at chunk 7, 582.4 s at chunk 29;
  global attention dominates the last third
- checkpoint writes (13.9-20.9 s each) are excluded from tok/s

Prefill host working set observed ~2.0 GB; its page-file peak was not separately
sampled. Decode peaks are below.

### 256-token decode at 499,995 context

The decode runs the same 48-visit engine at m=1 with top-8 expert streaming
(8 experts/layer/visit, ~1 GB/token), a one-query attention kernel
(`attn_prefill_1.spv`, WG=16/QPT=1), the IQ4_XS output head, softcap, and
temperature 0.7 / top-p 0.9 sampling with a 64-token repetition penalty.

- **256 tokens: 1,173.0 s = 19.55 min = 0.218 tok/s**
- GPU ~2.9 s/token; wall **p50 4.537 s, p95 5.044 s** (min 4.122, max 5.338)
- device **3.96 GB**; peak working set **2,668 MB**; peak paged/commit **6,310 MB**
- output (1066 chars) is a readable War-and-Peace continuation:
  “CHAPTER XI / Princess Mary had gone out to the garden…”, with retrieved
  entities (Princess Mary, Natasha, Sonya, Prince Andrew, Anna Mikhaylovna,
  Otradnoe). It **continues the novel instead of summarizing** the instruction;
  quality is coherent but not instruction-following.
- no needle probe was run; the entity retrieval is qualitative.

Direct 128K decode from checkpoint c7 on the same engine: 64 tokens in 155.0 s
= **0.413 tok/s**, p50 2.442 s / p95 2.534 s, coherent (Prince Andrew,
Bagration, Kutuzov).

### Comparison and next edge

| engine | context | decode tok/s |
|---|---:|---:|
| llama.cpp baseline | 128K | 19.76 |
| llama.cpp global-share | 32K | 31.14 |
| this engine | 128K | **0.413** |
| this engine | 500K | **0.218** |

The 500K decode exists end-to-end, but it is 143x slower than the 32K
global-share baseline and 48x slower than the 128K baseline at 128K. The gap is
architectural, not a wall: 48 visits per token, top-8 experts streamed over PCIe
(~1 GB/token), host-side grouping 48 times per token, and the prefill attention
kernel instead of graph48's one-command-buffer fast-attention decode graph
(25.96 ms/token at 1 key). The next representation is to port graph48's
persistent-weight fast-attention decode to this checkpoint/state, cache each
layer's expert union across the three passes, and move the top-8 grouping to the
GPU. No 40/50 claim.

---

## M5 addendum (2026-11-29): 500K prefill at 56.2 tok/s

> **Correction (M6):** this section used the pre-fix elementwise shaders. The
> 56.2 tok/s and the 16K/64K/128K/500K table below skipped the grid tails and
> are historical, not correctness-valid. The corrected real-prompt 500K prefill
> is **54.9 tok/s** (M6 above).

### SWA ring buffer

The 40 SWA visits now use a **1,088-key ring** per slot (window 1024 + one
64-query block), not a 2*chunk cache. `q4_append_rows` writes at
`(key0+t) % 1088`; `window_copy` copies the block window from
`(start+j) % 1088`. Because the ring is smaller than a 16K chunk, the append
and window copy are interleaved per 64-token block: append the block, copy its
window plane, then advance. The planes are still per-query-block and are read
later by `attn_window`. 40 SWA slots cost **55.7 MB** instead of 26.2 GB at
500K.

### Global 11/17 sharing

Pass-1/2 visits of the two global core layers 11 and 17 map to the pass-0 slot
(`slot = 11/17`). A shared visit skips K/V projection, dynamic conv, K/V
append, and window copy; attention reads the pass-0 cache at the same
positions. Q, R, sinks, gate, O, post-conv, FFN, and the loop controls still
run every pass. Conv history is shared with store-last semantics: a per-layer
snapshot is restored at the start of each shared visit and written back only by
pass 2, so all three visits read the chunk-start history and the next chunk gets
the pass-2 end history. The 8 global visits (5, 11x3, 17x3, 23) become
**4 global KV slots**: 2.56 GB at 500K plus 56 MB of SWA rings = **2.62 GB**.

### 48-slot checkpoint and chunk continuation

The writer saves 44 used slots (24 physical + 20 extra core slots; 11/17 share
the physical slot) plus the two shared-history snapshots. The header stores the
cache byte count and an FNV-1a payload hash; payload is `kc,vc,hk,hv,hp,hf`.
Chunk 0 writes the checkpoint, the ring boundary reruns visit 0, and chunk 1
reloads the checkpoint and continues. Measured:

| context | device | checkpoint | write | reload |
|---:|---:|---:|---:|---:|
| 16K (ctx 32K) | 6.61 GB | 226.99 MB | 1,095 ms | 363 ms |
| 128K | 6.74 GB | 730.15 MB | 3,763 ms | 1,147 ms |
| 500K | 8.63 GB | 2,619.06 MB | 13,816 ms | - |

The 16K ring boundary (8 queries at 16,374) is **7.153e-6, cos 1.0**.

### Measured chunked prefill

All runs use 16K chunks, the true 48-visit order, full MoE, ring SWA, and
11/17 sharing. Checkpoint writes are excluded from tok/s. Final 16-token CPU
check on this code path: **all 48 visits cos 1.0, 0 top-8 id mismatches**,
worst `max_abs` 1.477e-2 (blk.3 q4 cluster).

| context | chunks | wall | tok/s | device |
|---:|---:|---:|---:|---:|
| 16K | 1 | 62.78 s | 261.0 | 6.61 GB |
| 32K | 2 | 136.29 s | 240.4 | 6.61 GB |
| 64K | 4 | 355.29 s | 184.5 | 6.78 GB |
| 128K | 8 | 834.05 s | 157.2 | 6.74 GB |
| **500K** | **31** | **8,903.65 s (148.4 min)** | **56.2** | **8.63 GB** |

500K GPU sum 8,504.84 s. The last chunk is 8,480 tokens. Chunk times grow with
context: 62.8 s at 16K, 151.0 s at 128K, 575.7 s at chunk 29 (475K); the
four global visits dominate late-context prefill. The actual 500K wall is 1.41x
the 105-minute projection (56.2 vs 79 tok/s): the projection used a linear
global-attention slope, while the measured late chunks grow faster (chunk 21
jumps 300 -> 433 s). This is a measured prefill number, **not decode**; no
40/50 decode claim.

### Validation and raw

- 16-token CPU: all 48 visits, 0 id mismatches, worst 1.477e-2; ring boundary
  7.15e-6; final smoke nonfinite=0.
- Raw: `run44-ring-share-cpu.txt`, `run47-48ckpt-32k-noval.txt`,
  `run48-48ckpt-64k.txt`, `run52-48ckpt-128k.txt`,
  `run54-48ckpt-500k.txt`, `run55-final-48-cpu.txt`.

---

## M4 addendum (2026-11-28): 24-layer full MoE at 449 tok/s

### New expert GEMMs and the validation that found a real bug

`prefill_gemm.comp` now has IQ2_XXS (16), IQ2_XS (17), IQ2_S (22) gate/up and
NVFP4 (40) down, all selected by the existing per-expert `w_base` word offset.
Packed blocks are the decode layouts: IQ2_XXS 68 B, IQ2_XS 76 B, IQ2_S 84 B,
NVFP4 36 B. Three layout bugs were fixed before they reached the 24-layer run:

- IQ2_XS/IQ2_S: scale bytes for groups 4-7 live in the next word
  (`base + 17 + (gg>>2)`, `base + 19 + (gg>>2)`), not always `base + 17/19`.
- NVFP4: the nibble half within a 16-value sub-block is `(p>>3)&1`, not `p>>4`.
- IQ3_XXS (dense Q in layers 20-22): the pipeline was created with a 20-byte
  push constant, truncating `w_base`; the kernel wrote exact zeros
  (`cos=0.0`). Fixed to 24 bytes; standalone Q now matches f64 at
  `max_abs=5.7e-6, cos=1.0`.

Standalone expert checks (`--test-ffn`) on real GGUF rows: layers 4/11/19/20/22/23
give gate/up **cos 1.0** (`max_abs` 8e-6..0.23, raw scale), SiTU `<=2e-5`, and
down **cos 1.0** for both Q2_0 and NVFP4.

### Memory: 24 layers stream, 4 stay resident

24 layers of expert weights are **7.56 GB**, more than the 10 GB card can hold
with the 4.6 GB of 16K activations. The host keeps full expert weights only for
chains <=2 GB (the 4-layer path, 0.98 GB, unchanged at 4,495 tok/s). For 24
layers, one layer's packed gate/up and down (max 223 MB + 191 MB) is uploaded
into one shared buffer pair before that layer's FFN; one ExpGemm per expert type
is bound to the shared buffers once. A persistent 256 MB staging buffer removes
per-upload host allocations.

Activation savings that made the 24-layer run fit: the SWA norm buffer aliases
the Q norm buffer (-151 MB), and grouped-expert workspaces are sized to
`m/8` rows (2,048 at 16K) with any larger expert tile split into several
gather/GEMM/scatter batches (-396 MB). Peak measured use is **6.97 GB**; an idle
card reports a 9.26 GB Vulkan budget (the 7.32 GB failures were a concurrent
process holding 1.7-2.1 GB, not the card limit).

Weight streaming costs **11.2 s per 16K chunk** (7.2 GB at ~0.65 GB/s), which is
why wall time exceeds the GPU sum by that amount. This is the main M4 speed
regression versus a resident 4-layer run.

### 16-token validation, 24 layers

- Router **top-8 ids: 0 mismatches on all 24 layers**; route-weight cos 1.0
  (max_abs 4e-10 for layers 0-19, <=2.0e-5 for 20-23).
- Attention self-check against f64 over the GPU's own q4 cache: <=2.4e-6 for
  layers 18-23, <1e-5 across all 24.
- Per-layer worst stage <=2e-3 on every layer except the known blk.3 cluster
  (1e-2..3e-2) caused by the earlier 1-2 q4 byte flips; this is unchanged from
  M3 and is not MoE wiring.

### 16K result, 24 layers 0-23, full MoE

| | chunk 0 | chunk 1 |
|---|---:|---:|
| wall | **36,476.8 ms = 449 tok/s** | 41,167.8 ms = 398 tok/s |
| GPU sum | 25,225.4 ms | 30,660.9 ms |
| attention-only M2 | 11,797 ms / 1,389 tok/s | 17,190 / 953 |
| 4-layer full MoE M3 | 3,644.7 ms / 4,495 tok/s | 3,666.3 / 4,469 |

MoE adds **13.4 s of GPU time** to the 24-layer 16K chunk (11.8 -> 25.2 s); the
rest of the wall gap is expert-weight streaming. Chunk 1 is slower because the
four global layers attend over 32K instead of 16K keys.

Checkpoint: **21.05 MB/slot, 24 slots 505.23 MB**, write 3,710.6 ms, reload
1,064.4 ms; append-only chunk-1 boundary **1.05e-5, cos 1.0**. Raw:
`results/raw/prefill-chain/run33-moe24-small.txt`, `run34-moe24-16k.txt`.

### 48-visit order: 261 tok/s at 16K, fully CPU-validated at 16 tokens

The scheduler is behind `--visits48`: prelude 0-5, core 6-17 pass 0/1/2,
postlude 18-23, 48 slots (24 physical slots plus 24 extra KV/conv slots),
`reset_prev`, block-bank outputs, and the true block-start FFN mix (which adds
the just-pushed `inpSA`; the 24-layer pass-0 chain above predates this
correction and is not the loop graph).

Loop-control path: message mix over the pass bank with the real `loop_msg_query`,
pair RMS of `[cur; msg]`, the 4x `ctrl_down` (split into cur/msg halves),
`ctrl_gain`/`ctrl_forget`, and `control_apply_inv`. The standalone control op
matches f64 at **max_abs 7.5e-6 / 7.9e-6, cos 1.0** for Q and FFN.

16-token validation (`--chunk 16 --visits48 --small`, CPU f64 for every visit):
- **all 48 visits cos 1.000000000**, worst `max_abs` **1.477e-2** (the known
  blk.3 q4 cluster), **top-8 id mismatches 0**;
- prelude 0-5 are bit-identical to the validated pass-0 path;
- pass-1/2 controlled Q/K/V/FFN, both bank sets, `reset_prev`, and the
  postlude banks all match.

16K chunk 0, true 48 visits, full MoE:

| | 24-layer pass-0 | 48 visits |
|---|---:|---:|
| wall | 36,476.8 ms = 449 tok/s | **62,718.3 ms = 261 tok/s** |
| GPU sum | 25,225.4 ms | 51,430.2 ms |
| device memory | 6.97 GB | 8.40 GB |

The 48-visit graph is 1.72x the pass-0 wall time. Chunk-0 SWA boundary
**1.05e-5**. The 48-slot checkpoint writer and chunk 1 are not implemented, so
this is a chunk-0 measurement (raw `run42-visits48-16k-final.txt`,
validation `run41-visits48-cpu.txt`).

### 64K/128K/500K projection (48-visit graph)

A single 64K/128K chunk cannot run: activations scale with m (64K needs ~18 GB).
From the 48-visit 16K point and the 24-layer global-attention slope (4.69 s per
extra 16K key block for 4 global visits, doubled to 9.38 s for the 8 global
visits), `wall_c = 53.34 + 9.38*(c+1)` s per 16K chunk:

| tokens | chunks | projected wall | tok/s |
|---:|---:|---:|---:|
| 64K | 4 | 307 s | 213 |
| 128K | 8 | 764 s | 171 |
| 500K | 31 | 6,306 s (105 min) | 79 |

These are **projections**, not runs. The 500K byte edge is concrete: 8 global
slots at 500K are **5.24 GB** of KV and 40 full SWA slots would be **26.2 GB**,
versus the 9.26 GB idle budget. Ring-buffering the 40 SWA slots to 1,088 keys
(56 MB) and using the requested global share (pass 1/2 layers 11/17 read the
pass-0 slot, 8 -> 4 global slots = 2.62 GB) gives 2.68 GB KV; with 4.6 GB of
activations, 0.3 GB control and 0.4 GB streaming that is **~8.0 GB**, which
fits. The share + SWA ring are the next two kernels; without them 500K does not
fit. No 40/50 claim.

### 64K/128K/500K projection (24-layer pass-0 chain only)

A single 64K/128K chunk cannot run: activations scale with m, so 64K needs
~18 GB and 128K ~37 GB. The measured slope for successive 16K chunks is
`wall_c = 31.786 + 4.691*(c+1)` seconds (global attention adds one 16K key
block per chunk). This projects, for **24 layers, pass 0, full MoE**:

| tokens | chunks | projected wall | tok/s |
|---:|---:|---:|---:|
| 64K | 4 | 174.1 s | 376 |
| 128K | 8 | 423.2 s | 310 |
| 500K | 31 | 3,312 s (55.2 min) | 151 |

This is **not** the 48-visit model. Doubling the visits and the four global
visits to eight, and re-streaming core experts three times, extrapolates to
~6,620 s (110 min, ~76 tok/s) at 500K. That is a projection, not a run; no
40/50 claim and no decode claim.

---

## M3 addendum (2026-11-28): FFN/MoE for layers 0-3

Added the real FFN for layers 0-3: router top-8 (`ffn_gate_inp` + `exp_probs_b`,
bias selection, unbiased sigmoid weights x8), IQ1_S gate/up expert GEMM, SiTU,
Q2_0 down expert GEMM, per-expert gate/up/down scales, weighted scatter sum,
FFN depth mix (`ffn_res_query`), FFN post-conv. Experts are **grouped by expert**
on the host after the GPU router: each expert's `n_e ~ 1024` tokens are gathered
into a contiguous tile, one prefill GEMM runs over the tile, and the result is
scattered/weighted back. The expert weight slice is selected by a `w_base`
push-constant word offset, so all 128 experts share one descriptor set and one
command buffer.

New kernels: `router_top8_rows`, `gather_rows`, `scatter_add_rows`, `situ_rows`,
`fill_zero`; `prefill_gemm.comp` gained a `w_base` push and a Q2_0 variant.

16-token validation (same-input per layer):
- MoE top-8 **ids exact** on all 4 layers; `eff_w` max_abs 4e-10.
- Standalone expert checks: IQ1_S gate/up **cos 1.0**, SiTU **1.7e-6**, Q2_0
  down **cos 1.0**.
- blk.0-2 all stages strict; blk.3 has 10 stage diffs of 1e-2..3e-2 from the
  earlier 1-2 q4 byte flips, not MoE wiring. Attention self-checks 2e-6.

16K chunk, 4 layers 0-3, grouped MoE:

| | chunk 0 | chunk 1 |
|---|---:|---:|
| wall | **3,644.7 ms = 4,495 tok/s** | 3,666.3 ms = 4,469 tok/s |
| GPU sum | 3,599.6 ms | 3,620.7 ms |
| attention-only M2 | 1,576.5 ms / 10,393 tok/s | 1,605.2 ms / 10,207 |

MoE adds ~2.0 s per 4-layer 16K chunk (about 55% of the full layer time).
Checkpoint slots grow to **21.05 MB** (FFN conv history included): 84.21 MB for
4 layers, 634.3 ms write, 221.9 ms reload. Chunk-1 boundary **1.05e-5**.

**24-layer MoE edge (exact):** layer 4's FFN uses `ffn_gate_up_exps` type **16
(IQ2_XXS)** and `ffn_down_exps` type **40 (NVFP4)**. Those GEMM variants are not
ported; `load_ffn` returns None for them. The 24-layer path is therefore kept
attention-only (1,389 tok/s, M2). The 48-visit order additionally needs loop
control and 48 slots. No 500K projection is updated from the 4-layer MoE result.

---

# Chunked prefill M2: 4/24-layer chain, SWA window fixed

Status: measured on the idle RX 6700, 2026-11-28. This is a **prefill
prototype**, not an end-to-end 500K run. It chains real physical layers with
real GGUF weights and the attention-input depth mix. FFN/MoE, the output
mix/head and the 48-visit loop are **not included**. 40/50 tok/s is not
claimed.

## TL;DR

- **SWA 1024 window is fixed.** The f64 reference was the first bug: it filtered
  scores by the window but then indexed V by the filtered-list position instead
  of the original key. The fast batched path also needed a per-64-query
  **compact window cache** (blocks start at the block-minimum window) plus a
  per-query `dd >= 1024` trim; chunk 1 needed `q0` in the copy.
- 4 layers (0-3), 16K chunk: **1,576.5 ms = 10,393 tok/s**; chunk 1 after the
  checkpoint **1,605.2 ms = 10,207 tok/s**. SWA boundary: **7.2e-6..1.24e-5,
  cos 1.0** at q0=0/512/1024/8192/16376; chunk-1 boundary **1.05e-5**.
- 24 pass-0 layers, 16K chunk: **11,799.3 ms = 1,389 tok/s**, **1.94x** the 716
  tok/s attention-only extrapolation; chunk 1 (32K prefix) **17,196.1 ms = 953
  tok/s**. The four global layers (5/11/17/23) grow with the prefix; SWA stays
  at 1024 keys.
- Checkpoint: 4 slots **84.09 MB**, write 624.3 ms, reload 205.1 ms; 24 slots
  **504.57 MB**, write 3,842.5 ms, reload 1,240.3 ms. Chunk 1 runs on the
  reloaded buffers.
- 16-token validation: all 24 Q8/Q6_K/Q5_K/Q4_K/IQ3_XXS types and the 3-query
  global depth mix run; attention self-checks **1.9-4.8e-6**. Seven stage diffs
  remain from 1-2 q4 byte flips (worst blk.9 attention 9.4e-2), not wiring.

## 1. SWA window fix

The first measurement said the window was ignored: at q0=1024 the GPU matched
full-prefix attention (cos 0.9995) and not the f64 1024-window (cos 0.78). Two
independent GPU paths (shared-staged and per-query) produced the same result,
which pointed at the reference. The CPU reference did:

```rust
for s in 0..=pos {
    if pos - s >= window { continue; }     // score list is filtered
    scores.push(score(s));
}
for (i, sc) in scores.iter().enumerate() {
    let v = decode_key(vcache, kv, i);      // BUG: i is not the key
}
```

It paired the windowed scores with the first 1024 V vectors instead of V[key].
The GPU was correct. The reference now carries the key index with each score.
After the fix, the per-query SWA kernel matched at q0=1024/8192/16376, and the
batched path was validated.

The fast batched path uses `attn_window.comp` over a compact cache:

- `window_copy.comp` copies, for each 64-query block, absolute keys
  `[max(0,qbase+1-1024) .. qlast]` into a per-block plane (capacity 1088) and
  writes `nkeys[b]` / `kbase[b]`.
- `attn_window.comp` is the validated `attn_prefill` math with
  `qkey = qi - kbase[b]`, key loop `0..nkeys[b]`, and a per-query
  `qkey - kk < 1024` trim (the block plane starts at the block-minimum window,
  so later queries have up to 63 extra old keys).
- The copy push carries `q0`, so chunk 1 copies absolute keys 16384.., not 0...
- The key loop is bounded by `nkeys[b]`; an earlier version could underflow
  `nend-kt` and lose the device on chunk 1.

## 2. 16K results

`run20-full4-fixed.txt`, `run22-24-full-fixed.txt`; real token ids 1000...

| Chain | chunk 0 | chunk 1 (32K prefix) |
|---|---:|---:|
| 4 layers (0-3) | 1,576.5 ms / 10,393 tok/s | 1,605.2 ms / 10,207 tok/s |
| 24 pass-0 layers | 11,799.3 ms / 1,389 tok/s | 17,196.1 ms / 953 tok/s |

The 716 tok/s extrapolation assumed all 24 layers at the global-layer cost.
The real pass-0 order has 20 SWA layers (1024 keys) and 4 global layers, so
the measured 24-layer rate is **1.94x** that extrapolation. Chunk 1 is slower
because the four global layers see a 32K prefix; SWA cost is flat.

### SWA boundary (layer 0, 16K cache, 8 queries)

| q0 | max_abs | cos |
|---:|---:|---:|
| 0 | 1.43e-6 | 1.000000000 |
| 512 | 1.00e-5 | 1.000000000 |
| 1024 | 1.24e-5 | 1.000000000 |
| 8192 | 9.54e-6 | 1.000000000 |
| 16376 | 7.15e-6 | 1.000000000 |
| chunk 1 @16384 | 1.05e-5 | 1.000000000 |

Global path (window=0) remains exact at 6.9e-5, cos 1.0.

## 3. Checkpoint

`run20-full4-fixed.txt`, `run22-24-full-fixed.txt`. One slot is K+V compact
`[kv][n_keys][80]` + three K/V/O conv-history rows = 21.02 MB.

| Slots | Size | Write | Reload |
|---:|---:|---:|---:|
| 4 | 84.09 MB | 624.3 ms | 205.1 ms |
| 24 | 504.57 MB | 3,842.5 ms | 1,240.3 ms |

The write rate is 0.13 GB/s on first touch (the earlier M1 run saw 0.70 GB/s);
reload is 0.21-0.25 GB/s. Chunk 1 runs directly on the reloaded buffers and its
layer-0 SWA boundary is 1.05e-5.

## 4. 24-layer types and validation

All 24 physical layers load and run in pass-0 order at 16 tokens:
Q8_0/Q6_K/Q5_K/Q4_K/IQ3_XXS dense GEMMs, BF16 sink/conv projections, F32
clips/conv, 3-query global depth mix, dynamic conv `dyn[head*4+lag]`, and block
states x0/l5/l11/l17. Attention self-checks against the GPU's own q4 cache are
**1.9-4.8e-6** on every layer.

Seven stage comparisons exceed the strict 1e-3 tolerance after 1-2 q4 byte
flips versus the CPU pre-cache vectors: blk.9 attention 9.4e-2, blk.14 post
1.1e-3, blk.22 attention 1.5e-3, etc. These are quantization sensitivity
(f32 GPU vs f64 CPU crossing a q4 rounding boundary), not a type or depth-mix
error; the quantizer check is 0 or 1 byte per layer.

## 5. Not included / next edges

1. FFN/MoE (IQ1_S/IQ2_XXS/XS/S gate-up, Q2_0/NVFP4 down, router top-8, SiTU,
   route sum). The chain is the attention sublayer plus residual/depth mix.
2. Output mix/head, sampling.
3. The true 48-visit order and per-input loop control. The 24-layer run is
   pass-0 only; cross-pass global KV sharing (11/17) is not wired.

## 6. Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O -DWG=256 -DQPT=4 shaders\attn_window.comp -o shaders\attn_window.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\window_copy.comp -o shaders\window_copy.spv
cargo build --release --bin prefill-chain
.\target\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layers 4
.\target\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layers 24
```

Raw: `results/raw/prefill-chain/run20-full4-fixed.txt`,
`run22-24-full-fixed.txt`, `run21-24-small-fixed.txt`, `run16-window-fix.txt`.
Host: `src/bin/prefill-chain.rs`; kernels: `attn_window.comp`, `window_copy.comp`,
`depth_mix_rows.comp`, `prefill_gemm.comp`, `attn_prefill.comp`.
