# llm.asm (alesha-pro) - method harvest for the RX 6700 engine

CPU-only read of the repository via `raw.githubusercontent.com`. No GPU run, no build, no
source change. **Every number below is labelled**: `[doc]` = the repo's prose, `[raw]` = a raw
artifact in the repo, `[code]` = I read the instruction sequence and it does what is claimed,
`[M]` = **our** measurement (this repo), `[A]` = projection, `[?]` = could not verify.

- Source: `github.com/alesha-pro/llm.asm`, `main` at `cb3d23cc96f0e5e1274bc9c92691125b34b912f4`
  (2026-12-02), fetched 2026-12-03 into `%TEMP%\opencode\llmasm`.
- Files actually read (not just README): `00-engine/kernels/sm86/dense/{gpu_model,kernels_sm86,
  kernels_prefill_sm86,main,sampling}.asm`, `.../dense/q4k/{kernels_q4k_sm86,
  kernels_q4k_prefill_sm86,kernels_q4k_imma_sm86.inc,ABI.md,README.md}`,
  `.../multi-arch/{grouped_prefill.inc,grouped_q6.inc,moe_graph.inc,kernels_moe.asm,BENCHMARKS.md}`,
  `.../qwen35-moe/{kernels_attention.asm,host_graph.asm}`, `00-engine/runtime/scheduler/
  {radix.inc,batch.inc,scheduler.asm,scheduler_abi.inc}`, `shared/{ctxshift,transformer,matmul,
  matmul_sse2,math,threads,constants}.asm`, `01-qwen3-inference/main.asm`,
  `scripts/export_weights.py`, `00-engine/{README,PORTING_GPU}.md`,
  `00-engine/kernels/sm86/multi-arch/evidence.json`.

## Bottom line

Their whole measured envelope is **short context, fully-resident weights, 24 GB VRAM**:
decode is benchmarked after *one* prompt token (`BENCHMARKS.md:7`), prefill at 128/512 tokens,
and the 32K runs report *recall and position*, not tok/s (`BENCHMARKS.md:54-64`). Our three
largest terms - KV 5.12 GB read, 500K attention, PCIe expert gather - **do not exist in their
envelope**. So the harvest is narrow and that is the finding, not a disappointment: what
transfers is (i) how they make a weight-streaming GEMV deterministic and fast, (ii) how they
turn a per-token MoE prefill into a grouped GEMM, and (iii) their KV-cache *metadata* design.
Everything else is either NVIDIA-only or already shipped here.

Three hard negatives worth stating up front, because each looks transferable and is not:

1. **`k_matvec_*_indexed` "zero-CPU-roundtrip MoE"** (`q4k/ABI.md:131-148`) is already our
   `slot_lookup.comp` + `expert_gather.comp` (`rust-engine/src/bin/serve-500k.rs:7-12`:
   *"slot_lookup.comp maps the router top-8 to slots on the GPU ... No host round-trip per layer"*).
   Zero delta.
2. **Their Q4_K/Q6_K formats are 4.5 / 6.56 bpw.** Ours is IQ2_XXS at ~2.06 bpw
   (`SUMMARY.md:36`, 8,486,237,632 B file). Adopting their format *adds* bytes; only the
   *evidence* in their bandwidth table is useful (section 2, item 4).
3. **Their attention kernel has no advantage at 500K.** `k_flash256_half` has 1 barrier per
   16-key tile but **no split-KV**: one CTA per (query head, 16-query tile, 64-channel V panel)
   sweeps the whole `max_keys` flat cache (`kernels_attention.asm:1-3,92-100,120-155`). At 500K
   that is ~31,250 barriers on the critical CTA - worse than our 2,104 barriers/token
   (`docs/weight-path.md:146-152`), because we already split-KV (`attn_fast` + `combine`).

Current token (ours, `docs/autonomous-log.md:7019-7022`): attention 24.76, dense/loop 20.42,
FFN ctrl j=3 8.56, experts 6.84, router/lookup/gather 5.12, head 2.02, copies 0.27,
fills 0.23 -> 68.22 ms.

---

## 1. Inventory: every method found, with class and verdict

Class: **(a)** NVIDIA-only - **(b)** x86-64 CPU-only - **(c)** API-agnostic.
"Term" = which of our binding terms it touches (KV 24.76 / dense 20.42 / ctrl 8.56 /
experts 6.84 / gather 5.12 / prefill wall / none).

### (a) NVIDIA-only - cannot port to RDNA2/Vulkan

| # | Method | Where | Claimed | Why it does not port |
|---|---|---|---|---|
| a1 | Hand-assembled SM86 SASS in `.rodata`, 256 B aligned, `cbuf0` arg bank at `0x160`, QMD descriptors, chained `DEPENDENT_QMD0` launches | `q4k/kernels_q4k_sm86.asm:1-110`, `q4k/ABI.md:20,24-43`, `dense/README.md:3` | 46,592 B of kernel image, `nvdisasm -b SM86` 0 errors | SASS encoding + QMD + constant bank 0 are NVIDIA launch-model specifics. Vulkan has SPIR-V, `vkCmdDispatch`, push constants, `vkCmdPipelineBarrier`. Nothing to translate, only to re-derive. |
| a2 | Magic-float int-to-float (`2^23+q` then `-2^23`) to dodge the quarter-rate `I2FP` pipe | `q4k/kernels_q4k_sm86.asm:334-404` (`F32_MAGIC_B0/B1/B0H/B1H`), `dense/README.md:32-34` | "all decode inner loops replace I2FP and PRMT with full-rate LOP3+FADD" `[code]` | The premise is Ampere's quarter-rate conversion pipe. RDNA2 `v_cvt_f32_i32` is full rate; the trick would add one dependent `FADD` per value. **An optimisation for a defect we do not have.** |
| a3 | `HMMA.16816.F32.F16` tiles `BM=64 BN=64 BK=32`, 4 warps, XOR-swizzled 16 KB SMEM, `LDSM.16.M88.4`, bank-conflict-free epilogue transpose | `q4k/kernels_q4k_prefill_sm86.asm:20-21,200-240,341-360`, `q4k/ABI.md:100-125` | 56.70 TFLOP/s Q4_K B=512, `12288x4096` `[doc]` | SMEM is 32 banks x 4 B with no `ldmatrix`; the swizzle constants and `LDSM` shapes are SM86 geometry. RDNA2's matrix path is `v_mfma`/`v_dot` or `VK_KHR_cooperative_matrix` with different shapes. The *tile-shape-vs-batch* rule survives (1.3); the numbers do not. |
| a4 | Explicit scoreboard/stall scheduling (`CTRL_WAIT`, `CTRL_YLD`, barrier masks, `S_BAR_SYNC`) | everywhere in `*.asm` | zero illegal stall/yield combos `[doc]` | SASS only; the RDNA2 compiler emits `s_waitcnt`. |
| a5 | Bare-metal GSP/VBIOS/FWSEC bring-up, PCI BAR discovery, MMIO telemetry, SASS toolchain | `00-engine/baremetal/*`, `00-engine/tools/sass-toolchain/*` | boots a 35B on a 3090 | Not an inference method. |
| a6 | 24 GB residency assumption ("32B/35B Q4_K_M in one 3090") | `q4k/README.md:7` | - | Our constraint is 10 GB; that assumption is why several of their choices (a2, Q4_K) exist at all. |

### (b) x86-64 CPU-only - only portable to a CPU-side path (we have none)

| # | Method | Where | Claimed | Verdict |
|---|---|---|---|---|
| b1 | INT8xINT8 AVX2+F16C dot **without VNNI**: `vpabsb`+`vpsignb`+`vpmaddubsw`+`vpmaddwd`, activations quantised once per matmul, 128 B blocks, monotonic next-row prefetch | `shared/matmul.asm:15-18,297-331,340-360` | 126.8 tok/s peak decode, +18..36% vs llama.cpp Q8_0 at 1..40 T, bit-exact across thread counts `[doc]` `01-qwen3-inference/README.md:9,232-242` | Our tokens never touch an x86 matmul; the CPU only stages weights. Note their prefill is **token-by-token GEMV**, 26.7..160.8 tok/s (`README.md:242`) - they have no CPU batched prefill at all. |
| b2 | No-libc `clone()`+futex pool, spin-then-futex, cache-line-isolated completion word, static 4-row partition so results are identical at 1..64 T | `shared/threads.asm:1-13,64-180` | 0% idle CPU, bit-identical 1..40 T `[doc]` | Irrelevant under Vulkan queues. The *determinism-by-static-partition* discipline is already our fixed-graph culture. |
| b3 | `prefetcht0 [w + K + rbx]` monotonic stream so the L1/L2 streamer is not reset by alternating two rows | `shared/matmul.asm:340-360` | "max DRAM streaming BW" `[doc]` | The abstraction (one monotonic stream, never interleave) is already what `expert_gather.comp` does per expert. No code to port. |
| b4 | Huge-page tmpfs for the model file | `01-qwen3-inference/README.md:135-144` | ~6-9% at 4-16 T `[doc]` | **Doc-only**: no `MAP_HUGETLB`/`madvise` anywhere in `shared/*.asm` (grep: 0 hits). And we are on Windows. |

### (c) API-agnostic - real candidates

| # | Method | Where | Claimed | Mechanism (verified in code) | Term |
|---|---|---|---|---|---|
| c1 | Shape-keyed GEMV: 1 warp/row (4 rows/CTA) vs **4 warps/row (1 row/CTA)**, K split across warps, 5-shuffle butterfly + fixed 4-way SMEM tree | `q4k/kernels_q4k_sm86.asm:455-524` vs `527-611`; reduce `575-602` | `4096x12288` down-proj **463.44 -> 734.57 GB/s (1.59x)**; but 4w **loses** 6.4% on `12288x4096` (740.61->693.27) and 6.7% on `25600x5120` (523.69->488.67) `[doc]` `README.md:105-114` | 4w grid=(M), block=128; `R38=tid>>5` picks one of 4 warps; `P0 = R38 >= K/256` sends idle warps straight to reduce (547-548); warps stride by 4 super-blocks (`S_IMAD_I %1,+4`, 1024 elements, 415-416); reduction is 5 butterflies then `(a+b)+(c+d)` (575-602) - i.e. **deterministic and documented** `[code]` | ctrl 8.56, part of dense 20.42 |
| c2 | Fused gate+up+SiLU in one GEMV: one warp computes gate row *and* up row from one `x`, applies SiLU, writes one row | `q4k/kernels_q4k_sm86.asm:615-937`, args `q4k/ABI.md:70-85` | `12288x4096`: **807.19 GB/s** fused vs 740.61 gate-only (2 matrices in 1.09x the time of 1) `[doc]` `README.md:19,108` | `out[row]=silu(dot(W_gate[row],x))*dot(W_up[row],x)`, `x` read once, `regs=64` `[code]` | experts 6.84 |
| c3 | GPU-side expert binning by `VOTE.ANY`+`POPC` (no atomics, no sort), one warp per expert, fixed 512-slot slab per expert, **~88% warp-uniform skip** | `multi-arch/grouped_prefill.inc:2-58` | none | grid 32 CTAs x 4 warps = 128 experts (`moe_graph.inc:77`); `e = cta*4+warp`, exit if `e>=128` (20-22); lane scans ids, `S_VOTE_ANY` -> branch if no match (43-44); prefix via popc (45-52); store `s_ids[e*512 + prefix]` (`S_SHL_I R24,R10,9`, 26) `[code]` | prefill, any m>=2 MoE |
| c4 | Grouped expert GEMM: counts in VRAM, `grid=(rows/64, expert, ceil(max_tokens_per_expert/64))`, **early CTA exit on `cnt`**, epilogue mode 0/1/2 = gate / silu(g)*up / weighted down | `multi-arch/grouped_prefill.inc:309-395,397-501`; order in `moe_graph.inc:66-120` | `Qwen3-30B-A3B Q4_K_M PP512 467.11 -> 4575.33 tok/s` - **raw, 3 runs each** `[raw]` `evidence.json:indexed_expert_prefill.pp512` + `benchmarks.*.pp512` | `S_LDG_E R126,R4` reads `exp_cnt[e]` from VRAM (319); `P0=(t_base>=cnt)` -> `S_EXIT` (322-325) - a *statically oversized* grid with no indirect dispatch and no host readback; token ids fetched through `sorted_tok[off+t_loc]` (377-394) `[code]` | prefill only |
| c5 | Route-major epilogue + fixed-order reduce instead of `atomicAdd` into the hidden state | `grouped_prefill.inc:438-439,488-489`; mode 2 at `442-487` | none | writes `Y[idx*M + m_glob]`, weight applied in the epilogue; no atomics on the grouped path `[code]` | determinism |
| c6 | Paged-KV radix prefix cache where an edge spans **1..16 tokens and may end inside a page**, COW clone, `refs` vs `cache_refs`, touched-page LRU | `runtime/scheduler/radix.inc:1-3,5-53,112-190,194-294,296-369`; API `scheduler_abi.inc:17-28` | none | header 1-3 states the design: the physical page holds the whole prefix *within* that page, so siblings can diverge inside one logical page; `sb_match` takes exactly one ref per logical page even across split edges (296-369); eviction never touches live slots or retained ancestors (112-190) `[code]` | prefill/TTFT only |
| c7 | Chunked-prefill planning with token budget, rotating cursor (no starvation) and per-slot version stamps (stale completions ignored) | `runtime/scheduler/batch.inc:23-96,98-146` | none | `sb_plan` clamps each slot's prefill to `min(chunk, budget)` and advances `arena.cursor` past the last emitted slot (44-83); `sb_complete` rejects a `version` mismatch (110-112) `[code]` | prefill scheduling |
| c8 | Turn-granular context shift: drop the oldest whole turns, slide KV down, **rotate the kept keys by -drop** instead of recomputing | `shared/ctxshift.asm:1-26,82-201` | "~1000x cheaper than re-reading the kept tokens" `[doc]`, explicitly approximate (13-15) | copies K/V per (layer,kv_head) strip through the block table (122-160), then `rope_apply_avx2` with negated sin (161-188) `[code]` | none (we have no context shift; with a block table we would drop+remap and keep absolute positions, so no rotation) |
| c9 | Keep the packed block layout in VRAM, dequantise in registers, never expand | `q4k/ABI.md:5-18`, `q4k/README.md:3` | 144 B / 256 w and 210 B / 256 w consumed directly | 6-bit packed `scales[12]` unpacked with `LOP3`/`SHF` masks (98-110) `[code]` | weights |
| c10 | 2-stage ping-pong weight+fragment prefetch with an explicit in-flight budget: **288 B/warp x 40 warps/SM x 82 SM = 945 KB, about 1.0 us at 936 GB/s** | `q4k/kernels_q4k_sm86.asm:311-333,407-452`; `dense/README.md:36` | 40 warps/SM at 48 regs, 288 B/warp in flight `[code]`, arithmetic checks (40*82*288 = 944,640 B) | a design *rule*: in-flight bytes >= BW x latency; at 320 GB/s x 0.7 us we need **224 KB** in flight | dense 20.42, experts 6.84 |
| c11 | Router top-k entirely on GPU, deterministic tie-break by lowest expert id | `multi-arch/kernels_moe.asm:161-230` | none | one CTA per token, 256 threads = one expert each, warp max + `IMNMX.U32`/`S_IMIN_U32_R` on the id (196-205) `[code]` | already ours (`router_top8_rows.spv`) |
| c12 | Host picks **complete 16-token causal tiles**; `position before this batch` gives chunked prefill; GQA by right-shift of the head index | `qwen35-moe/kernels_attention.asm:1-3,39-52,92-100,120-155` | none | `log2 group size` at `0x198`, `R8 >>= 1` per group step (39-52); mask only on the diagonal tile (120-155) `[code]` | attention - but no byte advantage (3.2) |

---

## 2. Ranked shortlist (max 5)

Ranked by expected ms on the 68.22 ms token x confidence, then by project-level value.
Only #1, #2 and (weakly) #4 touch a token term; #3 and #5 are prefill/TTFT.

### #1 - A K-split GEMV with one documented reduction tree, used by *both* the m=1 and m=64 paths

**Touches:** FFN ctrl j=3, **8.56 ms** for 58.98 MB = **6.6 GB/s** (`docs/autonomous-log.md:7019-7022`).
That is 96 of 104 row-tiled GEMMs dispatched at m=1 into a 128-row x 64-token tile; the grid is
`(rows/128, 1, 1)` = 18 workgroups on a 36-CU part, so half the card is idle and one 64-token
column is live (`rust-engine/src/bin/prefill-chain.rs:1043-1054`, `1290-1301`).

**The method (from them):** one row per CTA, K split across 4 warps, and - the part that matters -
the reduction is an **explicitly fixed tree**: 5 butterfly shuffles to a warp scalar, then a
4-way `(a+b)+(c+d)` in SMEM (`kernels_q4k_sm86.asm:547-548,575-602`). Their own numbers show
this is not free: 1.59x on `4096x12288` but -6.4% on `12288x4096`. Warps-per-row is a
**shape-keyed dispatch decision**, not a better kernel.

**Why it is worth more to us than to them:** we already own the ceiling measurement. The
`INKLING_FAST_FFNCTRL=1` path (`f32_gemv.comp`) runs the four matrices in **0.62 ms/token**
instead of 8.56, but changes accumulation order: QA 8/10, 8/10, 6/10 = 22/30 vs dense 24/30 at 3
seeds, and the same-window 500K A/B is 64-66 -> 56-59 ms (14.5-14.9 -> 16.2-16.7 tok/s)
(`docs/autonomous-log.md:7026-7030`, `7082-7099`). The bit-exact
sequential GEMV is 312/312 exact but 71-72 ms - its dependent `FADD` chain costs more than the
waste it removes. **-7.9 ms is measured and sitting behind one arithmetic-order mismatch.**

**First experiment (GPU, ~1 h):**
1. `INKLING_M1_LOG=all` + `--bench-rpt ffnctrl` on the 16K c0 checkpoint; dump every m<8 dispatch
   with (rows, k, bytes). Confirm the four j=3 ctrl matrices are 96 of the 104 and that they are
   the top-4 by bytes.
2. In `prefill_gemm.comp`, replace the running per-32-group accumulator with the tree
   `((g0+g1)+(g2+g3))+...` over the K groups, behind `TREE=1`; in a new `f32_gemv_tree.comp`,
   compute the same tree with 72 lanes/row (matching the shipped expert GEMV's shape,
   `iq2xxs_gemv_dyn_fast.comp:71-107`) and reduce with the identical order.
3. Gate A: `diffbits == 0` between the tile GEMM at m=1 and the GEMV on a real layer, and
   `diffbits == 0` at m=64 (the tree must not depend on m). Gate B: `--bench-rpt ffnctrl`
   >= 150 GB/s. Gate C: QA 3 seeds >= 24/30 **without** touching the weights.
4. If Gate A cannot be met without changing what the model sees, fall back to the owner decision:
   adopt the tree as the new reference once, re-run the 3-seed suite as the baseline, and land
   `INKLING_FAST_FFNCTRL=1` as default. That is a re-baseline, not a per-kernel exactness proof -
   say so in the log.

### #2 - Fuse SiLU into the gate/up GEMV epilogue (one dispatch, one barrier, one x read)

**Touches:** experts 6.84 ms, of which the audit attributes ~1.0-1.2 ms to expert-visit
dispatches+barriers (1,536 m=4 barriers, 3.7 us each; `docs/autonomous-log.md:7011` gives the
provable subset as 0.25 ms/token at m=1 and 0.62 ms/pass at m=4, so expect the low end).

**The method:** `k_matvec_swiglu_q4_k` computes `silu(dot(Wg[r],x))*dot(Wu[r],x)` per output row,
reads `x` once, writes one row (`q4k/ABI.md:70-85`). Claimed 807.19 GB/s for the fused pair vs
740.61 for the gate alone - 2 matrices for 1.09x the time of 1 `[doc]`.

**Why us:** we ship `ffn_gate_up_exps.weight` as one 2304-row tensor (gate|up,
`prefill-chain.rs:1322`) and then run `situ_rows.comp` as a **separate dispatch + barrier** whose
input is the 2304-wide result. Folding it in removes one dispatch and one barrier per expert
visit (8 experts x 40 layers = 320) and halves the number of output rows the GEMV walks.

**First experiment (GPU, ~2 h):** add `iq2xxs_gemv_swiglu.comp` = the shipped 512-thread,
112-row/WG kernel (`shaders/iq2xxs_gemv_dyn_fast.comp:65-113`) with `row1 = row0 + hidden`
computed in the same pass and the **exact** `situ_rows.comp` formula applied before the store.
Gate A: `diffbits == 0` vs GU-GEMM + `situ_rows` on layer 7 x 8 experts (the harness exists:
`ffn-lut-bench`, and it already diffs raw f32 bits, `docs/weight-path.md:193-195`).
Gate B: `--bench-rpt experts` delta; expectation **-0.3 to -1.2 ms**, no GB/s loss (bytes
unchanged). Cheap, low risk, bit-exactable.

### #3 - Bucket tokens to resident experts, then one grouped GEMM (replaces per-chunk weight packing)

**Touches: prefill only** (0 ms on the decode token). Project-level value: the cold-500K run is
capacity + prefill wall-clock (`docs/500k-feasibility.md:71-99`: 88,064/500,010 tokens in 8,504 s,
marginal 19.5 -> 6.73 tok/s from 2K to 88K), and this is the only method in the repo that changes
the *shape* of MoE prefill rather than tuning it.

**The method:** two passes. (i) `k_bucket_slots` bins routed (token, expert) pairs with
`VOTE.ANY`+`POPC`, no atomics and no sort, one warp per expert, fixed 512-slot slab, and skips a
whole (warp, expert) pair with one uniform branch (`grouped_prefill.inc:2-58`, *"WARP-UNIFORM
skip (~88%!)"*). (ii) one grouped GEMM per projection with `grid=(rows/64, n_expert,
ceil(max_tokens_per_expert/64))`, per-expert count read **from VRAM**, empty CTAs exiting
immediately (`grouped_prefill.inc:309-325,377-394`), epilogue mode selects gate / `silu(g)*up` /
weighted-down (`397-501`). No indirect dispatch, no host readback, no per-chunk copy of expert
weights.

**The evidence that this is our exact situation:** their *baseline* for the 9.8x is labelled
`indexed_expert_prefill` and is **flat**: pp128 494.72 / pp512 467.11 `[raw]` (`evidence.json`).
Flat vs batch is the signature of "gather the experts' weights per token block", which is
literally our `ensure_top8` (`prefill-chain.rs:1674-1694`: read the 8 experts' rows out of the
GGUF, repack, upload, then GEMM). The grouped path is 4,582.34 / 4,565.85 / 4,575.33 at pp512
`[raw]`.

**First experiment (GPU, ~half day):**
1. Instrument `ensure_top8`: count calls, the `used` list length, and bytes per chunk, then print
   MB/token at chunk = 64, 512 and 16384. The formula is `union * 2.04 MB * 40 layers / chunk`
   (2.04 MB = gu 1.36 MB + dn 0.68 MB per expert); the union is 8 at chunk=64 and saturates at
   128 for a 16K chunk, i.e. **10.2 / 1.3 / 0.64 MB per token**. Compare that against the token's
   13.2 GB (0.077% / 0.01% / 0.005%) and against the measured prefill rate. If the packing is
   already amortised at the shipped chunk, this item is prefill-neutral and only buys the staging
   headroom in step 4 - say so and drop it.
2. Implement the bin pass in GLSL: `subgroupBallot` is available on gfx10 via
   `GL_KHR_shader_subgroup_ballot`; per-expert base = prefix over a 128-entry counter array in
   LDS; no atomics needed if one warp owns one expert (same as theirs).
3. One grouped IQ2 GEMM, grid `(rows/128, n_expert, tiles)`, `cnt` read from the bin buffer,
   `if (tile*T >= cnt) return;` at the top.
4. Gate: bit-exact logits on a 4K prefix with expert-major-then-token order fixed (write the order
   down; their `sorted_tok` order *is* the contract), then tok/s at 16K/64K vs the current path.
   Do **not** expect this to fix 500K: 7.85 GiB weights + 4.45 GiB q4 KV = 12.3 GiB against 10 GB
   (`docs/500k-feasibility.md:60-66`). It buys speed and it buys *staging* (one expert slab
   resident instead of eight), not capacity.

### #4 - A no-codebook affine block format at <=1.35x IQ2's bytes (evidence first, then maybe a build)

**Touches:** weights - dense/loop 20.42 + experts 6.84. **Confidence: low.** This is the one item
where their number is a *datum* rather than a method, and it is the datum our own `weight-path.md`
section 2c was missing.

State of our evidence: the shipped IQ2_XXS GEMV does **3 dependent loads per 8 values**
(weight word, `uvec2` grid, sign byte) and 129 instructions per 16 FMAs
(`docs/weight-path.md:338-352`); suppressing the grid gather and the smem `x` reads takes the
**hot** rate from 155 to **403-453 GB/s** (`weight-path.md:381-391`); but every variant converges
to **116-138 GB/s cold** (180 MB sweep, > 96 MB Infinity Cache), and the LUT that removes 16 of 46
decode ops is 30% *slower* (`weight-path.md:361-374`). Section 2c therefore says: *"a tile with a
16-entry LUT and no codebook would still remove the dependent load, so its effective rate may
approach the stream more than IQ2's 43% - specified, not built."*

Their datum: a **4.5 bpw, no-codebook, affine** block (`w = d*sc*q - dmin*m`, one 128-bit load per
32 weights) sustains **740.61-820.16 GB/s of a 936 GB/s part = 79-88% of peak** on a *decode* GEMV,
and the 1.59x 4w/1w split comes from the schedule, not the format (`README.md:105-114`). That is
the first measurement I have seen of a packed affine GEMV at ~80% of peak, i.e. the bound section
2c guessed at.

**Why it is still not a shoo-in:** 4.5 bpw is 2.19x our 2.06 bpw. Worked projection, *stated as an
assumption*: at their 79% of our 312.5 GB/s stream (247 GB/s) a 2.75-bit affine tile (1.34x bytes)
would take the GU read from 7.89 ms to 0.945*1.34/247 = **5.1 ms** (-2.8 ms); at 3.0 bits (1.46x)
it is 5.6 ms (-2.3 ms); if the cold-path 116-138 GB/s applies instead, it is a **wash or a loss**.
So the format is only indicated if the cold gap is a *format* problem, which is not yet separated
from a *request-concurrency* problem.

**First experiment (CPU-only, ~1 h, no GPU):**
1. Extend the op-count table in `docs/weight-path.md:338-352` with a 2.75-bit affine variant
   (3-bit codes, one 128-bit load per 42 values, 6-bit packed scales a la Q4_K's `scales[12]`,
   `q4k/ABI.md:9`) and a 1.34x byte factor. Write the exact dequant identity and the
   `dot = d*sc*sum(q*x)` hoist (their `acc += d*(sc0*dot_lo+sc1*dot_hi) - dmin*(m0*sum_x_lo+m1*sum_x_hi)`,
   `kernels_q4k_sm86.asm:398-404`) into the same note.
2. Decide from one GPU measurement, not from theory: run `vk-bench`'s pure `uvec4` stream and the
   shipped GEMV **in the same submit, 128 experts (180 MB, cold)**, and compare. If the stream is
   >= 280 GB/s cold while the GEMV is 130, the gap is concurrency (apply c10's 224 KB budget:
   shrink rows/WG until the grid covers 36 CUs at >= 2 WG/CU) and **the format change is not
   needed**. If the stream is also ~140 cold, the memory path is the limit and no format helps.
   Only if the stream is fast *and* the concurrency is already saturated does c9/c10 become the
   next representation.

### #5 - Token-granular radix prefix cache (COW, in-page divergence, touched-page LRU)

**Touches: nothing on the decode token.** TTFT / multi-turn only, and **capacity-capped** at our
target: a 500K prefix *is* the 5.12 GB KV, so it only pays if a whole 500K document is reused
verbatim and the ~8 GB of headroom is spent on nothing else. Worth having for repeated short
prompts and for a server; not worth ranking above the token.

**The method, and the one idea in it that is not in llama.cpp:** the radix edge spans
**1..16 tokens and ends at or before a page boundary**, and *"the backing physical page contains
the entire prefix within that page; multiple sibling suffixes can therefore diverge inside the
same logical page"* (`radix.inc:1-3`). So sharing is token-granular while allocation stays
page-granular - it removes the up-to-(page-1)-tokens recompute that page-granular prefix caches
pay, and `sb_match` still takes exactly one ref per logical page across split edges
(`radix.inc:296-369`). Eviction is leaf-only, refcount-guarded, and keyed on a touched clock per
page so that trimming a cold suffix cannot evict a hot page shared by several edges
(`radix.inc:55-64,112-190`). `sb_clone` gives COW for a branching slot (`scheduler_abi.inc:22-27`).

**First experiment (no code):** arithmetic + trace, not a build.
1. From `docs/chat-500k.md`, take the actual reuse pattern: how many tokens are shared between
   consecutive requests, and does the shared prefix fit beside the live context?
   16 GB - 4.75 GB bank - 2.81 GB dense = ~8 GB of headroom, i.e. ~780K KV tokens at 10.2 KB/token
   - a 500K prefix (5.12 GB) *just* fits if nothing else does. That is the only regime where it pays.
2. If the trace shows a repeated >= 8K prefix, prototype `sb_match`+`sb_publish` in Rust over the
   existing block table and measure TTFT on a 16K session with two questions over one document.
   Gate: identical logits, TTFT -(shared tokens)/prefill_rate.

---

## 3. What does **not** transfer, and the exact reason

**3.1 Already implemented here (zero delta, do not rebuild).**
`k_matvec_*_indexed` (their "zero-CPU-roundtrip MoE", `q4k/ABI.md:131-148`) maps to our
`slot_lookup.comp` + `expert_gather.comp` + *"No host round-trip per layer"*
(`serve-500k.rs:7-12`). `k_moe_router_topk_256` (`kernels_moe.asm:161-230`) maps to
`router_top8_rows.spv`. Fused `[gate|up]` tensor maps to `ffn_gate_up_exps.weight`
(`prefill-chain.rs:1322`) - the *SiLU fusion* (#2) is the only missing part.
`k_matvec_q6_k`/`k_grouped_q6` map to our Q6_K GEMMs (`prefill_gemm_q6k.spv`).

**3.2 Their KV and attention have nothing for our largest term.** Their cache is flat FP16,
`max_keys` contiguous, no block table, no quantisation, no prefix reuse in the GPU path
(`kernels_attention.asm:1-3,92-100` - offsets are computed from `q0 + tok*stride`, there is no
indirection). At 500K that is 3.2x our q4 bytes and ~31,250 barriers on the critical CTA vs our
2,104/token. Their one adjacent idea - stage a KV tile once in SMEM and consume it for both
Q*K and P*V, 1 barrier per tile - is our `--fused` path, already measured at -4.6 ms and
**QA 20/30 vs dense 24/30 at 3 seeds** (`docs/autonomous-log.md:7082-7099`). That result is about
*that* fused kernel with *that* score plane; the 72 B cell (bit-exact, -2.2 ms,
`docs/attn-bytes-audit.md:367-380`) is still the untested combination, and it does not come from
this repo.

**3.3 `swizzle_xy` / L2 weight reuse: moot at our matrix sizes.** `q4k/ABI.md:119` offers a CTA
order swap "for L2 weight reuse" and it *is* implemented (`kernels_q4k_prefill_sm86.asm:227,422-434`).
Our matrices are 2304x2304x0.2575 B = **1.37 MB** (gu) and 0.68 MB (dn), against 96 MB of
Infinity Cache. The whole W is L2-resident after the first token tile of a 16K chunk, so
re-streaming it 256 times costs L2 bandwidth, not DRAM. No flag, no win.

**3.4 Their format is 2.2x our bytes.** Q4_K 144 B/256 w = 4.5 bpw, Q6_K 210 B/256 w = 6.56 bpw
(`q4k/ABI.md:6-18`); our IQ2_XXS is 0.2575 B/w. Their format choice is forced by 24 GB VRAM and a
3.6 GB model; ours by 10 GB and an 8.49 GB file. Only the *rate* datum transfers (#4).

**3.5 Their measurements do not cover our regime, in either direction.**
- Decode is measured after **one** prompt token (`BENCHMARKS.md:7`), so every TG number is at
  context 65-129 and their KV read is a few MB - three orders below our 5.12 GB.
- Prefill is `pp128/pp512`; the 32K runs report position and recall, not tok/s
  (`BENCHMARKS.md:54-64`).
- "Native PP ... omits the output projection" (`BENCHMARKS.md:7`) - their PP is not end-to-end.
- The 9.8x is a **self-comparison** (their own earlier per-expert path), not vs CUDA. The final
  4,575.33 is only 12.8% above the CUDA median (`BENCHMARKS.md:22`). Both statements are in the
  doc; only the second should be quoted as "vs llama.cpp".
- The GEMV bandwidth table is a 3090 (936 GB/s peak, 24 GB). 740/936 = 79% of peak says their
  kernel is good; it says nothing about a 320 GB/s part with a 96 MB IC.

**3.6 Things that look like methods and are just their hardware.** `MUFU.EX2/RCP` softmax
(`kernels_attention.asm:145-200`), the XOR SMEM swizzle, the 256-byte kernel alignment,
`S_Q4K_PAD_256`, the `cbuf0` offsets, the `DEPENDENT_QMD0` chaining, the bare-metal boot. Also
`k_matvec_q4_k`'s `add_res` flag and `k_gemm`'s `ldY` - useful in their graph, and our graph
already fuses those adds into the epilogue (`scatter_add_rows.comp`).

**3.7 One correction to the repo's own prose.** `dense/README.md:36` says the 2-stage pipeline
keeps "288 bytes/warp in flight"; `kernels_q4k_sm86.asm:311` says 945 KB total. The arithmetic
checks (40 warps/SM x 82 SM x 288 B = 944,640 B, about 1.0 us at 936 GB/s), so the number is real -
it is a design budget, not a measurement, and it is the most reusable thing in the file.

---

## 4. What I could not verify, and where the code and the docs disagree

- **No performance number was reproduced.** CPU-only session, no NVIDIA GPU, no build. Every
  `[doc]`/`[raw]` performance figure is their artifact; I verified the *instruction sequence* that
  is claimed to produce it, not the rate.
- **The 9.8x is real as an artifact** but unlabelled as to *when* the two paths were measured:
  `evidence.json` holds `indexed_expert_prefill.pp512 = [472.54, 467.11, 465.96]` and
  `benchmarks."Qwen3-30B-A3B-Q4_K_M.gguf".pp512 = [4582.34, 4565.85, 4575.33]`, three runs each,
  but nothing records the commit or the day of the first set. Treat as "same host, same model,
  different dispatch strategy; date unknown".
- **The 209.3 TG128 figure** (`BENCHMARKS.md:17`) is **not** in the `evidence.json` I fetched; the
  `tg128` arrays there are unlabelled by model in my grep. Quote the PP512 pair (which is in the
  artifact) and treat the TG numbers as doc-only.
- **Their `k_flash256_half` grid mapping** (`kernels_attention.asm:24-52`) is partly opaque: the Q
  buffer appears to be `[head][256][qwidth]` and the value channel panel comes from `CTAID_Z*64`.
  I did not decode the full QKV layout, and it does not matter because the kernel's cache is flat
  FP16 (3.2).
- **`q4k/README.md:70` claims 31/31 parity vs an FP64 reference** with `max_abs` up to
  `0.000122` for Q6_K `_4w` and `0.0997...0.1308` for the HMMA GEMM at B=16..512. That is a
  *relative* L2 of 3e-4 - fine for a kernel test, **not** a bit-exact gate, and not comparable to
  our `diffbits == 0` culture. Do not cite it as exactness evidence.
- **Our own `docs/autonomous-log.md:4013-4018`** ("FFN 114 GB/s is the dequant") is superseded by
  `docs/weight-path.md:372-374` ("removing decode instructions made it slower ... the dequant
  arithmetic is not the binding term"). Anyone acting on this report should use the later
  conclusion; that is why #4 is a *diagnostic*, not a format build.

## 5. Reproduction

```
# read set (raw, main @ cb3d23c)
https://raw.githubusercontent.com/alesha-pro/llm.asm/main/00-engine/kernels/sm86/dense/q4k/kernels_q4k_sm86.asm
https://raw.githubusercontent.com/alesha-pro/llm.asm/main/00-engine/kernels/sm86/multi-arch/grouped_prefill.inc
https://raw.githubusercontent.com/alesha-pro/llm.asm/main/00-engine/kernels/sm86/multi-arch/moe_graph.inc
https://raw.githubusercontent.com/alesha-pro/llm.asm/main/00-engine/kernels/sm86/multi-arch/evidence.json
https://raw.githubusercontent.com/alesha-pro/llm.asm/main/00-engine/runtime/scheduler/radix.inc
https://raw.githubusercontent.com/alesha-pro/llm.asm/main/00-engine/kernels/sm86/qwen35-moe/kernels_attention.asm
https://raw.githubusercontent.com/alesha-pro/llm.asm/main/shared/ctxshift.asm
https://raw.githubusercontent.com/alesha-pro/llm.asm/main/scripts/export_weights.py
```

Our side: `rust-engine/src/bin/prefill-chain.rs:1043-1054,1290-1301,1674-1694`,
`rust-engine/shaders/{scatter_add_rows,iq2xxs_gemv_dyn_fast,situ_rows,prefill_gemm_iq2xxs}.comp`,
`docs/weight-path.md:190-240,338-410`, `docs/autonomous-log.md:3996-4020,7019-7022`,
`docs/attn-bytes-audit.md:320-345,367-380`, `docs/500k-feasibility.md:60-99`.

**Next action if this report is picked up cold:** run #1 step 1 (`INKLING_M1_LOG=all`) - it is
read-only, answers whether the 96 m=1 GEMMs are still the top-4 by bytes in the current tree, and
its output decides whether #1 is still worth 8 ms.
