# Inkling 2 Mini 500K on RX 6700: master handoff

Last updated: 2026-11-27 (evening). This file is the single-read handoff. It records
what is measured, what was rejected, the current Rust engine, and the exact next gates.

## 0. Read this first

- Goal: 500,000-token cold prompt + 256 generated tokens, 40 tok/s decode, on one
  **RX 6700 10 GB / i7-8700 6C12T / 16 GB RAM / PCIe 3.0** Windows box.
- Best verified long-context result: **128K cold, 19.76 tok/s decode** (llama.cpp b12810).
- 500K cold with llama.cpp: **failed at 88,064 / 500,010 tokens (17.6%)** by Vulkan device
  loss after a shared-memory spill.
- 500K cold with Strata RDNA2: fits and answers, but only **8-10 tok/s**.
- 40 tok/s at 500K is **not yet measured end-to-end**. The real q4 attention is measured
  at **17.5-18.1 ms**; the corrected expert set is **0.453 GB per visit / 7.25 GB total**,
  and the loop is **6 prelude + 3x12 core + 6 postlude**, so **0.920 GB experts/token**.
  Exact dense-KV read traffic is **7.466 GB/token**; at 255 GB/s that is **29.3 ms = 34.2
  tok/s ceiling**. Global cross-pass KV sharing cuts **storage** to ~2.26 GB, but every visit
  still reads K/V: **8 global visits x 576 MB = 4.608 GB/token**, so read traffic stays
  **7.466 GB/token**. The 32K decode +2.3% (not the +16% a read-halving would give) confirms
  it. **50 requires reducing reads, not slots.** Two-queue overlap is **negative**
  (concurrent = serial); the measured dense-KV kernel floor is ~33.8 ms / 29.6 tok/s.
  The llama.cpp 500K run fails at **251,904/500,010 (50.4%)** with a flat-memory device
  hang after 9.68 h. But **chunked prefill works**: **corrected 500K prefill = 151.7 min /
  54.9 tok/s, 8.63 GB** (see 0a2). Any prefill number above ~1,820 tokens measured before
  M6 is invalid. All 48 visits cos 1.0. **Real 500K decode: 0.218 tok/s** (128K: 0.413).
  Output is a coherent continuation, not instruction-following.
  Early exit is rejected (+72.8% PPL), the novel KV codec failed the 2%
  gate, llama.cpp spec is 0.136x, and loop reuse is illegal.
- Do not claim 40/50 tok/s. The end-to-end 500K run exists and measures **0.218 tok/s**.

## 0a2. CRITICAL CORRECTION: grid-tail bug invalidated prefill above ~1,820 tokens

Eight elementwise shaders (`fill_zero`, `add`, `sigmoid_mul`, `gather_rows`,
`scatter_add_rows`, `situ_rows`, `add_rows`, `control_apply_inv`) used
`gl_GlobalInvocationID.x` with a 2D grid capped at 65,535 workgroups. Above m ~ 1,820 the
tail tokens were never processed. Fixed with the 2D workgroup index; the 2K last-token MoE
moved from cos 0.936 to **cos 1.0**.

**Every prefill result measured at m > ~1,820 before M6 is invalid**: the 24-layer 16K
449 tok/s, the 48-visit 16K 261 tok/s, and the 16K/32K/64K/128K ladder
261 / 240.4 / 184.5 / 157.2. The 16-token validations sit below the cap and remain valid.

Re-measured and corrected: **500K prefill 9,103.3 s = 151.7 min = 54.9 tok/s**, device
8.63 GB, ring boundary 2.05e-5 cos 1.0, final 16-token check 0 top-8 mismatches (worst
1.477e-2). The other rungs must be re-run before they are quoted.

Corrected 500K decode, 256 tokens on the real 499,995-token prompt: **0.218 tok/s**,
p50 4.537 s / p95 5.044 s, device 3.96 GB, peak working set 2,668 MB. Coherent
War-and-Peace continuation with real entities, but it continues the novel instead of
following the summary instruction. 128K decode on the same path: **0.413 tok/s**.

The 0.218 is **architectural, not physical**: 48 visits per token, ~1 GB/token of top-8
expert PCIe streaming, host-side grouping 48x per token, and the prefill attention kernel
instead of graph48's one-command-buffer fast-attention decode. The same engine already runs
38.423 tok/s on the 1-key graph.

**Superseded same day: integrated decode = 3.13 tok/s (14.4x).** All four causes were
attacked in `serve-500k` (commit `6f8eb58`):

- graph48 `attn_fast` + `attn_fast_combine` ported into the 48-slot decode, one command
  buffer per token. A/B at 114,688 tokens: **1.75 -> 4.38 tok/s (2.50x)**; 16K fast vs slow
  cos 1.000000000, max_abs 6.890e-5. Full 499,995: **3.13 tok/s, 320 ms/token, p50 319 ms**.
- top-8 grouping on the GPU (`slot_lookup`, `expert_gather`); host recording **0.9-1.0
  ms/token**, no router download.
- 4 GiB hot-expert bank: 3.35 GB static pin + 16 LRU slots/layer = 4.29 GB; greedy 500K
  **98.2-98.8% hit**, **11.0-16.6 MB/token** cold (gate 25 MB); sampled 0.7/0.9 only 93.3%
  hit / **60.7 MB/token** because the 32K-trace pin does not cover sampled routing.
- per-layer union: not a separate cache; the bank stores each expert once, so the three
  passes re-read VRAM but never the host.

Device **8.27 GB** (gate 9.5). Two real bugs fixed: the gu GEMV must read the
RMS-normalised `dfn`, and the Q2_0 down bank must use graph48's 20-byte layout (payload at
byte 2). Dynamic FFN now matches the validated prefill path at cos 1.0, max_abs 3.8e-6.

**The gate is not met: 3.13 vs 25 tok/s.** Localised: `attn_fast` issues one
`subgroupClusteredAdd` per key = **96M reductions/token** (8 global visits x 24 heads x
499,995), which runs at ~20 GB/s and costs **~260 ms of the 320 ms token**. The 48-slot
visit graph is the other ~60 ms. 25 tok/s needs a **reduction-free two-pass attention
(~20 ms)** plus **graph48-style visit fusion (~20 ms)**; neither is in this binary.

**Two-pass attention (`a80f7c5`): 260 -> 44.8 ms, decode 4.05 tok/s.** Per visit at
499,995 keys: `attn_scores` 1.32 ms (one thread per (kv-head, key), 3 Q-head scores per
80 B q4 key), `attn_stats` 0.32 + reduce 0.09 + sink, `attn_vsum` 3.78 (2 kv x 8192-key
chunks, 2 dims/thread), reduce 0.10. Correctness `fast2 vs fast1` max_abs 5.186e-5,
**cos 1.000000000**.

**Visit profile (`--bench-vseg`) killed the obvious hypothesis.** The 48-slot path already
submitted **44.4 dispatches and 37.6 barriers per visit**, essentially graph48's 43 and 35,
inside a single command buffer. Dispatch count was never the problem. `--bench-mats` found
it: the visit was running the **prefill GEMM shader as a 1-row GEMV** for q/k/v/rel/sink/gate
at **312-354 us (16 GB/s)**, and the router at **404 us**, where graph48's warp GEMVs do the
same dots in **12-42 us** and **5.3 us**.

**Ported graph48's GEMVs (`add9952`) -> 8.84 tok/s, p50 102 ms.** Visits 250 -> 129.7 ms in
the split harness; global 8.69 -> 7.62 ms, SWA 4.23-4.80 -> 1.49-1.94 ms (SWA moved onto the
two-pass kernels over its linearised 1024-key window). Dense GEMV vs old path, 16
comparisons on identical buffers: **max_abs <= 7e-6, cos >= 0.999999991**; SWA max_abs
9.5e-6, cos 1.000000002.

**V sum was latency-bound, not bandwidth-bound (`71417e9`).** Pass A streams the same 80
B/key at 121 GB/s; the V sum ran 42 GB/s with two dependent loads per key. 8-key unroll
(16 loads in flight): **3.78 -> 1.50 ms**. One visit 3.26 ms, **8 visits 26.1 ms**.
Accumulation order unchanged; 16K A/B max_abs 1.788e-5, cos 1.000000000.

**Current measured decode: 10.98 tok/s, p50 80 ms, p95 85 ms** (3 questions x 256 tokens),
device 8.31 GB. That is 50x the first real 500K decode.

**Top-k V sum rejected by measurement, not assumption.** The 500K softmax is **not sparse**:
18/24 heads have 180K-500K keys above 1e-6 weight, top 64K keys hold only 17-73% of the
mass, and 1-1e-7 needs all 245 blocks. An exact top-k cannot hold cos >= 0.99999. (The
pq88w read-side selector is a different trade: 4.82% output error at 23% union.)

**Current measured decode: 11.55 tok/s, p50 76 ms, p95 78 ms** (5 GiB bank, 30 slots,
cold 12.8-18.7 MB/token, device 9.39 GB of 9.88). That is 53x the first real 500K decode.

**Fold-stats-into-pass-A (`serve-500k`):** one 256-key block per workgroup now emits scores
and the block max/sumexp together, so the 2048-key stats pass and its 48 MB score re-read
are gone. One visit 3.26 -> 3.16 ms, 8 visits 26.1 -> 25.3 ms (gate 23 missed by 2.3),
cos 1.000000000. A shared-memory race surfaced and was fixed (threads overwrote `sm[0]` as
the block max while others still read it; sumexp inflated 200x, cos 0.9386).

**Two optimizations were measured and NOT built, correctly:**
- Fusing ffnnorm+router+top-8 is worth **at most 0.8 ms/token**. Repeating the router block
  5x per visit moved p50 81.3 -> 84.3 ms = +16 us per block for 3 dispatches + 3 barriers.
  The 20 ms ablation delta was the dependency chain, not fusion headroom.
- The whole dispatch floor is **2112 dispatches x ~5 us = ~10 ms**. Full pre/post fusion is
  therefore **~5-7 ms, not 30**. The visits' ~45 ms is not launch overhead.

**Phase table (`--bench-rpt`, slope method, 48 visits, real 499,995 checkpoint).** Baseline
78.1 ms. Repeat one phase N times in-graph, read the (N=5 - N=1)/4 slope:

| phase | occ/tok | us/occ | ms/token |
|---|---:|---:|---:|
| global attention | 8 | 3024 | **24.2** |
| **ctrl (pass>0)** | **24** | **492** | **11.8** |
| gate/up (8 experts) | 48 | 100.9 | 4.8 |
| down | 48 | 64.7 | 3.1 |
| q GEMV (Q6_K 3072x2304) | 48 | 58.5 | 2.8 |
| gate GEMV | 48 | 60.1 | 2.9 |
| O GEMV | 48 | 39.7 | 1.9 |
| SWA attention | 40 | 53.0 | 2.1 |
| k / v / rel / sink | 48 | 13.9 / 11.8 / 5.9 / 1.3 | 0.67 / 0.57 / 0.29 / 0.06 |
| router block | 48 | 15.6 | 0.75 |
| norms | 64 | 13.5 | 0.86 |
| lookup / append / hist | 48 | 9.0 / 7.1 / 3.5 | 0.43 / 0.34 / 0.17 |
| situ, wsum, mix, sigmul+conv+add | 48 | <=2.3 each | <0.12 each |

Sum ~75 ms against the 76 ms p50. The projection slopes overstate their token share because
the six GEMVs run back-to-back with no barrier and overlap; everything else is serial.

**Two of my own hypotheses were wrong and are corrected here:**
- Attention is NOT at 120 GB/s and NOT interleaved. K and V are already separate planes
  (`Attn2::new` binds the score pipe to `lcache`, V pipe to `vcache`). **NKV=8**, so a visit
  reads 8 x 500K x 80 B of K plus the same of V = **640 MB in 3.16 ms = 202 GB/s of 255**.
  The floor at peak is 2.5 ms/visit = **20.1 ms**, so attention can never go below ~20 ms
  dense. The old 368 MB/visit and 120 GB/s figures were wrong.
- The 40 SWA visits cost **2.1 ms total**, not 60 ms. The old 1.5 ms/visit number is void.

**Where the 40 ms actually has to come from.** Attention 24.2 (floor 20.1) + ctrl 11.8 +
projections 9.0 + FFN bank 8.1 + copies/barriers ~9 + head ~6 + O 1.9 + SWA 2.1 + rest 2.7.

**Sparse KV is worth ~-18 ms, and my earlier "5-8 ms" was wrong by 8x.** The 2.02 ms
selector scan already covers **all eight visits** (`read-selector.md:268`; `sparse-kv.md`
independently gives 9.05 ms for q2 over 8 visits) — I had multiplied it by 8. Corrected:
pq88w at 23% union = **2.02 scan + 4.16 gather = 6.18 ms vs 25.3 dense**. The 34 GB/s
measured gather is now the entire risk on an 18 ms prize.

**ctrl fixed: 11.8 -> 2.62 ms, decode 13.30 tok/s, p50 65 ms (`bd18671`).** Each
`record_ctrl` is 8 dispatches / 6 barriers / 1 copy, 32 calls per token. The four
**F32 MatGpu projections** (`down_cur` 64x2304, `down_msg` 64x2304, `gain` 2304x64,
`forget` 2304x64) were the **prefill GEMM tiled for 64 tokens, run at m=1 in ONE workgroup,
50-70 us each instead of ~2**. Moved onto `dense_mat`/`f32_gemv` (one WG per row, the dot
already A/B'd at max_abs 3.9e-6): ctrl **492 -> 27 us per pass>0 visit**. Decode
**13.26 / 13.31 / 13.30 tok/s, p50 65 ms, p95 67 ms**, cold 16-20 MB/token.

**The recurring bug class: the prefill GEMM called at m=1.** Three separate wins came from
it — q/k/v/rel/sink/gate (312-354 us), the router (404 us), and now the four ctrl
projections (50-70 us each). Any `MatGpu`/prefill-GEMM call site on the decode path must be
audited; the symptom is always ~1 workgroup doing a 1-row GEMM.

**Projections are already at the machine rate.** q 58.5 / gate 60.1 / O 39.7 us are
graph48's own `q6_k_gemv`/`q8_0_gemv` kernels; graph48's 42/40/33 us were hot-cache bench
numbers. In-graph each matrix is re-read per visit and layers 6-17 are visited three times:
**~1.5 GB/token of dense weights at ~200 GB/s = 7.5 ms**, matching the measured 9.0.
Re-porting cannot help; only **sharing the projections across the three passes** (~4-5 ms).
Copies are 1195/token at ~2.8 us = **3.3 ms**, not the 9 ms the ablation suggested.

**Remaining 65 ms:** attention 25.3 (202 GB/s of 255, floor 20.1), projections 9 (dense
traffic), FFN 8.1, copies 3.3, O 1.9, head ~6. Next measured levers are cross-pass
projection sharing (~4-5 ms) and the compressed-KV selector cost (16.2 ms), not porting.

**The honest 50 ceiling at 500K (`4d31591`, `docs/lever-audit.md`).** Summing the measured
floors: attention 18.07 + ctrl 2.62 + FFN 4.55 + projections 5.88 + copies 2.0 + head 0.44 +
O 1.33 + SWA 2.1 + 1.5 = **38.5 ms = 26.0 tok/s dense**, and **26.6 ms = 37.6 tok/s with
sparse KV**. Weights alone are 10.5 ms at 255 GB/s, so the absolute asymptote at 100%
bandwidth and zero latency is 28.6 ms / 35 tok/s. 50 tok/s would need 20.4 ms of tail phases
to fit in 13.8 ms. **50 tok/s is not reachable at 500K on this card with this model.** The
only 50+ path is the **1-pass distilled student** (3.76 GB -> 68 tok/s), which is training,
not inference.

**Cross-pass projection sharing is ILLEGAL - deleted from the plan.** Each pass does reset
`cur = X6`, but `control()` rewrites every Q/K/V/FFN input as
`x - tanh(Wf z)*x + tanh(Wg z)*m` with `m = mix(bank, Y_{p-1}, msg_query)`. Different
message per pass -> different z, gain, forget, x' -> all six GEMVs see a different input. The
64-wide gate does not save it. The 1.5 GB/token of dense traffic stays 1.5 GB/token.

**Prefill is 93% attention.** Fit on `run69`: `T = 29.8 s/chunk + 1.113 s per Mtoken of
history`, R^2 0.953 (last ten chunks 1.100, R^2 0.9999). Attention is **141 of the 151.7
min**; the FLOP lower bound (8 visits = 1.229e16 FLOP at 1.795 TFLOP/s = 114 min) forces
75-93%. Attention is running at **~15% of the card's FP32 peak**, so a 2x kernel
efficiency saves **57-71 min** -> 81-95 min. This is now the largest user-facing lever,
bigger than any decode work.

**KV padding is free bytes:** the engine reads 160 B/key/visit (two 80 B planes) =
**5.0 bits/value, not 2.5**; 8 B of each 80 B is pure padding. **10% of KV bytes are free
and exact.**

## 0b. CRITICAL CORRECTION: the experts are mixed-type

The earlier "IQ1_S gate/up + Q2_0 down, 5.48 GB, 0.34 GB active" was wrong. The GGUF
stores six expert quant types, layer by layer (dynamic quant). Measured from the tensor
offsets (`results/raw/gguf-tensors.txt`):

| Path | Type | Layers | Total | Active (8/128) |
|---|---|---:|---:|---:|
| gate/up | IQ1_S (19) | 6 | 796.3 MB | 49.8 MB |
| gate/up | IQ2_XXS (16) | 7 | 1,226.2 MB | 76.6 MB |
| gate/up | IQ2_XS (17) | 6 | 1,178.5 MB | 73.7 MB |
| gate/up | IQ2_S (22) | 5 | 1,088.2 MB | 68.0 MB |
| down | Q2_0 (42) | 17 | 1,624.4 MB | 101.5 MB |
| down | NVFP4 (40) | 7 | 1,337.7 MB | 83.6 MB |
| **all experts** | | **24** | **7.251 GB** | **0.453 GB** |

The dense/non-expert read per token is ~1.05 GB: attention 0.587 GB, output head
0.246 GB, loop/other 0.155 GB, ffn/router 0.058 GB. The token embedding is a row lookup,
not a full read.

Consequences:

- Only the IQ1_S (6 layers), Q2_0 (17 layers), IQ2_XXS (7), IQ2_XS (6) and IQ2_S (5)
  kernels exist. NVFP4 (7 down layers) has no kernel yet.
- Measured expert kernels: IQ1_S 57.1 GB/s, Q2_0 83.9, IQ2_XXS 125.0, IQ2_XS 117.7,
  IQ2_S 88.8. The five measured types cover 0.373 GB active and take ~4.1 ms;
  NVFP4 adds ~0.08 GB (~0.7 ms estimate). Full expert path ~4.8 ms.
- A 3 GB expert cache covers 3/7.25 = 41%, not 55%; cold experts are ~0.27 GB, not 0.154.
  A 4.2 GB cache covers 58%, cold ~0.19 GB.
- Fit with a 4.2 GB cache: 4.608 KV + 1.05 dense + 4.2 cache + 0.5 workspace = 10.36 GB,
  inside 10 GiB (10.74 GB). Cold 0.19 GB = ~15 ms over PCIe.
- Exact per-token traffic is **7.466 GB** (0c), not 6.11 or 7.21; at 255 GB/s that is
  **29.3 ms = 34.2 tok/s ceiling**. The measured kernel floor is **33.8 ms = 29.6 tok/s**.
  **40 is not reachable serially.** It needs sparse KV or early exit; llama.cpp spec is parked.
- No 40 claim until one of those is measured end-to-end.

## 0c. Loop shape: 6 prelude + 3x12 core + 6 postlude (not 2x24)

The GGUF metadata is `loop.start=6`, `loop.end=18`, `loop.count=3`. Cache slots =
24 + 2*12 = 48. The core layers 6-17 run **three times**; prelude 0-5 and postlude 18-23
run **once**. The 48-visit total is why the earlier notes read it as 2x24.

Exact per-token traffic (`results/raw/loop-bytes.txt`, `scripts/loop_bytes.py`):

| Component | MB/token |
|---|---:|
| Attention weights (3x core + 1x outer) | 1,246.1 |
| Experts, 8/128 active | 920.4 |
| FFN dense / router | 57.1 |
| Loop control (F32) | 341.1 |
| Output head | 246.1 |
| **Weights total** | **2,810.7** |
| KV q4 at 500K (8 global + SWA) | 4,655.2 |
| **Total** | **7,465.9** |

At the measured 255 GB/s attention rate: **29.28 ms = 34.16 tok/s ceiling**.

No cross-pass weight reuse is legal. For pass p>0, `bank` is the input to layer 12 and
`bank_out` is the output of layer 17; `mix` gates every Q/K/V/FFN input of every layer in
pass p+1. `Y_p` is a cut vertex: pass 1 layer 6 cannot start before pass 0 layer 17
finishes. A per-layer wavefront is impossible. Weight-only reuse of one core pass would
save 690 MB/token but is illegal. Cache reuse is also impossible: reuse distance is 11
core visits and 1.2-1.8 GB of traffic vs an 80 MB Infinity Cache.

Legal loop-aware win: **visit-aware expert placement**. Pin the 3x-read core experts
(3.74 GB) and stream only the 1x-read prelude/postlude experts. Cold traffic drops from
~0.39-0.41 GB/token to **0.17-0.19 GB/token** at the same VRAM budget.

Other levers: F16 loop-control tensors save 170 MB/token (precision tradeoff, not
automatic); early exit after pass 1 removes 1.84 GB/token including its KV slots, but is
quality-gated and unmeasured.

Measured floor: **33.8 ms = 29.6 tok/s** (attention 17.54 + experts 9.25 + dense ~7).
40 is not supported. 50 needs sparse KV or early exit; llama.cpp spec is parked.

## 0d. Sparse KV: real gate, not the 8 ms win

Real layer 5 at 128K (129,152 keys, 3,072 query-head pairs, prelude-only dump):

| Method | Mass | Attention-output relerr |
|---|---:|---:|
| per-head exact top 25% | **91.4%** | **2.07%** (cos 0.9996) |
| shared 25%, q2 selection (byte-feasible) | 74.7% | **5.65%** (worst 21%) |
| shared 25%, 1-bit | 70.0% | 6.72% |
| Quest page 64 bounds | 49.3% | 11.5% |
| bias-only top 25% | 32% | - |
| last-1024 window | 10% | - |

4K was misleading: qk-only mass at 128K is diffuse (90% needs 86,018 keys); the
concentration comes from the learned relative-position bias. DuoAttention/streaming heads
are not supported by this model.

Speed (measured): 500K q2 search 1.131 ms/layer (144 MB, 127 GB/s) = 9.05 ms/8 visits;
full top-256 chain 1.393 ms/layer = 11.14 ms/8. 128K real top-256 0.602 ms/layer =
4.81 ms/8. **<=8 ms at 500K is not met.** Shared 25% is ~13.4 ms/8 at measured rates;
per-head 25% ~15 ms; 50% shared ~17 ms with 2.5% error. The per-block 32-candidate cap
gives top-256 recall 0.036 on real data; a global-threshold selector is required.

**Read-side correction (real 128K dump, 3,072 query-head pairs).** The 58% union was the
independent-set value; measured GQA union at per-head 25% is **49.36%** (flat 49.2-49.4%
across 8K-129K windows). Per-head exact 25%: own-set 2.07%, **union-softmax 1.22%**,
**2.275 GB/token**. A byte-feasible 2-bit selector at **10% per head**: **4.44% mean / 24.4%
worst, 23.06% union = 1.063 GB/token** (4.3x fewer KV bytes). Per-KV-head allocation at a
3% target: **32.39% union, 2.99% mean, worst 18.1%**. Shared 25% q2 is 5.65%.

Time is **scan-bound**: q2 scan 9.05 ms/8 visits. Attention at 10% = 13.24 ms (KV 4.17 +
scan 9.05) vs 18.07 dense; 25% = 17.99 (a wash); 5% allocation = 12.73. On the 33.8 ms
floor: ~33.9 tok/s at 10%, ~29.2 at 25%, ~34.5 at the 5% allocation; an optimistic 1-bit
5% = 9.48 ms -> ~38.9. **50 needs attention <=3.75 ms, i.e. a union near 20% and a
near-free scan.** The union gather and per-head global top-k are unbuilt; the measured
one-workgroup gather probe read 34 GB/s — that was a LATENCY measurement, not bandwidth. At real density with real parallelism the gather is **90 GB/s** (2026-11-30, 11.34% union, interleaved in-place), 40% of the 227 GB/s streaming rate, so 13.24 ms was pessimistic and the sparse pipeline measures ~8.7 ms-bound projection.

**Selector solved (pq88w), 2026-11-29.** 8 B/key **query-whitened product quantisation**:
decode each K in the metric the score actually uses, `k~ = Sigma^(1/2) k`, `q~ =
Sigma^(-1/2) q` (per-KV-head Jacobi, 64 KB/head), then 8x8-bit PQ on the centred `k~`.
Same 23.05% union (1.063 GB) as q2-10% but **4.82% mean error** (q2: 4.44%) and **scan
9.05 -> 2.02 ms**. Held-out (fit on even queries, scored on odd) 4.76% / 23.24%: not a fit
artifact. Attention falls **13.24 -> 6.18 ms**; on the 16.25 ms floor that is **~44.6
tok/s projected**, and f=15% (3.32% error) is 7.92 ms / ~41.4. Whitening is worth 1.68
points at equal bytes. 4 B/key fails the gate (6.80% at f=10). Ruled out: coarse->exact q4
rerank (q4 K is 72 B/key, 18x the sketch), block means (recall 0.31-0.39), 1-bit sign
sketch, Hadamard rotation, additive 4+4-bit. 50 still needs attention <=3.35 ms; the two
remaining levers are scan throughput (127 -> 250 GB/s, 2.02 -> ~1.0 ms) and the measured
32K head candidate list (-2.26 ms), which together project ~19.2 ms / ~52 tok/s.

## 0e. Early exit rejected on quality

`--override-kv inkling2_loop.loop.count=int:2` works: 36 visits, KV drops 25%, decode
**+34%** (4K 33.41 -> 44.82 tok/s; 32K 30.41 -> 40.76; prompt 67.63 -> 90.63). But quality
fails hard: 4K perplexity **8.3848 -> 14.4907 (+72.8%)**; 1K 3.3329 -> 7.4916 (+124.8%);
generation degenerates into repetition. A count=4 control is also bad (14.0961, +68.1%),
so 3 passes is the trained fixed point, not a convergence curve. Closed.

Even if quality had held, count=2 is 5,609 MB/token = 45.5 tok/s at the 255 GB/s ceiling,
or ~39-40 scaled from the 33.8 ms floor. Early exit alone was never 50.

## 0f. Novel KV codec rejected; global KV sharing is the only architecture win

Gate: <=2% attention-output error at <=72 B/key (2x fewer than q4 K+V = 144 B/key),
per-head worst case. Real layer 5, 128K, 3,072 query-head pairs:

- Bias-first: the learned bias clamps at tap 1024 for **128,001 of 129,025 keys**, so it
  cannot rank the tail. Bias-only is 32.1% mass / 18.45% error; top-256 is hopeless.
- Shared exact 25%: **4.83% mean / 45.7% worst** at 90.3 B/key; q2 shared **5.58% / 37.0%**
  at 72.5 B/key. Per-head exact 25% is 2.03% mean but **16.9% worst** and ~83.5 B/key
  (1.72x, not 2x).
- Low-rank KV: rank-64 PCA residuals are 34.9% (K), 33.5% (V); r64 is **18.0% mean /
  92.6% worst** at 132.5 B/key. Random projections are worse. The 128-dim output is not
  low-rank even with held-out bases.
- Attention-output-aware hybrid (exact top-25% + K16/V16 tail): **2.90% mean / 22.7% worst**
  at 68.5 B/key. The V tail alone can reach 1.07% mean, but the tail partition function is
  overestimated by 7-15% and the worst head stays ~13%.

No kernel; the representation is not sufficient. The one architecture win is **cross-pass
global KV sharing**: PPL **8.9100 vs 8.3848 (+6.3%)**, global KV 8 -> 4 visits, ~4.6 ->
2.3 GB at 500K, total ~5.1 GB/token -> 50 tok/s at 255 GB/s if it holds at 32K/500K.

## 0g. Global cross-pass KV sharing: 32K win, 500K still fails

The global-only patch is validated and committed. It shares the two global core layers (11,
17) across pass 1/2, while SWA keeps all 40 visits:

- Cache slots 48 -> 44; global cache layers 8 -> 4.
- 32K KV: 380.25 -> 218.25 MiB (global 324 -> 162).
- PPL: 8.3848 -> 8.9100 (**+6.27%**, 16,384 tokens); 8.5989 -> 9.1488 (**+6.39%**, 28,672).
- 32K decode: 30.44 -> 31.14 tok/s (+2.3%); temp 1.0 29.46 -> 30.16; coherent.

**500K does not complete.** The clean ub128 run reached **251,904 / 500,010 tokens
(50.4%)** in 34,846 s (9.68 h) at 7.24 tok/s cumulative, then failed with
`device fault on Vulkan0: No fault detected` -> device lost, immediately after a graph
reallocation. Memory was flat for the final 7 hours: adapter 9,174.0 MiB dedicated,
1,412.4 shared, 2,200.5 available RAM, page file 2,983 MiB (delta -496). No creep, no
host pressure. It is 2.05x the ub256 progress (122,880) and 2.86x the old 88,064 wall.

The ub64 pivot cuts compute to 755.92 dev / 184.97 host and frees 3,112.5 MiB, but measures
**22.24 tok/s vs 27.20 at 10,240 tokens (-18.2%)**, projecting **~37 h to 500K**, past the
1,800-minute budget; stopped at 10,240 tokens. There are now two independent walls: a
flat-memory device hang at ~10 h, and a 30-37 h best-case prefill. A straight rerun is
expected to hang or time out.

**Asymmetric KV precision does not recover the +6.3%:** k8v4 8.9048, k4v8 8.8957, k5v4
8.9027, k5v5 8.8991, k8v8 8.886 vs q4/q4 8.9100 and unshared 8.3848. The quality cost is
the sharing approximation, not KV quantization. q8q8 also exceeds the 3.0 GB KV gate.

**Prefill GEMM is solved, and it is not the wall.** `prefill_gemm.comp` (128 rows x 64
tokens, dequant tile once, 4x8 micro-tile) reaches 4.1-4.9 TFLOP/s and is 7-27x faster
than per-token GEMV at M=256: Q8_0 9.3x, Q6_K 27.1x, q4_0 7.0x, IQ1_S 8.1x. The full
500K weight matmul projects to **898-939 s = 15.0-15.6 min**.

But matmul is **1.3%** of the observed ub128 **138.3 ms/token**. The other ~136 ms is
attention/KV/routing/launch/host. The ub128 cumulative projection is 1,152 min (fits the
1,800-min budget), but the slowing tail projects 1,943 min (1.08x over); ub64 is ~37 h
(1.23x over). The two remaining walls are **prefill attention/non-matmul** and the
**flat-memory device hang at ~10 h**.

**Prefill attention passes the gate.** Batched causal flash attention over the q4 KV at
500K: M=256 is **876 ms/layer, 1.795 TFLOP/s, 8 global layers = 114 min** (M=128 133 min,
M=64 216 min). Correctness: 8.6e-8 to 1.4e-7 vs CPU/decode, cos 1.0. Attention is
**compute-bound, not KV-bandwidth-bound** (8.8 GiB/s issued, 2.9 GiB/s unique).

Full 500K prefill budget: matmul 15.0-15.6 + global attention 113-114 + SWA 2.3 + KV build
0.3 = **~131 min, 7.3% of the 1,800-min budget**. The gap is the non-attention per-token
path and the ~10 h device hang.

Proposed plan: 16K-token chunked prefill, append-only KV checkpoints (84 MB/chunk with 4
shared global slots), one pre-allocated ~4.4 GB arena, expert streaming, one command
buffer per chunk, GPU router. A device loss costs one chunk (~4 min), not the run.

**Chunked prefill prototype works.** 16,384 real tokens through real `blk.5` weights:
**954.0 ms = 17,173 tok/s** for one global layer (attention 728.4 ms, 2.265 TFLOP/s;
projections 156.6 ms). Eight global layers extrapolate to **2,147 tok/s**; 24 physical
layers to **716 tok/s**. Correctness: every stage 1.3-2.6e-6 vs f64 CPU; q4 KV **0/163,840
bytes differ**.

Checkpoint: one slot 21.02 MB, four shared global slots **84.09 MB**; save 238.3 ms,
reload 208.3 ms; the next 16K chunk runs directly on the reloaded buffers (2,256.1 ms =
7,262 tok/s), first 8 queries vs f64 over the actual 32K cache 1.68e-5 relative. KV
append-only.

500K budget at the measured 1.77 TFLOP/s: global attention 115.7 + matmul 15.3 + SWA 2.3
+ KV 0.3 = **133.6 min (1.02x the 131-min budget)**. Per-query R/sink costs ~2.5%.

Two edges found: (1) one attention dispatch covering all 256 query blocks at 32K keys
(~4.9 TFLOP) causes a TDR; split into 64-block submits (~0.5 s each). (2) A dynamic global
`rq` read in the key loop costs 2.6x at 500K; staging the workgroup's 64 R rows in 4 KiB
shared restores 1.77 TFLOP/s. Remaining M2 work is host wiring: per-layer tensor types,
attention-input depth mix, and 48 per-visit KV/conv slots.

**SWA fixed; multi-layer prefill is real.** The GPU window was correct. The failures were
(1) a f64 reference bug that paired windowed scores with the wrong V indices, and (2) a
batched window-copy path that started at the block-minimum window, ignored `q0` on chunk 1,
and could underflow past `nkeys[b]`. All fixed in `attn_window.comp` / `window_copy.comp`.

Corrected 16K chunk results (attention sublayer only, pass-0, FFN/MoE excluded):

| Chain | chunk 0 | chunk 1 (32K prefix) |
|---|---:|---:|
| 4 layers 0-3 | **1,576.5 ms = 10,393 tok/s** | 1,605.2 ms = 10,207 tok/s |
| 24 pass-0 layers | **11,799.3 ms = 1,389 tok/s** | 17,196.1 ms = 953 tok/s |

SWA layer-0 boundary vs f64: q0=0 1.43e-6; 512 1.00e-5; 1024 1.24e-5; 8192 9.54e-6;
16376 7.15e-6; chunk 1 @16384 1.05e-5, all cos 1.0. Checkpoint: 4 slots 84.09 MB
(624 ms write / 205 ms reload); 24 slots 504.57 MB (3.84 s / 1.24 s). All 24 layer types
and depth mix run; attention self-checks 1.9-4.8e-6. Seven downstream stage diffs from
1-2 q4 byte flips remain (worst 9.4e-2), quantization sensitivity, not wiring.

Next: FFN/MoE and the 48-visit order; then the 500K chunked run.

**FFN/MoE works for 4 layers.** GPU router top-8 (selection sigmoid+bias, unbiased weights,
per-expert scales), grouped experts (~1024 tokens/expert at 16K), gather -> prefill GEMM
with `w_base` offset -> SiTU -> Q2_0 down -> scatter with `eff_w`. Validation: top-8 ids
exact, eff_w 4e-10, IQ1_S cos 1.0, SiTU 1.67e-6, Q2_0 cos 1.0.

4-layer full MoE, 16K: **3,644.7 ms = 4,495 tok/s** (chunk 1 4,469; GPU sum 3,599.6).
Attention-only was 1,576.5 ms; MoE adds ~2.0 s (55% of layer time). Checkpoint slots
21.05 MB (FFN conv history included), 4 slots 84.21 MB, 634 ms write / 222 ms reload.

**Exact 24-layer edge:** layer 4's FFN is IQ2_XXS gate/up (type 16) + NVFP4 down (type 40);
those prefill GEMM variants are not ported. The 48-visit order also needs loop control and
48 per-visit slots. No 500K projection from the 4-layer result.

## 0h. 1M context budget

KV at 1,048,576 tokens, 4 global slots (2 shared + 2 outer), 40 SWA:

| Mode | Total KV | Verdict |
|---|---:|---|
| q4/q4 llama | 4,653 MiB | - |
| q4/q4 engine-padded | **5,170 MiB** | fits |
| q8/q8 shared only | **6,701 MiB** | fits |
| q8/q8 uniform | 8,789 MiB | over |

Engine 1M budget: KV 5,170 + dense 931.6 + embd 234.7 + staging 476.8 + workspace 286.1 =
**7,099.2 MiB of 10,240**, leaving **2,628.8 MiB** expert cache after a 512 MiB reserve.
q8-shared is 9,147.2 MiB, leaving only ~581 MiB cache; uniform q8 is 995 MiB over the card.

Checkpoints: q4 80 MiB/chunk x 64 = 5.37 GB; q8-shared 112 MiB/chunk = 7.52 GB. A device
loss costs one 16K chunk.

llama.cpp at 1M is over by **1,265.8 MiB dedicated / 2,304.4 MiB GPU-visible** at best
(ub64/ncmoe8); no ncmoe/ub placement closes it. All experts resident is 14,014.6 MiB,
3,774.6 MiB over.

Time: component budget 9.11 h, measured full path **40.3 h flat / ~68 h at the 500K late
marginal**, over the 1,800-min ceiling; the 48-visit non-attention path is unmeasured. The
500K device hang at 9.68 h is unresolved; checkpoints make it resumable, not fixed.

**1M is capacity-feasible in the chunked engine, not time-feasible. 500K remains the target.**

**Arena plan for a 16K chunk at 500K:** 4,400 MiB cap, 4,349.4 used (dense 723.2 + core
experts 7-17 3,472.9 + stream/checkpoint rings/head tile), 50.6 slack. KV 2,495.1 MiB
(44 slots: 4 global at 500,010 keys 2,441.5 + 40 SWA 50.0 + conv state 3.7). Device total
**7,691.1 MiB = 81.55% of the 9,431 MiB ceiling**, **1,739.9 MiB headroom**.

Expert streaming: resident all dense + core experts 7-17; stream prelude 0-5, layer 6 x3,
postlude 18-23 = **4,201.9 MiB/chunk (4.406 GB)** at 12.7 GB/s = **346.9 ms/chunk**, 1.56%
of the 22.27 s expert GEMM. A 2x8-expert ring is 49.4 MiB; required 0.893 GB/s vs 12.7 GB/s
(14.2x margin). Single-queue serialization adds only 0.35 s/chunk.

llama.cpp's smallest measured global allocation (ncmoe8/ub64, 10,136.9 MiB) is **705.9 MiB
over the engine ceiling**; ncmoe14 is 3,317 MiB over the card. A single 4.4 GB pool holding
everything is 3,291.1 MiB short; splitting KV/states out is the design that has **zero
shortfall**.

## 0i. Expert cache and prefetch

316 clean decode tokens, 30 host-layer visits/token (layers 0-13, core 6-13 three times):

- Reuse distance p50 **245 MiB**, p90 **1,172 MiB**; 81.5% of repeats within 4 tokens,
  36.5% within the same token.
- Per-layer top-64 experts cover **95.4%** of requests (91.5-97.7%). A 4 GiB cache covers
  ~58% of weights but **~96% of requests**.
- Predictors are weak: prev-visit 53.9%, prev-token 47.1%, prev-layer 49.1%, union 60.1%;
  exact set match <1%. On actual misses only 24-30% are predicted; full-set prefetch
  raises PCIe bytes ~75% to cut the demand path ~25%.
- Recommended 4 GiB layout: 3.5 GiB static pin (visit-weighted popularity) + 448 MiB LRU
  + 64 MiB stage. Replay: **16.4 MB/token, 1.3 ms** at 12.7 GB/s; static 4 GiB 32 MB/2.5 ms;
  LRU 22.6 MB/1.8 ms.
- Do **not** pin all 3x core: all-core costs 96.6 MB/token / 7.6 ms; value-density gives
  897 core + 701 outer entries at 3.5 GiB and 16-32 MB cold.
- Serial estimate **35.1 ms = 28.5 tok/s** from the 33.8 ms floor + 1.3 ms PCIe. This is a
  model, not a run. 4 GiB/500K fit is 10.50 GB against the 10.74 GB card.

**Full 24-layer MoE and true 48-visit prefill are real.** IQ2_XXS/XS/S gate/up and NVFP4
down now run with real per-expert `w_base`; standalone cos 1.0, SiTU <=2e-5. Three layout
bugs fixed (IQ2_XS/S scale groups 4-7, NVFP4 nibble half, IQ3_XXS push size 20->24).

24 pass-0 layers, full MoE, 16K: top-8 ids **0 mismatches**, attention <1e-5, worst stage
<=2e-3 except the known blk.3 q4 cluster; **36,476.8 ms = 449 tok/s** (GPU 25,225.4), chunk
1 398. Attention-only was 1,389/953.

True 48 visits, 16K: prelude 0-5, core x3, postlude 18-23, 48 slots, block banks, full
control path. 16-token check: **all 48 visits cos 1.0, 0 id mismatches**, worst 1.477e-2
(blk.3 q4 cluster). **62,718.3 ms = 261 tok/s** (GPU 51,430.2), 8.40 GB; 1.72x the 24-layer
pass-0 wall.

The 48-slot checkpoint and the fit kernels are now implemented. **The ladder below was
measured with the grid-tail bug (0a2) and is INVALID above ~1,820 tokens — do not quote
it.** Only the 500K rung has been re-measured: **151.7 min / 54.9 tok/s**. SWA ring 55.7 MB;
global 11/17 share 8 -> 4 slots; KV 2.62 GB; checkpoint 2,619 MB at 500K.

**500K chunked prefill completed** (`2745a86`). True 48 visits, full MoE, 48-slot
checkpoint, SWA ring (55.7 MB), global 11/17 sharing (8 -> 4 slots), KV 2.62 GB:

| Context | Wall | tok/s | Device |
|---:|---:|---:|---:|
| 16K | 62.78 s | ~~261.0~~ invalid | 6.61 GB |
| 32K | 136.29 s | ~~240.4~~ invalid | 6.61 GB |
| 64K | 355.29 s | ~~184.5~~ invalid | 6.78 GB |
| 128K | 834.05 s | ~~157.2~~ invalid | 6.74 GB |
| **500K** | **9,103.3 s = 151.7 min** | **54.9** (corrected) | **8.63 GB** |

The pre-M6 500K row read 148.4 min / 56.2 tok/s; the grid-tail fix (0a2) moved it to
**151.7 min / 54.9 tok/s**. The four smaller rungs must be re-run before use.

500K GPU sum 8,504.84 s, checkpoint writes excluded. Final 16-token check on this exact
path: all 48 visits cos 1.0, 0 top-8 id mismatches, worst 1.477e-2 (known blk.3 q4 cluster).
The 500K wall is 1.41x the 105-min projection; late chunks grow 300 -> 433 s. Fixed a 128K
device-lost from over-long attention dispatches (constant-work submits) and a token-embedding
row overrun past the 201K vocab.

Caveat: the timing run wraps the token stream, so it is a **max-context timing run, not a
coherent 500K document**. Decode at 500K is still unmeasured.

M6 real-prompt run (in progress): War and Peace tokenized to **499,995 tokens** (starts at
"The Project Gutenberg EBook..." and ends with the appended instruction), saved as
`fixtures/prompt-500k.ids` with SHA-256; prefill accepts `--ids` and wraps only past the
vocab, not the document. **512 spare KV positions** (`--max-keys 500507`) so 256 decode
steps can append after the 499,995 prefill. The decode path is built in `target-m6`: m=1
48 visits, top-8 expert streaming, IQ4_XS head, softcap/argmax, per-token conv shift,
checkpoint loading. Fixed a cross-chunk 11/17 conv-history edge (K/V history from pass 0,
post/FFN from pass 2). Real prefill running; first real decode pending.

**500K quality harness built.** Five facts at 5/25/50/75/95% depth, 18 questions
(single-needle, numeric, entity, multi-hop, hard distractors, document anchors), coherence
prompts, scoring, and a GPU guard. Probe: 500,313 tokens + 256 = 500,569, `--max-keys
500736`; same-facts baselines 129,737 (128K) and 32,857 (32K).

Landed diagnostic on the old `run58` decode (pre-tail-fix): **FAIL** — 250 words, unique
ratio 0.024, 6-gram repeated 236x, ending "Cha Cha Cha...". The corrected `run69` prefill
was still running. The 128K 19.76 run is treated as a speed/settings reference, not a
quality baseline, because it did not answer these questions.

## 0j. 100 tok/s requires a smaller/1-pass model

100 tok/s = **2,550 MB/token at 255 GB/s** or **3,120 MB at 312**. Current traffic is
**7,466 MB** (weights 2,811 + KV 4,655), so 100 needs a **2.93x cut**. Dense q4 KV for the
four global visits is 2,304 MB = 90% of the 255 budget: **100 is a KV problem first**.

Expert pruning is a **fit win, not a bandwidth win**: a token still reads 8 experts, so
bytes/token stay 920 MB; only top-6 cuts it to 690 MB. Pruning the coldest 50% removes
3,640 MB of store at 3.51% selection loss and makes 500K all-resident at 9.82 GB, but buys
only ~1 tok/s by deleting the cold path.

Head: 246 MB; a 32K candidate list is 40.1 MB and saves 2.26 ms at 91 GB/s (38.4 -> 42.1 on
the current graph), only 0.8 ms on the 100 path.

Loop: the 3-pass fixed point is trained; 2-pass is +72.8% PPL, 4-pass +68.1%. A 1-pass
same-width student reads **1,430 MB** (1,224 with 32K head), 2.63B token-active params, and
tops out at **72.3 tok/s** with four global layers and dense KV.

Modeled 100+ configurations: 1-pass + 32K head + 5% 1-bit selector = **104.8/115.4 tok/s**
(at 255/312); + top-6 = 110.0/120.6; or 2 global layers + dense KV = 106.2/129.9. Training:
20-100B tokens on 8-16 H100s, **$1.5k-18k raw / $5k-25k with overhead**; local is 605
GPU-days on a card that cannot hold the model.

Sharp negative: 25% sparse KV halves bytes but is a **time wash** (17.99 vs 18.07 ms at 8
visits) because the q2 scan costs what the read saves. **The selector's cost, not its
sparsity, gates 100.**

## 1. Hardware and model

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 6700 10 GB, 320 GB/s, gfx1030 (RDNA2), no matrix cores |
| CPU | Intel i7-8700, 6 cores / 12 threads, AVX2, no AVX-512 |
| RAM | 16 GB DDR4, Windows 11 |
| Link | PCIe 3.0 x16; measured pinned upload **12.7 GB/s** |
| Model | Inkling 2 Mini UD-IQ2_XXS GGUF, 8,486,237,632 bytes (7.90 GiB) |
| Architecture | `inkling2_loop`, 24 physical layers, 48 visits |
| Attention | 24 Q heads / 8 KV heads; 4 full-attention physical layers (one per 6-layer block), 20 SWA physical layers, window 1024; loop visits each block twice, so **8 global-attention visits + 40 SWA visits** |
| Experts | 128 per layer, 8 active; **mixed**: IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S gate/up, Q2_0 / NVFP4 down (see 0b) |
| Context | 1,048,576 trained; 744 tensors |
| Build | llama.cpp b12810, commit `ca123ba76` |

Expert bytes: see section 0b. The uniform IQ1_S/Q2_0 assumption and its 5.48 GB /
0.34 GB numbers are superseded.

## 2. Verified llama.cpp ladder

| Context | KV | Prompt tokens | Prefill tok/s | Decode tok/s | p50 / p95 ms | Adapter / WS MiB | Page-file | Status |
|---:|---|---:|---:|---:|---|---|---|
| 4K | f16 | 3,843 | 164.0 | 25.0 | 39.22 / 39.44 | 9,173 / 8,865 | 0 | PASS |
| 4K | q4_0 | 3,843 | 173.9 | 36.8 | - | - | - | PASS |
| 4K | q8_0 | 3,843 | 173.1 | 37.6 | - | - | - | PASS |
| 32K | q8_0 | 32,554 | 23.62 | 19.76 | 50.28 / 50.93 | 9,443 / 8,933 | -8 | PASS |
| 32K | q4_0 | 32,554 | 25.11 | 22.57 | 43.82 / 44.30 | 9,502 / 8,915 | -57 | PASS |
| 32K | f16 | 32,554 | 70.80 | 5.54 | 180.06 / 181.24 | 9,480 / 9,284 | -2 | PASS |
| 64K | q4_0 | 64,526 | 20.52 | 20.84 | 47.69 / 48.30 | 9,567 / 9,557 | -28 | PASS |
| **128K** | **q4_0, ncmoe6** | **129,434** | **24.63** | **19.76** | **50.08 / 51.53** | **9,112 / 8,460** | **+13** | **PASS** |
| 128K | q4_0, ncmoe2 | 104,448 / 129,434 | 16.04 | - | - | 9,423 / 9,335 | +47 | FAIL device lost |
| 500K | q4_0, ncmoe14 | 88,064 / 500,010 | 10.36 avg | - | - | 9,411 / 9,930 | +250 | FAIL device lost |

128K pass: `cold-128k-q4-ub256-ncmoe6`, KV 1,188 + 56 MiB, compute 493 MiB, 14
splits, `cache_n=0`, `truncated=false`, coherent summary output.

500K failure: shared GPU memory 4,120 MiB, available RAM 155 MiB, hard faults 53,171/s,
`vk::Queue::submit: ErrorDeviceLost`, 17.6% complete, marginal prefill 6.73 tok/s.

Track G controls (uncontended, 128 generated tokens):

| Config | 4K decode | 32K decode | 32K GPU proc / adapter | 32K free min |
|---|---:|---:|---:|---:|
| all-GPU (`ncmoe 0`) | **38.39** | **31.86** | 8,564 / 9,394 MiB | 416 MiB |
| `ncmoe 6` baseline | 28.12 | 26.09 | 7,319 / 8,148 MiB | 926 MiB |
| baseline + `--cache-ram 0` | 27.89 | 26.07 | same | same |
| baseline + `--parallel 1` | 28.24 | 26.04 | same | same |
| manual outer experts CPU (`-ot`) | 22.42 | 21.03 | 5,420 / 6,249 MiB | 2,468 MiB |

`--cache-ram 0` and `--parallel 1` are neutral; manual core pinning loses ~20%. All-GPU
wins at 4K/32K but cannot fit 128K (projected 9,381 MiB vs 9,426 free; ~50 MiB free at
load). b12810 is 16 commits behind master; no relevant RDNA2 Vulkan fix, so no rebuild.
The 128K `ncmoe6` 19.76 tok/s baseline stands; no 128K rerun or 500K attempt.

## 3. 500K allocation matrix (llama.cpp)

| ncmoe | Compute MiB | Splits | Adapter MiB | Shared MiB | Total MiB |
|---:|---:|---:|---:|---:|---:|
| 0 | 818 | 2 | 9,626 | 5,283 | 14,909 |
| 4 | 864 | 10 | 9,049 | 5,054 | 14,103 |
| 6 | 1,196 | 14 | 9,488 | 4,377 | 13,865 |
| 8 | 1,363 | 26 | 9,366 | 4,176 | 13,542 |
| 10 | 2,082 | 38 | 9,481 | 4,069 | 13,550 |
| 12 | 2,730 | 50 | 9,100 | 4,442 | 13,542 |
| 14 | 3,246 | 62 | 9,408 | 4,133 | 13,541 |

The working set is ~13.5 GiB at every placement; the card is 10 GiB. The 3,246 MiB at
ncmoe14 is CPU-expert staging, not the dense mask: stock all-GPU 500K is also 818 MiB /
2 splits. Moving experts only shifts bytes between adapter and shared memory.

## 4. Engines and paths tested

| Path | Result | Verdict |
|---|---|---|
| llama.cpp b12810 | 4K 37.4; 128K 19.76; 500K fails capacity | best verified, capacity wall |
| Compact-bias PR #32898 on b12810 | identical compute; ncmoe14 decode 8.3 vs 13.7 stock | rejected |
| Post-#32898 master | defaults all experts CPU; 7 tok/s; `-ot` PCIe copies 1.4-3.1 | rejected |
| Chunked mask f08810c | 4K 96.4/17.7 vs 173.9/36.8; 500K allocation OOM 9.39 GB | rejected |
| TurboQuant KV | Atomic b10269 cannot load `inkling2_loop` | incompatible |
| DSpark spec decode | 48.4% acceptance; 30.54 vs 38.53 all-GPU; 11.68 vs 13.70 ncmoe14 | negative on prose |
| ngram decoders | 0 drafts generated | neutral |
| 4 GiB MoE cache, all experts host | 12.58 tok/s at 4K (+25%) | insufficient; CPU path |
| Strata RDNA2 SQ-10 | 500K 8.2-8.7 plain, 12.0/9.3 drafted; 4K 10.3 decode/73 prefill | fits, too slow |
| Strata RDNA2 IQ2_XXS | 4K 97 prefill / 8.0 decode; 8.23 GB RAM experts, draft off | rejected |

Strata 4K client-side 57.8 tok/s was a stream-buffering artifact; the server timings are
10.3. Strata RDNA2 is slower than llama.cpp on this 10 GB card.

## 5. Why the Rust engine is the remaining path

Measured GPU kernels (Rust + Vulkan, `ash` 0.38, glslc):

| Kernel | Effective bandwidth | 500K cost |
|---|---:|---:|
| q4 GEMV (simple) | **187 GB/s** | reference |
| IQ1_S dequant GEMV (v2) | **57.1 GB/s** | type-19 active 0.050 GB = **0.9 ms** |
| IQ2_XXS dequant GEMV | **125.0 GB/s** | type-16 active 0.077 GB = **0.61 ms** |
| IQ2_XS dequant GEMV | **117.7 GB/s** | type-17 active 0.074 GB = **0.63 ms** |
| IQ2_S dequant GEMV | **88.8 GB/s** | type-22 active 0.068 GB = **0.77 ms** |
| Q2_0 dequant GEMV | **83.9 GB/s** | type-42 active 0.102 GB = **1.2 ms** |
| NVFP4 dequant GEMV | not implemented | type-40 active 0.084 GB = ~0.7 ms |
| q4 KV **attention** (softmax, 500K) | **255 GB/s** | 4.608 GB = **18.1 ms** |
| q4 KV sequential stream | **311.5 GB/s** | reference ceiling |
| Pinned PCIe upload | **12.7 GB/s** | 0.19 GB cold = **15 ms** |

The attention kernel passes: CPU-vs-GPU max error 1.03e-6 on 1K keys, 2.04e-4 on the
full 500K head, 10 barriered repeats. The 18.1 ms is real attention, not the stream proxy.
The IQ2 kernels pass a CPU reference at 1.8-2.4e-4 and were checked against llama.cpp's
own dequantize_row_iq2_* on real GGUF row-0 bytes.

Measured expert bytes cover 0.373 GB per pass and take ~4.1 ms; NVFP4 adds ~0.08 GB per
pass. With the two-pass visit (0c) the expert path is ~0.906 GB and ~8-9.6 ms. The dense
~1.7 GB/token at 187-300 GB/s is ~8 ms (estimate; not measured).

Serial floor: 18.1 + 9.6 + 8 = **~35.7 ms = ~28 tok/s**. This cannot reach 40.

The byte-overlap ceiling is total VRAM bytes: 4.608 KV + 0.906 experts + 1.7 dense =
7.21 GB. At the measured 255 GB/s attention rate that is **28.3 ms = 35.3 tok/s**. At the
312 GB/s stream ceiling it is 23.1 ms = 43.3 tok/s, but 40 needs 288 GB/s aggregate,
above the measured 272 GB/s q4-key pattern ceiling. **Two-queue concurrency was measured
and is negative**: attention 17.54 ms + experts 9.25 ms = 27.07 ms concurrent vs 27.01
ms serial. Concurrency cannot create bandwidth on this setup. The measured kernel floor
is **33.8 ms = 29.6 tok/s** (best interleave 33.0 ms = 30.3).

Fit with a 4.2 GB hot expert cache: 4.608 KV + 1.05 dense + 4.2 cache + 0.5 workspace =
**10.36 GB**, inside the 10 GiB (10.74 GB) card. Cold experts 0.453 x (1 - 4.2/7.25) =
**0.19 GB/token**.

Caveats: IQ2/NVFP4 kernels missing; overlap unmeasured; graph/launch overhead not
included; no end-to-end 500K run.

## 6. Rust engine layout and commands

```
C:\Users\kiash\inkling-500k\rust-engine
  Cargo.toml
  src/main.rs              GGUF parser / dump
  src/gguf.rs              fast GGUF reader (4.6 ms open)
  src/gpu.rs               shared Vulkan helpers
  src/bin/budget.rs        500K cache/overlap budget
  src/bin/vk-bench.rs      Vulkan kernel benchmarks
  src/bin/layer-test.rs    real blk.0 MoE path vs CPU
  src/bin/layer-attn.rs    real blk.0 attention + full layer
  tools/dequant-ref.c      llama.cpp dequant reference harness
  shaders/q4_gemv.comp     q4 MoE GEMV (187 GB/s)
  shaders/iq1s_gemv.comp   IQ1_S dequant GEMV (57 GB/s)
  shaders/q2_0_gemv.comp   Q2_0 dequant GEMV (83 GB/s)
  shaders/attn_q4.comp     one-pass q4 KV attention (18.1 ms at 500K)
  shaders/attn_combine.comp split-K combine
  shaders/stream.comp      sequential q4 KV stream (311.5 GB/s)
  target/release/...
```

## 6b. Engine graph status (Track E)

The engine now runs real GGUF layers, not just kernels:

| Milestone | Result |
|---|---|
| blk.0 MoE (embd, norms, router top-8, IQ1_S gate/up, per-expert scale, SiTU, Q2_0 down, route sum) | **2.0e-6** final vs f64 CPU |
| blk.0 attention (Q6_K Q, Q8_0 K/V/O/R, BF16 sink, clips, V RMS, token-0 conv, rel-bias, q4 KV, one-key attention, gate, post-conv) | **2.86e-6** |
| Complete blk.0 layer (attention + depth mix + MoE + post-conv + residual) | **1.43e-6**, top-8 exact, 1.06 ms GPU chain |
| q4 KV cache build | **byte-identical** to llama.cpp `quantize_row_q4_0_ref` |
| Q8_0 / Q6_K GEMV | 4.2e-7 / 8.6e-7 on all rows |

Findings: per-expert `.scale` is required on layers 0-19 (ignoring it makes the MoE 1e4x
too large); the GGUF open was 41 s from per-string seeks and is now 4.6 ms; `packHalf2x16`
truncates on this AMD driver, so the q4 scale needs explicit f16 RNE to be byte-exact.

M3 extends the engine to sequences and multiple layers:

| M3 result | Measurement |
|---|---|
| blk.0 SWA, 8 tokens (growing q4 KV, conv state, bias, sink) | attention **1.39e-6**, attn out **7.15e-7**, q4 append 0 mismatches |
| blk.5 global, 8 tokens (separate Q/K/V norms, dynamic conv) | attention **4.77e-6**, attn out **2.29e-5** (rel 3.4e-7) |
| Forced window=4 | passes (1.24e-6), output changes, mask exercised |
| blk.0 -> blk.1 chain (attention depth mix) | final **1.91e-6**, top-8 exact |
| IQ4_XS output head / IQ2_XXS / IQ2_XS / IQ2_S rows | 3.18e-7 / 2.93e-3 / 7.81e-3 / 1.47e-3 (rel ~1e-7) |
| Visit plan | 48 visits, 48 slots, 8 global / 40 SWA; q4 KV 240 MiB at 4K, 4.82 GiB at 500K |
| Sampler stub | greedy, temp, top-k, top-p, seeded draw; self-test passes |

M4 complete (`7528314`, `46315a3`, `a6de1ec`):

| M4 item | Result |
|---|---|
| NVFP4 down, real rows | **2.66e-3**, 45.3 GB/s (0.084 GB active = **1.85 ms**) |
| Q4_K attn_q / Q5_K attn_k | 4.50e-7 / 3.52e-7 |
| IQ3_XXS q (layers 20-22) | 3.37e-7 |
| 4K online-softmax attention | correctness-grade only: 3.665 ms global, 2.434 ms SWA, 1-2 GB/s |
| Full 201024-row IQ4_XS head | 7.75e-7, **40 GiB/s** (0.006 s kernel; ~6 ms/token resident) |
| 4-layer prefix 0-3 | **3.82e-6**, top-8 exact, Q5_K/Q6_K included |

The online 4K attention kernel is for correctness, not speed. The 24-layer 4K run must use
the fast q4 attention kernel for decode, or the 4K graph will be dominated by 3.6 ms per
global layer. The head kernel at 40 GiB/s is also a target (q4 GEMV reaches 187 GB/s).

M5 increments (`e783b84`, `42b8440`): general depth mix over 5 states x 3 queries is
**2.30e-6**; loop control on real blk.6 weights is **2.08e-6** (gate 1.91e-6, down
4.21e-7, gain 1.68e-6, forget 7.28e-7). Q6_K K projections added; layers 0-4 now run
end-to-end at **1.43 / 1.91 / 3.82 / 3.82 / 5.72e-6**.

M6 fast attention (`3acf375`): `attn_fast.comp` + combine, 4 clusters of 32 lanes,
4 keys in flight, bias folded into lane 0, sink in combine, 128-key chunks, q4 cache,
causal/SWA/tau.

| Case | max_abs | Time |
|---|---:|---:|
| 4096 global | 1.53e-8 | **0.252 ms** |
| 4096 SWA-1024 | 1.87e-8 | **0.192 ms** |
| 1024 global | 2.30e-8 | 0.164 ms |
| 8 global | 1.83e-7 | 0.095 ms |

13-19x faster than the 3.665 ms correctness kernel, but still 2-2.5x above the 0.1 ms
target. The cost is per-key q4 dequant plus clustered reduction; next tuning is 8 dims/lane
with 16-lane clusters or vectorized q4 loads. The layer runner is **not yet wired** to the
fast kernel.

M7 24-layer pass-0 (`08b1401`, `f9c83d8`, `8a58327`): all 24 physical layers run in
order 0->23 for one token, top-8 matching at every layer. Worst error at layer 23 is
**36.24e-6** (rel 1.34e-6); layers 0-5 are 1.43-5.72e-6. Per-layer GPU chain is 0.83-1.76
ms; the 19 layers 5-23 sum to 23.33 ms across separate submits, roughly 30 ms for the
full 24-layer pass-0 chain. Host/pipeline overhead across 24 processes dominates. This is
**not** the model's 48-visit order.

M8 (`ce519e1`): pass-1 message mix `mix(bank=[blk5,blk11,blk17], bank_out=blk23,
msg_query)` over 4 states x 4 queries is **2.50e-6** (rel 1.74e-7) on real weights. The
control op remains 2.08e-6.

M9 (`5c8370a`, `0baf231`, `016e15a`, `a775df2`, `c02fa05`, `65c7abf`): the **true
48-visit order runs end-to-end** for one token: prelude 0-5, core 6-17 pass 0/1/2,
postlude 18-23, output mix `[x0,l5,p2_l11,p2_l17,post_l23]`, norm, head, softcap. All 48
visits pass CPU-vs-GPU with top-8 exact; worst layer-out 6.87e-5. Four real bugs fixed:
non-block-start residual join, block-start FFN mix, TRANSFER->COMPUTE barrier, and global
dynamic conv tap `dyn[4*head]`.

Clean GPU-chain sum is **52.31 ms across 48 submits** (avg 1.09 ms, min 0.85, max 1.47);
that is GPU work, not a tok/s. The head on the corrected state gives greedy 149877
(" de") vs llama.cpp 1513 ("tech"); top-5 overlaps. First drift is pass 1 (cos 0.99897
vs pass 0 0.99978), the control/message path; expert-selection margins are 1e-4..1e-2, so
small hidden-state differences can flip the 8th expert.

**Blocker:** 48 processes/submits and host-side MoE routing. Every visit downloads 128
router logits, picks top-8 on the host, and uploads eight expert matrices. A single command
buffer needs GPU-side top-8 plus a dynamic expert-offset GEMV (llama.cpp `mul_mat_id`).
The existing offset kernels take a fixed expert offset.

M10 (`743360a`, `3a7e929`, `109e164`): GPU-side routing and dynamic expert offsets are in.
`router_top8.comp` reads the 128 logits, selection bias, and expert scales, and writes ids,
gate/up scales, and effective down weights; six `*_gemv_dyn` kernels compute the matrix
offset on device. Validated on real router output: layers 0/5/11/16 and blk.6 pass 1 all
match host routing (2.86e-6 to 1.53e-5). The full 48-visit `--gpu-route` chain is 48/48;
final l23 matches the host-routed graph at **2.29e-5** (2.88e-7 rel).

GPU-chain sum is **65.60 ms across 48 submits** (avg 1.37, min 1.05, max 2.04), still not
a tok/s. Residency fits: gate/up 4.42 GB + down 3.14 + dense 0.75 + head 0.25 = **7.97 GiB**
against a 9.21 GiB device-local budget, leaving ~1.2 GiB for activations.

M11 (`51e991b`, `22e4002`, `ed5a65f`): one process, one command buffer, one reusable
activation set, all 24 physical layers cached (7.97 GiB). Full order recorded once:
prelude 0-5, core pass 0/1/2, postlude 18-23, output mix, norm, 201024 head, softcap.

Process-local: record 1.91 ms, GPU submit+wait **40.89 ms**, total **42.79 ms =
23.37 tok/s**. Token 149877, top5 `[149877,272,1513,3282,916]`. The 48-submit routed
chain was 65.60 ms for the layers alone, so ~22.8 ms (35%) of process/submit overhead is
gone. One-buffer final norm vs corrected host: max_abs 0.260, rel 0.76%, cosine
**0.999811**, same greedy token and top5.

Two plan bugs fixed: l12 had `p0l11` as both attention extra and FFN block push; l18 had
the mirror duplicate. Each corrected layer matches the host at 9.54e-7. A full corrected
re-run is blocked only by Track I's 500K server (8.51 GB local + 1.71 GB shared) not
coexisting with the 7.97 GiB graph.

M12 (`0bae367`, `df417a3`): per-stage Vulkan timestamps added to `graph48 --profile`; fast
kernels integrated for IQ4_XS head (28 rows/256 threads), IQ1_S gate/up, IQ2_XXS/XS/S
(112/512), Q2_0/NVFP4 down. Head ceiling measured **40.2 GiB/s** (old 35.5; 56/512 slower);
100+ was not reached — the head is instruction-bound on nibble dequant, not bandwidth-bound.

Measured weight traffic per token at 4K:

| category | MB | share |
|---|---:|---:|
| dense projections | **1,302** | **53%** |
| expert gate/up | 544 | 22% |
| expert down | 376 | 15% |
| head | 246 | 10% |
| total | 2,468 | |

The dense fast path is the biggest opportunity and the current failure: fast Q4_K/Q5_K/Q6_K
(28/256) and Q8_0 compiled but layer 0 came out **max_abs 1.317 (11.2% rel)** against the
host; the old dense path is exact. Reverted rather than ship a mapping bug.

No new full-graph tok/s: Track I's 500K server holds 9.14 GB local; the graph needs 7.97
GiB and cannot allocate. The M11 **23.37 tok/s** stands.

M13 (`55a26ab`, `6022117`): dense fast path fixed. Root cause: every fast dense kernel
staged only `x[2304]`, but the O projection input is **3072** wide; the K-type O has 12
blocks, so 28 rows overflow a 256-thread workgroup. Fixes: shared x 3072, load
`n_blocks*256` (K types) / `n_blocks*32` (Q8_0), K-O 21 rows/256, Q8-O 2 rows/256.
Validation: blk.0 Q6_K/Q8_0/Q8_0/Q8_0 and blk.18 Q4_K/Q5_K/Q6_K/Q5_K all 1.19e-7 to
4.77e-7; layer 0 end-to-end **1.67e-6**, layer 18 (21-row K-O) **1.91e-6**. K dense
occupancy 9/64 -> 252/256 active threads.

M14 (`ef3a665`): one-buffer decode is now **28.58 ms = 34.995 tok/s**, token 149877,
top5 identical, final-norm cos 0.9999463 vs M11. Four wins: barrier regrouping (35.19 ->
32.27 ms), warp-coalesced head (in-graph 6 -> 1-2 ms), fused O and wsum, parallel router
top-8 (92 us -> 7.8 us/visit, 4.4 ms/token saved). Timestamps are dead on this driver
(`timestampValidBits=0`), so the profile uses isolated dispatches/ablation; `gpu.rs` now
detects it instead of hanging.

M14 final profile (timestamps are dead on this driver; isolated dispatches + category
ablations): MoE **12.6 ms** (gate/up 104 us at 118 GB/s, down 145 us at 82 GB/s per visit),
dense 4.5, attention 3.2 stub / 4.7 at 4K, control 2.4, head 2.74 (246 MB, ~91 GB/s),
barrier/sync ~7 ms (~1400 tiny dispatches). Wins: parallel router 92 -> 7.8-9.4 us/visit
(4.4 ms/token), warp head ~6 -> 1-2.7 ms, Q8_0 warp 1.75x, barrier regrouping 35.19 ->
32.27, O/wsum fusions, control 12 -> 4 barriers. Rejected: bias table, smem K/V,
compute-only barrier, NVFP4 codebook, 64 MB staging.

**Next levers:** apply the warp remap that gave dense 1.75x to the expert kernels (six
dequant types, dynamic expert base; Q2_0 down first), head rows/WG + shared block scales
(floor 0.8 ms), and 3-Q-heads-per-KV attention. No 50 claim.

M15 measured (all refuted except head plateau): expert warp remap 0.134 ms vs 0.069
shipped (52 vs 100 GB/s, correct 1.5-1.9e-7) -> **2x slower**; 28-row down batches
bit-identical but neutral/Q2 -11%, not shipped; head staged scales slower, 2 rows/warp
1.790 vs 1.858 ms (+3.7%, not worth a kernel); **3 Q heads per KV head 4.60-4.88 ms vs
0.25 at 4096 = 18x slower**. Graph unchanged: **25.96 ms / 37.434 tok/s**, token/top5
exact, cos 0.9999463; **31.51 ms / 31.732 at real 4K**.

M16: codebook profile shows IQ1_S 8.30 MB weights vs 42.47 MB lookups (5.1x), IQ2_XXS
10.95/47.78 (4.4x), IQ2_XS 12.28/47.78 (3.9x), IQ2_S 13.60/47.78 (3.5x); Q2_0/NVFP4 none.
But **shared codebook is 9% slower** (0.0791 vs 0.0724 ms) - it is already L1-resident;
56 rows/WG is 17% slower; pre-dequant needs 570 GB/s (int8, 3.4x bytes) or 320 GB/s
(4-bit, 1.9x), ruled out. Rate correction: IQ2_XS gate/up is **169.5 GB/s** in a dedicated
window, Q2_0 down (no codebook) ~**100 GB/s**; the codebook is not the limiter. Final
M16 graph: **25.39 ms GPU / 26.21 ms total = 38.148 tok/s**, token 149877, top5 exact,
logits identical; **31.732 real 4K**. Commits `4f5dd69`, `cac8e61`. M17 (`d114d90`): `control_gfa` is **bit-exact (0.0)**, 5.8 -> 3.5 us per direction with a
barrier, removing 8 dispatches + 4 barriers per pass>0 visit. `depth_mix3` removes the mix3
copy group and one barrier/visit. Graph: **25.28 ms GPU / 26.03 ms total = 38.423 tok/s**,
token 149877, top5 and every logit identical, cos 0.9999463. Rejected by arithmetic:
SiTU+down (1.5M redundant tanh/exp vs 9K) and router+route (redundant top-8 in 168 gu
workgroups), both cost more than the ~5 us saved. Corrected barrier model: barriers are
~1-2 us, ~1-2 ms total, not 5-7; the earlier gap was lost overlap. Practical gain vs M16 is
only **0.2-0.3 ms** (25.39 -> 25.28); the graph is at its floor for ~1,000 serial dispatches.
Real 4K was not re-measured (60 low-VRAM attempts failed); 31.732 stands. The final
warp-split binary is bit-exact but its own full-graph run is still queued. Next lever: the
~12 ms MoE GEMV bytes (down 80-100 GB/s, gate/up 169) or the 3.7 ms 4K attention - both
need a different kernel structure, not more fusion. No 50 claim.

M18 complete: **Q2_0 down is latency-bound.** ILP2 2.07x (206.8 GB/s); **ILP4 2.68x
(0.0698 -> 0.0260 ms, 267.7 GB/s), bit-identical over the full 2304x8 output**. Shared LUT
-22%, 128-thread -6%, NVFP4 ILP2 -40% (register pressure). ILP4 integrated (56-row grid).
End-to-end correctness proven with `--val-host-tail 3`: token **149877**, top5
`[149877,272,1513,3282,916]`, **every logit identical** to M17, final-norm cos
0.999946347; its 646 ms is PCIe-bound and not a timing. AMD timing is still blocked by the
M5/M6 500K prefill (OOM at 4.82 GB; iGPU fails at 7.58 GB). Projection from measured
per-visit cost: ~1.6 ms/token -> ~23.7 ms, **~42 tok/s**; not claimed. Last measured graph
**25.28 ms / 38.423 1-key**, **31.732 real 4K**. Commits `0de26e4`, `1114100`, `3b30a72`,
`23e3282`, `5a2ca4d`, `e788735`. No 50 claim.

M19 native verify: suffix oracle cap is **1.28 tokens/step** at K=8 (42.5% of steps have no
match; cheating selector 1.443). 100 tok/s needs **2.29x**, so no suffix drafter can reach it.
Weight reads do share (M=1 vs M=8: 1.006-1.025x on real GEMM), but 500K attention is
compute-bound (~14 ms dots vs 18 ms read); 4 queries ~4x dots for the same read, so per
accepted token the pass is worse. Realistic 1.0-1.2x at 4K and <1x at 500K; the merged
verify engine was not built. A **trained drafter >=2.3 tokens/step** or a weight-byte cut is
required. `--verify-bench` is ready for such a drafter. Commits `b962473`, `df03e68`.
No 50/100 claim.

Commands:

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo run --release --bin gguf-dump -- ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
cargo run --release --bin budget -- 20
cargo build --release --bin vk-bench
.\target\release\vk-bench.exe
cargo run --release --bin layer-test
cargo run --release --bin layer-attn -- --full
```

Shader compile:

```powershell
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute shaders\q4_gemv.comp -o shaders\q4_gemv.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute shaders\iq1s_gemv.comp -o shaders\iq1s_gemv.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute shaders\q2_0_gemv.comp -o shaders\q2_0_gemv.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\attn_q4.comp -o shaders\attn_q4.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\attn_combine.comp -o shaders\attn_combine.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute shaders\stream.comp -o shaders\stream.spv
```

The GGUF parser confirmed: 24 layers, 24 Q / 8 KV heads, 4 full-attention layers,
20 SWA (window 1024), 128 experts / 8 active, 1,048,576 context, 744 tensors.

## 7. Next gates

1. NVFP4: **DONE** 2.66e-3, 45.3 GB/s. All expert/dense types have kernels.
2. ~~Overlap~~ **DONE: negative, no overlap.** Concurrent 27.07 ms vs serial 27.01 ms.
3. Engine Track E: M18 Q2_0 down ILP4 **2.68x / 267.7 GB/s, bit-identical full output**;
   host-tail validation token 149877, all logits identical, cos .999946347. AMD timing
   blocked by M6 500K prefill; projection ~42 tok/s 1-key. M17 38.423/31.732 stands.
   No 50 claim.
4. **Global cross-pass KV sharing: 32K win; 500K prefill DONE.** Corrected 500K prefill:
   **151.7 min / 54.9 tok/s, 8.63 GB**. The 16K/32K/64K/128K ladder is invalid (0a2).
   Real 499,995-token decode: **4.05 tok/s** (0.218 -> 3.13 -> 4.05), device 8.31 GB,
   expert-cache hit 98.2-98.8%, cold 11.0-16.6 MB/token. Two-pass attention: 260 -> 44.8
   ms/8 visits, cos 1.000000000. **Gate 25 not met.** The 236 ms token is now ~190 ms visit
   graph (4.0 ms/visit vs graph48's 0.53) + 45 ms attention. Next: visit fusion. No 50 claim.
5. Sparse KV: real gate done. Per-head 25%: **49.36% union, 1.22% union error, 2.275 GB**;
   q2 10%: **23.06% union, 4.44% mean, 1.063 GB**; per-KV 3%: 32.39% union/2.99%.
   **Near-free selector FOUND: 8 B/key query-whitened PQ (pq88w).** 4.82% mean at
   **23.05% union / 1.063 GB**, scan **9.05 -> 2.02 ms**, attention **13.24 -> 6.18 ms**.
   Held-out 4.76%/23.24%. Whitening K in the q-quadratic metric (per-head Jacobi, 64 KB)
   is worth 1.68 points over unwhitened PQ at the same bytes. 4 B/key fails (6.80%).
   Coarse->exact q4 rerank, block means, 1-bit sketch, Hadamard: all dominated by pq88w.
   On the 16.25 ms floor (experts 9.25 + dense 7.0): 6.18 ms -> **~44.6 tok/s projected**;
   f=15% (3.32% err) 7.92 ms -> ~41.4. **50 needs attention <=3.35 ms.** Union gather and
   per-head global top-k are unbuilt; measured one-workgroup gather is 34 GB/s vs 255
   ceiling, so 6.18 ms is an upper bound, not a run. Remaining levers: scan at >=250 GB/s
   (2.02 -> ~1.0 ms) and the 32K head candidate list (-2.26 ms measured) -> ~19.2 ms,
   ~52 tok/s projected at 4.82% error. No 50 claim.
6. Novel KV codec: **CLOSED.** Best hybrid 2.90% mean / 22.7% worst at 68.5 B/key;
   low-rank K/V is high-rank (rank-64 residual 35%); bias clamps for 128k/129k keys.
6b. Quality harness: 18 questions at 5/25/50/75/95% depth, 500K/128K/32K probes,
   coherence scoring, GPU guard. Old run58 (pre-tail-fix) FAIL: unique .024, 6-gram 236x,
   Cha Cha. Corrected run69 decode pending; then score vs 128K/32K. No 50 claim.
7. Early exit **rejected** (+72.8% PPL); llama.cpp spec **parked** (0.136x); llama.cpp
   controls **done, neutral**. The 128K 19.76 tok/s baseline stands.
8. End-to-end 500K/1M cold run only after the chunked prefill and 48-visit order work.
   No 40/50 claim before that.
9. 1M context: **capacity-feasible in the chunked engine** (q4/q4 7,099 MiB, 2.63 GiB
   expert cache; q8-shared 9,147 MiB/581 MiB cache), but **time-infeasible** (40-68 h vs
   30 h) and llama.cpp is 1,266-2,304 MiB over. 500K remains the target.
10. Arena: **16K/500K design fits** at 7,691.1 MiB (1,739.9 headroom); expert stream
    4,201.9 MiB/chunk at 346.9 ms (1.6% of GEMM), 14.2x margin. Zero shortfall.
11. Expert cache: 4 GiB covers ~96% of requests but only 58% of weights; replay 16.4
    MB/token / 1.3 ms; serial model **28.5 tok/s**. Predictors <60%, exact match <1%;
    do not pin all 3x core. This supports a ~30 tok/s ceiling, not 40/50.
12. Native verify: suffix cap **1.28 tokens/step**; 100 needs **2.29x**. Not built;
    trained drafter >=2.3 tokens/step or weight cut required. No 50/100 claim.
13. 100 tok/s study: current 7,466 MB vs 2,550/3,120 budget (2.93x cut). Expert pruning
    is fit-only; top-6 690 MB. 1-pass student 1,430 MB/72.3 tok/s; 100 needs 1-pass + 32K
    head + 5% selector (104.8/115.4) or 2 global layers. Training $5k-25k, 8-16 H100s;
    local 605 GPU-days. Selector cost gates 100. No 50/100 claim.
14. Unbound v3 requant: **DONE, 8.3451 GB, 704 tensors, 704/704 verified**. Source
    Unbound v3 Q8_0 (verified), ggml-org public `imatrix.gguf` (392 entries, 1770 chunks).
    Recipe: attn Q8_0, gate/up IQ2_XS, down Q2_0, embd/output IQ4_XS, rest source.
    **654 preserved tensors byte-identical**; metadata identical except `general.name`,
    `general.file_type`, `quantize.imatrix.*`. All types already in `gguf.rs::type_layout`.
    Key finding: `ffn_down_exps` rows are 1152 wide, and 1152 % 256 = 128, so every
    IQ2_XS/XXS/S and K-quant falls back to IQ4_NL (4.5 bpw) — that is why IQ2_M's down
    experts are IQ4_NL and why our engine had no kernel for it. The only sub-4-bit engine
    type that divides 1152 is **Q2_0 (block 64, 2.25 bpw)** — the type M18 accelerated.
    40 `ffn_{down,gate_up}_exps.scale` (layers 0-19, 20,480 B) are absent by design; main
    paths already default to 1.0, `layer-test.rs:454` patched. **Not yet run**: base-equal
    logits (queued, GPU owned), PPL/KL, thinking tokens, engine load, tok/s. The IQ2_M
    quality numbers do not transfer to 2.5571 bpw. No Unbound 500K claim.

## 8. Budget, constraints, do-not-claims

- `configs/budget.json`: 128K approved 200 min; 500K approved 1,800 min; page-file
  growth kill 512 MiB; no OS/driver/global-swap changes.
- Do not further quantize the weights (user requirement). The six existing expert types
  and q4 KV are the current model; no type changes.
- Do not claim 40 tok/s at 500K until the end-to-end 500K run measures it.
- Do not claim 500K success from an allocation-only or partial run.
- The 500K llama.cpp failure is a capacity/device-loss failure, not a timeout.

## 9. Key commits and paths

- `824e299` Overlap measured: two queues serialize; ~29-30 tok/s
- `4ea572c` Two-pass loop correction: 40 not supported
- `ceef1c6` IQ2 kernel results: serial 37.9 (superseded by 4ea572c)
- `f17e9a6` IQ2_XXS/XS/S dequant GEMV: 125/118/89 GB/s
- `3899fc4` Q2_0 kernel, faster IQ1_S, real mixed expert types
- `e6cf9fb` Spec decode parked: 0.136x, 67 Vulkan graph reallocations
- `b5dfafc` Real q4 KV attention: 255 GB/s, 18.1 ms at 500K
- `0d51703` PCIe 3.0 gate: 12.7 GB/s
- `79472a7` corrected expert bytes: 0.34 GB active, 40 feasible
- `3f9ac26` Rust Vulkan kernels: 187 GB/s MoE, 311 GB/s KV
- `2cda70a` Rust engine start: GGUF parser, budget
- `e6ba02c` optimization campaign closed (old active-byte assumption)
- `f203be5` 4 GiB cache: +25%
- `d2ea04d` 500K cold failure at 17.6%
- `0446a33` 40 tok/s bandwidth ceiling (superseded by expert-byte correction)
- `821e3da` 128K pass
- Docs: `docs/MASTER-HANDOFF.md` (this file), `docs/rust-engine.md`,
  `docs/500k-feasibility.md`, `docs/final-wall.md` (has a correction banner),
  `docs/strata-path.md`, `docs/spec-decode.md`, `docs/loop-reuse.md`,
  `docs/engine-graph.md`, `docs/video-triage.md`, `results/summary.md`, `SUMMARY.md`.
- Raw evidence: `results/raw/`; Strata engine log
  `%LOCALAPPDATA%\Strata\launch\sq-10-500k.engine.log`; Strata model
  `%LOCALAPPDATA%\Strata\Strata-data\models\inkling-2-mini\Inkling-2-Mini-SQ-10.strata`.

## 10. Bottom line

The attention kernel is real: **18.1 ms at 500K**, 255 GB/s, CPU-verified. The loop is
**6 prelude + 3x12 core + 6 postlude**; exact traffic is **7.466 GB/token** (experts
920 MB, dense/loop 1.89 GB, KV 4.655 GB). At 255 GB/s that is **29.3 ms = 34.2 tok/s
ceiling**. The measured kernel floor is **33.8 ms = 29.6 tok/s**; two-queue overlap is
negative and the best interleave is 30.3.

**With dense KV, 40 is not supported.** Global cross-pass KV sharing cuts **storage**, not
**reads**: each global visit still reads 576 MB, so 8 visits x 576 MB = 4.608 GB/token and
total read traffic stays **7.466 GB/token = 34.2 tok/s at 255 GB/s**. The 32K +2.3% decode
(not +16%) confirms it. 50 needs **read reduction** - sparse/retrieval, a worked codec,
attention-structure change, or a different model - not more slot sharing. Cross-layer KV
synthesis failed: 11/17 share PPL **10.8074 (+28.9%)**, rank-4 correction **10.2848
(+22.7%)**, gate 9.2; full-rank K relerr 0.787, rank-4 0.941, V 0.930. Next read-side
attacks: adjacent-layer pairs, V-only sharing, or a trained query-conditioned synthesizer.

**Global cross-pass KV sharing** is a real 32K win: it halves global KV at **+6.3% PPL**
and raises 32K decode to 31.14 tok/s. llama.cpp 500K still fails at **251,904/500,010
(50.4%)** with a flat-memory device hang. But the **chunked engine completed 500K prefill**:
**corrected 151.7 min / 54.9 tok/s, 8.63 GB** (the 16K/32K/64K/128K ladder is invalid, 0a2).
All 48 visits cos 1.0. Real 500K decode: **3.13 tok/s** (0.218 before the integrated pass).

The Rust engine runs the true 48 visits; the **1-key graph is 38.423 tok/s** and the
**real 4K timing graph is 31.732 tok/s**, with identical token/top5/logits. Q8_0 warp,
control interleave, control_gfa and depth_mix3 are kept; speculative changes were rejected
on measurement. The verified external result remains **128K at 19.76 tok/s**.
