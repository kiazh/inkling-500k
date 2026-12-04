# The memory wall on a 10 GB RX 6700 at 500K: what actually raises GB/s

Research snapshot, 2026-12-04. **No GPU was run for this document.** It is a ranked
transfer report plus arithmetic on already-measured numbers, not a new benchmark.
Labels: **[L]** external measured, **[M]** this project measured (raw log named in an
existing doc), **[A]** inference / arithmetic from measured terms.

Sources read: `docs/plan-50.md` (Wake 11 + last five entries), `docs/deep-sweep-1.md`,
`docs/ffn-r4.md` 18-21, `docs/kwriter.md` 11.4/12, tail of `docs/autonomous-log.md`,
`docs/weight-path.md` 1c/4, `docs/attn-bytes-audit.md`, `docs/kv-sparse-engine.md`.
External: SealKV (arXiv 2612.02036), NOVA-KV (2608.04074), CALFA-KV (2611.10511),
hipEngine RDNA3 roofline, AMD RDNA architecture deck, LLVM AMDGPU ISA docs, Vulkan
hardware DB, llama.cpp CUDA/Vulkan quant kernels, Basalt/Inkling-2-Mini serving reports.

---

## 0. Verdict in one page

**The 47% is not a bandwidth loss. It is an instruction-issue loss on the weight path,
and it has a hard number attached.**

Count the decode work in `iq2xxs_gemv_shape.comp` (the shipped kernel, 2 output rows per
thread, no sharing of the decode between rows):

| per 68 B IQ2_XXS block, one row | ops |
|---|---:|
| 32 x `madd8` (8 groups x 4 sub-blocks), 61 VALU each | 1,952 |
| block base, `s8_at` gathers, LDS `vec4` x loads, loop | ~96 |
| **lane-ops per block** | **2,048** |
| lane-ops per byte | **30.1** |
| wave-instructions per byte (32 lanes/issue) | **0.94** |

The card issues **72 SIMD32 x 2.3-2.45 GHz = 166-176 G wave-instructions/s**. So the
ALU-limited byte rate for this format at m=1 is

```
166e9 / 0.94 = 176 GB/s   (2.30 GHz)
176e9 / 0.94 = 187 GB/s   (2.45 GHz)
```

and the measured hot rate of the same kernel on the same bank is **174-187 GB/s** [M
weight-path 4.4]. The kernel is at **100% of its instruction-issue ceiling, which is 55-59%
of DRAM peak.** That is the wall, and it is arithmetic, not tuning.

The same calculation for the other two streams explains the whole token:

| stream | bytes/token | wave-instr/byte | ALU ceiling | measured | binding term |
|---|---:|---:|---:|---:|---|
| IQ2_XXS weights | 3.67 GB | **0.94** | **176-187 GB/s** | 167 in-token, 134 cold | **instruction issue** |
| q4 KV (136 B/key/head, 8 heads reused) | 5.12 GB | ~0.25 | ~660 GB/s | **255-267** | MLP / DRAM |
| pure uvec4 read (control) | - | 0 | - | 200-266 | DRAM |

So the honest decomposition of 57 ms / 8.70 GB is: **the KV term is already at 80-83% of
peak and cannot pay for the target; the weight term is ALU-capped at ~55%; and 14% of the
token is barrier coupling that is not bytes at all.**

Three consequences that reorder the plan:

1. **At m=1 the weight path is capped by kernel work at ~55%; the cap moves by moving to a
   format with fewer instructions per byte, not by tuning IQ2_XXS.** The instruction budget is
   per *row* because `madd8` decodes the same block once per output row. Sharing the decode
   across R query rows divides the 0.94 by R: **R=2 gives 352 GB/s, R=4 gives 704**, both
   DRAM-bound. The shipped kernel already runs 2 *output* rows per thread but those need
   *different* weights, so they do not share the decode. **Only query rows share it.**
   Therefore `m>=2` is not just a speculative-decode trick - it is the only way to raise
   GB/s on the largest weight term.
2. **Every measured attempt to make IQ2_XXS cheaper per byte lost.** A bit-exact 256-entry
   LUT (-9%), an f16 LUT (-32%), LDS-resident grid+sign (-5 to -9%), `bitCount` parity
   (-26%), perfectly coalesced uvec4 staging (-23%) [M weight-path 4.3b]. A load occupies
   the LSU pipe and a dependent gather costs more than the four VALU it replaces. The one
   win was **more, smaller workgroups**: 112 rows/512 thr -> 28 rows/128 thr =
   **103.4 -> 133.9 GB/s cold, +29.5%, bit-exact** [M 4.4] - an MLP fix, not an op fix.
3. **"Bytes arrive faster than you can issue" is real but it is a KV-codec property, not
   ours.** SealKV states it exactly and measures the consequence: their fused 4-bit KV
   kernel is **0.68x BF16 FlashAttention-3 at batch 1**, 2.6-2.7x only from batch 64, and a
   45%-smaller payload gains <=12% [L SealKV 4.7/H.1]. A per-value LUT at 2 bits costs
   ~8 wave-instructions/byte against our 0.94, i.e. 8.5x more issue per byte. Our KV
   decoder reuses each byte across 8 heads, which is why it measures 255-267 GB/s.

**Expected m=1 cell after the m=1-only wins: 42-44 ms = 23-25 tok/s (52-55% of peak).**
That is the ceiling of *this decode* (IQ2_XXS + a 61-VALU `madd8`), not of the card.
**The 50 tok/s path is `m=4 at >=150 GB/s`**, and the reason it can exceed m=1's 55% is
exactly point 1: at R=4 the weight decode is amortised 4x, so the pass becomes DRAM-bound.

**The next representation that would break the m=1 ceiling without more rows** is a 2-bit
weight format whose decode *is* a dot product: `v_dot8_i32_i4` does 8 int4 MACs per
instruction on gfx1030 [L LLVM AMDGPUUsage], so a signed-int4 plane plus a per-block scale
costs ~0.03 wave-instructions/byte at 2.0 bpw instead of 0.94 - a 30x cut at the same bytes.
That is the shape to design for if m=1 must approach peak; it is row 9 in the table, and it
is the one external mechanism (QTIP-style trellis, CPTC, int4-dot) that attacks the exact
term this document names. It is untested here, so it is a direction, not a claim.

---

## 1. Ranked table

Rank is by (ms saved on the binding path) x (evidence strength) / cost. Gates are against
the four reference numbers: **152 GB/s** (m=1 token), **58 GB/s** (m=4 pass), **8.70 GB**
(m=1 bytes), **57 B** (K floor).

| # | mechanism | measured claim + hardware | why it raises GB/s or cuts bytes | applies to us | exact change | gate + command | label |
|---:|---|---|---|---|---|---|---|
| 1 | **R-query weight sharing + split reduction in the m=4 pass** | Decode cost is per row: 0.94 wave-instr/byte at R=1, **0.235 at R=4** -> ALU ceiling 176 -> 704 GB/s, i.e. DRAM-bound. `ffn_r4.comp` already implements R=4 on the real 68 B bank, bit-exact at R=1. [M] ffn-r4 3, 21.3. External: warp-cooperative split-K + grouped GQA + address hoist took 128K/128 from **42.6 -> 63.7 tok/s (+50%)**; "grid occupancy alone was not sufficient; within-block work distribution was the roofline limiter". [L] hipEngine 7.3 | The pass is 12.8 GB at 58 GB/s because one thread runs **twelve serial 128-term dots** and one WG owns a 48 KB tile [M deep-sweep-1 2]. R=4 cuts instructions per byte 4x; splitting K gives every wave an independent chain so the full 12.8 GB is in flight. | The verify path (exactness-blocked) and any m>=2 future. | (a) R=4 weight tiles in every dense/expert GEMV of the pass; (b) partition each row's key span into chunks emitting (max, sumexp, acc); (c) combine with a **fixed** tree in ascending chunk order, FP32 partials. | pass **>=150 GB/s** (<=85 ms) at 500K; attention-only max ULP + argmax equal to serial; then 0/256. `serve-500k --spec-exact 64 --spec-stage` as in `docs/union2.md` | [M]+[L]+[A] |
| 2 | **Fuse the six dense pre-projections behind one x stage** | Dense q/k/v/gate/rel/sink = **11.0 ms/token for 1.18 GB = 107 GB/s**; q alone 58.4 us = 99 GB/s, gate 62 us = 94, while O (Q8_0, same 1-row/WG shape) is 37.2 us = **202 GB/s**. [M] weight-path 1c. Mechanism proof on the same card: 1 query / 9 threads-per-row with x in global = 83.3 GB/s cold; collapsing x = **176.6 (+2.1x)**, and at R4 **21.9 -> 172.1 (+7.9x)**. [M] ffn-r4 11.3 | At 1 row/WG, 3,072 workgroups each re-address the whole 9 KB x = 28 MB of request traffic for 5.8 MB of weights. One 9 KB LDS stage serving 6 output tiles removes 5/6 of it, and removes 5 dispatches + 5 barriers per visit. | Dense projections are the *only* weight term not already at its ALU ceiling (107 vs 176). | One kernel per visit: stage x (2304 floats) to LDS, then q/k/v/rel/sink/gate as row tiles from the same stage. Keep each projection's ascending-b reduction for bit-exactness. | fused pre-kernel **>=170 GB/s cold** (i.e. at the ALU ceiling), bit-exact vs the six separate GEMVs, token p50 **<=52 ms**. `ffn-lut-bench --layer 7 --experts 128 --reps 16` with a fused arm | [M]+[A] |
| 3 | **Port the 28-row/128-thread shape to every remaining GEMV** | 112 rows/512 thr -> 28 rows/128 thr: **103.4 -> 133.9 GB/s cold, +29.5%, diffbits 0**, same 86k threads [M weight-path 4.4]. `dn-s28` = **141.6** vs shipped 137.0 in the bench (+3%) [M]. | 10 WGs of 128 threads stay resident per CU vs 2.5 of 512 at the 40-wave limit; more independent loads in flight across the ~500-cycle DRAM latency. Still bounded by the ALU ceiling, so this recovers cold-MLP, not the wall. | The **down** projection measures ~90 GB/s in token (K=1152 per row = half the work per block of gate/up) - the classic small-K dead-lane case, not the ALU wall. | Parameterise `ROWS_PER_WG/WG_THREADS` on `q2_0_gemv_dyn`, `q5_k_gemv`, `q6_k_gemv`; sweep 112/56/28/14 at fixed thread count. | **down >=140 GB/s in token**, diffbits 0, token **-1.0 to -1.5 ms**. Same command as row 2. | [M]+[A] |
| 4 | **KV bytes 136 -> 97 B/key/head (K9 57 + V40 40)** | K9 57 B passes mean/worst, p99 17.0 vs gate 12.46 [M]; V40 **6.402/21.02/39.86 at 112.06 B vs q4 8.143/27.22/41.81 at 144 B**, wins all three at 22% fewer bytes [M] kwriter 12; engine stride 97.197 B -> **3.46 GB, -1.66 GB** [M/P] plan-50 Wake 4 | Fewer bytes at the same rate. 1.66 GB at the KV rate 255 GB/s = **6.5 ms**. | m=1 and the pass. Pack + patch exist; append path and 500K fit are the blockers. | Apply V40 first (zero added KV bytes, decoder is layer weights), then K9; keep the per-slot q4 fallback. | **8.70 -> 7.04 GB/token**, token p50 **<=51 ms** at unchanged rate; 16K QA >=9/10. `scripts/kv4-dump-run.ps1`, `k9-convert`, `serve-500k --fast1` | [M] |
| 5 | **Kill barrier coupling on m=1** | **2,104 barriers/token at 3.7 us** (NOP probe: dispatch 2.44 us, dispatch+barrier 6.17 us); measured coupling ~8 ms of a 60 ms token [M weight-path 1c]. External corroboration: 708 launches/token with 8.886 ms of kernels inside an 11.46 ms span = **22% inter-kernel gap** even with graph replay [L hipEngine 12.5]. | 8 ms of 57 is not bytes. Fixing 900 barriers is -3.3 ms with no representation change. | m=1 directly; the pass is kernel-bound, not barrier-bound. | Batch independent projections behind one barrier (same change as row 2), then per-j control scratch (-336). **Do not** build a persistent megakernel: marginal dispatch is 1.2 us and the premise is already falsified [M]. | **<=1,200 barriers/token**, p50 drop >=2.5 ms. `serve-500k` with `INKLING_M1_LOG=1` | [M] |
| 6 | **Per-head bit allocation on K** | Per-head joint error at the K9 fit: **4.0 / 10.8 / 4.9 / 10.1 / 5.4 / 4.8 / 8.2 / 3.0** - kv1/kv3/kv6 carry the mean [M] kwriter 12.2. Measured slope elsewhere: ~1.7 p99 per 3 B [M] 11.5. External: CALFA-KV spends a **per-layer, per-KV-head** anchor budget from Fisher sensitivities and reaches 1.25 bits/channel within 0.90-2.01 points of BF16 [L 2611.10511]. | Equal bits per head is not equal distortion. Moving 8-16 B from kv0/kv7 to kv1/kv3 buys mean error at constant bytes, or the same error at ~10-15% fewer K bytes. | K only; V is already output-fitted and flat. | Re-run the K probe with a per-head byte vector, e.g. 48/64/48/64/48/48/64/48, total held fixed. | same mean **and** p99 <= the 57 B cell at **<=52 B average**; then 16K QA. `python scripts/kwriter_probe.py --stage k --arm perch` | [M]+[L]+[A] |
| 7 | **BF16 sink + recent window, quantise only the middle** | SealKV: first 16 tokens are **1.5% of the cache but 38% of attention-output error** under 2-bit K; they keep BF16 sink P + window W [L SealKV 3.1]. We quantise position 0, including the system prompt [M]. | Quality, not speed: removes the worst-error positions so the middle can go lower. 128 keys x 2048 B = 256 KB at 500K = 0.005% of bytes. | Both paths; cheapest quality win available. | Keep keys [0,128) and the existing SWA window in q4/BF16; codec only the sealed middle. | 16K QA +0 and 500K QA +0 at unchanged bytes; then re-test 57 B K with the sink. `--fast1` path already built. | [L]+[M] |
| 8 | **Overlap the PCIe expert gather** | 49 MB/token at **12.6-12.7 GB/s = 3.9 ms**; measured prefetch coverage of misses only **24-30%**, so 0.3-0.6 ms realistic [M expert-prefetch 5 / hybrid-placement]. | Hides exposed transfer; does not reduce bytes. | m=1, small. | Multi-buffered staging ring + transfer-queue `vkCmdCopyBuffer` released by a timeline semaphore; prefetch only when the last token's route predicts the slot. | exposed gather **<=2 ms/pass**, no p50 regression. `scripts/expert-pin-run.ps1 -Stage new` | [M]+[A] |
| 9 | **A 2-bit int4-dot weight format (the named next representation)** | `v_dot8_i32_i4` = 8 int4 MACs per instruction on gfx1030, no restrictions [L LLVM AMDGPUUsage]; `v_dot4_i32_i8` also present and Vulkan reports `integerDotProduct8BitSignedAccelerated = true` on NAVI23 [L vulkan.gpuinfo.org]. A signed-int4 plane + per-block scale costs **~0.03 wave-instr/byte at 2.0 bpw vs 0.94 today** - a 30x cut at the same or fewer bytes. | It attacks the exact binding term (instruction issue per byte) without adding bytes and without needing m>1. DP4A/dot8 cannot express IQ2_XXS's 256-entry grid, so this is a **new format**, not a port. | The only m=1 route to >55% that does not require more rows. Untested here. | Keep the container shape: per-block f16 scale + 2-bit planes arranged so 8 consecutive weights are one int4 word with a shared exponent; accumulate int32, rescale per block. Compare against IQ2_XXS at equal bpw. | **>=250 GB/s cold** at 2.0-2.1 bpw on the real bank, cos >=0.9999 vs f16 at equal bytes, then the 57 B K quality gate. `ffn-lut-bench` with a dot8 arm. | [L]+[A] |
| 9b | **A 4-bit dp4a format, if the int4 layout is not reachable** | Same hardware path, 4.5 bpw: ALU ceiling ~10 TB/s (DRAM-bound [A]), but bytes double to 6.1 GB. At m=1: 6.1/320 = 19.2 ms ideal vs IQ2's 2.8/0.176 = 16.0 ms actual - **a wash, at best +20%** [A]. Naive dp4a on a non-aligned layout was measured-rejected ("scattered loads, activation quant overhead dominated") [L hipEngine 11]. | Removes the ALU wall but pays in bytes; the two effects nearly cancel, which is why "2-bit should be 2x faster than 4-bit" never materialises. | Fallback only. | Test on Q4_K-style dense weights, never on IQ2_XXS. | >=1.3x on the q GEMV at equal bytes. `ffn-lut-bench` dot8 arm. | [L]+[A] |
| 10 | **`sx` (x in LDS) as a path above 266 GB/s** | 266.1 GB/s cold, bit-exact 294,912/294,912, 1.32x shipped - **but the hot column is 72.5, a 3.3x inversion**, and the doc itself refuses the rate [M ffn-r4 21.4]. The ISA budget is why it does not add up: 266 GB/s x 0.94 wave-instr/byte = **250 G wave-instr/s against a 176 G/s capacity** - the op count would have to be ~1.5x overestimated. | Either the kernel is doing ~5 VALU per value, or the cold number is the third collapsed-session artifact on this box. Both are decidable in one run. | Blocks the -3.96 ms projection in ffn-r4 21.5. | Timestamp each dispatch inside **one** sustained submit and report the per-dispatch series instead of averaging 8. | cold/hot **0.8-1.2**, and a `--diag-nox` control at the same shape. `ffn-r4-bench --sx --series` | [M]+[A] |
| 11 | **Dual-issue ALU+memory** | **RDNA2 has no VALU dual-issue.** Each SIMD32 issues 1 instruction/cycle; VOPD (two VALU per word) starts at RDNA3 [L AMD RDNA deck; ROCm gfx115x VOPD docs]. | There is no second issue slot to fill. The substitute is wave-level concurrency (rows 2-3) and fewer ops per byte (row 1). | Not available. | Nothing. Do not budget for it. | n/a | [L] |
| 12 | **Fuse the 8 global layers / persistent CTAs** | Marginal dispatch **1.2 us**; the persistent mega-kernel premise is already falsified [M plan-50 Wake 11]. Each layer has distinct K/V, so fusion saves 12 KB of queries and ~8 barriers, not bytes. | No byte reduction; 8 layers x 2 dispatches ~= 20 us. | None. | Do not build. | reject | [M]+[A] |
| 13 | **iGPU / CPU co-execution** | Mixed-GPU layer split on a 2070 + A770: **25.33 tok/s (A770 alone), 15.02 (2070 alone), 18.57 mixed** - below the faster card [L r/LocalLLaMA]. Laptop iGPU/dGPU routing cost ~42% of prefill [L]. | A layer split serialises, so tok/s tends to the harmonic mean. Add PCIe 3.0 x16 = 15.75 GB/s (12.6 measured) and any per-layer handoff costs more than the UHD 630's ~30 GB/s adds. | Only adds capacity, and we fit. | Do not build. Keep the iGPU on the display and the host expert store. | reject; the only measured case is negative | [L]+[A] |
| 14 | **<=2-bit KV decoded by a per-value LUT** | SealKV fused kernel: **0.68x BF16 FA3 at batch 1**, 2.6-2.7x only at batch 64; K2V2 reads 45% fewer bytes than K4V4 but gains <=12%; "the shared-memory lookup, not HBM traffic, bounds the step" [L SealKV 4.7/H.1]. TurboQuant K3V3 in vLLM: **0.24x** [L ibid]. | At one query per KV head the LUT is the wall. Our 8-head reuse is why we measure 255-267 GB/s on q4 instead. | Blocks any "1-2 bit KV + LUT" plan below 2.5 bits at m=1. | Do not adopt without an m>=8 consumer. | reject at m=1; re-open only if the composed m=8 pass exists | [L] |

### What the table says in one line

Rows 1-3 are the plan: **the pass gets its 2.6x from R=4 decode sharing plus a split
reduction (both already written, one gated on exactness); m=1 gets 4-5 ms from fusing the
dense pre-projections behind one x stage and another 1-3 ms from shape and barrier work.**
Rows 4-8 are bytes and quality worth 6-8 ms. Rows 9-14 are documented negatives, each with
the number that closes it - and row 9 is the one open representation that could lift the
m=1 ceiling without more rows.

**Reconciling this with the charter's "KV read is the binding term" (5.1 GB, 25.3 ms, 39%
of the token):** both statements are true and they point at different actions. KV is still
the largest *single* byte term and the best ms-per-byte (V40: -1.66 GB = -6.5 ms), so it
stays rank 4 on cost-effectiveness. But KV's *rate* is already 255-267 GB/s = 80-83% of
peak, so no amount of KV kernel work buys more than ~1-2 ms. The weight term's rate is
107-167 GB/s against a 176-187 ceiling, so it has 4-6 ms of rate headroom that KV does not.
**Attack KV bytes; attack weight instructions.**

---

## 2. Question 1 - instruction/issue efficiency of low-bit dequant

**On gfx1030 the IQ2_XXS GEMV is issue-bound at 176-187 GB/s, and every attempt to reduce
its instruction count made it slower - because the reduction traded VALU for LSU.**

Measured on the target card, bit-exact against the shipped kernel unless noted (source
[M] `docs/weight-path.md` 4.2-4.3b, 180 MB real bank, one process):

| variant | what it changes | cold GB/s | vs shipped |
|---|---|---:|---:|
| `gu-s28` shipped | 28 rows/WG, 128 thr, 17 scalar u32 per 68 B block | **129.5-135.7** | - |
| `gu-lut28` | 256-entry `float8` LUT replaces byte->float->sign (removes 16 of 46 ops/8 values) | 119.5-122.9 | **-9%** |
| `gu-lut16` | f16 LUT | 90.8-91.2 | **-32%** |
| `gu-lds28` | grid + sign tables in shared memory | 121.7-127.3 | **-5%** |
| `gu-ldsp28` | both tables in LDS | 121.2-121.8 | **-9%** |
| `gu-par28` | parity sign, deletes a load, uses `bitCount` | 97.2-98.2 | **-26%** |
| `gu-smem56` | perfectly coalesced `uvec4` staging | 103.6 | **-23%** |
| `gu-s112` | the old 112 rows/512 threads | 103.3-112.3 | -23% vs s28 |
| `gu-s28` at 28/128 | 10 WGs/CU instead of 2.5 | **133.9** | **+29.5%** |
| `gu-s28` hot, 11.28 MB IC-resident | - | **174-187** | at the ALU ceiling |

Four readings:

- **A bit-exact LUT that deletes a third of the decode ops is 9% slower.** The decode
  arithmetic is not the limiter *at 130 GB/s* - but the LUT does not help because it
  replaces 4 VALU by 1 dependent L1/LDS load, and the LSU pipe is what is already busy.
- **`bitCount` is 26% slower** than a 2-op table lookup: quarter-rate or emulated on
  gfx1031.
- **Perfect coalescing is 23% slower**, while **more resident workgroups is +29.5%** at
  identical bytes and identical thread count. At 130 GB/s the term is request depth (MLP)
  against ~500-cycle DRAM latency.
- **At 174-187 GB/s it is at 100% of the ISA budget** (0.94 wave-instr/byte x 176-187 GB/s
  = 166-176 G/s). The hot number is the wall, not a cache bonus.

**The arithmetic, stated so it can be checked.** 61 VALU per `madd8` of 8 values, 8
groups x 4 sub-blocks = 32 `madd8` per 256-value block per row, plus ~96 ops for base,
`s8_at` and LDS. 2,048 lane-ops / 68 B = 30.1 lane-ops/byte = **0.94 wave-instr/byte**.
Capacity 72 SIMD32 x 2.30 GHz = 166 G/s. Ceiling = 166/0.94 = **176 GB/s = 55% of 320**.
The counts are from the shader source because RADV shader dumps are not available on the
Windows driver [M weight-path 4.1]; the *effect* of changing them is measured in the table.

**The one thing that moves the ceiling is sharing the decode across query rows.**
`madd8` is called once per output row, so the cost is per (row, block). R query rows over
the same block divide it by R:

| R (query rows per block) | wave-instr/byte | ALU ceiling | bound by |
|---:|---:|---:|---|
| 1 (m=1 today) | 0.94 | 176-187 GB/s | **issue** |
| 2 | 0.47 | 352-374 | DRAM |
| 4 | 0.235 | 704 | DRAM |

`ffn_r4.comp` already implements this on the real 68 B bank and is bit-exact at R=1
[M ffn-r4 3]. That is the mechanism behind row 1 of the table, and it is why the verify
path can exceed m=1's 55% on the weight term even before its attention is fixed.

**What is worth what on GCN/RDNA2:**

- **LUT-based decode.** Measured: -5 to -32% on this card. Do not.
- **Wide (uint4/128-bit) loads.** Only legal for 16-byte-aligned formats; the `L80` padded
  layout measured **+1.0% at R1** on real weights, so the 1.85x the aligned probe promised
  did not appear [M ffn-r4 11.5]. Do not pad.
- **Warp-cooperative decode / `subgroup` primitives.** Worth nothing alone: wave32/no-LDS
  was **+3-10% microbench, 0% E2E** on RDNA3 [L hipEngine 11]. Resident waves are the term.
- **dp4a / int8 dot.** Real hardware, and the only way to get to 0.016 wave-instr/byte - but
  it doubles bytes and cannot express a codebook. The two representations land within 20%
  of each other at m=1 (row 9), which is why "2-bit should be 2x faster than 4-bit" never
  materialises. hipEngine measures the same effect from the other side: W4 GEMV at 27-41%
  of peak while W8A8 reaches 34% of its own ceiling [L hipEngine ROOFLINE 6].
- **"Arrive faster than you can issue."** Real and measured [L SealKV H.1], but it is the
  regime a per-value LUT enters at <=2 bits (~8 wave-instr/byte), not the regime of a
  2.06 bpw weight GEMV with 8-head KV reuse.

---

## 3. Question 2 - hidden parallelism

**Dual-issue does not exist on RDNA2.** Each SIMD32 issues one instruction per cycle;
VOPD pairs two VALU ops into one word starting with RDNA3 [L AMD RDNA deck; ROCm gfx115x
VOPD docs]. RDNA1/2's "dual-issue" is only wave64 executing as 2x wave32. There is no
compute/memory co-issue slot; the only hidden parallelism is more waves.

**Occupancy rules that matter (36 CUs, 2 SIMD32, wave32, 64 KB LDS/CU, 1536 VGPR/SIMD):**

- 40 waves/CU (20/SIMD32) is the hardware limit; VGPRs set the real number. >128 VGPR drops
  you to <=8 waves/SIMD and effective bandwidth to 30-40% [L hipEngine 9.5].
- The measured optimum on our bank is **128 threads/WG, 28 rows**: ~10 WGs resident per CU.
  512-thread WGs keep 2.5 and lose 23% [M].
- `Scratch_Size > 0` on a decode path is a bug: spills add traffic and destroy latency
  hiding [L hipEngine 9.5]. Worth checking on the fused pre-kernel.

**Is the GEMV chain latency- or bandwidth-bound?** At 130 GB/s, latency (MLP): +29.5% from
more resident WGs, +2.1x from collapsing x, -23% from perfect coalescing. At 176-187 GB/s,
**instruction issue**: the ISA budget is exhausted. The DRAM system is never the binding
term for this format at m=1. That is the single most important sentence in this document
for planning, because it means the m=1 weight term has a *ceiling*, not a *gap*.

**cp.async has no Vulkan equivalent.** The portable substitutes, in measured order:

1. **Multi-buffered staging + a transfer queue.** Discrete AMD parts expose DMA engines as
   `TRANSFER`-only queue families; `vkCmdCopyBuffer` there overlaps compute on the graphics
   queue with a timeline semaphore. Measured overlap on a dedicated async queue: **525.6 us
   of a 688.2 us compute chunk (76%)** [L TechOverflow 2026]. nvpro-samples' matrix shows the
   same shape: 1 copy engine + 2 staging buffers + next-frame upload is the first
   configuration that overlaps [L].
2. **Do not copy KV to stage it.** Our KV is read in place; interleaving K/V measured
   **60 -> 90 GB/s (1.53x)** over separate planes [M kv-sparse-engine]. Layout win, not copy.
3. **Command-buffer replay.** Vulkan replay beats HIP graph replay on tiny serialised
   dispatches by **2.44x-10.12x** on gfx1100 [L ROCm issue #6409 via hipEngine 9.7]. We
   already record one command buffer per token, so we are on the right side of this.

**Measured rooflines for RDNA-family GEMV, for calibration:**

| system | measured | fraction of peak |
|---|---|---:|
| RX 6700, IQ2_XXS expert GEMV, 28 rows (ours) | 133.9 GB/s cold / 174-187 hot | 42 / 55-58% |
| RX 6700, q4 KV scan (ours) | 255-267 GB/s | 80-83% |
| RX 6700, global attention m=1 (ours) | 228-247 GB/s | 71-77% |
| W7900 RDNA3, IQ3_XXS/IQ4_XS decode, back-calculated | 242.8 GB/s | 28% of 864 |
| W7900 RDNA3, same file, better engine | 5.264 vs 10.099 ms/token | **1.92x** |
| RTX 4070 laptop, fused INT4 dequant+GEMV | ~223 GB/s (`ncu`) | ~89% of the 250 measured ceiling |
| RX 6800 RDNA2, LLaMA-7B Q4_0, llama.cpp Vulkan | ~48 tok/s x 3.8 GB | ~36% of 512 |

Two lessons: 30-45% of datasheet is *normal* for hand-written decode engines, and the same
GPU and file can be **1.92x** faster with a different engine [L hipEngine 12.5] - so "47%"
is an engine property. But the ISA budget above says where the property comes from, and it
is not scheduling taste.

---

## 4. Question 3 - reducing bytes without touching the floor

We already hold the strongest measured cell in the project: **V40 at 112.06 B beats q4 at
144 B on all three joint terms** (6.402/21.02/39.86 vs 8.143/27.22/41.81), fitted through
the *read-time* K weights - a zero-byte gain over fitting through dense K [M kwriter
12.2-12.4]. That is the class with room left: **store a function of the output, not the
tensor.**

1. **Output-fitted decoder (ours, packed and round-tripped).** `y = b + (sum_k w_k u_k) A^T`
   fitted on `min sum_r ||W_r(b+UA) - O_r||^2/nrm_r^2`. `cd_q72W.1` beat `denseW.1` by
   **-0.39 mean / -0.66 p99 / -3.49 worst at identical bytes** [M]. Decoder weights are
   layer weights (18.6 MB/token), not KV.
2. **NOVA-KV: closed-form optimal non-orthogonal transform under attention-product
   distortion.** The key transform is *not* orthogonal and satisfies a generalised Parseval
   relation, so MSE in the transform domain equals attention-product error; equal-volume
   coefficient partitions make fixed-width codebooks attain the variable-rate optimum at
   2 bits/element [L 2608.04074, abstract]. This is the theory `swalloc` lacked - `swalloc`
   moved bits to the complement and got **worse** (42 B: 4.395/24.06/37.02 vs
   4.453/23.06/32.49) because it coarsened the top-32 residual [M kwriter 11.5]. NOVA-KV
   derives the allocation from the distortion criterion instead of from overlap. **Cheap to
   test on the existing dump with the existing probe.**
3. **CALFA-KV: joint calibration + Fisher anchors.** Fits key centre, radial normalisation
   and K/V codebooks jointly to the projected attention output, plus channel-wise Fisher
   sensitivities; spends a per-layer/per-head anchor budget on the highest-scoring states.
   At 1.25 bits/channel it is within 0.90-2.01 points of BF16 with 56 extra FP16 anchors
   per layer/head [L 2611.10511, abstract]. Transferable part: **the anchor budget**, which
   is the principled version of our sink (row 7) and per-head allocation (row 6).
4. **Rotation + subtractable bias (BMS).** Rotations redistribute a shared offset but cannot
   remove it (`||mu R|| = ||mu||`), so subtracting it once per sealed block is free quality.
   We measured it: it helps 2 bits but is dominated at 3 - BMS q3 B32 6.685% at 58 B vs WHT
   q3 6.344% at 48 B; BMS q2 11.38% at 42 B vs the 4.338 gate [M]. SealKV gets more because
   CPTC replaces the scalar Lloyd code; their lift on *other* quantizers is large (+16.7 to
   +18.3 AIME points on GPT-OSS-120B at +0.25 bits) [L SealKV 4.5]. One probe, not a
   rewrite.
5. **Residual / error-feedback coding.** K9 is already base+residual+sketch at 57 B; the
   52 B cell is 2.71 p99 points short with the missing term identified as the
   *perpendicular residual*, not the sketch, and the measured slope is **~1.7 p99 per 3 B**
   [M kwriter 11.5]. 57 B is where this family lands at 2 bits without calibration.
6. **Per-head bit allocation.** Row 6. Free bytes, CPU-only, existing harness.

**Closed, do not re-run:** 2-bit KV (SRFT 70 B, TCQ, BMS) all fail the output-error gate;
block-mean V 44-52%; sparse V needs 83% of blocks for 7.17% error; `swalloc`; joint
base/sketch reallocation. Each has a number in `docs/kwriter.md` or `docs/plan-50.md`.

---

## 5. Question 4 - changing the read schedule

**At m=1 the schedule is already good and there is little left.** Global attention measures
**228-247 GB/s** [M attn-bytes-audit], the dense KV scan **255-267 GB/s** [M read-selector],
the score plane **272 GB/s** [M score-plane]. Fusing the 8 global layers saves no bytes
(distinct K/V per layer) and ~20 us; persistent CTAs are already falsified (marginal
dispatch 1.2 us) [M]. Do not spend the window here.

**At m=4 the schedule is the problem, and the external fixes are measured.**

- **Within-block work distribution, not grid size.** The RDNA3 postmortem: "the previous
  split-K path had enough CTAs but computed each token's QK dot serially in one thread.
  Grid occupancy alone was not sufficient; within-block work distribution was the roofline
  limiter." Fixing it removed the 32K+ cliff, and at 128K/128 the same kernel went
  **42.6 -> 51.1 tok/s from address hoisting (+20%)**, **51.1 -> 56.7 from grouped GQA
  (+11%)**, **56.7 -> 63.7 from split geometry (+12%)** [L hipEngine 7.3] - **+50% end to
  end** on a memory-bound long-context decode, from scheduling alone. Our pass is the same
  shape: 4 rows x 3 Q-heads per KV head = twelve serial 128-term dots in one thread
  [M deep-sweep-1 2].
- **Group the KV by head so one wave serves all Q heads that share it.** Our GQA ratio is 3
  (24 Q / 8 KV per global layer), so a per-Q-head read is 3x the bytes. The m=1 fused
  kernel already does 4 KV heads/WG; the m=4 path is where the 12 serial dots live.
  Grouped GQA is the same change with a measured **+11%** [L].
- **Prefetch the next chunk while computing the current one.** For KV this is already
  implicit: 500K keys x 8 heads = 4M independent dots per visit, so MLP is saturated. For
  weights it is not possible at a profit: the next layer's q/gate weights are known, but at
  12.6 GB/s PCIe the copy costs 3.9 ms and cannot beat DRAM. Only the 49 MB/token expert
  gather is worth prefetching (row 8).
- **Bank/line discipline.** LDS is 32 banks x 4 B; a wave32 reading 32 consecutive u32 is
  conflict-free and a 128-bit load splits into 4 phases. The measured trap is the opposite
  of the question's assumption: the *48 KB tile with one WG per SM* is the m=4 problem
  [M deep-sweep-1], and a 65-`vec4` shared stride (not 64) was what removed a 9-way bank
  collision in `sx` [M ffn-r4 21]. Bank padding is real, but single-digit % once the
  reduction is parallel.

---

## 6. Question 5 - the second engine

**No measured case exists where splitting a memory-bound decode across an iGPU and a dGPU
raises aggregate tok/s. The measured cases are negative, and the arithmetic says why.**

- **Measured, mixed dGPU+dGPU (the closest experiment):** RTX 2070 + Arc A770, same model,
  llama.cpp Vulkan: **A770 alone 25.33 tok/s, 2070 alone 15.02, both 18.57** [L
  r/LocalLLaMA]. Layer split is serial, so the result sits between the two and below the
  faster one. Reported as a capacity win only.
- **Measured, laptop iGPU+dGPU routing:** ~42% prefill loss when the hybrid path routes
  through the iGPU [L, 2026 llama.cpp report]. Not a decode win.
- **The arithmetic for our box [A]:** i7-8700 + UHD 630 has dual-channel DDR4-2666 =
  **41.6 GB/s theoretical, ~30 achievable** - 9-13% of the 6700's 320. PCIe 3.0 x16 is
  **15.75 GB/s theoretical, 12.6-12.7 measured**. A layer split hands activations across
  that link; even 0.5 GB/token of handoff is 31-40 ms, more than the entire token. To win,
  the iGPU would have to own a tensor whose inputs and outputs are tiny - the 0.25 GB head
  is the only candidate, and the logits handoff is still ~20 ms.
- **Rule from the RDNA3 work:** "for a pure bandwidth-bound decode, expect the sum of two
  streams' BW to not exceed the single-stream ceiling; you only win if compute and bandwidth
  overlap" [L hipEngine 9.8].

**Verdict: capacity only, and we do not need capacity.** 9.10 of 9.4 GB fits, and the
4.95 GB expert store already lives in system RAM at 11.2 MB/token cold with a 5 GiB LRU
[M hybrid-placement]. The one legitimate use of the iGPU is to drive the display so the
6700 keeps its full 10 GB - already the case.

---

## 7. Question 6 - anything that beats it outright

**KV read in a compressed domain with no dequant writeback:** we already do this. q4 codes
are decoded in registers inside `attn_scores`/`attn_vsum`; the measured 228-247 GB/s on
5.97 GB/token says the decode is not costing us. SealKV's more aggressive version is
**0.68x at batch 1** [L], and TurboQuant's shipped vLLM path is **0.24x** [L]. Negative.

**Attention with quantized K and f32 accumulation in registers:** this is our current shape
and it measures at 80-85% of peak. Nothing to change.

**"Attention as a lookup":** SealKV's table is the strongest published version - 1,024 CPTC
reconstructions replicated per lane in shared memory at `base + 128*i + 4*lambda` so every
lane reads its own bank, each lookup a shift + mask + load, two looked-up BF16 values packed
into one `mma.sync` operand register, no dequantised value written back [L SealKV H.1]. It
is elegant and it *loses at batch 1*. Their own limitation: "the main systems bottleneck is
lookup-table-based reconstruction in software: fewer payload bits save HBM traffic but not
the per-value shared-memory lookup, which caps further speedups" [L]. For us the same table
would cost ~8 wave-instructions/byte against our 0.94, and we have no `mma.sync`.

**A measured 2026 system decoding a 26B MoE at 500K on <=10 GB: I could not find one.**
The closest measured points, all on the same model family (Inkling-2-Mini, 26.4B / 5.4B
effective, 8 global KV slots):

| system | VRAM | context | decode | KV | note |
|---|---|---:|---:|---|---|
| Basalt, RTX 5090 | 32 GB | 400K | **108 tok/s** | FP8, 16.5 KiB/token | experts spilled to RAM [L] |
| Basalt, RTX 5060 Ti | 16 GB | 262K / 524K | 82.9 tok/s short-chat | FP8 | 1,080 of 3,072 experts in RAM [L] |
| Basalt, RTX 5060 Ti | 16 GB | 128K | 29 tok/s (official pack) | FP8 | [L] |
| Strata/llama.cpp, RTX 4070 | 12 GB | 128K | ~75 tok/s | FP8 | 3.92 GB/token, 455.8 GB/s roofline [L] |
| **this project, RX 6700** | **9.10 GB** | **500K** | **18.3 tok/s** (QA 1/10) | **q4, 10.2 KiB/token** | [M] |

Two things follow. (a) **Our byte representation is ahead of the commercial 2026 stack**:
10.2 KiB/token vs their 16.5, and 500K on 9.1 GB where they need 16-32. (b) **Their speed
comes from things we cannot have**: Blackwell FP4 tensor cores, CUDA programmatic dependent
launch, speculative decode - Basalt is 7x llama.cpp on a 5090 and *hard-aborts on anything
older than Blackwell* [L]. The portable part of their stack is graph-style replay, which we
already have.

So nothing beats it outright on our hardware. The win is internal - rows 1-3.

---

## 8. Arithmetic appendix

**(a) Where the 57 ms goes.** Bytes from the measured per-phase times and formats; rates are
the measured in-token rate for each term (cumulative ablation, [M] weight-path 1a, scaled to
the 57 ms / 8.70 GB row).

| term | bytes | rate | ms | share |
|---|---:|---:|---:|---:|
| global + SWA attention | 5.97 GB | 241 GB/s | 24.8 | 43% |
| dense projections (q,k,v,gate,O,rel) | 1.18 GB | 107 GB/s | 11.0 | 19% |
| experts (GU+DN) | 1.32 GB | 167 GB/s | 7.9 | 14% |
| head | 0.25 GB | 124 GB/s | 2.0 | 3.5% |
| ctrl + norms + conv + mix + copies | - | - | 3.6 | 6% |
| barrier coupling | - | 3.7 us x 2,104 | 7.8 | 14% |
| **total** | **8.72 GB** | **152.6 GB/s** | **57.1** | |

**14% of the token is barriers; the weight path is at 107-167 GB/s against an ALU ceiling of
176-187; the KV term is at 241-267 against a 660 GB/s ALU ceiling and is DRAM/MLP-bound.**

**(b) What the m=1-only wins are worth.**

| change | now | after | ms |
|---|---:|---:|---:|
| dense pre-fusion (107 -> 176 GB/s, the ALU ceiling) | 11.0 | 6.7 | **-4.3** |
| down projection + shape sweep (90 -> 140 GB/s) | 2.9 | 1.5 | **-1.4** |
| barriers 2,104 -> 1,200 | 7.8 | 4.5 | **-3.3** |
| V40 (-1.66 GB at 255 GB/s) | 24.8 | 18.3 | **-6.5** |
| **composed** | **57.1** | **41.6** | **-15.5** |

**41.6 ms = 24.4 tok/s at 7.04 GB (169 GB/s, 53%).** No new representation required.

**(c) Where the m=1 ceiling comes from, and what moves it.** Take every weight kernel to the
176 GB/s ALU ceiling and the KV stream at its measured 255 GB/s, with V40 bytes:

| term | bytes | rate | ms |
|---|---:|---:|---:|
| weights + experts (ALU-capped) | 2.81 GB | 176 GB/s | 15.9 |
| KV (V40 + K9) | 3.46 GB | 255 GB/s | 13.6 |
| head | 0.25 GB | 176 GB/s | 1.4 |
| ctrl/norms/conv/mix/copies | - | - | 3.6 |
| barriers (best case 1,200) | - | - | 4.5 |
| **floor** | **6.52 GB** | **167 GB/s** | **39.0** |

**39.0 ms = 26.0 tok/s = 55%.** The weight term is capped by the ISA budget of *this format*:
0.94 wave-instr/byte at 2.06 bpw. Three ways to move it, in cost order: (i) an int4-dot
format at the same bytes (row 9, 0.03 wave-instr/byte -> the term becomes DRAM-bound at
2.81/0.320 = 8.8 ms, floor 33.3 ms = 30.5 tok/s); (ii) R=4 query sharing, which gives the
same ALU relief but only on the m>=4 path; (iii) bytes, where each GB of KV is worth ~3.9 ms
and 3.46 GB is already the V40+K9 cell. **The 50 tok/s route is still more rows, but it is no
longer the only route past 55%.**

**(d) The pass roofline.** 12.8 GB at 58 GB/s = 221.5 ms. At 150 GB/s = 85 ms; at 255 =
50 ms. With A=3.21 and a 7 ms draft: **30.5 tok/s at 85 ms, 42.6 at 60 ms, 52.8 at 50 ms.**
With 9.5 GB (K9+V40): **33.5 / 46.5 / 57.0**. This is the 50 path, and it is entirely a
rate question - the acceptance gate is already closed at A(8)=3.2138 against 4.2.

**(e) The issue-rate calculation, repeatable in one line.**
`2,048 lane-ops / 68 B / 32 lanes = 0.941 wave-instr/byte`; `72 SIMD32 x 2.30e9 = 165.6 G/s`;
`165.6 / 0.941 = 176 GB/s`. With R query rows sharing the decode, divide by R.

---

## 9. What I could not find

1. **No measured case of iGPU+dGPU raising aggregate tok/s on a memory-bound decode.** Every
   case found is a capacity win or a regression. If one exists it will be compute-heavy
   (prefill), not decode.
2. **No hot-valid `sx` number, and the cold one does not fit the ISA budget** (266 GB/s would
   need 250 G wave-instr/s against a 176 G/s capacity). Until it is re-measured with
   per-dispatch timestamps inside one submit, -3.96 ms is a projection, not a result.
3. **No 2026 system at <=10 GB and 500K on this model.** Nearest is 16 GB at 262K/524K with
   FP8 KV (Basalt). Our 9.1 GB / 500K / q4 appears to be alone.
4. **No measured per-head bit-allocation result for this model.** The per-head error spread
   is measured; the allocation is not.
5. **No RDNA2-specific GEMV roofline paper.** The calibration is RDNA3 (hipEngine W7900)
   plus our own card. The RDNA2 numbers here are ours.
6. **No evidence a trellis / BMS / <=2-bit KV codec pays at m=1.** SealKV (0.68x) and
   TurboQuant (0.24x) are the two measurements found, both negative. Any paper reporting a
   batch-1 speedup for a low-bit KV codec is either batch>=8 or measuring bytes, not time.
7. **No Vulkan `cp.async`.** The overlap numbers cited are compute-compute (async queue) or
   copy-copy (DMA engines), not a fused copy-into-LDS primitive. The portable path is
   multi-buffered staging on a transfer queue.

---

## 10. Ten lines

1. The 47% is an **instruction-issue** loss on the weight path: IQ2_XXS needs 0.94
   wave-instructions per byte, so its ALU ceiling is **176-187 GB/s = 55-59% of DRAM**, and
   the hot kernel measures exactly there.
2. **Highest leverage: R=4 query sharing in the pass** - divide the 0.94 by R, make the
   weight term DRAM-bound, and the pass goes **58 -> 150-255 GB/s**. `ffn_r4.comp` exists;
   the split reduction is the missing half. Expected **150 GB/s, pass 85 ms, 30-33 tok/s**.
3. **Second: fuse the six dense pre-projections behind one x stage** - 107 -> 176 GB/s
   (the ALU ceiling), **-4.3 ms**, and 5 fewer barriers per visit. Fully bit-exact.
4. **Third: K9+V40 bytes** 8.70 -> **7.04 GB**, **-6.5 ms** at the KV rate of 255 GB/s.
   Cells measured; only the append path and the 500K fit are missing.
5. Expected GB/s: m=1 **169 at 7.04 GB (53%)**, pass **150**, and 255 on the pass if the
   reduction is split as well as shared.
6. The single cheapest experiment is **`ffn-r4-bench --sx --series`**: minutes of GPU, and
   it decides whether the one 266 GB/s kernel is real or the third collapsed-session
   artifact on this box.
7. The cheapest CPU-only experiment is the **per-head K allocation probe** (row 6): hours of
   CPU, ~10-15% of K bytes at constant error.
8. Do not build: a persistent megakernel, a fused 8-layer KV sweep, a <=2-bit per-value LUT
   KV codec, dp4a on IQ2_XXS, or an iGPU split. Each has a measured number closing it.
9. The wall is not L2 and not DRAM: **14% of the token is barriers, the weight term is at
   100% of its ISA budget, and the moves are more rows per weight read (R=4) or fewer
   instructions per byte at the same bpw (int4-dot, row 9).**
10. What I could not find: any system decoding this model at 500K on <=10 GB, any positive
    iGPU split, any hot-valid `sx` number, and any batch-1 speedup from a low-bit KV codec.
