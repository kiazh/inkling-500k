# Autonomous Inkling 500K report

Date: 2026-11-28. Scope: the RX 6700 10 GB / i7-8700 / 16 GB RAM / PCIe 3.0 Windows box,
Inkling 2 Mini UD-IQ2_XXS, no further weight quantization.

This report separates **measured**, **projected**, and **speculative**. The final verdict on
50 tok/s is in section 10.

## 0. Verdict in one page

- **Best verified external result:** 128K cold decode **19.76 tok/s** (llama.cpp b12810,
  129,434 prompt, prefill 24.63 tok/s, p50 50.08 ms, `truncated=false`).
- **500K prefill completed in the chunked engine.** True 48 visits, full MoE:
  **8,903.65 s = 148.4 min, 56.2 tok/s, 8.63 GB**. All 48 visits cos 1.0, 0 top-8
  mismatches; worst 1.477e-2 (blk.3 q4 sensitivity). The token stream wraps (max-context
  timing, not a coherent document), so 500K decode and quality are still unmeasured.
  llama.cpp still dies at **251,904 / 500,010 (50.4%)** with a device fault.
- **1M has no run.** The q4/q4 chunked engine fits on paper (7,099 MiB, 2.63 GiB expert
  cache), but the time projection is 40-68 h, beyond the 30 h budget.
- **Decode engine:** **38.423 tok/s** on the validated 1-key 48-visit graph;
  **31.732 tok/s** on the real `--ctx 4096` timing graph. External 128K remains 19.76.
- **50 tok/s at 500K is not achieved and not claimed.** Global cross-pass KV sharing cuts
  **storage** to ~2.26 GB, but every global visit still reads K/V: **8 x 576 MB = 4.608
  GB/token**, so read traffic stays **7.466 GB/token = 34.2 tok/s at 255 GB/s**. The 32K
  +2.3% decode (not +16%) confirms it. The remaining costs are MoE 12.6 ms, attention 4.7,
  dense 4.5, control 2.4, head 2.7, barrier ~1-2 ms. **50 needs read reduction, not slot
  sharing.**
- **Quality:** the 2-bit model is unchanged. Global KV sharing costs **+6.3% PPL**
  (8.3848 -> 8.9100) at 32K; 500K quality is unmeasured. No full-quality evaluation exists.

## 1. Hardware and model

| Item | Value |
|---|---|
| GPU | AMD RX 6700 10 GB, 320 GB/s, gfx1030, no matrix cores |
| CPU / RAM | i7-8700 6C/12T, 16 GB DDR4 |
| Link | PCIe 3.0 x16, pinned upload 12.7 GB/s |
| Model | Inkling 2 Mini UD-IQ2_XXS, 8,486,237,632 bytes |
| Params | 26.07 B total, ~3.4 B active/token |
| Loop | 6 prelude + 3x12 core + 6 postlude = 48 visits |
| Attention | 24 Q / 8 KV heads; 8 global visits + 40 SWA (window 1024) |
| Experts | 128/layer, 8 active; mixed IQ1_S/IQ2_XXS/XS/S + Q2_0/NVFP4 |
| Context | 1,048,576 trained |

Exact weights/token: attention 1,246 MB, experts 920 MB, loop control 341 MB, FFN/router
57 MB, head 246 MB = **2,811 MB weights** + **4,655 MB q4 KV** = **7,466 MB/token**.
At 255 GB/s: 29.28 ms = 34.2 tok/s. Global cross-pass KV sharing cuts **storage** (global
KV 8 -> 4 slots), but each of the 8 global visits still reads 576 MB, so **read traffic
stays 7.466 GB/token = 34.2 tok/s at 255 GB/s**. The 32K decode +2.3% (not +16%) confirms
it: sharing is a VRAM/headroom lever, not a read lever.

## 2. Verified long-context ladder (llama.cpp b12810)

| Context | KV | Prompt | Prefill | Decode | Status |
|---:|---|---:|---:|---:|---|
| 4K | q4_0 | 3,843 | 173.9 | 36.8 | PASS |
| 32K | q4_0 | 32,554 | 25.11 | 22.57 | PASS |
| 64K | q4_0 | 64,526 | 20.52 | 20.84 | PASS |
| **128K** | **q4_0, ncmoe6** | **129,434** | **24.63** | **19.76** | **PASS** |
| 128K | q4_0, ncmoe2 | 104,448 | 16.04 | - | FAIL device lost |
| 500K | q4_0, ncmoe14 | 88,064 | 10.36 avg | - | FAIL device lost |
| 500K | q4_0 + global share, ub256 | 122,880 | 11.41 last | - | FAIL device lost |
| 500K | q4_0 + global share, ub128 | **251,904** | 7.24 avg | - | FAIL device fault |

128K pass: `cold-128k-q4-ub256-ncmoe6`, KV 1,188 + 56 MiB, compute 493 MiB, 14 splits,
`cache_n=0`, `truncated=false`, coherent summary output.

500K ub128 failure: 34,846 s (9.68 h), 251,904/500,010 (50.4%), last 2,048 at 4.29 tok/s,
`device fault on Vulkan0: No fault detected` -> device lost after a graph reallocation.
Memory was flat for the final 7 h: adapter 9,174.0 MiB dedicated, 1,412.4 shared,
2,200.5 available, page file 2,983 MiB (delta -496). This is a GPU driver/device hang, not
host RAM pressure.

## 3. Prefill engine (Rust/Vulkan)

Prefill GEMM (`prefill_gemm.comp`, 128 rows x 64 tokens, dequant tile once, 4x8 micro-tile):

| Type | Speedup vs GEMV | TFLOP/s |
|---|---:|---:|
| Q8_0 | 9.3x | 4.53 |
| Q6_K | 27.1x | 4.12 |
| q4_0 | 7.0x | 4.73 |
| IQ1_S | 8.1x | 4.91 |

500K weight matmul projects **15.0-15.6 min**. Prefill attention (`attn_prefill.comp`,
q4 KV, causal, online softmax): 500K, M=256 = **876 ms/layer, 1.795 TFLOP/s**, 8 global
layers **114 min**; correctness 8.6e-8 to 1.4e-7 vs CPU/decode.

Full chunked prefill:

| Chain | 16K chunk | tok/s |
|---|---:|---:|
| 4 layers, full MoE | 3,644.7 ms | 4,495 |
| 24 pass-0 layers, full MoE | 36,476.8 ms | 449 |
| **True 48 visits, full MoE** | **62,718.3 ms** | **261** |

48-visit validation: all visits cos 1.0, top-8 id mismatches 0, worst 1.477e-2 (known blk.3
q4 byte sensitivity). 8.40 GB device.

Measured chunked prefill (true 48 visits, full MoE, 48-slot checkpoint, SWA ring, 11/17
share): 32K 136.29 s/240.4 tok/s; 64K 355.29/184.5; 128K 834.05/157.2; **500K 8,903.65 s =
148.4 min / 56.2 tok/s, 8.63 GB**. GPU sum 8,504.84 s; checkpoint 2,619 MB at 500K. The
timing run wraps the token stream, so this is not coherent 500K text. Decode is separate.

500K fit edge: 8 global slots 5.24 GB + 40 full SWA slots 26.2 GB vs 9.26 GB idle. The fix:
SWA ring 1,088 keys (56 MB) + global 11/17 share (8 -> 4 slots, 2.62 GB) = 2.68 GB KV,
**~8.0 GB total**. Those two kernels and the 48-slot checkpoint writer are the current
build.

Arena plan for 16K/500K: 4,349.4 MiB used of 4,400 (dense 723.2 + core experts 7-17
3,472.9 + rings/head), KV 2,495.1 (44 slots), device total **7,691.1 MiB = 81.55%**, headroom
**1,739.9 MiB**. Expert stream 4,201.9 MiB/chunk at 346.9 ms, 1.56% of the 22.27 s expert
GEMM; 14.2x margin.

## 4. Decode engine (Rust/Vulkan)

One process, one command buffer, 48 visits, persistent weight cache, GPU routing, dynamic
expert offsets.

| Graph | GPU / total ms | tok/s | Validation |
|---|---:|---:|---|
| M11 baseline | 40.89 / 42.79 | 23.37 | reference |
| M14 final 1-key | **25.96 / 26.71** | **37.434** | token 149877, top5 exact, cos 0.9999463 |
| M14 real `--ctx 4096` | **30.65 / 31.51** | **31.732** | timing graph, KV zero-filled |

Profile (timestamps invalid on this driver; isolated dispatches/ablations): MoE **12.6 ms**
(gate/up 104 us at 118 GB/s, down 145 us at 82 GB/s/visit), dense 4.5, attention 3.2 stub /
4.7 at 4K, control 2.4, head 2.74 (246 MB, 91 GB/s), barrier/sync ~7 ms (~1,400 dispatches).

Kept wins: parallel router 92 -> 7.8-9.4 us/visit (4.4 ms/token); warp head 6 -> 1-2.7 ms;
Q8_0 warp 1.75x; barrier regrouping 35.19 -> 32.27 ms; O/wsum fusions; control 12 -> 4
barriers.

## 5. What failed or was rejected (measured)

| Path | Result | Verdict |
|---|---|---|
| llama.cpp 500K stock | 88,064/500,010, device lost | failed |
| llama.cpp 500K ub256 global | 122,880/500,010, device lost | failed |
| llama.cpp 500K ub128 global | 251,904/500,010, device fault | failed |
| Early exit loop.count=2 | +34% speed, PPL 8.3848 -> 14.4907 (+72.8%), degenerate | rejected |
| Early exit count=4 | PPL +68.1% | rejected |
| Nov KV: bias-first | bias clamps 128,001/129,025 keys; top25 32% mass/18.45% err | rejected |
| Novel KV: low-rank | rank-64 residual 34.9% K / 33.5% V; 18.0% mean/92.6% worst | rejected |
| Novel KV hybrid | 2.90% mean/22.7% worst at 68.5 B/key | rejected |
| Cross-layer KV synthesis | 11/17 share PPL 10.8074 (+28.9%); rank-4 10.2848 (+22.7%); gate 9.2 | rejected |
| Sparse shared 25% q2 | 5.65% output error, worst 21%; 13.4 ms/8 | below quality/speed target |
| Per-head sparse 25% | 2.07% error but ~15 ms/8 (58% union) | no speed win |
| Cross-pass spec (ngram) | 4.79 tok/s vs 36.30 = 0.136x; 67 graph reallocs | rejected |
| DSpark old drafter | 48.4% acceptance, slower; mainline format mismatch | rejected |
| Cross-pass weight reuse | Y_p is a cut vertex; wavefront illegal | rejected |
| llama.cpp `--cache-ram 0` | neutral: 27.89 vs 28.12 at 4K; 26.07 vs 26.09 at 32K | neutral |
| llama.cpp `--parallel 1` | neutral | neutral |
| Manual outer-expert pinning | 22.42/21.03 vs 28.12/26.09 | slower |
| Global 3-query norm / conv taps | bugs fixed; correctness restored | fixed |
| Bias precompute table | correct but 1.5x slower | rejected |
| 64-key smem K/V | correct, neutral | rejected |
| Expert warp remap | 0.134 vs 0.069 ms (2x slower) | rejected |
| 28-row expert batches | bit-identical, neutral/Q2 -11% | not shipped |
| 3 Q heads/KV | 4.60-4.88 vs 0.25 ms at 4K | 18x slower |
| Head variants | 1.79-1.99 ms; 2-row 3.7% faster | not shipped |
| 64 MB staging | host heap exhausted at 4.07 GB | reverted |

## 6. Quality

- 4K PPL: unshared **8.3848**; global cross-pass share **8.9100 (+6.27%)**.
- 28,672-token PPL: 8.5989 -> 9.1488 (+6.39%).
- Per-layer precision variants do not recover the gap: k8v4 8.9048, k4v8 8.8957, k5v5
  8.8991, k8v8 8.8860 (recovers 4.6% of the gap); q8/q8 KV is 3,234.75 MiB, over the 3.0 GB
  gate. The loss is sharing content, not KV quantization.
- 32K decode remains coherent at temp 1.0; global share 30.44 -> 31.14 tok/s.
- 500K quality is **not measured**: the runs fail before decode. 1M quality is not measured.
- The 2-bit model is unchanged. No further weight quantization was performed.

## 7. 1M context

- q4/q4 chunked engine: KV 5,170 + dense 931.6 + embd 234.7 + staging 476.8 + workspace
  286.1 = **7,099.2 MiB of 10,240**, leaving 2,628.8 MiB expert cache. Fits.
- q8 shared: 9,147.2 MiB, 581 MiB cache. Fits tight. Uniform q8 is 995 MiB over.
- llama.cpp at 1M: 1,265.8 MiB dedicated / 2,304.4 MiB GPU-visible over at best
  (ub64/ncmoe8); no ncmoe/ub placement closes it.
- Checkpoints: q4 80 MiB/chunk x64 = 5.37 GB; q8-shared 7.52 GB.
- Time: 9.11 h component budget, 40.3 h flat / ~68 h at the 500K late marginal; over 1,800
  min. The 48-visit non-attention path is unmeasured.
- **1M is capacity-feasible only in the chunked engine, not time-feasible on this box.**

## 8. Expert cache / placement

316 decode tokens, 30 host-layer visits/token (0-13, core 6-13 3x): reuse p50 245 MiB,
p90 1,172 MiB; 81.5% repeats within 4 tokens. Per-layer top-64 experts cover 95.4% of
requests; a 4 GiB cache covers 58% of weights but ~96% of requests. Replay 16.4 MB/token /
1.3 ms at 12.7 GB/s; serial model 35.1 ms = 28.5 tok/s. Predictors: prev-visit 53.9%,
prev-token 47.1%, prev-layer 49.1%, union 60.1%, exact <1%. Do not pin all 3x core
(96.6 MB/token/7.6 ms); use value-density (897 core + 701 outer at 3.5 GiB). 4 GiB/500K fit
is 10.50 GB vs 10.74.

## 9. Commits

Key commits (chronological, short):

- `821e3da` 128K cold pass, 19.76 tok/s
- `d2ea04d` 500K cold failure at 17.6%
- `3f9ac26` Rust Vulkan kernels: 187 GB/s MoE, 311 GB/s KV
- `0d51703` PCIe 3.0: 12.7 GB/s
- `8c4dcad` IQ1_S GPU kernel: 41.4 GB/s
- `b5dfafc` Real q4 KV attention: 18.1 ms at 500K
- `3899fc4` Q2_0 kernel, faster IQ1_S, real mixed expert types
- `f17e9a6` IQ2_XXS/XS/S: 125/118/89 GB/s
- `4ea572c` Correct two-pass loop; 40 not supported at the time
- `824e299` Overlap measured: two queues serialize
- `3df64a4` Cross-pass KV sharing
- `05a1db2` 500K fits at ncmoe8
- `764d67a` Prefill attention: 1.79-1.81 TFLOP/s
- `ab696d5` Prefill GEMM: 4.1-4.9 TFLOP/s
- `b741e9b` Chunked prefill: 16K blk.5, 84 MB checkpoints
- `13942a3` SWA fixed: 24-layer attention 1,389 tok/s
- `2729b50` 4-layer full MoE: 4,495 tok/s
- `70ff37d` 24-layer full MoE: 449 tok/s
- `2c14200` True 48 visits: 261 tok/s, 500K projection 105 min
- `2745a86` 500K chunked prefill completed: 148.4 min / 56.2 tok/s, 8.63 GB
- `ef3a665` Decode 23.37 -> 35.0 tok/s
- `3aeac34` Real 4K 30.24 tok/s
- `3f6afac` M14 final: 37.434 1-key, 31.732 real 4K
- `22f0778` Arena: 16K/500K 7,691 MiB, 1,739.9 headroom
- `28fb02d` Expert cache trace: 4 GiB/96% requests, 28.5 tok/s serial
- `6895805` 1M budget: capacity only
- `708c39a` Quality harness: PPL/needle/coherence
- `65a49aa` Chunked 500K runner + resume
- `7751dba` Early exit rejected (+72.8% PPL)
- `e6cf9fb` Spec decode parked (0.136x)
- `2b32b70` Loop reuse: dependency proof, illegal
- `73ca48d` Sparse 128K real gate
- `f9971fd` KV precision rejected (4.6% recovery)
- `6e513b3` Cross-layer KV synthesis rejected (+22.7% PPL best)
- `671c702` M15/M16: expert warp refuted; codebook is the target
- `b47bced` Correct 50 slot budget (later corrected: sharing is storage, not reads)
- `c50c83e` Permanent innovation/no-hard-wall charter

## 10. Honest verdict on 50 tok/s

**50 tok/s at 500K is not measured and is not claimed.**

What is true:

- The external verified result remains **128K at 19.76 tok/s**.
- The Rust engine reaches **38.423 tok/s on the 1-key graph** and **31.732 tok/s on the
  real 4K timing graph**.
- Global cross-pass KV sharing cuts **storage** to ~2.26 GB, but every global visit still
  reads K/V: **8 x 576 MB = 4.608 GB/token**, so read traffic stays **7.466 GB/token =
  34.2 tok/s at 255 GB/s**. The 32K +2.3% decode (not +16%) confirms it. **50 needs read
  reduction, not slot sharing.**
- Cross-layer KV synthesis failed the quality gate: 11/17 share **10.8074 (+28.9%)**,
  rank-4 correction **10.2848 (+22.7%)**, gate 9.2; full-rank K relerr 0.787, rank-4 0.941,
  V 0.930.
- The current decode profile is MoE 12.6 ms, attention 4.7, dense 4.5, control 2.4, head
  2.7, barrier ~1-2 ms. To reach 50, the KV read must fall, or the attention/compute path
  must change representation.
- The prefill side is complete: **500K in 148.4 min / 56.2 tok/s** at 8.63 GB; 16K 261 tok/s,
  128K 157.2. Decode and quality at 500K are the remaining measurements.
- 1M is capacity-feasible only in the chunked engine; time is 40-68 h, not 30 h.
- Quality cost is real: +6.3% PPL from global sharing; 500K quality is unmeasured.

So the honest verdict is:

**500K prefill is complete: 148.4 min / 56.2 tok/s, 8.63 GB.** 50 tok/s at 500K decode is
an open read-reduction target — not a measured result, and not yet earned.** The next gates
are 500K decode from the checkpoint/real prompt, a real quality evaluation, read-side KV
work (adjacent-layer pairs, V-only, trained query-conditioned synthesizer), and the expert
GEMV structure.

No "hard wall" is recorded. The failed approaches are data, and the next representations
are already specified.
