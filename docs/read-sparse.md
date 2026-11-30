> **Correction 2026-11-29 (q4_0 nibble order).** Every analyzer before `attn-ports` decoded
> q4_0 nibbles as dims `2j, 2j+1`; llama.cpp's layout is `j, j+16`. A 20,063-block
> re-encode test reproduces the dump byte-for-byte under the standard layout (100.0000%)
> and never under the old one (0.0000%), so the old dequant permuted the 128 head dims
> inside every 32-value block of K and V while leaving Q unpermuted. Re-measured on the same
> dump with the correct layout: per-head exact top-25% is **1.27% at 44.08% union** (was
> 1.22% at 49.36%) and top-10% is **3.41% at 20.66% union** (was 3.36% at 23.06%). The error
> curve survives; **the union was overstated by 2.4-5.3 points**, so every bytes/token
> figure below that uses 49.36% should use 44.08%. The permuted numbers were statistically
> valid (a consistent K/V permutation is equivalent to a permuted query) but were not the
> model's own dims. See `docs/ports-kv.md` and `results/raw/ports/layout-check.txt`.
# Read-side KV selector: measured union, gate pass, and the scan that eats it

Status: offline CPU analysis on the real 128K dump (`results/raw/sparse-128k-final/dump`,
layer `il=5`, 128 queries, 129,152 keys, 3,072 query-head pairs), 2026-11-29. No GPU job
was run; the 500K decode owns the card. No 40/50 tok/s claim.

The question: per-head top-f selection has the quality (2.07% at 25%) but was thought to
read a 58% GQA union of KV bytes, which made it a 1.7x design. The 58% figure is wrong.
The measured union is **49.36%**, and the union-softmax output is **1.22%** at 25%.
The byte-feasible 2-bit selector passes the <=5% mean / <=60% union gate at **23.06%**
union, but the selector scan (9.05 ms / 8 visits) is now the attention bottleneck.

## Verdict first

1. **The old 58% union was the independent-set expectation, not a measurement.**
   `1 - (1 - 0.25)^3 = 57.8%`. The measured union of the 3 query-head top-25% sets is
   **49.36%** (last query 49.86%). The union fraction is stable across candidate windows:
   **49.21 / 49.25 / 49.29 / 49.34 / 49.36%** at N = 8K / 16K / 32K / 64K / 129K. The
   500K projection at 25% is therefore ~49.4% mean (49.9% at the last query), not 58%.

2. **Per-head exact top-25%, union read, passes the 50% ideal.** Own-set error 2.07%
   (reproduces the prior gate), union-softmax error **1.22%**, union **49.36% =
   2.27 GB/token**. Captured union mass 94.86% (the own-set mass is the prior 91.4%).
   At 25% bytes the union output is better than the own-set output because the other two
   heads' keys are real keys with real weight.

3. **The 2-bit per-head selector passes the gate at 10%:** 4.44% mean, 24.4% worst,
   p90 8.46%, p99 13.44%, union **23.06% = 1.06 GB/token**. This is 4.3x fewer KV bytes
   than dense and meets both the <=5% mean / <=60% union gate and the <=50% union ideal.
   The catch is the worst pair: 24.4% at (t=25, h=0), the same hard head as before.

4. **The quality-safe point is 25% per-head q2:** 1.68% mean, 11.0% worst, 49.34% union
   (2.27 GB). If the mean alone is the gate, 10% is enough; if a ~10-25% worst pair matters,
   use 20-25%.

5. **Per-head beats shared at the same mean error, but not by a factor.** Shared q2 25%
   reproduces **5.65% at 25.0%** bytes; shared needs **30%** for 4.76%. Per-head q2 10%
   gives 4.44% at 23.06%. At the 5% gate that is ~7 points of union saved (23 vs 30),
   i.e. ~0.32 GB/token, ~1.3 ms. Shared 50% q2 is 2.46% at 50% bytes; per-head 25% q2 is
   1.68% at 49.34%.

6. **Per-KV-head allocation helps most at tight targets.** Greedy is within 0.4 points of
   the exact DP. At a 3% mean target: **32.39% union, 2.99%, worst 18.1%** (DP fractions
   15/10/15/10/15/15/20/20%). At 2%: 42.57% union, 2.00%, worst 14.0%. At 5%: 20.25%
   union, 4.97%, worst 24.4%, but the allocation leaves kv1/5/7 at 6.43/5.46/6.17% mean
   while the other heads pay for it. **The 5% allocation is a mean-only artifact; the 3%
   allocation is the balanced one.**

7. **The gate passes; 50 tok/s does not follow.** With the measured q2 scan
   (9.05 ms / 8 visits) and a union gather at the dense 255 GB/s (unbuilt; see below) the
   attention time is 13.24 ms at 10% per-head (vs 18.07 ms dense), 17.99 ms at 25% (a wash),
   12.71 ms at the 5% allocation. On the handoff's measured component floor (attention +
   experts 9.25 + dense 7.0) that is **~33.9 tok/s** at 10%,
   ~29.2 at 25%, ~34.5 at the 5% allocation. The 1-bit scan would be ~4.5 ms **only if the
   scan were byte-bound**; it is ALU-bound, so that is speculative. The optimistic 1-bit
   selector at the 5% allocation (27.34% union) is 9.48 ms attention, ~38.9 tok/s. No 50
   claim: 50 needs attention <=3.75 ms on this floor, which needs a union near/under 20%
   **and** a near-free scan (or a faster expert/dense path).

## What was measured

| Item | Value |
|---|---|
| Dump | `results/raw/sparse-128k-final/dump`, layer 5 (global attention), prelude-only build |
| Queries / keys | 128 / 129,152 valid (129,280 padded) |
| Pairs | 128 x 24 = 3,072 |
| K/V | exact dequant of the model q4_0 cache, 72 B/key/head |
| Bias | exact 1,025-tap learned relative-position table + per-(query,key) index |
| Selector copies | q2: 4-level 2-bit K sketch, 36 B/key; q1: sign K sketch, 18 B/key |
| Metric | `||sparse - dense||_2 / ||dense||_2` over the 128-dim attention output, renormalized over the read set |
| Union | per KV head, union of its 3 query heads' top-f sets; bytes = sum of the 8 unions / dense |
| Union check | t=0, kv=0, f=0.25: stamp count = HashSet count = 66,009 (51.16%) |

The analyzer is `rust-engine/src/bin/attn-readsel.rs`. It reproduces the published
anchors: per-head 25% own-set error 2.07%, shared exact 25% 4.90%, shared q2 25% 5.65%.

## Per-head exact top-f, union read

`sel_err` is the head's own top-f set (the selector ceiling; 25% = 2.07%). `out_err` is
the union-softmax output that a kernel actually computes. `mass` is the union mass.
Bytes are at 500K (8 global visits); time is KV read only at 255 GB/s.

| f | mass | sel_err | **out_err** | p90 | p99 | worst (t,h) | union | GB/token | KV ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 0.776 | 6.86% | **5.53%** | 11.62% | 19.65% | 32.13% (25,0) | 12.33% | 0.568 | 2.23 |
| 10% | 0.858 | 4.54% | **3.36%** | 7.67% | 12.33% | 21.77% (25,0) | 23.06% | 1.062 | 4.17 |
| 15% | 0.901 | 3.36% | **2.30%** | 5.51% | 8.87% | 15.89% (25,0) | 32.70% | 1.507 | 5.91 |
| 20% | 0.929 | 2.60% | **1.66%** | 4.11% | 6.66% | 12.04% (25,0) | 41.44% | 1.909 | 7.49 |
| **25%** | **0.949** | **2.07%** | **1.22%** | 3.10% | 5.22% | 9.28% (25,0) | **49.36%** | **2.275** | **8.92** |
| 30% | 0.962 | 1.67% | **0.91%** | 2.40% | 4.15% | 7.30% (25,0) | 56.55% | 2.606 | 10.22 |
| 35% | 0.972 | 1.35% | 0.68% | 1.82% | 3.32% | 5.73% (25,0) | 63.05% | 2.906 | 11.39 |
| 40% | 0.980 | 1.10% | 0.51% | 1.38% | 2.68% | 4.53% (55,0) | 68.91% | 3.176 | 12.45 |
| 50% | 0.990 | 0.72% | 0.28% | 0.76% | 1.69% | 2.85% (55,0) | 78.86% | 3.634 | 14.25 |

The union fraction is the key correction: at 25% it is 49.36%, not 58%. The full CSV/JSON
include 5-50% in 5% steps.

## The 2-bit selector (the byte-feasible design)

The selector scores `scale * q . K_q2 + bias`, takes the per-query-head top-f, reads the
union of exact q4 K/V, and computes exact weights over the union.

| f | mass | out_err | p90 | p99 | worst (t,h) | union | GB/token | KV ms | +q2 scan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 0.683 | 7.25% | 13.12% | 21.44% | 35.01% (25,0) | 12.34% | 0.569 | 2.23 | 11.30 |
| **10%** | **0.789** | **4.44%** | **8.46%** | **13.44%** | **24.40% (25,0)** | **23.06%** | **1.063** | **4.17** | **13.24** |
| 15% | 0.849 | 3.08% | 6.22% | 9.60% | 18.13% (25,0) | 32.70% | 1.507 | 5.91 | 14.98 |
| 20% | 0.889 | 2.25% | 4.73% | 7.27% | 14.00% (25,0) | 41.42% | 1.909 | 7.49 | 16.56 |
| **25%** | **0.917** | **1.68%** | **3.68%** | **5.59%** | **11.00% (25,0)** | **49.34%** | **2.273** | **8.92** | **17.99** |
| 30% | 0.938 | 1.28% | 2.86% | 4.42% | 8.65% (25,0) | 56.51% | 2.604 | 10.21 | 19.28 |

The 1-bit selector is worse at the same bytes but is the cheap-scan option:

| f | mass | out_err | p90 | p99 | worst (t,h) | union | GB/token | KV + q1 scan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | 0.732 | 5.90% | 10.38% | 16.33% | 26.95% (25,0) | 23.01% | 1.060 | 8.69 |
| 15% | 0.806 | 4.08% | 7.38% | 11.66% | 21.19% (101,6) | 32.66% | 1.505 | 10.44 |
| 20% | 0.856 | 2.97% | 5.57% | 9.13% | 16.95% (101,6) | 41.39% | 1.907 | 12.02 |
| 25% | 0.892 | 2.23% | 4.30% | 7.13% | 13.76% (101,6) | 49.33% | 2.273 | 13.45 |

At 15% the 1-bit selector is 4.08% mean at 32.66% union: the gate passes, but the q1 scan
time is an optimistic byte-proportional projection.

## Shared budget (one set per KV head)

Ranked by the max of the 3 heads' scores, key granularity (page=1), exact weights over the
selected set. This is the prior design; it is the comparison, not the winner.

| f | q2 err | q2 worst | exact err | exact worst | bytes | KV ms | +q2 scan |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 15.32% | 98.89% | 13.36% | 83.06% | 5% | 0.90 | 9.97 |
| 10% | 10.75% | 70.01% | 9.37% | 58.33% | 10% | 1.81 | 10.88 |
| 15% | 8.35% | 53.92% | 7.27% | 50.27% | 15% | 2.71 | 11.78 |
| 20% | 6.80% | 45.97% | 5.90% | 46.20% | 20% | 3.61 | 12.69 |
| **25%** | **5.65%** | **37.53%** | **4.90%** | **45.85%** | **25%** | **4.52** | **13.59** |
| 30% | 4.76% | 35.42% | 4.11% | 44.68% | 30% | 5.42 | 14.49 |
| 40% | 3.43% | 30.45% | 2.93% | 42.66% | 40% | 7.23 | 16.30 |
| 50% | 2.46% | 23.91% | 2.08% | 36.76% | 50% | 9.04 | 18.11 |

The q2 25% row reproduces the published 5.65% exactly. Shared needs 30% for a mean <=5%.
Per-head 10% is 4.44% at 23.06%: better mean, fewer bytes. At the same mean error the
per-head union saves ~7 points of KV.

## Per-KV-head allocation

The per-KV-head union is additive across the 8 heads, so an exact DP over the 8 heads'
error/union curves is cheap. Greedy is within 0.4 points of the DP, so the simple rule is
enough. Fractions are per head (applied to all 3 query heads of that KV head); targets are
the mean union-softmax error over 3,072 pairs.

| Target | Method | Fractions (kv0..7) | Mean | Worst | Union | GB/token | KV ms |
|---:|---|---|---:|---:|---:|---:|---:|
| 2% | uniform q2 25% | 25/25/25/25/25/25/25/25 | 1.68% | 11.00% | 49.34% | 2.273 | 8.92 |
| 2% | greedy q2 | 25/20/20/10/15/25/25/30 | 1.96% | 12.95% | 42.94% | 1.978 | 7.76 |
| 2% | **DP q2** | **20/15/20/10/15/30/30/30** | **2.00%** | **14.00%** | **42.57%** | **1.962** | **7.69** |
| 3% | uniform q2 20% | 20/20/20/20/20/20/20/20 | 2.25% | 14.00% | 41.42% | 1.909 | 7.49 |
| 3% | greedy q2 | 15/15/15/10/10/15/20/20 | 2.96% | 18.13% | 32.55% | 1.500 | 5.88 |
| 3% | **DP q2** | **15/10/15/10/15/15/20/20** | **2.99%** | **18.13%** | **32.39%** | **1.492** | **5.85** |
| 4% | DP q2 | 10/10/15/5/10/10/15/15 | 4.00% | 24.40% | 25.33% | 1.167 | 4.58 |
| 5% | uniform q2 10% | 10/10/10/10/10/10/10/10 | 4.44% | 24.40% | 23.06% | 1.063 | 4.17 |
| 5% | greedy q2 | 10/10/10/5/5/5/15/10 | 4.96% | 24.40% | 20.28% | 0.934 | 3.66 |
| 5% | **DP q2** | **10/5/10/5/5/10/15/10** | **4.97%** | **24.40%** | **20.25%** | **0.933** | **3.66** |
| 5% | DP exact (oracle) | 5/5/5/5/5/5/15/5 | 4.98% | 32.13% | 14.72% | 0.678 | 2.66 |

The 5% q2 row is mean-only: kv0/1/5/7 sit at 5.48/6.43/5.46/6.17% mean, paid down by kv3
(2.62%) and kv6 (4.03%). The 3% DP allocation is balanced (all 8 heads <=4.1% mean) and is
the recommended allocation if per-head quality matters. The exact-selection 5% row is
worse: kv0/2/5/7 at 7.55/5.92/7.35/8.49% mean. It is not a safe design.

## Gate

| Gate | Requirement | Best measured point | Result |
|---|---|---|---|
| Mean gate | <=5% mean, <=60% union (<=2.8 GB) | q2 10%: 4.44% mean, 23.06% union, 1.063 GB | **PASS** |
| Ideal | <=50% union (<=2.3 GB), <=5% mean | q2 10%: 23.06%, 4.44%, 1.063 GB; q2 25%: 49.34%, 1.68%, 2.273 GB | **PASS** |
| 1-bit gate | <=5% mean, <=60% union | q1 15%: 4.08%, 32.66%, 1.505 GB | PASS (scan time speculative) |
| 8 ms attention | <=8 ms attention | ~12.7 ms (q2 5% alloc) or ~9.5 ms (q1 5% alloc, projected) | **NOT MET** |
| 50 tok/s | <=20 ms token | ~33.9 tok/s floor at q2 10% | **NOT CLAIMED** |

The 2.3 GB ideal is met on the mean at q2 25% (2.273 GB). At the last query the q2 union
is 50.02% = 2.305 GB, 1 MB over the 2.3 GB ideal; the exact-selection last query is 49.86%
= 2.298 GB. Quality does **not** require >=80% union: the 5% mean is reached at 23.06%
(q2) and 32.66% (q1). The full 5-50% curve is in `perhead-exact.csv`, `perhead-q2.csv`,
`perhead-q1.csv`, and `shared.csv`; the >=80% region is only needed for a worst-pair bound
near 2-3%. The 50% per-head point (78.86% union) has a 2.85% worst pair.

## Union scaling toward 500K

The 500K union cannot be measured without a 500K dump. The probe selects each head's
top-25% within the last N keys of the same 129K dump and measures the 3-head union:

| N | exact union | q2 union | independent 1-(1-f)^3 |
|---:|---:|---:|---:|
| 8,192 | 49.21% | 49.32% | 57.81% |
| 16,384 | 49.25% | 49.30% | 57.81% |
| 32,768 | 49.29% | 49.32% | 57.81% |
| 65,536 | 49.34% | 49.33% | 57.81% |
| 129,152 | 49.36% | 49.34% | 57.81% |

The union fraction is flat to 0.15 points over a 16x change in window size. That is
evidence that the union is a property of the 3 heads' selection correlation, not a
small-context artifact, and supports the 49.4% projection for 500K. It is still a
projection: the real 500K query state and the layer's 500K score distribution are not in
this dump.

## 500K byte and time projection

Dense KV per token is 8 visits x 576 MB = 4.608 GB. The union read is `4.608 x u` GB;
the KV time at the measured dense q4 attention rate is 18.07 x u ms. The q2 scan is
144 MB/visit x 8 = 1.152 GB/token; at the measured 127 GB/s scan rate that is 9.05 ms.
The 1-bit copy would be 0.576 GB (4.54 ms if byte-proportional; not measured).

| Design | union | KV GB | KV ms | scan used | attention ms |
|---|---:|---:|---:|---|---:|
| dense q4 | 100% | 4.608 | 18.07 | - | 18.07 |
| per-head exact 25% | 49.36% | 2.275 | 8.92 | q2 9.05 | 17.99 |
| per-head q2 10% | 23.06% | 1.063 | 4.17 | q2 9.05 | **13.24** |
| per-head q2 25% | 49.34% | 2.273 | 8.92 | q2 9.05 | 17.99 |
| per-head q1 15% | 32.66% | 1.505 | 5.90 | q1 4.54* | 10.44 |
| allocation q2 3% | 32.39% | 1.492 | 5.85 | q2 9.05 | 14.92 |
| allocation q2 5% | 20.25% | 0.933 | 3.66 | q2 9.05 | 12.73 |
| allocation q1 5% | 27.34% | 1.260 | 4.94 | q1 4.54* | 9.48 |
| shared q2 30% | 30.00% | 1.382 | 5.42 | q2 9.05 | 14.49 |

\* The 1-bit scan time is an optimistic byte-proportional projection (0.576 GB at
127 GB/s). The scan is ALU-bound, so it may not be 2x faster; this row is not measured.

The q2 scan is the fixed cost. At 25% per-head the scan exactly cancels the KV saving
(17.99 vs 18.07 ms); at 10% the design wins 4.8 ms (13.24 vs 18.07). The 1-bit column is
optimistic: the scan is ALU/latency-bound, not DRAM-bound (the measured q2 scan is
127 GB/s), so a 1-bit copy may not run 2x faster. It is not measured.

**Both times assume kernels that do not exist.** The union gather is assumed to stream at
the dense 255 GB/s. The only measured sparse gather (one workgroup, 25% contiguous) is
**34 GB/s**, 12.6 ms/layer, and it is latency-bound. If the chunked gather reaches only
127 GB/s, the 10% design is 8.37 ms KV + 9.05 scan = 17.42 ms, i.e. no win over dense; at
34 GB/s it is far worse. The per-head global top-k selector is also unbuilt: the current
kernel caps 32 candidates per block and has top-256 recall 0.036. The table above is a
ceiling, not a measurement. The 8 ms gate and 50 tok/s both require the gather and the
scan to be built and measured; the quality/bytes gate does not.

On the handoff's measured component floor (experts 9.25 ms + dense 7.0 ms), the token time
**if both unbuilt attention kernels hit their assumed rates** is:

| Attention design | Token floor | tok/s |
|---|---:|---:|
| dense | 17.54 + 16.25 = 33.79 ms | 29.6 |
| per-head q2 10% | 13.24 + 16.25 = 29.49 ms | 33.9 |
| per-head q2 25% | 17.99 + 16.25 = 34.24 ms | 29.2 |
| allocation q2 5% | 12.73 + 16.25 = 28.98 ms | 34.5 |
| allocation q1 5% (projected) | 9.48 + 16.25 = 25.73 ms | 38.9 |
| 10% union, free scan | 4.17 + 16.25 = 20.42 ms | 49.0 |
| 5% allocation, free scan | 3.66 + 16.25 = 19.91 ms | 50.2 |

**50 tok/s does not follow from the gate.** The gate passes at 23% union, but the q2 scan
puts attention at 13.24 ms, so the floor is ~33.9 tok/s. Even a free scan at 10% union is
49.0 tok/s; 50 needs <=20 ms, i.e. attention <=3.75 ms, which means a union near 20% and a
near-free selector (or faster experts/dense). The 1-bit 5% allocation reaches ~38.9 only
under the optimistic byte-proportional scan assumption. The current 500K decode is
0.22-0.24 tok/s because of expert streaming, so attention is not even the present
end-to-end bottleneck. No 50 claim.

## What this rules out, and what is next

- **The 58% union figure is ruled out** as a measurement; it is the independent-set value.
  Use 49.4% at 25%.
- **Per-head exact 25% is not a 1.7x design.** It is 2.0x (49.36%), and its union output
  is 1.22%, which is better than the own-set 2.07%.
- **Mean-only allocation is not quality-safe.** At a 5% mean the DP leaves four of the
  eight KV heads at 5.5-8.5% mean (q2/exact). Report the per-head distribution with any mean.
- **The selector scan is the binding constraint.** The scan is 9.05 ms/8 visits, more than
  the KV read at 10% (4.17 ms). A better scan (global threshold, per-head top-k, 1-bit or
  a cheaper score) is now the highest-value kernel, not a smaller union.
- **The 8 ms attention gate is not met.** The closest gate-passing projection is ~12.7 ms
  (q2 scan, 5% allocation) or ~9.5 ms (1-bit scan, 5% allocation, projected). Neither is
  measured on GPU.

Next, in order:

1. Build the global-threshold per-head selector and measure it on the real 128K dump when
   the card is free. The current kernel's per-block top-32 cap (top-256 recall 0.036) is
   the known prototype limitation; the 9.05 ms is the scan, not the selection quality.
2. Measure the 1-bit scan rather than assuming byte-proportional speed. If it is ALU-bound,
   optimize the scan (2 keys/thread for ILP, factor `d` out of the dot) before trusting the
   1-bit timing column.
3. Build the chunked union-gather attention kernel (the one-workgroup 25% kernel is
   34 GB/s; chunk 4,096 keys and combine).
4. Run a 128K needle/perplexity comparison at the 10% and 25% points. This is attention-
   output error on one layer, not a model-level quality result.
5. Dump a second global layer (11 or 17) to check whether the 49.4% union and the 1.2-1.7%
   error hold across layers. Only il=5 exists today.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-readsel
.\target\release\attn-readsel.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\read-sparse
```

Runtime ~81 s on the i7-8700, 6 threads, CPU only. The dump itself is not committed
(~262 MB of .bin); regenerate it with `scripts/sparse-dump-run.ps1` as in
`docs/sparse-kv.md`.

## Raw artifacts

- `results/raw/read-sparse/readsel-128k.txt` - full run log and tables.
- `perhead-exact.csv` - exact selector, 5-50%: mass, own/union error, p90/p99/worst,
  union bytes, 500K projection.
- `perhead-q2.csv`, `perhead-q1.csv` - byte-feasible selectors.
- `shared.csv` - shared exact and q2 budgets.
- `kv-curve.csv`, `kv-curve-q2.csv` - per-KV-head error/union curves.
- `allocation.csv` - uniform/greedy/prune/DP at 2/3/4/5/6% targets, exact/q2/q1.
- `union-scaling.csv` - the 8K-129K window probe.
- `read-sparse.json` - consolidated machine-readable copy.
- Analyzer: `rust-engine/src/bin/attn-readsel.rs`.
- Prior anchors: `docs/sparse-kv.md`, `docs/novel-kv.md`,
  `results/raw/sparse-kv/`, `results/raw/novel-kv/`.

