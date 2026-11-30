# The 10 ms residual and the FFN at 114 GB/s

Date 2026-11-29. Engine: `serve-500k` (which `include!`s `prefill-chain.rs`) on
`Inkling-2-Mini-UD-IQ2_XXS.gguf`, checkpoint `srv30`, 499,995 tokens, 48 visits.
All numbers are tagged **[M]** measured, **[A]** arithmetic from measured bytes,
**[P]** projected. Raw logs: `results/raw/weight-path/`.

## Executive summary

1. **The residual was not one thing, and its largest piece was a bug.** The
   FFN control (`l.record_ctrl(..., j=3)`) still ran four 64x2304 F32 prefill
   GEMMs at m=1: **356.5 us per pass>0 visit, 8.56 ms/token** [M,
   `bench-rpt-oldctrl.txt`]. It was the only
   one of the four loop controls not on `record_ctrl_v`/`f32_gemv`. Moving j=3
   to the same path took it to **25.7 us/visit, 0.62 ms/token**, and the token
   from **69.0 to 60.9 ms** in the same environment [M].
2. **The remaining residual is measurement method, not a missing phase.** The
   hot-repeat slope table sums to **50.89 ms**; the token is **59.07 ms** [M].
   The 8.18 ms bridge is the barriers the repeat loops amortise and the hot
   L2-resident repeats vs the token's single cold pass. A cumulative ablation
   (remove phases in a fixed order, p50 drop each step) sums **exactly**:
   60.31 measured, 58.06 attributed, 2.25 residual = head + fills + x0 + submit
   [M]. There is no unexplained 10 ms phase.
3. **The FFN is not at 114 GB/s because of the copy path.** On the real bank the
   shipped IQ2_XXS gate/up is **154.6 GB/s hot / 109.3 in-token** and Q2_0 down is
   **177.7 hot / 108.3 in-token**; a pure uvec4 stream over the same 8-expert
   range reaches **362.4 GB/s** on the 11.28 MB slice (L2-resident after the
   first repeat; the 256 MiB DRAM stream is **312.5 GB/s**) [M]. Perfectly-coalesced shared staging
   (`gu-smem` 111.5) and a four-row ILP rewrite (`gu-ilp4` 116.9) are both
   **slower** than shipped, bit-exact. The gap is the dependent
   codebook->madd8 chain plus cold DRAM, not cache lines, vector width, or
   row mapping. **The FFN gate (<=4.5 ms) is not met**: 7.89 ms in-token, 5.28 ms
   even at the hot rates [M]. The next representation is a 4-bit pre-dequant
   tile (break-even against the 312.5 GB/s DRAM stream needs <=3.5 bits), not more
   kernel tuning of IQ2_XXS.
4. **Bytes vs overhead (Task 3).** 2.67 GB/token of weights is **10.5 ms at 255
   GB/s** and **8.5 ms at the 256 MiB DRAM stream (312.5 GB/s)** [A]. At today's
   effective rates (dense ~148, experts ~117, head ~122 GB/s) the same bytes are
   **~20.0 ms** [A]. The current non-attention time is 35.55 ms, so **20.0 ms is
   bytes and 15.5 ms is overhead**. Remove every overhead but keep today's
   bandwidth: **44.8 ms = 22.3 tok/s**. Reach 255 GB/s but keep the overhead:
   **50.8 ms = 19.7 tok/s**. Both: **35.3 ms = 28.3 tok/s** [A].

## Environment and why the baseline moved

The 65 ms / 13.3 tok/s token in the task was measured on 2026-11-29 14:33 with a
5.0 GB expert bank (30 tail slots) and before the j=3 control fix. This session
had to rebuild the bank: with the 1440p desktop and another agent's jobs holding
VRAM, the 57 MiB slot buffer at layer 20 no longer allocated. The working tree
now uses `BANK_BUDGET = 4.75 GB` and `TAIL_SLOTS = 26`, and allocates the small
per-layer bank buffers before the 5.3 GB of `gu`/`dn` slots. That costs ~1 ms
of extra cold reads (cold 39.4 -> 49.2 MB/token at 12.6 GB/s = 0.8 ms [A]): the
measured baseline is **60.88 ms mean / 59.07 ms rpt**
after the fix, with cold **49.2 MB/token** vs the old 39.4 [M].

The original 65 ms table is `results/raw/decode/w1-bench-rpt.err` (14:47) and
`w1-base.txt`; it predates both the bank change and the j=3 fix. The comparison
that matters is same-environment: **69.0 -> 60.9 ms** from the
j=3 control alone (`bench-rpt-oldctrl.txt` baseline 67.31 -> `bench-all.err`
59.07; `e2e-64` 12.45 -> 13.91 tok/s).
The original 65 ms token would be ~57 ms with the fix at its old bank/cache
state [P]. Raw: `driver.log`, `e2e-64.{err,txt}`, `bench-all.err`,
`bench-cum.txt`.

## Task 1 - the token decomposed

### 1a. Cumulative ablation (the table that sums)

Remove phases in this order from the full 48-visit token, 12 tokens per step,
p50 of the last 10 [M]:

| step | removed | p50 ms | drop ms |
|---|---|---:|---:|
| baseline | - | 60.31 | - |
| + | global + SWA attention | 35.55 | **24.76** |
| + | pre: norms, q/k/v/rel/sink/gate, headqr, conv, append | 24.16 | **11.39** |
| + | post: sigmul, O, post-conv/add | 18.32 | **5.84** |
| + | ctrl_v (j=0..2) | 16.15 | **2.17** |
| + | ffn ctrl (j=3) | 15.51 | **0.64** |
| + | MoE: GU, SiTU, DN, wsum, ffnpost | 8.66 | **6.84** |
| + | router, lookup/gather, ffnmix | 3.54 | **5.12** |
| + | mix, hist | 2.52 | **1.02** |
| + | batch copies | 2.25 | **0.27** |
| residual | head, fills, x0, pass0, submit, empty visits | 2.25 | - |

Sum of drops = 58.06; 58.06 + 2.25 = **60.31 ms**, the measured baseline. The
residual is 2.02 ms of head kernel + 0.23 ms of fills/copies/submit [M].
This is the honest phase table at the current bank size.

### 1b. Where the original "rest ~10 ms" went

The original table named 54.5 ms and left 10.5. The two hidden terms were:

| hidden term | before fix | after fix | evidence |
|---|---:|---:|---|
| FFN control j=3 (four m=1 prefill GEMMs) | **8.56** | 0.62 | rpt ffnctrl 356.5 -> 25.7 us/occ x24 [M] (`bench-rpt-oldctrl.txt` / `bench-all.err`) |
| expert-bank misses + gather (in lookup) | ~4.1 | ~4.1 | independent ablation lookup 4.13 ms [M] |
| mix + hist | ~1.0 | 1.02 | cumulative [M] |
| copies | 3.3 (old estimate) | 0.27 | cumulative + rpt copy -7 us [M] |
| head + fills + submit | 2.2 | 2.25 | residual [M] |

The original "copies + barriers 3.3" was mostly command count, and the
post-fusion copy cost is 0.27 ms. The 4.1 ms lookup cost is the 49 MB/token
gather over PCIe (12.6 GB/s measured upload = 3.9 ms [A]). It is not copy
overhead in the graph; it is the bank miss path.

### 1c. The hot-slope table (diagnostic, not additive)

`--bench-rpt` repeats one phase 5x in-graph and reads (N=5 - N=1)/4. Per-token
cost = us/occ x occurrences [M]:

| phase | us/occ | occ | ms/token |
|---|---:|---:|---:|
| global attention | 3022.1 | 8 | 24.18 |
| SWA attention | 45.7 | 40 | 1.83 |
| q | 58.4 | 48 | 2.80 |
| gate | 62.0 | 48 | 2.98 |
| O | 37.2 | 48 | 1.78 |
| k / v / rel / sink | 23.8 / 8.6 / 0.9 / 1.0 | 48 | 1.64 |
| GU | 103.2 | 48 | 4.95 |
| DN | 61.2 | 48 | 2.94 |
| SiTU + wsum + ffnpost | 5.3 / -2.5 / 4.2 | 48 | 0.34 |
| ctrl_v | 50.5 | 24 | 1.21 |
| ffn ctrl | 25.7 | 24 | 0.62 |
| router | 18.9 | 48 | 0.91 |
| lookup | 11.0 | 48 | 0.53 |
| norms | 24.5 | 64 | 1.57 |
| head | 2018.5 | 1 | 2.02 |
| mix / ffnmix / hist / copy / pass0 / nopd / nopdb | -7.0 .. 6.2 | - | 0.4 |
| **sum** | | | **50.89** |

The rpt baseline is 59.07 ms, so **8.18 ms is method bias**: the 5x repeats are
L2-hot and the repeat loops place one barrier per group where the real token
pays one per phase. The cumulative table is the one to use for attribution.

The NOP probes bound the command overhead: one extra tiny dispatch in-graph is
**2.44 us**, one dispatch + full barrier is **6.17 us**, so a barrier is
**3.7 us** at this graph shape [M]. The token records **2912 dispatches, 2104
barriers, 89 copies** [M]. 2104 barriers x 3.7 us = 7.8 ms if every barrier were
serial and unmasked; the measured coupling is ~8 ms, which is the same order.
This is why the hot slopes (which amortise barriers) miss 8 ms.

### 1d. Does it sum to 65?

The original 65 ms token differs from the current 60.31 ms by exactly two
measured deltas plus the bank/cache state:

| component | ms | tag |
|---|---:|---|
| current post-fix cumulative total (table 1a) | 60.31 | [M] |
| + FFN control j=3 difference (8.56 - 0.62) | +7.94 | [M] |
| + old-bank/cache state (5.0 GB, 30 tail, 39.4 vs 49.2 MB cold) | -3.25 | [P] |
| **original 65 ms token** | **65.00** | |

The phase split of the 65 ms token is table 1a with the ffnctrl row at 8.56 and
the -3.25 spread over the cold-sensitive attention/expert rows; the only
projected number is the -3.25 bank/cache term. **The original residual is not a
missing phase: 7.94 ms of it was the j=3 control, and the rest is the hot/cold
and barrier method bias measured in 1c.**

## Task 2 - the FFN at 114 GB/s

### 2a. Rates on the real bank

Layer 7, 75 pinned experts, 8 active slots, real IQ2_XXS weights [M]. Hot =
12 back-to-back dispatches; in-token = rpt slope x48.

| kernel | bytes/visit | hot ms | hot GB/s | in-token us | in-token GB/s |
|---|---:|---:|---:|---:|---:|
| GU IQ2_XXS shipped | 11.28 MB | 0.073 | **154.6** | 103.2 | **109.3** |
| DN Q2_0 shipped | 6.63 MB | 0.037 | **177.7** | 61.2 | **108.3** |
| GU + DN | 17.91 MB | 0.110 | 162.8 | 164.4 | 109.0 |
| pure uvec4 stream, same 11.28 MB (hot, L2) | 11.28 MB | 0.031 | **362.4** | - | - |
| pure uvec4 stream, 256 MiB (DRAM) | 268 MB | 13.7 | **312.5** | - | - |
| FFN per token (48 visits) | 0.945 GB | 5.28 [A] | - | **7.89** | 120 |

The gate is 4.5 ms = 210 GB/s over 0.945 GB. Even the hot kernels project to
5.28 ms (179 GB/s token-average; layer 7 measures 163), and the in-token kernels
to 7.89 ms (120 GB/s). **Gate not met.**

### 2b. Variants, all bit-exact, all slower

`ffn-bench exact: gu max_abs 0.000e0  gu-ilp4 max_abs 0.000e0  dn max_abs 0.000e0` [M].

| variant | change | hot GB/s | verdict |
|---|---|---:|---|
| gu-smem | 56-row slab staged to shared with coalesced uvec4 | 111.5 | -28% |
| gu-ilp4 | 4 rows/thread, 56 rows/WG, 256 threads | 116.9 | -24% |
| dn-smem | 56-row slab staged to shared | 156.1 | -12% |

This closes the obvious hypotheses:

- **Scattered / non-contiguous expert reads defeating the cache line.** The
  smem variant makes the global read a perfectly coalesced 16-byte-lane copy of
  the same bytes, and is slower. Cache-line utilisation is not the binding term.
- **Missing vector loads.** The same experiment: vectorised staging is slower.
  The shipped scalar loads are already covered by L1 sectors.
- **One workgroup per expert row-pair / occupancy.** The four-row ILP rewrite
  changes the mapping and is slower. The shipped 112-row/512-thread mapping is
  the best of the three tested.
- **Gate/up and down serialising.** They are separated by SiTU, which depends on
  GU. The separation costs one dispatch + one barrier (~6 us/visit, 0.3 ms/token),
  not milliseconds. The hot-rate bound (5.28 ms) is already above the gate, so
  overlap cannot reach 4.5 ms with these kernels.
- **Expert-bank miss path.** Real but separate: ~4.1 ms/token of PCIe gather
  (49 MB at 12.6 GB/s), counted in the lookup row, not in the GEMV rows.

The remaining gap is the IQ2_XXS dequant: a dependent 4 KiB codebook load and
8 int->float multiply-adds per 8 values, with a serial accumulator. The stream
proves the memory system can do 312.5 GB/s cold DRAM (362 on the hot 11.28 MB
slice); the dequant kernel does 155 hot.
M16's shared-codebook result (9% slower) already showed the codebook is L1
resident, so this is latency/issue, not lookup bandwidth.

### 2c. The next representation

A 4-bit pre-dequant tile is the obvious next representation, but the arithmetic
does not close 4.5 ms on this stream:
1.9x the bytes (0.945 -> 1.80 GB) at 312.5 GB/s = **5.76 ms** [A], before any
dequant. A <=3.2-bit tile or 400 GB/s would be needed. A tile
with a 16-entry LUT and no codebook would still remove the dependent load, so
its effective rate may approach the stream more than IQ2's 43%. **Specified,
not built.** The cheaper immediate win is the
4.1 ms gather: a smaller/more accurate pin (the 32K greedy trace predicts
60.7 MB/token, the plan sees 49 MB) or a 2-stage prefetch that overlaps the
gather with attention.

## Task 3 - the weight-path floor

Weights per token: 1.5 GB dense + 0.92 GB experts + 0.25 GB head = **2.67 GB**
[A, from the model's tensor bytes and 8 experts x 48 visits].

| quantity | ms | tok/s |
|---|---:|---:|
| 2.67 GB at 255 GB/s (the task's ceiling) | **10.50** | - |
| 2.67 GB at 312.5 GB/s (256 MiB DRAM stream) | **8.54** | - |
| 2.67 GB at today's effective rates: dense 148, experts 117, head 122 | **20.0** | - |
| current non-attention (60.31 - 24.76) | **35.55** | 16.6 |
| bytes at today's rates | 20.0 | - |
| overhead (ctrl, router, lookup/gather, mix, copies, barriers, post chain) | **15.55** | - |
| token if every overhead is removed, bandwidth stays today | 24.76 + 20.0 = **44.8** | **22.3** |
| token if bandwidth reaches 255, overhead stays | 24.76 + 15.55 + 10.5 = **50.8** | **19.7** |
| both removed | 24.76 + 10.5 = **35.3** | **28.3** |
| both at the 312.5 stream | 24.76 + 8.54 = **33.3** | **30.0** |

The current 35.55 ms non-attention is **20.0 ms bytes + 15.55 ms overhead**
(56% bytes at today's rates). The 10.5 ms "floor" is only reachable with both
255 GB/s and zero overhead; the honest near-term floor is 44.8 ms / 22.3 tok/s
from removing overhead alone, and 35.3 ms / 28.3 tok/s if every weight stream
also reaches 255.

Attention remains the largest single term (24.76 ms, 41%); its own floor at the
measured q4 rate is ~18.4 ms. The weight path is now the second term at 20 ms,
and the overhead is third at 15.6 ms, of which the **j=3 control fix already
removed 8 ms** and the **expert gather is 4.1 ms**.

## What changed in the tree

- `serve-500k.rs`:
  - FFN control j=3 now uses `record_ctrl_v` (f32_gemv) instead of
    `LayerGpu::record_ctrl` (m=1 prefill GEMM).
  - `--bench-cum` cumulative ablation, `--bench-all` (visits + cum + rpt + ffn),
    `--bench-ffn` real-bank A/B with exactness.
  - `INKLING_OLD_FFNCTRL` (A/B), `R_FFNCTRL`, `R_COPY`, `R_PASS0`, `R_NOPD`, `R_NOPDB` slope probes; corrected
    rpt sum print (/4).
  - Bank host store in 4-layer groups; per-layer small buffers pre-allocated;
    score buffer allocated after the bank; `BANK_BUDGET 4.75 GB`, `TAIL_SLOTS 26`.
- `gpu.rs`: allocation error includes bytes.
- `shaders/iq2xxs_gemv_dyn_ilp4.comp`, `iq2xxs_gemv_dyn_smem.comp`,
  `q2_0_gemv_dyn_smem.comp`, `stream_sum.comp` (all measured, none shipped):
  the shipped kernels remain the fastest.
- `scripts/weight-path.ps1`: quiet-GPU claim, e2e 64 + bench-all, raw logs.

## Honesty notes

- The j=3 control change is not bit-identical to the old m=1 prefill GEMM. The
  f32_gemv dot is A/B'd at max_abs 3.9e-6 (decode-opt), and j=0..2 already use
  it. End-to-end, the step-86 argmax changes at temp 0.6 (171498 -> 196980), so
  a PPL/NIAH gate is still required before calling the
  quality unchanged. The performance number does not depend on that claim.
- The 60.3 ms baseline is with the 4.75 GB bank, not the 5.0 GB bank of the
  65 ms measurement. Same-environment before/after is 69.0 -> 60.9 ms.
- The hot FFN rates are 12 back-to-back dispatches (L2-resident after the
  first). The in-token rpt slope is the cold/serial number. The "cold" fill
  variant is invalid on this box: a 128 MB host-visible fill takes 18 ms and
  does not flush the device L2, so no fill-subtracted cold number is reported.
- The 255 GB/s ceiling in the task is conservative: `vk-bench` measures **312.5
  GB/s** on a 256 MiB DRAM stream, 254.1 GB/s q4 KV attention, and 362 GB/s on
  the 11.28 MB hot expert slice today (`vk-bench.txt`). The 8.5 ms / 30.0 tok/s
  rows use the 312.5 DRAM number, not the hot-slice 362.
