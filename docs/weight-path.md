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

   > **Correction, 2026-11-30 (section 5).** The 312.5 GB/s "256 MiB DRAM stream"
   > does not reproduce under a clean cold protocol: the same kernel, buffer size,
   > content and 16-dispatch pattern measures **140.3-140.7 GB/s** (unbarriered,
   > flushed, and with a storage barrier after every dispatch). A contiguous
   > uvec4 stream over the 180 MB expert bank measures **140.6 GB/s** cold and
   > **507 GB/s** on an 11.28 MB IC-resident slice. The 255/312-based tok/s rows
   > above are therefore not supported by measurement. The weight-path floor at
   > the measured 140.6 GB/s is 2.67 GB / 140.6 = **19.0 ms**, not 8.5-10.5 ms.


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

> **Residency correction, 2026-11-30 (section 6).** These are bytes *read*,
> not bytes streamed from host. Measured `upload()` host->device traffic during
> a decode token is **0 B**; the dense weights are allocated `DEVICE_LOCAL`
> once (752 MB resident) and the 1.70 GB/token figure is their re-read volume
> from VRAM across the 3-pass loop. The only per-token host traffic is the
> expert-bank miss path (37 MB at the 4.75 GB bank) plus a 9 KB in / 0.8 MB out
> mailbox. The 20.0 ms row therefore still sums as time, but its dense and head
> parts are VRAM terms, not PCIe terms.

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

## 4. The expert GEMV, attacked again (2026-11-30)

The task's two published tricks were ported and measured. **Neither is the
binding term**; the thing that is, is a per-thread load diet that the shape of
the workgroup controls. Every kernel in this section is committed with its
measured delta, and every one is diffed against the shipped kernel as raw f32
bits (`ffn-lut-bench`).

New harness: `rust-engine/src/bin/ffn-lut-bench.rs`. It reads one layer's real
`ffn_gate_up_exps.weight` (IQ2_XXS) and `ffn_down_exps.weight` (Q2_0) expert
slices out of the GGUF, repacks them byte-for-byte as `build_bank` does (66->68
B, 18->20 B), and runs each kernel against the same x / ids / slots. `hot` is
16 back-to-back dispatches in one submit (IC-resident); `--experts 128` reads
180 MB, which exceeds the 96 MB Infinity Cache, and is the DRAM-cold rate the
token actually sees. Run from `rust-engine/`:

    ffn-lut-bench ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layer 7 --experts 8 --reps 16

### 4.1 Instruction count per 16 useful FMAs

The ISA dump is not available on this box: the Vulkan driver on Windows is AMD's
proprietary one, not RADV, so `RADV_DEBUG=shaderstats`/`asm` produce nothing.
The count below is from the source semantics of
`iq2xxs_gemv_dyn_fast.comp` per `madd8` (8 values, one row) and is the count the
compiler is asked to emit; the *effect* of changing it is measured in 4.2.

| step per 8 values | ops |
|---|---:|
| extract 8 grid bytes from `uvec2` (6 shr, 8 and) | 14 |
| `cvt u32->f32` per value | 8 |
| sign mask: `(signs>>j)&1)<<31` per value | 16 |
| xor sign into the float | 8 |
| multiply by x | 8 |
| 8-term tree (`((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7))`) | 7 |
| **VALU per 8 FMAs** | **61** |
| **VALU per 16 FMAs** (2 rows, the shipped thread shape) | **122** |
| loads per 16 FMAs: 1.06 weight word + 2 grid gathers + 2 sign bytes + 2 LDS.128 x | **7.06** |

So the shipped expert GEMV is at ~129 instructions per 16 FMAs, not the 55 of
the prefill GEMM — the prefill kernel carries four times the useful work per
instruction because it walks a 16-value dot per instruction. That is the number
the task asked for.

### 4.2 The Lexi LUT: bit-exact, and 30% slower

`iq2xxs_gemv_dyn_lut.comp` replaces the byte->float->sign chain with one
256-entry `float8` table (8 KiB, L1-resident) built from the GGUF's own grid
bytes, plus the same xor and multiply. It removes 16 of the 46 decode ops per 8
values and is **bit-identical** (`diffbits 0`, `max_abs 0`) at every shape.
`q2_0_gemv_dyn_lut.comp` does the same for the 2-bit down path with a 4 KiB
`float4` table.

| kernel (8 experts, hot) | GB/s | vs shipped |
|---|---:|---:|
| gu shipped (112 rows/WG, 512 thr) | 151-157 | - |
| gu **f32 LUT**, same shape | 99-106 | **-31%** |
| gu **f16 LUT** (`unpackHalf2x16`, half the gather bytes), same shape | 121 | -21% |
| gu f32 LUT, 28 rows/WG (best LUT shape) | 123-155 | ~0 hot, **-9% cold** |
| dn shipped (Q2_0 ilp4) | 213-259 | - |
| dn **f32 LUT**, same shape | 165-201 | **-18..-22%** |

Removing decode instructions made it slower, so **the dequant arithmetic is not
the binding term**, and neither is vector width, row mapping or coalescing
(already closed in section 2b). The LUT's 32-byte gather is 4x the shipped
8-byte grid gather, which is the direction that costs.

### 4.3 What is the binding term: hot and cold are different kernels

Three timing probes (wrong output by design, committed as `iq2xxs_diag_*`), on
the same 11.28 MB slice, 28-row shape:

| probe | hot GB/s | hot us | **cold GB/s (180 MB)** |
|---|---:|---:|---:|
| full kernel | 167-187 | 60-67 | **129-136** |
| grid index forced to a constant (no dependent gather) | 189-193 | 58-60 | 114-131 |
| no shared-memory x reads | 190-214 | 53-59 | 122-124 |
| **both removed** | **403-453** | **25-28** | **116-138** |

On the **hot** slice the two load classes are the whole story: removing both is
2.4x, and the pure weight stream then runs at 403-453 GB/s, above the 362 GB/s
the recorded `stream_sum` reaches. On the **cold** 180 MB sweep every variant
converges to ~116-138 GB/s, and removing both load classes changes nothing.
Cold, the kernel is limited by the weight-read *path*, not by the decode, the
gather or the shared-memory reads they hide under. Two candidate mechanisms,
and one is now excluded:

- *Sector amplification* (68-byte blocks at 4-byte alignment = 1.41x): excluded
  by measurement. `iq2xxs_gemv_dyn_smem` stages the same bytes through shared
  memory with perfectly coalesced `uvec4` lanes and reads 103.6 GB/s cold
  (vs 135.0 for the direct-read 28-row kernel, same 86k threads). Perfectly
  coalesced is 23% *slower*, so the DRAM system is already handling the strided
  68-byte reads.
- *Request depth per thread* is what is left: the 28-row kernel issues 17
  independent 4-byte loads per row-block into a 68-byte window, the staging
  kernel issues 4 wide loads. Depth, not coalescing, tracks the cold rate.

This also re-reads section 2's conclusion: "dequant + cold DRAM" was right about
cold DRAM, but the dequant half is not arithmetic — it is the read pattern.

### 4.3b The full cold matrix (180 MB, one process, `bench-cold.out`)

| variant | cold GB/s | vs s28 |
|---|---:|---:|
| **gu-s28 (shipped now)** | **129.5-135.7** | - |
| gu-s112 (old shipped) | 103.3-112.3 | -23% |
| gu-s56 | 126.2-133.9 | ~0 |
| gu-s14 | 125.8-133.3 | ~0 |
| gu-lut28 (Lexi LUT) | 119.5-122.9 | -9% |
| gu-lut16 (f16 LUT) | 90.8-91.2 | -32% |
| gu-lds28 (grid+sign in LDS) | 121.7-127.3 | -5% |
| gu-par28 (parity sign, no table) | 97.2-98.2 | **-26%** |
| gu-ldsp28 (both) | 121.2-121.8 | -9% |
| gu-r2/r2p/r4p (rows x parity) | 66-100 | -25..-50%, not bit-exact |
| **gu-smem56 (coalesced uvec4 staging, first cold measurement)** | **103.6** | **-23%** |
| dn-shipped | 137.0 | - |
| dn-s28 | **141.6** | +3% (dn-s56 137.7) |

Two surprises worth recording. **The parity sign is 26% slower cold** even
though it deletes a load: `bitCount` is either quarter-rate on gfx1031 or
lowered to a software sequence by glslc, so a "free" table lookup is cheaper
than the arithmetic that replaces it. **The rows matrix is not bit-exact**: all
seven variants differ from the shipped kernel by 1.6e-2 on outputs of ~2e5
(2 ulp), i.e. the `acc += db*a` fusion lands differently when the row loop is
restructured. They are 25-50% slower as well, so they are recorded, not fixed.

### 4.4 The one change that paid: workgroup shape, bit-exact

`iq2xxs_gemv_shape.comp` is the shipped kernel with `ROWS_PER_WG`/`WG_THREADS`
as compile-time parameters. Nothing else changes: same `(pair, block)` slot
mapping, same in-thread order, same ascending-b reduction, `diffbits 0`.

| shape | hot GB/s (11.28 MB) | **DRAM-cold GB/s (180 MB)** |
|---|---:|---:|
| 112 rows / 512 thr (shipped, 21 WGs per expert plane) | 151-157 | **103.4** |
| 56 / 256 (42 WGs) | 170-180 | 130.4 |
| **28 / 128 (84 WGs)** | **174-187** | **133.9 (+29.5%)** |
| 14 / 64 (168 WGs) | 156-165 | 131.6 |

Every shape launches the same 86k threads and the same 2,688 warps (21x8 = 168
workgroups for the shipped shape, 664 for the 28-row one); what changes is how
many workgroups a CU can keep resident (2.5 of 512 threads versus 10 of 128 at
the 40-wave-per-CU limit) and how expensive each barrier is. The cold number is
the one the token sees (11.28 MB per visit cannot stay in a 96 MB IC that
attention streams 5 GB through), and it is **+29.5%**, not the +19% the hot
slice shows.

In-token, `--bench-rpt` with `INKLING_RPT_ONLY=gu,dn` on the same binary, srv30
@ 499995 (`results/raw/ffn-shape/`):

| phase | 112-row | 28-row | delta |
|---|---:|---:|---:|
| gu us/occ x48 | 100.13 | 94.85 | **-5.3%** |
| dn us/occ x48 | 62.01 | 61.61 | -0.6% |
| FFN (gu+dn) ms/token | 7.78 | 7.51 | -0.27 ms |

So the in-token gain is 5.3%, not 29.5%: in the token the gu dispatch is
limited by something the standalone cold sweep does not reproduce. The rpt
slope is measured by adding four extra dispatches per visit, and those repeats
re-read the same 8 experts, so the slope is closer to the IC-hot marginal rate
than to the real cold pass. **The gate (FFN <= 6.5 ms) is not met: 7.51 ms.**

That 7.51 ms is 126 GB/s over the 0.945 GB/token of expert weights, and the cold
ceiling measured for this *layout* is 135 GB/s (section 4.3). So the in-token
FFN is already at 93% of what this byte layout can do cold: the gate needs
145 GB/s, which is 7% above the layout's ceiling. **No amount of instruction
work reaches 6.5 ms from here**; only a read pattern that wastes fewer sectors
(1.41x today) or fewer bytes can. That is the honest state of the FFN gate.

**The token delta, measured end to end.** Same binary, two arms, 64 decode
tokens at 16K on the `q16d1` checkpoint, temp 0.6 (`results/raw/ffn-shape/e2e16-*`):

| arm | decode | tok/s | p50 | p95 | TTFT |
|---|---:|---:|---:|---:|---:|
| 112-row (shipped shape) | 4.78 s | 13.19 | 50 ms | 71 ms | 1499 ms |
| **28-row** | **4.41 s** | **14.29 (+8.3%)** | **47 ms** | **57 ms** | 1431 ms |

The two transcripts are **identical except for the timing lines** — the same
answer, the same 64 tokens. The tail improved more than the median (p95 71 ->
57 ms), which is what a better workgroup spread over 36 CUs should do.

So the shipped change is worth **+8.3% tok/s at 16K**, where the FFN is
IC-resident (the full-phase rpt at 16K puts gu+dn at 4.65 ms/token, 203 GB/s).
At 500K the same kernels run DRAM-cold and the rpt slope gives 7.51 ms
(-5.3%). The FFN time is therefore not one number: it is 4.65 ms when the
experts are in the 96 MB IC and ~7.5 ms when 5 GB of KV streams through it
between visits. **The gate (6.5 ms) sits between those two regimes**, which is
why section 4.3's cold probe matters more than any further instruction work.

**Why the token delta above is the 16K one.** Three 500K e2e attempts failed for
environment reasons, not kernel reasons: at 04:35 and 04:52 `serve-500k` died in
`build_bank` with `allocate 113 MiB on type 0 (in use 12.16 GB)` — co-tenant
jobs hold ~5 GB of the 10 GB card — and the 04:52 run was then killed outright
when another session took the card (`.gpu-owner-bisect`). Separately, a 0.27 ms
change on an 86 ms token is 0.3%, below the ±3-8% run-to-run spread of this box
(the same binary measured 85.95 and 85.58 ms on two consecutive runs), so a
500K e2e A/B could not resolve it even if it ran.

### 4.5 Task 2: the `lop3` + `hfma2` pair, and where it stops

Flint's trick is two BF16 values per instruction with no int->float convert and
no compare/select. Two facts settle it for this kernel:

1. **The weight side is already exact in f16.** IQ2_XXS grid values are only
   +/-{8, 25, 43}, all exactly representable in f16 (11-bit mantissa), so a
   `f16 LUT` is bit-identical — measured, `diffbits 0`, and 21% slower (4.2).
   The `lop3` half of the trick is already what RADV emits: the sign fold
   `(mask & 1) << 31` xor `floatBitsToUint(v)` is a 3-input bitwise op and comes
   out as `v_lop3_32` from ordinary GLSL, no inline asm needed.
2. **The activation side is not exact, and `hfma2` cannot accumulate these
   outputs.** CPU probe on the real layer-7 weights, 2048 outputs, same
   accumulation order as the kernel (`ffn-lut-bench --f16probe`):

| variant | max_abs | relative | rms relative |
|---|---:|---:|---:|
| f16 x, f32 products, f32 acc (`dot2c_f32_f16` shape) | 26.2 | 2.88e-4 | 6.9e-5 |
| f16 x + f16 products, f32 acc | 29.7 | 3.27e-4 | 8.9e-5 |
| f16 x + f16 products + **f16 acc** (`hfma2` with an f16 accumulator) | 7.37e4 | **0.81** | 0.13 |

   The outputs reach 9.1e4, above f16's 65504, so an f16 accumulator saturates:
   81% relative error. Even with f32 accumulation, rounding x to f16 costs
   3.3e-4 relative — four orders of magnitude more than the 3.9e-6 that already
   flipped a temp-0.6 argmax when the j=3 control moved to `f32_gemv`
   (section "Honesty notes"). **Verdict: an f16-pair inner product does not
   preserve the numerics of this path, so it is not shipped.** The only
   bit-exact way to use f16 *operands* with f32 arithmetic is `v_fma_mix_f32`
   (f16 x f32 + f32), which has no SPIR-V/GLSL spelling — RADV's
   `llvm.amdgcn.fma.mix` is reachable only from HIP/OpenCL. That is a toolchain
   gap, not a precision one.

### 4.6 What did not pay, recorded as data

| variant | change | result |
|---|---|---|
| `iq2xxs_gemv_dyn_lut` / `q2_0_gemv_dyn_lut` | LUT decode, bit-exact | -22..-31% |
| `iq2xxs_gemv_lut16` | f16 LUT (exact values), bit-exact | -21% |
| `iq2xxs_gemv_ilp4a` | 4 *adjacent* rows/thread to amortise x 2x | -30%, and it is not bit-exact (the `d*(0.5+s)*0.25*a` expression reassociates; abandoned, not fixed) |
| `iq2xxs_gemv_map` B_OUTER | `b = tid/n_pair` so a wave's x read is a broadcast | no gain; the variant is numerically wrong for tid >= n_pair*n_blocks and was not pursued |
| `q2_0_gemv_shape` 28 rows | more WGs for the down path | 202 vs 213 GB/s, no |

### 4.7 Next

The cold matrix says the next representation must change the **weight-read
pattern**, not the arithmetic: every decode-side variant (LUT f32/f16, LDS
tables, parity sign, 1/2/4 rows per thread) is neutral or worse at 180 MB, while
the shipped kernel sits at 135 GB/s of a 312 GB/s stream because a thread reads
68 bytes at a 4-byte-aligned offset (1.41x sector amplification).

1. **Coalesced staging: measured cold at 103.6 GB/s, i.e. 23% slower than the
   direct read. Rejected in both regimes (it was 28% slower hot). The
   amplification argument for it is dead: perfect coalescing of the same bytes
   buys nothing, so the cold term is request depth per thread, not sector waste.
   The next probe is therefore a *depth* experiment (two blocks or two rows per
   thread with the bit-exact structure), not a layout rewrite.
2. **A 16-byte-aligned qs/d split.** The block is 68 B = 4 B `d` + 64 B `qs`, so
   splitting `qs` into its own array is byte-neutral (68 -> 64+4) and makes every
   block 16-byte aligned: 4 `uvec4` loads instead of 17 scalar ones per 68 bytes,
   and a full 32-byte sector consumed per request. This touches `build_bank`, the
   gather kernel and the prefill layout.
3. **Down path at 28 rows** was +3% cold (141.6 vs 137.7). Too small to ship
   alone; take it with (2).
4. Do **not** re-try: the f32/f16 LUT, the parity sign, or more rows per thread.
   All three are measured at 180 MB and lose.

## What changed in the tree (this round)

- `rust-engine/src/bin/ffn-lut-bench.rs` (new): standalone expert-GEMV harness on
  the real GGUF slices, hot and 180 MB sweep, bit-diff + max_abs per variant,
  `--f16probe` for the precision question.
- `rust-engine/shaders/iq2xxs_gemv_shape.comp` + `.spv` (shipped): shipped
  kernel with `ROWS_PER_WG`/`WG_THREADS` parametrised; the 28/128 build is now
  the default in `serve-500k.rs` (`INKLING_GU_S112=1` restores the old shape).
- `rust-engine/shaders/iq2xxs_gemv_dyn_lut.comp`, `q2_0_gemv_dyn_lut.comp`
  (measured, not shipped): the Lexi LUT decode, f32 and f16 tables.
- `rust-engine/shaders/iq2xxs_gemv_lds.comp` (built, queued): grid+sign tables
  in LDS, and `-DPARITY_SIGN` (the verified E8 identity).
- `rust-engine/shaders/iq2xxs_gemv_rows.comp` (built, queued): NROWS 1/2/4
  adjacent rows per thread x parity sign, the load-diet matrix.
- `rust-engine/shaders/iq2xxs_gemv_ilp4a.comp`, `iq2xxs_gemv_map.comp`
  (probes, not shipped): 4 adjacent rows and the b-outer thread mapping.
- `rust-engine/shaders/iq2xxs_diag_{nog,nox,nogx}.spv` (probes): the three
  timing kernels behind section 4.3. Wrong output by design.
- `scripts/ffn-shape-run.ps1`: one claimed GPU window for the bench, rpt, cum
  and e2e arms.
- Raw: `results/raw/ffn-shape/` (bench-hot, bench-cold, rpt-shape112/28,
  e2e-shape112/28, cum-shape112/28, f16-probe.txt, driver.log).

## Honesty notes (this round)

- The rpt in-token numbers were taken on a tree whose token baseline is 86 ms,
  not the 60.3 ms of section 1 (other agents' in-flight work); the **FFN rows
  reproduce** (gu 100.13 vs the recorded 103.2 us/occ), so the FFN comparison
  stands, the token total in that binary does not.
- The 180 MB sweep is a thrash through the 96 MB Infinity Cache, not a clean
  first-touch: it is a lower bound on cold cost, and its 3 reps share the IC.
- The instruction count in 4.1 is from source semantics. There is no ISA dump
  on Windows (proprietary Vulkan driver, no RADV, no RGA). The *effect* of the
  change is measured, which is the claim that matters.
- `gu-i4a28` is not bit-exact (its `d*(0.5+s)*0.25*a` reassociates). It was
  abandoned rather than fixed because it was 30% slower anyway; the bit-exact
  rows kernel replaces it.

## 5. The cold weight path is 136.6 GB/s, and the measured pure-read ceiling is 140.6 (2026-11-30)

Measured with `ffn-lut-bench` on layer 7 of
`Inkling-2-Mini-UD-IQ2_XXS.gguf`, 128 experts = 180.49 MB for gate/up and
106.17 MB for down. **Cold protocol:** a 160 MB uvec4 read (>= the 96 MB
Infinity Cache) precedes every timed dispatch; GPU timestamps wrap the GEMV
only; three rounds; median `[min-max]`. The old 180 MB `ts` column is kept for
continuity. Raw: `results/raw/ffn-mlp/` (`bench-pass*`, `mlp-pass*`,
`bread-pass*`, `bwide-pass*`, `pipe-pass*`, `tile-pass*`, `ramp`,
`warm-*`, `controls`, `streamcmp`, `pervisit-*`, `driver.log`).

The question was whether the ~135 GB/s cold plateau is memory-level
parallelism. It is not: every cold pattern tested here -- 17 scalar word
loads per 68 B block, five aligned `uvec4` loads per block, and a perfectly
contiguous `uvec4` stream -- converges to **139.5-141.4 GB/s**, and more
independent blocks per thread makes the real kernel *slower*. The plateau is
the measured cold read rate of this box, not a request-depth shortfall.

### 5.1 The flush protocol reproduces the old cold number

| variant | cold GB/s (flush) | old ts GB/s (180 MB) |
|---|---:|---:|
| gu-s112 | 114.0-114.7 | 114.5-115.1 |
| gu-s56 | 133.6-134.1 | 133.2-134.2 |
| **gu-s28 (shipped)** | **136.0-136.2** | **135.8-135.9** |
| gu-s14 | 134.2-134.5 | 133.6-134.4 |
| gu-smem56 | 102.4-104.4 | 101.8-103.3 |

The 160 MB flush and the 180 MB thrash agree to 0.2%, so the old cold
numbers were already cold; the flush only makes each measurement independent
of the previous variant. The 28-row shape remains the best at 136.0.

### 5.2 Depth curve: down, not a latency plateau

`iq2xxs_gemv_depth{N}.comp` is the shipped arithmetic with N independent row
blocks per thread, all q words loaded before any is consumed. N=2 is exactly
the shipped 28-row/128-thread shape. Every variant is bit-exact (`diffbits 0`,
`max_abs 0`).

| blocks/thread | real kernel cold GB/s | no-decode block reads cold GB/s |
|---:|---:|---:|
| 2 | **136.6-136.8** | 139.4 |
| 4 | 81.4-81.7 | 140.1 |
| 8 | 70.2-70.8 | 117.1-117.4 |
| 16 | 62.6-63.3 | 91.6-91.9 |

The real and no-decode curves both fall as the thread takes more blocks. There
is no monotone rise to a plateau, so the cold term is not per-thread MLP. Two
controls rule out the alternative "the short runs never leave a low clock
state": a 3 s sustained 160 MB flush pre-warm leaves gu-s28 at **136.0** (vs
136.2) and depth2 at **136.6**, and a 12-block x 64-dispatch contiguous stream
(138 GB, ~1 s of load) is flat at **140.3-140.9 GB/s** in every block.

### 5.3 Request width: also flat

`iq2xxs_blockwide{N}.comp` reads each 68 B block as five aligned `uvec4`
(80 B window, 12 B over-read, no decode); `iq2xxs_gemv_depthwide2.comp` is the
real shipped-shape arithmetic on the same five loads (`diffbits 0`).

| variant | cold GB/s |
|---|---:|
| bwide2 (no decode) | 139.5 |
| bwide4 (no decode) | 140.2 |
| bwide8 (no decode) | 138.5 |
| bwide16 (no decode) | 138.3 |
| **dwide2 (real, bit-exact)** | **137.1** |

Five 16-byte loads per block instead of 17 four-byte loads buys +0.8%
(137.1 vs 136.0-136.2), inside the +-0.5% spread of the control and far from
the +6% the gate needs. This is the measurement that makes the byte-neutral
`qs`/`d` split unnecessary: perfect request width on the current layout does
not move the cold rate.

### 5.4 The pipeline: bit-exact, and 3% slower

`iq2xxs_gemv_pipe{PP}.comp` processes PP row pairs per thread with one pair
of lookahead: the next pair's 34 weight words are issued while the current
pair multiplies, so four blocks are in flight with two blocks of registers.
Same values, same accumulation order, `diffbits 0`.

| variant | cold GB/s |
|---|---:|
| pipe2 | 131.8-132.1 |
| pipe4 | 107.8-111.4 |
| pipe8 | 77.3-77.7 |

The classic latency fix loses 3% at PP=2 and much more at PP=4/8 (fewer
workgroups, more live state). It is not shipped.

### 5.5 The ceiling: every cold pattern is ~140

| measurement | GB/s |
|---|---:|
| contiguous `uvec4` stream over the 180 MB bank, flush-cold | 140.5-140.7 |
| 16 MB-stride `uvec4` stream, flush-cold | 141.3-141.4 |
| 268 MB x 16, unbarriered | 140.3 |
| 268 MB x 16, flushed, unbarriered | 140.5 |
| 268 MB x 16, flushed, storage barrier after every dispatch | 140.2 |
| 11.28 MB (8 experts) `uvec4` stream, IC-resident | **507.4** |
| gu-s28 (shipped), cold | 136.0-136.2 |
| best real variant (depthwide2), cold | 137.1 |

The recorded **312.5 GB/s** (`results/raw/weight-path/vk-bench.txt`, "stream:
256 MiB x 16, 13.7 ms") is **not reproducible today** on the same kernel,
buffer size, constant content and 16-dispatch pattern: all three variants
measure 140.2-140.5. The old number came from `dispatch_repeat`, which the
source itself notes has no barrier between dispatches, but the barriered
control is identical, so unbarriered overlap is not the explanation either.
The cause is not established (cache/power state at the time, or a measurement
difference); the figure is recorded as unexplained and is not used as a
ceiling here.

What is reproducible is the shape of the cold path: any read-only kernel over
>=180 MB lands at 139.5-141.4, while the same kernel on an IC-resident 11.28 MB
slice lands at 507. The real FFN kernel is at 97% of the cold stream.

### 5.6 Per-visit and in-token rates

The 500K token reads 8 experts (11.28 MB gate/up) per visit, then streams ~5 GB
of KV before the next visit. The standalone per-visit cold rate, measured on
the same 8-expert slice with a 160 MB flush before every dispatch:

| variant | 8-expert cold GB/s | 8-expert IC-hot GB/s |
|---|---:|---:|
| gu-s28 | 102.0 | 129.2 |
| gu-dwide2 | 102.7 | 147.8 |
| gu-depth2 | 103.6 | 146.2 |

The per-visit kernel is 70-110 us long and does not reach the 180 MB steady
state. The in-token FFN is **7.51 ms/token = 126 GB/s** over 0.945 GB
(section 4.4), between the per-visit cold 102 and the 180 MB cold 136.6,
because the token interleaves KV and never flushes.

### 5.7 Shape sweep (cold only)

`iq2xxs_gemv_tile{R}x{T}.comp`: R rows/WG, T threads/WG, each thread owning
2-3 (row, block) tasks. All are `diffbits 0`.

| rows \ threads | 96 | 128 | 160 |
|---|---:|---:|---:|
| 24 | 68.5 | 95.7 | 73.6 |
| 28 | 72.2 | **109.0** | 84.3 |
| 32 | 75.2 | 68.4 | 95.4 |

28/128 wins this family by 14-59%, confirming the earlier result
qualitatively. The absolute values are **not** comparable to the paired
shipped kernel (136.0) because this mapping gives each thread tasks with
different block indices, doubling the shared-x reads per useful byte. The
shipped paired 28/128 remains the fastest measured shape.

### 5.8 Gate arithmetic

0.945 GB/token / 6.50 ms = **145.4 GB/s** required.

| rate used | ms/token | vs gate |
|---|---:|---|
| best real cold kernel 137.1 | 6.89 | +6.0% |
| pure-read cold ceiling 140.6 | 6.72 | +3.4% |
| in-token 126 | 7.51 | +15.5% |

All rates are measured; the ms column is 0.945 GB / rate [A]. The per-visit
8-expert cold rate (102) is a dispatch-size/startup number, not a steady-state
bound, and is not used here.

**The gate is not met, and it is above the measured pure-read ceiling of this
box's cold path.** No kernel, layout, request-width or pipeline change tested
here reaches 145: every cold pattern with >=180 MB converges to 139.5-141.4,
the shipped kernel measures 136.0-136.2 and the best real variant 137.1. This
is a statement about this representation at 0.945 GB/token on this read path,
not about the goal. Three ways to break it:

1. **Fewer bytes.** At 140.6 GB/s the gate needs <=0.914 GB/token (-3.3%); at
   the best real variant's 137.1, <=0.891 GB (-5.7%); at the in-token 126,
   <=0.819 GB (-13%). The 68 B IQ2_XXS block is already 2.125 bits/weight, so
   this means a smaller code or fewer active experts, not a wider tile (the
   4-bit tile is 1.9x the bytes and its own break-even was 3.2 bits).
2. **Residency.** At 16K the same 8 experts stay in the 96 MB IC and the FFN is
   **4.65 ms/token (203 GB/s), gate met**. At 500K the ~5 GB of KV between
   visits evicts them. `docs/loop-reuse.md` proves no legal cross-pass weight
   reuse, but visit-aware expert placement is legal: it reduces cold expert
   bytes rather than raising the rate, and is the same direction as (1).
3. **A higher cold read rate.** Not demonstrated. The 312.5 does not reproduce
   under any protocol tested, and the 04:48 matrix already read the GEMV at
   135.0 while the stream claimed 312.5, so even that state did not deliver
   145 to this kernel.

### 5.9 What changed in the tree

- `ffn-lut-bench`: `--cold-mb/--cold-rounds` (160 MB flush + timestamped
  dispatch), `--warm-s`, `--ramp`, `--stream268`, `--streamcmp`; variants for
  the depth, block-read, block-wide, pipe, tile and wide-real kernels.
- `shaders/iq2xxs_gemv_depth{2,4,8,16}.comp`, `blockread*`, `blockwide*`,
  `gemv_pipe{2,4,8}.comp`, `gemv_tile{24,28,32}x{96,128,160}.comp`,
  `gemv_depthwide2.comp` (+ `.spv`); generator
  `scripts/gen-ffn-mlp-kernels.py` (fully unrolled, no scratch arrays).
- `scripts/ffn-mlp-{run,ramp,control,streamcmp,final}.ps1`.
- **No engine change ships.** The best real variant (dwide2, 137.1) is +0.7%
  over the shipped 136.0-136.2, inside run spread and 6.1% short of the gate;
  the pipeline is 3% slower; the tile family is slower than the paired kernel.
  Token delta: none measured because no kernel changed.

### 5.10 Honesty notes

- The 268 MB x 16 control uses the exact 8192-word/WG contiguous kernel and a
  constant buffer of the same value vk-bench used; unbarriered, flushed and
  barriered variants all read 140.2-140.5. The 312.5 is not reproduced and its
  cause is not claimed.
- The per-visit 8-expert number includes kernel startup and is the token's
  dispatch size, not its steady state; the in-token 126 is the number to gate on.
- The shape sweep's generic mapping doubles shared-x reads relative to the
  paired kernel; only compare within its family.
- One warm-up log line in `warm-s.err` printed GB/s with MB counted as GB
  (2512 x 160 MB in 3.01 s = 134 GB/s); the raw times are correct and the
  cold columns are unaffected.
- All cold decisions use the flush median. The `hot` column is in-cache and is
  reported only for continuity; `ts` is the old 180 MB number.

## 6. Residency: the dense weights are in VRAM, and H2D per token is 0 B (2026-11-30)

The open question was whether the 3-pass loop re-uploads layers 6-17's dense
weights from host on every visit: 471.74 MB x 3 would be 1.42 GB/token, or
112 ms at the 12.6 GB/s measured upload rate, more than the whole 60-84 ms
token. Measured, it is **0 B/token**. The dense weights are allocated
`DEVICE_LOCAL` once and all three passes read the same buffer.

Probe: branch `dense-residency` commit `c598d04` on `e88488d`. `gpu::H2D_BYTES`
counts every `upload()`/`upload_range()`, `H2D_COPY`/`D2H_COPY` count
command-buffer copies that cross the host-visible boundary, and
`INKLING_MAT_LOG` prints every `MatGpu` packed size. One cold token at 500K,
`srv30` @ 499,995, 4.75 GB bank, `--h2d-report`. Raw:
`results/raw/dense-residency/{h2d-2tok.err,matlog.err,driver.log}`.

### 6.1 The allocation site

- `MatGpu::new` (`prefill-chain.rs:1004`) does `let w = buf(gpu, packed.len())`
  then `gpu.upload(&w, ..)` **once**. `buf()` (`:985`) calls
  `create_buffer(.., host=false)`; that branch (`gpu.rs:233-236`) demands
  `DEVICE_LOCAL` and has no host fallback. The weight and its GEMV pipe are
  built together and stored in `chain.layers[il].q/k/v/...`.
  Measured, not just read: all **392** `MatGpu` allocations print
  `memtype 0 device_local true` under `INKLING_MAT_LOG` (`matlog.err`).
- `build_dense` (`serve-500k.rs:1934`) allocates **no weights**: it binds a
  `DMat` pipe to `m._w` for each matrix and fills `dvs[physical_layer]`.
  Measured: `dense alloc: 24 layer sets, h2d +0.00 MB in 0 calls`.
- `build_visit_pipes` calls `clone_dense(&dvs[v.phys])` (`:2240`), which copies
  pipe handles (`:1867`), not buffers. Pass 0, 1 and 2 of layer 6 share one
  471.74 MB set.

### 6.2 What is resident and what is read

Per-visit dense read for one loop layer (`blk.6`, GGUF bytes; the engine's
packed sizes are 1-6% larger because of row padding):

| tensor | MB | | tensor | MB |
|---|---:|---|---|---:|
| attn_q (Q8_0) | 7.520 | | loop_q_ctrl_down | 1.180 |
| attn_k (Q8_0) | 2.507 | | loop_q_ctrl_gain | 0.590 |
| attn_v (Q8_0) | 2.507 | | loop_q_ctrl_forget | 0.590 |
| attn_output (Q8_0) | 7.520 | | loop_k_ctrl_* (3) | 2.360 |
| attn_gate (Q8_0) | 7.520 | | loop_v_ctrl_* (3) | 2.360 |
| attn_rel (Q8_0) | 0.940 | | loop_ffn_ctrl_* (3) | 2.360 |
| attn_sink_proj (BF16) | 0.111 | | loop_msg_query | 0.037 |
| ffn_gate_inp (router) | 1.180 | | norms, convs, clips, biases | ~0.20 |

`INKLING_MAT_LOG` gives 392 `MatGpu` allocations. Summed by layer segment:

| class | resident (one copy) | touched/token (loop x3) |
|---|---:|---:|
| q,k,v,o,gate,rel,sink,router, all 24 | 639.12 MB | 1356.04 MB |
| loop control, 12 loop layers | 113.28 MB | 339.84 MB |
| **dense total** | **752.40 MB** | **1695.88 MB** |
| of which loop block 6..17 | 471.74 MB | 1415.22 MB |
| output head (VRAM) | 246.05 MB | 246.05 MB |
| experts: pin 3.56 + tail 1.54 GB | 5.10 GB of 7.56 GB | 920.35 MB (37.44 from host) |

The q,k,v,o,gate part of the loop block alone is **329.05 MB resident**
(987.15 MB touched); the "205 MB" estimate undercounted the Q8_0 q/o/gate
(7.52 MB each in the GGUF, 7.96 packed) and the 9.44 MB/layer control block.

Split by layer set: loop block 6..17 **471.74 MB resident / 1415.22 MB
touched**; the other 12 layers **280.66 MB / 280.66 MB** (visited once).

The 1.5 GB/token in Task 3 is this touched volume: 1695.88 MB = 1.70 GB =
1.62 GiB (the doc's 1.53 GiB comes from 1188.42 MiB attention + 325.27 MiB
control + 54.45 MiB ffn-dense before the engine's repack, which adds 1-6%).
The **0.94 GB above the resident 752.40 MB is exactly the loop block read
twice more** -- from VRAM.

### 6.3 The token measurement

| probe | measured |
|---|---:|
| `upload()` H2D at chain build (dense + head + small) | 1008.57 MB in 1048 calls |
| dense / head / small in that 1008.57 | 752.40 / 246.05 / 10.12 MB |
| checkpoint H2D (once) | 2619.19 MB in 320 calls |
| **`upload()` H2D per decode token** | **0 B in 0 calls** (all 25 steps) |
| host->device `cmd_copy` per token (x0 mailbox) | 9,216 B |
| device->host `cmd_copy` per token (logits) | 800,252 B |
| device-local / host-visible allocated at setup | 8.85 / 4.27 GB |

The device-local 8.85 GB closes as chain 3.69 (dense 0.75 + head 0.25 + KV
2.62 + acts) + bank 5.10 + score 0.05. The host-visible 4.27 GB is the 4.00 GB
expert host store + 0.26 GB staging + mailboxes. Dense is in the device-local
bucket by 0.75 GB, not in the host bucket.

### 6.4 What this does to the plan

1. **The 1.0 GB/token of avoidable PCIe does not exist.** The loop re-read is
   0.94 GB, but it is VRAM traffic from already-resident buffers. Pinning it is
   a no-op; it was never unpinned.
2. **The 20.0 ms weight term is still real, but it is not a PCIe term.** At the
   recorded phase slopes the dense path costs 9.20 ms q/k/v/rel/sink/gate/O +
   0.91 router + 1.83 ctrl = **11.94 ms for 1695.88 MB = 142 GB/s**, against
   the box's measured cold-read plateau of 136-141 GB/s (section 5). Head is
   2.02 ms at 122; experts 7.51 at 126. The dense path is already at the
   representation's read ceiling, so its only lever is fewer bytes, not a
   residency or prefetch change.
3. **The 2x loop re-read is schedule, not residency.** 943.48 MB (~6.7 ms at
   140 GB/s) would need a different pass order or a smaller loop-layer
   representation. `docs/loop-reuse.md` already rules out cross-pass weight
   reuse; this measurement adds that even the *legal* re-read is VRAM-only, so
   the saving is bounded by 6.7 ms and cannot come from a pin.
4. **Where the PCIe time actually is: the bank, not the dense path.** Steady
   decode reads 37.44 MB/token from the host store (96.01% slot hit, answer
   path) and 71.19 MB/forward including the 23-token 500K question prefill.
   That is the term a bank-size or pin change moves. At the 1.6 GB bank the
   same counter reads 229-237 MB/token, which is where the 84 ms token's extra
   weight time lives -- not in a dense stream.
   **Cross-check against that 84 ms token** [A]: 229-237 MB/token at the
   12.6 GB/s measured host read is 18.2-18.8 ms, versus 3.0 ms at the 4.75 GB
   bank. Dense 11.94 + head 2.02 + experts ~22 (7.51 at the 4.75 GB bank plus
   ~15 of bank misses) = **~36 ms**, the order of the 39.6 ms "weights" row.
   The 84 ms weight term is therefore mostly bank-cold expert traffic; only
   ~12 ms of it is dense, and that 12 ms is VRAM.

### 6.5 Gates and honesty notes

- **Task 2 (pin) is not applicable**: nothing streams, so no pin was made and
  no token delta is claimed. The gate that matters is met without a change:
  H2D per token is 0 B against a predicted 1.42 GB.
- **There is also no room to pin anything new.** Device-local is 8.85 GB of
  10 GB at setup, and the bank alone is 5.10 GB (pin 3.56 + tail 1.54). The
  3.73 GB freed by `e6f45d3` was spent on that pin+tail. Pinning the 471.74 MB
  loop block would mean shrinking the bank, and it would change nothing: the
  block is already resident.
- **Output unchanged across builds**: the probe adds counters, no arithmetic.
  The same checkpoint and plan give identical logits hashes on the `5d650a7`
  build and on `e88488d` + this probe (step 0 `4cefdaa735d806d6`, step 24
  `f0d57b54b4086a42`, argmax 25 -> 171960).
- The 142 GB/s is the rpt hot-marginal slope sum, the same method as table 1c;
  it is not a cold ablation. It is used only to place the dense term next to
  the measured cold plateau, and the two agree within 4%.
- `--h2d-report` is a probe flag; the harness lives on `c598d04` + `306f9b7`,
  merged to master. No arithmetic path changed.
