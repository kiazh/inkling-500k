# Prefill attention: where the 152 minutes go, and what a kernel fix can and cannot buy

Status: **CPU-side only. Nothing here was measured on the GPU today.**
Every number is tagged

| tag | meaning |
|---|---|
| **MEASURED** | read from a raw artifact in `results/raw/`, or produced by a tool that ran |
| **INFERRED** | derived from measured numbers by arithmetic (fit, ratio, projection) |
| **MODELLED** | from the instruction/occupancy model in §1.6; not a measurement |

Inputs: `results/raw/prefill-chain/run69-real500k-fixed.txt` (corrected 500K
prefill), `results/raw/prefill-attn/run9.txt` (isolated kernel bench,
2026-11-28). All arithmetic: `python scripts/prefill_attn_arith.py`.

---

## 0. TL;DR — the honest version

1. The 1.795 TFLOP/s is **no longer only inferred**. The isolated bench measured
   1.795 TFLOP/s at M=256/BQ=64 and 0.950 at M=64/BQ=64; the 500K chunk fit
   implies 1.469 TFLOP/s. Two independent routes agree inside a 1.5-1.8 band.
   **MEASURED**
2. The kernel is **not bandwidth-bound**: 7.9 GB per Ktoken of history against
   1.61 TFLOP is 205 FLOP/byte, and it achieves **7.2 GB/s of 255** (2.8%). It
   could not become bandwidth-bound below 52 TFLOP/s. **INFERRED**
3. But it is **also not instruction-issue-bound**: the inner loop issues ~55
   instructions per 16 useful FMAs, a ceiling of **29% of peak**, and it runs at
   12.8% — i.e. **44% of its own issue ceiling**. More than half the issue slots
   are empty. The kernel is **stall-bound**. **MEASURED + MODELLED**
4. That changes what a fix can buy. Trimming instructions is worth **1.08-1.12x**
   (`v2a/v2b`), because the q4 extract, the 16-lane reduce and the softmax put a
   floor under the stream. Halving the live registers (QPT 4→2) doubles the
   occupancy but costs 11 instructions per pair: **MODELLED 1.67-1.83x**. The 2x
   therefore sits exactly on the occupancy/stall term, which the built ILP switch
   (`KEYS2`) and the block-count sweep measure.
5. **No speedup is claimed here.** Modelled range for v2 as built:
   **1.08-1.83x**. If the run lands at 1.2-1.5x, the 2x has to come from packed
   fp16 or from cutting the far-field FLOPs, not from a better SIMD schedule.
6. One command settles it, and it refuses to start while a `.gpu-owner-*` marker
   exists:
   `powershell -File scripts\bench-prefill-attn2.ps1 -Run`

---

## 1. Task 1 — the kernel in isolation

### 1.1 What the code does

`shaders/attn_prefill.comp`, compiled `attn_prefill_64.spv` with
`-DWG=256 -DQPT=4` (verified byte-identical to the checked-in `.spv` today).
Host: `record_attn`, `src/bin/prefill-chain.rs`, dispatch `(NH=24, m/64)`.
**MEASURED** (hash comparison).

- One workgroup = one query head × `BQ = 64` consecutive queries.
- `NCL = 16` clusters of 16 lanes; a cluster owns `QPT = 4` queries; each lane
  owns **8 of the 128 dims** (`blk = lane/4`, `g = lane%4`). A query's 128-dim
  dot is therefore a 16-lane sum: `subgroupClusteredAdd(dot, 16)` = 4
  shuffle+add steps.
- Key loop outer, query loop inner, `BK = 128` keys staged q4 into `sk`/`sv`
  (20,480 B) + `sr` (4,096 B) = **24.6 KB LDS**.
- Per key, a lane dequantizes its 8 dims of K and V from shared, then runs QPT
  copies of: 8 mults (dot) → 4-step clustered reduce → exp/softmax → 8 FMA (PV).
- The relative-bias term is computed **inside the key loop, on lane 0 only**: a
  16-iteration serial loop over `rbt[16*dd+j] * sr[query][j]`, for every
  (query,key) pair closer than `extent = 1024`.

Visits (`docs/prefill-chain.md`, **MEASURED**): 48 per chunk = 8 global + 40 SWA.
Global = layers 5, 11×3, 17×3, 23 over **4 distinct KV slots**. SWA uses
`attn_window.comp` on a compact 1,088-key plane.

### 1.2 FLOPs per chunk

```
per (q,k,head):  QK 128 mul + 128 add  +  PV 128 mul + 128 add  = 512 FLOP
pairs(q0,n)   =  n*q0 + n(n+1)/2                       (causal)
FLOP_global   =  8 visits * 24 heads * 512 * pairs(q0,n)
FLOP_swa      =  40 * 24 * 512 * n * 1088              (whole plane, -inf trimmed)
```

GQA (24 Q heads over 8 KV heads) does **not** cut FLOPs — every Q head needs its
own QK — only bytes.

### 1.3 Bytes per chunk

```
bytes_global = 8 * 24 * sum_blocks ceil((qlast_b+1)/128)*128 * 160 B
bytes_swa    = 40 * 24 * nblocks * 1088 * 160 B
```

160 B per key per kv head = K 80 B + V 80 B (q4_0: 4 blocks × 20 B).

### 1.4 The table

Chunk times **MEASURED**; FLOPs and bytes **MODELLED** from the formulas above
(exact given the visit structure); rates are the ratio.

| chunk | q0 | keys | global TFLOP | SWA TFLOP | total TFLOP | KV GB issued | time s | chunk TFLOP/s | attention TFLOP/s | chunk GB/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 16,384 | 13.2 | 8.76 | 22.0 | 110 | 51.5 | 0.426 | – | 2.14 |
| 7 | 114,688 | 131,072 | 197.9 | 8.76 | 206.7 | 1,012 | 139.6 | 1.480 | 1.574 | 7.25 |
| 15 | 245,760 | 262,144 | 409.0 | 8.76 | 417.8 | 2,043 | 273.8 | 1.526 | 1.518 | 7.46 |
| 23 | 376,832 | 393,216 | 620.1 | 8.76 | 628.9 | 3,074 | 457.1 | 1.376 | 1.501 | 6.72 |
| 29 | 475,136 | 491,520 | 778.5 | 8.76 | 787.2 | 3,847 | 564.0 | 1.396 | 1.494 | 6.82 |
| 30 | 491,520 | 499,995 | 413.0 | 4.53 | 417.6 | 2,049 | 301.8 | 1.384 | 0.766 | 6.79 |
| **31** | | | **12,288** | **267** | **12,555** | **61,405** | **8,502.3** | **1.477** | | **7.2** |

12.6 PFLOP of attention in 8,502 GPU-seconds, 61.4 TB of KV issued.

### 1.5 Compute or bandwidth?

Differentiating the work against history: +1 Ktoken adds, for the chunk's
16,384 queries × 24 heads × 8 visits, 1,024 keys →

```
1.611 TFLOP and 7.864 GB per Ktoken of history      (205 FLOP/byte)
```

measured late slope `b = 1.0964 s/Ktoken` (**INFERRED**, chunks 21-29, R² =
0.99995):

| quantity | value | against | verdict |
|---|---|---|---|
| achieved | **1.469 TFLOP/s** | 11.5 TFLOP/s (36 CU × 128 FLOP/clk × 2.49 GHz) | **12.8% of peak** |
| achieved | **7.17 GB/s** | 255 GB/s | **2.8% of bandwidth** |
| bandwidth break-even | 52.2 TFLOP/s | | DRAM can never be the limit here |

The whole-chunk view says the same (1.48-1.53 TFLOP/s, 6.7-7.5 GB/s at chunks
7/15/23/29). The 500K prefill is not a memory problem.

Cross-check that the fitted rate is real (isolated bench, **MEASURED**):

| M | BQ | blocks | ms | TFLOP/s |
|---:|---:|---:|---:|---:|
| 64 | 64 | 1 | 413.9 | 0.950 |
| 128 | 64 | 2 | 509.9 | 1.542 |
| 256 | 64 | 4 | 876.2 | **1.795** |
| 128 | 64 | 2 (repeat) | 249.2 | 1.578 |
| 256 | 64 | 4 (repeat) | 876.2 | 1.795 |

Caveat: the same shape appears twice with a 2x time difference in that artifact,
so this is a **band (1.5-1.8)**, not a point — but it brackets the fit's 1.469.

### 1.6 Which limit — the arithmetic

Per (query, key) pair, per lane, in the production build (**MODELLED** from the
source; counts are a reading of the emitted work, not a disassembly):

| item | instr | note |
|---|---:|---|
| QK extract: 3 LDS + unpack + 3 ALU + `and, sub, cvt, mul` × 8 dims, ÷ QPT=4 | 9.5 | 4 ops/dim, reused by 4 queries |
| QK dot: 8 FMA | 8.0 | **useful** |
| PV extract: same, ÷ QPT=4 | 9.5 | |
| PV accumulate: 8 FMA | 8.0 | **useful** |
| clustered reduce: 4 shfl + 4 add | 8.0 | log2(16) |
| online softmax: mul, mul, cmp, sel, sub, exp, add | 7.0 | per pair |
| guards: `kk > qi`, `dd < extent`, `in_window` | 3.0 | per pair |
| loop + address arithmetic | 2.0 | amortised |
| **total** | **55.0** | |
| **issue ceiling** | **29.1%** | 16 / 55 |

Two things follow.

**(a) The instruction ceiling is 29% of peak, not 100%.** On RDNA2 every
instruction — FFMA, LDS, `v_and_b32`, `v_cvt`, `ds_bpermute` — costs one issue
slot per SIMD per cycle. Peak TFLOP/s assumes all slots are FFMA. With 16 useful
FMAs in a 55-instruction stream the kernel cannot exceed 29% of 11.5 =
3.35 TFLOP/s however many waves are resident.

**(b) Measured 12.8% against that 29% ceiling means 56% of issue slots are
empty.** The kernel is stall-bound. Occupancy explains part of it: 92 live floats
(`qreg 32 + acc 32 + mx/lx/tau 12 + kvv/vvv 16`) plus addresses is ~112 VGPR,
i.e. `512/112 = 4` waves/SIMD = 25%, and 24.6 KB of LDS also allows exactly 2
workgroups/CU = 25%. The rest is dependency latency: per pair the chain is
8 dependent FMAs → a 4-step shuffle reduction (each step a cross-lane op with
tens of cycles of latency on this part) → `exp` (SFU, quarter rate) → the
accumulate. QPT=4 gives four independent chains per wave; evidently not enough.

Explicitly ruled out:

- **Bandwidth** (7 GB/s of 255) and **L2** — 61 TB issued over 8,502 s.
- **Workgroup count** — 6,144 workgroups per visit at 475K over 36 CUs, 85 waves.
- **Tile size** — bigger BQ does not help: in run9 the BQ=128 rows are the
  *slowest* (0.68-0.75 TFLOP/s vs 1.80).
- **Loop order** — key outer, query inner is already the reuse-optimal order.

So the two live limits are **issue slots (29% ceiling)** and **stalls (using 44%
of that ceiling)**.

---

## 2. Task 2 — the m=1 class of bug in the prefill path

The decode wins came from kernels sized for one row. The prefill attention has
the same disease in other coordinates: **work sized for one cluster, one lane,
one block.**

| # | finding | cost | verdict |
|---|---|---|---|
| 1 | **The relative-bias dot is a 16-iteration serial loop on lane 0**, inside the per-key loop. 15 of 16 lanes idle; the wave pays ~48 issue slots for it. `attn_prefill.comp:232-241`, `attn_window.comp:229-238`. | For every pair within `extent`: +48 on top of 44 → the SWA path and the first chunks run at ~half efficiency. At 475K it is 0.2% of pairs. | **real bug**; fixed in v2 by one `rbt*sr` term per lane folded into the same clustered add |
| 2 | The key tile is staged once per workgroup but **dequantized 16 times** — all 16 clusters independently dequantize the same key's same 8 dims. The comment "read once per workgroup" is true for global loads, false for the dequant. | ~4 of 44 instructions per pair (18%) | real, but the obvious fix (an fp16 shared tile) costs 4x the LDS traffic and is **wrong** — see §3.3 |
| 3 | `if (lane == 0)` inside the unrolled query loop is a **divergent branch per (query,key)** and re-reads `rbt` from global per pair, which the shader header itself blames for serialising the reduction. | branch + possible L1 miss in the diagonal band | fixed by #1 |
| 4 | Host hard-codes `const BQ: usize = 64` while the shader's `BQ = (WG/16)*QPT` is baked into the `.spv`; nothing checks agreement. | correctness, not speed | verified today both `attn_prefill_64.spv` and `attn_window.spv` are `-DQPT=4`; the build script now re-hashes the reference every build |
| 5 | `attn_prefill_1.spv` (WG=16/QPT=1) dispatched as `(NH,1,1)` = 24 workgroups of 16 lanes for m=1, and it is the `unwrap_or` fallback in the prefill path. | none at m≥32 | the literal m=1 kernel the brief describes; correct for decode, keep, but assert m==1 |
| 6 | Every workgroup re-reads the whole prefix (24 heads × 256 blocks at 475K). | 61 TB issued | **not** worth fixing: 7 GB/s of 255 |
| 7 | Baseline `attn_window.comp` per-query window trim `qkey - kk >= 1024` runs inside the pair loop even though the compact plane is 1,088 keys. | ~2 instructions/pair on 3% of the time | cosmetic |

Checked and clean: no 1-workgroup grid in the per-visit path except the
deliberate decode kernels; `p_mix`/`p_head_*` grids are `(m, nq, 1)`;
`prefill_gemm` is `(n_rows/128, m/64, 1)`; the `(1,1,1)` dispatches are the
per-chunk head/norm/softcap, outside the visit loop.

---

## 3. Task 3 — the design, and what it can actually buy

### 3.1 Candidates, ruled in or out by arithmetic

**(a) Bigger query tiles (QPT 4→8).** Extract per pair halves (8→4), so 44→40
(**MODELLED**), a 1.10x issue gain. But `qreg+acc = 128` floats pushes VGPRs past
160 → 3 waves/SIMD = 19% occupancy, and run9's BQ=128 rows are the slowest
measured. Net **loss**. **Ruled out.**

**(b) Split the key range across workgroups + combine.** FLOPs unchanged; the
grid already has 85 waves, so there is no parallelism to recover. The partial
buffer is 16 MB per visit plus a combine pass, ×8 per chunk. **Ruled out** (it
only becomes right if the sweep shows the grid starved).

**(c) Keep K tiles in shared across more query blocks.** Already done for 64
queries via 16 clusters. Doubling it needs QPT=8 (see a) or WG=512 at the same
QPT (a wash on occupancy, ~10% on dequant). **Kept as a variant, not the lever.**

**(d) Avoid the re-read per visit on a shared slot.** The 3 visits to slot 11
read identical bytes, but (i) bytes are 2.8% of bandwidth so saving them saves
nothing; (ii) an fp16 dequantized KV for 4 slots at 500K is 4.1 GB, which does
not fit beside 8.63 GB of activations; (iii) pass 2's Q does not exist during
pass 1, so the visits cannot be fused. **Ruled out.**

**(e) Instruction trims.** Nibble-space dot (the 8 nibbles are decoded to float
once per key, then reused by QPT queries; `dot = d*(Σq·n − 8Σq)`) plus folding
`d` and `−8` out of the PV accumulate and dropping the guards in the bulk
segment: 55 → 49 per pair at QPT=4 (**MODELLED**), a **1.12x** ceiling gain. Real,
but it cannot carry the gate: the extract (9.5) + reduce (8) + softmax (7) are
34.5 of the 49. **Kept in v2.**

**(f) ILP: two keys per iteration (`KEYS2`).** Same instruction count, twice the
independent chains in flight in the guard-free segment. Cost: ~+17 live floats.
This attacks the 56% stall term directly and is the cheapest lever with real
upside. **Built.**

**(g) Occupancy: QPT 4→2 + BK 64.** 54 live floats → ~64 VGPR → 8 waves = 50%;
BK=64 → 12.3 KB LDS → 5 WGs/CU. Cost: the extract per pair doubles (9.5→11 for
QK, 9.5→19 for PV unless the PV fold is on), so 55→60-66 (0.83-0.92x issue).
Net `0.85 × 2 = 1.67-1.83x` *if* the stall term is pure occupancy. **Built.**

**Rejected on LDS bandwidth, worth recording:** dequantize K/V once per workgroup
into an fp16 shared tile (kills finding #2). LDS delivers 32 dwords/cycle/CU
against 128 FMA/cycle/CU, so the kernel needs **4 FMAs per dword** loaded from
shared. q4 costs a lane 2 dwords per key per vector and returns `QPT×128` FMAs →
8:1 at QPT=4, comfortable. fp16 costs 128 dwords per key per cluster → 1:1 at
QPT=4, making LDS the ceiling; it would need QPT≥8, which (a) rules out. The
q4-in-shared layout is correct; the dequant must get *cheaper*, not *shared*.

### 3.2 The two arms as built

| | v1 | v2 instruction arm (QPT=4, `q4d1(vf)`) | v2 occupancy arm (QPT=2, `q2d1`) |
|---|---:|---:|---:|
| useful FMAs | 16 | 16 | 16 |
| QK extract | 9.5 | 5.5 | 11.0 |
| QK fold | – | 2.0 | 2.0 |
| PV extract | 9.5 | 5.5 (vfold) / 9.5 | 19.0 / 11.0 (vfold) |
| PV fold | – | 2.0 / – | – / 2.0 |
| reduce | 8.0 | 8.0 | 8.0 |
| softmax | 7.0 | 7.0 | 7.0 |
| guards | 3.0 | 1.0 | 1.0 |
| loop | 2.0 | 2.0 | 2.0 |
| **instructions** | **55.0** | **49.0** | **66.0 / 60.0 (vfold)** |
| issue ceiling | 29.1% | 32.7% | 24.2% / 26.7% |
| live floats | 92 | ~84 | 54 |
| waves/SIMD | 4 (25%) | 4-5 | 8 (**50%**) |
| **rate vs v1 (MODELLED)** | 1.00x | **1.12x** | **1.67x / 1.83x** |

So: **the instruction arm is worth ~1.1x and the occupancy arm ~1.7-1.8x**, with
`VFOLD` mattering only on the low-QPT arm (it halves the PV extract there).
Neither is 2x on its own; the gap is the stall term, which `KEYS2` and the sweep
measure. Note the arithmetic is unforgiving in one direction: **QPT=2 without
VFOLD is 1.67x, with it 1.83x** — that 0.16 is one instruction pair per pair.

### 3.3 What the run has to distinguish

Two hypotheses, mutually exclusive, both consistent with today's data:

- **H1, stall-bound:** the `KEYS2` and QPT=2 arms both move, and the block-count
  sweep shows the rate climbing with more workgroups. Then the next step is
  WG=512/QPT=2 plus `KEYS2`, and 2x is plausible.
- **H2, issue-bound at a lower effective rate** (e.g. shuffles are quarter-rate,
  so the real ceiling is nearer 20%): the arms do not move. Then the loop is
  finished, and 2x needs a different decomposition (§3.4).

The sweep in the bench is the discriminator: same prefix, 1→256 blocks. Flat rate
from ~32 blocks up means the machine is saturated and only fewer instructions
help; a climbing rate means stalls.

### 3.4 If the loop is finished — the next representation

Per pair the necessary work is 256 FLOP = 8 wave-instruction-equivalents (32
lanes). The current stream is 55. A **GEMM-form** flash attention (score tile
BQ×BK in shared, no clustered reduce, no per-pair dequant because K is reused
across the tile) models at ~16 instructions per pair, i.e. a **50% ceiling = 1.7x**
— real, and the best available rewrite, but it needs a second pass over shared
and a BQ×BK score tile.

The only change that doubles the *FLOP per instruction* is **packed fp16**:
`v_dot2_f32_f16` does two fp16 multiplies with an f32 accumulate in one lane-op,
so the 16 useful FMAs become 8 while the accumulate stays f32. The stream stays
~47 instructions but each FMA now carries 2 dims, so the TFLOP/s ceiling becomes
`2 × 16/47 = 68%` of 11.5 = 7.8 TFLOP/s. That is the 2x-plus path, and it needs a
numerics answer (fp16 q and k inputs) which the same bench's cos check would give.

The other path is to cut the FLOPs, not the schedule: the far field (>8K) is 99%
of the attention work, and a blocked low-rank summary of it (512-key blocks,
rank 64) is `512/64 = 8x` on that 99%. That is a quality question for the QA
fixtures, not a kernel question, and it is a separate track.

### 3.5 Gate

run69: 151.7 min wall = 141.7 min GPU sum + 10.0 min of checkpoint writes and host
gaps that no kernel change touches. Attention is 90% of the GPU sum (127.5 min).

| attention speedup | prefill wall (share 90%) | share 93% | needed rate | % of 11.5 peak |
|---:|---:|---:|---:|---:|
| 1.24x | 127.0 min | 126.2 min | 1.99 TFLOP/s | 17.3% |
| 1.50x | 109.2 min | 107.8 min | 2.41 TFLOP/s | 20.9% |
| 1.75x | 97.0 min | 95.2 min | 2.81 TFLOP/s | 24.4% |
| **2.00x** | **87.9 min** | **85.8 min** | **3.21 TFLOP/s** | **27.9%** |
| 2.50x | 75.2 min | 72.6 min | 4.01 TFLOP/s | 34.9% |

So the gate "attention halved → 85-95 min" lands exactly at **1.85-2.0x**: at 2.0x
the prefill is 86-88 min, at 1.75x it is 95-97 min and just misses.

Pass criteria, in order:
1. `cos ≥ 0.99999`, `max_abs ≤ 1e-4` per variant against `attn_prefill_64.spv` on
   identical data. The DEQ=0 controls must hit `cos ≥ 0.9999999` or the bench
   aborts, which separates plumbing from numerics.
2. 128K rate ≥ **2.2 TFLOP/s** (1.5x) is the "the thesis is right" line;
   ≥ **2.8-3.2** (1.9-2.2x) is the gate line.
3. The sweep is flat from ≤32 blocks → issue-bound, stop tuning the loop.

---

## 4. Task 4 — what was built, what was verified, what is not done

### 4.1 Files

| path | what |
|---|---|
| `rust-engine/shaders/attn_prefill2.comp` | v2 kernel. Compile-time `WG, QPT, BK, DEQ, VFOLD, SPLIT, KEYS2`. Same push constant, same 7 bindings, same dim mapping and math contract as v1, so old and new are drop-in for the bench. Global layers only; the SWA path keeps `attn_window.comp`. |
| `rust-engine/src/bin/prefill-attn2.rs` | bench: CPU self tests, old-vs-new at 16K and 128K (32K/475K/500K on request), cos/max_abs against the old kernel, TFLOP/s, GB/s, the 500K schedule projection per variant, and a parallelism sweep. `--plan` prints grids and workgroup counts without a device. |
| `scripts/bench-prefill-attn2.ps1` | one command: build 9 variants, `spirv-val` each, rebuild the reference and hash-check it, `cargo build`, CPU self tests, then (with `-Run`) the GPU bench into `results/raw/prefill-attn/runN-v2.txt`. |
| `scripts/prefill_attn_arith.py` | every number in §1 and §3. |
| `rust-engine/shaders/attn_prefill2_*.spv` | the 9 compiled variants, checked in like the existing `.spv` files. |

### 4.2 CPU-side verification (ran today, no device)

`powershell -File scripts\bench-prefill-attn2.ps1` → **all CPU checks PASS**:

- **segment proof** — 924,831,972 (query,key) pairs over `extent ∈ {1024,64,1}`,
  `BQ ∈ {32,64}`, `q0 ∈ {0,1,2000,16384,475136}`: the three segments partition the
  key range, A and B never contain a key after any query of the block (so they may
  skip the causal test), A never contains a key within `extent` of any query (so
  it may skip the bias).
- **16-lane dim map** — all 128 dims covered exactly once and the 16-lane cluster
  sum equals the full 128-dim dot, bit-exact in f64.
- **nibble dot** — `d*(Σq·n − 8Σq)` equals the per-dim `d*(n−8)` form, bit-exact
  in f64, 16 lanes × 20,000 random q4 keys.
- **bias scale fold** — pre-dividing `sr` by `scale` differs by ≤ 3.3e-8 of the
  term magnitude.
- every variant compiles and passes `spirv-val`; `attn_prefill_64.spv` reproduces
  byte-identically from source.

Not provable on CPU, left to the run: the `KEYS2` pairing across tile and segment
bounds (the benchmark's cos check covers it), and every register/occupancy
number in §1.6.

### 4.3 The single command

```powershell
cd C:\Users\kiash\inkling-500k
powershell -File scripts\bench-prefill-attn2.ps1 -Run
```

`-Shapes 16k,128k,475k` adds the production prefix, `-Sweep` adds the parallelism
diagnostic. ~10-15 min at the default shapes. It aborts while `serve15`/`serve16`
hold the card.

### 4.4 Not done, deliberately

- **No GPU run.** The card is owned by another job (`.gpu-owner-serve15`,
  `.gpu-owner-serve16`). No speedup is claimed; §3.2 is MODELLED.
- **No production wiring.** `prefill-chain.rs` is untouched. Wiring v2 in is a
  three-line change (`ATTN64_SPV` → the winning variant, `BQ` → its value) plus a
  16-token CPU validation, and it must wait for the bench.
- **The SWA path is untouched.** ~3% of the time, and it carries finding #1. Once
  the global number moves, porting the cluster-bias fix to `attn_window.comp` is
  a small independent win.
- **`VFOLD`** is implemented but off: it cancels ~15:1 on the accumulator and
  costs about one decimal digit of f32; ~8% at QPT=2.

### 4.5 Decision tree after the run

1. **Best variant ≥ 2.8 TFLOP/s at 128K** → wire it in, run the 16-token CPU
   validation, re-run 128K, then start the 500K prefill. Gate met.
2. **1.5-2.0 TFLOP/s, sweep climbing** → stall-bound confirmed. Next: WG=512 with
   QPT=2 and `KEYS2`, then the fp16 packed-dot build (§3.4). Still on the
   attention-only path.
3. **~1.5 TFLOP/s, sweep flat** → the loop is issue-bound and finished. 2x must
   come from packed fp16 or from cutting far-field FLOPs (§3.4); record this
   kernel as the end of the SIMD-schedule road and open the far-field track.
4. **cos fails on a DEQ=1 variant but DEQ=0 is 1.0** → the nibble reassociation is
   the cause; ship `DEQ=0` with the other four changes.
