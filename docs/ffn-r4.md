# ffn-r4: the R-row expert GEMV on the real 68 B bank

Written 2026-12-03. Engine `serve-500k`, model `Inkling-2-Mini-UD-IQ2_XXS.gguf`,
layer 7, RX 6700 10 GB.

Status: **the wall is bytes and the pattern is not the term (23): the same
180.49 MB read contiguous, bank-scattered and routing-ordered gives 141.5 / 141.6
/ 141.7 GB/s with identical integrity sums. 141.7 GB/s = 44% of peak is this
session's ceiling for every kernel measured (GEMV 139.3, shipped 137.0). The
250 GB/s pattern gain and the -9 ms are withdrawn; the weight path is 19.8 ms.
Psumbook (18), the residual family (20) and the 266 GB/s reading (22.5) are
closed.** The 11:41 run's
"cold" was not cold: the inherited 160 MiB *read* flush does not evict (11.4,
15). A writing flush (`--flush fill`) does, and with it the bank measures
**R1 90.8, R2 46.5, R4 23.4 GB/s** cold at 180.49 MB, `diffbits 0`, `row-GB/s`
flat at ~94. The R4 gate (>= 200 GB/s) fails by 8.5x, and the padded 80 B bank is
not a win (15.2). The kernel is x-address-bound (11.3): collapsing x gives
172 GB/s at R4. Next: stage x in shared and re-run (16).

Tags: **[M]** measured (raw log cited), **[A]** arithmetic, **[P]** projection.

New files:

| path | what |
|---|---|
| `rust-engine/shaders/ffn_r4.comp` | R queries per loaded 68 B block, shipped `madd8` + codebook gather |
| `rust-engine/src/bin/ffn-r4-bench.rs` | real-GGUF bench: shipped GEMV vs R4 at R=1/2/4, cold flush, exactness, CSV |
| `results/raw/ffn-r4/` | `build.log`, `cpu-check.log`, `compile-only.log`, `spv/` (14 cells) |

---

## 1. The claim under test, and the delta the probe hid

The wpath probe's block row is the one that "broke the ceiling":

```
S1_BLK_T128_R1  hot 238.1  cold 0.7624 ms  223.6 GB/s  read_useful 170,459,136  read_req 200,540,160
S1_BLK_T128_R4  hot 103.0  cold 0.6820 ms  249.9 GB/s  row-GB/s 999.7          windows 2,506,752
```

`read_req / windows = 80.0` and `read_useful / windows = 68.0` **[M,
`results/raw/wpath/matrix.csv`]**. So the probe's block mode read **80 B per
block**, not 68: `w4[w*5 + q]` addresses byte `w*80 + q*16`, so every block base
was 16-byte aligned and every block was fetched as 5 aligned `uvec4`.

**That is not the bank.** `build_bank` writes 66 -> 68 B (`[d f16 + 2 B pad][64 B
qs]`), so consecutive blocks are 68 B apart and a block base is 4-byte aligned;
only every 4th block starts on a 16-byte line. The real kernel reads those 17
words as scalar `u32` (`iq2xxs_gemv_shape.comp:110-118`, compiled as `shape28`). Reading 68 B blocks
with `uvec4` indexing would be a misaligned access and is not legal.

So the probe measured an **80 B-padded, 16-byte-aligned layout** — which is
exactly the "split `qs` from `d`, make every block 16-byte aligned" representation
proposed in `weight-path.md` 4.7 item 2, at the cost of +17.6% bytes. It did not
measure the bank. This bench builds **both buffers from the same tensor bytes**
and reports each, so the delta is measured rather than argued:

| arm | stride | request per block | bytes moved per 68 useful |
|---|---:|---:|---:|
| `L68` (the bank) | 68 B | 17 scalar u32 | 68 |
| `L80` (the probe) | 80 B | 5 aligned uvec4 | 80 (1.176x) |

`--layouts 68,80` runs both; the gate is on `L68` only.

## 2. Why the probe's 249.9 is not yet evidence

In the same row, the **hot** rate is 103.0 GB/s and the **cold** rate is 249.9 —
cold is 2.4x faster than hot. A cold dispatch reads at most what a hot one reads;
this is not a tight measurement, it is a contradiction inside one cell. The same
holds for every block R4 cell of that run (`S1_BLK_T256_R4` 99.3 -> 250.2,
`S1_BLK_T512_R4` 93.9 -> 239.8, `S2_BLK_T128_R4` 95.2 -> 232.9) **[M,
matrix.csv]**, while the R1 block cells and the stream cells are self-consistent.

Two candidate explanations, and this bench distinguishes them:

1. **The session was in a faster state than `weight-path.md` 5.** The probe's own
   contiguous-stream control printed **304.6 GB/s** in that run [M, `run.log`]
   against the 139.5-141.4 plateau recorded for the identical kernel and buffer
   size. If the card really delivered ~305 GB/s that session, then 249.9 for an
   aligned 80 B stream is ordinary and the plateau in the docs is stale.
2. **The cold timer under-measured long dispatches.** The R4 block kernel is the
   longest cell in the matrix (4.7 FMA/byte), and its cold number is ~0.68 ms
   while the host-timed hot loop says 1.65 ms/dispatch.

The bench therefore reports **four** things per cell and refuses to call a cell
admissible unless they agree: GPU-timestamp cold, host-subtract cold, host-timed
hot, and the same-run contiguous-stream control. `cold_ms < 0.95 * hot_ms` is
printed as `COLD<HOT` and fails the gate even if the rate clears it.

---

## 3. The kernel: `ffn_r4.comp`

Shape (the probe's winning cell, applied to the bank): **one 68 B block per
thread**, `WG_THREADS` threads per workgroup, **9 threads per output row** (one
per block), `ROWS_PER_WG = WG_THREADS/9` rows per workgroup, `grid.y` = expert.

| `WG_THREADS` | rows/WG | active threads | rows of x per dispatch |
|---:|---:|---:|---:|
| 128 | 14 | 126 / 128 | 2304 per expert |
| 256 | 28 | 252 / 256 | 2304 per expert |

`WG_THREADS=256` deliberately reproduces the shipped kernel's **28 rows/WG** with
a different thread mapping (1 row x 1 block per thread instead of 1 row-pair x 1
block), so the comparison isolates the mapping rather than the row count.

Per thread, per block:

1. all **17 words** of the block are loaded before any is consumed (17 scalar
   `u32` at 4-byte alignment for `L68`; 5 aligned `uvec4` for `L80`);
2. `d = unpackHalf2x16(word0).x`;
3. for each of the 8 groups: `q0 = word(1+2i)`, `q1 = word(2+2i)`,
   `db = d * (0.5 + float(q1 >> 28)) * 0.25`, then for `l` in 0..3,
   `i0 = (q0 >> 8l) & 0xFF`, `s0 = s8_at((q1 >> 7l) & 127)`,
   `a_r += madd8(g[i0], s0, x_r[xb], x_r[xb+1])`, and `acc_r += db * a_r` per query r;
4. the 9 per-block partials are summed **in ascending b** by the thread with
   `b == 0`, exactly as the shipped kernel's reducer does.

The **codebook gather is kept** (`g[i0]`, `s8_at(...)`), and `madd8` is the
shipped function verbatim, including its reduction tree. `ROWS_Q` selects 1, 2 or
4 queries with separate accumulators; the weight words are shared.

### 3.1 Exactness at R=1, proven on CPU

`ffn-r4-bench --cpu-check` transcribes both kernels' index arithmetic and
arithmetic into scalar Rust and runs them on the real repacked layer-7 bytes. It
needs no Vulkan device, so it ran now:

```
8 experts:   cpu-check R=1 vs shipped indexing: 2048 rows, diffbits 0, max_abs 0.000e0
128 experts: cpu-check R=1 vs shipped indexing: 32768 rows, diffbits 0, max_abs 0.000e0
both:        cpu-check query separation: 0 of 192 pairs indistinguishable
```

**[M, `results/raw/ffn-r4/cpu-check.log`, `cpu-check-128.log`]** — 32,768 rows
(all 128 experts x 256 rows, i.e. the whole 180.49 MB bank) produce
**bit-identical** f32 output between the shipped kernel's addressing and
`ffn_r4.comp`'s, and the four queries produce distinct dots (so an R bug that
reused query 0's x would be caught). This is a CPU transcription of the two
kernels, not the GPU shader executing; the GPU diff (`diffbits` per cell in the
bench output) is the remaining step.

---

## 4. The bench

`ffn-r4-bench <gguf> --layer 7 --experts N --threads 128,256 --rows 1,2,4
--layouts 68,80`

Cells: `2 layouts x 2 thread shapes x 3 row counts = 12`, plus an optional
`--nox` pair (`L68`, T=128, R=1/4 with the x window collapsed to 1 KB) which is a
**wrong-output timing control** that separates the x-load path from the weight
read — the same idea as the `iq2xxs_diag_nox` probes.

Per cell it reports:

| column | meaning |
|---|---|
| `fma/B` | 3.76 x ROWS_Q, the madd8 multiply-adds per useful weight byte |
| `hot GB/s` | 8 back-to-back dispatches, host-timed, no flush |
| `cold ms`, `cold GB/s` | 1 dispatch after a 160 MiB flush + barrier, GPU timestamps, median of 3 |
| `row-GB/s` | `cold GB/s x ROWS_Q`: bytes of output rows served per second |
| `host GB/s` | the same cold cell timed on the host as `(flush+kernel) - (flush)`, an independent clock |
| `diffbits`, `max_rel` | query 0 of the cell vs the shipped kernel's output, raw f32 bits and `max_abs / max|y|` |

and the in-run controls: the shipped kernel's own hot/cold rate, and a contiguous
`uvec4` stream over the same bytes (the session's ceiling).

### 4.1 The gate, stated before the run

1. **Rate**: best `L68` R4 cell **cold >= 200.0 GB/s** (useful 68 B bytes).
2. **Exactness at R=1**: the `L68_T128_R1` cell **and** the R4 cell's query 0 must each
   match the shipped kernel with `max_rel <= 1e-6` and `diffbits == 0` (the bench
   prints both).
3. **Admissibility**: the cell must not print `COLD<HOT` (cold below hot is not a
   bandwidth number), and `cold` must agree with `host` within 15%
   (`CLOCK-DISAGREE` otherwise fails).

All three must hold for a PASS. Two reference points for 200: the shipped 28-row
kernel measures 136.0-136.2 GB/s at 180 MB and 102 GB/s on an 8-expert visit
[M, `weight-path.md` 5.1, 5.6], and the probe's aligned 80 B arm claims 249.9 [M,
matrix.csv, but see 2].

### 4.2 Arms

| arm | experts | why |
|---|---:|---|
| steady state | **128** (180.5 MB) | the gate cell; long enough to be steady-state |
| per visit | 8 (11.28 MB) | the token's real per-visit size; §5.6 shows this is dispatch-limited (~102 GB/s for the shipped kernel), so it is reported, not gated |

The 8-expert dispatch is only ~56 us at 200 GB/s, which is the same
startup-limited regime §5.6 documents. The gate belongs on 128.

---

## 5. Exact run commands

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
$env:CARGO_TARGET_DIR = 'target-sub-c2'
cargo build --release --bin ffn-r4-bench

# 0. card must be free
Get-Process | ? { $_.ProcessName -match 'serve-500k|prefill|llama' }

# 1. the CPU replica (no GPU): R=1 indexing vs the shipped kernel, on real bytes
.\target-sub-c2\release\ffn-r4-bench.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --layer 7 --experts 8 --cpu-check 2>&1 | Tee-Object ..\results\raw\ffn-r4\cpu-check.log

# 2. the gate arm: 128 experts = the whole 180.5 MB bank, both layouts
.\target-sub-c2\release\ffn-r4-bench.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --layer 7 --experts 128 --threads 128,256 --rows 1,2,4 --layouts 68,80 `
  --csv ..\results\raw\ffn-r4\matrix.csv 2>&1 | Tee-Object ..\results\raw\ffn-r4\run.log

# 3. the token's per-visit size (8 experts), plus the x-path control
.\target-sub-c2\release\ffn-r4-bench.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --layer 7 --experts 8 --nox 2>&1 | Tee-Object ..\results\raw\ffn-r4\visit.log
```

VRAM: 180.5 MB (`L68`) + 212 MB (`L80`) + 160 MB flush + 4.7 MB out ≈ 0.56 GB.
Host read of the tensor: 180.5 MB at GGUF block size 66 B.

---

## 6. Build evidence (this session)

No GPU job was launched; the prefill held the card throughout.

| step | result |
|---|---|
| `CARGO_TARGET_DIR=target-sub-c2 cargo build --release --bin ffn-r4-bench` | **OK**, 0 errors. Fresh target dir: 12.66 s (deps included); the saved log is the same command with deps cached. 4 warnings, all pre-existing in `gpu.rs`/`iq2_tables.rs` (`results/raw/ffn-r4/build.log`) |
| profile | the crate's `[profile.release] opt-level = 2`, unchanged |
| `ffn_r4.comp` x 14 cells (`glslc -O`) | **14/14 OK**, 0.4 MB SPIR-V (`compile-only.log`) |
| function-scope storage / dynamic vector extract | **0 / 0** in all 14 cells |
| weight loads per block | 17 (`L68`, scalar u32) vs 5 (`L80`, uvec4) — the 12-load delta is visible in `OpLoad` |
| `--cpu-check` | 32,768 rows (128 experts x 256), **diffbits 0**, max_abs 0; 0/192 query pairs collide; 0.7 s |
| `--help`, `--compile-only` | OK (no device created: both return before `Gpu::new()`) |

The shader is the second one written against `glslc -O`'s no-unroll behaviour, so
every load and every group is explicit: no local array, no loop-carried array
index, no macro parameter named `x/y/z/w`.

---

## 7. What each outcome means

| observed | reading |
|---|---|
| `L68` R4 >= 200 GB/s, no `COLD<HOT`, `diffbits 0` | gate **PASS**. The FFN term becomes 0.945 GB / 200 = **4.73 ms** at R=1 and **1.18 ms** at R=4 sharing [A]. Then the m=4 verify pass is worth its exactness work. |
| `L68` ~136 GB/s but `L80` ~250 | the probe's number was the **alignment/padding**, not R and not the session. The lever is then a 80 B-padded bank: +17.6% bytes at +80% rate = 0.945 -> 1.112 GB at 249.9 = **4.45 ms** [A] (vs 6.75), and `build_bank`/the gather must change with it. |
| both `L68` and `L80` ~136 GB/s cold, `host` agrees | the probe's 249.9 was a session/timer artifact. The cold ceiling stands; the lever stays bytes per output row, and R=4 must be judged on `row-GB/s` (which would be 4x136 = 544) rather than on rate. |
| any cell with `COLD<HOT` or `CLOCK-DISAGREE` | do not quote it. Re-run with `--rounds 5` and the card otherwise idle. |

Note on R: R shares one weight read across R **queries** (tokens), which is the
m=R verify pass, not four independent tokens. `plan-50.md` records that pass at
442.8 ms/pass with 206 argmax mismatches, so `row-GB/s` is a kernel-shape upper
bound until exactness lands. Nothing here touches that gate.

---

## 8. Honesty notes

- **No GPU measurement of this bench exists.** The card ran the 500K prefill
  (PID 9660) for the whole session; only `--help`, `--cpu-check` and
  `--compile-only` were executed, and each returns before `Gpu::new()`.
- The CPU check proves the *index arithmetic and arithmetic order* are identical
  to the shipped kernel on real bytes. It does not execute the SPIR-V; that is
  what the bench's `diffbits` column is for.
- `L80` is a fabricated buffer (68 B block copied into an 80 B slot, zero
  padding) built from the real tensor bytes. It is labelled "probe geometry, not
  the bank" everywhere, including the summary line.
- The R>1 cells were never expected to be numerically comparable to anything: each
  query has its own x row by construction (`x_r[i] = (sin(i*0.00037 + 0.11 r) *
  0.5 + 1) * (1 + 0.25 r)`), and the bench checks that they do not collapse.
- The 8-expert arm is dispatch-limited (§5.6: 70-110 us per visit), so a low
  number there is not evidence about the steady state. The gate is on 128.
- The `--nox` cells are wrong by design and are excluded from the gate
  (`l68` filters `!nox`); they exist to attribute a slow R4 cell to the x path.

---

## 9. The 11:41 run: what failed, and what did not

Raw: `results/raw/ffn-r4/run.log`, `matrix.csv` (128 experts, the whole 180.49 MB
bank, 160 MiB flush, 3 timestamp rounds, 8 hot dispatches). Every cell printed
`COLD<HOT`, so the bench's own admissibility rule rejected the run.

| cell | hot GB/s | cold ms | cold GB/s | row-GB/s | diffbits |
|---|---:|---:|---:|---:|---:|
| `L68_T128_R1` | 51.8 | 2.182 | **82.7** | 82.7 | 0 |
| `L68_T128_R2` | 32.2 | 4.079 | 44.3 | 88.5 | 0 |
| `L68_T128_R4` | 18.5 | 7.803 | 23.1 | 92.5 | 0 |
| `L80_T128_R1` | 51.7 | 2.200 | 82.0 | 82.0 | 0 |
| `L80_T128_R4` | 18.6 | 7.799 | 23.1 | 92.6 | 0 |
| ref `shape28` | 79.0 | 0.954 | **189.3** | - | (ref) |

**[M]** and note the two cold columns: the GPU-timestamp cold and the
host-subtract cold (`(flush+kernel) - flush`, a separate clock) agreed to **0.6%**
on every cell (`L68_T128_R1`: 82.7 vs 83.2). So the cold measurement was *not*
the broken one. **The hot column was.**

### 9.1 The defect: the hot loop had no barrier

`hot` was `reps` dispatches in one command buffer with nothing between them. With
no dependency, the driver can start dispatch *n+1* while *n* is still running, so
two 180 MB streams interleave in DRAM; with eight, the memory system sees eight
concurrent sweeps and loses row-buffer locality. The measured consequence is
2.4x on the shipped kernel (cold 189.3 vs "hot" 79.0) and 1.6x on the R4 shape.

This is the same trap `weight-path.md` 5.5 records for the 312.5 GB/s stream
number ("`dispatch_repeat` … has no barrier between dispatches"), reproduced on
the receiving end: there, no barrier inflated a rate; here it deflates one.

So the rate is not "cold faster than hot". It is: **serialized cold is 82.7, and
the unserialized "hot" is an invalid number**. The protocol fix is one barrier per
hot dispatch plus a flush-subtract cold from the same sustained state (10).

### 9.2 What the 11:41 run does establish

Two things are already consistent and independent of the hot defect:

1. **The bank layout and the padded layout are identical on the real kernel.**
   `L68` 82.7 / `L80` 82.0 at R1, and 23.1 / 23.1 at R4 **[M]**. The probe's
   80 B-alignment hypothesis (ffn-r4.md 1) produces no measurable gain on real
   weights. The padded-bank branch of the pre-run decision rule does **not**
   trigger: there is no 1.85x to collect.
2. **R4 costs 3.6x R1's time for 1x the weight bytes.** 2.182 -> 7.803 ms, i.e.
   linear in ROWS_Q. The weight read is amortized by the sharing (that part
   works), but the per-query work grows by exactly R, and the kernel is bound by
   that per-query work, not by the 180 MB stream.

Point 2 is why the gate could not be met: at R4 the kernel needs 7.8 ms for
180.49 MB, which is 23.1 GB/s whatever the layout. The 11:41 run never ran the
`--nox` control, so the attribution of that per-query cost (x loads vs ALU) is
open; 10 adds it.

---

## 10. Protocol v2

Changes in `ffn-r4-bench`, all in the timing path:

1. **Every dispatch is separated by a barrier**, in the hot submit, the cold
   submit and the reference kernel's submit. No two dispatches can overlap, so
   the multiset of dispatches is the only difference between the arms.
2. **Three submits per cell, same iteration count `--iters` (default 8):**
   `hot` = m x (kernel; barrier) host-timed; `flush` = m x (flush; barrier);
   `cold` = m x (flush; barrier; kernel; barrier). Then
   `cold_ms = (cold_total - flush_total)/m`. The per-submit overhead cancels
   because all three are one submit of m iterations, and the flush time is
   measured in the same sustained state as the cold loop.
3. **The GPU-timestamp cold stays as the independent clock**, with a barrier
   before the closing timestamp so it cannot be taken before the dispatch drains.
   `TS-DISAGREE` is raised if it differs from the flush-subtract cold by >15%.
4. **The flush is measured on every cell** (`flush` column, GB/s over the 160 MiB
   it reads). `FLUSH-SLOW` if it falls under 60 GB/s: a flush that is not reading
   its bytes cannot be evicting anything.
5. **Eviction is tested directly.** The 8-expert arm is 11.28 MB, which fits the
   96 MB Infinity Cache. There, `cold/hot > 1.15` means the flush really does
   evict (cold is slower); `NO-EVICT` if not. At 128 experts (180.49 MB > IC) the
   correct expectation is `cold/hot ~ 1`, and the check is `cold >= 0.85 * hot`.
6. **Clock warm-up** (`--warm-s`, default 1.5 s of sustained flush) before any
   cell, plus the contiguous-stream control measured **before and after** the
   matrix, so a session that drifts is visible in the log.
7. **`--nox`** (carried from v1) runs the same kernel with a 1 KB x window: the
   control that separates the x-load path from the weight read.

Validity, all printed per cell: `COLD<HOT` (cold below 0.85x hot), `TS-DISAGREE`
(>15%), `NO-EVICT` (fits the IC but cold is not slower), `FLUSH-SLOW` (<60 GB/s).
The gate requires all four to be absent.

### 10.1 Gate, restated before the v2 run

Unchanged in substance, now with the validity preconditions made explicit:

- **rate**: best `L68` R4 cell **cold >= 200 GB/s** on the useful 68 B bytes;
- **exactness**: `L68_T128_R1` and the R4 cell's query 0 each `diffbits 0`,
  `max_rel <= 1e-6` against the shipped kernel;
- **validity**: no `COLD<HOT`, `TS-DISAGREE`, `NO-EVICT` or `FLUSH-SLOW` on that
  cell, and the stream control before/after within 5%.

Decision rule unchanged: if `L68` R4 is ~136 and `L80` R4 ~250, the padded bank
(+17.6% bytes, 1.85x rate) is the win; if both are equal, the layout is not the
term and the next lever is the per-query work (9.2).

---

## 11. The v2 runs (16:48:47 and 16:53:27, card free both times)

Raw: `results/raw/ffn-r4/run-v2.log`, `matrix-v2.csv` (128 experts),
`visit-v2.log`, `visit-v2.csv` (8 experts). Both windows began with
`Get-Process` showing no `serve-500k`/`prefill-chain`/`llama`.

### 11.1 The barrier fix worked on the memory-bound control

| kernel | v1 hot (no barrier) | v2 hot (barriered) | v2 cold | c/h |
|---|---:|---:|---:|---:|
| shipped `shape28`, 128 experts | 79.0 | **184.6** | **191.2** | 0.97 |
| contiguous stream, 180.5 MB | - | 299.5 | 315.5 | 1.05 |
| contiguous stream, 11.3 MB | - | 263.2 | 256.4 | 0.97 |

**[M]** The shipped kernel's hot rate doubled when the dispatches were
serialized (79.0 -> 184.6) and now matches its cold rate to 3%. That is the
overlap defect of 9.1, confirmed and fixed: 8 unbarriered dispatches interleave
two-to-eight 180 MB streams and lose DRAM locality.

### 11.2 The matrix, 128 experts (180.49 MB, `--flush sum`)

| cell | hot GB/s | hot ms | cold ms | cold GB/s | c/h | row-GB/s | flush | diffbits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L68_T128_R1` | 47.4 | 3.808 | 2.177 | **82.9** | 0.57 | 82.9 | 304 | 0 |
| `L68_T128_R2` | 30.6 | 5.901 | 4.126 | 43.7 | 0.70 | 87.5 | 296 | 0 |
| `L68_T128_R4` | 17.6 | 10.237 | 5.127 | 35.2 | 0.50 | 140.8 | **51** | 0 |
| `L68_T256_R1` | 49.5 | 3.648 | 2.166 | **83.3** | 0.59 | 83.3 | 297 | 0 |
| `L68_T256_R2` | 31.2 | 5.789 | 3.783 | 47.7 | 0.65 | 95.4 | 197 | 0 |
| `L68_T256_R4` | 18.1 | 9.992 | 7.445 | 24.2 | 0.75 | 97.0 | 167 | 0 |
| `L80_T128_R1` | 48.8 | 3.700 | 2.188 | 82.5 | 0.59 | 82.5 | 298 | 0 |
| `L80_T128_R4` | 18.2 | 9.893 | 7.258 | 24.9 | 0.73 | 99.5 | 141 | 0 |
| `L80_T256_R1` | 80.7 | 2.238 | 2.194 | 82.2 | 0.98 | 82.2 | 306 | 0 |
| `L80_T256_R2` | 43.8 | 4.125 | 4.070 | 44.3 | 0.99 | 88.7 | 287 | 0 |
| `L80_T256_R4` | 18.1 | 9.963 | 7.287 | 24.8 | 0.73 | 99.1 | 153 | 0 |

**[M]** All exactness checks pass: every cell and every query is `diffbits 0`
against the shipped kernel. `L68_T128_R4` is the one invalid cell: its flush
measured 51 GB/s (`FLUSH-SLOW`) and its timestamp cold disagreed 52%
(`TS-DISAGREE`), so its 35.2 is discarded; the other three R4 cells agree at
24.2-24.9.

### 11.3 The 8-expert arm (11.28 MB) and the two controls

| cell | cold GB/s | hot GB/s | c/h | diffbits |
|---|---:|---:|---:|---:|
| `L68_T128_R1` | 72.5 | 66.5 | 0.92 | 0 |
| `L68_T128_R2` | 36.5 | 35.5 | 0.97 | 0 |
| `L68_T128_R4` | 21.9 | 21.4 | 0.98 | 0 |
| `L68_T128_R1_NOX` | **176.6** | 37.1 | 0.21 | 18432 (wrong by design) |
| `L68_T128_R4_NOX` | **172.1** | 35.2 | 0.20 | 18432 (wrong by design) |

**[M]** This arm ran with the (non-evicting) `sum` flush; the NOX-vs-real ratio is
within one state, so the attribution does not depend on the flush defect.
`--nox` keeps the same instruction count, the same block read, the same `madd8`,
and only replaces the x address with a 1 KB window. R4 goes from 21.9 to
172.1 GB/s (**7.9x**) and R1 from 72.5 to 176.6 (2.4x). R4-NOX is within 3% of
R1-NOX, i.e. the weight read amortizes exactly as the sharing intends.

**The kernel is bound by the x address pattern, not by the weight bytes.** Nine
threads per row read nine different 1 KB regions, so a 32-lane warp touches up to
32 distinct 128 B sectors per load: a coalescing loss of ~8x, which is the
measured 7.9x. This is also why the shipped kernel (which stages x into shared
memory, `xs[576]`) reaches 191 GB/s on the same 180 MB while `ffn_r4` reaches 83.

### 11.4 The flush does not evict, and that invalidates "cold"

The 8-expert arm is 11.28 MB, which fits the 96 MB Infinity Cache. If the 160 MiB
flush evicted it, the stream control would be much slower cold than hot. It is
not: **256.4 cold vs 263.2 hot, ratio 0.97** [M, `visit-v2.log`]. At 180 MB
(> IC) the same control reads 315.5 / 299.5 = 1.05, as it must.

So the 160 MiB `stream_sum` sweep leaves the 11.28 MB working set in place. The
likely mechanism is the streaming replacement policy: a read-only, single-use
sweep of 160 MiB is marked evict-first, so it passes through the IC without
displacing resident lines. `weight-path.md` 5 inherited the same flush and the
same assumption; its "cold" numbers at 8 experts (102 GB/s) may for the same
reason be warmer than labelled.

Consequence for this bench: **there is no established cold state at 11.28 MB**,
and at 180 MB the flush cannot matter. So the "cold" columns above are
"flush-preceded", not "cache-cold", and the `COLD<HOT` flags (10 of 12) are
telling the truth about the protocol, not about the kernel: the GEMV's
flush-preceded dispatch is faster than its back-to-back dispatch while both
memory-bound controls are flat. **No gate rate is claimed from this run.**

The 82.9-83.3 GB/s R1 number is nonetheless reproducible: v1 (unbarriered hot,
`ts` cold) 82.7, v2 (barriered, flush-subtract cold) 82.9-83.3, and the
timestamp and flush-subtract clocks agreed within 15% on 11 of 12 cells. It is a
property of this kernel preceded by this flush, not a DRAM ceiling.

### 11.5 What the run settles

1. **The padded bank is not the win.** `L68` 83.3 vs `L80` 82.5 at R1 (+1.0% for
   L80), 24.2 vs 24.8 at R4. The 1.85x the probe's 80 B geometry promised does
   not appear on real weights. The branch in 10.1 does not trigger.
2. **R4 sharing works but is swamped by x.** row-GB/s rises (82.9 -> 140.8 at
   L68/T128) while the per-query x cost grows 7.9x.
3. **The 250 GB/s probe number is definitively not a bank rate.** The probe's x
   was a 1 KB window (`(w+q) & 63`), i.e. the NOX control: 172-177 GB/s on real
   bytes with a collapsed x is the same order as the probe's 249.9, and the real
   x path costs 7.9x at R4.

---

## 12. Next measurement method (superseded by 16)

The weight path cannot be judged until the x path stops dominating, and the
cache state cannot be called cold until a flush demonstrably evicts. In order:

1. **Coalesce x.** Stage `x` in shared memory per workgroup, as the shipped
   kernel does (`shared vec4 xs[576]`, one row per query): R=1 needs 9 KB, R=2
   18 KB, R=4 36 KB. If the device's `maxComputeSharedMemorySize` is 32 KB, use
   R=2 or stage two queries at a time. Then the same matrix should land near the
   shipped kernel's 191 GB/s at R1, and R4 either keeps it (sharing wins) or does
   not (sharing is free but x is still the term).
2. **Prove eviction before labelling anything cold.** `--flush fill` is built and
   not yet run: it *writes* 160 MiB (`fill_zero.spv`), and dirty lines must be
   allocated, so the streaming policy cannot bypass it. Acceptance test: the
   11.28 MB stream's cold/hot must rise above ~1.4. `--flush contig` (a
   contiguous 32 KB/WG sweep) is the second candidate. Until one of them passes,
   report rates as "flush-preceded", never as "cold".
3. **Then** re-run this matrix and the 180 MB comparison against
   `weight-path.md` 5.1's 136.0 GB/s. If the session's stream still reads 315 at
   180 MB (2.2x the documented plateau), fix the session question first: no rate
   on this box is comparable across sessions until the stream control reproduces.

Commands for 1 and 2 are the ones in 5, with `--flush fill` and a rebuilt
`ffn_r4.comp` that stages x. Nothing in the engine was touched.

---

## 13. Honesty notes (v2)

- Run A and B are **[M]** and their raw logs are committed. The contiguity
  tests (`--flush contig`, `--flush fill`) are **built but not run**: the card
  was held by `serve-500k`/`prefill-chain` from 16:53 onward and every wait
  window in 17:01-17:12 was busy.
- **No cold rate is claimed.** The gate is not evaluated as passed or failed on
  rate; it is not evaluable, because the flush does not establish the state the
  rate would be defined in.
- The `--nox` rates are wrong-output controls (18432 of 18432 outputs differ, by
  design); they are used only as a ratio against the real cells in the same run.
- The 128-expert arm's stream control reads 315.5 GB/s, 2.2x the 139.5-141.4
  plateau in `weight-path.md` 5.5. Whatever that is (IC residency on a 180 MB
  sweep, clock state, or a different measurement path), it is the same in both
  runs (315.5 before, 315.3 after, -0.1% drift) and it is not resolved here.

---

## 15. The fix: a writing flush (17:20 and 17:29 windows)

`--flush fill` writes the 160 MiB buffer (`fill_zero.spv`) instead of reading it.
Dirty lines must be allocated, so the streaming replacement policy cannot skip
them. Raw: `results/raw/ffn-r4/evict-fill.log` (11.3 MB), `run-fill.log`
(180.5 MB, `--layouts 68`).

**The flush now evicts, and it is measurable in the pure-stream control:**

| working set | flush | stream cold | stream hot | cold/hot |
|---|---|---:|---:|---:|
| 11.3 MB | `sum` (read sweep) | 256.4 | 263.2 | **0.97 (no evict)** |
| 11.3 MB | `fill` (stores) | 119.3 | 205.3 | **0.58 (evicts)** |
| 180.5 MB | `sum` | 315.5 | 299.5 | **1.05 (no evict)** |
| 180.5 MB | `fill` | 173.6 | 274.2 | **0.63 (evicts)** |

**[M]** This also resolves 11.4's open question: the 315 GB/s "cold stream" was
the non-evicting flush leaving the buffer IC-resident. With a flush that evicts,
the same 180.5 MB stream reads **173.6 GB/s** cold, and the buffer's own hot rate
is 274.2. `weight-path.md` 5's plateau (139.5-141.4) was measured with the same
read-only flush, so its "cold" is also warmer than labelled — by how much is a
separate question this run does not settle.

### 15.1 The matrix with the valid flush, 128 experts (L68, 180.49 MB)

| cell | hot GB/s | hot ms | cold ms | cold GB/s | c/h | row-GB/s | flush | diffbits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L68_T128_R1` | 49.9 | 3.615 | 1.987 | **90.8** | 0.55 | 90.8 | 278 | 0 |
| `L68_T128_R2` | 41.3 | 4.367 | 3.883 | 46.5 | 0.89 | 93.0 | 279 | 0 |
| `L68_T128_R4` | 18.7 | 9.661 | 7.713 | **23.4** | 0.80 | **93.6** | 271 | 0 |
| `L68_T256_R1` | 81.0 | 2.227 | 2.010 | **89.8** | 0.90 | 89.8 | 285 | 0 |
| `L68_T256_R2` | 36.6 | 4.925 | 3.872 | 46.6 | 0.79 | 93.2 | 275 | 0 |
| `L68_T256_R4` | 18.7 | 9.655 | 7.648 | **23.6** | 0.79 | **94.4** | 273 | 0 |

**[M]** and the 8-expert arm with the same flush: R1 65.3 (c/h 1.05), R4 22.4
(c/h 0.95), both passing every validity flag (`evict-fill.log`).

Three things follow.

1. **The bank R4 rate is 23.4-23.6 GB/s** (T128 and T256 agree to 0.9%), not the
   249.9 the probe claimed and not the 136 the plan hoped for. `row-GB/s` is
   **flat at 93-94** across R1/R2/R4: sharing four queries over one weight read
   gives exactly 4x the queries at 1/4 the per-query rate. There is no
   amortization win to collect.
2. **The shipped kernel is 2.1x faster at R1** (ref cold 190.2 vs 90.8). The
   difference is the x path: the shipped kernel stages x in shared memory, this
   one reads it from global with nine divergent 1 KB strides per row (11.3).
3. **The gate fails on rate**: 23.6 < 200 GB/s. Not a validity failure -- the
   flush is now verified to evict and the cold rates reproduce across thread
   shapes and runs (23.4/23.6 here, 24.2/24.8 in the sum-flush run).

The `COLD<HOT` flag still appears on 4 of 6 cells, and it is now attributable:
the *hot* column is unstable for this kernel in a way the cold column is not.
The same kernel at the same work measures hot 49.9 (T128) and 81.0 (T256) while
its cold reads 90.8 and 89.8. So the kernel-hot statistic is retired as a
validity check; the eviction proof is the pure-stream control (0.63 here),
which is what 10 specified and 15 now delivers.

### 15.2 The padded bank, final word at 128 experts

The sum-flush run measured both layouts on the real bank: `L68` 83.3 vs `L80`
82.5 at R1 (+1.0% for L80) and 24.2 vs 24.8 at R4. The 1.85x the 80 B geometry
promised in the probe does not exist on real weights, and the difference is
inside the session's own drift (stream control moved 9% between runs). **The
padded bank is not the win**; no `build_bank` change is justified by this.

---

## 16. Next measurement method (revised)

1. **Coalesce x, then re-run.** This is now the only open term. Stage x in shared
   per workgroup as the shipped kernel does (`shared vec4 xs[576]`, one row per
   query: 9 KB at R1, 18 KB at R2, 36 KB at R4; if
   `maxComputeSharedMemorySize` is 32 KB, use R=2 or two queries at a time).
   Expected: R1 rises from 90 to the shipped kernel's ~190, and the matrix
   finally measures the weight path instead of the x address pattern.
2. **Adopt `--flush fill` as the bench's default flush.** The read-only sweep
   inherited from `weight-path.md` 5 does not evict (15); every "cold" number
   in this project's FFN work that used it should be re-read as "flush-preceded".
   The acceptance test is mechanical: the pure-stream cold/hot must be <= 0.75.
3. **Then** the gate (L68 R4 >= 200) can be re-tested meaningfully, and the
   layout question re-opened only if R4's rate moves above ~140.
4. Do not re-run the probe's block-mode cells as evidence: their x was a 1 KB
   window (`(w + q) & 63`), i.e. the NOX control, which this run measures at
   172-177 GB/s on real bytes.

---

## 17. Honesty notes (final)

- The gate is **FAIL on rate** (23.6 vs 200 GB/s), measured with a flush verified
  to evict and with the exactness check passing (`diffbits 0` on every cell).
- The 90 GB/s R1 and 23.5 GB/s R4 numbers are [M] from `run-fill.log`; the 8-expert
  numbers (65.3 / 22.4) are [M] from `evict-fill.log`. The 249.9 probe number is
  inadmissible (11.5) and the 136 GB/s expectation is not reproduced: the real
  bank at R4 is 23.5.
- The `COLD<HOT` flags are the hot column's instability, not the cold number's.
  Evidence in 15.1. The eviction validity is carried by the stream control.
- `L80` was measured only with the sum flush at 128 experts; the fill-flush run
  used `--layouts 68` to fit the window. The L80-at-128-fill cell is the one
  missing data point, and it cannot change the gate (the layout delta was +/-1%
  at R1 where both were measured).
- The card was busy with a `serve-500k`/`prefill-chain` loop for most of the
  session; every run above started from a `Get-Process` check with no co-tenant,
  and each log's first lines are the device/heap print from that moment.

---

## 18. Psumbook (CodeGEMM per-block x-sum): measured and rejected

`rust-engine/shaders/gemv_psum.comp`, `ffn-r4-bench --psum`. The method folds x
into one sum per 256-value block and multiplies the precomputed per-block weight
sums:

```
y[row] = sum_b ( sum_j w[row][b][j] ) * ( sum_j x[b][j] )
```

The table is 9 floats per row (36 B) instead of 612 B of IQ2_XXS blocks, i.e.
**17.0x fewer bytes**, and the dispatch does 9 multiply-adds per row with no
per-element dequant and no dependent x chain. 128 experts = 294,912 rows =
10.62 MB of table, built from the real 68 B blocks in 2.2 s (CPU, setup only).

Kernel shape: one row per thread, 128 rows per workgroup, grid.y = expert; the 9
block sums of x are staged in shared memory once per workgroup (14 threads per
block, two barriers), so the per-row work is 9 table loads and 9 madds.

### 18.1 Gate, stated before the run

cold L68 R1 >= 140 GB/s; `cos >= 0.99999` vs the shipped GEMV; every row exact
(or a stated tolerance); cold/hot admissible.

### 18.2 Measured [M, `results/raw/ffn-r4/psum.log`, `psum-cpu-check.log`]

| quantity | value |
|---|---|
| psum cold | **58.2 GB/s** (0.182 ms per 128-expert dispatch) |
| psum hot | 54.8 GB/s (0.194 ms) |
| cold/hot | 0.94 (from the two times; the log's `0.00` is the flush-subtract column going to noise on a 0.18 ms kernel, now routed to the timestamp) |
| cos vs shipped, **sine x** | 0.99995, amplitude x256.0 |
| cos vs shipped, **random x** | **0.05535**, amplitude x16.4 |
| rows bit-exact | **0 / 294,912** |
| CPU replica, sine x (8 experts x 256 rows) | 0.99994 |
| CPU replica, random x | 0.09898 (analytic 1/sqrt(256) = 0.0625 [A]) |
| session controls | stream 87.5 GB/s cold (173.6 at 17:29); shipped GEMV 108.9 cold (190.2 then) |

**Gate: FAIL on all three.** 58.2 < 140, cos 0.055 << 0.99999, 0/294,912 exact.

### 18.3 Why it fails, and why the first measurement flattered it

`sum_j w_j x_j != (sum_j w_j)(sum_j x_j)` unless w or x is constant inside the
block. Psumbook is a **rank-1-per-block approximation of W**: it keeps one number
per 256 weights. For independent w and x the correlation is `1/sqrt(256) = 0.0625`
and the approximation's amplitude is `sqrt(256) = 16x` too large; both are what
the random-x column measures (0.055, x16.4).

The **sine x trap**: the bench's original x is `sin(i*0.00037)*0.5+1`, which
varies by less than 0.09 rad across a 256-value block, so it is very nearly
constant inside every block. Any within-block-constant method scores ~1 on it.
The arm now measures both distributions and the gate uses the random one. This
is a methodological warning for every approximation tested on this bench: a
smooth synthetic x can turn a rank-1 method into a 0.99995.

### 18.4 What it would have bought, and what it actually costs

If it were exact, 55.6 MB/token at 58.2 GB/s = **0.95 ms/token** for the expert
weights vs 8.7 ms at the shipped GEMV's 108.9 in the same session [A], and vs
7.51 ms in the token today. That is the -11 ms the task projected, and it is
withdrawn: the kernel computes a different function.

Even the speed has a caveat: 58.2 GB/s is **below** both the stream (87.5) and the
shipped GEMV (108.9) in the same run. The dispatch is only 10.62 MB, and each of
the 2,304 workgroups re-stages 9 KB of x (21 MB of x reads, twice the table), so
the "17x fewer bytes" method is launch- and staging-bound, not bandwidth-bound.
Per token the FFN term would fall only because the bytes fall, not because the
rate rises.

### 18.5 The scout's own phrasing is a different, already-measured mechanism

`docs/methodology-sweep-4.md` describes Psumbook as "removes the per-element
dequant and folds x into a per-block build" and sizes it as "**256x32 f16 =
16 KiB LDS per 32-lane block**". A 16 KiB per-block LDS table is a *codebook LUT
staged in shared memory*, not a rank-1 fold: it keeps the per-element dot and
removes only the dequant multiply. That mechanism already exists in this project
and has been measured cold:

| variant (180 MB, real bank) | cold GB/s | vs shipped |
|---|---:|---:|
| `gu-s28` shipped | 136.0-136.2 | - |
| `gu-lds28` (grid + sign in LDS) | 121.7-127.3 | **-5%** |
| `gu-ldsp28` (both tables in LDS) | 121.2-121.8 | **-9%** |

[M, `weight-path.md` 4.3b]. So the LDS-LUT reading of Psumbook is already closed
as a 5-9% loss, and it does not reach 140 either. Both readings are now shut: the
rank-1 fold fails correctness here, and the LDS codebook loses rate there. What
remains is the x *address* pattern, which both readings leave untouched.

### 18.6 The term it names

The binding term is **not** the weight bytes. At the real bank the shipped GEMV
already reads 108.9 GB/s (this session) and 190.2 GB/s (the fast 17:29 session) —
both at or above the 140 GB/s target. Psumbook attacks bytes with a rank-1
approximation and loses the answer; the x-collapse control (172.1 vs 21.9 GB/s at
R4) says the same thing from the other side: what costs is the x address pattern,
not the block bytes. **The next method is shared-x staging in `ffn_r4`, not a new
numerical representation.**

---

## 19. Next

1. `ffn_r4.comp` with x staged in shared per workgroup, as the shipped kernel
   does (R1 9 KB, R2 18 KB, R4 36 KB or two queries at a time). The shipped
   kernel's 190.2 GB/s in the fast session is the shape of the target.
2. Re-run the L68 matrix with `--flush fill` and the stream control; the open
   question is whether R4 keeps the rate once x is no longer the term.
3. Psumbook is recorded as a rejected *numerical* method. Do not re-run it; if a
   per-block sum is ever revisited it needs an exact decomposition (bucket sums
   per sign/magnitude would need per-row bucket assignment, so they do not
   precompute either).

---

## 20. The per-block residual correction: the bytes/row at which it fails

Psumbook (18) keeps one number per 256 weights. The obvious repair is K group
sums per block -- a table of `9*K*4` bytes per row -- and a kernel that multiplies
each group sum by the matching x-group sum. K=1 is Psumbook, K=256 is the block
itself at f32.

Built: `rust-engine/shaders/gemv_psumk.comp` (K as a compile-time define, one
thread per (block, group) for the x staging, `9*K` madds per row) and
`ffn-r4-bench --psumk --k-list 1,8,16`. The same family is computed exactly on
the CPU by `--rank-check`, which also measures the residual spectrum, so the
answer does not depend on a GPU session.

### 20.1 The curve [M, `results/raw/ffn-r4/rank-check.log`]

4096 rows of layer 7, high-frequency x, real 68 B blocks:

| K | bytes/row | vs the bank (612 B) | cos | amplitude | passes 0.99999 |
|---:|---:|---:|---:|---:|---|
| 1 | 36 | 0.06x | 0.08583 | 16.06 | no |
| 2 | 72 | 0.12x | 0.10995 | 11.91 | no |
| 4 | 144 | 0.24x | 0.16082 | 9.33 | no |
| 8 | 288 | 0.47x | 0.21010 | 6.26 | no |
| 16 | 576 | 0.94x | 0.31083 | 4.51 | no |
| 32 | 1152 | 1.88x | 0.40628 | 3.02 | no |
| 64 | 2304 | 3.76x | 0.51270 | 2.01 | no |
| 128 | 4608 | 7.53x | 0.70891 | 1.40 | no |
| **256** | **9216** | **15.06x** | **1.00000** | 1.00 | **yes** |

The correction never holds both. At the bank's own byte budget (612 B/row) the
family reaches **cos 0.31**; the first byte point that passes is K=256, which
*is* the block at f32 and costs **15.06x the bank's bytes**. There is no K in
between that is both >= 0.99999 and <= 612 B.

### 20.2 Why: the residual has no low-rank structure [M]

Top-8 eigenvalue share of the residual Gram for block 0 over 2304 rows:
**6.82%**, with each of the eight at ~0.9% of the trace (uniform would be
0.39% each, 3.1% for eight). The spectrum is nearly flat, so any d-dimensional
linear sketch of the block captures ~d/256 of the residual energy; reaching
0.99999 needs d ~ 250 of 256. A shared-basis SVD variant (coefficients per row,
basis shared across rows) is bounded by the same numbers and cannot rescue the
family -- at d=16 the best case is sqrt(0.068 + ...) ~ 0.3, which is the K=16
row above.

### 20.3 The GPU arm [M, `results/raw/ffn-r4/psumk.log`]

8 experts, `--flush fill`, x = the high-frequency vector, reference = the shipped
GEMV on the same x:

| K | bytes/row | cos (GPU) | cos (CPU) | cold GB/s | cold ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 36 | 0.05287 | 0.08583 | 37.5 | 0.018 |
| 8 | 288 | 0.20350 | 0.21010 | 47.2 | 0.112 |
| 16 | 576 | 0.30975 | 0.31083 | 51.2 | 0.207 |

The GPU cos reproduces the CPU curve to 1-3% at K=8 and K=16 (K=1 differs by 2
standard errors: 18,432 rows vs 4,096, and the weights are not iid).

**The rates in that run are not admissible.** The session was contended: the
pure-stream control read 66.2 GB/s cold but **10.4 GB/s hot** (c/h 6.38) and the
shipped kernel's hot rate was **7.1 GB/s** -- sustained dispatches were getting a
fraction of the device while the single flush-preceded dispatch did not. `mtp-
accept` x2 (3.1 GB each) were resident; this bench's process filter did not match
that name. The `--flush fill` protocol caught it (cold/hot inverted), so no rate
is claimed from the run.

What the run does say about rate, as a ratio within one state: K=16 runs at
**0.77x the stream rate** (51.2 vs 66.2). Normalised to the fast session's 173.6
GB/s stream that is **~134 GB/s [A]** -- below the 140 gate, and at cos 0.31.

### 20.4 The gate

| condition | result |
|---|---|
| cos >= 0.99999 on high-frequency x | **FAIL** at every K < 256 (0.31 at the bank's bytes) |
| 312/312 rows exact or stated tolerance | **FAIL**: 0 of 294,912 exact at K<=128 (18.2); 1.0 only at K=256 |
| cold L68 R1 >= 140 GB/s | **not evaluable** (contended session); the ratio implies ~134 [A] at K=16 |
| no cold < hot | **FAIL** in that session (stream c/h 6.38); protocol detects it |

### 20.5 The term, and the next

The term is not bytes and not rank: the output is a generic linear functional of
2304 weights, so any representation smaller than the block loses it. The only
two exact routes are to store the block (the bank, 612 B/row at 2.13 bits/weight)
or to adapt to x (the m=1 kernel that already exists). The correction family is
closed at **612 B/row with cos 0.31**, and closed at **9,216 B/row with cos 1.0**
-- 15x the bank.

Next, in order:
1. **x in shared in `ffn_r4`** (R1 9 KB, R2 18 KB, R4 36 KB or two queries at a
   time). This attacks the measured term (x-collapse 172.1 vs 21.9) and costs no
   bytes; the shipped kernel's 190.2 GB/s is the shape of the target.
2. The block-8 lazy exp2 LUT is an attention-path item, not this term; it should
   not be spent against the FFN bytes.
3. Do not re-run the residual family below K=256; the CPU curve (20.1) is the
   closed answer and does not need a GPU.

---

## 21. x staged in shared memory: bit-exact, 1.32x the shipped GEMV, hot column invalid

`rust-engine/shaders/ffn_r4s.comp`, `ffn-r4-bench --sx`. A read-path change only:
the same 17 words per 68 B block, the same `madd8`, the same `db`, the same
ascending-b reduction. The workgroup copies the x rows it needs (9 KB per query)
into shared memory with a coalesced `vec4` loop, then every block read is an LDS
read. Two details: the shared stride is 65 `vec4` per block, not 64 -- with 64
every block starts on the same LDS banks (64*4 = 256 words, 256 % 32 = 0) and the
nine block reads of a warp collide 9-way; and the 17 weight words are loaded once
before the query passes, so staging two queries at a time does not re-read the
block.

Raw: `results/raw/ffn-r4/sx.log` (one session, `--flush fill`, 128 experts,
180.49 MB).

### 21.1 Gate, stated before the run

cold L68 R1 >= 190 GB/s; cos >= 0.99999 on the high-frequency x; 312/312 rows
within tolerance; and a valid cold protocol (`cold < hot`).

### 21.2 Same-session controls [M]

| control | cold GB/s | hot GB/s | c/h |
|---|---:|---:|---:|
| clock warm, 2304 x 160 MiB flush, 1.5 s | 257 sustained | - | - |
| contiguous stream, 180.5 MB | 200.4 | 274.4 | 0.73 (evicts) |
| shipped `shape28` (first timing) | 196.4 | 185.4 | 0.94 |
| shipped `shape28` (re-timed in the arm) | 201.4 | 180.0 | 0.89 |

The session is ~1.45x the 17:29 session (its shipped GEMV reads 201.4 here vs
190.2 then; the stream 200.4 vs 173.6). Both controls are valid: cold is slower
than hot, the flush evicts.

### 21.3 The arms [M]

| T | R | XQ | shared | cold GB/s | hot GB/s | c/h | cos(rand) | diffbits | vs shipped |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 1 | 9.6 KB | **266.1** | 72.5 | 0.27 | 1.00000 | 294912/294912 | **1.32x** |
| 256 | 1 | 1 | 10.1 KB | **266.3** | 80.5 | 0.30 | 1.00000 | 294912/294912 | **1.32x** |
| 128 | 2 | 2 | 19.3 KB | 61.0 | 37.0 | 0.61 | 1.00000 | 294912/294912 | 0.30x |
| 256 | 2 | 2 | 20.3 KB | 62.5 | 35.9 | 0.57 | 1.00000 | 294912/294912 | 0.31x |
| 128 | 4 | 2 | 20.3 KB | 31.4 | 22.3 | 0.71 | 1.00000 | 294912/294912 | 0.16x |
| 256 | 4 | 2 | 22.3 KB | 33.4 | 22.2 | 0.66 | 1.00000 | 294912/294912 | 0.17x |

**Correctness is exact and better than the tolerance:** cos 1.00000 and
**294,912 of 294,912 rows bit-identical** to the shipped GEMV, on the
high-frequency x, at every shape. The shared staging is a read-path change, as
intended, and the sine/random dual-x check was run.

**R1 is 1.32x the shipped kernel in the same session**, and the two workgroup
shapes agree to 0.1% (266.1 vs 266.3). R2 and R4 improve over the global-x arm
(46.5 -> 61.0 and 23.4 -> 31.4 at the 17:29 shapes, i.e. +31% and +34%) but stay
far below R1: the staging removes the x address term, which was the *whole* term
at R1 (2.9x) and only about a third of it at R4.

### 21.4 The validity conjunct fails

`cold < hot` does not hold: 266.3 vs 80.5 GB/s, a 3.3x inversion, at both
shapes. The cold rate is corroborated three ways -- T128 and T256 agree to 0.1%,
it is 1.32x the shipped kernel measured minutes earlier in the same session, and
the session's sustained flush rate is 257 GB/s -- but the bench's own rule says a
cold number that beats its own hot number is not admissible, and that rule is why
the probe's 249.9 was rejected. **No rate is admitted and no engine integration
was done.**

The pattern is now three for three on this box: every kernel whose cold dispatch
beats its back-to-back dispatch by more than ~1.5x (ffn_r4 pre-barrier 189 vs 79,
psum stream 66 vs 10, sx 266 vs 72) has been measured in a session or a state
where sustained dispatches collapse. The shipped kernel, which has no such gap
(201 vs 180), is the control that shows the protocol itself is sound. The term to
fix is therefore the **hot measurement**, not the kernel: timestamp each dispatch
inside one sustained submit and report the per-dispatch series, instead of
averaging eight.

### 21.5 What it would be worth [A]

If the 266 GB/s cold rate holds under a valid hot reference, the FFN expert term
is 0.945 GB/token / 266 GB/s = **3.55 ms** vs 7.51 ms today, i.e. **-3.96 ms per
token**, and 1.32x on the whole weight path (2.811 GB/token) would be
30.9 -> 23.4 ms. The 21.7 tok/s projection needs 11 ms; this is 4 of them. None
of it is claimed until the hot column is fixed.

Session normalisation, for comparison with the earlier tables: this session's
shipped GEMV reads 201.4 GB/s against `weight-path.md` 5.1's 136.0, a factor of
1.48; the sx R1 at 266.1 is therefore **~180 GB/s in plateau units [A]**, above
the 140 target and just below the 190 gate.

---

## 22. The wall, measured directly: bytes-bound at ~139 GB/s

One job (lock `wall`), 128 experts, 180.49 MB, `--flush fill`. Raw:
`results/raw/ffn-r4/wall.log` (1000-dispatch series), `wall2.log`, `wall3.log`,
`wall4.log` (the full three-table run, repeated three times).

### 22.1 Sustained vs cold: the average-of-eight was the artifact

One submit, 1000 dispatches, a barrier between each, a timestamp after each:

| window | ms per dispatch | GB/s |
|---|---|---|
| dispatch 1 (first run, no warm-up) | 4.221 | 43 |
| dispatch 2 | 2.473 | 73 |
| dispatches 3-10 | 1.372 -> 1.323 | 132 -> 136 |
| **median (1000)** | **1.305** | **138.3** |
| last 10 | 1.301-1.307 | 138-139 |
| p10 / p90 | 1.301 / 1.307 | 138.7 / 138.1 |

Repeat runs: median 1.304 ms = 138.5, 1.296 ms = 139.3, 1.296 ms = 139.3.
**The true sustained R1 rate is 138.3-139.3 GB/s** [M].

The 80.5 GB/s "hot" of 21.3 was the *first two dispatches* of an eight-dispatch
window: 4.2 + 2.5 + 6 x 1.3 = 14.5 ms / 8 = 1.8 ms, i.e. ~100 GB/s, and a
shorter window is worse. **Every hot number in this document's earlier sections
used that window and is biased low**; the cold (flush-subtract) numbers are
biased in both directions (77.3, 111.0, 115.1, 122.2 for the same kernel in four
consecutive runs) and are not admissible either. The per-dispatch series is the
only stable instrument on this box.

### 22.2 Dequant isolation: 0.99x, the format costs nothing

Same grid, same 68 B block per thread, same up-front 17-word load, 1000
dispatches each:

| arm | what it does | median GB/s |
|---|---|---:|
| MODE 0 | full GEMV: x staged, 8 groups x 4 l x madd8, table, sign, scale | **141.1** |
| MODE 1 | raw words only: no x, no unpack, no table, sum 17 u32 | **139.3** |
| MODE 2 | x + 16 madds, no decode | **140.2** |

**MODE1/MODE0 = 0.99x, MODE2/MODE0 = 0.99x** [M, `wall4.log`]. Deleting the
entire decode, the table lookup, the sign xor and the x path changes the rate by
1%. The wall is not instruction-bound.

### 22.3 Occupancy: flat within 14%, best at T=128

| T | rows/WG | WGs | sustained GB/s | cold (ts) |
|---:|---:|---:|---:|---:|
| 64 | 7 | 42,240 | 129.2 | 89.4 |
| **128** | 14 | 21,120 | **139.0** | 89.2 |
| 256 | 28 | 10,624 | 135.1 | 86.5 |
| 512 | 56 | 5,376 | 121.9 | 79.2 |

Best sustained 139.0 < 190, so the 190 gate is **not met** -- but nothing in this
session reaches 190: the shipped `shape28` sustained series is **137.0 GB/s**
(p10 137.3, p90 136.5) and the decode-free kernel 139.3. The three kernels sit
inside 137-141 GB/s, i.e. at the memory ceiling of this session.

### 22.4 Verdict: bytes-bound

| hypothesis | test | result |
|---|---|---|
| instruction-bound | MODE1/MODE0 | **0.99x, rejected** |
| occupancy-bound | T = 64..512 | 121.9-139.0, 14% spread, rejected |
| bytes-bound | 3 independent kernels, 1.02x apart, at the session's stream/flush rate | **accepted** |

**The wall is bytes.** The GEMV, the shipped kernel and a kernel that does no
arithmetic at all all read 180.49 MB in 1.28-1.32 ms on this box today.

### 22.5 Correction to 21.3

The `sx` row in 21.3 reported 266.1 GB/s cold and 1.32x the shipped kernel. Both
were instrument artifacts: the flush-subtract cold on a 1.3 ms kernel with a
flush whose own rate swings 82-134 GB/s between submits. Measured with the
series, the same kernel is **139.3 GB/s sustained** against the shipped kernel's
**137.0** in the same submit -- **1.02x, not 1.32x** [M, `wall4.log`]. The
bit-exactness result of 21.3 stands (294,912/294,912, cos 1.00000); the rate
claim is withdrawn.

What that means for the engine: at 139 GB/s the FFN expert term is 0.945 GB/token
/ 139 = **6.80 ms** vs 7.51 today, i.e. **-0.71 ms/token** [A], not -3.96. The
whole weight path, 2.811 GB/token, is 20.2 ms at 139 -- the plan's 20.1 ms at
140.6 reproduced exactly. The 21.7 tok/s projection needs 11 ms; the weight path
at this rate offers 0.7 of them.

---

## 23. The pattern test: contiguous, bank-scattered and routing-ordered are the same 141.7 GB/s

One job (lock `wall`). Raw: `results/raw/ffn-r4/pattern2.log` (valid),
`pattern.log` (first attempt, rejected -- see 23.2).

The same 180.49 MB of expert blocks, three address orders, one thread per 68 B
block, 17 scalar `u32`, no decode, 1000 dispatches per case with a timestamp
after each:

| case | addresses | median ms | GB/s | p10-p90 | integrity sum |
|---|---|---:|---:|---:|---:|
| contiguous | dense 180.49 MB, linear | 1.276 | **141.5** | 141.6-141.3 | 5.698405e6 |
| bank sorted | 3.92 GB bank, 128 slots, expert order | 1.275 | **141.6** | 141.7-141.4 | 5.698405e6 |
| bank routed | same bank, token top-8 route order | 1.274 | **141.7** | 141.8-141.5 | 5.698405e6 |

The bank is 128 slots of 30.6 MB (3.92 GB), each expert's 1.41 MB placed at a
permuted slot, 20,736 blocks per expert. The routing order is 16 tokens x 8
experts drawn from the bank permutation -- a synthetic route, not a captured
trace [A]; the plan file is a pin list, not per-token order. The integrity sum is
the sum of the per-workgroup reductions, and it is **identical to seven digits in
all three cases**, which proves the same 180.49 MB was read every time.

**Ratios: sorted/contig 1.00x, routed/contig 1.00x, routed/sorted 1.00x.**

### 23.1 Verdict: the session's memory subsystem, not the pattern

Task gate: if (b) or (c) >= 250 GB/s while (a) is 139, the wall is gather
locality. (b) and (c) are 141.6 and 141.7, not 250. **The gather is not the
term.** A 3.92 GB-scattered read, a linear read and a routing-ordered read are
the same rate to 0.1%, and that rate -- 141.7 GB/s -- is what this session
delivers to every kernel measured: the GEMV series 139.3, the shipped kernel
137.0, the decode-free kernel 139.3, this pure-read probe 141.7. The controls
agree: the flush sustains 137 GB/s, the contiguous stream reads 130 hot.

So the box's real ceiling for this session is **141.7 GB/s = 44% of the 320 GB/s
peak**, and the KV path's 255 GB/s is not a property of a better pattern that the
weights could borrow -- it was measured on a different path in a different
session. Reproducing it here would need the series instrument on the attention
kernel in the same session, which has not been run.

### 23.2 The rejected first attempt, and why it matters

The first run used a 5.14 GB bank and reported **1.27 TB/s** for both bank cases
[`pattern.log`]. That is 4x the card's peak: impossible. The cause is
`vk::DescriptorBufferInfo.range = WHOLE_SIZE` on a buffer larger than
`maxStorageBufferRange` (4 GB on this device), which left the binding unusable
and the reads returning nothing -- the kernel became launch-bound at 0.142 ms.
The fix was a 3.92 GB bank plus a **byte-sum integrity check** per case; the
identical sums above are what makes the second run admissible. Any future
pattern probe on this box must bind under 4 GB or pass an explicit range, and
must print a sum.

### 23.3 What it does to the arithmetic

| term | at 141.7 GB/s | at the hoped-for 250 |
|---|---:|---:|
| experts 0.945 GB/token | 6.67 ms | 3.78 ms |
| whole weight path 2.811 GB | **19.8 ms** | 11.2 ms |

So the m=1 saving from a 250 GB/s pattern would have been **-8.6 ms**, and it is
**withdrawn**: the weight path is 19.8 ms at this session's ceiling, and the FFN
term 6.67 ms against 7.51 in the token, i.e. **-0.84 ms** [A]. The bytes are the
term (2.811 GB), not their order.

---

## 25. The load-shape ladder: the box does 317 GB/s, the GEMV's lane stride is the wall

One job (lock `wall`, 13:19 and 13:22). Raw: `results/raw/ffn-r4/ladder.log`,
`ladder180.log`, `gstage.log`.

### 25.1 The ladder [M]

1 GiB contiguous buffer, 256 threads/WG, 4096 WGs, grid-stride loop, 1000
dispatches (300 for the narrow rungs), per-dispatch timestamps:

| width/lane | median ms | GB/s | p10-p90 |
|---|---:|---:|---:|
| 4 B | 3.593 | **298.8** | 299.3-298.2 |
| 8 B | 3.393 | **316.5** | 316.8-316.0 |
| 16 B | 3.389 | **316.9** | 317.1-316.5 |
| 16 B x 2 in flight | 3.389 | 316.9 | 317.0-316.4 |

The same ladder on the **180 MB** buffer: 310.8 / 314.3 / 315.4 / 315.4 GB/s.
Session controls: flush 263-265 GB/s sustained, contiguous stream 181 cold / 277
hot.

So the box reads **315-317 GB/s = 98-99% of the 320 GB/s peak**, at every load
width, on 180 MB and on 1 GiB.

### 25.2 The wall is the lane stride, not the width and not the DRAM

| kernel on the same 180.49 MB | GB/s | lane pattern |
|---|---:|---|
| contiguous 16 B/lane (ladder) | **315.4** | 32 lanes x 16 B = 512 B contiguous |
| contiguous 4 B/lane (ladder) | 310.8 | 32 lanes x 4 B = 128 B contiguous |
| shipped GEMV `shape28`, 2 blocks/thread | **195.9** cold / 185.8 hot | 32 lanes x 136 B, 4.3 KB span |
| `ffn_r4`/`bank_gather`, 68 B per thread | **141.5** | 32 lanes x 68 B = 2176 B, 17 sectors per load |
| `ffn_r4s` (x in shared) | 139.3 | same weight read |
| `iq2xxs_gemv_dyn_smem` (coalesced stage) | **118.4** | uvec4 stage, scalar LDS dequant |

A warp issuing 4 B loads at a 68 B lane stride touches 17 sectors to deliver
128 B; at a 4 B lane stride it touches one. That single ratio -- 17:1 vs 1:1 --
is the whole 141 vs 315 gap, and it is also why the width ladder is flat: what
matters is that **consecutive lanes read consecutive addresses**, not the width
of each load.

This supersedes 22.4 and 23.1: **141.7 was a thread-mapping ceiling, not the
session's or the card's.** The earlier "cold<hot inversions" and the 266 GB/s of
21.3 were all measured with the same 68 B-per-thread mapping.

### 25.3 Thermal is excluded

The cool-down was tested before the ladder: after 10 min of complete GPU idle
(the card free from 01:46, 179.2 MB read at 02:10) the identical kernel read
**140.7 GB/s**, unchanged from the pre-idle 141.5 [M, `coolA.log`]; the 64 MB
point in the same run read 721.6 GB/s (IC-resident). Fourteen hours later, in a
busy session, the ladder kernel reads 315-317. The 141 was never thermal or
power: it is the kernel, and it is reproducible at any hour.

### 25.4 The staged GEMV does not pay as written

`iq2xxs_gemv_dyn_smem` (56 rows/WG) stages the block slab with coalesced `uvec4`
but then dequantises from LDS with 17 scalar loads per thread: **118.4 GB/s**
[M, `gstage.log`], slower than the direct 68 B read (141.5) and far below the
shipped kernel (195.9). The stage fixes the global side and moves the cost to the
LDS/ALU side. A coalesced stage only pays if the dequant also consumes `uvec4`
from LDS (or if four lanes share a block through shuffles), which is not what
that kernel does.

### 25.5 What it is worth, and the gate for the fix

| weight path | rate | 2.811 GB | FFN 0.945 GB |
|---|---:|---:|---:|
| today (68 B/thread) | 141 | 19.8 ms | 6.67 ms |
| shipped GEMV shape | 186-196 | 14.4-15.1 | 4.8-5.1 |
| ladder ceiling | 315 | **8.9 ms** | **3.0 ms** |
| first target | 250 | 11.2 ms | 3.78 ms |

At 250 the m=1 saving is **-8.6 ms/token** (19.8 -> 11.2 ms); at the full 315 it
is **-10.9 ms**. [A]

**Gate for the fix:** a GEMV whose weight read is lane-contiguous -- four lanes
per 68 B block, or a `uvec4`-lane slab stage whose dequant also reads `uvec4`
from LDS -- must reach **>= 250 GB/s sustained on the real 180.49 MB bank** with
`diffbits 0` against the shipped kernel. The shipped kernel already gets 195.9
with two blocks per thread, so the first rung is to keep that mapping and make
the *block* the lane-contiguous unit (32 lanes covering 8 blocks instead of 32
scattered blocks).

---

## 26. The lane-contiguous GEMV: bit-exact, and slower. The GEMV is not read-bound.

One job (lock `lane`, 13:36). Raw: `results/raw/ffn-r4/lane.log`.

### 26.1 What was built

`ffn_lane.comp`: the workgroup stages its slab of `ROWS_PER_WG` rows x 9 blocks
(14 rows = 8568 B at WG=128) into shared memory with a **lane-contiguous copy**
(thread t copies word t, t+WG, ... so consecutive lanes read consecutive 4 B
words -- the ladder's 4 B/lane rung, 298-311 GB/s), then each thread dequantises
its own block from LDS with the shipped 17-word / `madd8` / ascending-b
arithmetic. x is staged exactly as `ffn_r4s` does. Nothing about the arithmetic
changed: `diffbits 0` on all 294,912 rows at every shape.

### 26.2 Measured [M, `lane.log`]

| shape | median ms | GB/s | p10-p90 | diffbits |
|---|---:|---:|---:|---:|
| T128 R1 XQ1 (18.0 KB shared) | 2.456 | **73.5** | 75.0-71.3 | 0 |
| T256 R1 XQ1 (27.5 KB) | 1.892 | **95.4** | 95.8-94.6 | 0 |
| T128 R4 XQ2 | 7.415 | 24.3 | 24.4-24.3 | 0 |
| T256 R4 XQ2 | 5.637 | 32.0 | 32.3-31.9 | 0 |

Same-session controls: shipped `shape28` **133.8 hot / 101.0 cold** (this session
is ~1.4x slower than the 13:19 one, where it read 185.8/195.9); flush 130 GB/s;
stream 85/129.

### 26.3 The gate is not met, and the reason is the term

The gate was >= 250 GB/s sustained with `diffbits 0`. The kernel is **95.4** --
below the direct 68 B-stride kernel (139.3 in the faster 13:19 session, ~132
normalised) and below the shipped kernel's 133.8 in this same session. The
coalesced stage costs a barrier, an LDS write per word and 17 LDS reads per
block, and buys nothing, which says the weight read was never this kernel's
binding term.

That is consistent with the whole picture:

| what reads the 180.49 MB | GB/s | per-byte work |
|---|---:|---|
| ladder, 16 B/lane, no decode | 315.4 | 1 xor |
| shipped GEMV, 2 blocks/thread | 133.8-195.9 | full IQ2_XXS decode, 2 rows/thread |
| `ffn_r4`/`ffn_r4s`, 68 B/thread | 139.3 | full decode, 1 row/thread |
| `ffn_lane`, coalesced stage | 95.4 | full decode + stage |
| `iq2xxs_gemv_dyn_smem` | 118.4 | full decode + uvec4 stage |

The memory system does 315; every kernel that decodes IQ2_XXS lands at 95-196.
**The GEMV's floor is the decode instruction count** (~2000 VALU per 256 values,
`weight-path.md` 4.1), not the address pattern. The ladder's 2.2x is available
only to kernels that do one operation per load.

### 26.4 What that leaves

1. **A cheaper decode is the only lever left in this kernel**, and the project has
   already measured the candidates cold: f32 LUT -22%, f16 LUT -21%, parity sign
   -26%, LDS tables -5..-9% (`weight-path.md` 4.2, 4.3b). None of them add
   instructions-free work; all of them lose.
2. **The attention q4 check (task 3) was not run**: its gate was conditional on
   >= 250 here, which did not happen. The 58 GB/s scores/vsum figure is a
   dispatch-size number, not the same class as this.
3. **The m=1 arithmetic is unchanged**: 0.945 GB/token at 139-141 = 6.67-6.80 ms,
   weight path 2.811 GB = 19.8 ms. The 315 projection (8.9 ms, -10.9 ms/token) is
   not reachable by the IQ2_XXS GEMV at this instruction count.

---

## 27. The integer-dot arm: hardware yes, toolchain no

One job (lock `dot`, 13:47). Raw: `results/raw/ffn-r4/dotinfo.log`,
`dot_test.comp` + the glslc error.

The idea was to replace the hand-written IQ2_XXS decode with the native integer
dot (`v_dot8_i32_i4` / `v_dot4_i32_i8`): 8-32 products per instruction instead of
~8 VALU per product. The gate was >= 250 GB/s sustained at 2.0-2.1 bpw,
cos >= 0.99999, 312 rows.

### 27.1 Every layer was tested, and the break is the compiler

| layer | state | evidence |
|---|---|---|
| gfx1031 hardware | **supports it** | `shaderIntegerDotProduct: true`, `shaderInt8: true`, `shaderInt16: true` [M, `dotinfo.log`] |
| Vulkan driver | **advertises it** | `VK_KHR_shader_integer_dot_product` in the device extension list [M] |
| GLSL compiler (glslc 2026.1 / glslang 16.1.0) | **does not support it** | `#extension GL_EXT_shader_integer_dot_product : require` -> `error: '#extension' : extension not supported`, and `dotPacked4x8BitEXT : no matching overloaded function` [M, `dot_test.comp`] |
| SPIR-V 4-bit input | **no spelling** | `SPV_KHR_integer_dot_product` defines `DotProductInput4x8BitPackedKHR` (four 8-bit **in** a 32-bit word) and 8x8-bit; there is no 8x4-bit input, so `v_dot8_i32_i4` cannot be expressed even by a compiler that has the extension [L] |
| device creation (`gpu.rs`) | **feature not enabled** | `DeviceCreateInfo::default()` sets no `enabled_features`; `shaderIntegerDotProduct` is a Vulkan 1.3 feature and defaults to false, so a hand-written `OpSDot` module would fail pipeline creation [M, code] |

So the arm could not be built or measured: the instruction is unreachable from
this stack, and the two independent blockers (glslc, and the device feature) are
both outside the files this session may touch (`gpu.rs` is shared).

### 27.2 The int8 fallback is arithmetically dead anyway

`v_dot4_i32_i8` needs 8-bit weights. With a per-32 f16 scale that is
**8.5 bpw = 4.0x** the bank's 2.125 bpw (612 B/row -> 2,448 B/row). At the
ladder's best rate (315 GB/s) the 2.811 GB weight path would read 4x the bytes:
180.49 MB-equivalent = 4 x 180.49 MB / 315 GB/s = **2.29 ms**, against 1.30 ms
today [A]. To break even the int8 path would need **564 GB/s**, above the card's
320 GB/s peak. The fallback cannot win at this precision, with or without the
instruction.

### 27.3 What the 4-bit dot would have been worth, if it were reachable

At 2.125 bpw the bytes are unchanged, so the only gain is the decode: ~8 VALU
per product today (`weight-path.md` 4.1) down to ~1. If that lifted the GEMV
from 141 to the ladder's 315, the weight path 2.811 GB would be **8.9 ms vs
19.8** and the m=1 token **-10.9 ms** [P]. The measurement that would confirm it
cannot be made on this toolchain.

### 27.4 The two routes that can

1. **A standalone Vulkan harness** that enables `shaderIntegerDotProduct` and
   loads hand-assembled SPIR-V (`spirv-as` is on the box) with `OpSDot` +
   `DotProductInput4x8BitPackedKHR` for the *int8* case only. That gives
   `v_dot4_i32_i8` at 8.5 bpw -- dead by 27.2 unless a 4-bit packing is added on
   top (two 4-bit values per byte, unpacked with shifts, still 2 dot ops per 8
   values).
2. **OpenCL** (`amdocl64.dll` 10.0.3652.0 is staged, ICD not registered,
   `docs/runtimes.md` G2a): `v_dot8_i32_i4` is native there and `mad24`/`dot`
   builtins exist. That is the only route to the 4-bit dot on this box, and it is
   the same route the runtime survey already ranked second.

**Gate: not evaluable** -- no kernel could be built. No rate is claimed.

---

## 28. Thread-major 8-lane repack: 176.2 GB/s, bit-exact, killed by its own gate

One job (lock `tr8`, 13:52). Raw: `results/raw/ffn-r4/tr8.log`.

### 28.1 The layout

Every block becomes an 8-lane group of five 16 B slabs, stored slab-major:

```
address(group, slab, lane) = ((group*5 + slab)*8 + lane) * 16 B
```

so the eight lanes of a group read 128 B contiguous per slab, and a warp reads
four such groups (4 x 128 B, each 128 B aligned). Five `uvec4` per lane cover the
17 words; slab 4 carries word 16 and three quarters of padding, i.e. **80 B stored
per 68 B block** (+17.6%). Built from the real bank on the host in 0.05 s;
2,654,208 blocks -> 331,776 groups, 212.34 MB.

Kernel `ffn_tr8.comp` is `ffn_r4s` with only the weight load changed: five
`uvec4` from the transposed addresses instead of 17 scalar loads from a 68 B
stride. Same 17 words, same `madd8`, same `db`, same ascending-b reduction.

### 28.2 Measured [M]

| quantity | value |
|---|---|
| rate, useful (180.49 MB) | **176.2 GB/s** |
| rate, requested (212.34 MB) | 207.3 GB/s |
| per-dispatch median | 1.024 ms (p10 210.4 GB/s, p90 174.3) |
| **diffbits** | **0 / 294,912** |
| same-session shipped `shape28` | 185.0 hot / 195.5 cold |
| same-session controls | flush 269, stream 192 cold / 276 hot |

The per-dispatch spread is wide (p10 210, p90 174), which is the clock wandering
across 300 dispatches; the median is the number to use.

### 28.3 Gate: FAIL, and below the kill threshold

- **>= 250 GB/s: FAIL** (176.2).
- **< 180: kill** -- 176.2 is below it.
- It is also **5% below the shipped kernel in the same session** (185.0 hot), and
  that is before the shipped shape's own 2-blocks-per-thread amortisation.

So the repack is real but not enough, and it costs 17.6% more bytes to get it.
The read did improve exactly as predicted -- 139 -> 207 GB/s requested, i.e. the
sector amplification is gone -- but the kernel's floor is the decode, and that did
not move. 176 < 180 < 250: **killed**, no engine arm, no token delta.

### 28.4 What the three layout arms together prove

| arm | useful GB/s | bytes/block | note |
|---|---:|---:|---|
| 68 B direct (`ffn_r4s`) | 139.3 | 68 | 17 sectors per warp load |
| LDS stage (`ffn_lane`) | 95.4 | 68 | coalesced stage, scalar LDS dequant |
| **tr8 repack** | **176.2** | 80 | coalesced direct read, same decode |
| shipped `shape28` | 185.0-195.9 | 68 | 2 blocks/thread, same decode |

All four decode IQ2_XXS and land in 95-196; the ladder with no decode does 315.
The layout is worth 1.27x at most and does not reach the decode-free rate. The
remaining term is the decode instruction count, and the cheaper-decode candidates
are already measured cold and lose (`weight-path.md` 4.2, 4.3b).

---

## 29. The format A/B: every wider format is slower per row. The IQ2 floor stands.

One job (lock `fmt`, 13:59). Raw: `results/raw/ffn-r4/fmt.log`.

The model already carries Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS and IQ2_XXS tensors of the
same shape (2304 x 3072), so the format question needed no quantization -- only
the per-format GEMV kernels on the same bytes. Four kernels from the tree
(`q8_0_gemv_warps`, `q4k_gemv_fast`, `q5k_gemv_fast`, `q6_k_gemv_fast`; all 3
bindings, push `{n_rows, n_blocks, ...}`), a shared 128 MB device buffer, 300
dispatches each, per-dispatch timestamps.

### 29.1 Measured [M]

| format | bpw | B/row (3072 values) | GB/s | ns/row | vs IQ2_XXS |
|---|---:|---:|---:|---:|---:|
| IQ2_XXS (reference) | 2.125 | 816 | 139.3 | **5.86** | 1.00x |
| q8_0 | 9.00 | 3456 | 247.9 | 13.94 | **2.38x slower** |
| q4_k | 4.50 | 1728 | 102.3 | 16.89 | **2.88x slower** |
| q5_k | 5.50 | 2112 | 199.5 | 10.59 | **1.81x slower** |
| q6_k | 6.56 | 2520 | 229.4 | 10.99 | **1.88x slower** |

`ns/row = bytes/rate`, so it is the quantity the token pays. The high-bpw formats
do read faster in GB/s (q8_0 247.9 vs 139.3) but never by the 4.2x that 9.0/2.125
bpw demands; the best of them, q5_k, needs 216 GB/s at 5.5 bpw just to tie IQ2 and
reaches 199.5.

**Rate per bpw** (GB/s / bpw; higher is better): IQ2_XXS **65.5**, q5_k 36.3,
q6_k 35.0, q8_0 27.5, q4_k 22.7. IQ2_XXS wins on both axes at once.

Caveats: the buffers are synthetic (a rate probe, not a correctness check), and
the block strides are the GGUF's (the engine's repack pads some formats by a few
%); q4_k's 102.3 is low even against q5_k, which is the same super-block family
with a different scale code. None of that changes the direction: even at q8_0's
247.9, q4_k would be 7.0 ns/row, still 19% slower than IQ2.

### 29.2 The mix, at 128K and 500K

The task asked which mix minimises `bytes / measured_rate`. Because IQ2_XXS has
both the smallest bytes/row and the best rate/bpw, **every substitution raises
that ratio**:

| term | bytes today | ms today (139.3) | at q5_k's rate (199.5, 5.5 bpw) |
|---|---:|---:|---:|
| experts 0.945 GB | 0.945 | 6.78 | 0.945 x 5.5/2.125 = 2.45 GB -> 12.3 ms |
| attention+dense+head 1.866 GB | 1.866 | 13.40 | 4.83 GB -> 24.2 ms |
| **weight path 2.811 GB** | **2.811** | **20.2** | **7.28 GB -> 36.5 ms** |

[A] at 139.3 GB/s for today and at each format's measured rate; the attention and
head bytes are taken at the same 7.26/4.25 bpw as today's ledger. The mix is
1.8-2.9x slower whichever term is substituted, and the KV (4.66 GB at 500K) is
unaffected by the weight format, so 128K and 500K give the same verdict: the
weight format cannot buy time here.

**Gate (>= 10% faster at equal-or-better quality): FAIL.** The best alternative
is 81% slower; there is no mix to build.

### 29.3 Verdict

**Close the format track.** IQ2_XXS at 2.125 bpw is simultaneously the smallest
and (per byte-second) the fastest format on this box; its 139.3 GB/s is a decode
floor, not a layout one (25-28), and widening the format pays 2-4x more bytes for
1.4-1.8x more rate. What remains is bytes or a cheaper decode, and neither is a
format question.

---

## 30. OpenCL spike: loads, no dot extension -- the port is not worth it

One host-side spike (no kernel built, no GPU job of our own: the card was held by
another agent's 500K prefill throughout). Raw evidence in `docs/runtimes.md`
"G2a result".

### 30.1 What was measured [M]

| property | value |
|---|---|
| load path | `amdocl64.dll` by full path, **no ICD registration needed** |
| device | **gfx1031**, OpenCL 2.0 AMD-APP 3652.0, OpenCL C 2.0 |
| memory | 10.0 GB global, 8,690 MB max allocation |
| **`cl_khr_integer_dot_product`** | **absent** (whole extension list scanned) |

### 30.2 Why that ends the route

The only reason to port was the packed integer dot: 8-32 products per
instruction instead of ~8 VALU per product. On this stack it is unreachable at
every layer:

| layer | state |
|---|---|
| gfx1031 hardware | has `v_dot8_i32_i4` / `v_dot4_i32_i8` |
| Vulkan/SPIR-V | no 4-bit dot input format; glslc has no `GL_EXT_shader_integer_dot_product`; `shaderIntegerDotProduct` not enabled in `gpu.rs` (27) |
| OpenCL 2.0 here | **no `cl_khr_integer_dot_product`** (this section) |
| HIP | untested; would cost a 45-min install |

Without the dot, an OpenCL 4-bit GEMV is the same shape of work as the Vulkan
one: per 8 values, `shift + and` per nibble, `cvt` to float, `fma`, plus the
per-32 scale -- **~40 VALU per 8 values** against IQ2_XXS's ~61 (which already
includes the grid/sign lookup), at **2.1x the bytes** (4.5 bpw vs 2.125). At best
that is a wash on instructions and a 2.1x loss on bytes: 139 GB/s today, and no
arithmetic that suggests more than ~200 even if every instruction vanished
(the shipped kernel's decode-bound ceiling in a fast session).

### 30.3 Verdict and the one open route

**A port is not worth it.** The 139-196 GB/s floor is the IQ2 decode, the decode
needs the packed dot to fall, and no runtime on this box exposes the 4-bit form.
HIP is the only runtime that certainly has the instruction (`v_dot8_i32_i4`), and
it is a 45-minute install to test a lever whose upper bound is already known: at
315 GB/s (decode-free) the weight path is 8.9 ms vs 19.8, i.e. -10.9 ms/token
[P], but that requires the decode to become ~1 instruction per 8 values, which
HIP would only deliver if the kernel is written in HIP with `__builtin_amdgcn_`
or `v_dot` intrinsics -- not via OpenCL C.

**Gate: not applicable** -- no kernel was built, no rate is claimed. The spike
closed the runtime question, which was its purpose.
