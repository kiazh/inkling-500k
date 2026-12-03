# ffn-r4: the R-row expert GEMV on the real 68 B bank

Written 2026-12-03. Engine `serve-500k`, model `Inkling-2-Mini-UD-IQ2_XXS.gguf`,
layer 7, RX 6700 10 GB.

Status: **shader and bench built; not run.** The card is running the fresh 500K
prefill (PID 9660) for ~2 h, so no GPU job was launched and **no rate in this
document is a measurement of this bench**. Everything below is either the probe's
recorded numbers, arithmetic on the tensor's byte counts, or the build evidence.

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
