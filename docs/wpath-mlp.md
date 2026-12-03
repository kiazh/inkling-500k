# The weight path: does memory-level parallelism buy 170 GB/s cold?

Written 2026-12-03. Engine: `serve-500k` @ 500K, 48 visits, RX 6700 10 GB.
Status: **probe built and its 144 shader cells compiled; not yet run.** The card was
held by the overnight measurement for the whole of this session (2 live `serve-500k`
processes, 5.5 GB + 2.2 GB WS), so every number in this document is either
measured elsewhere and cited, or arithmetic on such a number. Nothing here is a
new measurement of this probe.

Tags: **[M]** measured (raw log cited), **[A]** arithmetic from measured bytes/rates,
**[P]** projection/estimate from a measured rate.

Raw directory for the future run: `results/raw/wpath/`.

---

## 0. The question, and the rule that decides it

Plan-50 §"Why the weight path is stuck at ~135 GB/s cold" records the state:

| probe (weight-path.md §4.3, 180 MB sweep) | hot GB/s | **cold GB/s** |
|---|---:|---:|
| full expert GEMV | 167-187 | **129-136** |
| grid index forced constant (no dependent gather) | 189-193 | 114-131 |
| no shared-memory x reads | 190-214 | 122-124 |
| **both removed** | **403-453** | **116-138** |

Three variants differ 3× hot and agree cold. The hypothesis this probe tests is
the obvious remaining one: cold, every one of those kernels issues one 4-byte
request chain per thread and waits; the memory system is never given enough
*independent* requests to fill its own latency. If that is true, a kernel whose
only job is to hold N independent windows in flight per thread will read faster
than 135 GB/s cold, and the rate will rise with N.

**The gate, stated before the run: any cell with cold >= 170.0 GB/s at a working
set >= 160 MiB and a >= 160 MiB flush.**
170 is not arbitrary: the FFN gate (0.945 GB in 6.5 ms) is 145.4 GB/s
[M, weight-path.md §5.8], and the largest measured cold read rate on this box for
*any* pattern is 141.4 GB/s [M, §5.5]. 170 is **+20.6% above that ceiling**, so a
pass would be the first evidence that the ceiling is a property of the access
pattern rather than of the part. A fail is equally informative: it retires MLP
and moves the lever to bytes per output row (section 6).

Decision rule, fixed now:

1. **Pass** = some cell >= 170 GB/s. Then the 2 MiB control (section 4) must read
   much *faster* than that cell, otherwise the number is ALU/issue-bound and not a
   DRAM rate at all; the axis that moved becomes the next kernel.
2. **Fail** = no cell reaches 170. Then "135 cold" is not an MLP shortfall at
   these shapes, and the only remaining rate lever is fewer bytes (R, section 6).
3. A cell whose `slots` exceed 32 (512 B in flight, 128 VGPRs) is reported but is
   a **negative control for per-thread depth**, not evidence: it spills.

---

## 1. What the probe is

`rust-engine/src/bin/wpath-probe.rs` + `rust-engine/shaders/wpath_mlp.comp`.

The buffer is the **FFN weight layout**: a byte array of 68 B IQ2_XXS blocks
(`[d f16 + 2 B pad][64 B qs]`, the same 66->68 repack `build_bank` writes), filled with a
deterministic PRNG so no byte pattern is constant-compressible. Content is
synthetic; geometry, stride, block size and byte count are the bank's. The
arithmetic is `madd8` from `iq2xxs_gemv_dyn_fast.comp` **verbatim** — 8 weight
magnitudes, an 8-bit sign mask, 8 f32 multiply-adds, the same reduction tree.

Two deliberate differences from the shipped kernel, both measured elsewhere:

- **No codebook gather** (`DEP_GATHER=0` by default). §4.3 measured it as
  cold-neutral (114-131 vs 129-136) and 2.4x hot, so removing it cannot
  manufacture a cold win. `--dep-gather` restores it as the chain control.
- **No per-block f16 scale.** One `unpackHalf2x16` + one multiply per 68 B against
  80 multiply-adds is <1.5% of the ALU. Every cell prints its own FMA/byte so no
  reader has to accept that on trust.

### 1.1 The four axes

| axis | values | what it changes |
|---|---|---|
| `--streams` S | 1, 2, 4, 8 | independent windows in flight per thread |
| `--bytes` B | 32, 64, 128 | bytes per stream-iteration: **B/16 uvec4 issued back to back from one base** |
| `--threads` T | 128, 256, 512 | threads per workgroup (waves resident per CU) |
| `--rows` R | 1, 2, 4 | x-rows served by **one** loaded window (the m=R GEMV shape) |

`--modes block` adds a fifth family: the window is **one real 68 B block** read as
5 uvec4 (80 B requested, 1.18× over-read — the same `dwide2` covering read as
§5.3), on the real 68 B stride, instead of B contiguous bytes.

In-flight footprint is exact and compile-time: `slots = S * B/16` (or `S * 5` for
block mode), and `slots * 16` bytes are live at once because every load is issued
before any is consumed. Range: **32 B .. 1024 B per thread**.

### 1.2 Why the shader is a 64-slot cascade

The first version used `uvec4 v[STREAMS][NU]` with constant loop bounds. `glslc -O`
does **not** unroll that: it emitted `%_ptr_Function__arr__arr_v4uint...` and one
rolled body, i.e. the array went to scratch and the in-flight window was 16 B
whatever `STREAMS` was — the exact failure `scripts/gen-ffn-mlp-kernels.py`
documents. The shipped form writes all 64 slots out explicitly and compiles each
in only when `SLOTS` reaches it. Verified offline, all 144 cells
(`results/raw/wpath/shader-verify.txt`):

| cell | slots | OpLoad | OpFAdd | function-scope storage |
|---|---:|---:|---:|---:|
| S1 B32 R1 | 2 | 14 | 32 | 0 |
| S1 B64 R1 | 4 | 24 | 64 | 0 |
| S1 B128 R1 | 8 | 44 | 128 | 0 |
| S4 B64 R1 | 16 | 84 | 256 | 0 |
| S8 B128 R1 | 64 | 260 | 1024 | 0 |
| S8 B128 **R4** | 64 | 645 | 4096 | 0 |
| block S4 R1 | 20 | 104 | 320 | 0 |

`OpFAdd == 16 * slots * ROWS` in every row and `function-scope storage == 0` in
**144 of 144** cells, so the register footprint is exactly the advertised
in-flight bytes and R multiplies the arithmetic without touching the read.

---

## 2. The matrix

Stream family: `4 x 3 x 3 x 3 = 108` cells. Block family: `4 x 3 x 3 = 36`.
Total **144**, one SPIR-V each, all from the single template with `-D`
(82.8 s cold, 17.9 MB of SPIR-V; reused from cache afterwards).

In-flight bytes per thread for the stream family (`S x B`):

| S \ B | 32 | 64 | 128 |
|---:|---:|---:|---:|
| 1 | 32 | 64 | 128 |
| 2 | 64 | 128 | 256 |
| 4 | 128 | 256 | 512 |
| 8 | 256 | 512 | **1024** |

Block family in-flight: `80*S` = 80 / 160 / 320 / 640 B (S = 1/2/4/8).
Every (S,B) cell is run at all three T and all three R, so the matrix separates
"more bytes in flight" from "more threads" from "more arithmetic per byte".

Geometry at the default 192 MiB working set (`n_u4 = 12,582,912`):

| window | windows | bytes useful |
|---|---:|---:|
| B=32 | 6,291,456 | 192.0 MiB |
| B=64 | 3,145,728 | 192.0 MiB |
| B=128 | 1,572,864 | 192.0 MiB |
| block (68 B) | 2,516,582 | 163.2 MiB of 192.0 requested (80 B/block) |

The grid is derived per cell (`wgs = clamp(windows/(S*T*8), 1, 576)`, then
`iters = floor(windows/(S*wgs*T))`), so the thread count is what the working set
supports and the shader never needs an index clamp. Coverage is 98-100%; the run
prints `read_useful` per cell, so the numerator is exact and not a `ws` estimate.
The lower clamp is 1 (not 36) purely so the 2 MiB control still runs every cell;
at 2 MiB each cell is a ~5 µs dispatch and is launch-limited, which is why that
control only has to show "much faster", not a calibrated rate.

---

## 3. The cold protocol

Identical to §5's, so the numbers are comparable to the 139.5-141.4 plateau:

1. A **160 MiB contiguous uvec4 read** (`stream_sum.spv`, 140-141 GB/s) runs before
   every timed dispatch. 160 MiB > 96 MB Infinity Cache, so it evicts the working
   set; a storage barrier follows it.
2. GPU timestamps wrap the **timed dispatch only** (`ts_reset` / `ts_write` in the
   same command buffer, exactly as `ffn-lut-bench --cold-mb`).
3. `--rounds 3`; the probe reports the median of the three timings. The per-round
   min/max is not printed because the round-to-round spread on this box (0.2%,
   §5.1) is smaller than the axis effects being compared.
4. The working set itself defaults to **192 MiB**, larger than the IC, so even the
   "hot" column (back-to-back, no flush) is a DRAM number, not an IC number.
5. **Calibration control in every run**: the same contiguous `uvec4` stream over
   the same 192 MiB. If that does not print 135-145 GB/s, the session is not
   comparable to §5 and the matrix must not be read.
6. If the compute queue reports `timestampValidBits = 0` (the AMD Windows driver
   does on some queues), the cold column falls back to host-subtract
   `(flush+kernel) - (flush)` and the CSV flags `host_timed=1`.

**The 2 MiB control is mandatory for any pass.** `--ws-mb 2` shrinks the working
set under the IC; the same kernel should then read far above its 192 MiB number
(the 11.28 MB IC-resident slice measures 507.4 GB/s [M, §5.5]). That is the
measurement that proves the harness is reading DRAM at 192 MiB rather than being
ALU-bound. A "pass" at 192 MiB with a 2 MiB number that is *also* ~170 is not a
DRAM result. At 2 MiB each dispatch is ~5 µs and launch-limited, so the control's
pass mark is "at least 2x the 192 MiB rate", not a calibrated ceiling.

---

## 4. Exact run commands

Built already (see §7); the run is the only step not done.

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
$env:CARGO_TARGET_DIR = 'target-sub-c'
cargo build --release --bin wpath-probe

# 0. card must be free: no serve-500k, prefill-chain, llama-server
Get-Process | ? { $_.ProcessName -match 'serve-500k|prefill|llama' }

# 1. the matrix (144 cells, ~0.36 GB VRAM, ~30 s of upload, ~10 s of GPU)
.\target-sub-c\release\wpath-probe.exe --csv ..\results\raw\wpath\matrix.csv `
  2>&1 | Tee-Object ..\results\raw\wpath\run.log

# 2. the 2 MiB control (must be much FASTER; proves the DRAM path)
.\target-sub-c\release\wpath-probe.exe --ws-mb 2 --modes stream --streams 1,2,4,8 `
  --bytes 64 --threads 256 --rows 1 2>&1 | Tee-Object ..\results\raw\wpath\ws2.log

# 3. the dependent chain, same depth sweep (the §4.3 control, now with depth)
.\target-sub-c\release\wpath-probe.exe --dep-gather --modes stream `
  --streams 1,2,4,8 --bytes 64 --threads 256 --rows 1 `
  2>&1 | Tee-Object ..\results\raw\wpath\dep.log
```

Smoke test before the full matrix (4 cells, ~40 s including upload):

```powershell
.\target-sub-c\release\wpath-probe.exe --streams 1 --bytes 64 --threads 256 `
  --rows 1 --modes stream
```

`--compile-only` builds all 144 SPIR-V files without creating a Vulkan device;
`--list` prints the cells and their in-flight footprint. Both are CPU-only.

---

## 5. What each axis is predicted to do (stated before the run)

| axis | prediction if MLP is the binding term | why |
|---|---|---|
| S 1->8 at fixed B | rate rises monotonically to a plateau | more independent requests per thread |
| B 32->128 at fixed S | rate flat, or slightly up | request width only; §5.3 saw +0.8% |
| T 128->512 | flat or down | §4.4: 28 rows/128 thr beat 112/512 by 29.5% cold, i.e. *more* WGs resident wins |
| R 1->4 | cold GB/s **flat**, row-GB/s **x4** | the read is unchanged; only the arithmetic multiplies |
| block vs stream | block ~1-3% lower | 1.18x over-read on the same bytes |

The conflict with the existing data is explicit: §5.2 already swept **blocks per
thread 2/4/8/16** on the real kernel and the cold rate *fell*
(136.6 -> 81.4 -> 70.2 -> 62.6 GB/s), and the no-decode variant fell less steeply
but still fell (139.4 -> 140.1 -> 117.1 -> 91.6). This probe differs in three ways
that matter, and the doc should be judged on them:

1. it holds the loads in **registers that are never reused** (no decode chain
   competing for VGPRs), so the request depth is not silently capped by spills;
2. it sweeps **B** (32/64/128) as a separate axis, which no earlier probe did —
   §5.3 varied the width *of the 68 B covering read*, not the stream span;
3. it reports **row-GB/s**, so an R cell that is flat in GB/s still shows the
   bytes-per-output-row win that the FFN gate actually needs.

If the S curve falls here too, MLP is dead as an explanation in the strongest
possible form (pure reads, no decode, no shared x, explicit registers) and §5.2's
conclusion is confirmed rather than merely unrebutted.

---

## 6. What a fail leaves: R is the only rate lever

The FFN gate is 0.945 GB/token in 6.5 ms = 145.4 GB/s [A, §5.8]. At the measured
cold ceiling the same bytes are 6.72 ms (140.6) or 6.89 ms (137.1) — 3.4-6.0%
short, and no access pattern tested on this box reaches 145. What *is* available
is fewer bytes per output row: R x-rows sharing one weight read.

| R | weight bytes per token [A] | ms at 140 GB/s [A] | vs the 6.5 ms gate |
|---:|---:|---:|---|
| 1 | 0.945 GB | 6.75 | **not met**, +0.25 ms |
| 2 | 0.4725 GB | 3.38 | met, -3.12 ms |
| 4 | 0.2363 GB | 1.69 | met, -4.81 ms |

This is the kernel-level arithmetic of an m=R verify pass, not a token claim:
`plan-50.md` records the 4-row implementation at 442.8 ms/pass with 206 argmax
mismatches, so the R > 1 rows are only worth having once exactness lands. The
probe's `row-GB/s` column is the isolated, layout-faithful upper bound for that
work — it says what the read path can serve if the rows exist, nothing more.

The other fail-side lever is bytes: §"Weight bytes 2026" puts the training-free
deletion frontier at 2.81 -> 2.34 GB/token (K=6 experts, 25% gate/up neurons,
block-gated sparsity) for ~3.4 ms, expected ~1.0 ms. Both levers are byte cuts,
which is the consistent story if the rate is pinned at ~140.

---

## 7. Build evidence (this session)

No GPU job was launched. The card was held by two live `serve-500k` processes
throughout, so `wpath-probe.exe` was never allowed to reach `Gpu::new()`: only its
device-free paths (`--list`, `--compile-only`) were executed. No measurement in
this document comes from this probe.

| step | result |
|---|---|
| `CARGO_TARGET_DIR=target-sub-c cargo build --release --bin wpath-probe` | **OK**, 0 errors (incremental rebuild after the grid fix: 1.49 s) (`results/raw/wpath/build.log`; the 2 warnings are pre-existing `gpu.rs` `have_budget`) |
| `glslc` over all 144 matrix cells | **144/144 OK**, 17.9 MB SPIR-V, 82.8 s (`results/raw/wpath/shader-verify.txt`) |
| function-scope storage (scratch arrays) | **0 in 144 cells** |
| `OpFAdd` vs `16 * slots * ROWS` | exact in every sampled cell |
| `wpath_mlp.comp` standalone compile | OK (`glslc --target-env=vulkan1.3 -O` on the defaults: 256 thr, 1 stream, 64 B, 1 row) |
| `wpath-probe --list` | OK: 145 lines, **108 stream + 36 block = 144** cells, names and in-flight footprints as documented (`results/raw/wpath/list.txt`) |
| `wpath-probe --compile-only` | OK: 144/144 cached, 17.9 MB, `results/raw/wpath/compile-only.log`; `--only BLK` selects 36, `--only S8_B128_T512_R4` selects 1 |
| warm-cache cell filter | 0.04 s for 36 cells (paths that return before `Gpu::new()`, i.e. no device is created) |

The one bug the build caught and this document records: `glslc -O` does not unroll
a constant-bound GLSL loop, and a macro parameter named `w` is textually
substituted inside `t.w`. Both were real; both are fixed in the shipped files.

---

## 8. Honesty notes

- **No cell of this matrix has been measured.** Every rate in this document is
  either cited from `docs/weight-path.md` with its section, or labelled [A]/[P].
  The gate (170 GB/s) and the predictions in §5 are stated before the run on
  purpose; the run's log is the only thing that may fill `results/raw/wpath/`.
- The buffer content is synthetic (PRNG), not the GGUF's expert bytes. The layout,
  stride, block size and byte count are the bank's; the values are not, and a
  read-rate probe does not depend on them. This is the same choice
  `vk-bench`'s 268 MB control made and it is stated in the probe's header.
- `madd8` here has no codebook gather and no per-block scale. §4.3 measures the
  gather as cold-neutral; the scale is <1.5% of the ALU. Both are printed as
  `DEP_GATHER` / FMA-per-byte per cell so the reader can discount them.
- The `slots > 32` cells (512-1024 B in flight) will spill VGPRs. They are in the
  matrix because the top of the axis is where a pass would have to come from, but
  a *slow* result there is a register-budget statement, not a memory one.
- The 160 MiB flush is a thrash, not a true first touch: it bounds cold cost from
  above. §5.1 showed the flush and the 180 MB sweep agree to 0.2%, which is why
  the protocol is reused rather than reinvented.
- R is a kernel shape, not a result. The token-level claim for m=R remains
  blocked by exactness (206 argmax mismatches) and by the 6.7x pass measured on
  2026-12-03; nothing in this probe moves that.
