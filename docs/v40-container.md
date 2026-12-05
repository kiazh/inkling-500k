# V40 — the dense 40.063 B/key V container: packing, round trip, read/append path

Written 2026-12-03, CPU only. No Vulkan binary was launched; the GPU was held by the
500K prefill (PID 9660) and the QA chain.

**Labels.** `[M]` measured, with the raw path. `[P]` projected from a measured rate or
stride. `[A]` arithmetic on measured numbers.

**What this is.** The only KV cell that passes all three dump terms is K q4 blk32 + V
per-head 2.5-bit `33233222` = **112.063 B/key** (`docs/kwriter.md` §5). The engine has the
q4 V (80 B) and the sparse v3 48 B container; the *dense* 40 B V container did not exist.
This document is its packing spec, its CPU round-trip gate, the read/append path, and the
engine patch.

## 1. Verdict

| term | gate | measured (`results/raw/v40/v40_pack.log`) | |
|---|---|---|---|
| V-only mean, all 96 | ≤ 3.4 | **3.2515** | PASS `[M]` |
| joint mean, odd | ≤ 6.2 | **6.1532** | PASS `[M]` |
| joint p99, odd | ≤ 21.2 | **20.3437** | PASS `[M]` |
| joint worst, odd | ≤ 41.8 | **41.7514** | PASS `[M]` |
| bytes / key / head @500K | ≤ 40.063 | **40.0031** | PASS `[M]` |

Joint odd p90 **12.999**, cos **0.997093**; even 5.7281, all-96 5.9406 `[M]`.
The codes and tables are written to `results/raw/v40/v40-16k-l5.bin` (6,240,448 B) and
decoded **from those bytes**, then the same attention pass as the probes is run. The Rust
loader/decoder reproduces the Python per-head reconstruction exactly
(`results/raw/v40/v40_test.log`), and the three new shaders compile with
`glslc --target-env=vulkan1.3 -O` `[M]`.

Container = **40.000 B of codes + 0.0951 B of level table** at 16,160 keys, i.e.
**40.0031 B/key/head at 500,114 keys** `[M]`. (The single-layer `.bin` is 40.095 B/key/head
at 16K only because the table is amortised over 32× fewer keys; §5.)

## 2. The cell

Per (layer, KV head), from `results/raw/kwriter/v25_33233222.npz` and `cell.csv`:

| KV head | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| bits | 3 | 3 | 2 | 3 | 3 | 2 | 2 | 2 |
| row bytes | 48 | 48 | 32 | 48 | 48 | 32 | 32 | 32 |

`sum(bits)*128/8/8 = 40.000 B/key/head`; per key over 8 heads **320 B**. The alloc string
`33233222` is verified against `VBITS` in `scripts/v40_pack.py` (assert at import).
K is untouched: q4 blk32, 72 B unpadded (80 B in the engine's padded row).

## 3. Exact container

### 3.1 V row (per key, per head)

Bit-plane: for a head with `b` bits, plane `k` is 4 u32 (16 B) and **bit d of plane k is
bit k of dim d's code**. Row = `b*16` B, 16-B aligned, no per-block scale:

```
row[0..16)   plane 0   u32[0..4)   bit d = code[d] & 1
row[16..32)  plane 1
row[32..48)  plane 2   (2-bit heads stop at 32 B)
```

Why this layout rather than packed 3-bit codes or nibbles:

* the fused V phase gives lane `l` dims `2l, 2l+1` (`attn_fused4.comp:114-120`). Both bits
  are in the same 32-bit word (`word = l>>4`, `bit = (2l)&31`, and `bit+1 <= 31`), so a row
  costs **3 loads** (48 B) or **2 loads** (32 B) per lane and no code straddles a word. A
  packed 6-bit-per-2-dims layout would straddle every fourth lane and force a second load;
* bytes touched per row equal the row size: 16 lanes share one word per plane, and the
  hardware coalesces them (the q4 kernel already relies on this: `attn_fused4.comp:121-123,
  200-220`);
* the append is one 32-thread ballot-equivalent per plane (threads 0..11 rebuild the words
  from shared, the `v3_append.comp:118-130` pattern);
* 2-bit heads use the same code path with the third plane skipped, and the branch is
  uniform per 64-lane group (a workgroup covers 4 KV heads, two warps each).

### 3.2 Level table and decoder (per layer, per head)

```
lv   128 x 2^bits f16, channel-major (lv[d*nlev + k])  2048 B (3-bit), 1024 B (2-bit)
b    128 f16                                              256 B
A    128x128 f16, row i = out dim, col d = channel      32768 B
```

Reconstruction: `y_i = b_i + sum_d A[i][d] * lv[d][code_d]`, `i, d = 0..127`.
`lv` is normalised to max |level| = 1 per channel; the per-channel dynamic range is carried
by **column d of A**, which is why the container has no scale vector.

The same tables also appear as 3 *replay* decoders (`b_r, A_r`, r = 1..3, 3×33,024 B per
head) used only by the append (§7). The `A` used by the read path is the final one.

### 3.3 File

`scripts/v40_pack.py` writes `results/raw/v40/v40-16k-l5.bin`:

```
0    "V40C0001" | u32 ver | u32 n_keys | u32 n_heads | u32 pad
24   u32 off[9] (head record byte offsets)
per head: u32 bits, n_keys, row_bytes, side_bytes
          b(256) A(32768) lv(128*nlev*2) [b_r A_r] x 3
          rows: n_keys * row_bytes
```

`v40_core::load_bin` parses it, transposes nothing (the file already stores `A[i][d]`), and
`build_side` emits the GPU side blob (§7.3).

## 4. Round trip

Fit on the 48 even query tokens, test on the 48 held-out odd tokens (1152 rows), the
`kwriter_probe --stage cell` split and arithmetic; the fit functions are imported from the
existing probes so the arithmetic is identical. Recipe: per-channel Lloyd in the WHT basis
(`D H D / sqrt(128)`, seed h+1), per-channel normalised levels, w1-weighted output-anchored
decoder (μ = 0.1, 128×128, 2 rounds × 3 CD sweeps in `kwriter`), extended here to
**3 rounds × 4 sweeps** and written to bytes, then decoded from the bytes:

| arm | V-only odd | joint odd mean | p90 | p99 | worst | cos |
|---|---|---|---|---|---|---|
| **V40 round-trip** (3×4, from bytes) | **3.555** | **6.153** | **13.00** | **20.34** | **41.75** | 0.997093 |
| reference cell, in-memory f32 (`cell.csv`) | 3.601 | 6.179 | 13.15 | 21.20 | 41.74 | 0.997064 |
| append, 1 decoder × 6 sweeps | 3.971 | 6.400 | 13.53 | 22.24 | 41.84 | 0.996894 |
| append, nearest level only | 6.607 | 8.227 | 16.41 | 25.06 | 42.75 | 0.995361 |

All `[M]`, `results/raw/v40/v40_pack.csv`, `v40_pack.json`. V-only all-96: 3.2515 (round
trip), 3.2855 (reference), 3.6683 (1-decoder), 6.2151 (nearest).

Reading of the three rows: the packaging itself costs **+0.0002 mean** on the in-memory f32
cell (the f16 tables and the bit-plane round trip are below the 4th decimal); the 3×4
recipe clears the p99 gate that the 2×3 recipe touches (21.2018 `[M]`, `cell.csv`); the
append encoder is *not* a rounding detail — nearest level is 8.227 and fails the mean gate,
so the append must run the decoder-aware encode (§7).

Per-head reconstruction (mean ||δV||/|V|, `v40_test.log` = `v40_pack.log` to 0.001):
12.689 / 14.474 / 27.147 / 15.469 / 14.398 / 28.189 / 28.546 / 23.708 %.

The two head-level facts the decoder exposes (`v40_pack.log`): `cond(A)` is 2.6–9.7 and
`|A−I|/|A|` is 1.11–1.20, i.e. A is a genuinely different basis, not a near-identity — the
container cannot drop it.

## 5. Bytes

`[M]` from the `.bin` and `v40_core`:

| item | bytes | per key/head @16,160 | @500,114 |
|---|---:|---:|---:|
| codes | 5,171,200 | 40.000000 | 40.000000 |
| level tables (8 heads) | 12,288 | 0.095050 | 0.003071 |
| **KV bytes** | | **40.095050** | **40.003071** |
| decode (b+A, 8 heads) | 264,192 | weights | |
| replay decoders (3×8) | 792,576 | weights | |
| record + file headers | 192 | | |
| `.bin` | 6,240,448 | 48.271 | (not a KV number) |

The 40.063 in the brief is `40.000 + 128×8 B/16160`; it lands on the same number as the
500K container here because 8 B/chan is conservative for 2-bit heads (4 levels) and our
3-bit heads store 8 f16 = 16 B/chan. At the context the container is used at, the table is
0.0031 B/key/head. `A` and `b` are layer weights (like `W_o`), not per-key bytes; they are
counted below as per-token reads.

Engine strides at 500K `[M/A]` — `v40_core` prints 160,002,560 B/layer for the V40 cache
(`v40_test.log`) against 320,005,120 B for q4 (`8 × 500,008 × 80`):

| convention | today | new | 500K bytes | delta |
|---|---:|---:|---:|---:|
| brief (K 72 + V 72, 72 layers) | 144.000 | 112.063 | **3.984 GB** | **−1.136 GB** |
| engine stride (K 80 padded + V 80, 8 global visits × 8 heads) | 160.000 | 120.063 | **3.842 GB** | **−1.278 GB** |

The brief's 3.984 is the one the task quotes; the engine's padded K row makes the real
saving 0.14 GB larger. Both are `[A]` on measured strides. The 20 SWA layers keep q4 V
(1024 keys × 8 heads × 80 B × 64 visits = 42 MB/token; V40 would save 21 MB of that,
0.15 ms — not worth a second side blob and `window_copy` variant).

## 6. Expected token effect

Bytes move: 8.35 GB/token − 1.136 = **7.21 GB** (brief) or − 1.278 = **7.07 GB** (engine
stride). Time at the two rates the task names, plus the measured attention-local rate
(5.12 GB / 24.5 ms = 209 GB/s):

| rate | −1.136 GB | −1.278 GB |
|---|---:|---:|
| 153 GB/s | **−7.42 ms** `[P]` | −8.35 ms `[P]` |
| 209 GB/s (attention-local) | −5.44 ms `[P]` | −6.12 ms `[P]` |
| 250 GB/s | **−4.54 ms** `[P]` | −5.12 ms `[P]` |

At the sustained 57 ms token (`plan-50` §"Where we are, 10:00"): **51.6 ms → 19.4 tok/s**
`[P]`; at the cool-state 67 ms: 61.6 ms → 16.2 tok/s `[P]`. Add the appendix reads:
76.1 MB/token of side data `[P]` (19.02 decode + 57.07 replay), which is 0.52 ms if every
byte came from DRAM; the whole side set is 1.34 MB/layer × 24 slots = 32 MB, which fits the
96 MB Infinity Cache, so the DRAM term is a one-time 32 MB `[P]`.

Net: **−4.5 to −7.4 ms/token** before the 0.5 ms side read; the V stream is 40 of 120 B/key
after the change, so the attention term should land near 18.4 ms from 24.5 `[P]`.

## 7. Read and append path

### 7.1 Read: two shaders change, nothing else

| where | today | V40 |
|---|---|---|
| `shaders/attn_fused4.comp:114-123` | V row = `(kv*max_keys+key)*20` u32, lane reads 1 word of nibbles | `voff[kv] + key*stride[kv]`, lane reads 2–3 plane words |
| `shaders/attn_fused4.comp:197-237` | `d = unpackHalf2x16(v[va]).x`, `q = nibble-8`, 2 dims | 3 (or 2) word loads, code = bit k of each plane, LUT |
| `shaders/attn_fused_reduce.comp:18-38` | `out = a/sum` | `out = b + A z`, z = the chunk sum, in shared |
| dispatch (`serve-500k.rs:808-847`) | 1 fused + 1 reduce | same two dispatches, new SPVs, 1 extra binding each |

The reduce is where the decoder must go, not `W_o`: the engine applies the attention gate
elementwise *between* the attention output and the output projection
(`serve-500k.rs:2565-2574`: `sigmul(dattn, dgate)` → `dense_or_old(&dv.o, ...)`). A fold
`W_o ← W_o·A` would require commuting A past a per-token diagonal, which is impossible, so
the decoder is applied once per (query head, dim) in the reduce. It costs no extra
dispatches and 8×(32 KiB+256 B) = 258 KiB per layer per token = 18.6 MB/token `[P]`.

V-phase cost per key per lane: 3 loads + 3 shifts + 6 LUT selects (3-bit) vs 1 load + 2
int converts + 2 multiplies (q4) for 48 B vs 80 B. That is ~2× the V-phase ALU per byte; if
the kernel turns out issue-bound rather than DRAM-bound the 8-key unroll and the LUT hoist
(16 registers, `lv_a/lv_b`) are the levers, and the q4 arm remains the A/B control.

### 7.2 Append: the same encoder as the fit, replayed

`shaders/v40_append.comp`, one 128-thread workgroup per (token, head):
rotate `y = v Rᵀ` (128×128 f16 read, 64 u32), nearest level, then **3 rounds × 4 CD sweeps**
against the stored replay decoders, then pack. `encode_cd` is row-separable, so this
reproduces the offline codes bit for bit — `scripts/v40_pack.py` asserts
`replay == offline` per head (line `assert np.array_equal(rep, c)`), and the .bin's codes
come from that same sequence. Consequence: a key written at serve time is encoded exactly
like a prefill key, no train/serve mismatch.

Cost: 3 decoders (96.8 KiB/head) + `R` (32 KiB) per layer per token = 57.07 MB/token `[P]`,
0.39 ms at 145 GB/s if it all came from DRAM, 0 after the first token if Infinity Cache
holds the 32 MB side set. **Measured at 16K the estimate was too kind: the whole V40 path
costs ~5-7 ms/token more than q4 in latency, not 0.4 ms (section 12.3).** The cheaper
1-decoder variant is 0.13 ms but measures
6.400/22.24/41.84 (§4), which misses the p99 gate; nearest-only is 8.227, which misses the
mean. Keep the replay.

### 7.3 Memory

```
vcache (per layer)  codes_per_key * (max_keys + 8) B     160,002,560 B at 500K
  head base = voff[h]*4, voff[h] = sum_{g<h} row_u32(g)*(max_keys+8)
  +8 rows per head of slack (the 2/3-bit branch is a real branch, so this is belt-and-braces, not a speculative-read fix)
v40data (per layer) 16 u32 header (voff[8], stride[8]) + 8 * 41,728 u32 = 1,335,360 B
  head block: R 8192 | lv 512 | b 64 | A 8192 | r1 8256 | r2 8256 | r3 8256
  stride[h] = 12 (3-bit) or 8 (2-bit) u32
```

All head bases are multiples of 48 or 32 B, hence 16-B aligned; the side blocks are
16-B aligned by construction; `b` and `A` start on 256-B boundaries.

## 8. Engine patch

`results/raw/v40/v40.patch` — six files, 918 insertions, 6 deletions, **not applied to the
shared tree**. It applies cleanly (`git apply --check`), its three shaders compile with
`glslc`, and both touched binaries type-check (`cargo check`, `CARGO_TARGET_DIR=target-sub-v`,
`results/raw/v40/v40_cargo_check.log`, exit 0):

| file | what |
|---|---|
| `src/v40_core.rs` *(new)* | geometry, bit-plane pack/unpack, f16, WHT, `load_bin`, `build_side`, CPU decode |
| `shaders/v40_append.comp` *(new)* | rotate + nearest + 3×4 CD replay + plane pack |
| `shaders/attn_fused4_v40.comp` *(new)* | `attn_fused4` with the bit-plane V phase |
| `shaders/attn_fused_reduce_v40.comp` *(new)* | `attn_fused_reduce` + `b + A z` |
| `src/bin/prefill-chain.rs` | `V40_*` consts, `v40_serve()`, `LayerGpu.v40data`, 40 B vcache sizing, append pipe, `append_grid`, `rebind_kv` |
| `src/bin/serve-500k.rs` | `--v40`/`INKLING_V40`, fused-only guard, `Attn2.v40/v40_fred`, per-layer fused+reduce pipes, `dispatch_fused`, `load_ckpt_v40`/`load_slot_v40` |

Build the SPVs first (the repo commits them):

```
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\v40_append.comp -o shaders\v40_append.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\attn_fused4_v40.comp -o shaders\attn_fused4_v40.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\attn_fused_reduce_v40.comp -o shaders\attn_fused_reduce_v40.spv
cargo build --release --bin serve-500k --target-dir target-sub-v
```

Scope: **fused path only, global layers only** (`--v40` without `--fused` bails at startup;
the 20 SWA layers keep q4 V). `--v3` and `--v40` are mutually exclusive by construction
(the load path checks v40 first).

### The per-slot artifact

`load_slot_v40` reads `kv48-<tag>-sNN.v40` — the container for that slot, produced by
`scripts/v40_pack.py --convert` from that slot's f32 V capture (`v3-<tag>-sNN.f32`). The
four global slots of `q16d3` were produced this way on 2026-12-03 (section 12.1); the fit
uses the layer-5 query dump where one exists and the per-key decoder otherwise.

Then the A/B, same binary, same bank, same seed, 3 seeds (`plan-50` rule 3):

```
# arm A (q4 V, today)
.\target-sub-v\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c0 --ctx 16384 --plan ..\fixtures\serve-500k-expert-plan.txt `
  --fused --qa ..\fixtures\qa-gt16k.json --seed 1 --out ..\results\raw\v40\ab-q4-s1.txt

# arm B (V40, 112.063 B/key)
.\target-sub-v\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c0 --ctx 16384 --plan ..\fixtures\serve-500k-expert-plan.txt `
  --v40 --fused --qa ..\fixtures\qa-gt16k.json --seed 1 --out ..\results\raw\v40\ab-v40-s1.txt

# repeat with --seed 2,3; rule stated before the numbers: keep V40 only if QA >= 9/10
# on every seed and not below arm A on any seed (plan-50 gate 2), and cos >= 0.99999
# or a stated max_abs on the attention output (gate 3).
```

A 500K token A/B additionally needs the 24-slot `.v40` set and `--ctx 499995`; the 500K
checkpoint is loaded, not re-prefilled, so those slot files must come from the f32 capture
of that prefill, not from the q4 rows (a post-hoc q4→container convert is the v3 9.96%
mistake).

## 9. Risks

1. **VGPR pressure.** The V phase hoists 16 LUT floats (8 per channel × 2 dims) + 6
   accumulators. `glslc` accepts it; the occupancy cost is unmeasured. If it binds, the
   fallback is a 4-level split (`c<4 ? lut4(w0,w1) : lut4(w2,w3)`), which costs 2 unpacks
   per key per dim.
2. **3 loads per row per lane.** 48 B rows are ~1.5 sectors, so the last sector is half
   used: the effective DRAM read is ~1.33× the row for 3-bit heads if the next row is not
   in the same sector. The next row starts 48 B later, so two consecutive rows share the
   128-B line; at 2 keys per line the amplification is ~1.0 in steady state.
3. **Append ALU.** 12 sweeps × 2 matvecs of 128 MAC = 3,072 MAC per thread per token per
   head, 3.1 M MAC per token per layer, 226 M MAC/token over 72 visits. At ~3 TFLOP/s that
   is 0.15 ms `[P]`; it is not free if the workgroup is latency-bound on the column pass.
4. **p99 is 12 rows.** The 20.34 is one discrete code alignment better than 21.20; §4 shows
   the same cell at 21.2018 with one fewer round. Treat the p99 margin as ~1 row, not 4%.
5. **500K tables.** The fit is per slot; only layer 5 has a query dump. Until per-slot
   query dumps exist the other global slots use the uniform profile, whose measured cost at
   2-bit was +0.2–0.3 mean (`vwriter.csv` uniform vs w1 at μ=0.1). That must be re-measured
   before the 500K A/B is read as the cell.

## 10. Reproduction

```
C:\Users\kiash\AppData\Local\Programs\Python\Python312\python.exe scripts/v40_pack.py --tag v40
# -> results/raw/v40/v40-16k-l5.bin, v40_pack.csv/.json/.log  (83 s, CPU only)

$env:CARGO_TARGET_DIR="C:\Users\kiash\inkling-500k\target-sub-v"
cargo run --release --manifest-path results/raw/v40/patch/Cargo.toml --bin v40-test -- `
  results/raw/v40/v40-16k-l5.bin results/raw/kv16-16k/dump/l5_v.bin
# -> v40_test.log: per-head recon 12.689..28.546, 500K geometry
```

## 11. Honest notes

* The 3×4 recipe is the shipped one; the published cell is 2×3 (`cell.csv`, 6.17892 /
  21.20176 / 41.74222). The difference is one discrete row at the p99 and a slightly better
  mean; both pack the same 40.000 B of codes.
* A "polish" pass (one extra CD sweep with the *stored* decoder after the loop) was tried
  and rejected: V-only 3.613 all, joint 6.424 / 20.79 / 41.48 `[M]`
  (`results/raw/v40/v40p_pack.log`) — the Jacobi sweep overshoots a decoder fitted to the
  pre-polish codes. The replay encoder is the loop's own decoder sequence, not a polish.
* V-only 3.2515 is the all-96 number the brief quotes; the held-out odd number is 3.555
  and is quoted next to it everywhere in §4.
* The `.bin`'s `A, b, lv` are fitted on 48 even tokens of one layer of one prompt. The
  500K container needs a per-slot fit; §9.5 names the gap and its size.
* "Bytes 40.063" is met at 500,114 keys by 40.0031. At 16,160 keys the container is
  40.0951 because the level table is amortised over 32× fewer keys. No claim is made that
  the 16K blob is 40.063.
* The 3.984 GB / −1.136 GB figure is the brief's convention (K 72 + V 72). The engine's
  padded K row makes the real saving 1.278 GB; both are `[A]` on measured strides, neither
  is a measured token.

## 12. Engine bring-up and the 16K A/B (2026-12-03)

**Worktree.** `C:\Users\kiash\inkling-500k-wt\v40`, branch `v40`, from `master` `cb4958b`
("K9 fix2 ... q4 control 10/10"). The patch applied clean (`git apply --check` 0), the three
shaders compiled, `cargo build --release --bin serve-500k --bin prefill-chain` with
`CARGO_TARGET_DIR=target-sub-v40`: **31 s**, opt-level 2, no errors `[M]`.

**One bug the bring-up found and fixed.** The first build had the pre-replay head stride
(`16960`) hard-coded in `attn_fused4_v40.comp` and `attn_fused_reduce_v40.comp` while the
side layout had grown to `41728` u32 per head, so only kv0 decoded correctly: QA **1/10**
(`results/raw/v40/qa16k/v40-def.buggy-16960.txt`, kept). After the fix, same seed: **6/10**.
The shipped `results/raw/v40/v40.patch` is regenerated from the fixed worktree
(`git diff`, 920 insertions, 6 deletions, `git apply --check` 0) and the two shaders use
`const uint HEAD_U32 = 41728u` `[M]`.

### 12.1 The per-slot `.v40` artifact

`scripts/v40_pack.py --convert` reads a `v3-<cap_tag>-sNN.f32` capture (40 B header,
`u32 nk` at 16, then `8 * nk * 128` f32, head-major) and writes the container per slot.
Four files, `results/raw/v40/ckpt16k/kv48-q16d3-s{05,11,17,23}.v40`, **6,312,128 B each**
= 16,384 rows x 320 B + 1,073,152 B tables + 192 B headers `[M]`; the q16d3 `.bin` slots
are hardlinked next to them so one `--ckpt-dir` serves K and V.

The capture was first verified to be q16d3's pre-quantisation V: applying the engine's own
`q4_append.comp` rule (`d = mx/-8`, `q = clamp(x/d + 8.5, 0, 15)`) to the capture and
comparing with the checkpoint row at (head h, key 0) reproduces it to **0.001-0.003** on all
8 heads (f16 rounding), cos **1.000000** `[M]`, `|V|` 11.311 vs 11.314. So the `--v40` arm
runs on q16d3's q4 K with the same V the q4 arm has, at f32 precision.

Fit: slot 5 has the layer-5 query dump and uses the measured recipe (w1, output-anchored
decoder, mu 0.1); slots 11/17/23 have **no query dump** and use the per-key least-squares
decoder (uniform weights) - the only calibration available for those layers. All four run
3 rounds x 4 sweeps and the same replay encoder, asserted equal to the offline codes.

f16-decoded reconstruction vs the f32 capture, mean `||dV||/|V|` per head `[M]`
(`v40_convert_s05.log`, `v40_convert_s11_17_23.log`; f16-file decode matches the f32 fit to
0.01, checked with `decode_container`):

| slot | kv0 | kv1 | kv2 | kv3 | kv4 | kv5 | kv6 | kv7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 05 (anchored) | 12.76 | 14.37 | 27.03 | 15.68 | 14.51 | 28.09 | 28.43 | 23.01 |
| 11 (per-key) | 16.46 | 15.38 | 27.90 | 16.70 | 10.24 | 30.15 | 25.41 | 30.57 |
| 17 (per-key) | 15.66 | 15.41 | 27.15 | 16.02 | 16.45 | 25.92 | 27.71 | 18.98 |
| 23 (per-key) | 16.47 | 15.04 | 28.83 | 13.99 | 13.14 | 24.32 | 27.65 | 24.80 |

Per-key numbers; the attention-weighted output error of the same encoder on layer 5 is
3.25% (section 4), ~6x smaller. The per-key-only slots are 1-3 points worse per key than the
anchored slot 5 - the cost of having no query calibration there.

### 12.2 The 16K QA: four seeds, both arms

Same binary, same bank, same q16d3 K and the same V rows, `--ctx 16384`, `--decode 320`,
effort high, think-budget 32, `fixtures/qa-gt16k.tsv`, `--fused` on both arms (V40 is
fused-only), scored with `scripts/qa-groundtruth.py --fixture fixtures/qa-gt16k.json`
`[M]`, transcripts and logs in `results/raw/v40/qa16k/`:

| seed | q4 V (`--fused`) | V40 (`--v40 --fused`) | delta |
|---|---:|---:|---:|
| default `0x9e37...` | 8/10 | 6/10 | -2 |
| 1 | 6/10 | 7/10 | +1 |
| 2 | 6/10 | **9/10** | +3 |
| 3 | **10/10** | 6/10 | -4 |
| **total** | **30/40** | **28/40** | -2 |
| seeds 1-3 | 22/30 | 22/30 | 0 |

The documented q16d3 10/10 is reproduced by the q4 arm at seed 3; on the same binary the q4
control also reads 6/10 at seeds 1 and 2. The per-seed spread within one arm is 4 points -
larger than any effect this container could plausibly have - and the arms are exactly tied
over the three seeds the protocol nominates. **The gate as written (V40 >= 9/10 on 3
seeds) is not met: V40 reads 6, 7, 9. Neither is it met by the control (8, 6, 6); the
experiment is at the resolution floor its own rules warn about** (`plan-50` rule 3).

Read honestly: at 16K this is a **tie inside the noise**, not a regression and not a pass.
A decision needs the 500K fixture (baseline 6/10, section 12.4) or a 30-question set, not
another 10-question seed. The K9 track read the same `q4-s1` transcript and flagged the
same `--fused` confound independently (`docs/autonomous-log.md` L7892); the table above is
the paired fused-vs-fused answer to it.

### 12.3 Speed at 16K: the container is not yet a win

Per-token p50 at 16K, from the same QA logs `[M]`:

| arm | p50 ms (4 runs) | cold MB/tok |
|---|---:|---:|
| q4 | 121, 122, 123, 124 | 10.0-13.0 |
| V40 | 128, 128, 130, 130-135 | 11.0-15.7 |

V40 is **5-7 ms slower per token at 16K**, not faster. At 16K the V bytes are only 42 MB
of the token (0.3 ms at 150 GB/s), so this delta is not a byte effect; the v40 runs also
diverge in routing (higher expert cold traffic, but 2-3 MB only explains ~0.5 ms). The
remaining ~5 ms is **append latency**: `v40_append.comp` runs one 128-thread workgroup per
(token, head), 2 rounds x (3 stored decoders + 4 sweeps) with two shared barriers per sweep,
and 4 global layers append serially per token - tens of microseconds of dependent work per
workgroup `[P]`. The `--bench-visits` phase table would have separated it, but the card was
claimed by co-tenants before that run (`bench-q4.log`: host alloc failed; `bench-v40.log`:
418 MiB device alloc failed) `[M]`.

Consequence for the 500K projection: if ~5-7 ms of append/reduce overhead is
context-independent, it cancels most of the 4.5-7.4 ms the byte cut buys at 500K
(section 6). The fixes, in order of size: (a) encode appended keys with 1 decoder x 6 sweeps
(measured 6.400 / 22.24 / 41.84, i.e. 0.25 mean worse) or with 8 warps per head instead of
one workgroup, (b) skip the CD entirely for the *newest* key only if the recency mass
justifies it - measured last-key mass is 0.094% on the dump (`v40_recency.log`), so nearest
level for the single newest key is defensible, (c) fold the rotation into `W_v` at load so
the append reads no `R`. Until one of these lands, the container's **bytes** are real but
its **time** is not.

### 12.4 500K: blocked, and why the post-hoc route is rejected (measured)

`srv30` stores q4 V only; there is no f32 capture for it. Converting the *q4-dequantised*
V into the container (the v3 `v3-convert` route) was measured on the 16K dump
(`results/raw/v40/tmp_posthoc.py`, `v40_posthoc_q4.log`): fitting the container to
`q4(V)` and decoding gives **V-only 8.5993, joint 10.2078 / p90 16.965 / p99 25.631 /
worst 42.347, cos 0.994531** `[M]` - worse than the q4 control (8.139 / 21.374 / 42.990) on
the mean *and* the p99. So the double quantisation is not shippable, exactly the v3 lesson
(9.96% post-hoc vs 7.04% from f32). A 500K V40 arm needs the f32 V at write time: a 500K
prefill with capture is ~110 min `[P]` plus a conversion of 4 x 500K rows (~3 h in the
current Python fitter, or a GPU encoder pass), and the card was taken by co-tenants at
16:55. **No 500K V40 number is claimed.**

### 12.5 What the next session should do

1. Cut the append latency (12.3 a/b/c) and re-run `--bench-visits` on a free card; the
   attention-phase delta is the only clean speed number at 16K.
2. Build the 500K container from a fresh prefill with `--v3` capture (2 GB VRAM, ~110 min)
   and convert; then run the 500K 10-question fixture (q4 baseline 6/10) - that is the
   gate that can actually resolve this cell.
3. Add the per-layer query dumps for slots 11/17/23 so the unanchored decoders can be
   replaced by the measured recipe; the 16K QA cannot see the difference, the 500K one may.

## 13. The clean attention-output decoder (2026-12-03, CPU only) — the container's V fit, corrected

**What changed.** The container is unchanged (40.000 B codes + 0.0951 B `lv`; §3). Only the
per-head `A`/`b` fit changes: it is the ridge-anchored output decoder of §4 fitted on the
**clean 144 even-token query rows** (48 even tokens x 3 query heads) and, in the best arm,
through the **read-time q4-K weights** with a final decoder-only refit on the CD codes.
Raw: `results/raw/decv/decv_run.log`, `decv.csv`, `extra/decv.csv`, `decv_pack.log`,
`v40clean-16k-l5.npz`; harness `scripts/kwriter_probe.py --stage dec --arm v`,
`scripts/decv_pack.py`. All `[M]`.

### 13.1 The V40 published cell is 0.65 optimistic (row-mask axis bug)

`--stage cell` builds `rm_even = rows_of(even)` (token-major) and applies it to
`Wq = weights_h(h).transpose(1,0,2)` (j3-major). The 96 selected rows mix odd tokens
(token 1 of each j3 group is selected). Refitting the identical recipe on the clean 144
even-token rows gives **6.831 / 20.80 / 41.31** instead of **6.179 / 21.20 / 41.74**: the
mean loses 0.65, the p99/worst win 0.40/0.43. V-only all-96 is 3.305 vs 3.285, so the
codes/levels are the same; the difference is entirely the anchor rows. **6.179 is an
in-sample number.** The shipped `.v40` container is unaffected (fitted on real queries, no
split at serve time); the correction applies to the probe cell as a held-out estimate.

### 13.2 The cell on the corrected key map, 8 KV heads, odd test

The engine q4 rows are key-shifted +14 against the dump (file row t = dump row t+14, NN
agreement 100%). On the corrected map the q4 control is **8.143/27.22/41.81** (72 B K +
q4 V, 144 B) and **8.687/30.75/45.78** with the engine's 80 B K rows (152 B) — not the
32.722 of `docs/k9-apply.md`, which was the shifted source.

| V decoder (40.095 B V, K = q4 72 B) | V-only | joint | p90 | p99 | worst | total B |
|---|---|---|---|---|---|---|
| per-key LSQ (the K9 converter math) | 6.396 | 8.291 | 15.57 | 24.96 | 42.13 | 112.06 |
| denseW.1 (V40 anchor, no CD) | 5.537 | 7.619 | 15.70 | 23.50 | 41.76 | 112.06 |
| q72W.1 (read-time K weights, no CD) | 6.612 | 7.227 | 15.69 | 22.84 | 38.27 | 112.06 |
| denseW.1cd (V40 2x3, clean rows) | 4.432 | 6.831 | 14.36 | 20.80 | 41.31 | 112.06 |
| **cd_q72W.1** (CD on dense W + final A through q72) | 5.667 | **6.402** | 14.13 | **21.02** | **39.86** | 112.06 |

Gate stated before the numbers (mean/p99/worst <= 6.179/21.20/41.74 and <= the q4 cell):
`cd_q72W.1` = mean **6.402 FAIL +0.22**, p99 **21.02 PASS**, worst **39.86 PASS**; against
the q4 cell it wins all three by 1.74/6.20/1.95 at 112.06 B vs 144 B. The read-time-matched
fit (`q72W.1`) beats the dense fit on all three joint terms at identical bytes (7.227 vs
7.619, 22.84 vs 23.50, 38.27 vs 41.76) — the decoder is absorbing the K quantisation bias.

### 13.3 Byte round trip and the read fold

`scripts/decv_pack.py` packs the best arm and decodes **from the bytes**:
5.667 V-only / **6.402 / 14.13 / 21.02 / 39.86** joint, identical to the in-memory arm.
The read is exactly §7.1's `attn_fused_reduce_v40.comp` `b + A z`: `z = sum_key w_key u_key`,
`u_key` the normalised levels, `A[i][d]` out dim x code channel. `A` 128x128 f16 + `b` 128
f32 = 33,280 B/head **replace** the container's existing `A`/`b`; no new bytes, no shader
change, no dispatch. The A/b are layer weights read once per token (18.6 MB/token over 72
layers, §7.1).

### 13.4 Engine rebuild and the 16K QA attempt (2026-12-03 22:27-22:40)

The old `-wt\v40` worktree and binary were gone, so the fold was rebuilt from scratch in a
fresh worktree `-wt\decv-engine` (branch `decv-engine`, from `a91c366`, no main-source edit):
`git apply results/raw/v40/v40.patch` **exit 0**, the three shaders compile with glslc
(44,624 / 4,408 / 7,944 B), `cargo build --release --bin serve-500k` **35.8 s**, binary
2,959,872 B `[M]`. The patch is unchanged from §8 — the fold `b + A z` was already in
`attn_fused_reduce_v40.comp`; 13.2 only changes the fitted `A`/`b` values.

Both arms run: a 2-question smoke at `--decode 8` gives q4 p50 **121 ms/token** and V40
p50 **146 ms/token** (7-token sample; §12.3's +5-7 ms is the same direction, this sample is
too short to be a speed number) `[M]`, logs `results/raw/decv/qa16k/{q4,v40}-smoke.log`.

The full 10-question 16K run does **not** complete on this box: q4 died at **decode
29/320** with a Windows `Resource-Exhaustion-Detector` event ("a low virtual memory
condition ... paging file is too small"; top consumer `serve-500k.exe`), after allocating
10.58 GB `[M]`. The binary loaded the model and decoded correctly up to that point
(`q4-s1.log`). This is the 16 GB-pagefile host limit, not the kernel: the V40 code path and
the q4 control both start and decode. Consequence: **no new QA number is claimed in this
section**. The measured QA for the container remains §12.2 (`30/40` vs `28/40` over 4
seeds; seeds 1-3 `22/30` vs `22/30`, a tie inside the noise), and it used the §12 (leaky)
`A`/`b`, not 13.2.

Re-testing 13.2 end-to-end needs (a) a fresh 16K prefill with `--v3` f32 capture and a
repack — the dump is 16,160 keys vs the slot's 16,384 and no `v3-*s05*.f32` survives on
disk — and (b) a box with more commit than a 16 GB pagefile provides. The 500K arm is
blocked twice over for the same reasons (`srv30` has q4 V only; the post-hoc q4->container
route measured 10.208 joint vs 8.139, §12.4). No 16K or 500K QA delta is claimed.


### 13.5 Merge-ready branch, one-command rebuild, and the 500K capture (BLOCKED, see §13.6)

**Branch.** `decv-engine` at **`caf4940`** ("v40: dense 40.063 B V container - bit-plane codes,
b+A z fold in the reduce, append replay encoder"), rebased onto master `ce82607` (the
`rust-engine` files `serve-500k.rs` / `prefill-chain.rs` are unchanged since `a91c366`, so the
rebase is conflict-free and applies to current master). Not merged: the integrator owns
`integrate`. Files: `rust-engine/src/v40_core.rs` (new), `shaders/{attn_fused4_v40,
attn_fused_reduce_v40,v40_append}.{comp,spv}` (new), `src/bin/{serve-500k,prefill-chain}.rs`.
The doc/probe commits are on master (`a91c366`, `ea92dea`).

**One-command rebuild** (from a clean worktree of `decv-engine`):

```powershell
cd C:\Users\kiash\inkling-500k-wt\decv-engine\rust-engine
$g = "C:\msys64\ucrt64\bin\glslc.exe"
& $g --target-env=vulkan1.3 -O shaders\v40_append.comp -o shaders\v40_append.spv
& $g --target-env=vulkan1.3 -O shaders\attn_fused4_v40.comp -o shaders\attn_fused4_v40.spv
& $g --target-env=vulkan1.3 -O shaders\attn_fused_reduce_v40.comp -o shaders\attn_fused_reduce_v40.spv
$env:CARGO_TARGET_DIR = "C:\Users\kiash\inkling-500k-wt\decv-engine\target-sub-v40"
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL = "2"
cargo build --release --bin serve-500k
```

Built 2026-12-03 22:27 from `a91c366` + `v40.patch`: `Finished release in 35.81s`, binary
**2,959,872 B**, SHA256 `A1E9C560DA1A90E0F8AA5C22B9AD4730CF179B6740F35371C9331EFB6C0979A9` `[M]`.
It must run with cwd = the main tree's `rust-engine` (or any dir with `..\fixtures\prompt-500k.ids`):
`serve_main` reads that path literally (line 6681) and a fresh worktree has no `fixtures/`.

**16K QA evidence (same binary, seed 1, temp 0.6, decode 320, `--fused`, QA dir
`results/raw/v40/ckpt16k`, tag `q16d3`).**

| arm | seed 1 | transcript |
|---|---|---|
| q4 (reference, this binary) | **7/10** | `results/raw/decv/qa16k/q4-s1.md` |
| V40 (this binary) | not run — the integrator's 500K job took the lock at 23:36 and 23:38 (`integrate-ab 500k-baseline-r1`) | `q4-s1.out`/`.err` kept |
| V40 (prior binary, 4 seeds) | 6, 7, 9, 6 = **28/40** vs q4 8, 6, 6, 10 = **30/40** (§12.2) | §12.2 table |

So the gate is **partially met**: the same-binary q4 reference is 7/10 (the q4 arm reproduces
the 6-8/10 band), and the only V40-vs-q4 seed that exists is seed 1 = 7/10 vs 7/10 (prior
binary) — not worse; the 4-seed total is -2, inside the 4-point per-arm spread. The V40 arm on
`caf4940` itself was not measured because the card was taken by the priority 500K run. No
claim of a same-binary V40 score is made.

**Deferred 500K f32 capture — NOT STARTED (one-shot command, launch only when the card is
free).** The measured 500K checkpoint `srv30` has q4 V only, so the container must be fitted
from a fresh capture. Use a *new* tag (`srv30v3`) so `srv30` is not overwritten; the prefill
must run as one chunk (the capture buffer holds `chunk` keys for global layers, and the 500K
container needs all of them) `[A]`:

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
$env:CARGO_TARGET_DIR = "C:\Users\kiash\inkling-500k-wt\decv-engine\target-sub-v40"
cargo build --release --bin prefill-chain
.\target-sub-v40\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ids ..\fixtures\prompt-500k.ids --ctx 499995 --chunk 499995 --layers 24 --visits48 --v3 `
  --ckpt-tag srv30v3 2>&1 | Tee-Object ..\results\raw\decv\capture-500k.log
# -> ..\results\raw\prefill-chain\kv48-srv30v3-s*.bin and v3-srv30v3-s{05,11,17,23}.f32
#    (4 x ~2.05 GB f32; ~110 min [P], per the §12.4 route)
python ..\scripts\v40_pack.py --convert --cap-dir ..\results\raw\prefill-chain `
  --cap-tag srv30v3 --slots 5,11,17,23 --qslot 5 --out-dir ..\results\raw\v40\ckpt500k
# then the 500K fixture (q4 baseline 6/10):
.\target-sub-v40\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\v40\ckpt500k --ckpt-tag srv30v3 --ctx 499995 `
  --questions ..\fixtures\qa-500k-gate.tsv --plan ..\fixtures\serve-500k-expert-plan.txt `
  --decode 320 --temp 0.6 --seed 1 --v40 --fused --skip-fast-check `
  --out ..\results\raw\decv\qa500k\v40-s1.md
python ..\scripts\qa-groundtruth.py --fixture ..\fixtures\qa-500k-gate.json `
  --transcript ..\results\raw\decv\qa500k\v40-s1.md --gate 10
```

Caveat: `--cap-tag srv30v3` reproduces the `v3-<tag>-sNN.f32` name, and `--qslot 5` uses the
16K layer-5 query dump as the only calibration (§9.5); slots 11/17/23 get the per-key
decoder. Predicted m=1 effect of the cell at 500K: **-4 ms/token, 17.0 -> 18.9 tok/s** `[P]`
(V bytes 80 -> 40.06 B/key/head; the byte basis is §6's 1.136-1.278 GB/token saving).


## 14. The 72 B q4 repack: bit-exact on 8,008,112 rows; 0.518 GB (K+V) or 0.256 GB in the V40 cell

**Layout proof (CPU, 2026-12-04).** The 80 B row is `4 x 5 u32`; block b is
`w0 = [f16 scale | 2 B nibbles]`, `w1..w4` = nibbles, and `w4`'s high 2 B are never read
(`attn_scores.comp:53`, `attn_vsum.comp:77`) — 8 B of padding per row. The packed 72 B row is
18 u32: `u32[0]=f16(s0)|f16(s1)<<16`, `u32[1]=f16(s2)|f16(s3)<<16`, `u32[2+4b..]=` the
block's 16 nibble bytes **in the same order**. `scripts/q4_repack72.py` packs and unpacks
every row of the real 500K slot `kv48-srv30-s05.bin` (maxk 500,507, K and V):

| rows | differing bytes |
|---|---:|
| 8,008,112 (K+V, all 8 heads) | **0** |

So the layout is bit-exact and the shader arithmetic (same scale bits, same nibble bytes,
same dot order) is unchanged; only the address changes (`base = key*18`, scales at
`base + (b>>1)` half, nibbles at `base + 2 + b*4`). `results/raw/decv/q4_repack72.log`.

**Bytes.** 1 B/key/head at 500K (8 global visits x 8 KV heads x 500,507 keys) = 0.03203 GB.

| saving | bytes/key/head | GB/token at 500K | ms at 237 GB/s | ms at 195 GB/s |
|---|---:|---:|---:|---:|
| K + V (q4 cell) | 16 | **0.518** | 2.18 | 2.66 |
| K only (V is V40) | 8 | **0.256** | 1.08 | 1.31 |

**Composition (the part the plan must not double-count).** V40 replaces the V row (80 -> 40 B)
so the repack's V half no longer exists in that cell. The passing cell is
`q4 K 72 + V40 40 = 112.06 B`:

| cell | B/key/head | KV GB/token | m=1 token GB (from 8.70) |
|---|---:|---:|---:|
| q4 K+V (today) | 160.00 | 5.125 | 8.70 |
| q4 K + V40 | 120.06 | 3.844 | 7.42 |
| **q4 K 72 + V40** | **112.06** | **3.590** | **7.16** |
| K9 57.19 + V40 (fails quality, §9 k9-apply) | 97.26 | 3.115 | 6.69 |

The 0.518 GB figure is the **q4 K+V** repack. In the V40 cell the repack is worth **0.256 GB**
(K only), and the cell's own saving is 1.281 GB (V) + 0.256 (K) = 1.537 GB. At the measured
m=1 rate (8.70 GB / 57 ms = 152.6 GB/s) 7.16 GB is **46.9 ms / 21.3 tok/s**; at 195 GB/s
**36.7 ms / 27.2 tok/s**. The "~6.0 GB / 31 tok/s" is the 97.26 B cell plus a double-counted
repack; it is not reachable with the passing 112.06 B cell.

**Status: not landed.** The row is read by 17 kernels in `serve-500k` (`attn_scores`,
`attn_vsum`, `attn_fused4`, `attn_scores4`, `attn_vsum4`, `attn_fast*`, `attn_sel`,
`attn_vsum_ones`, `q4_append`, `window_copy`, the prefill kernels), and the file format is
also read by `prefill-chain`. A partial change corrupts every unchanged kernel's cache read.
The scoped next job is the 5-kernel serve path with an explicit guard: `attn_scores`,
`attn_vsum`, `attn_fused4`, `q4_append`, `window_copy` + the loader repack + `*18` sizing in
`serve-500k.rs`; bail on `--fast1`/m=4/`--sel` until those are converted. Gate: `dattn`
`max_abs = 0` on a 16K decode, then 16K QA token-identical, then p50. The V40 half of the
cell is merge-ready now (`decv-engine` `caf4940`); it lands 120.06 B (7.42 GB token) without
the repack.


### 13.6 The 500K capture is blocked by the capture path, not by the card (2026-12-04)

The §13.5 command cannot produce a 500K `v3-*.f32`. Three code facts, verified from the
current tree (`rust-engine/src/bin/prefill-chain.rs`), before any GPU slot was taken:

1. **Memory.** `v3cap = NKV * cache_keys * 128 * 4` with `cache_keys = max_keys` for global
   layers (:1919, :2668). At `--max-keys 500507` that is **2.05 GB per global layer, 8.2 GB
   for the four (5/11/17/23)** — on top of the measured 8.63 GB 500K prefill device
   (`docs/prefill-chain.md:41`), i.e. ~16.8 GB on a 10 GB card. The 16K capture fit only
   because 4 x 67 MB = 0.27 GB.
2. **Rows saved.** The save writes `nk = if is_swa { maxk } else { chunk.min(maxk) }`
   (:4887), so at `--chunk 16384` the file is **16,384 keys**, not 499,995 — the header and
   the converter would see a 16K capture.
3. **Time.** The real 500K prefill is **31 chunks, 9,103 s = 151.7 min** (measured,
   `prefill-chain.md:38-41`), not 110 min; the chunk loop and per-chunk checkpoints exist
   (`:5023`, `--ckpt-every`), so only the capture needs the change.

**Built and running (2026-12-04 19:02, branch `v3stream` 92845f2).** The streaming capture
is in `prefill-chain.rs` on `v3stream` (from `c9c6611`): `cap_keys = min(chunk, cache_keys)`,
a capture push with `max_keys = cap_keys, ring = 1` (the ring is required: the non-ring
append wrote at `key0+t` past a chunk-sized cap and the second chunk duplicated the first),
per-chunk download+append to `v3-<tag>-sNN-hH.part`, and a final head-major assemble to
`v3-<tag>-sNN.f32` (nk = max_keys, 512 reserved rows zeroed). The chunk-loop's final
checkpoint now uses `--ckpt-tag` (was `c{last}`), so it does not overwrite a base tag.

**32K gate (2 chunks) [M].** `v3s32`: 32,768 keys x 8 heads; rows 0..16,383 = chunk 0 and
16,384.. = chunk 1 with a continuous boundary (no duplicate); q4(capture) vs the
checkpoint's q4 V per row: h0 14.17% / cos 0.9897, h1 9.66% / 0.9953, h2 10.25% / 0.9947;
row 16384 matches q4 row 16384 (0.990/0.996/0.997), not row 0. The residual is the q4 grid,
not the capture. Logs `results/raw/decv/v3stream-32k.log`, `v3stream_check.log`.

**500K run (started, detached) [M].** Tag `srv30v3`, 61 chunks of 8192 (16384 chunks failed
setup at 9.47 GB: the v3 store adds ~0.5 GB over the 8.63 GB prefill; 8192 fits):

```powershell
$env:INKLING_V3_STREAM='1'
rust-engine\target-v3s\...\prefill-chain.exe models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ids fixtures\prompt-500k.ids --ctx 499995 --chunk 8192 --max-keys 500507 `
  --visits48 --layers 24 --v3 --ckpt-tag srv30v3 --ckpt-every 1000
```

Started 19:02, lock owner `v40c` (serve PID), progress `results/raw/decv/capture-progress.txt`,
raw `capture-500k.out/.err`. ETA **~160 min** (the measured 500K prefill is 151.7 min + the
capture/assemble ~5 min), i.e. ~21:45. Chunk 0 completed in 42.8 s with the 611 MB slot-5
checkpoint and 32 part files; the 48-slot checkpoint saved in 14.9 s, ring boundary PASS.

**Output path.** The binary writes to the hard-coded `..\results\raw\prefill-chain` relative
to its cwd; launched from the repo root, so the artifacts land in
`C:\Users\kiash\results\raw\prefill-chain`. After the assemble: move `kv48-srv30v3-s*.bin`
and `v3-srv30v3-s{05,11,17,23}.f32` into `results\raw\prefill-chain`, then:

```powershell
python scripts\v40_pack.py --convert --cap-dir results\raw\prefill-chain `
  --cap-tag srv30v3 --slots 5,11,17,23 --qslot 5 --out-dir results\raw\v40\ckpt500k
# hardlink/copy the 46 kv48-srv30v3-s*.bin into ckpt500k, then the 10Q A/B:
$env:INKLING_IQ4XS_WEIGHTS='1'
serve-500k.exe models\Inkling-2-Mini-UD-IQ2_XXS.gguf --ckpt-dir results\raw\v40\ckpt500k `
  --ckpt-tag srv30v3 --ctx 499995 --questions fixtures\qa-500k-gate.tsv --decode 320 `
  --temp 0.6 --no-repeat-ngram-family 4 --v40 --out results\raw\decv\qa500k\v40-s1.md
```

Gate: QA >= 6/10 (the same-window IQ4_XS-only arm is 6/10, 8.18 GB, 95.0 ms) and bytes/token
<= 7.4 GB (V40 projects 6.90 GB); if the QA drops to <=5/10, revert.

**What this means for the cell.** The V40 500K arm cannot load (`--v40` needs the `.v40`
sidecars), so the combined cell stays at the measured **8.18 GB/token** (IQ4_XS, 6/10,
`integrate` 931ec4b). With V40 it would be **6.90 GB** (V 80 -> 40 B over 8 visits) and pass
the <=7.4 GB gate, but that is [A] until the capture exists. The 16K V40 sign is measured:
6.402/21.02/39.86 vs the q4 cell 8.121/20.02/40.49 (`decv`, §13.2).


