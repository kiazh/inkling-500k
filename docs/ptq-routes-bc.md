# Routes B and C from the Q8_0 source: bytes, kernels, gate

Date: 2026-12-03. **CPU only.** No Vulkan binary, no `serve-500k`, no `cargo build`;
the GPU was held for the whole session. New artifacts: `scripts/ptq_routes.py` and
`results/raw/ptq-routes/` (`summary.txt`, `verify.txt`, `groups.tsv`, `byte-table-*.tsv`).
Tags: **[M]** measured, **[A]** arithmetic from measured bytes, **[P]** projection,
**[L]** literature.

Inputs on disk, unchanged:

| role | path | bytes | contents |
|---|---|---:|---|
| 8.5-bit source | `models/Inkling-2-Mini-Unbound-v3-Q8_0.gguf` | 27,820,099,264 | 704 tensors, 26.070B params, 8.533 bpw (25.90 GiB) |
| imatrix | `models/imatrix-Inkling-2-Mini.gguf` | 90,752,032 | 1568 tensors (`.in_sum`, `.in_sum2`, `.counts` per weight) |
| shipped baseline | `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` | 8,486,237,632 | 744 tensors, 26.070B params, 8.474 GB payload, 2.60 bpw |
| route B donor | `results/raw/ptq-build/donor-B.gguf` | 456,875,040 | 121 tensors: 120 IQ3_S + 1 IQ3_XXS |
| route C donor | `results/raw/ptq-build/donor-C.gguf` | 421,485,600 | 121 tensors: 49 IQ3_XXS + 48 IQ2_S + 24 IQ3_S |

The two 8 GB route files (`models/inkling-ptqB.gguf`, `models/inkling-ptqC.gguf`) were
deleted after measurement to reclaim 32 GB; the donors above are the exact quantized
subsets that were spliced into them, so the tensor table is still recoverable byte for
byte. `scripts/ptq_routes.py` does that and checks it against the census JSON that was
taken on the full files before deletion: **32/32 fields PASS, to the byte** (`verify.txt`).

## 0. Verdict

| | claimed | built | PPL (4K) | gate +3% | engine (120 attention matmuls) |
|---|---:|---:|---:|---|---|
| **B** attn IQ3_S + head IQ3_XXS + F16 ctrl | 1.887 | **1.921** | 9.4716 | **+3.39% FAIL** | **0/120 loadable**: all IQ3_S, a format the engine does not have; plus a new head kernel |
| **C** attn IQ3_XXS + F16 ctrl (head IQ4_XS) | 1.890 | **1.919** | 9.4884 | **+3.57% FAIL** | **48/120**: gate+v are IQ3_XXS (wired), q+k are IQ2_S and output is IQ3_S — neither is wired for a dense attention matrix; head untouched, so no head kernel |
| C-u attn uniformly IQ3_XXS + F16 ctrl | 1.931 | not built | not run | expected FAIL | **120/120**: the only sub-2.0 arm that needs no new attention kernel |
| C' attn IQ3_XXS + head IQ3_XXS + F16 ctrl | 1.850 | 1.850 | 9.6470 | +5.30% FAIL | 48/120 + new head kernel |

Both routes fail the +3% gate. B misses by 0.39 points and is the more expensive of the
two to run; C misses by 0.57 points, keeps the head, and gets IQ3_XXS onto half of its
attention matmuls. Neither can be loaded by the engine as built: B is 100% IQ3_S and C
splits 48 IQ3_XXS / 48 IQ2_S / 24 IQ3_S, and IQ2_S exists only on the expert GEMM path
while IQ3_S does not exist at all. The only sub-2.0 arm that needs no new attention
kernel is a *uniform* IQ3_XXS rebuild at **1.931 GB/token**, which is 12 MB larger than
C and still fails PPL. The measured next route is **An + top-6 at 1.886 GB/token,
+2.87%** (§4.1), which passes +3% and is *under* the 1.9 GB target — with the caveat that
top-6 is a new router kernel and no arm on this page has had the 16K QA.

The 1.887/1.890 numbers are not wrong arithmetic; they are arithmetic about a different
object. They apply 3.44/3.06 bpw to **all** of the attention term, including 27.4 MB of
norms, clips, convolutions, relative-position and sink vectors that no quantizer touches
and that sit at 9.06 bpw. That single omission is worth **+0.036 GB/token** on B and
**+0.039** on C before C's recipe gives back 0.012 — which is the whole gap to the built
files (§1.4).

## 1. The byte model

Same visit model as `scripts/ptq_census.py`, which produced the Dec 3 census:
`loop.start=6`, `loop.end=18`, `loop.count=3`, so `blk.6..17` are read 3x per token and
every other block once; experts read 8 of 128 per visit; `output.weight` read once;
`token_embd.weight` is not read at decode. GB are decimal (1e9), as in the census.

Per-tensor bytes come from the GGUF type table (`F32` 4 B, `F16` 2 B, `Q8_0` 34 B/32,
`IQ3_XXS` 98 B/256 = 3.0625 bpw, `IQ3_S` 110 B/256 = 3.4375 bpw, `IQ4_XS` 136 B/256 =
4.25 bpw). The full 744-row table for every arm is
`results/raw/ptq-routes/byte-table-<arm>.tsv`; the group roll-up is `groups.tsv`.

### 1.1 Baseline, and where the 2.811 GB sits [M]

| term | params B | store GB | bpw | GB/token | share | ms @140 GB/s |
|---|---:|---:|---:|---:|---:|---:|
| attention | 0.647 | 0.587 | 7.26 | **1.244** | 44.3% | 8.89 |
| loop control | 0.028 | 0.114 | 32.00 | **0.341** | 12.1% | 2.44 |
| dense FFN | 0.007 | 0.030 | 32.00 | 0.059 | 2.1% | 0.42 |
| experts | 24.461 | 7.251 | 2.37 | **0.920** | 32.7% | 6.57 |
| head (`output.weight`) | 0.463 | 0.492 | 4.25 | 0.246 | 8.8% | 1.76 |
| other | 0.000 | 0.000 | 32.00 | 0.000 | 0.0% | 0.00 |
| **total** | **26.070** | **8.474** | **2.60** | **2.811** | | **20.08** |

(store includes `token_embd` 0.246 GB in the head row; it is not read, which is why the
head row is 0.492 store and 0.246 per token.)

The group split is the useful one, because it separates what can be requantized from
what cannot:

| group | store GB | GB/token | notes |
|---|---:|---:|---|
| attention matmuls (120) | 0.560 | 1.187 | 24 layers x 5 (`q,k,v,output,gate`) |
| attention vectors (255) | 0.027 | 0.057 | norms, clips, convs, `rel`, `rel_bias`, `sink_proj`, `res_query` — **9.06 bpw, untouched by any quantizer** |
| `output.weight` | 0.246 | 0.246 | IQ4_XS |
| `token_embd` | 0.246 | 0 | not read |
| loop control (144) | 0.114 | 0.340 | F32, read 3x |
| loop msg query (12) | 0.000 | 0.001 | |
| dense FFN (96) | 0.030 | 0.059 | F32 |
| experts | 7.251 | 0.920 | 8/128 x 48 visits |

The 120 matmuls are **not uniform today**: 60 read once (0.247 GB store, 6.34 bpw) and
60 read three times (0.313 GB store, 8.05 bpw). That asymmetry is why the baseline
attention averages 2.117 visits per byte and a uniformly requantized attention averages
exactly 2.000 — the 3x layers start 27% heavier and lose it when everything becomes one
type. It is also why the loop layers cost 3x as many bytes to upgrade and return 3x the
error reduction: the rate-distortion trade is scale-invariant to first order, so a
"keep the loop at higher precision" allocation has no free win. (Arithmetic: 1 bit on
the loop half = 0.117 GB/token, 1 bit on the outer half = 0.039 GB/token; the error
reduction is also 3x vs 1x.)

### 1.2 Route B — attention IQ3_S + head IQ3_XXS + F16 control [M]

| term | params B | store GB | bpw | GB/token | delta vs base |
|---|---:|---:|---:|---:|---:|
| attention | 0.647 | 0.295 | 3.65 | **0.592** | -0.652 |
| loop control | 0.028 | 0.057 | 16.06 | **0.171** | -0.170 |
| dense FFN | 0.007 | 0.030 | 32.00 | 0.059 | 0 |
| experts | 24.461 | 7.251 | 2.37 | **0.920** | 0 |
| head | 0.463 | 0.423 | 3.66 | **0.177** | -0.069 |
| **total** | | **8.056** | **2.47** | **1.921** | **-0.890 (-31.7%)** |

Attention by type inside B: IQ3_S 267.6 MB (0.623B params), Q8_0 12.2, Q6_K 5.1,
F32 4.2, BF16 3.8, Q4_K 1.5, Q5_K 0.6 MB. The donor came out **exactly uniform** — 120
IQ3_S + the IQ3_XXS head — so B's nominal and actual byte models are identical to the
byte (1.920539264 GB/token both ways).

Group view: `attn_matmul` 0.268 store / 0.535 per token; `attn_vec` 0.027 / 0.057;
`head_out` 0.177 / 0.177.

### 1.3 Route C — attention IQ3_XXS + F16 control, head untouched [M]

This is the task's C (`docs/ptq-2026.md` row 4). The donor is **not** uniform IQ3_XXS:
`llama-quantize -t IQ3_XXS` emitted **gate+v IQ3_XXS (48), q+k IQ2_S (48), output
IQ3_S (24)**, i.e. the recipe a user actually gets. The engine implication is in §2: two
of those three types are not wired for a dense attention matrix.

| term | params B | store GB | bpw | GB/token | delta vs base |
|---|---:|---:|---:|---:|---:|
| attention | 0.647 | 0.260 | **3.21** | **0.522** | -0.722 |
| loop control | 0.028 | 0.057 | 16.06 | **0.171** | -0.170 |
| dense FFN | 0.007 | 0.030 | 32.00 | 0.059 | 0 |
| experts | 24.461 | 7.251 | 2.37 | **0.920** | 0 |
| head | 0.463 | 0.492 | 4.25 | **0.246** | 0 |
| **total** | | **8.090** | **2.48** | **1.919** | **-0.892 (-31.7%)** |

Attention by type: IQ3_XXS 86.7 MB (0.226B params), IQ3_S 73.0 MB (0.170B), IQ2_S
72.5 MB (0.226B), then the 27.4 MB of vectors. Effective 3.017 bpw — 0.046 bpw below
nominal IQ3_XXS, which is worth 0.012 GB/token and is why C lands 0.012 under the
uniform model.

For completeness, the file `ptq-build` built (`C'`, head also IQ3_XXS) is **1.850**
GB/token, 8.021 GB store: the same attention plus the 0.069 GB head cut.

**C-u, the runnable variant** (not built, arithmetic from the same table): attention
uniformly IQ3_XXS at 3.0625 bpw, head untouched, F16 control —

| term | store GB | bpw | GB/token |
|---|---:|---:|---:|
| attention (matmuls IQ3_XXS + 255 vectors) | 0.266 | 3.29 | 0.534 |
| loop control F16 | 0.057 | 16.06 | 0.171 |
| dense FFN | 0.030 | 32.00 | 0.059 |
| experts | 7.251 | 2.37 | 0.920 |
| head IQ4_XS | 0.492 | 4.25 | 0.246 |
| **total** | **8.096** | **2.48** | **1.931** |

It is 12 MB larger than C and 120/120 loadable (§2). Its PPL is not measured; it has
1.5% more attention bits than the recipe C, so it should be at or slightly better than
Cn's +3.57%, which is still a fail. It exists to price "runnable" against "smallest".

**Correction to `docs/ptq-build.md` §0.** Its parenthetical "0.264 GB IQ3_XXS + 0.073 GB
IQ3_S + 0.073 GB IQ2_S" sums to 0.410 GB, which cannot be part of a 0.260 GB attention
term. The measured donor split is **0.0867 + 0.0730 + 0.0725 = 0.2322 GB** (plus the
27.4 MB of vectors = 0.2596). The 3.017 effective bpw conclusion in that sentence is
right; the three sizes are not.

### 1.4 Why 1.887 and 1.890 are 34 and 29 MB light [A]

`docs/ptq-2026.md` computes attention as `params x bpw/8 x 2.0 visits` over the whole
0.647B-parameter attention term. Reproduced exactly:

| arm | attn term | loop | ffn | experts | head | total | quoted |
|---|---:|---:|---:|---:|---:|---:|---:|
| B | 0.647 x 3.4375/8 x 2 = 0.556 | 0.171 | 0.059 | 0.920 | 0.177 | **1.884** | 1.887 |
| C | 0.647 x 3.0625/8 x 2 = 0.495 | 0.171 | 0.059 | 0.920 | 0.246 | **1.892** | 1.890 |

The flat 2.0 visits is *correct* for a uniformly requantized attention (§1.1), so the
entire gap is the vector term: the model prices 0.024B parameters of Q8_0/Q6_K/F32/BF16
norms, clips and convolutions at 3.44 or 3.06 bpw when they stay at 9.06. That term alone
is **+0.036 GB/token on B and +0.039 on C**. The built gaps are 0.034 and 0.029 because
the quoted numbers round and, on C, the recipe gives back 0.012 by being cheaper than
nominal IQ3_XXS. That is 0.25-0.28 ms at 140 GB/s, and it is the difference between
"1.887, under target" and "1.921, over target".

### 1.5 Verification [M]

`python scripts/ptq_routes.py --baseline models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
  --donor B=results/raw/ptq-build/donor-B.gguf --donor C=results/raw/ptq-build/donor-C.gguf \
  --census B=.../census-inkling-ptqB.json --census C=.../census-inkling-ptqC.json \
  --out results/raw/ptq-routes`

checks the reconstructed table against the census JSON for both arms: store GB, GB/token,
params, and all six terms, 16 fields per arm. **All 32 PASS at 1e-9** (`verify.txt`).
The splice itself was verified separately in `results/raw/ptq-build/splice-verify.txt`:
experts (one of each stored type), `token_embd` and a norm are sha256-identical, so the
route files differ from the baseline only in the three intended groups.

## 2. What the engine supports, and what it does not

Read from `rust-engine` at this date; every claim has a file:line.

| group | format | `gguf.rs` type table | `load_quant_mat` | prefill GEMM | m=1 GEMV | head |
|---|---|---|---|---|---|---|
| attention C-u | IQ3_XXS 18 | yes `gguf.rs:252` | yes `prefill-chain.rs:983` | `prefill_gemm_iq3xxs.spv` | `iq3xxs_gemv.spv`, `serve-500k.rs:2202` | — |
| attention C (q,k) | IQ2_S 22 | yes `:254` | yes `:987` | `prefill_gemm_iq2s.spv` (**expert path only**) | **absent** from `dense_mat` | — |
| attention B / C (output) | IQ3_S 21 | **absent** `gguf.rs:242-261` | absent | absent | absent | — |
| attention An | IQ4_XS 23 | yes `gguf.rs:255` | **absent** `:972` | **absent** | shader exists, **not in `dense_mat`** | — |
| head B / C' | IQ3_XXS 18 | yes | n/a (raw) | n/a | n/a | **`iq4xs_head2/3` only, `serve-500k.rs:3303`** |
| loop control | F16 1 | yes `gguf.rs:245` | `read_f32` rejects, `prefill-chain.rs:919-923` | absent | **no `f16_gemv.spv`** | — |

Three consequences that change the ship order:

1. **IQ3_XXS is fully wired end to end, and live.** Three attention tensors of the
   shipped file (`blk.20/21/22.attn_q.weight`, 8.13 MB) are already IQ3_XXS and run
   through this path today. A *uniform* IQ3_XXS attention (C-u, 1.931 GB/token) is one
   tensor swap plus the F16 control GEMV.
2. **The recipe C actually got is only half wired.** `gate` and `v` are IQ3_XXS (48/120,
   fine), but `q` and `k` are **IQ2_S** and `output` is **IQ3_S**. IQ2_S exists only on
   the expert GEMM (`prefill-chain.rs:1370`, `ExpGemm::new5`); the dense path has no
   `MatGpu` arm (`:1039-1047` hits `unreachable!()`) and no GEMV stride arm
   (`serve-500k.rs:2203` bails). So 72 of C's 120 attention matmuls do not load.
3. **Route B needs a new weight format.** IQ3_S is not in `type_layout`, so
   `Gguf::read_tensor` -> `tensor_bytes` fails with `unknown ggml type 21` before any
   kernel is reached (`gguf.rs:341-348`). It is a 512-entry grid, a 4-bit scale plane (`block_iq3_s`
   = `d:f16, qs[64], qh[8], signs[32], scales[4]` = 110 B, `ggml-vulkan/.../types.glsl:1660`),
   a new repack, a new GEMV and a new prefill GEMM. The 256-entry `IQ3XXS_GRID` in
   `src/bin/iq3_table.rs` is not reusable. 0/120 of B's attention matmuls load.
4. **B and C' cut the head, and the head has no IQ3_XXS kernel.** `output.weight` is
   read raw into a buffer and dispatched to `h.p_head` with `n_blocks: 9` — the IQ4_XS
   head (`serve-500k.rs:3303`, `HEAD2_SPV`/`HEAD3_SPV`). A 3.06-bpw head needs a new
   head kernel or a generic 201,024-row GEMV. Since the head is the worst trade in the
   budget (+1.64% for 0.069 GB, `ptq-build` §4), the right move is to **drop the head
   cut**, which drops this work with it. That is why Cn (1.919, +3.57%) and Bn (1.989,
   +1.78%) matter more than B and C.

## 3. The smallest patch

### 3.1 F16 loop control — 0.170 GB/token for +0.05% PPL [M]

PPL already measured on the built F16 file: 9.1656 vs 9.1612 = **+0.05%**
(`results/raw/ptq-build/ppl-4k-F16.log`). It loads and runs in llama.cpp; it does not
load in this engine at all.

**P0, load-only (3 lines, 0 bytes saved).** `read_f32` (`prefill-chain.rs:919-923`) bails
on `ggml_type != 0`. Accept type 1 and convert `f16 -> f32` on the host; the existing
F32 Mat, `f32_gemv` and `prefill_gemm_f32` then work unchanged. This is the prerequisite
for *any* F16-control route to run, and it costs nothing but buys nothing: the VRAM
buffer is still 4 bytes per weight, so the 0.170 GB is not banked.

**P1, the byte win (what the route actually needs).**

1. `rust-engine/shaders/f16_gemv.comp` — new, 30 lines. Copy `bf16_gemv.comp`: same
   `[W:uint, X:float, Y:float]` binding, same `n_rows/n_cols` push, same 64-thread
   reduction. Replace the bf16 shift with
   `unpackHalf2x16(w[row*nw + (c>>1)])[c&1]`. `bf16_gemv.comp` is the exact template and
   already proves the half-pair layout works on this driver. Compile:
   `glslc -fshader-stage=compute shaders/f16_gemv.comp -o shaders/f16_gemv.spv`.
2. `serve-500k.rs:47` — `const F16_GEMV_SPV: &[u8] = include_bytes!("../../shaders/f16_gemv.spv");`
3. `serve-500k.rs:2203` (and the fast-path twin at `:2214`) — one arm before the F32
   test: `else if row == k as u64 * 2 { (F16_GEMV_SPV, k / 2, 1) }`. `second = k/2`
   because the push counts 32-value blocks and a block is 32 halves = 64 B = 16 words.
4. `prefill-chain.rs:972-991` (`load_quant_mat`) — `1 => (k * 2, raw.clone())`, and
   `Mat { ty: 1, .. }`.
5. `prefill-chain.rs:1039-1047` (`MatGpu::new`) — `TYPE_F16 => GEMM_F16_SPV`, plus a
   `TYPE_F16` dequant branch in `shaders/prefill_gemm.comp` (2 halves per word, 32-value
   group, same structure as `TYPE_F32`). Prefill is m=64 and must keep working; this is
   the only part of the patch that touches a second shader.
6. `prefill-chain.rs:1230-1250` (`load_loop`) — the control is read as 64x4608 and split
   into two 64x2304 (`down_cur`, `down_msg`). Add an F16 branch that slices the raw bytes
   at `2304*2` per row instead of `2304*4`, and keep the F32 path when
   `t.ggml_type == 0`. The split is row-aligned and 2304 is even, so no re-packing.

Files touched: 2 shaders (one new, one branch), 4 match arms, 1 loader function. No
change to the token graph, the bank, the KV path or any expert kernel. This is the whole
minimum for Cn/Bn/An and it is worth 1.22 ms on its own.

### 3.2 Attention GEMV

- **C-u (uniform IQ3_XXS): none.** IQ3_XXS is loaded, packed (98 -> 100 B repack,
  `repack_iq3`), uploads its 256-entry grid and 128 sign bytes (`MatGpu::new:1050-1059`),
  and dispatches through `dense_mat` with 5 bindings. Nothing to write. This is the only
  sub-2.0 arm that is one tensor swap away from running.
- **C as built: half of it is missing.** Only `gate` and `v` (48/120) are IQ3_XXS. The
  `q` and `k` matrices are **IQ2_S**, which the engine supports only on the expert path:
  `load_quant_mat:987` and `ExpGemm::new5(..., GEMM_IQ2S_SPV, ...)` at `:1370` exist, but
  `MatGpu::new:1039-1047` has no `TYPE_IQ2S` arm (it hits `unreachable!()`) and
  `dense_mat:2203` has no 84-byte-stride branch (it bails). The `output` matrices are
  **IQ3_S**, below. To run C as built you need IQ2_S *and* IQ3_S on the dense path: about
  30 lines for IQ2_S (reuse `prefill_gemm_iq2s.spv`, add the GEMV stride arm) and the full
  IQ3_S project. Rebuilding the same cut as uniform IQ3_XXS costs 0.012 GB/token
  (1.919 -> 1.931, +0.09 ms) and needs **zero** attention work. That is the right trade.
- **B: IQ3_S, a new format.** `type_layout` +1 line; `load_quant_mat` +1 arm; a new
  `iq3s_table.rs` (512 x u32 grid = 2 KiB, plus the 4-bit scale decode); a new
  `iq3s_gemv.comp` (the dequant differs: scales are `d*(1 + 2*(scales[ib/2]&0xf))` and
  there is a separate `qh` plane, so the IQ3_XXS kernel cannot be parameterised into it);
  a `prefill_gemm_iq3s.spv`; and two dispatch arms. Estimate 2-3 days, and it buys a
  route that fails the gate. **Do not build it for B.** Build it only if Bn (which needs
  the same kernel) is the chosen route.
- **An: IQ4_XS, wiring only.** The decoder exists and is bit-exact in the head
  (`shaders/iq4xs_gemv.comp`, `_fast`, `_warp*`), and `gguf.rs:255` already accepts the
  type. Missing: `load_quant_mat` arm (`23 => (k/256*136, raw.clone())`), a `dense_mat`
  arm (`row == (k as u64/256)*136`, `second = k/256`, `rows_per_wg = 7` — the kernel's
  own `ROWS_PER_WG`), and a prefill GEMM for IQ4_XS (there is none — `prefill_gemm_*.spv`
  covers q4/q8/q4k/q5k/q6k/iq1s/iq2*/iq3xxs/nvfp4/q2_0 only). About one day, and it is
  the cheapest route on the quality-per-byte frontier.

### 3.3 Why the engine work is worth less than it looks

At 140 GB/s the full F16-control saving is 1.22 ms on a 78 ms token. C-family attention
is 6.37 ms (C) to 6.86 ms (C'), but the built C fails PPL by 0.57 points and its recipe is
only half loadable. An's 4.97 ms is real and passes at +0.85%. So the correct order is:
F16 control (free), then An (1 day, +0.85%), then top-6 if the +3% gate is the binding
one. IQ3_S is deferred until something needs Bn.

## 4. The gate

### 4.1 What was measured, and on what

`build/b12810-cpu-quant/llama-perplexity.exe -m <file> -f fixtures/prompt-32k.txt
-c 4096 --chunks 1 -t 2` — one 4096-token chunk, identical token sequence for every arm,
so the paired delta is much tighter than the +/- column. Baseline 9.1612. Raw:
`results/raw/ptq-build/ppl.tsv` and `ppl-4k-*.log`.

| arm | attn (eff bpw) | head | GB/token | 4K PPL | delta | +3% | +2% |
|---|---|---:|---:|---:|---:|---|---|
| baseline | 7.26 | 4.25 | 2.811 | 9.1612 | — | — | — |
| F16 loop only | 7.26 | 4.25 | 2.641 | 9.1656 | **+0.05%** | pass | pass |
| An | 4.43 | 4.25 | 2.116 | 9.2392 | **+0.85%** | pass | pass |
| H (head only) | 7.26 | 3.06 | 2.572 | 9.3109 | +1.64% | pass | pass |
| **Bn** | 3.65 | 4.25 | 1.989 | 9.3245 | **+1.78%** | pass | pass |
| A | 4.43 | 3.06 | 2.047 | 9.3972 | +2.58% | pass | fail |
| **An + top-6** | 4.43 | 4.25 | **1.886** | 9.4245 | **+2.87%** | **pass** | fail |
| **Bn + top-6** | 3.65 | 4.25 | 1.759 | 9.4270 | +2.90% | pass | fail |
| **B** | 3.65 | 3.06 | 1.921 | 9.4716 | **+3.39%** | **FAIL** | fail |
| **Cn (= task C)** | 3.21 | 4.25 | 1.919 | 9.4884 | **+3.57%** | **FAIL** | fail |
| **C' (built C)** | 3.21 | 3.06 | 1.850 | 9.6470 | **+5.30%** | **FAIL** | fail |

The two changes are additive to first order: head 4.25 -> 3.06 = +1.64%, attention
7.26 -> 3.21 = +3.57%, both = +5.30% against 5.21 predicted. Attention-only costs are
+0.85% at 4.43 and +1.78% at 3.65. Top-6 costs +1.10% on Bn and +2.01% on An — it hurts
more when attention is sharper, which is why the 1.886 arm is An+top-6 and not Bn+top-6.

### 4.2 The 32K gate cannot run on this box [M]

`llama-perplexity` allocates `n_ctx x n_vocab x 4` for logits: 3.3 GB at 4K, 13.2 GB at
16K, **26.3 GB at 32K** against a 16 GB box. Both 32K attempts died 7 s after
tokenization with no OOM message (`ppl-32k-base.log`, `ppl-32k-Bn.log`), and 8K died 521 s
in. At this vocabulary the only reliable context is 4K. This does not soften the B/C
verdict — they fail at 4K, and the gate is conjunctive — but it means no arm here has a
long-context PPL.

### 4.3 The 16K QA gate: stated, not run

The gate is the project's standard one (`docs/plan-50.md` §Gates): **>=9/10 at the fixed
seed**, `fixtures/qa-gt16k.json`, decode 320, `--think-budget 32`, `--temp 0.6`,
`--top-p 1.0`, served from `rust-engine/target-serve/release/serve-500k.exe` with
`fixtures/serve-500k-expert-plan.txt` (`scripts/qa-d1.ps1:33-36`). The 10/10 is treated
as a D1-build property; 9/10 is the reference.

**No arm in this document has been QA'd.** The GPU was held for this session, and B/C
fail PPL first, so QA would be wasted on them. For the routes that pass PPL (An, Bn,
An+top6) QA is the *next* gate and it is the one that has killed every previous weight
change that looked good on reconstruction — WHT improved every error metric and lost 3
QA points. PPL passing is necessary, not sufficient; a route ships only after 9/10.

## 5. Projected time

### 5.1 Weight term at the measured plateau [A]

140 GB/s is the measured cold read plateau, 139.5-141.4 GB/s for every read-only pattern
over >=180 MB (`docs/weight-path.md` §5.5). The plan's own baseline uses the same
convention (2.811 GB = 20.08 ms).

| arm | GB/token | ms | saved vs 2.811 | tok/s ceiling (weights only) |
|---|---:|---:|---:|---:|
| baseline | 2.811 | 20.08 | — | 49.8 |
| F16 control | 2.641 | 18.86 | 1.22 | 53.0 |
| An | 2.116 | 15.11 | 4.97 | 66.3 |
| **B nominal (plan)** | **1.887** | **13.48** | **6.60** | **74.2** |
| **B built** | **1.921** | **13.72** | **6.36** | **72.9** |
| C built (task C) | **1.919** | **13.70** | **6.37** | **73.0** |
| C-u (uniform IQ3_XXS) | 1.931 | 13.79 | 6.29 | 72.5 |
| C' built (head cut) | 1.850 | 13.21 | 6.86 | 75.7 |
| An + top-6 | 1.886 | 13.47 | 6.61 | 74.2 |

So the quoted "2.811 -> 1.887 = 6.6 ms" is right *for the plan number*, and the file that
was actually built gives **6.36 ms** (B) and **6.37 ms** (C). The 0.24 ms difference is
the attention-vector omission of §1.4.

### 5.2 Token projection [P]

The 500K token is 78 ms sustained (67-68 ms cool-state) with 20.08 ms of weights in it
(`docs/plan-50.md`). Substituting the weight term and holding every other term fixed:

| state | token now | B | C (task) | An | An+top6 |
|---|---:|---:|---:|---:|---:|
| 78 ms sustained | 78.0 | **71.6 ms / 14.0 tok/s** | 71.6 / 14.0 | 73.0 / 13.7 | 71.4 / 14.0 |
| 67 ms cool | 67.0 | **60.6 ms / 16.5 tok/s** | 60.6 / 16.5 | 62.0 / 16.1 | 60.4 / 16.6 |

These are **[P]**, and deliberately conservative in one respect and optimistic in
another: they assume the 140 GB/s plateau survives the format change (IQ3_XXS dequant is
cheaper per byte than Q8_0, so it should), and they assume the non-weight 57.9 ms is
untouched (it is 74% of the token and none of it moves). The 16K token is not projected
here: at 16K the experts are Infinity-Cache-resident (4.65 ms, not 7.51) and the same
2.811 GB does not cost 20.08 ms, so a 140 GB/s substitution would overstate the win.

A 6.4 ms weight cut is real and is the largest single lever left after KV, but it moves
the token from 12.8 to 14.0 tok/s, not to 50. The 50 tok/s arithmetic still needs the KV
amortization (`plan-50` "verify-amortization"): 1.9 GB of weights and 4.66 GB of KV at
m=1 is 6.56 GB/token, which at 140 GB/s is 46.9 ms before any overhead.

## 6. Corrections this verification produced

1. **`ptq-2026` 1.887/1.890** are 0.034 and 0.029 GB light: they price the 27.4 MB of
   non-matmul attention tensors at the attention bpw. Built: **1.921** (B) and **1.919**
   (C, head untouched).
2. **`plan-50` "B = ... -> 1.887"** is 1.921 when built; the 1.9 GB target is missed by
   21 MB on B and 19 MB on C, not met.
3. **`ptq-build` §0's donor-C split** (0.264 + 0.073 + 0.073 = 0.410 GB) is inconsistent
   with its own census (attention store 0.2596 GB). Measured: 0.0867 IQ3_XXS + 0.0730
   IQ3_S + 0.0725 IQ2_S.
4. **`ptq-build` §7 item 2, "An ... needs no new quantization kernel"** is true of the
   decoder and false of the engine: `load_quant_mat`, `MatGpu::new` and `dense_mat` have
   no IQ4_XS arm and there is no IQ4_XS prefill GEMM. It is ~1 day, not 0.
5. **`ptq-build` §7 item 4, "IQ3_XXS is already supported"** is true for attention and
   false for the head: `output.weight` is hardwired to `iq4xs_head2/3` with 9 blocks.
6. **New:** B and C land within 2 MB of each other (1.921 vs 1.919) for opposite reasons.
   B's attention (IQ3_S, 3.44 eff) is *larger* than C's (IQ3_XXS recipe, 3.02 eff) by
   0.071 GB/token; B's head is smaller by 0.069. B's byte parity is bought entirely with
   the head cut — the worst quality-per-byte trade on the board — in exchange for a
   better attention format.
7. **New:** neither route is loadable as built. B is 0/120 (IQ3_S), C is 48/120
   (gate+v IQ3_XXS; q+k IQ2_S and output IQ3_S are not wired on the dense path). The
   1.931 uniform-IQ3_XXS rebuild is the only sub-2.0 arm that is 120/120, and `ptq-build`
   §7 does not say this — it treats IQ3_XXS support as a property of the route rather
   than of the recipe the quantizer emitted.

## 7. Next route, in ship order

1. **F16 loop control, P1** (§3.1). 2.811 -> 2.641, +0.05% [M], 1.22 ms. No gate left
   except the 16K QA. Do this whatever else happens.
2. **An: attention IQ4_XS** (§3.2). 2.116, +0.85% [M], 4.97 ms. Needs the IQ4_XS wiring
   and a prefill GEMM for it. Gate: 16K QA >= 9/10.
3. **An + top-6**: 1.886, +2.87% [M], 6.61 ms. The only measured arm that is both under
   1.9 GB and inside +3%. Needs a router top-k kernel — `router_top8.comp` is fixed at 8
   (`shared float sel[128]`, `local_size_x = 128`), so this is a kernel change, not a
   flag. Margin to the gate is 0.13 points: treat it as a candidate, not a result.
4. **Bn** if the +2% gate is the real one: 1.989, +1.78%, 5.87 ms. Needs IQ3_S (§3.2).
   At +2% it is the best passing arm; at +3% An+top-6 beats it on bytes.
5. **Kill B.** Same bytes as C, more engine work (a new format *and* a new head kernel),
   and it fails by 0.39 points. There is no gate at which B is the right build.

The open measurement that would change this: a selective attention allocation. To first
order it is neutral (§1.1), but the loop layers and the outer layers have different
sensitivity in practice and per-layer bpw is a one-day CPU experiment with the existing
`llama-quantize --tensor-type-file` and the 8-minute 4K PPL. If the loop layers tolerate
3.06 better than the outer layers do, the 1.886 point gets cheaper without a new format.

## 8. Summary, ten lines

1. Both routes were built, measured and byte-verified from the Q8_0 source
   (`models/Inkling-2-Mini-Unbound-v3-Q8_0.gguf`, 704 tensors, 8.533 bpw) and the
   existing `models/imatrix-Inkling-2-Mini.gguf`; no new calibration is needed.
2. Route B is **1.921 GB/token**, not 1.887: attention IQ3_S 0.592 + loop F16 0.171 +
   dense 0.059 + experts 0.920 + head IQ3_XXS 0.177.
3. Route C is **1.919 GB/token**, not 1.890: attention IQ3_XXS recipe 0.522 + loop F16
   0.171 + dense 0.059 + experts 0.920 + head IQ4_XS 0.246.
4. The missing 0.034/0.029 GB is 27.4 MB of attention norms, clips, convs, rel and sink
   vectors at 9.06 bpw that no quantizer touches; the plan priced them at 3.44/3.06.
5. The reconstructed tables match the census on the built files in **32/32 fields, to
   the byte** (`results/raw/ptq-routes/verify.txt`).
6. PPL at 4K: B **+3.39%**, C **+5.30%** (+3.57% with the head untouched) against a
   +3% gate — **both fail**, and the 16K QA gate was therefore never run on either.
7. Engine: **neither route is loadable as built.** B is 0/120 (all IQ3_S, a type the
   engine does not have); C is 48/120 (gate+v IQ3_XXS, but q+k are IQ2_S and output is
   IQ3_S, neither wired on the dense path); C' additionally needs a head kernel because
   `output.weight` is hardwired to IQ4_XS. The 1.931 uniform-IQ3_XXS rebuild is the only
   sub-2.0 arm that is 120/120 and needs no attention work.
8. The smallest patch that banks the F16 step is one new `f16_gemv.comp`, one branch in
   `dense_mat` (`serve-500k.rs:2203`), one in `load_quant_mat` and `MatGpu::new`
   (`prefill-chain.rs:972`, `:1039`), and a `TYPE_F16` arm in `prefill_gemm.comp`.
9. At 140 GB/s the saving is **6.60 ms** on the plan's 1.887, **6.36 ms** on B and
   **6.37 ms** on C; the 500K token goes 78 -> **71.6 ms / 14.0 tok/s [P]**.
10. Next route: F16 control (+0.05%, 1.22 ms), then An at IQ4_XS (**2.116, +0.85%,
    4.97 ms**), then **An + top-6 at 1.886 GB and +2.87%** — the only measured arm that
    is both under 1.9 GB and inside +3%, pending the 16K QA.
