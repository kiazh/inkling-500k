# Loading and running An (IQ4_XS attention + F16 loop control) in the m=1 serve-500k engine

Date: 2026-12-03. CPU-only analysis: no GPU run, no build, no source edit. Every number below
is either **measured** (read from the GGUF headers / from a recorded run in `docs/` and
`results/raw/`) or **projected** (arithmetic from a measured rate), and is labelled.

Target: `models/inkling-ptqAn.gguf` (8.200 GB on disk, 8.188 GB payload, 2.1158 GB/token,
+0.85% 4K PPL, `docs/ptq-build.md:52,153`).

---

## 0. Verdict

1. **Two types are missing, nothing else.** An differs from the base only in 120 attention
   mats (IQ4_XS, type 23) and 144 loop-control mats (F16, type 1). Every other tensor in An
   is a type the engine already loads. **Measured** (§1).
2. **IQ4_XS needs no repack.** The GGUF block is 136 B = exactly 34 u32, and the existing
   head path uploads it verbatim (`prefill-chain.rs:1554-1557`) and runs
   `iq4xs_gemv_warp.spv` on it. The work is a loader arm, one k=3072 kernel variant
   (`attn_output` is the only attention mat whose k is 3072), one prefill GEMM variant, and
   two `dense_mat` branches. **§2**
3. **F16 needs a loader + a GEMV + a GEMM**, all three small: the F16 GEMV is ~45 lines
   (template: `bf16_gemv.comp`), the F16 GEMM is 4 lines in the existing `prefill_gemm.comp`
   template. The 2 B row stride is what buys the 0.170 GB/token. **§3**
4. **Order: 16K first, and it is a real gate.** A 16K An prefill is 75 s (measured base 74.7 s,
   `results/raw/prefill-chain/run-q16d1.txt`), so the full 16K QA (~15 min) runs before any
   500K work. `srv30` is keyed by tag and is **not touched**; An gets its own tags. But an An
   run **must not** be graded on `q16d1`/`srv30`: those KV caches were produced by the base
   attention weights. **§4**
5. **The byte win is certain; the token-time win is not.** Bytes/token 2.811 → 2.116
   (measured, −0.695). But the measured IQ4_XS kernel rate is 111 GB/s (head,
   `docs/m1-audit.md:103`) against ~211 GB/s for the Q8/Q6/Q4K GEMVs it replaces, so the 500K
   token gain is **projected at 0 to −5.0 ms (central −1.4 ms)**, i.e. 60.1 → 55.1-60.1 ms,
   not −5 ms flat. The durable wins are the passing quality/byte point and 0.23 GB less VRAM.
   **§4.4, §5**

---

## 1. Tensor map: An vs the base, and what the engine calls today

Read directly from both GGUF headers with the `scripts/ptq_census.py` reader (744 tensors
each; no payload read, no GPU). This supersedes guessing from `results/raw/ptq-build/types-F16.txt`,
which is the F16-only build, not An.

### 1.1 The 120 IQ4_XS attention mats (**measured**)

`blk.{0..23}.attn_{q,k,v,output,gate}.weight`, 24 layers x 5 mats:

| tensor | GGUF dims (ne0=k, ne1=rows) | k | rows | count | An type | base types |
|---|---|---:|---:|---:|---|---|
| `attn_q.weight` | `[2304, 3072]` | 2304 | 3072 | 24 | **IQ4_XS** | 8 Q8_0, 8 Q6_K, 3 Q4_K, 3 IQ3_XXS, 2 Q5_K |
| `attn_k.weight` | `[2304, 1024]` | 2304 | 1024 | 24 | **IQ4_XS** | 15 Q8_0, 3 Q6_K, 3 Q4_K, 3 Q5_K |
| `attn_v.weight` | `[2304, 1024]` | 2304 | 1024 | 24 | **IQ4_XS** | 19 Q8_0, 1 Q6_K, 4 Q5_K |
| `attn_output.weight` | `[3072, 2304]` | **3072** | 2304 | 24 | **IQ4_XS** | 18 Q8_0, 5 Q5_K, 1 Q6_K |
| `attn_gate.weight` | `[2304, 3072]` | 2304 | 3072 | 24 | **IQ4_XS** | 12 Q8_0, 6 Q6_K, 5 Q4_K, 1 Q5_K |

- store **0.331 GB** (An) vs **0.560 GB** (base); 622.9 M params.
- cost per token (3 visits on layers 6-17, 1 elsewhere => factor 2.0):
  **0.6618 GB/token (An) vs 1.1868 (base), delta −0.5251**. **Measured** (header arithmetic).
- The base mix is Q8_0/Q6_K/Q5_K/Q4_K/IQ3_XXS, all of which `load_quant_mat` already accepts.

Engine call today: `load_quant_mat` (`prefill-chain.rs:944-965`), from `load_spec`
(`prefill-chain.rs:1227-1231`). The type match has no arm for 23, so the catch-all at
`prefill-chain.rs:962` fires:

```
bail!("{name}: unsupported quant type {ty}")   // blk.0.attn_q.weight: unsupported quant type 23
```

i.e. An dies in `Chain::new` at layer 0, before any layer is built or dispatched.
(Code-read; not executed here.)

Note `attn_rel.weight` was deliberately **not** re-quantized: it stays Q8_0/Q4_K/Q5_K/Q6_K in
An (0.0411 GB/token, identical to base) and already loads. `attn_sink_proj`,
`attn_{k,v}_conv_proj` stay BF16 and go through `load_bf16_as_f32` (`prefill-chain.rs:967-981`,
called at `1233`, `1248-1249`).

### 1.2 The 144 F16 loop-control mats (**measured**)

`blk.{6..17}.loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.weight` — 12 layers x 4 controls x 3
mats = 144, **all F16** (type 1):

| tensor | dims | k | rows | f16 bytes |
|---|---|---:|---:|---:|
| `loop_*_ctrl_down.weight` | `[4608, 64]` | 4608 | 64 | 589 824 |
| `loop_*_ctrl_gain.weight` | `[64, 2304]` | 64 | 2304 | 294 912 |
| `loop_*_ctrl_forget.weight` | `[64, 2304]` | 64 | 2304 | 294 912 |

- 28.3 M params, 56.62 MB on disk, **0.1699 GB/token**; base is F32 (0.3397), **delta −0.1699**.
  **Measured**.
- `loop_msg_query.weight` stays **F32** in An (`[2304, 4]`, 12 tensors) — the PTQ F16 set was
  `ctrl` only (`scripts/gguf_splice.py --f16-set ctrl`). So `load_loop`'s `read_f32` at
  `prefill-chain.rs:1199` keeps working; only lines `1203-1205` break.
- The engine splits `down` into `cur`/`msg` halves on the CPU: row `r` is
  `wd[r*4608 .. r*4608+2304]` and `[r*4608+2304 .. (r+1)*4608]` (`prefill-chain.rs:1206-1217`).
  In f16 the same split is a **byte** offset: `r*9216`, halves of 4608 B.

Engine call today: `read_f32` (`prefill-chain.rs:892-896`) at `1203`, `1204`, `1205`, which
bails at `prefill-chain.rs:894`:

```
bail!("{name}: expected F32, got type {}", t.ggml_type)  // loop_q_ctrl_down.weight: expected F32, got type 1
```

(Code-read; not executed. `inkling-ptqF16.gguf` fails exactly here, which is consistent with
`docs/ptq-build.md:255-257`.)

### 1.3 Everything else is already loadable

| group | An type | engine path | status |
|---|---|---|---|
| `output.weight` (head) | IQ4_XS | `HeadGpu::new` raw upload `1554-1557`, `HEAD_IQ4_SPV` `141` | works (base is IQ4_XS too) |
| `token_embd.weight` | IQ4_XS | CPU row decode `prefill-chain.rs:3562-3577` | works |
| experts | Q2_0/IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/NVFP4 | `load_quant_mat` / `upload_expert_sliced` | **bit-identical to base** (`docs/ptq-build.md:40-42`) => the expert pin `fixtures/serve-500k-expert-plan.txt` stays valid |
| `ffn_gate_inp` + `ffn_{norm,res_query,post_conv}` | F32 | `read_f32` `1153-1181` | unchanged from base |
| `attn_*_clip/norm/conv/rel_bias/res_query` | F32 | `read_f32` `1234-1263` | unchanged |

Total: **2.811 → 2.116 GB/token** = attn −0.5251 + loop −0.1699. **Measured** (both headers;
An's is `results/raw/ptq-build/census-An.json`, base's is `docs/ptq-build.md:48`; both are
recomputable with the command in Appendix B).

---

## 2. IQ4_XS: layout, the head as reference, and what the mat path needs

### 2.1 Block layout (ggml type 23, `block_iq4_xs`)

256-value super-block, 136 B = **34 u32** (naturally u32-aligned — this is why nothing needs
repacking):

```
off  size  field
  0    2    d        f16 super-scale
  2    2    scales_h  u16, 2 bits per 32-value sub-block (8 of them)
  4    4    scales_l  u8[4], low nibbles per sub-block
  8  128    qs        u8[128], 4 bits per value
```

Decode of sub-block `ib` (0..7), value `j` (0..31):

```
ls  = ((scales_l[ib/2] >> 4*(ib%2)) & 0xF) | (((scales_h >> 2*ib) & 3) << 4)
dl  = d * (ls - 32)
v[j]     = dl * kvalues_iq4nl[qs[ib*16 + j]      & 0xF]     // j  < 16, low nibble
v[j+16]  = dl * kvalues_iq4nl[qs[ib*16 + j]      >> 4 ]     // j >= 16, high nibble
kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}
```

Three independent in-tree implementations agree, and I checked them against each other
field by field:

- CPU: `head-test.rs:60-79` (`iq4xs_row_dot`, 136-byte blocks, `IQ4NL` at `:56-58`).
- Generic GEMV: `shaders/iq4xs_gemv.comp:36-58`.
- Head GEMV: `shaders/iq4xs_gemv_warp.comp:43-70` (table packed into 4 uints at `:22`,
  `iq4()` at `:26-29`; the 4 constants expand to exactly `IQ4NL`).

### 2.2 The head is the reference, and it needs no repack

`HeadGpu::new` reads `output.weight` and uploads the GGUF bytes verbatim
(`prefill-chain.rs:1552-1557`), binds `HEAD_IQ4_SPV = iq4xs_gemv_warp.spv`
(`prefill-chain.rs:141`, `1576-1577`), and dispatches with
`HeadPush2 { n_rows, n_blocks: 9 }` on a `((n_rows+7)/8, 1, 1)` grid (`1593`). The kernel is
one warp per row, 8 rows per 256-thread workgroup, push `{n_rows, n_blocks}`, 3 bindings
`(w, x, y)`.

**So the "repack" for IQ4_XS is the identity.** Every other quantized type the engine loads is
either repacked to a u32 multiple or already is one: Q8_0 34→36 B (`repack_q8_0`), Q6_K
210→212 (`repack_q6k`), IQ3_XXS 98→100 (`repack_iq3`), IQ1_S 50→52, IQ2_XXS 66→68, IQ2_XS
74→76, IQ2_S 82→84, Q2_0 18→20 (`repack_bytes`, `prefill-chain.rs:898-907`); Q5_K 176 and
Q4_K 144 and NVFP4 36 are already aligned and are used raw. IQ4_XS at 136 B = 34 u32 needs
nothing (`prefill-chain.rs:950-963`).

### 2.3 The one shape gap: `attn_output` has k = 3072

`iq4xs_gemv_warp.comp:19` declares `shared float xs[2304]` and `:34` fills
`n_blocks * 256` floats. For `attn_output` (k=3072, 12 blocks) that overruns shared memory.
Two traps:

- **`iq4xs_gemv.comp` is not a safe fallback for k=3072 either**: it has
  `local_size_x = 64` (`:7`) but `ROWS_PER_WG = 7` (`:24`) with `local_row = tid / n_blocks`
  (`:29`). For `n_blocks = 12` only `tid/12 = 0..5` exist, so rows 5 and 6 of every 7-row
  group are **never computed** (their `y[]` is never written). It is correct only when
  `ROWS_PER_WG * n_blocks <= 64`, i.e. `n_blocks <= 9`. This failure is silent — the rows are
  simply stale, not a crash — which is why the k=3072 mat needs its own kernel rather than a
  fallback.
- Fix: a copy of the warp kernel with `shared float xs[3072]` (12 KB, still tiny) →
  `iq4xs_gemv_warp3k.spv`. Nothing else changes; rows/WG stays 8, push stays
  `{n_rows, n_blocks}`, grid stays `(n_rows+7)/8`.

### 2.4 m=1 (serve): two branches in `dense_mat`

serve's m=1 path does **not** use `MatGpu::dispatch`; it uses `DenseV`
(`dense_or_old`, `serve-500k.rs:1991-1993`) built by `build_dense` (`1995-2044`) from
`dense_mat` (`1941-1982`), which selects the kernel by **packed row stride**:

```rust
// serve-500k.rs:1950-1969, both the shipped (non-fast) and INKLING_DENSE_FAST arms
} else if row == (k as u64 / 256) * 136 {          // IQ4_XS
    if k == 2304 { (IQ4XS_WARP_SPV, k / 256, 8) } else { (IQ4XS_WARP3K_SPV, k / 256, 8) }
} else if row == k as u64 * 2 {                    // F16
    (F16_GEMV_SPV, k, 1)
}
```

Both bind `(w, x, y)` and push `GemvPushQC { n_rows, n_blocks }` — exactly the IQ4_XS/head
push and exactly the `f32_gemv` push (`{n_rows, n_cols}`), so the existing pipe-creation
`else` arm at `serve-500k.rs:1976-1980` works unchanged (keep the IQ3 5-binding case first).

Row bytes to expect: k=2304 → 1224; k=3072 → 1632; f16 ctrl k=2304 → 4608, k=64 → 128.
None of these collide with the existing tests (`(k/256)*212/176/144/100`, `k*4`), so the new
branches are unambiguous. Without them the bail at `serve-500k.rs:1958`
(`no gemv for row 1224 n_rows 3072 k 2304`) fires.

### 2.5 m>1 (prefill): one new GEMM variant

`MatGpu::new` picks a GEMM per type (`prefill-chain.rs:1012-1020`) and its fallback is
`_ => unreachable!()` (`:1019`) — a **panic**, not an error. For IQ4_XS we add
`TYPE_IQ4 => GEMM_IQ4_SPV`. The GEMM template already stages 16 dequantized values per thread
into shared `ws` and FMAs a 64-token tile (`shaders/prefill_gemm.comp`); the IQ4_XS branch is
the same decode as §2.1, vectorized per u32:

```glsl
#elif defined(TYPE_IQ4XS)
    uint base = p.w_base + (row * wb_count + wb) * 34u;
    uint dsc = w[base];
    float d = unpackHalf2x16(dsc).x;
    uint sh = dsc >> 16u;
    uint sl = w[base + 1u];
    uint lsb = (sl >> (8u * (gg >> 1u))) & 0xFFu;
    uint ls = ((lsb >> (4u * (gg & 1u))) & 0xFu) | (((sh >> (2u * gg)) & 3u) << 4u);
    float dl = d * (float(ls) - 32.0);
    uint qb = base + 2u + gg * 8u;                 // 32 values = 8 u32 per sub-block
    for (uint i = 0u; i < 16u; ++i) {
        uint j = dh * 16u + i;                     // 0..31 within the sub-block
        uint jj = j & 15u;
        uint bytev = (w[qb + (jj >> 2u)] >> (8u * (jj & 3u))) & 0xFFu;
        uint code = (j < 16u) ? (bytev & 0xFu) : (bytev >> 4u);
        uint b = (LUT4[code >> 2u] >> ((code & 3u) * 8u)) & 0xFFu;
        ws[dst + i] = dl * float(int(b) - int((b & 0x80u) << 1u));
    }
```

with `TYPE_IQ4XS` added to the 256-value-block group (`GPB = 8`, `wb_count = n_groups >> 3`,
the `GPB`/`wb_count` block at `prefill_gemm.comp:140-155`), and `LUT4` + `iq4()` copied from
`iq4xs_gemv_warp.comp:22-29`.
The store path and the `n_tokens` masking (`prefill_gemm.comp:321-400`) are type-independent,
so m=2 (the `--ref-16k` chain, `serve-500k.rs:4713`) is correct for free.

Compile (the box has glslc at `C:\msys64\ucrt64\bin\glslc.exe`, same convention as
`docs/prefill-gemm.md:234-240`):

```
glslc -fshader-stage=compute -DTYPE_IQ4XS=1 -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_iq4xs.spv
glslc -fshader-stage=compute -O shaders\iq4xs_gemv_warp3k.comp -o shaders\iq4xs_gemv_warp3k.spv
```

**Why not skip the GEMM and expand to f32 at load?** Measured sizes forbid it at 500K:
An's 622.9 M attention params are 0.331 GB as IQ4_XS, **1.246 GB as f16, 2.491 GB as f32**.
The 500K prefill already uses 8.63 GB of a 9.88 GB budget (`docs/prefill-chain.md:150-153`),
so f16 fits (+0.69) but f32 does not (+1.93). At 16K (6.61 GB) the f32 expansion does fit and
is a usable fallback if the GEMM misbehaves, but it is not a path to 500K.

---

## 3. F16: loader, Mat type, kernels, call sites

### 3.1 Loader

Add next to `read_f32` (`prefill-chain.rs:892-896`):

```rust
fn read_f16(g: &Gguf, name: &str) -> Result<Vec<u8>> {   // raw little-endian f16
    let t = g.tensor_required(name)?;
    if t.ggml_type != 1 { bail!("{name}: expected F16, got type {}", t.ggml_type); }
    Ok(g.read_tensor(t)?)
}
```

`gguf.rs:242-260` already maps type 1 → (1, 2) and type 23 → (256, 136), so `read_tensor` /
`read_rows` work for both today. No GGUF-layer change is needed.

### 3.2 `load_loop` (`prefill-chain.rs:1194-1221`)

Replace the three `read_f32` calls (`1203-1205`) with a helper that dispatches on
`t.ggml_type`:

- type 0 → today's path (`bytes_to_f32`), unchanged, for the base file;
- type 1 → `Mat { ty: TYPE_F16, packed: raw_f16, raw: raw_f16.clone(), raw_row_bytes: k*2 }`.

For `down` the split becomes byte-based (row r: `r*9216`, halves of 4608 B) and then
`Mat { n_rows: 64, k: 2304 }` per half. `gain`/`forget` are used whole (`n_rows: 2304, k: 64`).
`loop_msg_query` stays F32 and untouched.

Keeping one code path per tensor type (rather than an m-dependent "expand at load") means the
same weights are used by prefill and serve, and the f16 buffer is 56 MB everywhere.

### 3.3 Two kernels, both mechanical

**GEMV** (`f16_gemv.comp`, m=1; template `bf16_gemv.comp`, which is the same 16-bit packing):

```glsl
layout(local_size_x = 64) in;
layout(binding = 0) readonly buffer W { uint w[]; };
layout(binding = 1) readonly buffer X { float x[]; };
layout(binding = 2) writeonly buffer Y { float y[]; };
layout(push_constant) uniform P { uint n_rows; uint n_cols; } p;
shared float red[64];
void main() {
    uint row = gl_WorkGroupID.x; if (row >= p.n_rows) { return; }
    uint tid = gl_LocalInvocationID.x;
    uint nw = p.n_cols >> 1u;                       // 2 f16 per u32
    float acc = 0.0;
    for (uint c = tid; c < nw; c += 64u) {
        vec2 v = unpackHalf2x16(w[row * nw + c]);
        acc += v.x * x[2u * c] + v.y * x[2u * c + 1u];
    }
    red[tid] = acc; barrier();
    for (uint st = 32u; st > 0u; st >>= 1u) { if (tid < st) { red[tid] += red[tid + st]; } barrier(); }
    if (tid == 0u) { y[row] = red[0]; }
}
```

Push `{n_rows, n_cols}` is the existing `GemvPushQC`, so `dense_mat` needs only
`second = k` (already what it does for F32, `serve-500k.rs:1957`).

**GEMM** (`prefill_gemm_f16.spv`, m>1) — 4 lines in the `#else` (GPB=1, 32-value group) arm,
which is what makes k=64 work:

```glsl
#elif defined(TYPE_F16)
    uint base = p.w_base + (row * wb_count + wb) * 16u;   // 32 f16 = 16 u32
    for (uint i = 0u; i < 16u; ++i) {
        uint j = dh * 16u + i;
        vec2 v = unpackHalf2x16(w[base + (j >> 1u)]);
        ws[dst + i] = ((j & 1u) == 0u) ? v.x : v.y;
    }
```

### 3.4 Call sites that must accept the new type

| site | line | today | change |
|---|---|---|---|
| `load_loop` ctrl read | `1203-1205` | `read_f32` | dispatch on type (f32/f16) |
| `MatGpu::new` type→SPV | `1012-1020` | `unreachable!()` | `TYPE_F16 => GEMM_F16_SPV`, `TYPE_IQ4 => GEMM_IQ4_SPV`; make `_` a `bail!` |
| `LayerGpu::new` ctrl mats | `1918-1921` | `MatGpu::new(...)` | unchanged, now takes an F16 `Mat` |
| `build_dense` ctrl DMats | `serve-500k.rs:2031-2038` | `dense_mat(...)` | unchanged (row stride picks the kernel) |
| `record_ctrl_v` dispatch | `serve-500k.rs:2071-2082` | `dense_or_old(..., m)` | unchanged |
| `Mat::cpu_dot_at` | `655-889` | `_ => unreachable!()` | add `TYPE_F16` (and `TYPE_IQ4` for `--test-mat`) |

`MatGpu` binding arity: F16/IQ4 GEMMs are the non-IQ3 4-binding form `(w, x, y, dummy)`, so
`prefill-chain.rs:1036-1038` is reused as-is.

---

## 4. Build and validation sequence

### 4.1 Build

```
cd rust-engine
glslc -fshader-stage=compute -DTYPE_IQ4XS=1 -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_iq4xs.spv
glslc -fshader-stage=compute -DTYPE_F16=1    -O shaders\prefill_gemm.comp -o shaders\prefill_gemm_f16.spv
glslc -fshader-stage=compute -O shaders\iq4xs_gemv_warp3k.comp -o shaders\iq4xs_gemv_warp3k.spv
glslc -fshader-stage=compute -O shaders\f16_gemv.comp          -o shaders\f16_gemv.spv
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL=2; $env:CARGO_BUILD_JOBS=1
cargo build --release --bin prefill-chain --bin serve-500k
```

The opt-level/jobs pair is the documented workaround for rustc OOM on this box
(`docs/bar-cut.md:226-232`).

### 4.2 Gate 0 — kernel A/B, no prefill (minutes)

| check | command | pass bar |
|---|---|---|
| IQ4_XS GEMV vs CPU, m=1 | `prefill-chain ..\models\inkling-ptqAn.gguf --test-mat 0 q --m1` (new flag: `test_mat`'s `let m = 8` at `prefill-chain.rs:4059`) | cos ≥ 0.99999 |
| same for all 5 mats, layers 0/6/11/23 | `--test-mat N {q,k,v,o,gate}` | same; `o` is the k=3072 case |
| IQ4_XS GEMM vs CPU, m=8 | `--test-mat N q` (unchanged path, `4070-4077`) | cos ≥ 0.9999 |
| F16 ctrl end-to-end vs CPU | `--test-ctrl 6` (m=16, `prefill-chain.rs:4020-4047`) | cos ≥ 0.99999 |
| F16 GEMV vs F32-expanded GEMV, m=1 | new `--test-ctrl1 6` (same weights through both kernels) | cos ≥ 0.999999, max_abs ≤ 1e-6 |

The last row is the one that catches a transposed or mis-strided loader: both paths see
identical values, so any difference is a bug, not quantization.

### 4.3 Gate 1 — 16K prefill + QA, before any 500K work

```
# 16K checkpoint of An, new tag (do NOT reuse q16d1)
prefill-chain.exe ..\models\inkling-ptqAn.gguf --ids ..\fixtures\prompt-500k.ids ^
  --ctx 16384 --chunk 16384 --visits48 --layers 24 --ckpt-tag an16

# 4 QA runs (3 seeds + greedy), same protocol as scripts/speed-qa3.ps1:22-45
serve-500k.exe ..\models\inkling-ptqAn.gguf --ckpt-dir ..\results\raw\prefill-chain ^
  --ckpt-tag an16 --ctx 16384 --no-wht --plan ..\fixtures\serve-500k-expert-plan.txt ^
  --questions ..\fixtures\qa-gt16k-serve.tsv --decode 320 --think-budget 32 ^
  --temp 0.6 --top-p 1.0 --effort high --skip-fast-check --out ...
python scripts\qa-groundtruth.py --fixture fixtures\qa-gt16k.json --transcript <out>.md
```

- prefill cost: **75 s measured for the base** (`run-q16d1.txt`: wall 74 663.9 ms,
  device 6.24 GB at load / 6.61 GB at 16K, `docs/prefill-chain.md:149`). **Projected for An:
  75 ± 5 s** — attention matmul is 1.3% of prefill (repo charter) and IQ4_XS reads 41% fewer
  bytes than the Q8/Q6 mix, so the delta is inside the noise.
- QA cost: ~222 s per seed (`docs/autonomous-log.md:5725`), ~15 min for 4.
- bar: **≥ 9/10 per seed, 10/10 preferred**; the base is **24/30 over 3 seeds (10,7,7)**
  (`scripts/speed-qa3.ps1:59`). This is the gate that killed WHT at 6/10
  (`docs/autonomous-log.md:4239`).
- this is the first *quality* signal. It exercises m=1 IQ4_XS GEMV (all 120 mats, 48 visits),
  F16 ctrl GEMV (36 layer-visits), and the prefill GEMM on the same run.

Cheaper smoke test if something looks wrong: `prefill-chain An --visits48 --layers 4 --decode 4`
(the 16-token per-visit CPU check used in `docs/prefill-chain.md`), ~1 min.

### 4.4 Gate 2 — 500K prefill and the A/B against srv30

`srv30` is a **copy of `c30`** under a new tag (`scripts/serve-500k-run.ps1:64-72`), so the
base 500K checkpoint is on disk twice and is not touched by a new tag:

```
prefill-chain.exe ..\models\inkling-ptqAn.gguf --ids ..\fixtures\prompt-500k.ids ^
  --ctx 499995 --chunk 16384 --visits48 --layers 24 --max-keys 500507 --ckpt-tag an30

serve-500k.exe Models\inkling-ptqAn.gguf --ckpt-dir ..\results\raw\prefill-chain ^
  --ckpt-tag an30 --ctx 499995 --no-wht --plan ..\fixtures\serve-500k-expert-plan.txt ^
  --questions ..\fixtures\qa-500k-serve.tsv --decode 64 --temp 0 ...
```

| | base | An | source |
|---|---:|---:|---|
| 500K prefill wall | 8 903-9 103 s (148-152 min) | **+0 to +3 min projected** (GEMM reads 41% fewer bytes, same FLOPs; 1.3% share) | `docs/prefill-chain.md:150-153`; `docs/autonomous-log.md:4547` |
| device at 500K prefill | 8.63 GB | **8.40 GB projected** (attention 0.560 → 0.331) | `docs/prefill-chain.md:150-153` |
| checkpoint size | 2 621.66 MB | ~2.62 GB | same |
| 500K token p50 | 60.1 ms / 13.9 tok/s @ 8.35 GB/token | **55.1-60.1 ms projected** (see below) | `docs/plan-50.md:16-17` |
| bytes/token | 8.35 GB measured | **7.65 GB projected** (weights 2.811 → 2.116) | §1 |

**Disk**: 40.3 GB free, +2.62 GB checkpoint + 2.62 GB already for srv30 — fine. **Do not use
`--ckpt-tag c30`** for An: that is the base 500K checkpoint and would overwrite it.

**Was the 500K cost avoidable?** No, if the 500K number is to mean anything. The checkpoint
holds post-projection K/V, so an An run on `srv30`'s KV is a *different model's* cache. It is
usable as a plumbing/timing check (labels: "invalid as a quality signal") but not as a gate.
Conversely, a 16K gate needs its own 75 s prefill, which is why the 16K step is cheap enough
to do first and the 500K step is scheduled only after it passes.

**Token delta, three ways** (all projected from measured inputs):

| assumption | attention term | control term | total |
|---|---|---|---|
| same aggregate rate as the current token (139 GB/s, `docs/plan-50.md:17`) | −3.8 ms | −1.2 ms | **−5.0 ms → 55.1 ms** |
| per-kernel rates: attention at 211 GB/s today (§ below) → IQ4_XS at the head's 111 GB/s | **+0.4 ms** | −0.5 ms | **−0.1 ms → 60.0 ms** |
| per-kernel rates with IQ4_XS at 140 GB/s, control still barrier-bound | −0.9 ms | −0.5 ms | **−1.4 ms → 58.7 ms** |

The middle row is why the range starts at zero, not at −0.5: the measured IQ4_XS head kernel
runs at **111 GB/s** (`docs/m1-audit.md:103`, 246 MB in 2.209 ms), while the Q8/Q6/Q4K
attention terms imply ~211 GB/s (`q 36.8 + gate 36.4 + o 26.0` µs x 48 plus `k 10.4 + v 8.9`
µs x 44, from `docs/m1-audit.md:110-116` = 5.61 ms for 1.1868 GB; that table is projected, the
per-kernel A/B behind it is measured). Cutting bytes 44% while cutting bandwidth 47% is a wash
on the attention term — and if the 2304-3072-row shapes run *slower* than the 201k-row head,
it is a small loss. The control term is ~2 ms/token today and is documented as
**barrier-bound, not matmul-bound** (`docs/m1-audit.md:105-108`), so halving its bytes cannot
buy the full 1.2 ms.

**What is not in doubt:** bytes/token 8.35 → 7.65 at 500K, VRAM −0.23 GB, and the quality/byte
frontier (An is the passing route at +0.85%). The tok/s claim needs the GEMV to run at
≥ 140 GB/s on these shapes; that is a measurement to take, not an assumption to bake in.

**VRAM win (measured arithmetic):** attention store 0.560 → 0.331 GB at 500K serve, i.e.
**0.23 GB freed** — not counted in any table above, and directly spendable on the expert bank
(`TAIL_SLOTS_DEFAULT = 26`, `serve-500k.rs:78`).

---

## 5. Risks, and the smallest first patch

### 5.1 Risks, highest first

1. **The token-time win may be ~0.** See §4.4. The IQ4_XS kernel is 111 GB/s at 200k rows
   (head) and the shapes here are 2304-3072 rows; if it lands at 90-110 GB/s the attention
   term gets slower per byte and eats the byte gain. This does **not** threaten the quality
   or byte result, only the tok/s claim. Measure it, do not assume it.
2. **`MatGpu::new`'s `_ => unreachable!()` (`prefill-chain.rs:1019`) is a panic inside a
   30-minute prefill**, not a loader error. Convert it to `bail!` in the same patch; a typo
   in the type match must fail in the first second, not the 25th minute.
3. **k=3072 shared-memory overrun** if the head kernel is reused for `attn_output`
   (`xs[2304]`, `iq4xs_gemv_warp.comp:19`). Symptom is wrong logits or a device loss, not a
   compile error. And `iq4xs_gemv.comp` silently skips 2 of every 7 rows for `n_blocks=12`
   (§2.3) — do not use it as the fallback.
4. **Stale checkpoint = invalid gate.** An + `q16d1`/`srv30` looks plausible and is wrong.
   Enforce new tags (`an16`, `an30`) in the run scripts, and record the model path in the
   run header (serve already prints the checkpoint path, `docs/m1-audit.md:675`).
5. **`--ckpt-tag c30` clobbers the base 500K checkpoint.** Use `an30`.
6. **F16 `down` split in bytes, not elements.** A 2304-element stride on an f16 buffer reads
   the wrong rows and every downstream control is slightly wrong — this is exactly the kind
   of bug the QA gate catches late. Get it right at load and gate it with `--test-ctrl`.
7. **Control kernels are latency-bound.** 64x2304 and 2304x64 mats are 294 KB each; the F16
   GEMV halves bytes but not launch count. Expect 0.3-1.0 ms, not 1.2.
8. **Quality interaction with the engine's q4 KV.** An's +0.85% is a llama.cpp 4K PPL measured
   with f16 KV (`docs/ptq-build.md:133-153`). The engine runs q4 KV and 48 visits; the two
   error sources are different. The 16K QA is the only instrument that answers this.
9. **Prefill VRAM if anyone "simplifies" by expanding IQ4_XS to f32**: 8.07 + 2.49 = 10.56 GB
   at 500K > the 9.88 GB budget. f16 expansion (9.32 GB) fits but needs a GEMM anyway.
10. **The expert pin stays valid** (experts are sha256-identical, `docs/ptq-build.md:40-42`),
    but the *bank* sizing may change with 0.23 GB more headroom — re-run
    `--plan` A/B only if the plan file is regenerated.

### 5.2 Smallest first patch (produces a number in ~1 h, no prefill)

**P1a — decode path only (≈150 LOC + 2 shaders).**

1. `prefill-chain.rs:169` — `const TYPE_F16: u32 = 1; const TYPE_IQ4: u32 = 23;`
2. `prefill-chain.rs:944-965` — add `TYPE_IQ4 => (k / 256 * 136, raw.clone())`.
3. `prefill-chain.rs:892` — add `read_f16`; rewrite `load_loop` (`1194-1221`) to dispatch on
   the tensor type and split `down` at byte offset `r*9216`.
4. `prefill-chain.rs:655-889` — `cpu_dot_at` arms for `TYPE_IQ4` (from `head-test.rs:60-79`)
   and `TYPE_F16`.
5. `prefill-chain.rs:1012-1020` — `TYPE_F16 => GEMM_F16_SPV`; `TYPE_IQ4` gets an explicit
   `bail!("IQ4_XS GEMM not compiled yet")` in P1a (it becomes `GEMM_IQ4_SPV` in P1b), and `_`
   becomes a `bail!`.
6. `serve-500k.rs:1950-1969` — the two `dense_mat` branches (§2.4).
7. shaders `f16_gemv.spv`, `iq4xs_gemv_warp3k.spv`; a `--m1` flag on `test_mat`
   (`prefill-chain.rs:4059`).

Measurable immediately: `--test-mat N {q,k,v,o,gate} --m1` cos on all 24 layers, and a
16-token decode against `q16d1` for plumbing + a first timing (invalid as quality, valid as a
crash/NaN/timing probe).

**P1b — prefill path (≈25 GLSL lines + 1 const).** `prefill_gemm.comp` IQ4_XS branch,
`GEMM_IQ4_SPV` const at `prefill-chain.rs:112-123`, compile, then Gate 0 (m=8) and §4.3.

Only P1b unlocks the 16K gate, and only the 16K gate justifies the 150-minute 500K prefill.
Do not start the 500K job before §4.3 passes.

---

## Appendix A — exact patch index (all measured from the current tree)

| what | file:line |
|---|---|
| `HEAD_IQ4_SPV` | `rust-engine/src/bin/prefill-chain.rs:141` |
| `GEMM_*_SPV` consts | `prefill-chain.rs:112-123` |
| type ids | `prefill-chain.rs:158-169` |
| `read_f32` (+ bail) | `prefill-chain.rs:892-896` |
| `repack_bytes` / `repack_*` | `prefill-chain.rs:898-907` |
| `load_quant_mat` (+ bail) | `prefill-chain.rs:944-965` |
| `load_bf16_as_f32` | `prefill-chain.rs:967-981` |
| `MatGpu` / `new` / `dispatch` | `prefill-chain.rs:993-1056` |
| `load_loop` | `prefill-chain.rs:1194-1221` |
| `load_spec` | `prefill-chain.rs:1223-1268` |
| `HeadGpu::new` (raw IQ4_XS upload) | `prefill-chain.rs:1551-1584` |
| head dispatch | `prefill-chain.rs:1593` |
| `Chain::new` | `prefill-chain.rs:2531-2551` |
| `test_mat` | `prefill-chain.rs:4050-4083` |
| prefill `--chunk` / `chain_m` | `prefill-chain.rs:4094`, `4167` |
| `dense_mat` / `dmat` / `dense_or_old` | `serve-500k.rs:1941-1993` |
| `build_dense` (ctrl DMats) | `serve-500k.rs:1995-2044` |
| `record_ctrl_v` | `serve-500k.rs:2049-2085` |
| `gguf.rs` type table | `src/gguf.rs:242-260` |

Shaders: `iq4xs_gemv_warp.comp` (head, k=2304), `iq4xs_gemv.comp` (k-generic, 7 rows/WG,
broken for `n_blocks>9`), `iq4xs_gemv_{fast,fast2,warp2,warp4}.comp`, `iq4xs_head2/3.comp`
(serve's chunked head, `serve-500k.rs:45-46`), `f32_gemv.comp`, `bf16_gemv.comp`,
`prefill_gemm.comp`.

## Appendix B — reproduce the header numbers

```powershell
cd C:\Users\kiash\inkling-500k
python scripts\ptq_census.py models\Inkling-2-Mini-UD-IQ2_XXS.gguf   # base: 2.811 GB/token
python scripts\ptq_census.py models\inkling-ptqAn.gguf              # An:   2.116 GB/token
# per-tensor types (no payload read): reuse ptq_census.load() and filter by tensor name,
# e.g. names ending in attn_q.weight / loop_q_ctrl_down.weight, print TYPES[tt][0] + dims
```

Measured totals used above:

| term | base GB/token | An GB/token | delta |
|---|---:|---:|---:|
| attn (all) | 1.2439 | 0.7189 | −0.5251 |
| — of which 5 IQ4_XS mats | 1.1868 | 0.6618 | −0.5251 |
| loop (ctrl) | 0.3397 | 0.1699 | −0.1699 |
| ffn | 0.0593 | 0.0593 | 0 |
| experts | 0.9203 | 0.9203 | 0 |
| head | 0.2461 | 0.2461 | 0 |
| **total** | **2.811** | **2.116** | **−0.695 (−24.7%)** |

Store: attention 5 mats 0.560 → 0.331 GB; 144 ctrl mats 0.113 → 0.057 GB; whole file
8.474 → 8.188 GB payload.
