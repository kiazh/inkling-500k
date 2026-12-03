# F16 loop control: the one measured, quality-safe weight patch

Date: 2026-12-03. Engine change + shaders only. **No GPU binary was run, no 16K QA was run**
(the card is held by the overnight jobs); the build and the numerics are verified on CPU.
Tags: **[M]** measured, **[A]** arithmetic from measured bytes, **[P]** projection.

This implements the free step from `docs/ptq-routes-bc.md` §3.1. The 144 loop-control
tensors are the largest F32 block in the model (0.114 GB store, 12.1% of bytes/token) and
the only weight block read **three times per token**. Casting them to F16 is
**0.170 GB/token for +0.05% 4K PPL [M]**.

| | store | GB/token | 4K PPL | delta |
|---|---:|---:|---:|---:|
| baseline `Inkling-2-Mini-UD-IQ2_XXS.gguf` | 0.1137 GB | **0.3411** | 9.1612 | — |
| F16 control `inkling-ptqF16.gguf` | 0.0566 GB | **0.1712** | 9.1656 | **+0.05%** |

The PPL is not a projection: it was measured with
`build/b12810-cpu-quant/llama-perplexity.exe -f fixtures/prompt-32k.txt -c 4096 --chunks 1`
(`results/raw/ptq-build/ppl-4k-F16.log`, row `F16` in `ppl.tsv`). At the 140 GB/s plateau
the 0.1699 GB is **1.21 ms** [A] on the token.

## 1. Why this is the safe one

The source file stores these weights at 32 bits but their *values* are already IEEE halves —
99.97% of them round-trip exactly. Whatever produced the checkpoint kept F16 values and
widened them, so `f32 -> f16` here is a container change, not a rounding:

| tensor | params | elements exactly equal after f32->f16->f32 | max abs error |
|---|---:|---:|---:|
| `blk.17.loop_q_ctrl_down` | 294,912 | 99.973% | 2.98e-08 |
| `blk.17.loop_q_ctrl_gain` | 147,456 | 99.997% | 2.62e-08 |
| `blk.7.loop_ffn_ctrl_down` | 294,912 | 99.973% | 2.98e-08 |

Raw: `results/raw/f16-control/verify-f16-roundtrip.txt`. The 0.03% that differ are the
smallest weights, in the F16 subnormal range (|w| < 6.1e-5), where the spacing is 6e-8;
their absolute error is <= 3e-8. The end-to-end check is the dot on the real tensor: a
4608-term row moves by **max_abs 8.6e-8, 3.0e-7 relative** (`verify-f16-control.txt`),
about 45x below the 3.9e-6 that already flips a temp-0.6 argmax elsewhere in this engine
(`docs/weight-path.md`). The measured +0.05% PPL is therefore an upper bound on a change
that is 99.97% bit-identical.

## 2. What changed

Three existing files, +69/-13 lines, and two new shaders:

```
 rust-engine/shaders/prefill_gemm.comp |  9 +++++
 rust-engine/src/bin/prefill-chain.rs  | 70 ++++++++++++++++++++++++-------
 rust-engine/src/bin/serve-500k.rs     |  3 ++
 3 files changed, 69 insertions(+), 13 deletions(-)
```

New files:

| file | bytes | role |
|---|---:|---|
| `rust-engine/shaders/f16_gemv.comp` | 54 lines | m=1 F16 GEMV, drop-in for `f32_gemv`/`bf16_gemv` |
| `rust-engine/shaders/f16_gemv.spv` | 2,556 | compiled, sha256 `EAE52089BA785775…` |
| `rust-engine/shaders/prefill_gemm_f16.spv` | 14,416 | `-DTYPE_F16=1` of `prefill_gemm.comp`, sha256 `79554E70115A232C…` |

### 2.1 `shaders/f16_gemv.comp` (new)

Modelled on `bf16_gemv.comp`: same `[W:uint, X:float, Y:float]` bindings, same
`{n_rows, n_cols}` push (n_cols = K), same 64-thread workgroup and shared-tree reduction,
one word = two weights per thread iteration. The only difference is the decode:

```glsl
vec2 h = unpackHalf2x16(w[row * nw + c]);
acc += h.x * x[2u * c] + h.y * x[2u * c + 1u];
```

Word order is verified against numpy on the real GGUF payload: low half = element `2c`,
high half = element `2c+1` (`verify-f16-control.txt`, 221,184 words checked).

### 2.2 `src/bin/prefill-chain.rs` (+70/-13)

| site | change |
|---|---|
| `:146` | `const GEMM_F16_SPV` |
| `:188` | `const TYPE_F16: u32 = 1` |
| `:917` (`Mat::cpu_dot_at`) | `TYPE_F16` arm: exact half decode, so the CPU reference path cannot hit `unreachable!()` |
| `:990` (`load_quant_mat`) | `TYPE_F16 => (k * 2, raw.clone())` |
| `:1058` (`MatGpu::new`) | `TYPE_F16 => GEMM_F16_SPV` |
| `:1242` (`f16_mat`) | new helper, `raw_row_bytes = k*2` |
| `:1244` (`load_ctrl_mat`) | new: reads a control tensor as F32 or F16 and takes columns `[col_off, col_off+n_cols)` |
| `:1288` (`load_loop`) | the three control reads go through `load_ctrl_mat`; the 64x4608 `down` split is now a column slice at 0 and 2304 |

`load_ctrl_mat` is the opt-in: it branches on the tensor's actual `ggml_type`. The shipped
model is all-F32 and takes the **identical** path it took before — same `read_f32`
semantics, same `f32_mat`, same bytes into the bank. No flag, no environment variable, no
default change.

### 2.3 `src/bin/serve-500k.rs` (+3)

`const F16_GEMV_SPV` plus one arm in each of the two `dense_mat` selection chains
(`:2229` default, `:2241` `INKLING_DENSE_FAST=1`):

```rust
else if row == k as u64 * 2 { (F16_GEMV_SPV, k, 1) }
```

The row stride is the discriminator, as for every other type. `2k` is unique: Q8_0 is
1.125k, Q6_K 0.828k, Q5_K 0.6875k, Q4_K 0.5625k, IQ3_XXS 0.39k, F32 4k. F16 falls through
to the 3-binding `else` branch of `dense_mat` (grid, signs are IQ3-only), which is the same
path `f32_gemv` takes today.

### 2.4 `shaders/prefill_gemm.comp` (+9)

A `TYPE_F16` branch in the dequant switch (32 values per group = 16 words, two halves each)
and its compile line in the header. Required because `MatGpu::new` builds a prefill GEMM for
every dense matrix, and the control matrices are used at m=64 during prefill.

**Regression proof:** the F32 compile of the edited source is byte-identical to the F32
compile of `HEAD`'s source —

```
HEAD:  13A2C7E20D946DEB252BC379DFD54EA7C4331FD731F48572E249CCDC6CF99C5E
new :  13A2C7E20D946DEB252BC379DFD54EA7C4331FD731F48572E249CCDC6CF99C5E
```

so the new `#elif` is inert for every other type (`results/raw/f16-control/gemm_f32_*.spv`).

## 3. Build proof

```
cd rust-engine
$env:CARGO_TARGET_DIR='target-sub-b2'
cargo build --release --bin serve-500k
```

```
Finished `release` profile [optimized] target(s) in 30.00s
```

exit 0, **87 warnings, none of them on the new code** (they are the long-standing
unused-variable / dead-code set). `Cargo.toml` pins
`[profile.release] opt-level = 2`, which is the O2 build the task requires — no override was
used. Full log: `results/raw/f16-control/build.log`. The binary is
`rust-engine/target-sub-b2/release/serve-500k.exe` (2,649,600 B, 09:22).

`target/release` and `target-serve/release` were **not** touched: every cargo invocation set
`CARGO_TARGET_DIR` in the same shell, the build log shows all dependencies compiling (a
fresh directory), and a scan finds **0 files** in either tree newer than 09:20 (the build
started 09:21). The standalone `prefill-chain` bin (the other consumer of
`prefill-chain.rs`) also still checks: `cargo check --release --bin prefill-chain` exit 0.

## 4. Selecting the arm

The converter is the existing `scripts/gguf_splice.py`, whose `--f16-set ctrl` mode casts
exactly the 144 `loop_{q,k,v,ffn}_ctrl_{down,forget,gain}` tensors and copies everything
else byte for byte:

```
python scripts/gguf_splice.py splice \
  --orig models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
  --out  models/inkling-ptqF16.gguf --f16-set ctrl
```

That command was already run; `models/inkling-ptqF16.gguf` (8,429,614,528 B) is on disk and
is what the PPL row above was measured on. Verified at the tensor level
(`verify-f16-control.txt`):

- 744/744 tensor names and dims identical to the baseline;
- exactly **144** type changes, all `F32 -> F16`, all of them control tensors;
- `loop_msg_query` stays F32 (it is a 4x2304 vector, 0.44 MB, not worth a kernel);
- payload `8,474,257,664 -> 8,417,634,560` = **-56,623,104 B**, exactly 2 B x 28,311,552
  control parameters.

At run time the arm announces itself in the existing per-matrix log:

```
INKLING_MAT_LOG=1  ->  mat ctrl_down_cur  64x2304    0.295 MB ...
```

0.295 MB is the F16 matrix; the F32 baseline prints 0.590 MB. No new flag.

## 5. The A/B, and the gate

Same binary, same checkpoint, same fixed seed, same sampler; the **only** difference is the
model path (the model is positional in `serve-500k`, not a `--model` flag). Run from
`C:\Users\kiash\inkling-500k`, one arm at a time, alone on the card.

```powershell
$exe = 'rust-engine\target-sub-b2\release\serve-500k.exe'
$common = @(
  '--ckpt-dir','results\raw\prefill-chain','--no-wht','--ckpt-tag','q16d1',
  '--ctx','16384','--plan','fixtures\serve-500k-expert-plan.txt',
  '--questions','fixtures\qa-gt16k-serve.tsv','--decode','320','--think-budget','32',
  '--temp','0.6','--top-p','1.0','--effort','high','--skip-fast-check')

# arm A: control (F32 control) — must reproduce the 9/10 reference
& $exe 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf' @common `
  --out results\raw\f16-control\qa-A-f32.txt --jsonl results\raw\f16-control\qa-A-f32.jsonl

# arm B: F16 control
& $exe 'models\inkling-ptqF16.gguf' @common `
  --out results\raw\f16-control\qa-B-f16.txt --jsonl results\raw\f16-control\qa-B-f16.jsonl
```

Notes for whoever runs it:

- `--seed` is deliberately omitted: the sampler default is fixed at
  `0x9e37_79b9_7f4a_7c15` and printed in the log (`serve-500k.rs:4889`). Do not pass
  `--seed 0x...` — the parser is `u64::from_str`, which rejects the `0x` prefix and would
  silently keep the default anyway.
- `--ckpt-dir`/`--ckpt-tag` are shared: the checkpoint holds the 16K document KV, not control
  weights, so both arms must load the same one. Run A first so B reuses it.
- `scripts/qa-d1.ps1` is the same invocation with `$Model` hardcoded at line 31; swap that
  line per arm, or use the two commands above directly.

**Gate, in order:**

1. **PPL**: already met. +0.05% at 4K against the +2% bar (`ppl-4k-F16.log`).
2. **16K QA >= 9/10 at the fixed seed** — the runnable gate. The reference on `q16d1` is
   9/10 (the 10/10 was a D1-build property and is not the bar).
3. If B scores below A on the same seed, the arm is off regardless of the 1.21 ms; a QA
   point is worth 60x the time.

**Expected result: B == A on all ten questions**, because the weights differ in 0.03% of
elements by <=3e-8. If it does not, the cause is not the control precision and the logs
(`qa-A-f32.txt` vs `qa-B-f16.txt`) will say so at the first divergent token.

## 6. What this does not do

- No GPU run was made, so there is no cos/max_abs on the new kernel. The numerical risk is
  bounded by construction (`unpackHalf2x16` is the same primitive the IQ4_XS head and the
  IQ3_XXS kernels already use on this driver, and the dot delta is measured at 3e-7
  relative on the real tensor), but the first real check is the QA arm above.
- The kernel is not faster per byte than `f32_gemv`; it reads half the bytes. The 1.21 ms is
  entirely the byte cut, so it does not depend on the new kernel's instruction count.
- At 16K the control block may sit in the 96 MB Infinity Cache, so the win there is smaller
  than 1.21 ms and is not projected. 500K: 78 -> **76.8 ms / 13.0 tok/s [P]**.
- Dense-FFN F16 (the other 0.029 GB) stays out: it aborts in llama.cpp at the first graph
  build on a mixed-type binary op (`ptq-build.md` §3), and our engine reads those vectors as
  F32 in several places. It is a separate change with 1/6 the bytes.

## 7. Rollback

Revert the three-file diff (`results/raw/f16-control/patch.diff`) and delete the two new
`.spv`. Nothing else references them; the default model never takes the F16 branch, so a
revert cannot change any existing measurement.

---

## Diff summary

```
 rust-engine/shaders/prefill_gemm.comp |  9 +++++   (TYPE_F16 dequant + header comment)
 rust-engine/src/bin/prefill-chain.rs  | 70 ++++++++++++++++++++++++-------
   + GEMM_F16_SPV, + TYPE_F16 const, + cpu_dot_at arm, + load_quant_mat arm,
   + MatGpu::new arm, + f16_mat, + load_ctrl_mat, load_loop rewritten to use it
 rust-engine/src/bin/serve-500k.rs     |  3 ++     (F16_GEMV_SPV + 2 dense_mat arms)
 3 files changed, 69 insertions(+), 13 deletions(-)
 new: rust-engine/shaders/f16_gemv.comp (54 lines) + f16_gemv.spv
 new: rust-engine/shaders/prefill_gemm_f16.spv
```

## Build result

`CARGO_TARGET_DIR=target-sub-b2 cargo build --release --bin serve-500k` ->
`Finished release profile [optimized] target(s) in 30.00s`, exit 0, O2 from
`[profile.release] opt-level = 2`, 87 warnings, none on the new lines.
`cargo check --release --bin prefill-chain` also exit 0. Log: `results/raw/f16-control/build.log`.

## A/B command

```powershell
$exe = 'rust-engine\target-sub-b2\release\serve-500k.exe'
$common = @('--ckpt-dir','results\raw\prefill-chain','--no-wht','--ckpt-tag','q16d1',
  '--ctx','16384','--plan','fixtures\serve-500k-expert-plan.txt',
  '--questions','fixtures\qa-gt16k-serve.tsv','--decode','320','--think-budget','32',
  '--temp','0.6','--top-p','1.0','--effort','high','--skip-fast-check')
& $exe 'models\Inkling-2-Mini-UD-IQ2_XXS.gguf' @common --out results\raw\f16-control\qa-A-f32.txt --jsonl results\raw\f16-control\qa-A-f32.jsonl
& $exe 'models\inkling-ptqF16.gguf'            @common --out results\raw\f16-control\qa-B-f16.txt --jsonl results\raw\f16-control\qa-B-f16.jsonl
```

Expect A = 9/10 (reference) and B = 9/10 or 10/10. Expected 4K PPL delta **+0.05%**
(measured, `ppl-4k-F16.log`); expected weight-term saving **0.1699 GB/token = 1.21 ms** at
140 GB/s [A].
