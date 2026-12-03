# Route C in serve-500k: IQ3 dense + IQ3 head

Date: 2026-12-03. Worktree `C:\Users\kiash\inkling-500k-wt\iq3`, branch `iq3-routec`.
CPU-only work: the PPL job owned the box, so nothing here was executed on Vulkan.
Every arithmetic claim below is a CPU comparison against llama.cpp's own dequantizer.

## 1. What route C actually contains

`models/inkling-ptqC.gguf` is the llama-quantize **IQ3_XXS recipe**, not uniform
IQ3_XXS. The donor came out mixed (docs/ptq-build.md §1):

| tensor group | ggml type | 256-value block | kernel |
|---|---:|---:|---|
| `attn_q`, `attn_k` | 22 IQ2_S | 82 B -> 84 B | `iq2s_gemv` (existing) |
| `attn_v`, `attn_gate` | 18 IQ3_XXS | 98 B -> 100 B | `iq3xxs_rows14` (new) |
| `attn_output` | 21 IQ3_S | 110 B -> 112 B | `iq3s_rows14` (new) |
| `output.weight` | 18 IQ3_XXS | 98 B -> 100 B | `iq3xxs_rows14` (new) |
| loop control (144) | 1 F16 | - | host upcast to F32 |

So "type 18 for q/k/v/o" is the *plan*, not the file. Wiring only type 18 would
have failed at `blk.0.attn_q` (type 22) and `blk.0.attn_output` (type 21).

## 2. The kernels

| shader | rows/WG | notes |
|---|---:|---|
| `iq3xxs_rows14.spv` | 14 at K=2304, 10 at K=3072 | new; IQ3_XXS dense + head |
| `iq3s_rows14.spv` | 14 / 10 | new; IQ3_S dense |
| `iq2s_gemv.spv` | 14 (K=2304) | existing expert kernel, now dense |
| `prefill_gemm_iq3s.spv` | - | new; IQ3_S m>1 GEMM (prefill-chain) |

`iq3_rows14.comp` is one source, compiled twice (`-DTYPE_IQ3XXS`, `-DTYPE_IQ3S`).
A thread handles one 256-value block for **two** rows, so 64 threads cover
`2 * (64 / n_blocks)` rows; the input row is staged once in shared (12 KiB,
covers K<=3072). The shipped `iq3xxs_gemv` dispatched one 64-thread group per
row and only `n_blocks` lanes survive its `b += 64` loop: 9/64 at K=2304. That
is the "IQ3_XXS q ... needs a multi-row IQ3 kernel" item in the log. This is
that kernel.

The head uses the same rows14 kernel. Why not a specialized head kernel:
`n_vocab = 201,024` rows / 1 row-per-WG = 201,024 workgroups in x, above the
65,535 `maxComputeWorkGroupCount[0]` floor this engine already respects
(`grid64` caps at 65535 and uses y). 14 rows/WG is 14,359 groups, fits a 1-D
dispatch, and reuses the decoder the attention path needs anyway. `finaln`
(2304) is the x buffer; `n_unpadded = 200,058` still gates softcap/argmax.

Sign table layout matters: the prefill GEMM and the rows14 kernel index
`KSIGNS` as **one u32 per entry**, which is what `MatGpu` uploads. The old
one-row GEMV read it byte-packed, so `dense_mat` was binding the wrong table
even before route C. The two SPIR-V families are kept separate.

## 3. Loader

- `src/gguf.rs::type_layout`: type 18 was already present (98 B/256). Added
  type 21 (110 B/256); type 22 (82 B/256) was already present.
- `load_quant_mat`: added `TYPE_IQ3S = 21`, `repack_iq3s` to the 112 B word
  layout `[d:4][qs:64][qh:8][signs:32][scales:4]`.
- `MatGpu::new`: grid + sign buffers for 18/21/22; GEMM pipes
  `prefill_gemm_iq3xxs/sp_gen_iq3s/iq2s`.
- `load_loop`: route C's 144 control tensors are F16; `read_f16_as_f32`
  upcasts on the host. The control GEMVs are untouched F32, so the runtime
  control term stays the F32 one (2.020 GB/token, not 1.850). No F16 kernel.

## 4. CPU validation (no Vulkan)

- `scripts/verify_iq3s_layout.py`: 4 real rows of `blk.0.attn_output` decoded
  by a literal transcription of `dequantize_row_iq3_s` and by the packed
  layout the shader indexes. **max_abs 0.000e+00**, dot identical.
- `scripts/verify_iq3xxs_rows14.py`: `attn_v`, `attn_gate`, `output.weight`
  rows against `dequantize_row_iq3_xxs`. **max_abs 0.000e+00**; the row map
  covers 1024/2304/3072/201024 rows exactly once at 14 and 10 rows/WG.
- `scripts/verify_routec_engine.py`: every route-C dense attention / head /
  loop tensor has a wired kernel and a row stride `dense_mat` detects.
- `scripts/gen_iq3s_table.py`: extracts `iq3s_grid[512]` from the reference
  `ggml-common.h` (not retyped).

## 5. Gates (commands and what they mean)

Build (never -O3 on this box):

```powershell
cd C:\Users\kiash\inkling-500k-wt\iq3\rust-engine
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL='2'; $env:CARGO_BUILD_JOBS='1'
cargo build --release --bin serve-500k --target-dir target-iq3
```

500K token, p50 + transcript vs `results/raw/token-bank51-verify.txt`:

```powershell
Set-Location C:\Users\kiash\inkling-500k\rust-engine
C:\Users\kiash\inkling-500k-wt\iq3\rust-engine\target-iq3\release\serve-500k.exe `
  ..\models\inkling-ptqC.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions-1.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt `
  --skip-fast-check --decode 64 --temp 0 --top-p 1.0 --logits-hash `
  --out ..\results\raw\serve-500k\g3-routec.txt
```

16K QA 10/10 (the quality gate). `scripts/bisect-qa.ps1` hardcodes the
baseline IQ2 model, so run the route-C arm directly and score it:

```powershell
Set-Location C:\Users\kiash\inkling-500k\rust-engine
C:\Users\kiash\inkling-500k-wt\iq3\rust-engine\target-iq3\release\serve-500k.exe `
  C:\Users\kiash\inkling-500k\models\inkling-ptqC.gguf `
  --ckpt-dir C:\Users\kiash\inkling-500k\results\raw\prefill-chain --ckpt-tag q16d1 --ctx 16384 `
  --no-wht --plan C:\Users\kiash\inkling-500k\fixtures\serve-500k-expert-plan.txt `
  --questions C:\Users\kiash\inkling-500k\fixtures\qa-gt16k-serve.tsv `
  --decode 320 --think-budget 32 --temp 0.6 --top-p 1.0 --effort high `
  --seed 11400714819323198485 --skip-fast-check `
  --out C:\Users\kiash\inkling-500k\results\raw\iq3-routec\qa-16k-routec.txt
python C:\Users\kiash\inkling-500k\scripts\qa-groundtruth.py `
  --fixture C:\Users\kiash\inkling-500k\fixtures\qa-gt16k.json `
  --transcript C:\Users\kiash\inkling-500k\results\raw\iq3-routec\qa-16k-routec.txt --gate 10
```

Expect exit 0 and `score: 10/10`. A drop names the failing `k01..k10`.

Expected tolerance: **not bit-identical**. The 500K transcript is expected to
differ from `token-bank51-verify.txt`; IQ3 attention + IQ3 head change logits,
and the p50 is the number to compare (baseline 67 ms). The gate that decides
anything is the 16K QA score; text equality is only a regression check for
same-weight runs.

Two caveats, both real:

1. **The checkpoint is baseline-IQ2 KV.** `srv30` and `q16d1` were built by
   prefill-chain from `Inkling-2-Mini-UD-IQ2_XXS.gguf` (`run-q16d1.txt`). serve
   loads those document K/V and computes only the question/answer tokens with
   route-C weights. The gates are therefore checkpoint-relative, not a clean
   end-to-end route-C evaluation. A clean 500K needs the 500K prefill re-run
   with ptqC (the multi-hour GPU job).
2. Route C's own 4K PPL is **9.6470 vs 9.1612 base (+5.3%)**
   (`results/raw/ptq-build/ppl.tsv`), outside the <=+2% PPL gate. The engine
   gate tests integration; it does not rescue route C's quality.

## 6. Status

Built, not run. `serve-500k.exe` and `prefill-chain.exe` compile at opt-level 2
with `CARGO_BUILD_JOBS=1`. No Vulkan device was created in this worktree while
the PPL job ran, so the shader-level behaviour is CPU-verified arithmetic, not
a measured GPU result.
