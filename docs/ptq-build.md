# PTQ build: route B and route C on the CPU, and what the engine actually accepts

Date: 2026-12-03. CPU only: no GPU binary, no cargo build, no Vulkan. Quantizer and
perplexity are `build/b12810-cpu-quant/llama-quantize.exe` and
`llama-perplexity.exe` (llama.cpp 1.1.0-dev, build 12810, commit ca123ba76).

Inputs: `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` (baseline, 744 tensors, 8.474 GB payload),
`models/Inkling-2-Mini-Unbound-v3-Q8_0.gguf` (704 tensors, 8.5 bpw), and
`models/imatrix-Inkling-2-Mini.gguf`.

## 0. How the files were built, and why it is not one `llama-quantize` call

The intended one-liner was `llama-quantize --tensor-type-file ...` with `COPY` for every
tensor that should stay bit-identical. That does not work in this build:

1. **`COPY` is a base type, not a per-tensor type.** `--tensor-type name=COPY` fails with
   `parse_tensor_type: invalid quantization type 'COPY'`, and lowercase `copy` fails too.
2. **Base `COPY` ignores every override.** With `llama-quantize in.gguf COPY`, the dry run
   reports the input size unchanged and `--output-tensor-type` is ignored as well. So
   "copy the experts, re-quantize attention" cannot be expressed in one invocation.
3. **Per-tensor matching is by substring.** `--tensor-type output.weight=IQ3_XXS` also
   rewrites all 24 `blk.N.attn_output.weight` tensors. The dedicated
   `--output-tensor-type` flag is exact and does work.
4. **`llama-quantize` refuses F32 -> F16.** A model containing one F32 tensor, quantized
   with base `F16`, comes out at 32.0000 BPW: F32 tensors are passed through untouched.
5. **NVFP4 has no output type.** The 2.38B expert params stored as NVFP4 cannot be
   reproduced by this quantizer, so re-quantizing the whole model would silently change
   the expert allocation.

So the build is a tensor-level splice, implemented in `scripts/gguf_splice.py`:

1. **extract** the 120 attention matmuls (`attn_{q,k,v,output,gate}.weight`) plus
   `output.weight` into a 0.818 GB subset GGUF, keeping all 63 metadata keys.
2. **quantize** that subset with llama-quantize (74 s route B, 72 s route C, 6 threads).
   The head is pinned with `--output-tensor-type IQ3_XXS`.
3. **splice** the result back into the full model, copy every other tensor byte-for-byte,
   and cast the 144 loop-control tensors F32 -> F16 in the writer.

The splice is verified, not assumed: `scripts/verify_splice.py` hashes tensor payloads in
both files. Experts (one of each stored type: Q2_0, NVFP4, IQ2_S, IQ2_XS), the token
embedding, and a norm tensor are **sha256-identical**; only the three deliberately changed
groups differ. Raw output: `results/raw/ptq-build/splice-verify.txt`.

## 1. The files

| file | on disk | payload | bpw | GB/token | vs 2.811 | attn | head | loop |
|---|---:|---:|---:|---:|---:|---|---|---|
| `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` (baseline) | 8.486 GB | 8.474 GB | 2.60 | **2.811** | - | 7.26 | 4.25 | F32 |
| `models/inkling-ptqB.gguf` | 8.068 GB | 8.056 GB | 2.47 | **1.921** | -0.890 (-31.7%) | IQ3_S 3.65 eff | IQ3_XXS | F16 |
| `models/inkling-ptqC.gguf` | 8.033 GB | 8.021 GB | 2.46 | **1.850** | -0.961 (-34.2%) | IQ3_XXS 3.21 eff | IQ3_XXS | F16 |
| `models/inkling-ptqA.gguf` (fallback) | 8.132 GB | 8.120 GB | 2.49 | **2.047** | -0.764 (-27.2%) | IQ4_XS 4.43 eff | IQ3_XXS | F16 |
| `models/inkling-ptqF16.gguf` (free step) | 8.430 GB | 8.418 GB | 2.58 | **2.641** | -0.170 (-6.0%) | 7.26 | 4.25 | F16 |

`GB/token` is the census sum over the built tensor table (`scripts/ptq_census.py` on each
file): `attn + loop + experts + head + ffn`, with 8/128 experts per visit and 3 visits for
layers 6-17. It is not derived from the file size. The 12 MB difference between "on disk"
and "payload" is the header/tokenizer.

Route B misses 1.9 GB by 21 MB (1.1%). The reason is not attention: 0.028 GB of
non-matmul attention tensors (`attn_*_clip`, `*_inp_norm`, mostly Q8_0/F32 vectors) were
left at their original types and contribute about 0.03 GB/token. Route C passes.

Route A is the quality fallback: attention at IQ4_XS (4.25) plus the same head and loop
changes. It is 0.157 GB/token larger than B and **does not reach 1.9 on its own** (2.047).
It exists to locate the quality cliff between 4.25 and 3.44 bits.

## 2. Exact commands

```
# extract (121 tensors, 0.818 GB)
python scripts/gguf_splice.py extract --src models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
  --names results/raw/ptq-build/names-attn-head.txt --out results/raw/ptq-build/sub-attn.gguf

# route B donor: attention IQ3_S, head IQ3_XXS
build/b12810-cpu-quant/llama-quantize.exe --allow-requantize \
  --imatrix models/imatrix-Inkling-2-Mini.gguf --output-tensor-type IQ3_XXS \
  results/raw/ptq-build/sub-attn.gguf results/raw/ptq-build/donor-B.gguf IQ3_S 6

# route C donor: attention IQ3_XXS, head IQ3_XXS
build/b12810-cpu-quant/llama-quantize.exe --allow-requantize \
  --imatrix models/imatrix-Inkling-2-Mini.gguf --output-tensor-type IQ3_XXS \
  results/raw/ptq-build/sub-attn.gguf results/raw/ptq-build/donor-C.gguf IQ3_XXS 6

# splice: donor attention/head + F32->F16 loop control + original everything else
python scripts/gguf_splice.py splice --orig models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
  --donor results/raw/ptq-build/donor-B.gguf --out models/inkling-ptqB.gguf --f16-set ctrl
python scripts/gguf_splice.py splice --orig models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
  --donor results/raw/ptq-build/donor-C.gguf --out models/inkling-ptqC.gguf --f16-set ctrl
python scripts/gguf_splice.py splice --orig models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
  --out models/inkling-ptqF16.gguf --f16-set ctrl
```

Route C's donor did not come out as uniform IQ3_XXS: llama-quantize applied its IQ3_XXS
mixture and produced 0.264 GB IQ3_XXS + 0.073 GB IQ3_S + 0.073 GB IQ2_S (3.017 effective
bpw). That is the recipe a user gets from `-t IQ3_XXS`, so it is the right thing to test;
route C is therefore "IQ3_XXS recipe", not "uniform 3.0625 on every attention matrix".

Memory: free RAM was 10.2 GB before the first donor; the donor runs peak well under 2 GB
because the subset is 0.818 GB. `llama-quantize` on the full 8.5 GB model was **not**
attempted and is not needed. The splice writer streams 8 MB chunks and peaked under 1 GB
(it converts F32->F16 one tensor at a time). Disk: 84.7 GB free, three outputs 24.5 GB.

## 3. The F16 step: loop control works, dense FFN does not

The free step was built as a separate file (`inkling-ptqF16.gguf`): the 144
`blk.N.loop_{q,k,v,ffn}_ctrl_{down,forget,gain}` tensors (28.3M F32 params, 0.143 GB
store, read 3x per token) cast to F16. `ptq_census` puts it at **2.641 GB/token**, -0.170.

It loads and runs: a 256-token perplexity pass on the B+F16 build completed normally
(PPL 2.3620 at c=256, one chunk, not a gate number).

The dense-FFN half of the free step **does not run**. Casting
`blk.N.ffn_{gate_inp,norm,post_conv,res_query}.weight` to F16 aborts at the first graph
build with:

```
binary-ops.cpp:136: binary_op: unsupported types: dst: f32, src0: f32, src1: f16
```

This is a graph type-matching problem, not a kernel gap: the op takes an F32 activation and
an F16 parameter and ggml's binary op requires matching types. The fix is a cast node or a
mixed-type binary op, i.e. engine work. The 0.029 GB/token it would buy is not worth that
work on its own; the loop-control F16 (0.170) is, and it already works.

## 4. Perplexity

Harness: `llama-perplexity -m <file> -f fixtures/prompt-32k.txt -c 4096 --chunks 1 -t 2`.
`fixtures/prompt-4k.txt` is only 3828 tokens and llama-perplexity refuses a 4096 context on
it (`need at least 8192 tokens`), so the 4K measurement uses the first 4096-token window of
the 32K fixture, which is the text the project's PPL harness already uses at `-c 4096`.
This is one chunk, so the stderr in the log is the text-sampling error, not run noise; the
same text is used for every row.

<!-- PPL-TABLE -->

## 5. Gate and verdict

<!-- VERDICT -->

## 6. What this says about the 1.9 GB plan

<!-- IMPLICATIONS -->

## 7. Next engine work

- **IQ3_XXS GEMV: already in the Rust engine.** `src/bin/graph48.rs:484`,
  `src/bin/layer-attn.rs:426` and the prefill path consume `IQ3XXS_GRID`, and both
  `shaders/iq3xxs_gemv.spv` (decode) and `shaders/prefill_gemm_iq3xxs.spv` (prefill) exist.
  Route C's attention format needs **no new kernel work**.
- **IQ3_S GEMV: not present.** IQ3_S is GGUF type 21, 110 bytes per 256 weights, with a
  different scale/sign layout from IQ3_XXS. Route B needs a new table, repack, CPU row-dot
  and GPU shader, plus a loader entry (`gguf.rs` knows only its byte size). Route B is the
  more expensive route to ship even before its quality is known.
- **F16 GEMV + F16 load for loop control.** `read_f32` (`graph48.rs:901`) requires GGML
  type F32, so the 144 loop-control tensors must be read as F16 and multiplied by an F16
  GEMV. The tensors are small (28.3M params, 0.171 GB/token) but this is the step that
  takes 1.92/1.85 to 1.75/1.68 GB/token. Nothing is wired for it today.
- **Dense FFN F16: leave at F32.** llama.cpp rejects it at the graph level (mixed-type
  binary op); our engine reads the same vectors as F32. It is only 0.029 GB/token.
- **Not needed:** an NVFP4 output path (we never re-quantize the experts), a new expert
  kernel, or any change to the 2-bit expert path. The splice keeps that path bit-identical.

## 8. Reproduce

```
python scripts/gguf_splice.py info --src models/inkling-ptqB.gguf
python scripts/verify_splice.py models/Inkling-2-Mini-UD-IQ2_XXS.gguf models/inkling-ptqB.gguf \
  blk.0.ffn_down_exps.weight blk.5.ffn_down_exps.weight blk.16.ffn_gate_up_exps.weight \
  blk.9.ffn_gate_up_exps.weight token_embd.weight blk.0.ffn_norm.weight
python scripts/ptq_census.py models/inkling-ptqB.gguf
```

Raw: `results/raw/ptq-build/` (`ppl.tsv`, `ppl-4k-*.log`, `donor-*.gguf`,
`census-*.json`, `splice-verify.txt`, `types-*.txt`, `names-*.txt`).
