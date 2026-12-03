# PTQ build: routes B and C on the CPU, and the measured quality frontier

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
| `models/inkling-ptqBn.gguf` | 8.137 GB | 8.125 GB | 2.49 | **1.989** | -0.822 (-29.2%) | IQ3_S 3.65 eff | 4.25 | F16 |
| `models/inkling-ptqAn.gguf` | 8.200 GB | 8.188 GB | 2.51 | **2.116** | -0.695 (-24.7%) | IQ4_XS 4.43 eff | 4.25 | F16 |
| `models/inkling-ptqCn.gguf` | 8.102 GB | 8.090 GB | 2.48 | **1.919** | -0.892 (-31.7%) | IQ3_XXS 3.21 eff | 4.25 | F16 |
| `models/inkling-ptqA.gguf` | 8.132 GB | 8.120 GB | 2.49 | **2.047** | -0.764 (-27.2%) | IQ4_XS 4.43 eff | IQ3_XXS | F16 |
| `models/inkling-ptqH.gguf` | 8.361 GB | 8.349 GB | 2.56 | **2.572** | -0.239 (-8.5%) | 7.26 | IQ3_XXS | F16 |
| `models/inkling-ptqF16.gguf` | 8.430 GB | 8.418 GB | 2.58 | **2.641** | -0.170 (-6.0%) | 7.26 | 4.25 | F16 |

`GB/token` is the census sum over the built tensor table (`scripts/ptq_census.py` on each
file): `attn + loop + experts + head + ffn`, with 8/128 experts per visit and 3 visits for
layers 6-17. It is not derived from the file size. The 12 MB difference between "on disk"
and "payload" is the header/tokenizer.

Route B misses 1.9 GB by 21 MB (1.1%). The reason is not attention: 0.028 GB of
non-matmul attention tensors (`attn_*_clip`, `*_inp_norm`, mostly Q8_0/F32 vectors) were
left at their original types and contribute about 0.03 GB/token. Route C passes the byte
target.

Bn and Cn exist because the head change turned out to be the dominant quality cost. They are
the same attention cuts with `output.weight` left at IQ4_XS: 68-88 MB larger, no head risk.
H isolates the head alone. The two Bn/Cn rows are the ones that matter for a passing route.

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
(it converts F32->F16 one tensor at a time). Disk: 84.7 GB free; the seven outputs total
about 57 GB.

## 3. The F16 step: loop control works, dense FFN does not

The free step was built as a separate file (`inkling-ptqF16.gguf`): the 144
`blk.N.loop_{q,k,v,ffn}_ctrl_{down,forget,gain}` tensors (28.3M F32 params, 0.143 GB
store, read 3x per token) cast to F16. `ptq_census` puts it at **2.641 GB/token**, -0.170.

It loads and runs: a 256-token perplexity pass on the loop-control-F16 build completed normally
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
This is one chunk, so the `+/-` column is the text-sampling error of the absolute PPL, not
the error of the difference: every model sees the identical token sequence, so the paired
delta is far tighter than that column suggests. The absolute value (9.16) is also not the
project's 8.3848, which was measured on 4 chunks with q4 KV and flash attention on the GPU;
only the deltas below are comparable to anything.

| model | attention | head | loop | GB/token | 4K PPL | delta | gate |
|---|---|---|---:|---:|---:|---:|---|
| baseline IQ2 | 7.26 | 4.25 | F32 | 2.811 | 9.1612 | - | - |
| F16 loop only | 7.26 | 4.25 | F16 | 2.641 | 9.1656 | **+0.05%** | **PASS** |
| H: head only | 7.26 | 3.06 | F16 | 2.572 | 9.3109 | **+1.64%** | **PASS** |
| A: attn IQ4_XS | 4.43 | 3.06 | F16 | 2.047 | 9.3972 | **+2.58%** | fail |
| B: attn IQ3_S | 3.65 | 3.06 | F16 | 1.921 | 9.4716 | **+3.39%** | fail |
| C: attn IQ3_XXS | 3.21 | 3.06 | F16 | 1.850 | 9.6470 | **+5.30%** | fail |
| Cn: attn only | 3.21 | 4.25 | F16 | 1.919 | 9.4884 | **+3.57%** | fail |
| Bn: attn only | 3.65 | 4.25 | F16 | 1.989 | 9.3245 | **+1.78%** | **PASS** |
| An: attn only | 4.43 | 4.25 | F16 | 2.116 | 9.2392 | **+0.85%** | **PASS** |
| Bn + top-6 | 3.65 | 4.25 | 6 | 1.759 | 9.4270 | **+2.90%** | fail |
| An + top-6 | 4.43 | 4.25 | 6 | 1.886 | 9.4245 | **+2.87%** | fail |

Top-6 is not a file: it is `--override-kv inkling2_loop.expert_used_count=int:6` at load
time on the same Bn/An files. The byte model takes 6/8 of the expert term, so Bn 1.989 ->
1.759 and An 2.116 -> 1.886.

The two changes decompose almost exactly additively:
head 4.25->3.06 = **+1.64%** (H), attention 7.26->3.21 = **+3.57%** (Cn),
and both = **+5.30%** (C) against 1.64 + 3.57 = 5.21 predicted. The attention-only costs are
now measured directly: **+0.85% at 4.43** (An) and **+1.78% at 3.65** (Bn).

This is the important result of the whole exercise: **the head cut is the worst buy in the
budget.** It is 0.069 GB for +1.64% (2.4% per 0.1 GB), worse than attention at 4.43 (0.16%)
or at 3.65 (0.73%), and both 1.9 GB routes (B and C) pay it before any attention bit is
removed.

## 5. Gate and verdict

**No configuration at or below 1.9 GB passes the +2% gate.**

| route | attn eff | head | top-k | GB/token | 4K PPL | delta | gate |
|---|---|---:|---:|---:|---:|---:|---|
| **Bn** | 3.65 | 4.25 | 8 | **1.989** | 9.3245 | **+1.78%** | **PASS** |
| **An** | 4.43 | 4.25 | 8 | **2.116** | 9.2392 | **+0.85%** | **PASS** |
| H (head only) | 7.26 | 3.06 | 8 | 2.572 | 9.3109 | +1.64% | PASS |
| F16 loop only | 7.26 | 4.25 | 8 | 2.641 | 9.1656 | +0.05% | PASS |
| B (requested) | 3.65 | 3.06 | 8 | 1.921 | 9.4716 | +3.39% | FAIL |
| C (requested) | 3.21 | 3.06 | 8 | 1.850 | 9.6470 | +5.30% | FAIL |
| Cn | 3.21 | 4.25 | 8 | 1.919 | 9.4884 | +3.57% | FAIL |
| A | 4.43 | 3.06 | 8 | 2.047 | 9.3972 | +2.58% | FAIL |
| Bn + top-6 | 3.65 | 4.25 | **6** | 1.759 | 9.4270 | +2.90% | FAIL |
| An + top-6 | 4.43 | 4.25 | **6** | 1.886 | 9.4245 | +2.87% | FAIL |

**Go/no-go: no-go for 1.9 GB. Go for 1.989 GB (Bn) or 2.116 GB (An).**

- Every build at or below 1.9 fails: C at +5.30%, Bn+top-6 at +2.90%, An+top-6 at +2.87%.
- The best passing build is **Bn at 1.989 (-29.2%, +1.78%)**, 89 MB above the target.
- The cheapest passing build is **An at 2.116 (-24.7%, +0.85%)**, and it needs **no new
  quantization kernel**: attention IQ4_XS is the format the head already uses.
- The free step (loop control F32 -> F16) is genuinely free: 2.641 GB, +0.05%. Ship it
  regardless of everything else.
- B and C fail at 4K, so their 32K runs are moot: the gate is conjunctive and cannot be
  recovered by a better long-context result.

### The 32K gate cannot be run on this box

`llama-perplexity` allocates a logits buffer of `n_ctx x n_vocab x 4` bytes. The vocabulary
is 201,024, so the buffer is 3.3 GB at 4K, 6.6 GB at 8K, 13.2 GB at 16K and **26.3 GB at
32K**. The 32K run aborts 7 s after tokenization with exit code -1073740791 (0xC0000409
fail-fast) and no OOM message. This reproduces the project's earlier finding in
`cross-pass-kv.md` ("32K-context PPL was not measurable").

Full 32K requirement: **26.3 GB logits + 8.47 GB weights + ~0.9 GB KV = ~36 GB**, so the
stock tool needs a 40-64 GB box at this vocabulary. On 16 GB the only context that reliably
runs is 4K (3.3 + 8.5 + 0.2 = 12 GB, which is what produced the table above).

8K was attempted as the largest feasible proxy and also failed: it ran 521 s into the first
chunk and died (exit -1, log ends at `calculating perplexity over 1 chunks, n_ctx=8192`).
Its footprint is 6.6 GB logits + 8.4 GB weights = 15.0 GB against 15.9 GB total, and another
session's perplexity process held 6.2 GB at the time; even alone it would be at the edge.

The smallest thing that would work at 32K is not a flag: it is a per-token NLL loop that
keeps only the last-position logits (8.4 GB + a few MB), either as a patch to
llama-perplexity or as the Rust engine's own PPL path. Until then the 32K gate is open for
tooling reasons, not because of a model result. It does not affect the 4K verdict: B and C
already fail at 4K.

## 6. What this says about the 1.9 GB plan

The budget needs 0.911 GB/token (2.811 -> 1.900). Measured cost of each lever at 4K:

| change | GB/token saved | 4K PPL cost | cost per 0.1 GB |
|---|---:|---:|---:|
| loop F32 -> F16 | 0.170 | +0.05% | 0.03% |
| attn 7.26 -> 4.43 (IQ4_XS) | 0.525 | +0.85% (An) | 0.16% |
| attn 4.43 -> 3.65 (IQ3_S) | 0.127 | +0.93% (Bn - An) | 0.73% |
| head 4.25 -> 3.06 | 0.069 | +1.64% (H) | 2.4% |
| top-6 (8 -> 6 experts) | 0.230 | +2.01% at An, +1.10% at Bn | 0.9% / 0.5% |

The first 0.695 GB (loop F16 + attention to 4.43) costs +0.90%. The next 0.127 GB to 3.65
costs +0.93%. The last 0.089 GB to the target costs 1.6-2.0%. That is the whole story: the
marginal price of the final 90 MB is 20x the marginal price of the first 500 MB.

The top-6 interaction is not additive and runs the wrong way: it costs +1.10% on Bn
(attention 3.65) but +2.01% on An (attention 4.43). Dropping two experts hurts more when
attention is sharper. That is why An+top-6 (1.886 GB) is +2.87% while Bn+top-6 (1.759 GB) is
+2.90% - 127 MB more compression for 0.03 points more PPL, because the two cuts trade
against each other.

**1.9 GB and +2% are therefore mutually exclusive on this model by about 90 MB and 0.9
points of PPL.** The passing frontier is Bn at 1.989; the sub-1.9 frontier is An+top-6 at
1.886 and +2.87%. There is no unmeasured format left in this family.

What would change it: a 2-bit codec with a better rate-quality point on attention (the
CurveTQ/SAGE class, 95%+ at 2.25 bpw whole-model) - a decoder project; or a trained student
that removes the 3x loop re-read of the 1.70 GB dense term - a training project. Neither is
a quantize command.

## 7. Next engine work, in ship order

1. **F16 GEMV + F16 load for loop control.** `read_f32` (`graph48.rs:901`) requires GGML
   type F32, so the 144 loop-control tensors must be read as F16 and multiplied by an F16
   GEMV. Worth 0.171 GB/token for +0.05%. This is the prerequisite for both passing routes.
2. **Nothing new for An.** Attention IQ4_XS is the format the head already uses; the IQ4_XS
   GEMV and repack are in the engine. An = F16 loop + attention re-quantized into an
   existing format: **2.116 GB (-24.7%) at +0.85%, no new quantization kernel.**
3. **IQ3_S GEMV for Bn.** GGUF type 21, 110 bytes per 256 weights, with a different
   scale/sign layout from IQ3_XXS. It buys the extra 0.127 GB (Bn 1.989 vs An 2.116) for
   +0.93% more PPL. The 256-entry IQ3XXS grid in `src/bin/iq3_table.rs` is not reusable;
   IQ3_S needs its own grid, repack, CPU row-dot, GPU shader and a `gguf.rs` loader entry.
4. **IQ3_XXS is already supported** (`graph48.rs:484`, `layer-attn.rs:426`,
   `shaders/iq3xxs_gemv.spv`, `shaders/prefill_gemm_iq3xxs.spv`), but the route that uses it
   (C) fails at +5.30%. Support is not the problem; quality is.
5. **top-6 is an engine option, and it is measured too expensive.** llama.cpp's
   `--override-kv inkling2_loop.expert_used_count=int:6` works and costs +1.10% (at IQ3_S
   attention) to +2.01% (at IQ4_XS attention). It is not a path to 1.9 at this quality.
6. **Dense FFN F16: leave at F32.** Blocked in llama.cpp by a mixed-type binary op; our
   engine reads the same vectors as F32. It is 0.029 GB/token.

Not needed: an NVFP4 output path (we never re-quantize the experts), a new expert kernel,
or any change to the 2-bit expert path. The splice keeps that path bit-identical.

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
