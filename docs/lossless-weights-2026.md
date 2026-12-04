# Lossless weights 2026: 0.199 GB/token, and it is not compression

Status: literature + CPU measurement, 2026-12-03. **No GPU binary launched, no
cargo build.** Samples total 190 MB read from the shipped GGUF in 4-8 MB chunks.
Tags: **[M]** measured here, **[A]** arithmetic from measured bytes/rates,
**[L]** literature, **[P]** projection.

Artifacts:

- `scripts/lossless-probe.py` — 40 MB/class sampler + H0/H1, zstd -19, xz -6,
  per-lane entropy, F32/F16 format stats.
- `results/raw/lossless-2026/probe.txt` / `probe.json` — its raw output.
- `scripts/lossless-f32-scan.py` — exactness scan of all 518 F32 tensors.
- `results/raw/lossless-2026/f32-bf16-scan.txt` / `.json` — 36,886,016 elements.
- `results/raw/lossless-2026/f32_exact_by_group.json` — the F16-miss breakdown.
- `results/raw/lossless-2026/recode-plan.json` — the byte arithmetic below.

---

## 0. The answer

**Yes, but only one class, and the mechanism is not entropy coding: the F32
tensors are upcast BF16.** Every byte of the 0.398 GB/token F32 term that
matters is a 16-bit value padded to 32 bits. Recoding to BF16 is bit-exact on
100.0000% of the elements in that class, with no exception stream, no
approximate step, and no per-token decompression:

| class | store (MB) | bpw now | GB/token now | recode | GB/token after | saved | ms @140.0 |
|---|---:|---:|---:|---|---:|---:|---:|
| loop control (ctrl_down/forget/gain) | 113.246 | 32.00 | 0.3397 | F32→BF16, 100% exact | 0.1699 | **0.1699** | **1.21** |
| dense FFN (router + post_conv) | 29.196 | 32.00 | 0.0584 | F32→BF16, 100% exact | 0.0292 | **0.0292** | **0.21** |
| attention vectors (F32 part) | 4.073 | 32.00 | ~0.008 | F32→BF16, 100% exact | ~0.004 | ~0.004 | ~0.03 |
| **total** | | | **0.406** | | **0.203** | **0.203** | **1.45** |

The conservative headline is the two ledger rows: **2.811 → 2.612 GB/token,
−0.199 GB (−7.1%), −1.42 ms**, with `max_abs = 0` on the recoded tensor bytes.
The attention-vector row is inside the 1.244 GB attention term and adds at most
0.03 ms; it is not in the 1.42.

Everything else is **0 ms**:

- **IQ2_XXS experts (0.920 GB/token): zstd -19 1.000×, xz -6 1.000×.** The
  format is at its entropy ceiling. Lane-split static coding bounds the gain at
  3.3% (0.030 GB, 0.21 ms), and the decode is per weight, so it would cost more
  than it saves — see §4.
- **IQ4_XS head (0.246 GB/token): zstd 1.001×, xz 1.009×**, lane bound 3.5%
  (0.009 GB, 0.06 ms). 0 ms.
- **Q8_0 attention (0.811 GB/token of the 1.244):** real entropy headroom of
  **6.0%** (7.99 vs 8.5 bpw, 0.049 GB, 0.35 ms), but a fused software decoder
  costs 4-6 ops per weight to buy 0.51 bits per weight. At the measured
  ALU/bandwidth ratio that is break-even at *peak* ALU and 2-4× negative at
  realistic efficiency; both 2026 systems that tried it had to add a hardware
  decode unit (§3). Treat as a kernel experiment worth at most +0.35 ms, not a
  banked win.
- **File-size-only codecs (ZipNN, lmz, zstd/xz on the file): 0 ms.** They
  restore the original bytes; the token then reads the original bytes. The
  arithmetic is in §4.1.

The single most valuable lossless target is therefore **loop control: F32→BF16,
0.170 GB/token, 1.21 ms, zero exceptions**. It is also already built and
running: `models/inkling-ptqF16.gguf` (2.641 GB/token) is the F16 variant of
exactly this step (`docs/ptq-build.md` §3). Switching those 144 tensors from
F16 to BF16 removes the only five thousand subnormal roundings in that build at
the same byte count.

Versus route C: route C is **1.864 GB/token (−33.7%, −6.7 ms)** and lossy
(measured +5.30% 4K PPL for its IQ3_XXS attention donor, 16K QA pending).
Lossless is **−7.1%, −1.42 ms**, and it is not a substitute. It is the part of
route C that was already assumed free — now provably exact. Route C's entire
remaining risk is attention and top-6, not the control tensors.

---

## 1. Why the F32 term is BF16 in disguise

`scripts/lossless-f32-scan.py` reads every one of the 518 F32 tensors and
counts elements that fail an F16 round-trip and elements that fail a BF16
round-trip (round-to-nearest-even on the low 16 mantissa bits). [M]

| group | tensors | MB | elements | fail F16 | fail BF16 |
|---|---:|---:|---:|---:|---:|
| loop ctrl (down/forget/gain) | 144 | 113.2462 | 28,311,552 | 5,062 (0.018%) | **0** |
| dense router (`ffn_gate_inp`) | 24 | 28.3116 | 7,077,888 | 1,453 (0.021%) | **0** |
| attention misc (conv/rel/clip) | 120 | 3.5389 | 884,736 | 29 | **0** |
| dense post-conv | 24 | 0.8847 | 221,184 | 5 | **0** |
| norms | 58 | 0.5345 | 133,632 | 0 | **0** |
| `res_query` | 48 | 0.5161 | 129,024 | 99.99% | 100% |
| `loop_msg_query` | 12 | 0.4424 | 110,592 | 99.99% | 99.998% |
| expert scale / bias | 64 | 0.0328 | 8,192 | 100% | 100% |
| other | 24 | 0.0369 | 9,216 | 0 | **0** |
| **total** | **518** | **147.5441** | **36,886,016** | 0.6895% | 0.6718% |

Two facts decide the design:

1. **The bulk is 100% BF16-exact.** The 0.398 GB/token class (loop + dense)
   is an upcast of a BF16 checkpoint. F32→BF16 is a lossless type change, not
   a rounding.
2. **F16 is *not* 100% exact.** 5,062 loop-control elements and 1,453 router
   elements fail F16 because they are below `2^-14`; all 5,062 loop exceptions
   are F16-subnormal, `|x| ≤ 7.60e-6`, median `2.97e-6`. They are exactly
   representable in BF16 because BF16 keeps F32's 8-bit exponent. This is why
   the existing F16 build measures +0.05% PPL (noise) rather than 0: it rounds
   0.018% of elements at ≤1 ulp. BF16 removes even that.

The only real F32 in the file is `res_query` (0.516 MB, 100% BF16-miss),
`loop_msg_query` (0.442 MB, 99.998% miss), and the expert scale/bias vectors
(0.033 MB). They stay F32. Total 0.99 MB, 0.003 ms/token at 3×.

**Why this exists.** GGUF stores per-tensor types, and the writer that produced
this file upcast the BF16 control/FFN tensors to F32. The file is carrying
0.203 GB/token of zero low mantissa bits. That is the entire lossless prize on
this model: not statistical redundancy, but a format mismatch.

---

## 2. Measured ratios for every active class

Method: for each class, read ≤40 MB of exact on-disk bytes (contiguous spans
from the named tensors, 4 MB `seek`+`read` chunks), then compute order-0 and
order-1 byte entropy, `zstd -19`, `xz -6`, and per-byte-lane entropy inside the
format's block. [M] No tensor is dequantised, so a ratio is a statement about
the bytes the GEMV actually loads.

| class (sample) | MB | H0 b/B | H1 b/B | zstd -19 | xz -6 | format-aware bound | decode MB/s (zstd) |
|---|---:|---:|---:|---:|---:|---|---:|
| F32 loop ctrl | 40.0 | 4.210 | 3.321 | **2.416×** | **2.762×** | 2.88× (F16-ideal 1.388 B/elem) | 307 |
| F32 dense FFN | 27.8 | 4.112 | 3.177 | **2.486×** | **2.782×** | 3.01× (1.330 B/elem) | 255 |
| Q8_0 attention | 40.0 | 7.655 | 7.636 | 1.041× | 1.031× | **1.060×** static ANS | 844 |
| IQ2_XXS experts | 40.0 | 7.952 | 7.941 | **1.000×** | **1.000×** | 1.034× lane split | 2837 |
| IQ4_XS head | 40.0 | 7.851 | 7.806 | **1.001×** | **1.009×** | 1.035× lane split | 2948 |

Reading the table:

- **F32** compresses 2.42-2.78× because two of four bytes are zero *and* the
  exponent is skewed (H(exp) = 3.12 bits for loop, 2.65 for FFN). xz gets
  2.76-2.78×, essentially the F16-entropy limit (2.75×), but it does so by
  modelling the zeros. The clean statement is: the class is 2 B/elem after the
  exact recode, and a DF11-style F16 codec could reach **1.33-1.39 B/elem**
  (11.10 and 10.64 bits) — 30-33% further. That last 30% needs a decode.
- **Q8_0**: `H(q) = 7.663` bits over the 256 int8 codes, and the two fp16 scale
  bytes cost `7.981 + 2.465 = 10.45` bits per 32 weights. A static ANS with
  those marginals is `31.959 B / 34 B = 7.99 bpw`, a **6.0%** cut. zstd finds
  4.1% with no kernel; the extra 2% needs ANS. Order-1 is *lower* than order-0
  (7.636 vs 7.655): there is no exploitable context, only the code marginal.
- **IQ2_XXS**: 7.952 bits/byte, zstd and xz both **1.000×**. Per-lane analysis
  of the 66-byte block: only the fp16-scale high byte is low entropy (3.295
  bits); every other lane is 7.79-8.00. Sum over lanes = 63.85 B, a 3.3%
  ceiling that no byte-oriented codec can reach because the lanes are
  interleaved. The 2-bit grid indices and 256 sign bits are incompressible.
- **IQ4_XS**: 7.851 bits/byte, zstd 1.001×. The 136-byte block has two
  low-entropy lanes (scale high byte 2.03 bits, two scale bytes 4.80 each);
  lane sum 131.34 B = 3.5% ceiling, again unreachable without a format change.

Cross-checks from 2026 literature, independent of this file:

- Rothstein & Rothstein (IJCA 2026) measure the **Q4_K tensor-stream ceiling at
  1.076×**, falling to **1.041-1.045× on whole GGUF artifacts** because Q6_K
  barely compresses (1.01×) [L]. Our Q8_0 1.060× and IQ4_XS 1.035× sit in the
  same band.
- ZipNN reports that "other quantized models using GGUF do not compress at
  all" [L]. Our IQ2_XXS 1.000× is that sentence, measured on our file.
- MINE (2026) says it "considered … GGUF i-quants, but they … did not exhibit
  any entropy headroom (so tuning would most likely have picked the default
  kernels)" [L]. Same conclusion, third source.

---

## 3. Survey 2024-2026: lossless with GPU-side decompression

The question that matters is not "what ratio", but "does the compressed form
stay in VRAM and feed the GEMV". A codec that restores the original tensor to a
global buffer has saved storage, not bandwidth. The table's last column is the
only one that can move the token.

| system | year/venue | mechanism | measured ratio | throughput | hardware | bit-exact | fused into GEMV? |
|---|---|---|---|---|---|---|---|
| **DFloat11** | NeurIPS'25 (v3 Jan'26) | Huffman on the BF16 exponent (≈2.6 of 8 bits), sign+mantissa raw, hierarchical LUT, two-phase kernel, block-level batch | 67.6-69.5% of BF16 = **10.81-11.12 bpw** | up to 21× nvCOMP ANS; +4.1-5.5% latency on DiT | CUDA, A100/A5000 | **yes**, bit-for-bit | **partial** — decompresses a block to HBM, then GEMM; not in the GEMV inner loop |
| **ZipNN** | arXiv'24 / IEEE CLOUD'25 | exponent extraction + Huffman only; byte grouping for "clean" FP32 | BF16 **66.4%**, FP32 **83.2%**, FP16 84.8%, clean FP32 41.8% | 1.65-2.48 GB/s single-thread decode; 80 GB/s @16 workers | CPU (M1 Max, Xeon) | yes | **no** — storage/transfer codec, 0 ms |
| **NeuZip** | arXiv'24 | ANS via nvCOMP, layer-wise dynamic compression | ~15-30% | nvCOMP | GPU | yes | **no** — materialises to global; MINE measures negative single-stream |
| **ZipServ** | ASPLOS'26 | **fixed-length bitmap** encoding of BF16, fused into Tensor-Core GEMM | ~70% of BF16 (~11 bpw), up to 30% smaller | 2.21× cuBLAS per product, 1.22× vLLM e2e | H100-class | yes | **yes** — fixed-length is the enabling choice |
| **MINE** | arXiv 2611.09424 (Nov'26) | dtANS-LLM, 1/2/4 weights per symbol, escapes, auto-tuned per tensor/GPU, fused mvm | 2.1-bit EntQuant at **2.24 bpw** | **2.52×** (RTX 4060 Ti), 1.48× (5090) vs fastest baseline | NVIDIA, vLLM plugin | yes | **yes** — decode in the mvm inner loop |
| **LazyWeights** | arXiv 2611.17108 (Nov'26) | Huffman of deployed 4-bit codes, 32 interleaved lanes, pair symbols, decode unit DRAM→L2 | **5.7-31.4% smaller** at equal PPL | unit: 10-36% faster token; **software-in-GEMV 2.5-3.2× slower** | Orin Nano, ASIC/FPGA | yes | **no** — needs a hardware unit between DRAM and L2 |
| **EntroLLM** | ICASSP'26 | Huffman on 8/4-bit integers, parallel CPU decode | tensor-level 8/4-bit | Jetson CPU | edge CPU | yes | no |
| **Tan et al.** | ISCA'26 | tile-level ANS aligned to GEMM tiling, SGLang | 0.01-0.1 bits from Shannon | up to 1.6× throughput via batch size (Mixtral-176B) | GPU serving | yes | tile-level, batch-oriented |
| **Q4_K limits** | IJCA 2026 | mixture-CDF coder, train/test split by model | bf16 ceiling **1.495×**; Q4_K **1.076×** tensor, **1.041-1.045×** artifact | single-core x86 | CPU | yes | no |
| **ECQ** | GitHub 2026 | rANS on 4-bit codes | claims 1.12-1.17 bits/code, 3.27× | none published | Apple Silicon design only | claimed | claimed, no kernel |
| **LLMZIP** | arXiv 2306.04050 | LLM-as-predictor + arithmetic coding for **text** | text, not weights | — | — | n/a | n/a — wrong object |
| **NyoomFloat12 / Unweight** | 2026 | 12-bit lossless weights / MLP-specific | 12-bit, 22% | — | — | yes | no |

Three lessons, in the order they matter for us:

1. **The ratio comes from exponent/scale redundancy, not from LZ.** Every
   system that reaches 30% on BF16 is coding the exponent; every system that
   runs zstd on the same bytes gets 20-25%. Our F32 term is the extreme case:
   the "exponent" is a whole zero half-word.
2. **Fusion cost is set by the code, not by the ratio.** DFloat11 (Huffman,
   11 bits) and ZipServ (fixed-length bitmap, 11 bits) get the same size;
   only ZipServ's fixed-length form goes inside the GEMM. MINE needs dtANS
   tables and an auto-tuner; LazyWeights needs a decode unit. Variable-length
   codes at ~11 bits are not free.
3. **At 2-4 bits the codes are already near-uniform; the headroom moves to the
   quantizer.** LazyWeights' 5.7-31.4% is mostly its entropy-aware quantizer
   (shared sub-block steps, wider step, GPTQ feedback), not coding the stock
   file; on the stock codes Huffman alone is 6.2-20.7%, and the paper's own
   ablation says the quantizer accounts for 9-12% of the bits. MINE's 2.52× is
   on a 2.1-bit EntQuant checkpoint, not on a GGUF i-quant. Both are lossy
   redesigns, i.e. route-C-shaped work, not lossless-on-our-file work.

**ECQ fails the consistency check.** Its README claims 4-bit codes have
1.12-1.17 bits of entropy (3.27×) and projects 140 tok/s on an M3 Pro. That
would mean ~80% of codes are one symbol. Our Q8_0 measures 7.663 bits over 256
codes, IQ4_XS 7.85 bits/byte, and LazyWeights measures 0.19-0.46 bits/weight of
saving at 4 bits with a *shaped* quantizer. A 3.27× claim on stock 4-bit codes
is not reproducible from the artifacts in that repo (no end-to-end benchmark,
no kernel); it is most likely the entropy of a degenerate min-max code
histogram with the scale stream unaccounted. Do not use it.

**LLMZIP is a text compressor** (LLaMA-7B as a next-token predictor plus
arithmetic coding). It does not compress weights and cannot move a token byte.

---

## 4. What actually helps the token, and the ALU arithmetic

### 4.1 File-size-only is 0 ms, exactly

A lossless codec that round-trips the tensor restores the original bytes. If
those bytes then live in VRAM, the GEMV reads the original 2.811 GB; the only
change is disk and load time. The measured decode rates make the point
absurdly: zstd -19 decompresses at 307 MB/s on the F32 sample and 844 MB/s on
Q8_0; xz -6 at ~45 MB/s. A 2.811 GB/token read would take **9.2 s** (zstd) or
**62 s** (xz) just to decompress, against a 20.08 ms token. Even a hypothetical
10 GB/s decoder costs 281 ms. **File-size-only compression is 0 ms for the
token; say it plainly.**

The one exception is *load-time* recoding, where the smaller form is what
resides in VRAM. That is the F32→BF16 case: the 113 MB tensor becomes 57 MB in
VRAM and the GEMV reads 57 MB. No decompressor exists at token time.

### 4.2 Per-token decode has a hard ALU budget

RX 6700: ~11.3 TFLOPS FP32, 140.6 GB/s measured read → **80 FLOP per byte**,
i.e. 40 ALU ops per 4-byte element, or ~226 GFLOP for a 20.08 ms token. A
weight-load at 140 GB/s costs 7.1 ps per byte; a decode op at peak costs
0.088 ps. The break-even is:

```
bits saved per element  >  ops_per_element × 8 × (140.6e9 / 11.3e12)
                        =  ops × 0.0995 bits
```

With a realistic 25-30% ALU efficiency inside a bandwidth-bound GEMV, multiply
the right side by ~3.5: a 5-op decode needs **~1.7 bits/element saved** to pay
for itself. That single inequality explains the whole table:

| class | bits/element now | realistic saving | decode ops/weight | verdict |
|---|---:|---:|---:|---|
| F32 loop ctrl | 32 | **16.0** (BF16 recode, 0 ops) | 0-1 | **pays, 1.21 ms** |
| Q8_0 attention | 8.5 | **0.51** (ANS) | 4-6 | break-even at peak, negative at 25-30% |
| IQ2_XXS experts | 2.0625 | **0.067** (3.3% lane bound) | 2-5 | negative by 5-10× |
| IQ4_XS head | 4.25 | **0.149** (3.5% lane bound) | 2-4 | negative by 3-6× |

The low-bit formats lose because one byte carries 4-8 weights: a 3% byte saving
is 0.06-0.15 bits per weight, while the decoder spends ops per *weight*. This
is not a property of our file; it is why LazyWeights had to build a hardware
unit and why MINE only wins on a checkpoint whose 2.1-bit codes still have
0.14+ bits of coding slack.

### 4.3 The published evidence agrees

- LazyWeights: software Huffman inside the GEMV is **2.5-3.2× slower** than the
  fixed-width twin on Orin; only the DRAM→L2 unit makes coding a win [L].
- MINE: decompressing to a global buffer (DFloat11, NeuZip, EntQuant) gives
  **negative** single-stream speedups; even its fused dtANS only wins where the
  code distribution is far from uniform [L].
- DFloat11 itself reports 4.1-5.5% *added* latency on diffusion transformers
  and compares against CPU offload, not against an all-resident BF16 model [L].
  Its 30% is a capacity win first.

For our file, the honest reading is: **the only per-token decode that could
pay is the Q8_0 ANS (0.35 ms ceiling, marginal), and the only recode that does
pay is load-time BF16 (1.42 ms, certain).**

---

## 5. The kernel change: smaller than expected

**For the 1.42 ms: no decompress-on-load GEMV is needed.** The change is:

1. **GGUF writer:** cast the 144 loop-control tensors and the 24
   `ffn_gate_inp` + 24 `ffn_post_conv` tensors from F32 to **BF16**
   (`gguf_splice.py --f16-set ctrl` already does the F16 variant; change the
   cast to BF16). Byte count is identical to F16; the 5,062 subnormal
   roundings disappear.
2. **Engine:** the GEMV must accept BF16 weights for those shapes. The file
   already carries 32 BF16 tensors (`attn_sink_proj`), so the type is in the
   loader; the open question is whether the vec-dot path is wired for BF16 on
   these shapes. If it is not, keep the existing F16 build: it runs today, and
   its only deviation is 0.018% of elements at ≤1 F16 ulp, `|x| ≤ 7.6e-6`.
3. **No per-token ALU.** BF16→F32 is a shift/OR (or a free load conversion);
   ≤1 op/element, ≤0.01 ms/token. The current F16 build is the same.

If the engine cannot do BF16 GEMV, the strict fallback is F16 + a sparse
correction stream: 5,062 records of `(row, col, float32 delta)` = **40.5 KB**,
adding `delta * x[col]` to the accumulator. 5,062 FMAs per visit is 0.003 ms.
That is the only "decompress-on-load" work in the whole plan, and it is a
side list, not a codec.

**For the dense FFN, split the set.** `docs/ptq-build.md` §3 records that
casting `ffn_{gate_inp,norm,post_conv,res_query}` together aborts at
`binary_op: unsupported types: dst f32, src0 f32, src1 f16`. That is a
type-matching issue on the elementwise tensors, not the router. `ffn_gate_inp`
is 28.31 MB of the 29.20 MB class and 100% BF16-exact; cast it **alone** and
the 0.20 ms is available without touching the binary op. `res_query` cannot be
cast anyway (100% BF16-miss).

**For Q8_0 (not recommended yet):** a static rANS with the measured marginals,
4-way interleaved, 256-entry decode table, fused into the existing Q8_0 GEMV.
Expected 6.0% fewer bytes for 4-6 ops/weight. Gate it on a kernel microbenchmark
before any model work: if the fused kernel does not beat the stock Q8_0 GEMV at
equal batch, stop. The measured ALU arithmetic says it will be close to zero.

---

## 6. Gate

Weight-level, the gate is already passed and is not statistical:

- `scripts/lossless-f32-scan.py` reads all 36,886,016 F32 elements and asserts
  `max_abs = 0` after BF16 round-trip for the 146.55 MB that is BF16-exact
  (loop ctrl 28,311,552; router 7,077,888; post-conv 221,184; attention misc
  884,736; norms 133,632). No sampling.
- The recoded tensor payload hashes must match the byte-exact BF16 expansion of
  the original F32. `scripts/verify_splice.py` already hashes payloads; add the
  BF16 groups.

End-to-end, `max_abs = 0` on logits is **not automatically implied** by exact
weights: a BF16/F16 vec-dot may accumulate in a different order than the F32
vec-dot. The gate should therefore be:

1. **Tensor bytes:** `max_abs = 0` (proven above).
2. **Logits on a fixed 4K prompt:** `max_abs ≤ 1e-5` (≈1 F32 ulp of a logit);
   `0` if the engine keeps the F32 reduction order for these small matvecs.
   Report the number, do not assume it.
3. **16K QA: 10/10.** For this step it cannot fail for weight-precision
   reasons; it is a regression check on the loader, not a quality test.
4. **Paired 4K PPL:** delta within the harness noise. The existing F16 build
   measured +0.05% (9.1656 vs 9.1612, one chunk), consistent with noise and
   with the 0.018% subnormal roundings; BF16 should be closer to 0.

The Q8_0 experiment (if run) needs the same gate plus a throughput win; a
6% byte cut that loses 10% tok/s is a fail.

---

## 7. Versus route C

| | GB/token | vs 2.811 | ms @140.6 | quality | gate |
|---|---:|---:|---:|---|---|
| baseline | 2.811 | — | 20.08 | — | — |
| **lossless (this doc)** | **2.612** | **−7.1%** | **18.66** | **bit-exact weights** | tensor max_abs 0 + QA 10/10 |
| route C (attn 4.25 + F16 + top-6) | 1.864 | −33.7% | 13.42 | +5.30% 4K PPL measured (attn IQ3_XXS donor); K=6 P(+2%)≈0.35 | PPL + 16K QA |
| route C with the control step proven exact | 1.864 | −33.7% | 13.42 | same minus one risk term | attention + router only |

Lossless cannot reach route C: 0.199 GB is 21% of route C's 0.947 GB. It is not
a competing route; it is the free first step of every route. The useful new
statement is that route C's 0.2 GB control term carries **zero** quality risk,
so the 16K QA gate is now a test of attention and top-6 only. That is a
cleaner experiment than the one currently written down.

At the real token (71-78 ms), 1.42 ms is **1.8-2.0%**, about +1.3 tok/s at
72 tok/s. It is small. It is also the only lossless millisecond on the table.

---

## 8. What would change the answer

- **A fixed-length bit-plane codec for Q8_0.** ZipServ's lesson is that
  fixed-length codes fuse; variable-length ones do not. Q8_0's 6% headroom is
  a marginal-value code, so a fixed-length scheme cannot capture it. Dead end
  unless the format changes.
- **A decode unit between memory and L2.** LazyWeights' 0.2 mm² ASIC is the
  existence proof that 4-8 bit codes can be decoded at DRAM rate. The RX 6700
  has no such unit, and no shader can emulate one at 140 GB/s for 5 ops/weight
  (the arithmetic in §4.2). This is a hardware constraint, not a kernel gap.
- **The PCIe-streaming regime.** If weights are streamed from host RAM at
  ~12 GB/s rather than read from VRAM at 140 GB/s, every compression ratio
  becomes a bandwidth multiplier and all of the above inverts. The current
  2.811 GB/token at 140 GB/s is not PCIe; if a future 500K schedule streams,
  re-run this analysis with β = 12 GB/s.
- **A quantizer that shapes codes, not a codec.** LazyWeights' 5.7-31.4% comes
  mostly from making the codes compressible (shared steps, wider step, GPTQ
  feedback). That is lossy and it overlaps route C. It is the right next
  experiment if the goal is bytes, but it is not lossless.
- **A wider F32-class audit in other models.** The 50% recode generalises to
  any GGUF whose F32 tensors were upcast from BF16. It is worth adding
  `lossless-f32-scan.py` to the model-admission checklist: a file that carries
  BF16-in-F32 is leaving 7% of its token on the floor for free.

---

## 9. Bottom line

1. **Lossless can reduce token bytes read, but only by removing precision the
   model does not use.** Here that is 0.199 GB/token (7.1%, 1.42 ms): the F32
   loop-control and dense-FFN tensors are 100% BF16-exact.
2. **The 2-4 bit block formats have no usable lossless headroom.** IQ2_XXS
   1.000×, IQ4_XS 1.001×, lane bounds 3.3-3.5%, and the decode cost per weight
   exceeds the saving. Q8_0's 6.0% is the only real bound, and it is
   break-even at best without a hardware decoder.
3. **File-size-only compression is 0 ms for the token.** ZipNN/lmz/zstd reduce
   disk and load time; they restore the original bytes to VRAM.
4. **The single most valuable lossless target is loop control F32→BF16:
   0.170 GB/token, 1.21 ms, zero exceptions, no new kernel.** The F16 variant
   is already built and running; BF16 makes it exact at the same size.
5. **Route C is 5× larger and lossy.** Lossless is not a substitute; it is the
   provably-free first 0.2 GB of it.

*It is never a no: the next representation is a BF16 type tag, and it is
already in the file.*
