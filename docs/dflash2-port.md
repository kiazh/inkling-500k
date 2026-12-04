# DFlash 2 drafter: port map, CPU reference, and serve-500k plan

Date: 2026-12-03. Status: **artifact acquired, tensor map confirmed, CPU reference runs and
matches the official implementation to 1e-5 relative, port plan costed.** No GPU work, no
build, no acceptance number claimed.

Artifact: `incoai/Inkling-2-Mini-DFlash2` (Apache-2.0 weights, MIT code), revision
`4f9088ea66c21f2b99ed657d1941c306b03e84d2`, `model.safetensors` 989,975,616 B.
Local: `models/dflash2/`. Reference code: `z-lab/dflash` `dflash/model.py` (saved as
`models/dflash2/ref_dflash_model.py`), llama.cpp PR #33073 / `src/models/dflash2.cpp`
(saved as `models/dflash2/ref_dflash2.cpp`), plus the local `build/llama-master` tree
which already carries `dflash2.cpp` and the `dflash.cpp` graph.

---

## 0. Result in one paragraph

The checkpoint is exactly **494,983,424 parameters in 81 BF16 tensors** (989,966,848 B of
tensor data). It is a 5-layer Qwen3-style backbone over a 2304-wide stream, fed by a
9216->2304 projection of four target hidden taps (visits 5, 23, 41, 48), with two 2-tap
grouped dynamic convolutions per layer, symmetric non-causal sliding-window attention at
2048, a 201024x256 pair of selector codebooks walked greedily at top-16, and a block of 8
(anchor + 7 masks, mask id 200056). It owns **no** embedding and **no** LM head: both are
borrowed from the target, and the Inkling integration **must** apply the target's
`embed_norm` (GGUF `token_embd_norm.weight`) to the borrowed embedding rows, or acceptance
is zero. The numpy reference reproduces the official torch model to 5.6e-4 max abs
(1.1e-5 relative) on the 1-context case and 9.4e-4 (2.5e-5) on the 32-token case, with
identical selector ids and logits agreeing to 8.6e-6.

One measured surprise that changes the port: **the draft backbone has no internal
normalisation between sublayers, and its residual stream is large.** On synthetic taps the
stream reaches `max|x| = 1.04e5` by layer 4 (fp32 run; both implementations agree). fp16
tops out at 65504. The draft residual stream therefore needs fp32 (or at least bf16 range
with an accepted mantissa loss); fp16 is not safe without measuring the real tap range.

---

## 1. Config, exactly

From `models/dflash2/config.json` plus the GGUF metadata of the target:

| Field | Value |
|---|---|
| hidden_size | 2304 |
| num_hidden_layers | 5 (all `sliding_attention`) |
| num_attention_heads | 32 |
| num_key_value_heads | 8 (GQA group = 4) |
| head_dim | 128 (q 4096, k/v 1024, o 2304) |
| intermediate_size | 6912, SwiGLU (silu), no bias anywhere |
| attention | **symmetric** sliding window 2048, **non-causal** (`is_causal: false`) |
| rope | theta 10000, standard HF rotate-half, applied at absolute positions |
| rms_norm_eps | 1e-6 |
| block_size | 8 (anchor + 7 masks) |
| mask_token_id | **200056** |
| conv | kernel 2 taps, group 16 (144 groups), two per layer (pre-attn, pre-MLP) |
| conv projection | 2304 -> 576 = 2 sides x 2 taps x 144 groups, base_kernel [2, 2, 2304] |
| selector rank | 256 |
| selector top-k | 16 |
| codebooks | predecessor [201024, 256], successor [201024, 256] |
| selector hidden proj | 2304 -> 256 |
| softcap | 30.0, **after** the selector correction (`selector_softcap_mode: after_correction`) |
| target_layer_ids | [5, 23, 41, 48] counted in **loop visits**, last = final norm |
| fc | 9216 -> 2304, then RMSNorm (`hidden_norm`) |
| output_multiplier | 1.0 (absent from config, default) |
| input_embedding_scale | 1.0 (absent from config, default) |
| vocab_size | 201024 padded, **200058 valid** (`vocab_size_unpadded`) |

Target loop schedule that makes the taps meaningful: 24 unique layers, `loop.count=3`,
`loop.start=6`, `loop.end=18` -> 6 prelude + 3x12 core + 6 postlude = **48 visits**.
Visit 5 = last prelude layer; 23 = pass 2, core layer 5; 41 = pass 3, core layer 11 (last
core visit); 48 = post-final-norm output. Captures 5/23/41 are **post-residual** states;
48 is the **post-final-norm** state (the sglang patch validates exactly this).

The draft repository contains **no tokenizer** (only `config.json`, `model.safetensors`,
`README.md`, `sglang_inkling_dflash2.py`, one image). The target's tokenizer is required and
is already in the GGUF.

---

## 2. Tensor map: all 81 tensors

`model.safetensors` header: an 8-byte length, then 8,760 B of JSON (data starts at 8,768),
all 81 tensors BF16, no `__metadata__`. 8,768 + 989,966,848 = 989,975,616 B, the file size.
Total **494,983,424 params / 989,966,848 B**.

| tensor | shape | dtype | role |
|---|---|---|---|
| `candidate_selector.hidden_projection.weight` | [256, 2304] | BF16 | selector hidden proj |
| `candidate_selector.predecessor_codebook` | [201024, 256] | BF16 | selector codebook prev |
| `candidate_selector.successor_codebook` | [201024, 256] | BF16 | selector codebook next |
| `fc.weight` | [2304, 9216] | BF16 | fc 9216->2304 |
| `hidden_norm.weight` | [2304] | BF16 | fc norm |
| `layers.0.attention_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (attn) |
| `layers.0.attention_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (attn) |
| `layers.0.input_layernorm.weight` | [2304] | BF16 | input norm |
| `layers.0.mlp.down_proj.weight` | [2304, 6912] | BF16 | mlp down |
| `layers.0.mlp.gate_proj.weight` | [6912, 2304] | BF16 | mlp gate |
| `layers.0.mlp.up_proj.weight` | [6912, 2304] | BF16 | mlp up |
| `layers.0.mlp_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (mlp) |
| `layers.0.mlp_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (mlp) |
| `layers.0.post_attention_layernorm.weight` | [2304] | BF16 | post-attn norm |
| `layers.0.self_attn.k_norm.weight` | [128] | BF16 | q/k norm |
| `layers.0.self_attn.k_proj.weight` | [1024, 2304] | BF16 | k proj |
| `layers.0.self_attn.o_proj.weight` | [2304, 4096] | BF16 | o proj |
| `layers.0.self_attn.q_norm.weight` | [128] | BF16 | q/k norm |
| `layers.0.self_attn.q_proj.weight` | [4096, 2304] | BF16 | q proj |
| `layers.0.self_attn.v_proj.weight` | [1024, 2304] | BF16 | v proj |
| `layers.1.attention_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (attn) |
| `layers.1.attention_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (attn) |
| `layers.1.input_layernorm.weight` | [2304] | BF16 | input norm |
| `layers.1.mlp.down_proj.weight` | [2304, 6912] | BF16 | mlp down |
| `layers.1.mlp.gate_proj.weight` | [6912, 2304] | BF16 | mlp gate |
| `layers.1.mlp.up_proj.weight` | [6912, 2304] | BF16 | mlp up |
| `layers.1.mlp_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (mlp) |
| `layers.1.mlp_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (mlp) |
| `layers.1.post_attention_layernorm.weight` | [2304] | BF16 | post-attn norm |
| `layers.1.self_attn.k_norm.weight` | [128] | BF16 | q/k norm |
| `layers.1.self_attn.k_proj.weight` | [1024, 2304] | BF16 | k proj |
| `layers.1.self_attn.o_proj.weight` | [2304, 4096] | BF16 | o proj |
| `layers.1.self_attn.q_norm.weight` | [128] | BF16 | q/k norm |
| `layers.1.self_attn.q_proj.weight` | [4096, 2304] | BF16 | q proj |
| `layers.1.self_attn.v_proj.weight` | [1024, 2304] | BF16 | v proj |
| `layers.2.attention_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (attn) |
| `layers.2.attention_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (attn) |
| `layers.2.input_layernorm.weight` | [2304] | BF16 | input norm |
| `layers.2.mlp.down_proj.weight` | [2304, 6912] | BF16 | mlp down |
| `layers.2.mlp.gate_proj.weight` | [6912, 2304] | BF16 | mlp gate |
| `layers.2.mlp.up_proj.weight` | [6912, 2304] | BF16 | mlp up |
| `layers.2.mlp_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (mlp) |
| `layers.2.mlp_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (mlp) |
| `layers.2.post_attention_layernorm.weight` | [2304] | BF16 | post-attn norm |
| `layers.2.self_attn.k_norm.weight` | [128] | BF16 | q/k norm |
| `layers.2.self_attn.k_proj.weight` | [1024, 2304] | BF16 | k proj |
| `layers.2.self_attn.o_proj.weight` | [2304, 4096] | BF16 | o proj |
| `layers.2.self_attn.q_norm.weight` | [128] | BF16 | q/k norm |
| `layers.2.self_attn.q_proj.weight` | [4096, 2304] | BF16 | q proj |
| `layers.2.self_attn.v_proj.weight` | [1024, 2304] | BF16 | v proj |
| `layers.3.attention_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (attn) |
| `layers.3.attention_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (attn) |
| `layers.3.input_layernorm.weight` | [2304] | BF16 | input norm |
| `layers.3.mlp.down_proj.weight` | [2304, 6912] | BF16 | mlp down |
| `layers.3.mlp.gate_proj.weight` | [6912, 2304] | BF16 | mlp gate |
| `layers.3.mlp.up_proj.weight` | [6912, 2304] | BF16 | mlp up |
| `layers.3.mlp_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (mlp) |
| `layers.3.mlp_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (mlp) |
| `layers.3.post_attention_layernorm.weight` | [2304] | BF16 | post-attn norm |
| `layers.3.self_attn.k_norm.weight` | [128] | BF16 | q/k norm |
| `layers.3.self_attn.k_proj.weight` | [1024, 2304] | BF16 | k proj |
| `layers.3.self_attn.o_proj.weight` | [2304, 4096] | BF16 | o proj |
| `layers.3.self_attn.q_norm.weight` | [128] | BF16 | q/k norm |
| `layers.3.self_attn.q_proj.weight` | [4096, 2304] | BF16 | q proj |
| `layers.3.self_attn.v_proj.weight` | [1024, 2304] | BF16 | v proj |
| `layers.4.attention_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (attn) |
| `layers.4.attention_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (attn) |
| `layers.4.input_layernorm.weight` | [2304] | BF16 | input norm |
| `layers.4.mlp.down_proj.weight` | [2304, 6912] | BF16 | mlp down |
| `layers.4.mlp.gate_proj.weight` | [6912, 2304] | BF16 | mlp gate |
| `layers.4.mlp.up_proj.weight` | [6912, 2304] | BF16 | mlp up |
| `layers.4.mlp_conv.base_kernel` | [2, 2, 2304] | BF16 | conv base (mlp) |
| `layers.4.mlp_conv.kernel_projection.weight` | [576, 2304] | BF16 | conv proj (mlp) |
| `layers.4.post_attention_layernorm.weight` | [2304] | BF16 | post-attn norm |
| `layers.4.self_attn.k_norm.weight` | [128] | BF16 | q/k norm |
| `layers.4.self_attn.k_proj.weight` | [1024, 2304] | BF16 | k proj |
| `layers.4.self_attn.o_proj.weight` | [2304, 4096] | BF16 | o proj |
| `layers.4.self_attn.q_norm.weight` | [128] | BF16 | q/k norm |
| `layers.4.self_attn.q_proj.weight` | [4096, 2304] | BF16 | q proj |
| `layers.4.self_attn.v_proj.weight` | [1024, 2304] | BF16 | v proj |
| `norm.weight` | [2304] | BF16 | final norm |
| **total** | | | **494,983,424 params / 989,966,848 B** |

### 2.1 Per-role bytes

| role | params | bytes |
|---|---:|---:|
| conv base (attn) | 46,080 | 92,160 |
| conv base (mlp) | 46,080 | 92,160 |
| conv proj (attn) | 6,635,520 | 13,271,040 |
| conv proj (mlp) | 6,635,520 | 13,271,040 |
| fc 9216->2304 | 21,233,664 | 42,467,328 |
| fc norm | 2,304 | 4,608 |
| final norm | 2,304 | 4,608 |
| input norm | 11,520 | 23,040 |
| k proj | 11,796,480 | 23,592,960 |
| mlp down | 79,626,240 | 159,252,480 |
| mlp gate | 79,626,240 | 159,252,480 |
| mlp up | 79,626,240 | 159,252,480 |
| o proj | 47,185,920 | 94,371,840 |
| post-attn norm | 11,520 | 23,040 |
| q proj | 47,185,920 | 94,371,840 |
| q/k norm | 1,280 | 2,560 |
| selector codebook next | 51,462,144 | 102,924,288 |
| selector codebook prev | 51,462,144 | 102,924,288 |
| selector hidden proj | 589,824 | 1,179,648 |
| v proj | 11,796,480 | 23,592,960 |
| **total** | **494,983,424** | **989,966,848** |

### 2.2 Shape of one layer (x5, identical)

| Tensor | Shape | Params |
|---|---|---:|
| `layers.N.self_attn.q_proj.weight` | [4096, 2304] | 9,437,184 |
| `layers.N.self_attn.k_proj.weight` | [1024, 2304] | 2,359,296 |
| `layers.N.self_attn.v_proj.weight` | [1024, 2304] | 2,359,296 |
| `layers.N.self_attn.o_proj.weight` | [2304, 4096] | 9,437,184 |
| `layers.N.self_attn.q_norm.weight` | [128] | 128 |
| `layers.N.self_attn.k_norm.weight` | [128] | 128 |
| `layers.N.mlp.gate_proj.weight` | [6912, 2304] | 15,925,248 |
| `layers.N.mlp.up_proj.weight` | [6912, 2304] | 15,925,248 |
| `layers.N.mlp.down_proj.weight` | [2304, 6912] | 15,925,248 |
| `layers.N.input_layernorm.weight` | [2304] | 2,304 |
| `layers.N.post_attention_layernorm.weight` | [2304] | 2,304 |
| `layers.N.attention_conv.kernel_projection.weight` | [576, 2304] | 1,327,104 |
| `layers.N.attention_conv.base_kernel` | [2, 2, 2304] | 9,216 |
| `layers.N.mlp_conv.kernel_projection.weight` | [576, 2304] | 1,327,104 |
| `layers.N.mlp_conv.base_kernel` | [2, 2, 2304] | 9,216 |
| **per layer** | | **74,046,208** |

Trained structure visible in the weights: `base_kernel[side][tap=0]` has RMS ~1.01 (an
identity pass-through) and `base_kernel[side][tap=1]` RMS 0.06-0.12 (a small cross-position
correction). So the conv is `(1 + d0)*x[t] + (0.06 + d1)*x[t-1]`: a near-identity tap plus a
small previous-position tap, both modulated per 16-channel group by the dynamic projection.
`fc.weight` RMS 0.102, all linear layers 0.078-0.116; `final_norm` is a uniform ~3.93,
`hidden_norm` ~0.97.

---

## 3. CPU reference

`scripts/dflash2_ref.py` - numpy only, float32, streams one layer at a time (no full-model
materialisation), reads BF16 rows straight out of the safetensors mmap, dequantises IQ4_XS
rows of the target GGUF for the borrowed embedding and head.

### 3.1 What it implements

```
taps[ctx,4,2304] -> cat 9216 -> fc (2304x9216) -> hidden_norm  = ctx_kv source
noise = rmsnorm(embed(block_ids), tok_norm)      # 8 rows; Inkling embed_norm
for 5 layers:
    y = rmsnorm(x, input_ln); y, kern = conv_prepare(y)      # 2-tap grouped, block-local
    q = q_norm(q_proj(y)); k = k_norm(cat(k_proj(ctx), k_proj(y))); v = cat(...)
    rope(q at block pos, k at all pos); symmetric |q-k|<2048 mask; GQA x4
    x = x + conv_finish(o_proj(attn), kern)
    y = rmsnorm(x, post_ln); y, kern = conv_prepare_mlp(y)
    x = x + conv_finish(down(silu(gate(y))*up(y)), kern)
h = rmsnorm(x, final_norm)[1:]                   # rows 1..7
logits = softcap30(head(h))[:, :200058]
candidates = top16(logits); walk 7 steps with predecessor codebook x gate x successor
```

The conv is **block-local**: tap 1 reads row t-1 and is zero at row 0 of the block; it does
not reach into the context. The mask is symmetric, so block rows attend to each other and
to the last 2048 context rows, and no row is "future" relative to another.

### 3.2 Two required cases

Seed 20261203, taps ~ N(0, 0.5^2), token positions contiguous.

- **A**: 1 context position (4 taps of 2304), anchor 12345 + 7x mask 200056.
- **B**: 32 context positions (4 taps each), anchor 6789 + 7x mask 200056.

Raw output (`models/dflash2/ref_run.txt`):

```
[   0.00s] loading
[   0.02s] safetensors: 81 tensors, header 8768 B
[   0.88s] embed norm ENABLED (llama.cpp PR #33073 Inkling convention)
[   0.88s] draft ready
[   1.34s] mask self-check OK: 8x2108, row sums 2055..2048
[   1.34s] === A: 1 context position, 4 synthetic taps ===
  taps in            (1, 4, 2304)  -> cat (1, 9216)
  fc                 (1, 9216) @ (9216,2304)^T -> (1, 2304)
  embed(ids)         (8, 2304)  (rmsnorm tok_norm)
  attn mask          (8, 9)  visible/row min=9 max=9
  layer 0 out        (8, 2304)  rms=  416.008 max|x|=    43680.5
  layer 1 out        (8, 2304)  rms=  433.466 max|x|=    45727.6
  layer 2 out        (8, 2304)  rms=  483.478 max|x|=    50893.5
  layer 3 out        (8, 2304)  rms=  732.228 max|x|=    53453.9
  layer 4 out        (8, 2304)  rms= 3064.639 max|x|=    49058.3
[  11.41s]   draft hidden       (8, 2304)  (10063 ms)  rms=3.419
[  17.77s]   logits (7 rows)    (7, 200058)   valid_vocab=200058
  selector pos 0: unary_top=+3.636 score=+5.537 cand[0]=25 chosen=25
  selector pos 1: unary_top=+10.054 score=+14.760 cand[0]=25 chosen=198
  selector pos 2: unary_top=+13.508 score=+6.383 cand[0]=150273 chosen=58
  anchor=12345 mask=200056 x7
  draft ids          [25, 198, 58, 59, 58, 79, 169444]
  top-16 @ pos0      [25, 13033, 17673, 31017, 39377, 66448, 82135, 110874, 144775, 150156, 171853, 172185, 175966, 184921, 185266, 192995]
  logit stats        min=-18.632 max=+16.659 mean=-2.805
[  17.87s] === B: 32-token synthetic sequence ===
  taps in            (32, 4, 2304)  -> cat (32, 9216)
  fc                 (32, 9216) @ (9216,2304)^T -> (32, 2304)
  embed(ids)         (8, 2304)  (rmsnorm tok_norm)
  attn mask          (8, 40)  visible/row min=40 max=40
  layer 0 out        (8, 2304)  rms=  395.896 max|x|=    35398.1
  layer 1 out        (8, 2304)  rms=  453.163 max|x|=    41835.2
  layer 2 out        (8, 2304)  rms=  755.743 max|x|=    68493.8
  layer 3 out        (8, 2304)  rms= 1467.647 max|x|=    74507.3
  layer 4 out        (8, 2304)  rms= 8584.782 max|x|=   104305.5
[  20.62s]   draft hidden       (8, 2304)  (2748 ms)  rms=3.607
[  26.72s]   logits (7 rows)    (7, 200058)   valid_vocab=200058
  selector pos 0: unary_top=+11.116 score=+6.353 cand[0]=220 chosen=196976
  selector pos 1: unary_top=+13.058 score=+3.421 cand[0]=220 chosen=1
  selector pos 2: unary_top=+14.422 score=+12.150 cand[0]=220 chosen=196976
  anchor=6789 mask=200056 x7
  draft ids          [196976, 1, 196976, 263, 149876, 196986, 196980]
  top-16 @ pos0      [59, 220, 18035, 30961, 61983, 145038, 149888, 149897, 149976, 149995, 150054, 155575, 194165, 196976, 196980, 197017]
  logit stats        min=-18.820 max=+18.990 mean=-3.342
[  26.85s] done
```

### 3.3 Is it the real math? Yes - checked against the official torch code

`scripts/dflash2_fullcheck.py` / `dflash2_verify.py` load `ref_dflash_model.py`
(the z-lab file, unmodified), load the same safetensors with `strict=True` (after mapping
the two codebook keys, which the checkpoint stores without a `.weight` suffix), and run the
same inputs. Device: CPU torch 2.15.0, fp32.

| Case | torch rms | numpy rms | max abs diff | relative |
|---|---:|---:|---:|---:|
| A (ctx=1) | 3.4186 | 3.4186 | 5.57e-4 | **1.11e-5** |
| B (ctx=32) | 3.6065 | 3.6065 | 9.43e-4 | **2.50e-5** |

Selector: **identical ids** on both cases (`[25, 198, 58, 59, 58, 79, 169444]` and
`[196976, 1, 196976, 263, 149876, 196986, 196980]`), candidate sets identical; the numpy
head logits agree with a torch re-run of the same IQ4_XS head to 8.6e-6. The residual is
what it is: the official model also produces layer-4 states of order 1e3-1e5 on this input.
That is a property of the checkpoint, not a port bug.

### 3.4 The borrowed tensors

The draft needs exactly three target tensors:

| Need | GGUF tensor | Type / bytes |
|---|---|---|
| noise embedding rows | `token_embd.weight` [2304, 201024] | IQ4_XS, 246,053,376 B |
| embed norm | `token_embd_norm.weight` [2304] | F32, 9,216 B |
| LM head | `output.weight` [2304, 201024] | IQ4_XS, 246,053,376 B |

IQ4_XS dequant was cross-checked against the independent Q8_0 GGUF of the same target
(`scripts/dflash2_q8check.py`): per-row cosine **0.9969** (embedding) and **0.996** (head),
RMS ratio 1.0000. So the dequantiser is right and the borrowed rows are the target's.

Two hard gates that the reference makes explicit:

1. **`embed_norm` is not optional.** The generic HF draft applies no norm
   (`_raw_input_embeddings` is a bare `F.embedding`), but the Inkling converter emits
   `model.embed_norm.weight` and llama.cpp applies `build_norm` before any layer. Without
   it the draft sees a different input distribution and acceptance collapses. Note that the
   norm is applied **before** any scale, and `input_embedding_scale` is 1.0 here.
2. **Valid vocab is 200058, not 201024.** Rows 200058..201023 are padding. The converter
   truncates the codebooks (`data_torch[:hparams["vocab_size"]]`) and the sglang patch
   truncates the head projection. Our engine must do the same for both the candidate top-k
   and the identity embedding lookup.

---

## 4. Port plan for serve-500k (Rust/Vulkan)

### 4.1 New buffers

| Buffer | Shape / dtype | Bytes |
|---|---|---:|
| tap staging | 4 x 2304 fp32 per accepted position | 36.9 KB |
| projected feature ring | 2048 x 2304 fp16 | 9.4 MB |
| draft K/V ring, per layer | 2048 x 1024 fp16, K and V | 8.4 MB |
| draft K/V ring, all layers | 5 x above | 41.9 MB |
| draft weights @2.06 bpw | backbone 392.1M params | 100.9 MB |
| selector codebooks @2.06 bpw | 102.9M params | 26.5 MB |
| head logits / top-k scratch | 8 x 200058 fp32 + 8 x 16 | 6.4 MB |
| draft hidden / conv scratch | 8 x 2304 fp32, 2 x 576 fp32 | 0.08 MB |
| **resident total** | | **~185 MB** |

This must come out of the expert bank or KV (device budget 9.39 GB against a 13.5 GB
working set at 500K), not from free VRAM.

### 4.2 Kernels, in execution order

1. **Tap capture** - at the exit of visits 5, 23 and 41 copy the post-residual row; at 48
   copy the post-final-norm row. 4 x 2304 x 2 B = 18.4 KB per accepted position as an fp16
   copy (36.9 KB if the residual buffer is fp32). The visit index is computed from the loop
   schedule (visit 23 = pass 2, core layer 5), never from the unique layer index. Do this
   with a `vkCmdCopyBuffer` in the visit epilogue, not a new shader.
2. **fc + hidden_norm** - GEMV 9216->2304 over the accepted rows (m <= 8), then RMSNorm.
   Reads 5.5 MB @2.06 bpw. One launch per verify step (not per position).
3. **Draft GEMV set** - per layer: q [4096x2304], k/v [1024x2304], o [2304x4096],
   gate/up [6912x2304], down [2304x6912], 2x conv proj [576x2304]. All m=8, so reuse the
   existing m=1 GEMV with 8 accumulators (the shape `docs/spec-verify.md` prescribes), not
   `prefill_gemm`. The accepted context rows for k_proj/v_proj can be appended to the same
   m, so the ctx append costs no extra weight read.
4. **Conv** - 10 convs per pass (2 per layer), each `out[t,c] = (base0[c] + d[t,0,g])*x[t,c]
   + (base1[c] + d[t,1,g])*x[t-1,c]`, `x[-1] = 0` at block row 0. 8 x 2304 elements per conv;
   fold into the GEMV epilogue if convenient.
5. **SWA attention** - 8 queries x (2048 ctx + 8 block) keys, 32 heads, symmetric mask, GQA
   x4. Reuse `dispatch_fused` (online softmax in registers), never the per-query score
   plane. Reads 8.4 MB per layer.
6. **Selector walk** - 7 strictly sequential steps. Each step: gather 16 successor rows
   (16x256 fp16 = 8 KB), one predecessor row, 16 dot products of 256, add the unary logits,
   `30*tanh(s/30)`, argmax. Keep it in one persistent kernel with 7 internal iterations;
   seven separate launches would add ~7 x 5 us of latency for 57 KB of data.
7. **Accept + rollback** - greedy prefix match of the 7 drafted ids against the target's 8
   posterior argmaxes; bonus = argmax of the target's row at the accepted length (existing
   rule). The draft ring needs no explicit rollback: the next call appends ctx features only
   for the `accepted + 1` produced positions, so rejected rows are never written. Trim the
   target KV to `start + produced` as today.

### 4.3 Bytes per pass, at 140 GB/s

Standalone draft pass (8 rows, k=8):

| Item | Bytes | ms |
|---|---:|---:|
| draft backbone @2.06 bpw (5 layers + convs) | 95.3 MB | 0.68 |
| fc @2.06 bpw | 5.5 MB | 0.04 |
| selector hidden proj + gathered codebook rows | 0.2 MB | 0.00 |
| draft K/V ring read (5 x 8.4 MB) | 41.9 MB | 0.30 |
| target head re-read (246 MB IQ4_XS) | 246.0 MB | 1.76 |
| codebooks, if streamed instead of resident | 26.5 MB | 0.19 |
| **standalone total (codebooks streamed)** | **415 MB** | **2.97** |

Fused with the verifier: the verify pass already runs the target head over its 8 rows; the
draft's 7 rows can ride the **same** `output.weight` read (15 rows, one GEMV). Then the
draft's incremental bytes are only **143 MB = 1.02 ms**, and the head GEMV grows from
1.76 ms (bandwidth-bound at 8 rows) to ~2.4-2.7 ms (approaching compute-bound at 15 rows:
13.9 GFLOP). Net saving ~0.8-1.1 ms per verify step versus a separate draft head pass.

ALU per pass: draft 5.9 GFLOP (5 layers x 8 rows x 74.05M x 2) + head 7.4 GFLOP (8 rows) +
fc 0.34 + attention 0.86 = **14.5 GFLOP**, mostly hidden under the byte stream.
Realistic total: **4-6 ms per verify pass** (8-12% of a 52 ms verify), consistent with
`docs/inkling-speedups-2026.md` §3.5.

### 4.4 fp32, not fp16, for the draft residual

Measured in the reference (both implementations agree): the residual stream reaches
`max|x| = 4.4e4` at layer 0 and `1.04e5` at layer 4 on synthetic taps. fp16 tops out at
65504. There is no normalisation between sublayers, only the final `norm`. Consequences:

- Keep the draft residual stream, the conv coefficients and the attention accumulator in
  fp32. Weights and the K/V ring can stay fp16 (values there are O(1)-O(10)).
- Do not "optimise" the draft to fp16 end-to-end without measuring the real tap range. The
  synthetic range is an upper bound, not a measurement on real Inkling states, but the
  checkpoint gives no headroom guarantee.
- bf16 has the range but only 8 mantissa bits; at 1e5 the ulp is ~390, which would erase the
  signal. fp32 is the correct choice, and it costs almost nothing at m=8.

### 4.5 First GPU gate

1. **Duplicate-token k=4 vs m=1 exactness.** Run the k=4 verify pass with rows 1-3 forced to
   the same token as row 0; require all four logit rows to match the m=1 logits
   bit-exactly over **256 positions, 0 mismatches**. This isolates stride/mask bugs from
   drafter quality (the current k=4 path has 206 argmax mismatches, so this gate is red
   today and must go green before any DFlash number means anything).
2. **Draft tokens/pass on 32 prompts at k=4.** Only after (1). Report the distribution, not
   just the mean, and separately at k=5.

No acceptance number is claimed here. Published H200/BF16/block-8 means are 4.96 GSM8K,
4.97 MATH-500, 4.80 HumanEval, 4.88 MBPP, 3.90 MT-Bench; the k=4 projection of 3.5-4.0 in
`docs/inkling-speedups-2026.md` §3.4 is arithmetic on a Qwen3-4B table, not an Inkling
measurement at 2.06 bpw.

---

## 5. The single biggest unknown

**The IQ2/500K acceptance domain shift.** The drafter was trained on BF16 Inkling hidden
states at <= 4096 tokens. Our target is IQ2_XXS at up to 500K, and the four taps are
exactly the tensors most sensitive to both shifts: they are residual-stream states, so
quantisation noise enters *before* `fc`, and long-context drift changes their distribution.
Nothing public measures DFlash 2 on a quantised target or beyond 4096 tokens, and no public
source reports a per-position hazard for Inkling at all.

Why it is the biggest unknown and not the fp16 issue: the fp16 range is measurable in one
afternoon on the real taps, and the fix (fp32) is free. The domain shift has no fix short of
measurement, and it decides whether the whole port is worth its 185 MB. It is also the only
remaining path to the 2.59 tokens/pass target.

Mitigation if acceptance collapses: the selector is 2.6M params (two 201024x256 codebooks +
a 2304x256 projection) and is the cheapest thing to re-fit on our target's own hidden
states. Re-training the 5-layer backbone is the expensive fallback.

Secondary risks, all cheap to check:

- **RoPE at 500K positions.** The draft runs at absolute positions up to 5e5; only the
  *difference* matters inside a 2048 window, but `pos * inv_freq` in fp32 loses ~0.03 rad on
  the lowest-frequency channel at that range. Compute the angles in fp64 or wrap mod 2*pi.
- **Visit-index mapping.** 48 visits, not 24 layers. A tap taken at the wrong visit silently
  produces a plausible-looking but wrong context.
- **Valid vocab.** 200058, not 201024. Padded head rows can enter the top-16 and poison the
  walk.
- **Codebook key naming.** The checkpoint stores `candidate_selector.predecessor_codebook`
  without `.weight`; a naive loader silently leaves the codebooks at init.

---

## 6. Reproduce

```powershell
# tensor map (81 tensors, per-role bytes)
python scripts/dflash2_map.py --json models/dflash2/tensor_map.json

# CPU reference, both cases (numpy only, ~27 s)
python scripts/dflash2_ref.py

# equivalence against the official torch implementation (needs torch cpu + transformers 5.12.1)
python scripts/dflash2_fullcheck.py
python scripts/dflash2_verify.py

# IQ4_XS dequant cross-check against the Q8_0 GGUF
python scripts/dflash2_q8check.py
```

Artifacts: `models/dflash2/{config.json, model.safetensors, ref_dflash_model.py,
ref_dflash2.cpp, tensor_map.json, ref_run.txt, ref_verify.txt, target_gguf_inv.json}`.

---

## 7. Real-tap probe (Dec 3, worktree `inkling-500k-wt/taps`)

Status: **taps captured, incremental draft selftested exact, acceptance measured
on the 10-question 16K fixture.** No GPU draft kernel; the probe is CPU f32.

### 7.1 Capture

`serve-500k --dump-taps <dir>` writes, per decode step:
`qNN.taps` = 4 x 2304 f32 (visits 5/23/41 post-residual + the post-final-norm
row), `qNN.ids` = the step's argmax, `qNN.meta` = qlen/ctx/base_pos/decode_n.
The visit buffer is the existing `INKLING_VISDUMP` path; no new shader.

Real q16d3 16K taps (q00): visit-5 rms **7.91** max 345.5; visit-23 rms
**3.78** max 140.6; visit-41 rms **3.74** max 194.8; final-norm rms **3.50**
max 61.4. All finite. The synthetic case's 1e5 residual bound is not real:
fp16 staging would have been safe, fp32 is used anyway.

### 7.2 Incremental port

`rust-engine/src/bin/dflash2-accept.rs` runs the draft as the engine would:
fc+hidden_norm on each new tap row, per-layer context K/V in a 2048-slot ring,
then the 8-row block, the head and the selector walk. The selftest reproduces
both numpy oracle id sequences exactly (A `[25,198,58,59,58,79,169444]`,
B `[196976,1,196976,263,149876,196986,196980]`).

### 7.3 Acceptance, greedy target (q16d3, think-budget 32, temp 0)

| drafter | positions | k=4 | k=8 | pos-0 | propose |
|---|---:|---:|---:|---:|---:|
| DFlash 2 | 30 (q00) | **2.90** | **3.40** | 0.90 | 1,241 ms [M] |
| MTP (DSpark) | 552 (10 q) | 2.5435 | (k=7 run) | 0.7029 | 776 ms [M] |

The DFlash 2 full 10-question greedy run was not completed; the 2.90/3.40 is
q00's first 30 positions. The MTP is documented in `docs/mtp-port.md`.

### 7.4 Product path (temp 0.6, greedy draft vs sampled target)

DFlash 2, 554 positions: **1.6805 k=4 / 1.8267 k=8**, pos-0 **0.388**, stub
1.007. The target's temp-0.6 top-1 is only ~39% of its draws on this flat
distribution, so a greedy draft cannot match the sampled token. This is the
accept-rule mismatch, not a drafter failure; the 2.90 control is a greedy
number. A distribution-preserving draft sample + rejection verify is the
correct product rule and is the next engine change.

### 7.5 Gate

1. **0 mismatches / 256**: RED. 16K `--spec-exact 256` = **36 mismatches**
(`results/raw/dflash2-taps/spec16k.stderr.txt`); 500K = **76** (union2).
2. **Acceptance >= 2.59**: DFlash 2 greedy 2.90 passes on q00; the product
   temp-0.6 path is 1.68 and fails. The MTP is 2.5435 and fails by 0.046.
3. **Propose <= 7 ms**: GPU projection ~0.95-1.02 ms incremental [P]; CPU
   probe is 0.6-1.2 s [M].

### 7.6 Reproduce

```powershell
# capture (one GPU job): 10 questions, 128 greedy tokens
scripts\dflash2-taps.ps1 -Tag q16d3 -Decode 128 -Temp 0 -Questions

# acceptance (CPU)
rust-engine\target\release\dflash2-accept.exe --dir results\raw\dflash2-taps-think --skip-forced --stride 2
```

Raw: `results/raw/dflash2-taps-think/{accept-full.log,accept.jsonl}`,
`results/raw/dflash2-taps-t06/`, `results/raw/dflash2-taps/`.
