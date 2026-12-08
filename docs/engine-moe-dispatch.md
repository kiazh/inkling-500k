# MoE dispatch in llama.cpp Vulkan at 7a7142b: what it actually does

Scope: `C:\Users\kiash\inkling-500k\build\llama-qwen4` (commit `7a7142b20`, Dec 4 2026),
`ggml/src/ggml-vulkan/ggml-vulkan.cpp`, model Qwen4-35B-A3B `UD-IQ1_S`, RX 6700 (gfx1031),
Windows. No source files were modified.

Labels: **[R]** read from this tree, **[M]** measured on this box today, **[A]** arithmetic
from measured numbers, **[U]** from an upstream discussion (not verified in this tree).

---

## TL;DR

1. **There is no per-expert dispatch loop for decode.** `MUL_MAT_ID` is dispatched once per
   graph node; the 8 active experts become `grid.y` inside one dispatch
   (`mul_mat_vec_base.glsl:50,67`). One token runs **120** `MUL_MAT_ID` dispatches
   (40 MoE layers x 3 matrices), not 984. **[R] + [M]**
2. **The MoE matmul is 2.47 ms/token, not 13 ms.** Measured with `GGML_VK_PERF_LOGGER`
   on a real decode step: 120 dispatches, 2.47 ms, 12.4% of a 20.0 ms token. **[M]**
3. **The 20.0 ms token at ctx 2048 runs at 49.5 tok/s**, i.e. the whole non-attention base
   of the 37.6 ms figure is only 20 ms. The remaining ~17.4 ms at 262,144 is the QSA /
   long-context attention chain, not dispatch. **[M] + [A]**
4. **MMVQ is used** for `MUL_MAT_ID` at batch 1 (`ggml_vk_use_mul_mat_vec_id`, ids->ne[1] <= 8).
   IQ1_S/IQ1_M additionally get the int8-dot (`q8_1`) variant; IQ2_XXS/IQ2_XS do **not** and
   fall back to f32 activations. Turning int8 dot off costs IQ1_S 43% (15.97 -> 22.80 us). **[R] + [M]**
5. **No small MoE patch reaches the 13 ms.** The largest MoE-only lever I can bound is the
   gate/up merge: 120 -> 80 dispatches, ~0.3-0.5 ms (1-2%). The real reducible terms are the
   ~1,490 elementwise/control dispatches (7.1 ms/token) and the long-context indexer.

---

## 0. How this was measured

Artifacts (raw, on this box):

- `C:\Users\kiash\AppData\Local\Temp\opencode\vkperf.txt` - default build, one decode step
- `C:\Users\kiash\AppData\Local\Temp\opencode\vkperf_noint.txt` - `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`
- `C:\Users\kiash\AppData\Local\Temp\opencode\vkperf_nofuse.txt` - `GGML_VK_DISABLE_FUSION=1`

Command (identical for all three, env changed per run):

```
set GGML_VK_PERF_LOGGER=1
set GGML_VK_PERF_LOGGER_FREQUENCY=1
llama-cli.exe -m models\qwen4\iq1s\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf ^
  -ngl 99 -ot per_layer_token_embd=CPU --fit off -fa on -ctk q4_0 -ctv q4_0 ^
  -c 2048 -b 512 -ub 128 -t 6 -np 1 -p "hi" -n 1 --no-warmup
```

Baseline speed, same flags, no logger: `-n 32` gives **49.5 tok/s** (20.2 ms/token) at
ctx 2048. `GGML_VK_PERF_LOGGER` sums to 19.96 ms of kernel time for the same graph, so
there is **~0.2-0.3 ms of inter-dispatch gap per token** in the short-context case. The
serial logger adds `ggml_vk_sync_buffers` per node, so use it for *counts and relative
times*, not for wall time.

The perf logger aggregates by node name and prints `name: count x avg us = total us`
(`ggml-vulkan.cpp:18758-18801`), and the name carries `n_expert` and `batch` for
`MUL_MAT_ID` (`ggml-vulkan.cpp:18812-18827`). One printed block is exactly one
`ggml_backend_vk_graph_compute`, i.e. one decode token (`TOPK_MOE = 40`, `FLASH_ATTN = 10`,
`ROPE = 40`, `CONCAT = 41` = one pass over 41 blocks).

Measured per-token profile (ctx 2048, one token):

| group | dispatches | time (us) | share |
|---|---|---|---|
| dense `MUL_MAT_VEC` (weights) | 536 | 8473 | 42.5% |
| **MoE `MUL_MAT_ID`** | **120** | **2473** | **12.4%** |
| flash attention | 10 | 1079 | 5.4% |
| indexer + top-k + top-k-mask | 30 | 218 | 1.1% |
| GDN / SSM | 60 | 635 | 3.2% |
| everything else (elementwise, copies, routing, norms) | 1491 | 7081 | 35.5% |
| **total** | **2247** | **19959** | |

1,467 of those 2,247 dispatches average <= 6 us and sum to 5.96 ms; 1,250 of them average
<= 4.6 us and sum to 4.80 ms. That tail is launch-bound, and it is **not** MoE.

---

## 1. How `MUL_MAT_ID` is actually dispatched

### 1.1 Entry point

`ggml-vulkan.cpp:14788-14791` routes the op:

```cpp
case GGML_OP_MUL_MAT_ID:
    ggml_vk_mul_mat_id(ctx, compute_ctx, cgraph, node_idx);
```

`ggml_vk_mul_mat_id` (`9288-9305`) picks one of two implementations:

```cpp
if (ggml_vk_use_mul_mat_vec_id(cgraph, node_idx)) {
    ggml_vk_mul_mat_vec_id_q_f16(ctx, subctx, cgraph, node_idx);   // MMVQ / mat-vec
    ...
} else {
    ggml_vk_mul_mat_id_q_f16(ctx, subctx, src0, src1, src2, dst);  // tiled matmul
}
```

and the gate is (`9278-9282`):

```cpp
static bool ggml_vk_use_mul_mat_vec_id(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * ids  = dst->src[2];
    return ids->ne[1] <= 8 && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
                               src0->type == GGML_TYPE_F8_E4M3 || ggml_is_quantized(src0->type));
}
```

`ids` has shape `[n_expert_used, n_tokens]` (`ggml.c:3511-3516`), so at decode
`ids->ne[1] == 1` and the mat-vec path is always taken. The perf logger confirms it: the
node name is `MUL_MAT_ID_VEC`, which is emitted only when `src[2]->ne[1] == 1`
(`18818-18823`).

### 1.2 Where the loop lives (and it is not over experts)

`ggml_vk_mul_mat_vec_id_q_f16`, lines `9250-9268`:

```cpp
// Loop over the batch dimension
for (uint32_t expert_i1 = 0; expert_i1 < nei1; ++expert_i1) {
    const vk_mat_vec_id_push_constants pc = { ..., (uint32_t)nei0, (uint32_t)ne11, expert_i1, nbi1 };
    ggml_vk_dispatch_pipeline(ctx, subctx, dmmv, {...}, pc,
                              { groups_x, (uint32_t)nei0, groups_z });
}
```

`nei1 = ids->ne[1]` (`9054`) = **n_tokens**, and `nei0 = ids->ne[0]` (`9053`) = n_expert_used.
The loop is over the token/batch dimension, one iteration at decode. The experts are the
**grid Y dimension**, resolved inside the shader:

```glsl
// mul_mat_vec_base.glsl:50
const uint expert_i0 = gl_WorkGroupID.y;
...
// mul_mat_vec_base.glsl:67
const int expert = data_ids[expert_i0 + p.expert_i1 * p.nbi1];
```

So one `MUL_MAT_ID` tensor = **one dispatch**, with `ceil(n_ff / NUM_ROWS)` x n_expert_used
workgroups. Concretely for `ffn_gate_exps` at batch 1: 8 active experts x 512 rows / 8 rows
per workgroup (IQ1_S q8_1 geometry) = 64 x 8 = 512 workgroups, **one dispatch**.

The batch > 8 path (`ggml_vk_mul_mat_id_q_f16`, `8676-9027`) is also a single dispatch: it
launches a tiny `count_experts` kernel that packs `(token << 16) | slot` row ids
(`8926-8942`, `count_experts.comp:47`), then one tiled `ggml_vk_matmul_id` with the expert
map in shared memory (`7227-7243`, `mul_mm_id_funcs.glsl:5`). There is no per-expert host
loop in either path.

### 1.3 Count for one token

Qwen4-35B-A3B (`qwen4exp`) builds its MoE block at `src/models/qwen4exp.cpp:1239-1250` via
`build_moe_ffn` with `gate_up_exps = model.layers[il].ffn_gate_up_exps`. That GGUF has **no**
merged tensor, so `create_tensor_gate_up_exps` (`llama-model.cpp:4193-4208`) creates separate
`ffn_gate_exps` and `ffn_up_exps`, and `build_moe_ffn` takes the separate branch
(`llama-graph.cpp:2627-2648`): gate, up, down = 3 `ggml_mul_mat_id` nodes per layer
(`2748` for down). 40 MoE layers x 3 = **120 dispatches**, and the counter says exactly 120:

```
MUL_MAT_ID_VEC iq1_s   m=512  n=8 k=2048 n_expert=256: 48 x 15.970 us
MUL_MAT_ID_VEC iq1_m   m=512  n=8 k=2048 n_expert=256: 16 x 19.865 us
MUL_MAT_ID_VEC iq2_xxs m=512  n=8 k=2048 n_expert=256: 16 x 20.065 us
MUL_MAT_ID_MUL MUL_MAT_ID_VEC iq2_xxs m=2048 n=8 k=512 n_expert=256: 32 x 26.943 us
MUL_MAT_ID_MUL MUL_MAT_ID_VEC iq2_xs  m=2048 n=8 k=512 n_expert=256:  8 x 25.655 us
```

(`m` = `dst->ne[0]`, `n` = `dst->ne[1]` = n_expert_used, `k` = `src1->ne[0]`; the
`MUL_MAT_ID_MUL` prefix is the `MUL_MAT_ID + MUL` fusion at `15870-15878`, applied at
`16597`, which folds the router weight multiply into the down projection.)

That is the count of *graph-node* dispatches. The number of `vkCmdDispatch` calls is a bit
higher: the int8 path first quantises the activation to Q8_1 (`9089-9091`, `9184-9196`), and
the cache key is the source tensor (`prealloc_y_last_tensor_used != src1`), so gate and up
share one quantise per layer but down re-quantises. With 24 `iq1_s` + 8 `iq1_m` layers that
is ~32 extra small dispatches folded into the node times above. It does not change the
ordering of anything below.

**Conclusion:** the "984 = 41 layers x 8 experts x 3 matrices" model in
`research-qwen4-speed.md:79` and in issue #33270 is not what this code does. Issue #33270's
per-(token, expert, matrix) claim is the reporter's hypothesis ("Why I think it is
`MUL_MAT_ID` granularity" **[U]**), and the same thread's follow-up measurement reports
**821 dispatches per token** for a 48-layer, 128-expert, top-8 model **[U]** - consistent
with 2-3 matmuls per layer, not 8x that.

---

## 2. The fused `topk_moe` path

### 2.1 What it fuses

Router math only. `topk_moe.comp` is a single workgroup-per-token kernel that takes the
router logits, applies the gating function, selects top-k, gathers the weights, normalises,
optionally scales, and writes **two** outputs: the expert ids and the weights
(`topk_moe.comp:16-29` push constants; `ggml_vk_topk_moe` at `13222-13290`). It does **not**
touch the expert matmuls: the `MUL_MAT_ID` nodes are separate graph nodes and stay separate.

Modes (`ggml-vulkan-types.h:553-578`, enum `678-685`):

| mode | fused ops |
|---|---|
| `TOPK_MOE_EARLY_SOFTMAX_NORM` | SOFT_MAX, RESHAPE, ARGSORT, VIEW, GET_ROWS, RESHAPE, SUM_ROWS, CLAMP/SCALE, DIV, RESHAPE |
| `TOPK_MOE_SIGMOID_NORM_BIAS` | UNARY(sigmoid), RESHAPE, ADD, ARGSORT, VIEW, GET_ROWS, RESHAPE, SUM_ROWS, CLAMP/SCALE, DIV, RESHAPE |
| `TOPK_MOE_SQRT_SOFTPLUS_NORM_BIAS` | + SQRT |
| `TOPK_MOE_EARLY_SOFTMAX` / `_LATE_SOFTMAX` | softmax + top-k + weights only |

### 2.2 The exact gate

Selection happens in the fusion pass, `ggml-vulkan.cpp:16699-16701`:

```cpp
} else if (ggml_can_fuse_subgraph(cgraph, i, ggml_vk_topk_moe_norm_pattern(cgraph, i, TOPK_MOE_EARLY_SOFTMAX_NORM), { i + 3, i + 9 }) &&
           ggml_check_edges(cgraph, i, topk_moe_early_softmax_norm_edges) &&
           ggml_vk_can_fuse_topk_moe(ctx, cgraph, i, TOPK_MOE_EARLY_SOFTMAX_NORM)) {
```

with the extra conditions in `ggml_vk_can_fuse_topk_moe` (`15964-16073`):

- `probs == selection_probs` unless the mode carries a bias (`16034-16038`) - i.e. no
  `exp_probs_b`;
- `softmax->src[0]` and `weights` contiguous (`16040`);
- for `SOFT_MAX`: `scale == 1.0f && max_bias == 0.0f`, no mask/sinks (`16044-16058`);
- `n_expert <= (1 << (num_topk_moe_pipelines-1))` = 512 (`16060-16063`);
- device: `subgroup_arithmetic && subgroup_shuffle && subgroup_require_full_support && !disable_fusion`
  (`16065-16070`).

### 2.3 Does `qwen4exp` match?

Yes, and it already fires. The graph is `SOFT_MAX -> RESHAPE(1,n_expert,n_tokens) -> ARGSORT_TOP_K
-> VIEW -> GET_ROWS -> RESHAPE(1,n_used,n_tokens) -> SUM_ROWS -> CLAMP -> DIV -> RESHAPE(1,n_used,n_tokens)`
(`llama-graph.cpp:2454-2456, 2522, 2533, 2536, 2548-2567`), `gating_op = SOFTMAX`, `norm_w = true`,
no `exp_probs_b` (`qwen4exp.cpp:1247-1250`), and `expert_weights_scale` is 1.0 so there is no
trailing `SCALE` node (that path exists at `16745-16752` and would print `..._SCALE`).

Measured: `TOPK_MOE_EARLY_SOFTMAX_NORM SOFT_MAX: 40 x 20.864 us = 834.56 us` - 40 dispatches per
token, i.e. all 40 MoE layers, 0.83 ms. It removes 9 dispatches per layer: with
`GGML_VK_DISABLE_FUSION=1` the same graph needs **2995** dispatches instead of **2247**.

Note the cost: 20.9 us per layer for a 256-way top-k on a single token (one workgroup) is
slow, and it is on the critical path before the expert matvecs. That is a separate target,
not a fusion failure.

**Could `qwen4exp` be made to match a *different* gate?** No need - it matches the first
pattern. There is no gate that fuses the expert matmuls; no such code exists in this tree.

**Upstream precedent (CUDA only):** `tests/test-backend-ops.cpp:15746-15753` exercises a
"fused gate/up + GLU on MMVF" for `MUL_MAT_ID`, i.e. one kernel that computes gate and up
per expert and applies the activation, on the CUDA mat-vec path. The Vulkan backend has no
equivalent: its only `MUL_MAT_ID` fusions are `+ADD_ID` and `+MUL` (`15831-15878`). **[U]**

---

## 3. The existing knobs

| knob | what it actually does in this tree | can it cut `MUL_MAT_ID` dispatches? |
|---|---|---|
| `GGML_VK_MAX_NODES_PER_SUBMIT` | `5155-5160`: default **100**; used only in the `submit` predicate at `16816` to close the command buffer and submit. 2247 dispatches therefore become ~23 submits/token. | **No.** It changes submit/fence granularity, not dispatch count. Raising it to ~4096 gives one submit per token; expect a small win from fewer `vkQueueSubmit`/fence stalls, and a TDR risk on long graphs. |
| `GGML_VK_DISABLE_FUSION` | `5910` -> `device->disable_fusion`; checked at `14323`, `16068`, `16092`, `16569`. | **No - it makes it worse.** Measured 2247 -> **2995** dispatches (+33%), `MUL_MAT_ID` unchanged at 120, and the router splits back into ~10 nodes/layer. Upstream reports the same direction: 821 -> 1829 dispatches and -17.6% decode on RDNA4 **[U]**. |
| `GGML_VK_DISABLE_GRAPH_OPTIMIZE` | `4897-4898` -> early return in `ggml_vk_graph_optimize` (`16920-16927`). That pass only *reorders* nodes and pins fusion patterns together (`17022-17130`). | **No, and it can break fusions.** Reordering exists to keep e.g. `topk_moe` and `MUL_MAT_ID + ADD_ID` adjacent. |
| `GGML_VK_FORCE_MMVQ` | `5921-5926` sets `mmvq_mode = 1`; `ggml_vk_should_use_mmvq` returns true immediately (`7810-7811`). | **No for this model.** It only enables the Q8_1 activation copy, and only for types that have a `q8_1` id pipeline (`6667-6686`): iq1_s/iq1_m already qualify via the AMD `k >= 2048` rule (`7846-7856`), iq2_xxs/iq2_xs have no `q8_1` pipeline at all. Measured: no visible change. |
| `GGML_VK_DISABLE_NARROW_MUL_MAT` | `4899` -> `device->disable_narrow_mul_mat`; only used at `1740-1741`: `mul_mat_vec_max_cols = coopmat2 && !disable ? 4 : 8`. | **No.** RDNA2 has no `coopmat2`, so the value is 8 either way. It also only affects dense `MUL_MAT` (`8663`), not `MUL_MAT_ID`. |

Also relevant: `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT` (`4958-4960`) exists and is the clean way
to A/B the int8-dot path. Measured cost of disabling it: iq1_s 15.97 -> 22.80 us (**+43%**),
iq1_m 19.87 -> 30.86 us (+55%). So int8 dot is active and worth real time on this card.

---

## 4. Is MMVQ used for `MUL_MAT_ID` at batch 1?

**Yes, for both `iq1_s` and `iq2_xxs`, but only `iq1_s` gets the int8 dot.**

- Path selection: `ggml_vk_use_mul_mat_vec_id` (`9278-9282`) is true at batch 1 for every
  quantized type, so `ggml_vk_mul_mat_vec_id_q_f16` runs. The node label `MUL_MAT_ID_VEC`
  in the profile is the proof; a generic tiled matmul would print `MUL_MAT_ID` with a
  `batch=` suffix.
- Pipeline: `ggml_vk_get_dequantize_mul_mat_vec_id` (`6662-6749`). For
  `b_type == GGML_TYPE_Q8_1` it first checks a whitelist (`6666-6687`); `IQ1_S`, `IQ1_M`,
  `IQ4_XS` and the legacy/K quants are in it, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_*`,
  `IQ4_NL`, `TQ*` are not, and return `nullptr`. The caller then falls back to the f32/f16
  activation variant and sets `quantize_y = false` (`9083-9087`).
- Where the q8_1 decision is made: `ggml_vk_should_use_mmvq` (`7809-7880`). The AMD branch
  is `if (k < 2048) return false;` (`7846-7849`). Our down projection has `k = n_ff_exp = 512`,
  so it never even tries; gate/up have `k = n_embd = 2048`, so they do.
- Geometry: the `q8_1` id pipelines are created with `NUM_ROWS = rm_iq_int(0) = 8`
  (`3481`, `3696-3697`); the f32 id pipelines use `rm_iq = 2*rm_kq = 4` (`3501`, `3663-3674`).
  `rm_id()` gives 4 rows unconditionally on RDNA3/4 and modern NVIDIA, and nothing extra on
  RDNA2 (`3492-3500`).

Measured consequences:

| tensor | type | k | geometry | us/dispatch |
|---|---|---|---|---|
| gate, up | iq1_s | 2048 | 8 rows, int8 dot | **15.97** |
| gate, up | iq1_m | 2048 | 8 rows, int8 dot | 19.87 |
| gate, up | iq2_xxs | 2048 | 4 rows, f32 act | 20.07 |
| down | iq2_xxs | 512 | 4 rows, f32 act | **26.94** |
| down | iq2_xs | 512 | 4 rows, f32 act | 25.66 |

The down projection is the worst per byte: 2.2 MB per dispatch at 26.9 us = ~82 GB/s, versus
~94 GB/s for gate/up and ~170 GB/s for the dense matvecs. It reads a 512-float activation
vector per row because the int8 path is unavailable, and it is the only MoE tensor whose
`k` is below the AMD 2048 threshold.

So: decode does **not** fall back to a generic matmul. The fixable part is narrower - the
IQ2 family has no `q8_1` MMVQ variant, so `mul_mat_vecq.comp` is never used for it.

`mul_mat_vecq.comp:15-23` shows why it is not a one-line change: the shader only compiles
`K_PER_ITER` for `DATA_A_QUANT_K` (16), `DATA_A_QUANT_LEGACY`/`MXFP4` (8), and
`IQ1_S`/`IQ1_M`/`IQ4_XS` (32). IQ2 needs the grid-based dequant plus a signed-int8 dot,
which `ggml-cpu` already does in `ggml_vec_dot_iq2_xxs_q8_K`, but which has no Vulkan
shader here.

---

## 5. Where the 37.6 ms actually goes

| term | ms | source |
|---|---|---|
| measured token at ctx 2048 | 20.2 | **[M]** 49.5 tok/s |
| long-context delta (262,144 - 2048) | ~17.4 | **[A]** from 26.6 tok/s = 37.6 ms |
| total at 262,144 | 37.6 | given |

Inside the 20.2 ms:

- dense weights 8.47 ms (536 dispatches, ~1.44 GB [A] -> ~170 GB/s)
- MoE 2.47 ms (120 dispatches, ~0.22 GB [A] -> ~89 GB/s; roofline ~0.7 ms)
- attention 1.08 ms + indexer 0.22 ms at 2048 ctx (the indexer score kernel scales with
  `n_pool = n_kv/4`, ~128x from 2048 to 250K; sparse FA reads a fixed 2048 keys and does not)
- GDN 0.64 ms
- elementwise/control tail 7.08 ms across 1,491 dispatches

The 13 ms "dispatch overhead" in the working decomposition is therefore **not** MoE dispatch.
It is a mixture of (a) the 1,491-dispatch elementwise/control tail (7.1 ms), (b) matvec
inefficiency (dense + MoE run at 48-53% of spec bandwidth, ~5 ms of headroom), and (c) the
remainder of the long-context chain above the 18 ms estimate.

---

## 6. Patch plan

Ranked by measured headroom, with the honest expected effect. Nothing here is 13 ms.

### A. Merge gate+up into one `MUL_MAT_ID` (recommended; no runtime code)

Already supported everywhere: the tensor name, the loader, the graph branch, and the
converter. `llama-graph.cpp:2612-2626` takes the merged path when `ffn_gate_up_exps` exists,
splitting the output into gate = first `n_ff` rows and up = second `n_ff` rows. The
converter already has the switch: `convert_hf_to_gguf.py:162`
(`--fuse-gate-up-exps`, "Fuse gate_exps and up_exps tensors into a single gate_up_exps
tensor for MoE models"), implemented at `conversion/base.py:1176-1197` as
`torch.cat([gate, up], dim=1)`.

- Effect: `MUL_MAT_ID` 120 -> **80** per token (40 gate_up + 40 down). The measured gate/up
  term is 1.405 ms (80 x 17.6 us); if a merged dispatch costs ~60-70% of the pair (the
  per-dispatch ramp is amortised over twice the rows) expect **0.9-1.1 ms**, i.e.
  **-0.3 to -0.5 ms/token** (1.5-2.5% at 20 ms, ~1% at 262K).
- Work: re-convert from the HF source with `--fuse-gate-up-exps` and re-quantize. Caveat:
  the IQ1_S importance matrix has per-tensor entries for `ffn_gate_exps`/`ffn_up_exps`;
  the merged tensor would need the imatrix rows concatenated the same way, or the quantizer
  silently uses uniform weights for those tensors and quality moves. Verify with
  `llama-perplexity` on a fixed slice before adopting.
- Risk: none at runtime; the split-view path is already exercised by `deepseek2`,
  `qwen35moe`, `inkling2`.

### B. Add a Q8_1 (`mul_mat_vecq`) variant for the IQ2 family

Confined to four places: `vulkan-shaders-gen.cpp:849-856` (emit `mul_mat_vec_id_<t>_q8_1_f32`),
`mul_mat_vecq_funcs.glsl` (a grid-based `load_a_tile`/`dot_a_tile` for iq2, ~40-60 lines
modelled on `ggml_vec_dot_iq2_xxs_q8_K`), `ggml-vulkan.cpp:6667-6686` (whitelist) and
`3681-3698` (pipeline registration).

- Effect: the down projection is 1.07 ms/token at 82 GB/s. The int8 path is worth +30-43%
  on the types that have it (measured iq1_s 15.97 vs 22.80), so expect **0.25-0.35 ms/token**
  (1.3-1.7%), and it also unblocks `GGML_VK_FORCE_MMVQ` for `k < 2048`.
- Risk: medium. It is a new shader path; gate it behind a device flag and check
  `test-backend-ops -o MUL_MAT_ID` for the iq2 types.

### C. Give the f32 id pipelines the 8-row geometry the int8 ones already use

`3663-3674` creates the f32 id pipelines with `rm_iq = 4` rows; `3696-3697` uses 8 rows for
the q8_1 id pipelines. `rm_id()` (`3494-3500`) exists precisely to bump the row count and is
granted to RDNA3/4 but not RDNA2.

- Effect: halves the workgroup count for the 40 down dispatches (26.9 -> maybe 22-24 us),
  **0.1-0.2 ms/token**. Cheap to try (a few lines), cheap to revert.
- Risk: low, but the gain is small and it is device-specific tuning.

### D. The things that actually cost milliseconds (not MoE)

1. `TOPK_MOE` routing is 20.9 us x 40 = **0.83 ms**, one workgroup per layer. Investigate
   whether the single-workgroup sort is the limit; 256 keys should not cost 20 us.
2. The elementwise tail: `SCALE` 233 x 4.09 us (0.95 ms), `SIGMOID` 151 (0.54 ms),
   `DSV4_HC_PRE/POST` 160 (0.58 ms), `CPY` 61 (0.42 ms), `GLU` 80 (0.31 ms),
   `CONCAT` 41 (0.29 ms), `ADD` 80 (0.30 ms). Folding the per-layer HC scale/sigmoid chain
   into the existing `DSV4_HC_*` ops would remove ~4-5 dispatches/layer ~= 0.8-1.0 ms.
3. Dense matvec efficiency: 536 dispatches moving ~1.44 GB in 8.47 ms (170 GB/s, 53% of
   spec). A 1.5x here is 2.8 ms - larger than the entire MoE term.
4. Long-context indexer: ~17.4 ms at 262,144. Measured at 2048: `LIGHTNING_INDEXER`
   10 x 12.5 us, `TOP_K` 10 x 4.4 us, `TOP_K_MASK` 10 x 4.9 us. The score kernel scales with
   `n_pool = n_kv/4`, so this is kernel time, not dispatch count.

### E. Upstream commits

- `5c53396` "vulkan: raise the hoisted row-id limit for mul_mat_id from 256 to 512" **[U]** -
  a *prefill* row-id hoisting fix. This tree already packs `(token << 16) | slot` into
  `u16vec2` (`count_experts.comp:47,168`, `mul_mm_id_funcs.glsl:2-7`), so the 256-expert
  limit described there does not apply; not decode-relevant either way.
- No upstream commit I found implements a fused multi-expert Vulkan decode kernel; #33270 is
  still an open issue with no linked PR **[U]**.

---

## 7. The single highest-confidence change

**Merge `ffn_gate_exps` + `ffn_up_exps` into `ffn_gate_up_exps` (option A).**

- Touch: nothing at runtime. `convert_hf_to_gguf.py:162` (`--fuse-gate-up-exps`) plus
  `conversion/base.py:1176-1197`; the consumer already exists at
  `src/llama-graph.cpp:2612-2626` and `src/models/qwen4exp.cpp:310`
  (`create_tensor_gate_up_exps`). If a code change is required, the only edit is a
  converter/imatrix merge, not a kernel.
- Expected: `MUL_MAT_ID` **120 -> 80** dispatches/token, gate/up term 1.405 -> ~0.9-1.1 ms,
  net **-0.3 to -0.5 ms/token**.
- Verify, in this order:
  1. `GGML_VK_PERF_LOGGER=1 GGML_VK_PERF_LOGGER_FREQUENCY=1` on `-n 1`; sum the
     `MUL_MAT_ID` counts in the last `Vulkan Timings:` block. Expect **80**, with
     `m=1024` instead of two `m=512` entries.
  2. `llama-bench -p 0 -n 128 -r 5` before/after at `-c 2048`: expect 49.5 -> ~50.2 tok/s.
  3. `llama-perplexity` on a fixed 4K slice: must be identical within noise (the merge is a
     pure layout change, no requantisation if the imatrix rows are concatenated too).
- Fast kernel-level harness for B/C: `test-backend-ops perf -o MUL_MAT_ID` (cases at
  `tests/test-backend-ops.cpp:6913-7260`), no model load.

---

## 8. What is irreducible here

- **One dispatch per `MUL_MAT_ID` tensor is already the floor** for this graph shape: 40
  layers x 3 matrices cannot become fewer dispatches without either merging tensors (A) or a
  persistent/megakernel MoE that loops over experts and layers inside one dispatch. The
  latter is what issue #33270 asks for; it does not exist in this tree and is not a small
  patch.
- **Per-dispatch ramp-up is irreducible at this granularity.** 16 us for 1.6 MB means the
  kernel is dominated by launch, descriptor setup and the first-wave memory latency, not by
  the 400 bytes per row it reads. Only larger per-dispatch work (A, B, C) or fewer
  dispatches (persistent kernel) changes that.
- **The 17.4 ms of long-context indexer is not dispatch.** It is `LIGHTNING_INDEXER` scoring
  `n_kv/4` pooled keys per layer, which grows with context and is computed by 10 dispatches
  that are each already large.
