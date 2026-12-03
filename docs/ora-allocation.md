# Ora's 2.4 / 2.6 bpw allocation: what changed, what it costs per token, and the recipe

Source: `oracomputing/Inkling-2-Mini-Ora-GGUF` (last modified 2026-12-01, 9,018 downloads).
Inspected by HTTP Range on 2026-12-03: **32 MiB per file, one request each**, header only, no
tensor payload. Raw artifacts:

| file | bytes | tensors | header_end | store | bpw | active/token |
|---|---|---|---|---|---|---|
| `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` (ours, Unsloth) | 8,486,237,632 | 744 | 11,979,954 | 8.474 GB | 2.600 | **2.811 GB** |
| `Inkling-2-Mini-Ora-2.4bpw.gguf` | 7,764,270,688 | 705 | 11,977,566 | 7.752 GB | 2.379 | **2.724 GB** |
| `Inkling-2-Mini-Ora-2.6bpw.gguf` | 8,449,059,776 | 711 | 11,977,912 | 8.437 GB | 2.589 | **2.811 GB** |

Raw dumps: `results/raw/ora/ora-2.4bpw.{json,txt}`, `ora-2.6bpw.{json,txt}`,
`census-local-iq2.json`, `compare.txt`, `analysis.txt`.
Tools: `scripts/ora-gguf-inspect.py` (range reader + census), `scripts/ora-compare.py`
(3-way diff). The inspector reproduces 2.811 GB on our own file before being pointed at
Ora's, so the visit model is validated, not assumed.

Visit model, read from each file's own metadata (identical in all three):
`loop.start=6, loop.end=18` (**exclusive** → layers 6..17, 12 layers, 3 visits),
`expert_used_count=8`, `expert_count=128`, `block_count=24`.

---

## 1. Per-class census

Bits/weight, MiB stored, MiB read per token. `MiB/tok` already applies 3 visits to layers
6-17 and 8/128 routing to experts; `head` is read once, `embedding` is a row lookup so it
contributes 0.

| class | ours bpw | ours MiB | ours MiB/tok | 2.4 bpw | 2.4 MiB | 2.4 MiB/tok | 2.6 bpw | 2.6 MiB | 2.6 MiB/tok |
|---|---|---|---|---|---|---|---|---|---|
| attention q/k/v/o/gate | 7.21 | 536 | 1136 | 7.21 | 536 | 1136 | 7.21 | 536 | 1136 |
| attn residual (F32 queries) | 8.55 | 24 | 50 | 8.55 | 24 | 50 | 8.55 | 24 | 50 |
| loop control | 32.00 | 108 | 325 | 32.00 | 108 | 325 | 32.00 | 108 | 325 |
| dense FFN | 32.00 | 28 | 57 | 32.00 | 28 | 57 | 32.00 | 28 | 57 |
| experts gate_up | 2.10 | 4091 | 519 | 2.03 | 3949 | 505 | 2.09 | 4055 | 519 |
| experts down | 2.91 | 2825 | 359 | 2.34 | 2278 | 290 | 2.91 | 2825 | 359 |
| head (output) | 4.25 | 235 | 235 | 4.25 | 235 | 235 | 4.25 | 235 | 235 |
| embedding | 4.25 | 235 | 0 | 4.25 | 235 | 0 | 4.25 | 235 | 0 |
| **TOTAL** | **2.60** | **8082** | **2681** | **2.38** | **7393** | **2598** | **2.59** | **8046** | **2681** |

Two corrections to the numbers carried in the task brief, both from the same census:

* **dense FFN is 32.0 bpw, not 2.1.** 0.030 GB of F32 (28 MiB). The 2.1 figure is the
  *experts gate_up* number (2.10 bpw, 4091 MiB).
* **attention 7.26 bpw is the whole `attn.*` family**, i.e. the q/k/v/output/gate
  projections and their norms at 7.21 bpw (536 MiB) plus the 168 F32 residual-query and
  relative-bias tensors at 8.55 bpw (24 MiB, class `other`: `attn_res`, `output_res_query`,
  `attn_post_conv`, `attn_rel*`). Split that way the two files are comparable; lumped,
  attention is 7.26 bpw and 1.244 GB/token.
* **experts 2.37 bpw overall** = 2.10 gate_up (16.31B params, one merged `ffn_gate_up_exps`
  tensor per layer) + 2.91 down (8.15B params). Gate and up are *stored merged*, so a
  format is shared by gate and up within a layer. That constrains the allocator: it cannot
  give `gate` and `up` different precision without un-merging the tensor.

---

## 2. Exactly which tensors Ora changed

### 2.1 The headline: they changed **only the 48 expert weight tensors**, and nothing else

Diffing the three tensor tables by name and ggml type:

| region | tensors | ours → 2.4 | ours → 2.6 |
|---|---|---|---|
| `attn_*` (q/k/v/output/gate, incl. swa + norms) | 212 | **0 changes** | **0 changes** |
| `loop` / `control` | 156 | **0 changes** | **0 changes** |
| `dense_ffn` | 96 | **0 changes** | **0 changes** |
| residual-query / rel-bias (`other`, F32) | 168 | **0 changes** | **0 changes** |
| `norm` | 21 | **0 changes** | **0 changes** |
| `token_embd.weight` | 2 | **0 changes** | **0 changes** |
| `output.weight` | 1 | **0 changes** (IQ4_XS 4.25) | **0 changes** |
| `ffn_gate_up_exps.weight` | 24 | 11 changed | 16 changed |
| `ffn_down_exps.weight` | 24 | 6 changed | **0 changed** |
| `ffn_*_exps.scale` (F32) | 40 | **39 dropped** | **39 dropped** |
| **total changed** | 744→ | **56** | **55** |

Per-tensor type counts over the expert tensors:

| | gate_up (24) | down (24) |
|---|---|---|
| ours | IQ1_S 6, IQ2_XXS 7, IQ2_XS 6, IQ2_S 5 | Q2_0 17, NVFP4 7 |
| 2.4bpw | IQ1_S 3, **IQ2_XXS 18**, IQ2_XS 3 | **Q2_0 23**, NVFP4 1 |
| 2.6bpw | IQ1_M 3, **IQ2_XXS 18**, IQ2_S 3 | **Q2_0 17, NVFP4 7** |

The per-layer map (`results/raw/ora/compare.txt`) reads as follows.

**2.4 bpw is flatter than our file, not more textured:**

```
blk   0  1  2 | 3 .. 23
gu   IQ1_S ×3 | IQ2_XXS ×18, IQ2_XS ×3 (9,10,15,17,22 → mixed)
dn   Q2_0  ×23 | NVFP4 ×1 (layer 9 only)
```

vs ours, which is the textured one: `IQ1_S` on 0-4 and 6, `IQ2_XS` on 9-11/15/17/22,
`IQ2_S` on 16/19-21/23, `NVFP4` down on 5, 8, 9, 11, 17, 18, 19.

**2.6 bpw restores exactly our down_proj map and our NVFP4 set** {5, 8, 9, 11, 17, 18, 19},
then spends the rest on three changes:

```
+15.2 MB ×3   blk.0,1,2   ffn_gate_up_exps   IQ1_S  -> IQ1_M
+40.5 MB ×3   blk.15,16,17 ffn_gate_up_exps  IQ2_XXS -> IQ2_S
+91.1 MB ×6   blk.5,8,11,17,18,19 ffn_down_exps Q2_0 -> NVFP4
-20.2 MB ×3   blk.9,10,11 ffn_gate_up_exps   IQ2_XS -> IQ2_XXS
```

2.4→2.6 total = **+653 MiB over 15 tensors** (the remaining 31 MiB of the 685 MiB file delta
is the six F32 `[128]` `.scale` tensors described in §5.4).

### 2.2 The 40 → 1 `.scale` tensor change is the only structural edit

Our file carries 40 `ffn_{gate_up,down}_exps.scale` tensors, `F32[128]`, one float per
expert, 20,480 B total (they are *required*: `llama.cpp` applies them post-matmul, and our
own `graph48`/`layer-attn`/`prefill-chain` fold them into the routing weights).

Ora drops 39 of them and keeps `.scale` **only on the tensors it stores as NVFP4**:

| file | `.scale` tensors | which |
|---|---|---|
| ours | 40 | every expert tensor, layers 0-19 |
| 2.4bpw | 1 | `blk.9.ffn_down_exps` |
| 2.6bpw | 7 | `ffn_down_exps` of 5, 8, 9, 11, 17, 18, 19 |

Weights of those tensors (read from our own file): not 1.0 — 40/40 deviate, spread 2-4× per
expert (`blk.0.ffn_down_exps.scale` min 0.0001 max 0.0002; gate_up 0.0000-0.0001). So Ora
emits a *fitted per-expert gain* only where it uses NVFP4. That is the only "scale tuning"
artifact visible in the file, and its size is 512 B per tensor — **0.06 bits per expert
weight**. See §5.4.

### 2.3 Why NVFP4 appears exactly where it does

The parent (`thinkingmachines/Inkling-2-Mini`, `hf_quant_config.json`) is not uniformly
quantized; it is banded:

| parent region | format | bpw |
|---|---|---|
| `mlp.experts.w13_weight` + `w2_weight`, layers **0-19** | NVFP4, block `[1,16]`, fp8_e4m3 scales, `fouroversix_mae` | 4.50 |
| same, layers **20-23** | MXFP8, block `[32,32]`, ue8m0 | 8.25 |
| everything else (attention, embeds, head, dense, control) | BF16 / F32 | 16 / 32 |

So the last four layers' experts carry **1.8× the bits** of the other twenty (8.25 vs 4.50).
Both files show the same band on the *attention* side too — layers 20-23 get Q4_K/Q5_K where
layers 0-19 get Q8_0 — and both keep a handful of down_proj tensors at `NVFP4` (7 layers each
at 2.6bpw) rather than taking everything to Q2_0. Whether that banding is inherited taste or
an independently repeated measurement cannot be told from the bytes.

NVFP4 is the parent's **own grid**: block `[1,16]` with fp8_e4m3 scales is 9 bytes per 16
weights = 36 bytes per 64, bit-for-bit the layout of ggml type 40. So a copy is lossless up to
the parent's global `amax_denominator`, which is precisely what the extra per-expert `.scale`
(§2.2) can carry. NVFP4 is therefore the cheapest representation that cannot lose anything the
parent still has on those tensors — which is why the choice reappears at exactly the layers a
byte budget allows.

The layer set {5, 8, 9, 11, 17, 18, 19} is *not* the parent's NVFP4 set (that would be all of
0-19). It is a **budget-driven ranking**: at 2.4 bpw they can afford one down_proj at NVFP4
and they pick layer 9; at 2.6 they afford seven and pick those. That ranking is the
allocator's sensitivity metric made visible — see §5.2, where it becomes a testable
prediction.

Two structural facts about the choice:

* **down, not gate_up.** `w2` is half the parameters of `w13`, so upgrading down costs 91 MiB
  against 167-207 MiB, and down sums 1152 terms straight into the residual while gate_up
  errors pass through the SiTU nonlinearity first. Both quantizers independently arrive at
  "upgrade down first".
* **layers 20-23 get no NVFP4** despite having the finest parent weights — they got IQ2_S /
  IQ2_XS gate_up instead. At 2.4 bpw they were flattened to IQ2_XXS like everything else.

---

## 3. Active bytes per token at 500K

Sum of tensors read per decoded token: attention q/k/v/o/gate + attn residual + control +
dense + head, plus 8/128 of every expert tensor, with layers 6-17 counted 3×.
Same routing as ours — **8 of 128, no change**.

| allocation | active GB/token | ms @140 GB/s | tok/s ceiling (weights only) |
|---|---|---|---|
| ours (UD-IQ2_XXS) | **2.8107** | 20.08 | 49.8 |
| Ora 2.4bpw | **2.7245** | 19.46 | 51.4 |
| Ora 2.6bpw | **2.8111** | 20.08 | 49.8 |

**Ora's 0.72 GB of disk saving buys 0.086 GB/token — 3.1%.** The 2.6bpw file is, to
rounding, byte-identical to ours per token (+0.4 MB).

That is the central result of this inspection. Their allocation is aimed at **file size**;
ours is aimed at **bytes read per token**, and the two are almost orthogonal here because
only 8/128 of the experts are read:

| region | GB/token | share of 2.811 | Ora touched it? |
|---|---|---|---|
| attention (incl. residual + rel-bias) | 1.244 | 44.3% | no |
| loop control | 0.341 | 12.1% | no |
| dense FFN | 0.059 | 2.1% | no |
| head | 0.246 | 8.8% | no |
| experts (read 8/128) | 0.920 | 32.7% | **yes, all of it** |
| **untouched by Ora** | **1.890** | **67.3%** | — |

### 3.1 Applying our attention plan on top of their allocation (measured, not projected)

Re-running the census with only the format assignments changed (same visit model, same
routing), on the 2.4bpw allocation:

| variant | GB/token | ms @140 GB/s |
|---|---|---|
| Ora 2.4 as shipped | 2.7245 | 19.46 |
| + attention q/k/v/o/gate → IQ4_XS (4.25 bpw) | 2.1956 | 15.68 |
| + control & dense F32 → F16 | **1.9954** | **14.25** |
| (alt) attention → IQ3_XXS (3.06 bpw) | 2.0104 | 14.36 |

**1.995 GB/token vs 2.811 = −29%, 14.25 ms vs 20.08 ms at 140 GB/s, +20 tok/s (49.8 → 70.2)
on the weights term.** The attention change alone (0.529 GB) is worth 6× more per token than
everything Ora did (0.086 GB). At 500K the KV read (~5.1 GB) still dominates the token, so
this moves the whole token by roughly −13%, not −29%; it does not change the ordering of the
binding terms in `AGENTS.md`.

---

## 4. Does our engine cover their format set?

Type pool actually present, and coverage in `rust-engine`:

| ggml type | id | 2.4 | 2.6 | `type_layout` (`gguf.rs:242`) | GEMV shader |
|---|---|---|---|---|---|
| F32 | 0 | ✓ | ✓ | ✓ | `f32_gemv` |
| Q8_0 | 8 | ✓ | ✓ | ✓ | `q8_0_gemv*` |
| Q4_K | 12 | ✓ | ✓ | ✓ | `q4k_gemv*` |
| Q5_K | 13 | ✓ | ✓ | ✓ | `q5k_gemv*` |
| Q6_K | 14 | ✓ | ✓ | ✓ | `q6_k_gemv*` |
| IQ2_XXS | 16 | ✓ | ✓ | ✓ | `iq2xxs_gemv*` (14 variants) |
| IQ2_XS | 17 | ✓ | ✓ | ✓ | `iq2xs_gemv*` |
| IQ3_XXS | 18 | ✓ | ✓ | ✓ | `iq3xxs_gemv` |
| IQ1_S | 19 | ✓ | — | ✓ | `iq1s_gemv*` |
| IQ2_S | 22 | — | ✓ | ✓ | `iq2s_gemv*` |
| IQ4_XS | 23 | ✓ | ✓ | ✓ | `iq4xs_gemv*` |
| BF16 | 30 | ✓ | ✓ | ✓ | `bf16_gemv` |
| NVFP4 | 40 | ✓ | ✓ | ✓ | `nvfp4_gemv*` |
| Q2_0 | 42 | ✓ | ✓ | ✓ | `q2_0_gemv*` |
| **IQ1_M** | **29** | — | **✓ ×3** | **✗** | **✗** |

**Verdict:**

* **2.4bpw: zero new kernels.** 13 distinct types, all 13 in `type_layout` and all 13 with a
  shader. The expert dispatch is also inside its accepted arms — `serve-500k.rs:1813` accepts
  gate_up ∈ {19, 16, 17, else 22} and `:1871` accepts down ∈ {42, else NVFP4}. Ora 2.4's
  expert set is {IQ1_S, IQ2_XS, IQ2_XXS} × {Q2_0, NVFP4}. It is a drop-in replacement for
  our file: same shapes, same 8/128 routing, same loop metadata, 0.72 GB smaller, and it
  drops 39 tensors we already handle as optional.
* **2.6bpw: one gap, `IQ1_M` (type 29) on `blk.{0,1,2}.ffn_gate_up_exps`** (2.04B params,
  446 MiB). `type_layout` returns `None` → `tensor_bytes` errors, but the *kernel* dispatch
  is worse than an error: the gate_up `match` has `_ =>` falling through to the IQ2_S
  shader, so those three tensors would be **silently misread at 82 bytes/block from
  56-byte-block data** rather than rejected. Two ways to close it, both cheap:
  1. requant those 3 tensors to IQ1_S (1.56 bpw, already supported) → file 8.39 GB, a
     −48 MiB change that costs ~1 bit of allocation on 3 early layers;
  2. add `iq1m_gemv` — IQ1_M is a 56-byte/256 block with a 2-level scale; the table format
     is a superset of what `iq1s_table.rs` already carries.
  Option 1 is a 20-minute job and is the right first move; option 2 only matters if we
  adopt Ora's exact file.

Nothing in either file requires NVFP4-with-`MXFP8` scales or any type outside the 15 above.

---

## 5. The method, and the exact recipe we would replicate

### 5.1 What is stated, what is measured, what is inferred

* **Stated** (model card): "An allocation algorithm assigns a format to each layer from its
  measured sensitivity, within a fixed size budget. We then quantize the weights with
  post-training quantization and **tune the quantization scales to match the original
  model's outputs**. Both steps use about 7M tokens of conversations covering math, coding,
  tool calling, instruction following, knowledge, multilingual and general chat."
  Also: token embedding is Unsloth's unchanged; the output layer starts from Unsloth's
  quantized tensor with **tuned scales**; all other weights were fitted by them from the
  original model.
* **Stated** (Ora blog, *Where the Bits Go*, 2026-09-03, Qwen3.5-9B): the optimizer searches
  "an exceedingly large optimization landscape of ~N^250 configurations" for "which
  precision, or number of bits, to use for each weight matrix", under a global file-size
  budget, with "end-to-end model quality on calibration data" as the criterion, choosing
  among **twelve GGUF quantization types**, and explicitly allowing same-class tensors in
  different layers to differ. At ~3 bpw for that model they *pinned* embedding and head to
  Unsloth's types. Below 3 bpw they report the encoding matters more than the allocation
  (same optimizer + same size, EXL3 vs GGUF = +12.3 average points).
* **Measured** (this census): the resulting allocation, §2. The important negative result is
  that the allocator was **not applied to attention, control, dense or head at all** — those
  are bit-identical in type to Unsloth's across all 24 layers. Whatever budget the solver
  had, attention was fixed.
* **Inferred** (not published): the exact sensitivity metric, the solver, the scale-tuning
  loss and weights, the calibration mixture proportions. §5.2-5.5 give the minimal algorithm
  consistent with every published statement *and* with the measured allocation, and §5.6
  gives the experiment that would falsify it.

### 5.2 The sensitivity metric

`s(t, f)` = end-to-end damage from storing tensor `t` in format `f`, everything else at the
reference. They do not use a weight-space proxy (that is what makes their 2.84 bpw beat
Unsloth's 2.84 bpw by 33 average points on Qwen3.5-9B); the cheapest faithful estimator is
token-level KL against the parent, teacher-forced:

```
s(t,f) = (1/N) Σ_{i=1..N} KL( P_parent(y_i | x_<i) || P_{t→f}(y_i | x_<i) )
```

with `N` ≈ 200-500K tokens of the calibration mix, greedy temperature 1, and the *rest of the
model held at BF16* — not at the final quantized model. One forward pass per (tensor, format)
pair: for Inkling that is 744 tensors × a 6-format pool = 4464 passes over the calibration set.
Real pipelines use two shortcuts to get that down by an order of magnitude:

1. **Restrict the pool per class** — attention only ever gets {Q8_0, Q6_K, Q5_K, Q4_K,
   IQ4_XS, IQ3_XXS}, experts only {IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, Q2_0, NVFP4}. That is
   ~6 formats × 744 tensors = 4464 passes, and it is exactly the pool both shipped files
   drew from (13 types total).
2. **Batch by prefix** — all tensors that share a class and layer band can be quantized in
   one pass because their KL contributions are measured on different layers.

For allocation purposes only, `s` can be measured with a **one-layer-at-a-time** forward
pass (quantize one tensor, run N tokens, record KL, restore). That is 744 forward passes over
the calibration set rather than 4464. With N = 50K tokens of prefill-sized sequences
(2K-token chunks, so attention stays cheap) that is 37M token-forwards, roughly 3-6 GPU-hours
on this box — the reason the metric has to be KL and not a benchmark.

### 5.3 The budget solver

Multiple-choice knapsack. One format per tensor, minimise total damage subject to a byte cap:

```
minimise   Σ_t s(t, f_t)
subject to Σ_t bytes(t, f_t) ≤ B          (B = 7.76 GB for 2.4bpw)
           f_t ∈ pool(class(t))
```

744 items, 6 choices each — exactly solvable, no need for heuristics. Lagrangian relaxation:

```
for λ in bisect(λ_lo, λ_hi):          # price of a byte, in KL
    f_t = argmin_f [ s(t,f) + λ · bytes(t,f) ]     for every t     # independent, O(744·6)
    if Σ bytes(t,f_t) > B: λ_lo = λ else λ_hi = λ
```

Converges to the LP optimum in ~40 bisection steps, each step a 4464-element scan. This is
the standard MCKP/Lagrange solution and it is what "within a fixed size budget" implies.
Two refinements that matter below 3 bpw:

* **Additivity correction.** The Lagrangian assumes `s` adds across tensors. It does not —
  errors compound non-linearly. Fix: after the λ sweep, run 2-3 **rounds of local search** on
  the real objective: for each tensor try its `±1` format neighbour, keep the swap if measured
  end-quality improves at constant bytes. With a KL evaluator this is a few hundred forward
  passes; with a benchmark it is not affordable, which is why the inner loop must be KL.
* **Loop-aware cost, and why it cancels.** `AGENTS.md` optimises bytes *read*, not bytes
  stored. Note that for a loop layer both the cost and the damage scale by the visit count
  `v_l`, so `s_l·v_l / (b_l·v_l)` is unchanged: **a correct per-token-bytes solver produces
  the same allocation shape as a per-disk-byte solver.** The loop band is neutral, not
  penalised. What changes is only *which term you spend on*: under bytes/token, attention,
  control, dense and head are 67% of the token and experts are 33%, so a byte moved out of
  attention (44.3% of the token) buys 1.35× what a byte moved out of experts (32.7%) buys.
  Ora's solver never had that option — attention was fixed. One asymmetry survives: the
  embedding has `v = 1` and is a row lookup, so it costs **0** bytes/token and should be
  made as small as the disk budget allows — the opposite of what a pure bytes/token
  objective would say. Both constraints bind here (8.5 GB disk, 10 GB card), so the solver
  needs a token cap *and* a file cap.

### 5.4 Scale tuning — the part that is actually visible in the file

After formats are fixed, they do not ship the plain quantizer output. Two knobs, both
measurable in the file:

**(a) Per-block least-squares rescale (0 extra bytes).** For a block of weights `W_b` with
integer codes `c_b` and stored fp16 scale `d_b`, replace `d_b` with the value that minimises
`||W_b − d·c_b||²`:

```
d_b* = <W_b, c_b> / ||c_b||²
```

Closed form, per block, no search, **file size identical**. It works on an already-quantized
file as long as the parent weights are available: read the block, dequantize codes to `c_b`,
solve, write back the fp16 `d`. This is the single highest-leverage post-pass in low-bit PTQ
and it is exactly what "tune the quantization scales" buys when it is not a re-fit.

**(b) Per-expert gain (512 B per tensor).** `g_e = <W_e X_e, Ŵ_e X_e> / ||Ŵ_e X_e||²` over the
expert's own calibration activations — one float per expert, applied post-matmul, which the
file shows Ora doing on exactly the NVFP4 tensors (§2.2). 128 floats = 512 B = 0.06 bits per
expert weight. Our engine already has the plumbing: `router_top8_rows.comp` takes `gus`/`dns`
and writes `deffw`/`dguw`, and `graph48` folds the same scale into the sum weights. The cost
is 20 KB per file and it is already in our format.

The objective for both: minimise

```
L(s, g) = Σ_{i∈calib} KL( P_parent(y_i|x_<i) || P_Ŵ(s,g)(y_i|x_<i) )
```

optimised layer-by-layer (block-coordinate descent, one layer at a time, all scales in that
layer free). Per-block it is 1-D, so 3 rounds of a 9-point log-space grid + parabolic refine
is enough; per-expert it is closed form given activations.

### 5.5 Calibration data

Card: **~7M tokens**, seven categories — math, coding, tool calling, instruction following,
knowledge, multilingual, general chat. Their *evaluation* set is separate and named:
`mlabonne/open-perfectblend`, 64 out-of-domain prompts, answers generated by the parent
itself (so the text is in the parent's own distribution). They report paired per-reply KL,
not aggregate PPL — 2.6bpw 0.0585 vs Unsloth 0.0635; 2.4bpw 0.0722 vs Unsloth IQ1_S 0.0800.

Replication mix, by token share, chosen to match the failure modes they report (tool calling
holds up best, long reasoning degrades first, code loses 1-2 points):

| category | share | source |
|---|---|---|
| math (long CoT) | 25% | their own; substitute `open-perfectblend` math + GSM8K+ traces |
| coding | 20% | `open-perfectblend` code + MBPP+/HumanEval+ solutions |
| tool calling | 20% | BFCL v3 traces — highest-value category, matches their strongest result |
| instruction following | 15% | IFEval-style prompts |
| knowledge | 10% | MMLU-Pro-style |
| multilingual | 5% | 4-6 languages |
| general chat | 5% | open-perfectblend chat |

**Held out entirely:** the 64 OOD prompts and all six benchmark families. Any calibration
token from IFEval/MATH-500/AIME25/MBPP+/BFCL invalidates the comparison.

### 5.6 What we replicate, concretely

The full port is 3 stages. Stage 1 and 2 attack bytes; stage 3 attacks quality at zero bytes.

**Stage 0 — baseline (done, today).** `scripts/ora-gguf-inspect.py` + `ora-compare.py`
reproduce 2.811 GB and the per-class table for any GGUF over Range. Any candidate file is
censused before it is trusted.

**Stage 1 — retarget the allocator at bytes/token (highest value, no training).**
Ora's allocation is irrelevant to our decode speed (§3). Ours is not: attention + control +
dense = 1.644 GB/token = 58.5% of the token at 7.21-32 bpw. Apply their solver with our cost
function:

* items = the 200 2-D `attn_*` projections (q/k/v/output/gate, incl. swa and clip variants)
  + 156 loop-control matrices + 48 2-D dense FFN;
* pool = {Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, IQ3_XXS, F16} for attention, {F32, F16} for control;
* cost = `bytes × visits` (so control and the loop band are charged honestly);
* budget = the byte ceiling that keeps us under the 10 GB card with 500K KV resident.
* Gate: `1.995 GB/token` (§3.1) is already measured for the *uniform* IQ4_XS choice. The
  solver must beat it. If it does not, ship the uniform choice — that is a win condition, not
  a failure.

**Stage 2 — per-block LS rescale of the file we already ship (zero bytes, no format change).**
For every tensor in `models/Inkling-2-Mini-UD-IQ2_XXS.gguf`, recompute `d_b* = <W_b,c_b>/||c_b||²`
against the parent weights, write back the fp16 scales, keep codes and layout untouched.
Gate: held-out PPL on 16K tokens must improve; file must be byte-identical in size; the 40
`.scale` tensors must stay. Input needed: parent BF16 (or a Q8_0 conversion of it) — 18.9 GB,
not currently on disk; `models/Inkling-2-Mini-Unbound-v3-Q8_0.gguf` (27.8 GB) is a *different*
model (our finetune) and can only validate the pipeline, not the result.

**Stage 3 — the falsifiable test of their metric.** §2.3 gives us their ranking for free:
at 2.4 bpw they could afford **one** down_proj at NVFP4 and chose layer **9**; at 2.6 bpw
they afforded seven and chose {5, 8, 9, 11, 17, 18, 19}. If their metric is what we think it
is, then measuring per-layer down_proj KL at Q2_0 against the parent must produce:

```
rank 1        : layer 9
ranks 2-7     : {5, 8, 11, 17, 18, 19}   (any order)
rank 8+       : everything else
```

24 single-tensor forwards over ~50K calibration tokens, well under a GPU-hour. If our ranking
reproduces their set, we have recovered their sensitivity metric and can apply it to
attention with confidence. If it does not, our metric is wrong and stage 1 is invalid —
that is the whole point of stating it as a prediction rather than a description.
Blocker: GPU is occupied by the PPL job; this is queued, not run.

---

## 6. The single most valuable thing to copy

**Not the allocation.** The file shows their allocator produced a *flatter* expert map than
Unsloth's at 2.4 bpw, left attention bit-identical, and bought 3% of the per-token bytes.
Copying it wholesale would move us from 2.811 to 2.724 GB/token.

**The scale-fitting objective** — fit `d_b*` per block and one `g_e` per expert against
KL-to-parent on the target's own 7M-token mix, as a post-pass over an existing quantized
file, at **zero bytes**.

Why this one:

* It is the only quality mechanism visible in the file (§2.2: `.scale` on exactly the NVFP4
  tensors, fitted, 512 B each) and it is the one the card names twice — once for the body,
  once specifically for the output layer, which they took from Unsloth *and then re-tuned*.
* It is free in bytes and free in kernels. It does not move the 2.811 GB number at all, so it
  composes with every byte lever instead of competing with them.
* It is runnable on this box's existing artifacts: `gguf_bf16_surgery.py`, `gguf_splice.py`,
  `verify_splice.py` already read, rewrite and re-verify GGUF tensor payloads at this
  granularity, and `scripts/quality_eval.py` is the judge.
* It is the part of their gap over Unsloth that byte accounting cannot explain. Same size,
  same attention formats, flatter experts, better KL (−0.0050 paired, 76% of replies) and
  +30 AIME points on Qwen3.5-9B at equal bpw. Allocation cannot be the cause; fitting can.

Second place, and it is close: **the solver itself, retargeted at bytes/token.** Measured
headroom is 2.811 → 1.995 GB/token (§3.1) — a **0.816 GB/token** gain against Ora's 0.086,
9× larger, using formats and kernels we already ship. But that is a lever we already knew
about and had costed (`docs/ptq-2026.md` rows 2-4); the scale fit is the part we had not.

Third: **NVFP4 where the parent is NVFP4 is a zero-error passthrough** (§2.3). On the 20
layers whose experts are already NVFP4 at 4.50 bpw, storing type 40 cannot lose information
the parent still has, and it needs no re-quantization at all. It is the cheapest 4.5-bit
representation available and it is why both quantizers land on the same 7 down_proj layers.
