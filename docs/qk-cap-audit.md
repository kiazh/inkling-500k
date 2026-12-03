# qk_clip audit: is the Q/K cap the 500K failure?

Written 2026-12-03 by agent D (CPU only; the card held `srv31` prefill PID 9660).
Every number is labelled **[M]** measured, **[P]** projected from a measurement, or
**[A]** algebraic/static. Raw artifacts are named next to each row.

## Verdict

**The cap is present and correct. It is not the 500K failure.** `qk_clip = 22.627417`
and `relative_clip = 8.0` are applied by `head_norm` mode 0 to Q, K and R in every
decode and prefill path, and the artifacts prove it at three levels:

1. the llama.cpp reference dump is post-cap (K: 96.1% of rows exactly at 22.6274) [M];
2. the engine's own Q dump is post-cap at 16K **and at 500K** (max = 22.6274216,
   0 rows above the cap, 35% sitting on it) [M];
3. the q4 K actually stored in the 500K checkpoint dequantises to norm 22.70
   (max 23.50 over 16,400 sampled rows, none above 24) [M].

`docs/engine-graph.md` rows 8-9 ("Q clip MISS / K clip MISS") are a stale
Milestone-1 snapshot. The same file's "Kernel gaps" item 1 ("DONE: per-head L2 clip
with channel scale") and its Milestone-2 table already mark both DONE and validate
them against a CPU reference (`attn-run5`: Q clip 1.19e-6, K clip 7.15e-7).
`docs/autonomous-log.md:2486` is the correct statement.

The one op with the exact "invisible at 16K, large at 500K" profile is **tau**, and
it is also present and correctly placed. Dropping tau costs 3.9% of the attention
output at 16K [M]; the tau *change* from 16K to 500K (1.0679 -> 1.4112, a 32% logit
scale) costs 18.1% [M on 16K data]. No such error exists in the code.

What remains is not a missing scaled op: it is the **500K prefill/checkpoint state**
(never validated above 16K) and, second, **q4 KV error** (5.26% per visit, measured).

## 1. What the engine actually applies to Q, K, V, R, bias, tau

The decode path is `serve-500k.rs`'s `pre_rest_v` (serve-500k includes
`prefill-chain.rs` as `mod engine`, so the `LayerGpu`, pipes and binds are the same
code objects). Line numbers are main tree at `0e21785`.

| tensor | op | where | scale | cap |
|---|---|---|---|---|
| Q | `head_norm_rot`, mode 0: `q *= q_clip[h][d]`, then `f = min(1, cap/max(‖·‖,cap))`; optional WHT | `serve-500k.rs:2831-2834`, bind `prefill-chain.rs:1902-1903` | per-head per-channel `attn_q_clip.weight` | 22.627417 |
| R | `head_norm_rows`, mode 0, same clip | `serve-500k.rs:2832-2835`, bind `prefill-chain.rs:1904-1905` | `attn_rel_clip.weight` | 8.0 |
| K | conv first, then `head_norm_rot` mode 0 **in place** with `ones` as the scale | `serve-500k.rs:2838-2850`, bind `prefill-chain.rs:1906-1907` (`ones` = 1024 floats of 1.0, `:1882-1883`) | none | 22.627417 |
| V | conv first, then `head_norm_rot` mode 1: RMS per head, no weight | `serve-500k.rs:2849-2851`, bind `:1908-1909` | none | n/a (eps 1e-6) |
| bias | `b(d) = Σ_j rel_bias[16d+j]·r[h·16+j]` for `d < 1024`, else **0** | `attn_scores.comp:69-83`; fused `attn_fused4.comp:79-92`; prefill `attn_prefill2.comp:186` | - | zero beyond 1024 |
| tau | `s = (dot·scale + b)·tau(q0)`, `tau = 1 + 0.1·ln(max(1,(pos+1)/8192))` | dispatch `serve-500k.rs:759,817`; `attn_scores.comp:81`; `attn_fused4.comp:90`; SWA `attn_window.comp:173-176,240`; prefill `attn_prefill2.comp:330`; `tau_of` `prefill-chain.rs:552-553` | - | - |
| sink | real per-(token,head) logit added to the softmax **denominator** | `attn_stats_reduce.comp:31,45` (two-pass, default) and `attn_fused_reduce.comp:26,30` (fused) | - | - |
| WHT | `rot` flag on Q/K/V; orthonormal, preserves every norm | `head_norm_rot.comp:69-84` | - | - |

The 500K QA run used the **two-pass** path (`attn_mode 2`), not the fused arm:
`results/raw/qa-500k/qa-500k-dense-s11400714819323198485.err:1,17` says
`two-pass attention: scores 48.0 MB, blocks 1955, chunks 62, v3 false` [M].
So the fused-kernel QA history is not in play in the 4/10.

## 2. Reference semantics (llama.cpp) and the two identities

Reference: `build/inkling2.cpp` (b12810, same code in `llama-master/src/models/`).

```
clip(x, w, t) = t * l2_norm(x*w, t)          # :170-171, equals x*min(1, t/max(‖x‖,t))
Qcur = clip(Qraw, attn_q_clip, 22.627417)     # :359
Kcur = clip(Kraw, nullptr,     22.627417)     # :360
Vcur = rms_norm(Vraw, 1e-6)                   # :361
Rcur = clip(Rraw, attn_rel_clip, 8.0)         # :362
if !swa: Qcur *= tau; Rcur *= tau             # :364-367
table = rel_bias_pad(16x1025) @ Rcur          # :376
table -= sinks                                # :379  (every row)
attn(..., table, sinks=0)                     # :388  (zero sink slot)
```

**Identity 1, tau.** Reference multiplies Q and R by tau before the dot; the engine
multiplies the finished score. Since `tau` is a scalar per query,
`(tau·q)·k·scale + (tau·r)·b = tau·(q·k·scale + r·b)`. Identical, not approximate.
Verified end-to-end against llama.cpp at 9,216 tokens (same top-1, logit 27.7342 vs
28.3226; `autonomous-log.md:4996-5010`) [M]. At 9,216 tau is only 1.0117, so that
check validates the *formula*, not the 500K magnitude.

**Identity 2, bias/sink.** In the reference, `table` has `-sink` on **every** row and
the softmax has a zero sink slot:
`p_j = exp(s_j - sink) / (1 + Σ_k exp(s_k - sink)) = exp(s_j)/(exp(sink) + Σ_k exp(s_k))`.
The engine has no `-sink` in the bias and a real sink in the denominator:
`p_j = exp(s_j)/(exp(sink) + Σ_k exp(s_k))`. Same expression. This holds for
`d ≥ 1024` too: the reference's row 1024 is the zero pad row minus sink, the engine's
row is 0, and the missing `-sink` is exactly the difference between the `1` and the
`exp(sink)` in the denominator. **The far-bias "0" is exact, not an approximation** [A].

## 3. Measurements

### 3.1 The reference dump is post-cap [M]
`results/raw/kv16-16k/dump`, layer 5, f16 KV, 16,160 valid keys, 96 queries,
qpos 16064..16159. From `scripts/qk_cap_probe.py` →
`results/raw/qk-cap/summary.{txt,json}`.

| tensor | max | median | on the cap | over cap |
|---|---:|---:|---:|---:|
| Q (dump, post-tau) | 24.1647 | 14.6908 | 27.26% within 0.1% of 22.6274·tau | 0 |
| K (valid keys, 8 heads) | 22.6343 | 22.6274 | **96.13% ≥ 0.9999·cap** | 0 (max/cap 1.000306 = f16) |
| V | 11.3172 | 11.3137 = √128 | - | max rel err 3.14e-4 |

`q` max = `22.627417 · tau(qpos)` to 1.0000000, and `tau` at these positions is
1.0673-1.0679. The K cap binds on almost every row at 16K: **a missing K cap would be
loud at 16K, not invisible.** That alone kills the hypothesis.

### 3.2 The engine's own Q is post-cap at 16K and 500K [M]
QDMP1 dumps of `dqc` (copied immediately after the head-norm block,
`serve-500k.rs:2831-2835` then `:2971-2973`), parsed by `scripts/qk_cap_qdump.py` →
`results/raw/qk-cap/engine_qnorms.txt`.

| dump | tokens | slots (layers) | max norm | max/cap | at cap | rows > 1.01·cap |
|---|---:|---|---:|---:|---:|---:|
| `qdump-16k-q16d1.bin` | 3,863 | 8 (5,11,17,11,17,11,17,23) | 22.6274216 | **1.00000016** | 35.36% | **0** |
| `qdump-500k-c30.bin` | 6,549 | 8 | 22.6274218 | **1.00000018** | 35.05% | **0** |
| `qdump-500k-fit.bin` | 1,617 | 8 | 22.6274212 | **1.00000014** | 33.60% | **0** |

The cap is bit-exactly the engine's `cap_q` (the tiny excess is a few f32 ulps in the
norm). If the per-channel scale or the L2 clip were missing, the max would be far
above and the at-cap fraction would collapse.

One anomaly, flagged so nobody quotes it: `qdump-128k-l5.bin` (2026-11-30 07:51,
128 tokens, 1 slot) has max 28.8677 = 1.2758·cap and 937 rows over. 28.8677/22.6274 =
1.2758, i.e. **tau at ~pos 129k folded into the dump**. That dump predates the
current path and must not be used as a current-engine sample; its scale is evidence
that some early build applied tau before the dump, not that the cap is missing.

### 3.3 The stored 500K K is clipped [M]
The QDMP1 dumps cover Q only. The checkpoint stores K as q4_0
(`q4_append.comp`: `[kv][key][4 blocks][d:f16][16 qs][2 pad]`, 80 B/key), so the
stored row can be dequantised and its norm compared with the f16 reference.
`scripts/qk_cap_ckpt_norms.py` → `results/raw/qk-cap/ckpt_norms.txt`, ~2,048 keys
sampled per slot (step = stride/2048), all 8 heads of layer 5 (global) and 11
(global), plus layer 0 (SWA).

| checkpoint / slot | keys | valid rows | K median | K max | K > 24 |
|---|---:|---:|---:|---:|---:|
| `kv48-q16d1-s05` (16K reference arm) | 32,768 | 8,192 | 22.7015 | 23.4993 | 0 |
| `kv48-srv30-s05` (500K, in the 4/10 run) | 500,507 | 16,400 | 22.6989 | 23.4993 | 0 |
| `kv48-srv31-s05` (500K, fresh, partial) | 499,995 | 544 | 22.6650 | 23.4993 | 0 |
| `kv48-srv30-s11` (500K, second global) | 500,507 | 16,400 | 22.6800 | 23.4255 | 0 |
| `kv48-srv30-s00` (SWA layer 0) | 1,088 | 8,704 | 11.2145 | 23.4184 | 0 |

V medians are 11.34-11.39 against √128 = 11.3137 (q4 round trip). The 500K stored K
has the reference profile. Post-q4 rows can exceed the cap by up to 3.9%
(max/cap 1.0385) - that is q4 noise on a clipped row, **not** a missing clip; the
check is that no sampled row exceeds 24. Unclipped K would have a tail above the cap
as wide as the pre-clip distribution: 96% of the reference rows had to be clipped
down to 22.6274, so an unclipped store cannot look like this.

### 3.4 Bias row 1024 and "index saturation" [M + A]
`l5_bias.bin` is `[96][24][1025]`; `l5_index.bin` is the per-(query,key) row index.

- `index == min(d, 1024)` for **100.0%** of valid entries; every `d > 1100` maps to
  1024, one unique value [M].
- row 1024 is **not zero**: absmax 14.40, mean -1.20, std 3.89, p95|·| 10.11,
  token-varying (per-head std across tokens 0.94) [M]. That is `-sink`, not a pad
  bug: both ggml CPU pad (`ggml-cpu/ops.cpp:8592-8594`) and the Vulkan pad shader
  (`vulkan-shaders/pad.comp`, `is_src0 ? ... : 0.0f`) zero-fill the border, and the
  reference subtracts the sink from the whole table after the matmul
  (`build/inkling2.cpp:376-379`). -1.2 mean with 3.9 std is the sink distribution.
- 93.6% of keys are already at `d ≥ 1024` at 16K [M]. So the far-bias row is
  exercised at 16K far more than the near-window rows; if the engine's zero were
  wrong it would show at 16K.
- Identity 2 above makes the zero **exactly** equal to the reference. **Ruled out.**

### 3.5 tau sensitivity: the only op with the 16K→500K profile [M at 16K geometry]
`scripts/qk_cap_kv_error.py` → `results/raw/qk-cap/kv_error.txt`. Real layer-5 data,
96 queries, f16 K/V, the dump's own bias table, softmax and V sum in f32; 2,304
query-head rows. "rel" is the L2 error of the attention output per row.

| arm | rel mean | rel p95 | rel max | cos min | top-1 flips |
|---|---:|---:|---:|---:|---:|
| q4_0 K only | 3.657% | 10.812% | 29.917% | 0.9606 | 552/2304 |
| q4_0 V only | 3.039% | 9.734% | 15.241% | 0.9884 | 0 |
| q4_0 K+V | 5.261% | 12.364% | 31.125% | 0.9592 | 552/2304 |
| **tau × (1.4112/1.0679) = 1.3214** | **18.133%** | 42.734% | 103.765% | **0.7957** | 0 |
| tau dropped at 16K (×1/1.0679) | 3.913% | 9.633% | 17.457% | 0.9856 | 0 |

At 16K, a completely missing tau costs 3.9% - the same order as q4 KV's 5.3%, which
the 16K gate tolerates at 9-10/10. At 500K the tau factor is 32% larger than at 16K
(1.4112 vs 1.0679), and applying that ratio to the same scores moves the attention
output by 18.1% with cos 0.796. **That is the shape the task asked for** (a tau
error would be 3.9% at 16K and >18% at 500K). But the code
applies tau in `attn_scores.comp:81`, `attn_fused4.comp:90`, `attn_window.comp:240`,
`attn_prefill2.comp:330`, and the dispatch passes `tau_of(q0)` with q0 = the absolute
position (500032 for the first answer token) [A + M for the 9216 check]. So the op is
present; the sensitivity table is the reason any future tau change must be gated at
500K, not at 16K.

### 3.6 q4 KV: the flip argument, quantified [M + P]
q4_0 K score error on the real dump: std 0.272, p99|e| 0.807, max 2.245 score units,
against a score std of 2.549 and a top-1 gap of median 0.430 (p10 0.065)
[M, `results/raw/qk-cap/kv_error.txt` `score err:` line]. The top-1 margin is the
same order as the q4 error, so q4 flips 552/2304 query-head rows at 16K. Per-key
flip probability 2.91e-5 → **14.6 flips per head at 500K** [P from the measured
per-key rate].
The softmax is flat at 16K (mean top-1 probability 0.091, entropy 6.89 over
the 16K-key rows), so a flipped key barely moves the output; that is why 5.3%
output error still passes the 16K gate.
**q4 is the largest measured perturbation in the decode math, but its size does not
depend on N in the direction that would turn 9/10 into 4/10.**

### 3.7 The 4/10 is current main, on srv30, today [M]
`results/raw/qa-500k/qa-500k-dense-s11400714819323198485.score.txt`: 4/10, n01-n03
and num02 pass, p01-p03/num01/r01/s01 fail. The transcript shows the corruption:
"DoDolokhov", "NesNesvitski", "Prin Princess", "BolBol", "VasVasili" - word-onset
duplication, i.e. the id stream itself (the 2026-11-30 4K test already showed the
repeat in the ids, `autonomous-log.md:2536-2541`).
The run loaded **`srv30`** (`...err:22-23`), not the fresh `srv31`.

## 4. Ranked remaining causes (qk_clip removed)

1. **The 500K prefill / checkpoint state. [open, top]**
   `srv30`'s KV is from 2026-11-29 06:46, four days before this tree, written before
   `head_norm_rot` existed (new file, 2026-11-30 01:29), before the prefill-v2 kernel
   (`9c7ebfc`, 2026-11-29 14:27), and before several SWA/control fixes. Its stored K
   profile matches the fresh `srv31` at layer 5, so the *clip and q4 writer* agree;
   but the prefill's 24-layer hidden states at 500K have **never** been validated
   against an external reference. The only end-to-end prefill correctness anchors are
   16K (48-visit CPU check, worst max_abs 1.133e-2; `docs/prefill-attn.md:384-409`)
   and llama.cpp at 9,216 tokens. Neither covers chunk 30 of 30.
   Discriminator, already running: `srv31` (fresh prefill, current engine) → 500K
   dense 10- or 20-question QA. Pre-registered rule: `>= 9/10` (or `>= 18/20`) means
   the state was the cause and re-prefill is the fix; `4/10` again means the 500K
   path itself is wrong and the checkpoint is exonerated.

2. **q4 KV at 500K. [open, second]**
   5.26% attention-output error per visit at 16K geometry, 14.6 projected top-1 flips
   per head at 500K. The same 5.26% passes at 16K, so this is not sufficient on its
   own; it is the compounding term to test **after** (1) with f16/q8 K at 500K.

3. **tau at 500K. [present, correct; residual risk]**
   The 16K->500K tau change alone moves the attention output 18.1%, versus 3.9% for
   a missing tau at 16K. Present in every path and verified against llama.cpp only at
   9,216 (tau 1.0117). No 500K reference exists. Any future change to tau/floor is a
   500K gate, never a 16K gate.

4. **bias index saturation. [closed]** Exactly equivalent to the reference (Identity 2).

5. **qk_clip. [closed]** Present, correct, and binding; proven on the reference dump,
   the engine's Q at 500K, and the stored 500K K.

## 5. Patch

**No quality fix is indicated** - the audit found no missing or mis-scaled op, so a
"fix" would be a change without a defect. The only patch written is a *diagnostic*
that closes the engine-vs-reference gap if `srv31` comes back low. `StageDump`
already captures `dq` (pre-clip), `dqc` (post-clip Q), `dkc` (post-clip K), `drc`,
`dsink` and, with `INKLING_DUMP_KV=1`, the current key's q4 K row; the patch only
lets the plain m=1 decode path allocate the dump and write it, behind
`INKLING_STAGE_WRITE=<dir>`. That is exactly the set needed to diff against
`results/raw/kv16-16k/dump` at 16K (where the reference exists) and to self-check
the 500K geometry. Design and diff:
`results/raw/qk-cap/qk-dump-design.md`, `results/raw/qk-cap/qk-dump.patch`.
Not applied: the merge agent owns the tree and the card is busy.

## 6. Reproduce

```
.\.venv-scraper\Scripts\python.exe scripts/qk_cap_probe.py
.\.venv-scraper\Scripts\python.exe scripts/qk_cap_qdump.py
.\.venv-scraper\Scripts\python.exe scripts/qk_cap_ckpt_norms.py `
  results/raw/prefill-chain/kv48-q16d1-s05.bin results/raw/prefill-chain/kv48-srv30-s05.bin `
  results/raw/prefill-chain/kv48-srv31-s05.bin results/raw/prefill-chain/kv48-srv30-s11.bin `
  results/raw/prefill-chain/kv48-srv30-s00.bin
.\.venv-scraper\Scripts\python.exe scripts/qk_cap_kv_error.py
```
CPU only; no Vulkan binary was run.

## 10-line summary

1. `qk_clip` is applied: `head_norm` mode 0, per-channel `attn_q_clip` scale then L2
   cap 22.627417 for Q, `ones` scale and the same cap in place for K after the conv,
   `attn_rel_clip` then cap 8.0 for R, RMS for V [M/A].
2. The llama.cpp 16K dump is post-cap: K median 22.6274, 96.13% on the cap, max
   22.6343; Q max 24.1647 = 22.6274·tau exactly [M].
3. The engine's Q dump is post-cap at 16K and 500K: max 22.6274216, zero rows over,
   35% on the cap, in `qdump-16k-q16d1`, `qdump-500k-c30`, `qdump-500k-fit` [M].
4. The q4 K stored in `srv30`'s 500K checkpoint dequantises to norm median 22.699,
   max 23.499, no row above 24, matching the 16K reference profile [M].
5. `engine-graph.md` rows 8-9 are stale M1 status; the same file's Milestone-2 table
   already marks both DONE and validates them at 1e-6.
6. Bias at `d ≥ 1024` is zero in the engine and `-sink` in the reference; with the
   real sink in the denominator the two are algebraically identical, so index
   saturation is ruled out [M/A].
7. tau is the only op with the 16K-invisible / 500K-large profile: dropping it costs
   3.9% of the attention output at 16K, and the 16K->500K tau change alone costs
   18.1% [M]; it is present in all four kernels and verified against llama.cpp at
   9,216.
8. q4 KV costs 5.26% per visit (K 3.66%, V 3.04%) and 552/2304 top-1 flips at 16K,
   14.6 flips/head projected at 500K; the same error passes the 16K gate [M/P].
9. The 4/10 is today's main on the four-day-old `srv30` checkpoint, two-pass
   attention; the fresh `srv31` prefill (PID 9660, chunk 21/31 at 10:37) is the
   discriminator and its 500K QA is the next result [M].
10. **Next experiment:** finish `srv31`, run the same fixed-seed 500K dense QA, and
    apply the pre-registered rule (>=9/10 → stale state, re-prefill is the fix;
    4/10 → the 500K path itself, then the `INKLING_KVDUMP` engine-vs-reference diff
    at 16K).
