# The reference engine, bit for bit: stock MLX GEMV, a 66 B/key KV, and an "80%" that is our own byte count

Research round, **2026-12-04**. **No GPU work was submitted.** Everything here is either read
from the published source [L], already measured on this box [M], or arithmetic from those two
[A]. The one number that reorganises the picture is arithmetic, and it is written out so it can
be checked in ten seconds (§3).

Sources read in full: arXiv:2611.29092v1 TeX source (`main.tex`, 233 lines), the artifact
`github.com/aminems/inkling-1m-mlx` at `main` (`src/kv_lm2_metal.py`, `src/m6_accel.py`,
`benchmarks/bench_lm2_1m.py`, `paper/paper_data.json`), the model card
`mlx-community/Inkling-2-Mini-oQ4e-mtp` (per-tensor bit table), and the runtime it patches,
`jundot/omlx` (`patches/inkling2/model.py`, `kernels.py`). The paper cites
`github.com/aminems/AppleSiliconFFT` in the TeX header; the reproducibility section and the
README point at `inkling-1m-mlx`, which is the tree that contains the kernel. There is no
supplementary, no profile trace, and **no dispatch count anywhere in the paper or the repo**.

---

## 0. Verdict

1. **Their weights are not exotic and are not faster than ours.** All GEMV is stock MLX
   `quantized_matmul` on a mixed 4.5/8.5-bit oQ4e checkpoint. The only hand-written kernels in
   the artifact are four KV kernels (quant, dequant, split attention, LSE reduce). Per-token
   weight traffic is **3.70 GB** vs our **2.81 GB** — **1.31x in our favour**.
2. **Their KV is the whole story: 66 B per key per head, 2.0625 bits/coord, versus our 160 B,
   5.0 bits/coord.** 2.42x fewer bytes on the binding term, and 2.13x on the measured KV read
   (2.41 vs 5.13 GB/token). That single row accounts for all of our excess per-token traffic.
3. **The "80%" does not exist in the source.** The paper's own best kernel number is
   **73.4 GB/s = 49%** of the 150 GB/s it states (§IV-B). Its end-to-end 13.81 tok/s at 512K
   is **84.4 GB/s = 56%** once its own per-token bytes are counted. `13.81 × 8.70 GB` (our
   bytes) `= 120 GB/s = exactly 80%` — that is where the figure came from. Their rate is
   **~2x below our best measured rate**, not 2x above it.

Consequence: there is no execution trick to reverse-engineer for 2-3x. There is one
representation to port for 2.13x on KV bytes, and our own lane-stride work for the weight term.

---

## 1. What they actually run, per component

### 1.1 Weight format (per tensor)

The checkpoint is `mlx-community/Inkling-2-Mini-oQ4e-mtp`, 16,211,691,939 B (15.10 GiB
active), average **4.915 bits/weight** [L, model card]. The card's own words:

> "oQ4e keeps the routed experts of layers 0 to 19 in their source NVFP4 format and requantizes
> the MXFP8 experts of layers 20 to 23 to affine 4-bit. It stores the attention projections, the
> embeddings and the vocabulary head as affine 8-bit. The vision encoder and the DSpark draft
> keep BF16, and the router and the loop controllers keep FP32."

| tensor class | theirs [L] | bits/w | bytes per visit / per token | ours [M, GGUF census] | bits/w |
|---|---|---:|---|---|---|
| routed experts, w1+w3+w2 | NVFP4 g16 fp8 scale (L0-19); affine 4 g64 (L20-23) | 4.50 | **35.8 MB** per visit → **1.720 GB**/token | IQ1_S (w1/w3) + IQ2_XXS-class `t42` (w2) | 1.56 / 2.25 |
| attention q, k, v, o, rel | affine 8-bit, group 64 | 8.50 | **21.0 MB** per visit → **1.008 GB**/token | q8_0 / q6_K / q5_K (+ a 7.1 MB `attn_gate` the MLX graph does not read) | 6.56-8.50 |
| dense / shared expert | **none** (`n_shared_experts = 0`) | - | 0 | none | - |
| router | FP32 | 32.0 | 1.18 MB per visit → 0.057 GB | f32 | 32.0 |
| loop controllers | FP32 | 32.0 | **0.420 GB**/token over 48 visits | f32 | 32.0 |
| lm head | affine 8-bit, group 64 | 8.50 | **0.492 GB**, read every token | iq4_xs | 4.25 |
| vision encoder, DSpark draft | BF16 | 16.0 | not read in text decode | n/a | - |
| **total per token** | | | **3.696 GB** [A] | | **2.811 GB** [M/A] |

Our 2.811 GB is not an estimate: it is the exact 48-visit schedule (`6 prelude + 3×12 looped +
6 postlude`) summed over the GGUF tensor census, with 8/128 experts per visit and the full
201,024-row head (`scripts/gguf_tensor_census.py` → `scripts/ref_bytes.py`). It reproduces the
`2.811 GB` row in `docs/above-ceiling.md` bit for bit.

The composition is the surprising part:

| component | theirs | ours | |
|---|---:|---:|---|
| experts | 1.720 GB (47%) | **0.920 GB** (33%) | we are **1.87x cheaper** — 1.79-2.25 vs 4.50 b/w |
| attention | 1.008 GB (27%) | 1.244 GB (44%) | they are 1.23x cheaper (no `attn_gate`, no q5_K tail) |
| loop ctrl + router + misc | 0.477 GB (13%) | 0.400 GB (14%) | we are 1.19x cheaper |
| head | 0.492 GB (13%) | 0.246 GB (9%) | we are 2x cheaper |
| **sum** | **3.696** | **2.811** | **1.31x in our favour** |

So **expert precision is already a win for us** (0.80 GB/token saved) and it is partly spent on
attention overhead. Their 4.5-bit experts are not a technique to copy; our 1.79-bit experts are
the better trade at this context.

The card's arithmetic is self-consistent: NVFP4 g16 = 4 + 8/16 = 4.50; affine 4 g64 = 4 +
(16+16)/64 = 4.50; affine 8 g64 = 8 + 32/64 = 8.50.

### 1.2 KV format — the exact container

The headline 2.0625 bits/coordinate is the average of **K at 2.125 b/coord and V at 2.000
b/coord**, per 128-element head vector [L, §III-A]:

> "V requires **no stored scale whatsoever** (exact b bits/coord), while K stores one fp16 RMS
> norm per 128-element vector (b + 0.125 bits/coord)"

and [L, §III-B]:

> "Far prefix [0, N-1024): Spilled in 256-token chunks through SRFT and packed into 2-bit codes
> (32 bytes/row for K, 32 bytes/row for V, plus 2 bytes/row K-scale = **66 bytes/head/token**)."

| | K | V | total |
|---|---:|---:|---:|
| codes | 32 B = 128 coords × 2 bit | 32 B = 128 coords × 2 bit | 64 B |
| scale | 2 B fp16, one per 128-coord vector | **none** (unit-RMS V) | 2 B |
| **bytes per key per head** | **34** | **32** | **66** |
| effective bits/coord | 2.125 | 2.000 | **2.0625** |

Layout, verbatim from `src/kv_lm2_metal.py:3-14`:

```
K codes:  (n_kv, cap, 32) uint8   [4 coords packed per byte: lane l owns coords 4*l..4*l+3]
K scales: (n_kv, cap)     float16 [1 per-token RMS scale -> 2.125 bits/coord]
V codes:  (n_kv, cap, 32) uint8   [unit-RMS V -> ZERO scale array -> 2.000 bits/coord]
```

- **Block = the whole 128-dim head vector.** Not 32, not 64. 32 bytes hold all 128 coords,
  4 coords per byte, and lane `l` of a 32-lane simdgroup owns coords `4l..4l+3`
  (`kv_lm2_metal.py:52`, `:118`). One byte load per lane = one 32-byte coalesced sector per key.
- **Codebook:** 4-level unit-Gaussian Lloyd-Max, `C = {-1.5104, -0.4528, +0.4528, +1.5104}`,
  thresholds `{±0.9816, 0}` (`:24`), MSE 0.1175σ² [L, §III-A]. K and V use the **same**
  codebook; they differ only in the scale.
- **Rotation:** orthonormal real SRFT (sign flip + `rfft` packing) applied to K and V before
  quantisation, and to `q` once per query; the single output vector is inverse-transformed once
  per global visit. Zero inverse FFTs over the cache [L, §III-A].
- **No per-token, per-block, per-channel or outlier path.** This is why the row is exactly 32 B
  and the kernel can be a 256-entry LUT. The 2 bits are only viable because the model normalises
  V to unit RMS without a learned gain (`use_value_norm_no_gamma=True`) and has no RoPE, so the
  rotated coordinates are i.i.d. near-Gaussian and need no scale (§II-A, §III-A).

Our container for comparison [M, `docs/attn-bytes-audit.md:369`]: **80 B K + 80 B V**, each
`4 × (f16 scale in the low half of a u32 + 16 B nibbles)` = 4-bit codes with group-16 scales,
5.0 bits/coord; 8 of the 80 B are the never-read high halves of the scale words, so 72 B is the
useful payload. K and V are identical.

### 1.3 The kernel that runs each part

| part | what runs it | evidence |
|---|---|---|
| every weight GEMV | **stock MLX 0.32.4** `quantized_matmul` on `nn.QuantizedLinear` (oQ4e/NVFP4 mode); no custom GEMV in the artifact | [L] §IV "using mlx 0.32.4"; repo has only 4 Metal kernels |
| MoE routing | oMLX `kernels.route_topk` (Metal) | [L] `patches/inkling2/model.py:550` |
| expert matvec | oMLX `gather_mm`-style `w2(act, idx, do_sort)`; reads only the 8 chosen slices | [L] `model.py:521` |
| attention-residual mix | oMLX fused Metal kernel | [L] `patches/inkling2/kernels.py:228` |
| global attention | **`kv_lm2_metal.py`**, 4 kernels: quant, dequant, split-attn, LSE-reduce | [L] |
| near window + merge | `@mx.compile` graph: bf16 scores + banded bias + sink, then exact 2-way LSE merge | [L] `m6_accel.py:198-230` |
| query/output SRFT | MLX native Metal `rfft`/`irfft`, 24 heads | [L] `m6_accel.py:37`, `:55` |

The attention kernel is the only performance-relevant hand-written code, and the paper is
explicit about its three choices (all [L], §III-C):

| property | value |
|---|---|
| threadgroup | **4 simdgroups (128 threads)**, `self.nsg = 4` (`:229`); one simdgroup owns one partition of one KV head |
| grid | `(n_tgs × 32 × 4, n_kv, 1)` (`:305`) |
| work per lane | 4 coords = 1 byte of K, 1 byte of V, per key |
| tile | **8 keys per unrolled block** (Block-8), 3 query heads in registers (`half4 q0,q1,q2`) |
| split-K | `target_parts = 256 if N >= 262144 else 128 if N >= 65536 else 64` (`:295`); `nparts = n_tgs × 4`; `chunk = ceil(N/nparts)` (`:296-298`) |
| dequant | 256-entry `threadgroup half4 LUT[256]` (2 KiB), one lookup decodes 4 coords, "replacing 28 shift/mask/select instructions" |
| rescale | one `exp2` per 8 keys per head instead of per key |
| reduce | one exact LSE reduction dispatch, grid `nq × 128`, 128 threads |
| GQA | `r=3` query heads served from one decode, zero padding (vs 62.5% waste when padding 3→8) |
| occupancy | not measured; the paper only claims "64-256 partitions per KV head saturates M6's GPU cores" |

Measured rates, the complete set the paper gives:

| kernel | GB/s | % of 150 |
|---|---:|---:|
| naive LM2, per-token `exp()` | 41.7 | 27.8% |
| + Block-8 lazy `exp2` | 59.4 | 39.6% |
| + 256-entry `half4` LUT (final) | **73.4** | **48.9%** |
| derived marginal KV rate, 512K→1M delta | 67.8 | 45.2% |

`73.4 GB/s × 7.65 ms/layer` at 1M matches the 4.37 GiB cache divided by 8 global layers, so the
number is internally consistent. **No GEMV rate and no dispatch count are reported.** That is a
hole: the weight path is ~60% of their token at 512K and the paper never measures it. Their 4K
point (39.58 ms/token) implies ~99 GB/s on a ~3.9 GB token [A], which is the closest thing to a
weight-path rate in the source.

### 1.4 Visit schedule at 512K

`make_m6_cache` builds **one cache per logical visit** by walking `model.model._schedule`
(`m6_accel.py:236-250`), so 48 visits get 48 independent caches:

| visit class | count | container | bytes read per token at 512K |
|---|---:|---|---:|
| sliding (W=1024) | 40 | bf16 ring, capacity `2W+256`, read `min(len, W+L-1)` = 1024 rows | **0.168 GB** |
| global | 8 | far prefix `[0, N-1024)` at 66 B + near 1024 bf16 + sink | **2.244 GB** |
| **total** | 48 | | **2.412 GB** |

- Far read = `8 visits × 8 KV heads × 66 B × (524288 − 1024)` = **2.210 GB**.
- Near = `8 × 8 × 1024 × 128 × 2 B × 2` = 33.6 MB (bf16 K and V, no quantisation).
- Global KV at 512K = 2.31 GiB on the card, matching the paper's Table I.

**The 3 loop passes do not share anything.** The 12 looped layers are visited three times, each
visit owns a cache seeded with its own `visit_idx` (`:248`), and each pass writes different K/V
for the same token because the hidden state differs. Six of the eight global banks are the same
two physical layers' three passes — recomputed, not re-read. So the 8 banks are irreducible
*without* cross-pass sharing, and the loop's cost is contained only because **5 of every 6
visits are sliding and therefore bounded at 1024**: the 48-visit loop costs `8·N`, not `48·N`.
That is the single most important scheduling decision in the paper, and we already implement it
(our read is exactly 8 banks × 160 B × 500K = 5.128 GB, `docs/above-ceiling.md:331`).

### 1.5 Dispatch and graph model

- `bench_lm2_1m.py:82-84` and `server.py`: **one `mx.eval(nxt)` per token**. No graph capture,
  no persistent kernel, no megakernel, no CUDA-graph analogue. MLX builds the lazy graph and
  encodes it into Metal command buffers on one thread; there is no per-kernel CPU
  synchronisation inside the token.
- Kernel count per token: not reported. Structural estimate **~1,000-1,300** (`48 visits × ~20-25
  ops` + 8 global visits × 5 custom kernels + head/sample) [A]. The custom-kernel part is only
  `8 × (rfft + split-attn + reduce + irfft + near/merge) = 40` launches.
- The only explicit fusion is `@mx.compile` on `_near_window_with_rel_and_merge`
  (`m6_accel.py:198`).
- So the comparison is not "1 kernel vs 2,912". It is **1 CPU sync + ~1,200 GPU kernels in one
  command buffer** vs our **2,912 dispatches + 1,675 barriers with a 1.23 µs marginal dispatch
  and 3.7 µs barrier cost = 9.8 ms/token** [M, `docs/terms-5.md`; commit `020c919`]. That 9.8 ms
  is 15% of our 63.6 ms token, not 60%.

---

## 2. Side by side

Our two published cells: **brief cell** 8.18 GB/token at 66-95 ms (the number in the task), and
**charter cell** 8.70 GB/token at 52.2-63.6 ms (`docs/above-ceiling.md` §1). The term model
below is the charter cell, because it is the one with a measured breakdown.

| | **ours** RX 6700 10 GB, 500K | **theirs** M6 32 GB, 512K | ratio |
|---|---|---|---|
| **expert format** | IQ1_S 1.56 (gate/up) + IQ2_XXS 2.25 (down) = **1.79 b/w** [M] | NVFP4 g16 **4.50 b/w** (L0-19), affine4 g64 4.50 (L20-23) [L] | 2.5x fewer bits, 1.9x fewer bytes, us |
| **attention format** | q8_0 / q6_K / q5_K, **6.56-8.50 b/w** [M] | affine 8-bit g64 **8.50 b/w** [L] | ~same |
| **dense/shared** | none | none (`n_shared_experts=0`) | same |
| **head** | iq4_xs **4.25 b/w**, 246 MB [M] | affine 8-bit **8.50 b/w**, 492 MB [L] | we 2x smaller |
| **router / loop ctrl** | f32, 32 b/w | f32, 32 b/w | same |
| **weight bytes / token** | **2.811 GB** (census over the exact 48-visit schedule + head) [M] | **3.696 GB** (experts 1.720 + attn 1.008 + head 0.492 + ctrl 0.477) [A] | **1.31x, us** |
| **KV bytes / key / head** | **160 B** = 80 K + 80 V, group-16 f16 scale, **5.0 b/coord** [M] | **66 B** = 34 K + 32 V, one f16 RMS per 128 for K only, **2.0625 b/coord** [L] | **2.42x, them** |
| **KV bytes / token** | **5.128 GB** = 8 banks × 8 heads × 160 B × 500K [M] | **2.412 GB** = 2.210 far + 0.034 near + 0.168 ring [A] | **2.13x, them** |
| **total bytes / token** | **8.18 GB** (brief cell; 8.70 charter cell) | **6.108 GB** | **1.34x, them** |
| **decode time** | 52.2-95 ms (window-dependent) [M] | 72.40 ms [L] | ~tie |
| **tok/s** | 10.5-19.2 [M] | 13.81 [L] | ~tie |
| **achieved GB/s** | 91.5-166.7 [M/A] | **84.4** [A] | **1.0-2.0x, us** |
| **% of peak** | **29-42%** of 315 (53% best cell) | **56.2%** of 150 | 1.3-1.9x, them |
| **dispatch / token** | 2,912 kernels + 1,675 barriers, **9.8 ms** [M] | ~1,000-1,300 kernels, **1 CPU sync**, no graph capture [A] | 2.4x count, ~10 ms |
| **kernel rate: GEMV** | 141 GB/s (ladder 315 on the same bytes) [M] | not reported; derived ~99 GB/s at 4K | we 1.4x |
| **kernel rate: KV** | **255 GB/s** = 81% of 315 [M] | **73.4 GB/s** = 49% of 150 [L] | **we 3.5x** |
| **KV wall-clock** | 20.1 ms [M] | 32.8-35.6 ms [A] | **we 1.7x** |

Note on the two "total" rows: the weight and KV rows are *tensor reads* and sum to 7.94 GB for
us; the measured end-to-end cells are 8.18 and 8.70 GB because they include activation, KV
append, head-write and scratch traffic. The 0.24-0.76 GB difference is not weights.

Two rows are worth saying out loud:

- **On the one kernel they hand-wrote, we are 3.5x faster in GB/s and 1.7x faster in wall time,
  while reading 2.1x more bytes.** Their 2-bit KV is a *bytes* win, not a *bandwidth* win. The
  66 B row forces 32 B transactions per key and a LUT decode; it buys capacity and loses rate.
  At 1M tokens it costs them 61 ms of a 105 ms token (58%), which is why their curve falls to
  9.52 tok/s.
- **Our weight path is at 141 GB/s where the same buffer does 315** — the 68 B lane stride,
  measured on this box (`docs/above-ceiling.md` §0, `ladder.log`). That is the 2.23x that is
  actually available, and it has nothing to do with the reference.

---

## 3. The 80% audit

The claim in the brief: 13.81 tok/s at 512K on a 150 GB/s M6 is "~80% of its device bandwidth".
Here is every way to compute it, with the source of each input:

```
13.81 tok/s x 8.70 GB   (OUR charter bytes)   = 120.1 GB/s = 80.1% of 150   <- the 80%
13.81 tok/s x 6.108 GB  (THEIR bytes/token)   =  84.4 GB/s = 56.2% of 150   <- their rate
73.4 GB/s               (their own kernel)    =            48.9% of 150   <- their claim
13.81 tok/s x 8.18 GB   (our brief cell)      = 113.0 GB/s = 75.3% of 150
```

The 80% is produced by multiplying **their tok/s by our bytes/token**. It is a unit error, not a
measurement. The paper never states 80% anywhere; the highest utilisation in the source is the
73.4 GB/s kernel at 49%.

The same arithmetic explains the whole "2-3x" without any execution difference:

```
byte ratio      ours/theirs = 8.18 / 6.108 = 1.34x
peak ratio      315 / 150                 = 2.10x
product                                    = 2.81x   <- the entire 2-3x
absolute rate   166.7 / 84.4               = 1.98x   in OUR favour
```

So the percentage gap is 2.8x and the tok/s gap is ~1.0x (13.81 vs 10.5-19.2). Both are true at
once because the denominators differ by 2.10x and the numerators by 1.34x.

**The one soft spot in this audit** is that 150 GB/s is the paper's *stated* DRAM number, not a
measured STREAM result, and Apple memory controllers typically reach 85-95% of the LPDDR number.
If the M6's achievable peak is ~105 GB/s, their 84.4 GB/s is ~80% of *achievable*, and a real
utilisation gap of 167/315 = 53% vs 80% remains — 1.5x, not 3x, and already localised by our own
ladder to the 68 B lane stride. Both readings agree on the actionable item: **the reference has
no rate technique we lack; it has a byte layout we lack.** [L] for 150, [P] for the achievable
estimate.

---

## 4. The single most likely explanation

**Their per-token traffic is 6.108 GB, not 8.70. The 80% is our bytes divided by their tok/s.**
Normalised, their engine runs at 84.4 GB/s — 56% of the peak they state, 49% on their own best
kernel — while ours runs at 91.5-166.7 GB/s. We already move **1.0-2.0x more bytes per second
than the reference**, and we already read **1.31x fewer weight bytes**. The 2-3x is 2.10x peak
ratio times 1.34x byte ratio, exactly.

The only mechanism in the paper that is genuinely better than ours is the **66 B/key/head KV
container (2.0625 b/coord vs our 5.0)**, and it is better in *bytes*, not in *rate*: their KV
kernel is 3.5x slower than ours in GB/s. That is the thing to port, and it is worth 2.13x on the
binding term.

If one insists on a utilisation gap rather than an accounting one, the answer is the same
mechanism seen from the other side: their 56% of 150 is ~80% of a realistic ~105 GB/s LPDDR
ceiling, while our 53% of 315 is measured on a ladder that reaches 315 on the *same* buffer — so
our 1.5x utilisation deficit is the lane stride, already isolated to 141.5 vs 315.4 GB/s on
identical bytes [M].

---

## 5. The one experiment

**R1 — replace the 8 global KV banks with a 66 B/key container, change nothing else, and measure
both tok/s and achieved GB/s at 500K.**

Why this is the decisive test: it holds the engine, the weights, the schedule and the kernel
fixed and changes only bytes. If tok/s rises by the byte ratio at constant GB/s, the reference's
advantage was bytes and the 80% was accounting. If it does not, their kernel/format really does
something ours does not, and the LUT/Block-8 design is the term.

- **Change:** 8 global banks only. K = SRFT + 2-bit Lloyd-Max + one fp16 RMS per 128 coords
  (34 B); V = SRFT + 2-bit Lloyd-Max, no scale (32 B); far prefix `[0, N−1024)`, near 1024 bf16,
  exact two-way LSE merge. Codebook `{±1.5104, ±0.4528}`, thresholds `{±0.9816, 0}`. The 40
  sliding visits stay as they are (already ~0.17 GB).
- **Bytes:** KV **5.128 → 2.115 GB**; weights unchanged at 2.811 GB. Tensor traffic
  7.94 → 4.93 GB/token (−38%) [A].
- **Predicted time** from the measured term table (`docs/above-ceiling.md` §1): KV 20.1 → 8.3 ms,
  token 63.6 → **51.8 ms = 19.3 tok/s**; in the good window 52.2 → **40.4-42.5 ms = 23.5-24.8
  tok/s** depending on whether the KV term there is 16.5 or 20.1 ms [A].
- **Gate (explanation holds):** ≥ **20 tok/s** at 500K with 10Q ≥ 6/10, achieved GB/s within
  10% of the pre-change cell on the same window.
- **Falsifier (explanation fails):** ≤ **16 tok/s**, or achieved GB/s drops >20%. Then the 2-bit
  container costs more rate than it saves in bytes, their LUT + Block-8 design is the missing
  piece, and the next port is exactly those two kernel features.
- **Control that isolates rate from bytes without a codec:** one shader edit that makes the KV
  loop read only 41% of each bank (a key-stride clamp, no quality claim). Same 2.42x byte cut,
  zero new format. If that alone saves ~11.9 ms, time tracks bytes at constant GB/s and the
  codec is safe to spend on; if it saves much less, the KV path is latency-bound and the codec
  must be batched differently. **This control is the cheap version and can run before R1.**
- **Order of work, no wasted GPU:** (1) CPU-side cos/LSE gate of the SRFT codec on the existing
  16K dump via `scripts/kwriter_probe.py --arm srft` (the arm already exists in
  `docs/methodology-sweep-4.md` P1); (2) the 41% key-stride timing control; (3) the 500K 10Q A/B.
- **Cost:** one 500K QA run on the existing prompt. No new checkpoint, no prefill.

The experiment is falsifiable in one number and, if it passes, it ships 19-23 tok/s at 500K —
1.4-1.7x the reference's 13.81, on 10 GB, with no kernel work.

---

## 6. What not to port

| thing | why not |
|---|---|
| stock MLX `quantized_matmul` | derived at ~99 GB/s at 4K, 1.4x slower in GB/s than our GEMV (141), and our GEMV is already the *broken* one at 141/315 |
| oQ4e 4.5-bit experts | 2x more bytes than our 1.79-bit experts for the same output; we already save 0.80 GB/token on this row |
| the 73.4 GB/s GQA-packed attention kernel | our KV path already runs at 255 GB/s; their kernel is 3.5x slower in GB/s. Its value is the *row layout*, not the schedule |
| `mx.compile` near-window | worth <2 ms at our dispatch cost, and we already fuse ffn/attn |
| the 1M context claim | it is a capacity result on a 32 GB unified box; at 1M their own token is 58% KV and 9.52 tok/s |

## 7. What to port, in one line each

1. **66 B/key KV** — 2.13x on the binding term, exactness argument included (banded bias is zero
   past 1024), quality +0.13 PPL / 3-of-3 passkey at 32K on our own model.
2. **Bounded sliding visits** — we already have it; confirm the 40 visits never re-read full
   history after the next engine change (the paper's PR #5512 is the reference implementation).
3. **The unit-RMS-V fact** — it removes the V scale array entirely. It is a property of the
   checkpoint (`use_value_norm_no_gamma=True`), already true for us; it is why 2 bits is enough.

---

## 8. Evidence index

| claim | source |
|---|---|
| 2.0625 b/coord, 66 B, 32 B rows, fp16 K scale only | [L] `main.tex` §III-A/§III-B; `kv_lm2_metal.py:3-14` |
| 256-entry half4 LUT, Block-8 exp2, r=3 in registers, split-K 64-256 | [L] §III-C; `kv_lm2_metal.py:88-181`, `:229`, `:295-306` |
| 73.4 GB/s, 7.65 ms/layer at 1M, ladder 41.7/59.4/73.4 | [L] §IV-B, Fig. 2 |
| 13.81 tok/s, 72.40 ms, 2.31 GiB KV at 512K | [L] Table I |
| 15.10 GiB, 4.915 b/w, per-tensor bit table, 3.4B active, 0 shared experts | [L] model card |
| one cache per visit, 48 visits, 1024 ring | [L] `m6_accel.py:236-250`; §II |
| no GEMV kernel, MLX 0.32.4 | [L] §IV; repo tree |
| synthetic cache fill, decode-only timing | [L] `bench_lm2_1m.py:20-56`; §V limitation |
| our 5.128 GB KV, 160 B/key, 8 banks | [M] `docs/above-ceiling.md:331` |
| our KV at 255 GB/s, weights at 141, ladder 315 | [M] `docs/above-ceiling.md` §0-§1, `ladder.log` |
| our 2,912 dispatch / 1,675 barriers / 9.8 ms | [M] `docs/terms-5.md`; commit `020c919` |
| our 8.70 GB at 52.2-63.6 ms (15.7-19.2 tok/s), 17.0 tok/s / 152.6 GB/s recorded cell | [M] `docs/above-ceiling.md` §1; commit `931ec4b` |
| our 2.811 GB weights/token over the 48-visit schedule | [M/A] `scripts/ref_bytes.py`; `docs/above-ceiling.md` §1 |
| our per-tensor types/bytes | [M] `scripts/gguf_tensor_census.py` → `results/raw/ref-engine/gguf-census.json` |
| all derived byte/rate arithmetic | [A] `scripts/ref_bytes.py` → `results/raw/ref-engine/bytes.txt` |

## 2026-12-04 - KV clamp control: 41% global loop bound, 500K gate queued [M/A/P]

Cheap time control for the 66 B KV container. `INKLING_KV_CLAMP=f` truncates the **global**
attention key bound (scores and vsum) to `floor(f * (q0+1))`; SWA is untouched, same
kernels, same blocks, fewer iterations. Answers are wrong by design; this is a time
experiment. Implementation: `rust-engine/src/bin/serve-500k.rs` (`kv_clamp`, `attn_keys`);
driver `scripts/kv-clamp-gate.ps1`; one waiter `scripts/post-v40c-queue.ps1` runs it under
`window-gate` after the v40c 500K capture releases the lock.

**Logical bytes [A].** Global KV read at 500K is 8 bank reads x 0.641 GB = **5.126 GB**;
clamp 0.41 = **2.102 GB**. Token total 8.70 -> **5.68 GB** (2.811 weights + 2.102 KV +
~0.76 other); the 66 B container projection 7.94 -> **4.93 GB**. Dispatch **calls** are
unchanged (2,912; the clamp changes the key loop, not the number of dispatches); the four
global-attention workgroup grids shrink by 59%.

**Pre-registered gate arithmetic [P/A].** The measured 500K control is 56-57 ms / 17.0
tok/s, and the phase table's KV term is 16.4 ms (quality-500k 12.3). Clamping 59% of it
saves ~9.7 ms: 57 -> **47.3 ms**, ratio **0.83**, drop **17%**, below the 30% gate. The
gate requires a KV term >=29 ms of 57 (>=51% of the token); the table says 29%, so the
pre-registered verdict is **the KV read is not the term** and the 66 B container should
not be built on this evidence. The measured control+clamp pair is queued; if its drop is
>=30%, the table is wrong and the container is worth building.

At 128K the global KV is 1.343 GB; clamp 0.41 saves ~2.5 ms of a 59 ms token (4%), so the
128K product does not need the clamp. The 500K cell is the only one where the KV share is
large enough to test.


### Measured 500K clamp pair (ADMISSIBLE, same window) [M]

`window-gate` state **FAST, ADMISSIBLE** (flush 271 GB/s); `srv30`, ctx 499995,
bank 3.0 / tail 8, decode 16, temp 0. Raw: `results/raw/kv-clamp/kvclamp-summary.json`,
`results/raw/window/kvclamp-verdict.json`.

| arm | p50 | tok/s | dispatch | barrier |
|---|---:|---:|---:|---:|
| control (clamp 1.0) | **176.4 ms** | 5.57 | 2,792 | 1,555 |
| clamp 0.41 | **157.4 ms** | 6.25 | 2,792 | 1,555 |

Ratio **0.892**, drop **10.8%**; the 30% gate **FAILS**. The implied clampable KV term is
**32.2 ms** (19.0 ms saved / 0.59), 18% of the token. The absolute p50 is higher than the
63-95 ms prior because this A/B used the 3.0 GB bank / tail 8 and a fresh checkpoint
session; the same-window ratio is the gate, not the absolute. Dispatch calls and barriers
are identical; the clamp changes the key loop, not the launch count (the four global
attention workgroup grids shrink 59%).

