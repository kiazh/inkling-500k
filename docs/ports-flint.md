# Ports from Flint and maya: WHT KV, prefill tiles, routing bias

Status: measured on the real model at 16K (port 1), static analysis of the
prepared kernel (port 2), source study plus arithmetic on our own numbers
(port 3). Sources read at
`kaiwencui/flint@e407bae` and `dlaszlo/maya-ik2-8gb@69e08ee`.
Nothing here is an end-to-end PPL or NIAH result unless it says so.

---

## 1. WHT-rotated 4-bit KV

### 1.1 What Flint actually does (verified from source, not the README)

`src/kernels/inkling2_wht.cu`, `inkling_kv_sconv_write_wht_kernel`:

- **Axis**: the 128-element head dimension, one transform per (token, KV
  head). Not per channel over tokens, not per 32-value block.
- **Transform**: plain 128-point Walsh-Hadamard, orthonormal
  (`inv = rsqrtf(128)`), no random signs. `H^T = H`, `H^2 = I`. Flint's
  comment: single-channel outliers spread by sqrt(128) = 11.3x.
- **Which tensors**: V always; K when `K_IS_4BIT`. In `--kv-wht84`
  (K8V4) K is INT8 and is **not** rotated, and the decode kernel uses an
  unrotated INT8 Q for it. K and V are rotated in K4V4.
- **Scale**: one BF16 scale per (token, KV head), `amax / 7`, symmetric
  nibbles -7..7, offset-binary (+8) packing. 64 B codes + 2 B scale = 66 B
  per head/token = **4.125 bpw**. (The Lloyd-Max `2.65*rms` clip in the same
  file is only for the V side of K8V4.)
- **Read side**: Q is rotated once per (query, head) before the dot; the
  split-K/V output is inverse-rotated once in the reduce epilogue. Since H is
  symmetric, the same function is the inverse. The relative-bias term is
  added after the dot, unchanged.
- **Bytes at 1M**: 8.25 GiB for global KV, 12.25 GiB for K8V4.
- **Claim check**: the survey's "PPL 2.0993 vs 2.0715, equal bytes" is the
  **K8V4** configuration on Qwen2.5 (INT8 K + WHT4 V, 6.125 bpw) against
  BF16, not K4V4 against q4_0. The K4V4 receipts are cos 0.990761 on
  Inkling and `3/3` NIAH at 1M; there is no equal-bytes PPL table for K4V4
  in the repo. Treat the survey line as a quality-per-byte argument, not an
  equal-bytes measurement.

### 1.2 Instrument: a real f16 KV dump (the old 128K dump cannot answer this)

`results/raw/sparse-128k-final` is q4_0 K/V. Re-quantising it with q4_0 is
exactly on-grid, so the "q4 direct" baseline has 0.000% error and any
rotation looks like pure added error. That dump can measure *relative*
selection, not quantiser quality.

Cross-check: `docs/ports-kv.md` (in flight, untracked at the time of writing)
reports that rotation costs 1.6 points at 4 bits. That measurement uses the
q4-dequantised 128K dump as its reference, so the unrotated q4 arm is on-grid
by construction and the rotated arm pays for error the baseline never had.
It cannot see the rotation win; the f16 dump below can. The two results are not
in conflict about the same quantity.

New dump: `results/raw/kv16-16k`, layer 5, **f16 K/V**, 16,384 keys,
96 queries, generated with the prelude-only build. Files are `l5_*.bin`.
Run 191.5 s total on the card (32,554-token prompt, dump at 16K, one token).

Analyzer: `rust-engine/src/bin/attn-wht.rs` (CPU, 18 configurations).
Reference = dense attention over the f16 K/V with the real Q, relative-bias
table, per-key index and mask from the dump. Metric = per-(query, head)
attention-output relative L2 error and cosine over 2,304 pairs.
CPU self-check: on the q4 dump the q4_0 re-quantisation reproduces the dump
with 0.000% error, so the block layout and quantiser match llama.cpp.

### 1.3 Measured (f16 reference, layer 5, 16,384 keys, 96 queries)

`B/head` is bytes per 128-value K or V vector per token; `total` is K+V.
The engine's own block is 20 B/32 values (5.0 bpw); this dump is llama.cpp's
18 B/32 (4.5 bpw). Both are 4-bit codes; only the container differs.

| K/V format | B/head | total | bpw | mean err | cos | p99 | worst pair |
|---|---:|---:|---:|---:|---:|---:|---:|
| **q4_0 direct (baseline)** | 72 | 144 | 4.500 | 5.258% | 0.997905 | 18.33 | 31.12 |
| **WHT + q4_0 grid, blk32** | 72 | 144 | 4.500 | **4.191%** | **0.998587** | 15.62 | 34.63 |
| WHT + /7 grid, blk32 | 72 | 144 | 4.500 | 4.687% | 0.998204 | 17.88 | 49.40 |
| WHT + q4_0 grid, per-head | 66 | 132 | 4.125 | **5.036%** | 0.997956 | 19.90 | 37.53 |
| WHT + /7 grid, per-head (Flint K4V4) | 66 | 132 | 4.125 | 5.878% | 0.997183 | 22.90 | 45.16 |
| per-head, no rotation | 66 | 132 | 4.125 | 8.291% | 0.994726 | 28.92 | 60.25 |
| WHT + /7 grid, per-head, signed DHD | 66 | 132 | 4.125 | 5.694% | 0.997343 | 23.98 | 38.68 |
| WHT, K only (V q4_0) | 66+72 | 138 | 4.313 | 5.831% | 0.997273 | 22.46 | 44.57 |
| WHT, V only (K q4_0) | 72+66 | 138 | 4.313 | 5.309% | 0.997826 | 18.17 | 32.07 |
| q3 WHT blk32 | 56 | 112 | 3.500 | 11.343% | 0.990027 | 41.12 | 79.42 |
| K4 WHT + V3 WHT, blk32 | 72+56 | 128 | 4.000 | 7.463% | 0.995332 | 25.55 | 54.08 |
| q3 WHT per-head | 50 | 100 | 3.125 | 13.905% | 0.985584 | 49.46 | 97.19 |
| q3 per-head, no rotation | 50 | 100 | 3.125 | 20.910% | 0.971602 | 65.28 | 95.76 |
| q2 WHT per-head | 34 | 68 | 2.125 | 50.478% | 0.854235 | 135.02 | 208.91 |
| q2 per-head, no rotation | 34 | 68 | 2.125 | 59.929% | 0.795115 | 134.91 | 208.38 |
| K8 WHT + V4 WHT (Flint K8V4) | 130 | 196 | 6.125 | 3.108% | 0.999057 | 13.25 | 16.26 |

Raw: `results/raw/wht-kv/wht-f16.csv`, `run-f16-16k.txt`.
The 4K q4 dump plumbing check: `wht-q4.csv` (q4_0 direct = 0.000%).

### 1.4 What the numbers say

1. **The mechanism is real at equal bytes.** Rotating with the *existing*
   q4_0 grid and keeping the 72 B/32 block is a drop-in: 5.258% -> 4.191%,
   a **20.3% relative output-error cut** for zero extra bytes and zero format
   change. cos 0.997905 -> 0.998587. This is the port to take first.
2. **Flint's per-head scale is what the rotation unlocks, but Flint's /7
   grid is the wrong grid for our KV.** Per-head scaling without rotation is
   8.291%; with rotation it is 5.878% (Flint) or 5.036% (q4_0 /8 grid).
   `amax/7` stretches the Gaussianised vector to level 7; `amax/8` with
   clipping is better after the transform. With the q4_0 grid, the per-head
   format is a **Pareto win over q4_0**: 8.3% fewer bytes *and* 4.2% lower
   mean error, at the cost of a worse tail (p99 19.9% vs 18.3%).
3. **The tail is the risk, not the mean.** For the blk32 q4_0 grid p90/p99
   improve (8.76/15.62 vs 10.47/18.33) but the single worst pair is 34.6% vs
   31.1%. For the per-head q4_0 grid even p99 is worse (19.9% vs 18.3%) while
   the mean is better. A NIAH/PPL gate is still required; the mean alone is
   not enough.
4. **3-bit is 22-31% fewer bytes for 2.2-2.6x the error.** q3 blk32 (3.5 bpw)
   is 11.34%, q3 per-head (3.125) is 13.91%, against q4_0's 5.26%. Rotation
   more than halves the error of an unrotated 3-bit per-head format
   (13.9% vs 20.9%), so the rotation is doing real work, but it does not make
   3-bit free.
5. **q2 is dead on this metric** (50-60% output error, cos 0.85). A 2-bit
   format needs a codebook/residual, not a scalar quantiser.
6. K8V4 at 6.125 bpw is 3.11% / cos 0.99906 — the quality-first option, not
   a byte reduction.
7. Signed DHD (QuaRot/Bonsai) is not better than plain H on the mean
   (4.717% vs 4.687% at equal bytes) but cuts the worst pair from 49.4% to
   34.4% in the /7 variant. If the tail is what breaks, random signs are the
   free knob; on the q4_0 grid they were not needed.

### 1.5 Bytes at 500K, against our real format

Our engine stores 20 B per 32 values (5.0 bpw, from `attn_prefill2.comp`'s
`[d:f16][qs:16][pad:2]` block), not llama.cpp's 18 B. Percentages below are
relative to that 80 B/head. The attention read is 4.6 GB/token at 500K
(handoff), so the time is `read / 255 GB/s`.

| format | B/head | vs 5.0 bpw | GB/token saved | ms/token saved | one-layer err vs q4_0 |
|---|---:|---:|---:|---:|---:|
| WHT, same 20 B block | 80 | 0% | 0.00 | 0.0 | **0.80x** |
| WHT + 18 B q4_0 block | 72 | -10.0% | 0.46 | 1.8 | 0.80x |
| WHT + per-head, 4.125 | 66 | -17.5% | 0.81 | 3.2 | 0.96x |
| WHT + q3 blk32, 3.5 | 56 | -30.0% | 1.38 | 5.4 | 2.16x |
| WHT + q3 per-head, 3.125 | 50 | -37.5% | 1.73 | 6.8 | 2.64x |
| q2 per-head, 2.125 | 34 | -57.5% | 2.65 | 10.4 | 9.60x |

At the present 320 ms token none of this matters; on the 65 ms decode budget,
3.2 ms is 4.9% and 6.8 ms is 10.5%. (Flint's 39.8 tok/s is a 25.1 ms token,
where 3.2 ms would be 12.7%.) The zero-byte rotation is the part that costs
nothing and needs no byte-accounting change.

### 1.6 Integration, in order

1. **Rotate before the existing quantiser.** Add WHT-128 on the head dim to
   the KV write (K and V), rotate Q once per (query, head), inverse-rotate the
   attention output once. Keep the 20 B block and the current quantiser.
   Cost: 7 butterfly stages per vector on write, 2 per head on read; all in
   registers/shuffles, no new memory. Expected: -20% one-layer output error,
   same bytes. Gate: 32K PPL and 3/3 NIAH at 128K, plus the same kernel must
   reproduce the f16 output with the rotation folded out (control).
2. **Then the per-head 4.125 format** (64 B + BF16 scale = 66 B): -17.5%
   bytes, -4% mean error. This changes the KV layout and the scale read; no
   new arithmetic. Gate: the same PPL/NIAH plus a tail check (p99/worst).
3. **3-bit only behind a PPL gate.** 1.4-1.7 GB/token is real, but 11-14%
   one-layer output error is 2.2-2.6x the current q4 error. Run the 32K PPL
   at 3.5 bpw first; reject if it exceeds +3% over q4_0.
4. **Do not port the /7 grid.** Use the q4_0 /8-with-clipping grid; it is
   better after rotation and is already our quantiser.

Caveat: layer 5 only, one text, 16K keys, attention-output error. The engine
block is 5.0 bpw while the dump is 4.5; the code-level effect of rotation
should transfer, the exact percentages may move by a point.

---

## 2. Prefill tiles: is the prepared kernel 128x64?

**No.** `shaders/attn_prefill2.comp` fixes the query tile at
`BQ = (WG/16) * QPT` with `WG=256` and a 16-lane cluster. The compiled
variants have `QPT` 2 or 4, so **BQ is 32 or 64**, and `BK` is 64 or 128.
The largest tile is 64 queries x 64 keys; there is no 128-query variant.

| # | SPIR-V | tile (Q x K) | WG | QPT | note |
|---|---|---:|---:|---:|---|
| 1 | `attn_prefill2_q2d1` | 32 x 64 | 256 | 2 | occupancy bet |
| 2 | `attn_prefill2_q2d1k2` | 32 x 64 | 256 | 2 | 2 keys/iter ILP |
| 3 | `attn_prefill2_q2d0` | 32 x 64 | 256 | 2 | v1 dequant control |
| 4 | **`attn_prefill2_q4d1`** | **64 x 64** | 256 | 4 | **closest to 128x64** |
| 5 | **`attn_prefill2_q4d1k2`** | **64 x 64** | 256 | 4 | closest + ILP |
| 6 | `attn_prefill2_q4d0` | 64 x 64 | 256 | 4 | v1 dequant control |
| 7 | `attn_prefill2_q2d1b128` | 32 x 128 | 256 | 2 | key tile doubled, LDS 2x |
| 8 | `attn_prefill2_q2d1ns` | 32 x 64 | 256 | 2 | no split segments |
| 9 | `attn_prefill2_q2d1vk2` | 32 x 64 | 256 | 2 | V-fold + 2 keys |

It is already the *same family* as Flint: Q live in registers
(`qreg[QPT][8]`), K/V staged in LDS and dequantised once per key per cluster,
online softmax in registers. It is not the same *shape*, and the key reuse is
4 queries per 16-lane cluster, not 16 rows per warp.

**Is a literal 128x64 one of the nine? No, it is new.** Two ways to get it:
`QPT=8` on the 16-lane cluster (BQ=128) raises the per-lane live state from
~92 to ~168 floats (`qreg 64 + acc 64 + mx/lx/tau 24 + kvv/vvv 16`), i.e.
straight into the register wall the current QPT=4 already sits on; or
`WG=512, QPT=4` keeps the per-lane state but doubles the workgroup, which is
1 workgroup/CU. Neither is a recompile of an existing variant.

**Why the 1.18x does not transfer by shape alone.** Flint's 128 rows come
from `mma.m16n8k16`: a warp owns 16 rows for free, and the K unpack is
amortised over those 16 rows. Our 16-lane SIMT cluster owns 4 rows, so the
same key is dequantised once per 4 queries. Going to 128 rows doubles the
query state per lane; it does not give the 16-rows-per-warp reuse that made
Flint's tile cheap. The mechanism in Flint is the tensor-core instruction,
which the survey itself flags as non-portable. The portable part is the
register-resident online softmax, and `attn_prefill2.comp` already has it.

**What to measure.** The 9 variants already span the actual trade: query
reuse (QPT 4 vs 2), key tile (BK 64 vs 128), and ILP (KEYS2). The CPU model
predicts QPT=2 wins on occupancy (1.67-1.83x), the opposite direction from a
bigger query tile. Do not write a 128x64 variant until q4d1 vs q2d1 says the
query-reuse term is the binding one.

Exact command (one GPU job, ~10-15 min; the card must be free):

```powershell
# confirm no llama-server / vk-bench / prefill-chain / attn-* is running first
powershell -File scripts\bench-prefill-attn2.ps1 -Run -Shapes 16k,128k,475k
```

The script refuses to start while any `.gpu-owner-*` marker exists. Several
stale markers (`d1`, `serve15/16/17`, `m5`) are never removed, so on a
genuinely free card the command is:

```powershell
powershell -File scripts\bench-prefill-attn2.ps1 -Run -Shapes 16k,128k,475k -Force
```

Add `-Sweep` for the parallelism sweep. Output: `results/raw/prefill-attn/runN-v2.txt`.
Direct binary: `rust-engine\target\release\prefill-attn2.exe --shapes 16k,128k --reps 3`.

Expected attribution: if `q4d1` beats `q2d1`, query reuse is the term and a
128-row tile has a case; if `q2d1` wins, the current kernel is occupancy-bound
and Flint's tile shape is the wrong lever on this card. Either way the answer
costs one run, not a new kernel.

---

## 3. maya 8 GB fork: learnt expert cache + routing bias (no implementation)

### 3.1 The mechanism, from `src/ik2/ik2_cache_policy.hpp` and `ik2_main.cu`

**Learnt cache.** A table `p[layer][expert]`, initialised to `picks/experts`,
updated after every layer visit as an EWMA with `alpha=0.05`:
`p *= (1-alpha)` for all experts of the layer, then `+= alpha` for each of the
visit's top-8 picks. Loop passes are observations too (the update is per
visit, not per token). No future picks are used. Admission/eviction ranks an
expert by one of three rules:

- mode 0 (default): `p * 1/d`, where `d` is the distance in visit order to
  that layer's next visit (the loop order is fixed, so `d` is known);
- mode 1: `p / period` (expected picks per token);
- mode 2: `1 / (1/d + period*(1-p)/p)`, the expected visits until the
  expert's next use.

The table is 24x128 floats; the visit-distance table is 48x24. This is a
*replacement policy*, not a router change: it decides which expert occupies
a VRAM slot. It learns from the router's picks, nothing else.

**Routing bias.** `route_score(e) = sigmoid(router_logit[e]) + bias[e]`,
where `bias[e]` is the model's static router bias plus
`IK2_X_CACHE_BIAS` (0.1 in the 8 GB config) **if expert e is resident in
VRAM**. Top-8 by that score. The gate weights are *not* biased: a picked
expert's weight is `sigmoid(its own logit) / sum of the picks' sigmoids`, so
a forced resident expert gets whatever weight its logit earned. The bias is
applied only on decode (`T==1`) and verify windows, not on prompt prefill;
prompt routing stays the model's own. `IK2_X_WIN_STEER` is a second,
independent knob that leans later rows of a verify window toward the experts
earlier rows already picked (dedup per window; off by default because on a
real coding task it made the model revise more).

Measured by maya (RTX 4060 8 GB): bias on vs off on the recorded edit request
82.64 vs 62.10 tok/s, KL 0.0011 vs 0.0003; new-program request 50.96 vs 42.53,
KL 0.0093 vs 0.0043; Hungarian prose 47.54 vs 40.28, KL 0.0297 vs 0.0076.
(The README's arrow reads the other way; the KL direction and the feature's
purpose imply "with bias -> without". Either way the cost is real: up to 0.03
KL on prose, which is above our 0.01 gate.)

### 3.2 Our numbers

- Expert bank 4 GiB: 3.35 GB static pin + 16 LRU slots/layer + 4.21 GB host
  store; upload measured 12.7 GB/s.
- Greedy 500K: 98.2-98.8% hit, 11.0-16.6 MB/token cold (under the 25 MB gate).
- Sampled 0.7/0.9 at 500K: **93.3% hit, 60.7 MB/token**, because the static
  pin was built from a 32K greedy trace and does not cover sampled routing.
- Token at 500K is currently 320 ms (attention-bound); a miss byte costs
  1/12.7 GB/s.

### 3.3 What a bias could buy, and what it cannot

The 60.7 MB/token is **not** a cache-policy failure; it is a trace mismatch.
The first fix is free: build the pin from a sampled-routing trace (temperature
0.7/0.9) instead of the 32K greedy trace. That should recover most of the
93.3 -> 98.5% gap without touching the router and with zero KL cost.

If that is not enough, the routing bias is the second lever. Bound:

| case | hit | cold MB/tok | vs now |
|---|---:|---:|---:|
| now (sampled 0.7) | 93.3% | 60.7 | - |
| greedy-like coverage | 98.5% | 16.6 | -44.1 MB, -3.47 ms |
| bias half the gap | ~95.9% | ~38 | -22 MB, -1.7 ms |
| bias a third of the gap | ~95.0% | ~46 | -15 MB, -1.2 ms |

At the current 320 ms token that is 0.4-1.1%; on a future 65 ms token it is
1.8-5.3%. The bias is therefore a **second-order decode lever**, not the
attention fix. It is worth doing only after the pin is calibrated, and only
at a beta small enough to keep KL < 0.01 at 32K (maya's 0.1 fails that on
prose; 0.03-0.05 is the likely usable range). Quality risk is asymmetric:
the bias changes *which* expert is picked, but because the weights follow the
unbiased sigmoid, a forced pick usually gets a small weight. The measured KL
on code is 0.001-0.009 at 0.1, so code is the safe target; prose is not.

What is not supported by our data: a claim that the bias raises the greedy
hit rate (it is already 98.5%), or that the learnt cache beats the static pin
at greedy (the pin is already at the flat part of the distribution). The
learnt policy's value is drift and sampled routing, which is exactly where
the 93.3% lives.

---

## Instrument notes (important for anyone reusing the old dumps)

1. **The q4_0 dequant in the existing `attn-*` tools is permuted.** llama.cpp
   stores a q4_0 block as low nibble -> element j, high nibble -> element
   j+16 (`ggml-quants.c: dequantize_row_q4_0`; the Vulkan
   `dequant_q4_0.comp` does the same). `attn-readsel`, `attn-select2`,
   `attn-kvrep` and `attn-ports` decode it as elements 2j and 2j+1. That is a
   fixed permutation of the 128 head dims, applied to K and V but not Q. The
   dense reference is permuted the same way, so *relative* output metrics
   survive, but any mass/selection statistic that depends on q.k is computed
   on a scrambled dot product. `attn-wht` uses the standard layout. Re-run
   the sparse gates before relying on their absolute mass numbers.
2. **The old 128K dump is q4_0.** It cannot measure a quantiser: q4_0
   re-quantisation is exact (0.000%). Use `results/raw/kv16-16k` (f16) for
   any rotation/quantisation comparison.
3. Reproduce the f16 dump: `scripts/sparse-dump-run.ps1` now takes
   `-Ctk f16 -Ctv f16`; run it with `-Fixture prompt-32k.txt -Ctx 34816
   -UBatch 96 -DumpMinKv 16000 -PreludeOnly`. Wait for the previous server to
   release port 8093 before starting the next run (a 400 "prompt too long"
   from a stale server on the same port is the failure mode seen once).

## Raw artifacts

- `results/raw/kv16-16k/` — f16 dump meta, load log, stderr shapes
  (`l5_*.bin` are 84 MB and git-ignored, reproducible from the command above).
- `results/raw/wht-kv/wht-f16.csv` — 18 configurations, f16 reference.
- `results/raw/wht-kv/run-f16-16k.txt` — the same run's stderr.
- `results/raw/wht-kv/wht-q4.csv` — the q4 plumbing check (0.000% baseline).
- Analyzer: `rust-engine/src/bin/attn-wht.rs`.
