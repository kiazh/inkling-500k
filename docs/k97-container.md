# K9 container: K 48 B base + 9 B RaBitQ sketch + V 40 B = 97.26 B/key

**Labels.** `[M]` measured on the dump (CPU probe); `[P]` projected from measured
bytes; `[A]` assumed / design choice, not yet measured in the engine.
**Split.** Every error number is fit on the 48 even query tokens and tested on the 48
held-out odd tokens (1152 rows). Byte numbers are per key per KV head per layer.

Status: the CPU pack/unpack verifier passes the gate (`scripts/k9_pack.py`,
`results/raw/k97/pack.log`): **mean 5.501, p99 20.36, worst 27.34 `[M]`**, bytes
**97.257 B = 97.26 `[M]`**, round-trip bit-exact (`max|Δ| 0.0`). The engine side is a
design + diff only: it has **not** been built or run (the GPU is on the 500K prefill).

## 0. The cell and the gate

| arm | K B | V B | total | odd mean / p90 / p99 / worst |
|---|---|---|---|---|
| K9 (packed) + V 33233222 | 57.194 | 40.063 | **97.257** | **5.501 / 12.46 / 20.36 / 27.34** `[M]` |
| K9 (in-memory, same code) | 57.194 | 40.063 | 97.257 | 5.501 / 12.46 / 20.36 / 27.34 `[M]` |
| K9 only, V exact | 57.194 | - | 57.194 | 3.484 / 6.97 / 17.00 / 27.40 `[M]` |
| K q4 + V q4 (control) | 72.000 | 72.000 | 144.000 | 8.118 / 13.19 / 20.02 / 40.49 `[M]` |

Gate (stated before the numbers): mean <= 5.6, p99 <= 20.4, worst <= 27.4, bytes 97.26.
All four pass: 5.501 / 20.36 / 27.34 / 97.257 `[M]`.

The container-native arm stores the base levels, `U32` and `S` as f16, so it measures
5.501 where the float32 probe arm measured 5.509 `[M]`; the 0.008 is the f16 rounding,
not a code change. The verifier's round-trip between the packed bytes and the
container-native arm is exact (`max|Δ| 0.0`) `[M]`.

The K part is exactly the arm of `docs/kwriter.md` 11.4: a 48 B variable-rate base
(384 bits/head: 407/399/376/387/417/339/392/355 `[M]`) plus a 9 B RaBitQ sketch on the
top-32 even-fit query directions (32 x 2 bit = 8 B, u8 residual norm = 1 B). The V part is
the `33233222` 40.063 B arm. `docs/v40-container.md` does **not** exist at the time of
writing; the V byte layout below is the vwriter recipe (WHT per-channel Lloyd levels +
w1-weighted output-anchored decoder) and should be replaced by the V40 agent's
container when it lands.

## 1. Dense memory layout

Per (global) layer, per KV head. **All per-key streams are contiguous across keys**, so a
key's record is a fixed byte range and the shader address is `base + key * stride`.

### 1.1 K base: 384 B/key (48.000 B/head) `[M]`

One little-endian bit stream per key, 3072 bits. The 8 heads are written in order; head
`h` occupies bits `head_off[h] .. head_off[h+1]`, with `head_off =
[0,407,806,1182,1569,1986,2325,2717,3072]` `[M]`. Inside a head, channel `d` occupies
`b_d` bits at `chan_off[h,d] = head_off[h] + sum_{d'<d} b_d'`; bit `k` of the code is bit
`chan_off+k` (LSB first). Widths `b_d` are per channel, 0-5 `[M]`; `b_d = 0` means the
channel is the stored mean (no bits).

The geometry is constant per layer, so it lives in a **512 B `k_geom` buffer per head**
(128 x u32: `off | (b << 16)`, `off` relative to the head base). The shader reads one
u32 per channel; no per-key geometry.

Storage: `k_codes[layer][key][384]`, 16-byte aligned by construction (384 = 24 x 16).
For 500K keys: 192 MB/layer; 8 global layers = 1.54 GB. `[P]`

### 1.2 K levels: per-channel f16 Lloyd levels `[M]`

For channel `d`, `2^{b_d}` f16 levels, flat in channel order; the offset is
`lv_off[d] = sum_{d'<d} 2^{b_d'}`. Total per head 1568 levels = 3.1 KiB `[M]`; per layer
24.5 KiB `[M]`. Amortised: **0.194 B/key/head at 16.2K keys, 0.006 at 500K `[M]`**.
The levels are fitted at conversion time from the calibration dump and frozen.

### 1.3 K sketch: 9.000 B/head `[M]`

- **signs**: `k_signs[layer][key][head][8]` — 32 codes x 2 bit, 8 B/head, 64 B/key.
  Code `d` is bits `2*(d%4)` of byte `d/4`.
- **norm**: `k_norms[layer][key][head]` — u8, `1 B/head`, 8 B/key; dequant
  `n = u8 * nscale[head]`, one f32 scale per head per layer.
- The 3.1 KiB level table is 1.2; the sign/norm streams are contiguous per key, so the
  key stride is 64+8 = 72 B for all heads.

### 1.4 Sketch sidecar (per layer, not per key) `[A]`

`k_u32[head]` 128x32 f16 = 8 KiB; `k_s[head]` 32x32 f16 = 2 KiB; `k_sq[head]` 32x4 f16 =
256 B; `nscale[head]` f32. Total **10.25 KiB/head = 82 KiB/layer** `[M]`. These are read
once per query (the qproj precompute), not per key. Amortised at 500K: 0.021 B/key/head;
at the dump's 16.2K: 0.650 B/key/head `[M]`.

### 1.5 V: 40.063 B/head `[M]`

The `33233222` arm: per-head 3/3/2/3/3/2/2/2 bits, 48/48/32/48/48/32/32/32 B codes
(40.000 B average), WHT per-channel levels, 128x128 output-anchored decoder per head
(folded into `W_o`), 8 B/chan table = 0.063 B/key/head at 16.2K (0.002 at 500K) `[M]`.
Codes: `v_codes[layer][key][head][40]`, 320 B/key, 8-byte aligned.

### 1.6 Per-key record and alignment `[A]`

```
K9 record (776 B/key, 8-byte aligned):
  +0     384 B   K codes (8 heads, 3072-bit stream)
  +384    64 B   K signs (8 heads x 8 B)
  +448     8 B   K norms (8 heads x 1 B)
  +456   320 B   V codes (8 heads x 40 B)
  = 776 B = 97.0 B/head payload; +1.55 B K levels +0.50 B V table = 97.26 B/head [M]
```
All offsets are multiples of 8, and 384/64/8/320 are multiples of 8, so every stream is
8-byte aligned; no per-head padding is needed. The 48 B base is *exactly* 48.000 B/head
because the 8 heads share one bit stream (per-head byte alignment would cost 3 B/key
`[M]`).

## 2. Append path (prefill and serve)

The K9 append is the same event as `p_append_k` today
(`prefill-chain.rs:1941` pipe, `:1942` bind, `:2290`/`:2315` dispatch), with a new
shader `k9_append.comp`:

1. Input is the **R-rotated** K vector `acts.dkc` (the existing write path already
   rotates; the K9 map is fitted in the model basis and folded `P' = P R`, so the stored
   code is `P R (R K) = P K` `[A]`).
2. Per (token, head, channel): nearest of the stored `2^{b_d}` f16 levels; write `b_d`
   bits at `chan_off[h,d]`. One invocation per (token, head); 128 channels per head.
3. The residual sketch: after the codes are chosen, compute `Kb` (the level lookups),
   `r = K - Kb`, `z = U32'^T r`, `n = ||z||`, `u8 = round(255 n / nscale)`,
   `y = S z / n`, 4-level per-dim nearest, 32 x 2-bit signs. One invocation per
   (token, head), 32 lanes.
4. Ring: the key index wraps `mod max_keys` exactly as today; the three streams
   (codes/signs/norms) use the same key index, so a ring wrap writes the whole 456 B
   K record.

Cost: one pass over 128 f32 + 32 f32 per (token, head), ~2x the existing q4 append
(the q4 append is already one pass over 128 f32). Prefill is compute-bound elsewhere;
serve appends 1 token/token, negligible. `[P]`

Calibration: `k_geom`, `k_levels`, `k_u32`, `k_s`, `k_sq`, `nscale` are produced once by
`k9-convert` from the same even-token calibration (`docs/kwriter.md` 11.4) and stored in
the checkpoint header (a `k9` section, 84 KiB/layer). The append only quantizes.

## 3. Read path

Today the fast attention partial `attn_fast.comp` reads the K row as 4 q4_0 blocks of
20 B (`base = ((kv*max_keys + s)*4 + c0/32)*5`, `attn_fast.comp:81`) and the q4 nibbles
(`knib`, `:45-48`), dots 4 dims per lane (`:84-87`), softmaxes, and accumulates V
(`:114-117`). The K9 shader is a copy with three changes:

1. **Bindings** (was 6: q, k, v, r, rb, part `[A]`):
   `0 q, 1 k_codes, 2 k_levels, 3 k_geom, 4 k_signs, 5 k_norms, 6 k_sq, 7 v, 8 r,
   9 rb, 10 qproj, 11 part` (12 bindings; within the 16-binding limit).
2. **K decode per lane** (4 dims): for each of the lane's 4 channels `c`,
   `g = k_geom[h*128 + c]; off = g & 0xFFFF; b = g >> 16;`
   read `b` bits from `k_codes[key*384 + (off>>3) ..]` (a 64-bit load covers b<=5),
   `code = ...; kd = k_levels[h*1568 + lv_off[c] + code];`
   then the same 4-MAC dot. `b = 0` returns `k_levels[...]` (the mean).
3. **Sketch correction**: lane `l` owns sketch dim `l` (32 lanes):
   `s2 = (k_signs[key*64 + h*8 + l/4] >> (2*(l%4))) & 3;`
   `y2 = k_sq[h*128 + l*4 + s2];`
   `dot += qproj[head*32 + l] * (float(k_norms[key*8 + h]) * nscale[h] * y2);`
   The qproj is `S U32'^T (R q)`, precomputed once per query head by a 32-thread
   `k9_qproj.comp` (32x128 + 32x32 MACs per query head, amortised over 500K keys).
   This is the **+32 MACs/score** `[M]`; it rides the existing cluster reduction, so no
   extra reduction is added.

Dispatch: `serve-500k.rs:3036-3052` (`attn_mode == 1`) currently dispatches `p_fast[li]`
with `FastPush`. The K9 arm adds `attn_mode == 5` (or `INKLING_K9=1` selecting the K9
pipe) with a `FastPushK9` that carries the same fields plus `k9: u32` and the per-head
level offsets base. The combine pass (`attn_fast_combine`) is unchanged: the partials are
still `(m, l, a[128])`.

The q4 slow/2-pass paths (`attn_prefill*.comp`, `record_attn`) are **not** converted in
this patch; a K9 checkpoint loads as dense-only and must use the fast path
(`attn_mode == 1`) for the 8 global visits. The SWA visits stay q4 (their window is
small and already cheap) `[A]`.

## 4. Bytes and the token effect

Baseline as measured in the engine: 5.12 GB `[M]` = 8 global layers x 500K keys x 8 KV
heads x 160 B/head (K 80 + V 80, including the q4 block pad). The probe's 144 B/key
convention counts only the 72+72 B payload. Both projections:

| basis | new KV | save | @153 GB/s | @250 GB/s |
|---|---|---|---|---|
| 144 B/key (probe convention, the brief's 5.12) | **3.458 GB** `[P]` | **1.662 GB** | **10.9 ms** | **6.6 ms** |
| 160 B/head (engine row incl. 8 B pad) | 3.112 GB `[P]` | 2.008 GB | 13.1 ms | 8.0 ms |

The task's 5.12 -> 3.45 GB is the 144 B convention `[P]`. The engine row is 160 B, so the
*device* saving is larger (2.01 GB) if the packed 776 B/key record is used without
padding; if the K record is padded back to 64 B/head the saving drops to 1.53 GB `[A]`.

Token effect at the measured 153 GB/s and the measured 56-57 ms / 17.0 tok/s token:
5.12 GB -> 3.458 GB is 10.9 ms off the KV read, i.e. **~21.7 tok/s** on the same token
`[P]`; at 250 GB/s it is 6.6 ms (144 convention) or 8.0 ms (160 row) `[P]`. The added 32 MACs/score (~25% of the
128-dim dot) are ALU, hidden behind the 39% byte reduction at the measured 47.7%
bandwidth efficiency `[P]`.

## 5. Engine patch and A/B

The patch is `results/raw/k97/k9-engine.diff` (design diff, **not compiled and not
applied**; the GPU is on the 500K prefill). It adds three shaders
(`attn_fast_k9.comp`, `k9_append.comp`, `k9_qproj.comp`), the host-side
`rust-engine/src/k9.rs` (buffers, checkpoint load, qproj dispatch, append push), the K9
buffers/append pipe in `prefill-chain.rs`, and the `INKLING_K9` pipe/bind/dispatch in
`serve-500k.rs`. No existing shader or engine source in this tree is modified.

A/B (both arms on the same checkpoint tag and question set; the K9 arm needs a
`k9-convert` pass first, `[A]`):

```
# A: baseline q4 KV (160 B/head, 5.12 GB)
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0 --seed 1 `
  --jsonl ..\results\raw\k97\ab-a.jsonl

# B: K9 KV (97.26 B/head, 3.46 GB).
# Pre-step (new tool, not in the tree): k9-convert --ckpt srv30 --out srv30-k9
# (= the scripts/k9_pack.py pack path applied to every key of the checkpoint).
$env:INKLING_K9 = "1"
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30-k9 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0 --seed 1 `
  --jsonl ..\results\raw\k97\ab-b.jsonl

# judge (same 20Q / retrieval harness as docs/serve-500k.md)
python scripts\quality_eval.py --tag k97-ab --stage retrieval
```

The A/B is only meaningful if the K9 arm's 16K `--check-only` matches the q4 control
(`docs/serve-500k.md`), which is the engine-side equivalent of the CPU gate here.

## 6. Risks / not covered

- The probe's K is the model-basis dump; the engine's K is R-rotated. The fold `P' = P R`
  is exact for orthogonal R, but it is **not** engine-tested `[A]`.
- The per-channel variable-width decode is a new inner loop: 4 bit-extractions + 4 level
  lookups per lane per key vs 4 nibble lookups. The level table is 3.1 KiB/head, so it
  stays in L1; the added instruction count is the main risk `[A]`.
- The sketch level table `k_sq` and `nscale` are read per score; keep them in a small
  constant buffer or smem `[A]`.
- The V 40 B half is the vwriter recipe, not the V40 container; `docs/v40-container.md`
  is absent. The V byte layout may change when that lands.
- Only layer 5 / 96 queries / 16160 keys were measured; the 8-global-layer engine path
  and the 500K checkpoint were not `[A]`.

## 7. Reproduction

```
python scripts/k9_pack.py --dump results/raw/kv16-16k/dump --out results/raw/k97
```

`results/raw/k97/pack.log`, `pack_report.csv`, `k9_bytes.json` (bit matrix, per-head
widths), `k9_eff.npz` (the unpacked K_eff). Verifier: bit-exact round-trip
(`max|Δ| 0.0`), gate all PASS `[M]`.
