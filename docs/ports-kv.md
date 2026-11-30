# Ports on the real KV: bit depth, KIVI's axis, rotation, Quest pages

Status: CPU-only analysis on the real dumps, 2026-11-29. No GPU job, no re-prefill.
Every number is measured by `rust-engine/src/bin/attn-ports.rs`; the only projections are
the 500K columns, which scale bytes by the measured 25.3 ms / 5.1 GB per token
(`docs/kv-sota.md`).

Two dumps:

| dump | K/V | keys | queries | pairs | what it can answer |
|---|---|---:|---:|---:|---|
| `results/raw/sparse-128k-final/dump` | **q4_0** (model cache) | 129,025-129,152 | 128 | 3,072 | selection, union, layout statistics |
| `results/raw/kv16-16k/dump` | **f16** (new) | 16,160 | 96 | 2,304 | real quantiser error and WHT, end to end |

The q4 dump cannot measure quantiser quality against f16: re-encoding q4 data with q4 puts
the baseline on its own grid. The f16 dump is the instrument for anything about bytes.
Error metric throughout: `||approx - dense||_2 / ||dense||_2` over the 128-dim output.

## Correction first: the old dequantiser read q4_0 nibbles wrong

llama.cpp q4_0 stores a 32-value block as `[d:f16][16 bytes]`, where byte `j` carries dim
`j` in the low nibble and dim `j+16` in the high nibble. `attn-readsel`, `attn-select2`,
`attn-kvrep` and the first version of this analyzer decoded `2j, 2j+1`. Test
(`PHASE=check`, `results/raw/ports/layout-check.txt`): re-encoding 20,063 sampled blocks of
the dump's own `k.bin` with llama.cpp's rule reproduces the stored bytes **100.0000%**
under the standard layout and **0.0000%** under the old one; the stored scale equals
`signed_max / -8` in **100.0000%** of blocks. The old dequant therefore applied a fixed
permutation to the 128 head dims of K and V, inside every 32-value block, and left Q
unpermuted.

What that does and does not invalidate:

- It is an isometry of the score problem: `q . perm(k) = perm^-1(q) . k`, and the same
  permutation hits V, so every *relative* measurement (selector vs exact selection, union
  fraction, error curve) was a valid sample of the same statistic with a different effective
  query. It was not the model's own dims.
- It is **not** harmless for the numbers themselves. Re-measured with the correct layout on
  the same 128K dump:

| quantity | old (permuted) | corrected | verdict |
|---|---:|---:|---|
| exact per-head top-10% | 3.36% @ 23.06% union | **3.41% @ 20.66%** | error stands, union 2.4 pts lower |
| exact per-head top-25% | 1.22% @ 49.36% union | **1.27% @ 44.08%** | error stands, union 5.3 pts lower |
| pq88w top-10% | 4.82% @ 23.05% union | **4.56% @ 20.84%** | **both improve** |
| pq88w top-25% | 1.80% @ 49.25% union | **1.77% @ 44.16%** | union 5.1 pts lower |

So the published pair **4.82% / 23.05% does not survive as printed**. The error survives
(4.56%, slightly better); the union was overstated: the true union of the three query
heads' top-10% sets is **20.84%**, not 23.05%. The same-heads overlap is stronger with the
real dim order. At the *same* union the corrected selector is also better. `read-sparse.md`
and `read-selector.md` carry a correction notice; any bytes/token figure derived from
49.36% should use 44.08%.

## Verdict first

1. **4 bits is the floor; bit depth is a dead end at 128K on this model.** K alone, V
   exact, 100% union: q8 0.12%, q4 1.89%, q3 **6.52%**, q2 **9.26%** (best variants). The
   whole-pipeline gate is 4.82%; a 3-bit K exceeds it before V is quantised. Published
   2-bit quality (KIVI, KVQuant) is measured at 4K-13K; **no 500K 2-bit evidence exists
   anywhere**, and this is a 128K measurement of a 500K decision.
2. **KIVI is wrong on both axes for us.** At 4 bits and equal bytes, K per-block-32 is
   **1.89%** vs per-channel **3.15%** (1.7x); and per-token V, the port's other half, is
   **2.53%** vs our per-block **2.27%**, so it loses on the dense average too — and in the
   union pipeline it is 6.40% vs 5.69%. The mechanism is measured: channel energy is nearly
   uniform (top 1% = 2.6%), while the per-(token, 32-dim block) magnitude has a 10.3% CV.
   Our two axes were already the right two axes.
3. **A Hadamard rotation is a real quality win at equal bytes, and it is the only port
   that pays.** On the f16 dump, dense attention: q4_0 direct **8.14%**, WHT + q4_0
   **5.44%** — a **33% relative cut at 144 B/key**, cos 0.99662 -> 0.99811. End to end with
   the pq88w selector at a 21.3% union: **10.06% -> 8.17%**. It does not buy a bit:
   WHT + q3 is 11.94% at 112 B.
4. **Quest page criticality is the worst port.** Page 16 with exact per-channel min/max
   (32 B/key, 4x pq88w) gives **12.55%** at an 18.85% page union, vs pq88w **4.56%** at
   20.84%. At 4 B/key (page 64, int8) it is still 14.68%. Recall of the true top-10% is
   0.21 vs pq88w's 0.60. Clean negative on both axes.
5. **The binding term is now the KV quantiser, not the selector.** With the f16 reference,
   q4 storage alone costs 8.14% while pq88w selection costs 4.56%; at a 21% union the
   total is 10.06%. Dropping the storage error to 5.44% moves the total to 8.17%. Selector
   work is capped at ~4 points; storage work is worth 2.7 points today.

## What was measured

| Item | Value |
|---|---|
| Layer | 5 (global), prelude-only build |
| Quantisers | per-block, per-channel (group 32/128), per-token, 2-D tile, symmetric/asymmetric, 2/3/4/8 bit, KVQuant-style outlier channels |
| Rotation | per-head orthonormal 128-point Hadamard (plain and signed DHD), applied to K and V, folded into Q |
| Selectors | exact top-f, pq88w (ported), Quest page min/max at page 16/32/64 (f16 and int8 metadata) |
| Projection | bytes/key x 25.3 ms / 160 B (the project's official 160 B/key = 5.1 GB/token) |

## 1. Bit depth: 4 bits is the floor

K isolated (V exact), 100% union, 3,072 pairs, q4 reference, corrected dequant:

| K layout | K B/key | err | cos |
|---|---:|---:|---:|
| blk32 q8 | 136 | 0.12% | 0.999998 |
| **blk32 q4 (ours)** | 72 | **1.89%** | 0.999623 |
| chan32 q4 (KIVI) | 72 | 3.15% | 0.998991 |
| chan32H q4 | 72 | 3.12% | 0.998997 |
| chan128 q4 | 66 | 3.00% | 0.999019 |
| tok q4 | 66 | 3.39% | 0.998797 |
| blk32 q3 | 56 | 9.00% | 0.993434 |
| blk32H q3 | 56 | 7.10% | 0.995226 |
| **chan32 q3** | 56 | **6.52%** | 0.995794 |
| chan32H q3 | 56 | 6.58% | 0.995863 |
| chan128 q3 | 50 | 6.83% | 0.995182 |
| blk32 q2 | 40 | 16.80% | 0.975767 |
| blk32H q2 | 40 | 15.47% | 0.979578 |
| chan32 q2 | 40 | 14.82% | 0.981025 |
| chan32H q2 | 40 | 14.72% | 0.981725 |
| chan128 q2 | 34 | 14.98% | 0.979367 |
| **chan32a q2 (asym)** | 48 | **9.41%** | 0.990804 |
| chan32o2a q2 (+2 outlier ch) | 51.2 | 9.26% | 0.991091 |

V isolated (K exact), 100% union, corrected dequant:

| V layout | V B/key | err |
|---|---:|---:|
| blk32 q8 | 136 | 0.14% |
| **blk32 q4 (ours)** | 72 | **2.27%** |
| tok q4 (KIVI) | 66 | 2.53% |
| chan32 q4 | 72 | 2.80% |
| tokH q4 | 66 | 2.92% |
| blk32H q4 | 72 | 3.52% |
| tok q3 | 50 | **6.91%** |
| blk32 q3 | 56 | 11.88% |
| tok q2 | 34 | 16.35% |
| blk32 q2 | 40 | 21.23% |

The closest 4-bit competitors and the deeper cuts are all measured; the dense joint
(blk32/blk32 q4 = 2.95% by quadrature from 1.89 and 2.27) is superseded by the measured
union table in §5, which includes the same pairs end to end.

Every depth cut costs 2.5-4x the error for 20-45% of the bytes. There is no point on this
curve that meets a 4.82% gate. The q4 rows also carry a double-quantisation floor (the
reference is q4); the f16 dump in section 3 shows the true q4 storage error is worse (8.1%),
which makes the depth case weaker still.

## 2. KIVI's axis: both halves lose, and the data says why

At equal bytes (72 B/key) and 4 bits, K isolated: blk32 **1.89%**, chan32 3.15%, chan128
3.00%, tok 3.39%. The ordering is stable at 8 bits (0.12 vs 0.19) and inverts at 3-2 bits
(chan32 6.52% vs blk32 9.00% at q3), where the coarse grid makes per-channel's averaging
worth more than per-block's local adaptation. Since 3-2 bits fail on absolute error, the
inversion is moot.

V isolated: blk32 **2.27%**, tok 2.53%, chan32 2.80%. The KIVI V axis loses on the dense
average as well as in the union (6.40% vs 5.69%), so there is no version of the port that
helps.

Why (`scripts/kv-axis-stats.py`, dequantised with the corrected layout):

| statistic | kv0 | kv1 | meaning |
|---|---:|---:|---|
| token RMS CV | 2.9% | 2.8% | no token-level dynamic range |
| channel energy, top 1% of dims | 2.6% | 1.7% | near-uniform (1% = uniform): **no channel outliers** |
| channel amax spread, max/median | 1.37x | 1.40x | weak |
| block RMS CV across tokens | 10.3% | 10.4% | **a real per-(token, 32-dim block) factor** |

KIVI's premise is false for this model at layer 5: there are no per-channel outliers to
isolate, and the structure that does exist is per-(token, block), which a per-block scale
captures and a per-channel scale cannot.

The V half is not a win either: per-token V is worse on the dense average (2.53% vs 2.27%)
and worse in the union (6.40% vs 5.69% at a 20.8% union with pq88w; 8.79% vs 8.17% on the
f16 end-to-end). Both halves of the port are rejected on measurement, and the reason is the
same: our per-block-32 scale already covers both the channel and the token axis at a
granularity no single-axis scale can match.

## 3. Rotation: -33% output error at the same 144 B/key

The new f16 dump (`results/raw/kv16-16k`, 16,160 keys, 96 queries, 2,304 pairs) is the
instrument. WHT = orthonormal 128-point Walsh-Hadamard on the head dim per (token, KV
head), applied to K and V before the q4_0 quantiser; Q is rotated once per (query, head)
and the output is inverse-rotated once. Since H is symmetric and self-inverse, the same
function does both.

| storage | B/key total | err | cos | p99 | worst |
|---|---:|---:|---:|---:|---:|
| **q4_0 blk32 direct (today)** | 144 | **8.14%** | 0.996622 | 21.37 | 42.99 |
| **WHT + q4_0 blk32** | 144 | **5.44%** | 0.998114 | 16.58 | 35.78 |
| WHT + q4_0 per-head (66+66) | 132 | 5.42% | 0.997704 | 21.02 | 44.51 |
| signed DHD + q4_0 blk32 | 144 | 5.32% | 0.998198 | 16.21 | 45.80 |
| WHT V only | 144 | 6.05% | 0.997519 | 19.83 | 45.11 |
| WHT K only | 144 | 7.61% | 0.997271 | 18.58 | 36.47 |
| WHT + q3 blk32 | 112 | 11.94% | 0.990754 | 40.94 | 79.53 |
| WHT + q4 K, q2 V | 106 | 16.92% | 0.982529 | 47.34 | 56.12 |

End to end with the pq88w selector (8 B/key) and the union read at each storage format:

| storage | f | union | err | 500K read ms |
|---|---:|---:|---:|---:|
| q4_0 direct | 0.10 | 21.31% | **10.06%** | 4.75 |
| WHT + q4_0 | 0.10 | 21.31% | **8.17%** | 4.75 |
| WHT + q4_0 per-head | 0.10 | 21.31% | 8.79% | 4.46 |
| q4_0 direct | 0.25 | 45.04% | 8.44% | 10.26 |
| WHT + q4_0 | 0.25 | 45.04% | **5.97%** | 10.26 |

The read-side cost is one 128x128 matvec per query head plus one per output; at 24 heads
that is 786K MAC per token, ~0.01 ms at our measured rate. Zero bytes.

**Bit-identical round-trip proofs** (`results/raw/ports/ports-f16.txt`):

- `H(H(x)) == x` on f32: max error **7.15e-7** (f32 rounding, one ulp scale).
- q4_0 encode -> dequant -> encode on 16,384 f16 K blocks: **0 differ** (the quantiser is
  idempotent on its own grid, which is what makes the rotation a drop-in for the existing
  kernel and the existing 18 B container).
- Layout check on the q4 dump: 20,063 blocks, **100.0000%** byte-identical re-encode under
  the standard nibble layout, 0.0000% under the old one.

It does not buy a bit: WHT+q3 (11.94%, 112 B) is 2.2x the q4 baseline's error for 22% fewer
bytes. The rotation is a quality win, not a byte cut.

Caveat: 16,160 keys, one layer, 96 queries. The win is large and consistent across five
variants (K only, V only, both, signed, per-head), so it is unlikely to be a fluke, but a
32K PPL or needle gate is still required before shipping — the tail worsens in the
per-head format (p99 21.0 vs 16.6 at blk32).

## 4. Quest page criticality: 3x worse than pq88w at 4x the metadata

Page metadata = per-page per-channel min/max, two values per channel. Page 16: 32 B/key at
f16, 16 B/key at int8 (conservative floor/ceil, so the bound stays valid). Selection = top-m
pages by `sum_d max(q_d min_d, q_d max_d) + max bias in page`; the union output uses exact
weights. Corrected dequant, 128K dump:

| selector | mm B/key | f | recall | mass | page union | err | worst (t,h) |
|---|---:|---:|---:|---:|---:|---:|---|
| exact | 0 | 0.10 | 1.000 | 0.904 | 20.66% | 3.41% | 29.98 (87,0) |
| exact | 0 | 0.25 | 1.000 | 0.966 | 44.08% | 1.27% | 13.10 (87,0) |
| pq88w | 8 | 0.10 | 0.600 | 0.861 | **20.84%** | **4.56%** | 32.38 (87,0) |
| pq88w | 8 | 0.25 | 0.709 | 0.948 | 44.16% | 1.77% | 14.12 (99,0) |
| quest16 f16 | 32 | 0.10 | 0.210 | 0.528 | 18.85% | **12.55%** | 82.72 (75,10) |
| quest16 f16 | 32 | 0.25 | 0.364 | 0.729 | 40.45% | 6.76% | 75.84 (93,9) |
| quest16 i8 | 16 | 0.10 | 0.210 | 0.528 | 18.85% | 12.57% | 82.84 (75,10) |
| quest32 f16 | 16 | 0.10 | 0.180 | 0.471 | 18.83% | 13.84% | 98.77 (75,5) |
| quest32 i8 | 8 | 0.10 | 0.180 | 0.471 | 18.83% | 13.84% | 98.77 (75,5) |
| quest64 f16 | 8 | 0.10 | 0.162 | 0.435 | 18.65% | 14.68% | 106.85 (63,5) |
| quest64 i8 | 4 | 0.10 | 0.162 | 0.435 | 18.66% | 14.68% | 106.85 (63,5) |

Quest reads fewer bytes at the same f (18.9% vs 20.8%) and is 2.8x worse. At the same 20.8%
union it is ~11.5% (between f=0.10 and f=0.15). Int8 metadata changes nothing (12.57 vs
12.55): the bound is limited by looseness, not storage precision. Reading pages but
computing only the top-f keys inside them is within 0.01 points, so page granularity is not
the loss either. The metadata claim ("matches pq88w at 1/16th of 8 B/key") is false by a
factor of 14 in error at 1/2 the metadata.

Mechanism, measured (`pagevar.csv`, 3,072 pairs): only **21.9%** of the score variance is
*between* pages at page 16 (15.4% at 32, 11.4% at 64, 8.9% at 128). Ranking the top 10% of
pages by the page *mean* finds 33.2% of the true top-10% keys, by the page *max* 28.1%,
against pq88w's 60.0%. A page summary can only rank what varies between pages, and at 128K
almost all of the score variance is inside the page. The page statistic is not lossy because
it is cheap; it is lossy because the information is not there.

## 4b. DuoAttention head split: no streaming heads to split off

Measured (`heads.csv`, 3,072 pairs): the mean share of attention mass outside the most recent
1,024 keys is **80.1%**, and only **1 of 24 heads** (4.2%) has less than 5% of its mass
outside that window. The split needs >=50% streaming heads to halve the read; the measured
fraction is 4.2%. **No head split is available at layer 5** — consistent with the earlier
finding that the 500K softmax is not sparse (18/24 heads have 180K-500K keys above 1e-6) and
with the 80% between-page variance above. Do not implement it.

## 5. Combine: the gate table at 23% union

Every row is the measured union-softmax output error at per-head top-10% (union 20.7-20.8%),
q4 reference, so the selector and the KV read are both included. `exact` means perfect
selection, which isolates the storage read. The q4 rows carry a double-quantisation floor
(the dump is q4 and the row re-encodes it); the true system encodes once.

| KV read | B/key | exact sel | pq88w | 500K read GB | 500K ms |
|---|---:|---:|---:|---:|---:|
| **q4 blk32 K + blk32 V (today)** | 144 | 4.93% | **5.69%** | 0.96 | 4.75 |
| q4 blk32 K + tok V | 138 | 5.56% | 6.40% | 0.92 | 4.55 |
| q4 chan32 K + tok V (KIVI) | 138 | 6.42% | 7.22% | 0.92 | 4.55 |
| q4 K + q3 tok V | 122 | 9.03% | 9.78% | 0.81 | 4.02 |
| q3 chan32 + q3 tok (KIVI q3) | 106 | 11.61% | 12.23% | 0.71 | 3.50 |
| q4 K + q2 tok V | 106 | 17.30% | 17.77% | 0.71 | 3.50 |
| q2 chan32 + q2 tok (KIVI q2) | 74 | 23.28% | 23.56% | 0.49 | 2.44 |

Against the gate (<= 4.82% at <= 23% union): **the only configuration that passes is the
current q4 KV with pq88w, at 4.56% and 20.84% union** (selection-only measurement with the
true q4 KV). Adding 4.6 points of double-quantisation floor takes the same row to 5.69%,
which is the correct way to read the table above. Every depth cut is 2-4x worse for a
15-45% byte saving: a negative trade at the current error level.

The smallest representation that holds the 4.56% quality is therefore: pq88w (8 B/key,
2.02 ms/8 visits) + **WHT-rotated q4 K/V (144 B/key, 4.75 ms at a 20.84% union)** =
**4.56% selection error, 8.17% end-to-end against f16, 6.8 ms attention**. WHT is what buys
quality here; no port buys bytes.

## 6. What this changes

- **Rotation goes in the write path.** It is free at the same 144 B/key and cuts the
  storage error by a third (8.14 -> 5.44% dense; 10.06 -> 8.17% end to end). Nothing else
  on this list is close per unit of work.
- **The dequant fix changes the union, not the error.** Use 20.84% (pq88w f=10%) and 44.08%
  (exact f=25%) instead of 23.05% / 49.36%. Selection quality is slightly better than
  published (4.56% vs 4.82%).
- **Do not swap the V axis.** Per-token V is 2.53% vs per-block 2.27% dense and 6.40% vs
  5.69% in the union. The 6 B/key it saves are not free.
- **Do not build a 3-bit K path.** 6.52% for K alone, 12.23% at the 20.8% union, against
  1.89% and 5.69% at 4 bits.
- **Do not build Quest page metadata.** 12.55% at 32 B/key, and 14.68% at 4 B/key.
- **No DuoAttention head split.** 1/24 heads is streaming (4.2%), mean mass outside 1K is
  80.1%; the read cannot be halved by a head gate.

## 7. Next gates that need the card (specified, not run)

**3-bit PPL gate (32K, not output error).** Output error is the wrong arbiter for a 3-bit
decision: the selector's 4.56% and the storage's 5.44% both have unknown PPL effects, while
the literature's 3-bit anchors are PPL. Exact run:

1. Tree `build/llama-b12810` (stock) and `build/llama-b12810-xkv` (500K) on the same 32K
   slice used by `results/raw/xkv-ppl-4k-32k-none`; same corpus, `-c 32768`, batch 1,
   prelude-only, greedy.
2. Four configs: `-ctk q4_0 -ctv q4_0` (control), `-ctk q8_0 -ctv q4_0` (isolates K),
   `-ctk q3_K -ctv q3_K`, `-ctk q4_0 -ctv q3_K`.
3. Report PPL and the delta vs control, with the token count. Gate: **<= +0.5% PPL** to
   consider a 3-bit kernel; `q3_K` is a *stronger* 3-bit scheme than our uniform q3, so a
   failure there closes the direction.
4. Cost: 4 forward passes at 32K on the 6700, ~5 min each. No kernel work, because
   llama.cpp's q3_K path already exists.
5. Prediction from this measurement: it fails. q3 K alone is 3.4x the q4 K error (6.52 vs
   1.89) and the union pipeline at q3 is 2.1x the q4 pipeline (12.23 vs 5.69); KVQuant needed per-channel
   pre-RoPE K plus 1% exact outliers plus a calibration set to get +0.07 PPL at 3 bits, and
   we have none of those three.

**Expert pin calibration (free, blocked on one trace).** The 93.3% -> ~98.5% hit and
60.7 -> 16.6 MB/token are the projection in `docs/ports-flint.md`; the trace that would
prove it does not exist yet. What is needed:

1. One 32K prefill on the card with **sampled** routing (temperature 0.7/0.9), dumping
   `(layer, token, expert_id, gate_weight)` for the top-k of every MoE layer — the same
   record shape as `results/raw/expert-prefetch` (which is 316 tokens, greedy).
2. Offline: rank experts per layer by *expected* selection frequency under the sampled
   distribution, fill the 3.5 GiB pin in that order, replay the trace, report hit and
   cold MB/token.
3. Gate: cold <= 25 MB/token on the sampled trace. Expected 16.6 MB/token (-3.47 ms at
   12.7 GB/s) if the doc's projection holds; 0 KL cost because the router is untouched.

**Routing bias: do not build it.** maya's 0.1 bias costs 0.030 KL on prose against our 0.01
gate (`docs/ports-flint.md` §3.3), and it only recovers 1.2-2.0 ms after the pin is fixed.
It fails the gate before implementation.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-ports
$env:OUTNAME="ports"
$env:PHASE="check";   .\target\release\attn-ports.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\ports
$env:PHASE="f16";     .\target\release\attn-ports.exe ..\results\raw\kv16-16k\dump ..\results\raw\ports
$env:PHASE="quest"; $env:PAGES="16,32,64"; $env:FRACS="0.10,0.25"
.\target\release\attn-ports.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\ports
$env:PHASE="combine"; $env:PAGES="16"; $env:FRACS="0.10"
.\target\release\attn-ports.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\ports
$env:PHASE="kv"; $env:KVSUB="k"
.\target\release\attn-ports.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\ports
python ..\scripts\kv-axis-stats.py
```

CPU only, 6 threads. `f16` ~2 min, `quest` ~14 min, `combine` ~8 min, `kv` (K only)
~5 min. Note: `ports-sel.csv` was produced before the `/3` head-average fix, so its
`recall` and `mass` columns are 3x too large; `ports-sel-fixed.csv` is the corrected view
(`scripts/fix-sel-cols.py`) and is what this doc quotes. `err` and `union` are unaffected.

## Raw artifacts

- `results/raw/ports/layout-check.txt` - the nibble-order proof.
- `results/raw/ports/ports-f16.csv`, `ports-f16.txt` - WHT / bit-depth on f16, round-trip proofs.
- `results/raw/ports/ports-union-*.csv` - end-to-end (selector + storage) on f16.
- `results/raw/ports/ports-k.csv`, `ports-v.csv` - K/V quantiser sweep, corrected dequant
  (`-prelayout` files are the same sweep measured before the fix, kept for the record).
- `results/raw/ports/ports-j-prelayout.csv` - dense joint before the fix; superseded by the
  union table in §5.
- `results/raw/ports/ports-sel.csv` - selectors at exact q4 KV (corrected dequant).
  `ports-sel-fixed.csv` is the derived view with `recall`/`mass` divided by 3 (three-head
  sum bug); `err` and `union` are unchanged.
- `results/raw/ports/ports-comb-*.csv` - selector x KV read at 23% union.
- `results/raw/ports/heads.csv` - per-head mass outside 512/1024/2048/4096 keys.
- `results/raw/ports/pagevar.csv` - between-page score variance and page-mean/max recall.
- `results/raw/ports/*.log` - full logs.
- Analyzer: `rust-engine/src/bin/attn-ports.rs`. Tables: `scripts/ports-tables.py`.
  KV structure: `scripts/kv-axis-stats.py`.
- Prior: `docs/read-sparse.md`, `docs/read-selector.md`, `docs/kv-sota.md`, `docs/ports-flint.md`.

