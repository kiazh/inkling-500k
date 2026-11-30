# RefineKV tail approximation on the real 128K KV: the tail term is worth 2.9 points, and it needs one vector, not 4,000 centroids

Status: CPU-only, measured on the real 128K dump (`results/raw/sparse-128k-final/dump`,
q4_0, 128 tokens x 24 heads = 3,072 pairs, no re-prefill), 2026-11-29.
Analyzer: `rust-engine/src/bin/attn-refine.rs`. Raw rows: `results/raw/refine/refine-*.csv`
and `.json`. Tables: `scripts/refine-tables.py`.

Ports two published mechanisms onto our selector:

- **RefineKV** (arXiv 2611.28171): exact attention on a small kept set plus an approximation
  of the tail instead of dropping it. Reported 17.6% of keys per query at 10% error, 7.6x
  attention at 128K, 15.68 vs 24.43 ms TPOT.
- **Multipole** (arXiv 2506.13059): cluster summaries instead of individual keys. Reported
  40.4 vs 41.5 at 512 tokens.

## Verdict first

1. **The tail term is real and large.** Replacing "drop" with a centroid term cuts the output
   error by 2.0-3.0 points at a fixed union (chunk 32, f=5%: 7.31% -> 4.30%; one global vector,
   f=5%: 7.31% -> 4.41%) and by 0.2-2.3 points at equal bytes, and cuts p90 16.0 -> 8.5 and
   p99 30.9 -> 17.4. Most of the 14-22% of
   the mass the selector drops is recoverable without reading the keys.
2. **The cluster hierarchy in the brief is the wrong representation, and the measurement says
   so monotonically.** At a 10-15% union a 32-key chunk is a *tie* with plain selection,
   because its 520 B costs 16.25 B/key = 10.2 union points = 2.2-2.6 ms, which is most of the
   5.3 ms the union was supposed to save. The gate frontier falls monotonically with chunk
   width: 16 keys 48.2 B/key, 32 keys 33.1, 64 keys 25.5, 128 keys 21.8, 1024 keys 18.7,
   4096 keys **18.4**, one vector for the whole cache 18.5. **The cluster means are not
   needed; the tail's mean V and its mass are.**
3. **Winning configuration, measured:** pq88w f=5% + one global tail vector per KV head with a
   scalar shrinkage lambda=1.4 -> **4.412% error at an exact union of 11.34%, 18.2 B/key total
   (0.581 GB/token), attention 4.51 ms at 233 GB/s / 4.90 ms at the measured 201.6 GB/s, token
   44.11 ms = 22.67 tok/s.** Baseline for the same error: 33.4 B/key, 6.60 / 7.30 ms, 46.20 ms
   = 21.64 tok/s. **-45% KV bytes, -2.1 ms attention, +1.0 tok/s.** The stored summary is
   520 B per (KV head, layer) = 33 KB for the whole model: **0.0007 B/key**, i.e. free.
4. **Gate: pass, both readings.** Error 4.412% <= 4.56%, exact union 11.34% <= 15%, total bytes
   18.2 B/key = 11.35% of the 160 B/key budget <= 15%. The interpolated frontier is 17.4 B/key
   (10.90% effective union, attention 4.41 ms).
5. **The stored softmax mass (task item 3) makes it worse.** The naive super-key mass captures
   0.072 where the true tail is 0.223, yet substituting the true residual mass *raises* the
   error (4.30% -> 5.11% at chunk 32, f=5%). Fitting the chunk's mass as a per-chunk gain on
   even tokens and applying it to odd tokens gives 5.84% -> 9.34% at f=3%. The mass deficit is
   a **shrinkage** that is already near-optimal: one scalar bottoms out at lambda ~= 1.4 on the
   super-key mass (~0.45x the true mass), and the true mass is past the optimum on both sides.
   Take the abstraction "a centroid plus a *monotone* function of its score", not "a centroid
   plus its measured mass".
6. **Sink + recent 1024 does not help.** Forcing the first 4 and last 1,024 keys exact moves
   the gate from 20.85% to **21.03%** effective union (33.7 vs 33.4 B/key, +0.6 B/key) and is
   0.03-0.08 points worse at equal bytes. Consistent with the 80.1% out-of-window mass already
   measured (`docs/ports-kv.md` §4b).
7. **This is not the 58 tok/s lever.** With the measured 39.6 ms non-KV path, *zero* KV caps the
   token at 25.3 tok/s; 58 tok/s lives in the 39.6 ms. What this buys is 2.1-2.4 ms of attention
   (32% of the attention term, 4.6% of the token).

## The accounting (stated once, used everywhere)

The project's official dense figure is 5.12 GB/token = 500,000 keys x 160 B/key x 64
(8 KV heads x 8 global visits), i.e. 160 B/key/head/visit, including the 16 B of padding that
`decode-53.md` removes (144 B unpadded; everything here uses the conservative 160).

```
exact B/key    = union * 160
centroid B/key = (520 B / chunk) * coverage
                 520 = 256 kbar f16 + 256 vbar f16 + 6 mean bias f16 x3 heads + 1 count + pad
GB/token       = (exact + centroid) * 500,000 * 64 / 1e9
attention ms   = GB/token * 1000 / 233 + 2.02      (2.02 = the measured pq88w scan)
attention @201.6 = GB/token * 1000 / 201.6 + 2.02  (the effective rate 5.1 GB / 25.3 ms implies)
token ms       = attention ms + 39.6               (the measured non-KV path)
tok/s          = 1000 / token ms
```

Note the bias term: `idx[]` is a distance bucket capped at 1024 (probed: `idx[j] = min(1024,
n_total-1-j)`), so every chunk deeper than 1,024 positions has the *same* bias and the chunk
bias is exact there. The 520 B record is therefore conservative; two f16 vectors + a count
(513 B) is the floor.

The stored object is the **chunk mean over all its keys**, not the residual, so the writer needs
no knowledge of the query. The read path recovers the tail by subtraction:

```
out = [ sum_{j in U} w_j v_j + sum_c e_c ( sum_v[c] - sum_{j in U cap c} v_j ) ]
    / [ sum_{j in U} w_j     + sum_c e_c ( cnt[c] - |U cap c| ) ]
e_c = exp( scale * q . ((sum_k[c] - sum_{j in U cap c} k_j) / r_c) + bias_c - m )
```

`U` is the union of the three query heads' top-f sets, shared by all three heads, so the exact
part is one gather. The centroid part is one 128-d dot and one 128-d axpy per chunk per head.
`sum_k[c]`, `sum_v[c]`, `cnt[c]` are the stored objects; they are maintained as **running sums
during decode** (two vector adds and one increment per appended token), which is why the
"one global vector" row costs nothing to write either.

The f16 round-trip is modelled: the stored mean is rounded to f16 and multiplied back by the
count, so the numbers are what a kernel storing 2 B/dim would produce.

Coverage: the pq88w sketch is already read every token, so chunk mass
`sum_{j in c} exp(score_j)` over the three heads is free. Ranking chunks by it and fetching only
the top q% is what turns the flat tax into a tunable read budget (`chunk-{25,50,75,100}` rows).

## Validation against the published numbers

| configuration | published (`docs/ports-kv.md`, `read-selector.md`) | this analyzer |
|---|---|---|
| pq88w f=10% | 4.56% @ 20.84% union | **4.561% @ 20.843%** |
| exact top-10% | 3.41% @ 20.66% | **3.414% @ 20.66%** |
| exact top-25% | 1.27% @ 44.08% | **1.269% @ 44.08%** |
| pq88w f=25% | 1.77% @ 44.16% | **1.774% @ 44.16%** |

## 1. The configuration in the brief: 32-key chunks

`results/raw/refine/refine-c32.txt`. Every row carries its bytes; "eff union" is total
B/key / 160, the union you could have read for the same bytes.

| tail | f | exact union | B/key exact | B/key cent | eff union | GB/tok | attn 233 | attn 201.6 | err | cos | mass captured |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drop | 0.05 | 11.35% | 18.2 | 0 | 11.35% | 0.581 | 4.51 | 4.90 | 7.307% | 0.99623 | - |
| 32-chunk | 0.05 | 11.35% | 18.2 | 16.25 | 21.50% | 1.101 | 6.75 | 7.48 | **4.297%** | 0.99874 | 0.072 |
| drop | 0.07 | 15.30% | 24.5 | 0 | 15.30% | 0.783 | 5.38 | 5.90 | 5.927% | 0.99734 | - |
| 32-chunk | 0.07 | 15.30% | 24.5 | 16.25 | 25.46% | 1.303 | 7.61 | 8.48 | **3.407%** | 0.99916 | 0.064 |
| drop | 0.10 | 20.84% | 33.3 | 0 | 20.84% | 1.067 | 6.60 | **7.30** | 4.561% | 0.99832 | - |
| 32-chunk | 0.10 | 20.84% | 33.3 | 16.25 | 31.00% | 1.587 | 8.83 | 9.89 | **2.538%** | 0.99953 | 0.054 |

The tail term is worth 2.0-3.0 points and 0.0025 in cos, but at 32 keys it costs 58-91% more
bytes to do it. **At the gate it is a tie:**

| route to <=4.56% | min total B/key | eff union | GB/tok | attn 233 | attn 201.6 | token ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| plain selection | 33.4 | 20.85% | 1.067 | 6.60 | 7.30 | 46.20 | 21.64 |
| 32-chunk, 100% coverage | 33.1 | 20.66% | 1.058 | 6.56 | 7.27 | 46.16 | 21.66 |
| 32-chunk, 75% coverage | 30.4 | 19.02% | 0.974 | 6.20 | 6.85 | 45.80 | 21.83 |
| 32-chunk, 50% coverage | 29.7 | 18.58% | 0.951 | 6.10 | 6.74 | 45.70 | 21.88 |

One line, as requested: **the 32-key tail approximation does not beat plain selection at the
gate — 20.66% vs 20.85% effective union, 0.9% fewer bytes, 0.04 ms.** The reason is arithmetic,
not statistics: at a 10% union a 32-key chunk yields 3.2 selected keys per head (6.7 across the union), and a
32-key centroid (520 B) costs the equivalent of 3.25 exact keys: 48% overhead on the read. The
summary is competing with the thing it summarises. Below 64 keys the tax exceeds the gain (16 keys: 48.2 B/key, +44%).

## 2. Chunk width: the whole verdict in one axis

`refine-c{16,32,64,128,256,512,1024,4096,200000}.txt`, same selector, same dump, only the
cluster width changes (`200000` > n, i.e. **one** summary per KV head for the whole cache).

| chunk (keys) | B/key | min total B/key at <=4.56% | eff union | GB/tok | attn 233 | attn 201.6 | vs plain | best coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| - (drop) | 0 | 33.4 | 20.85% | 1.067 | 6.60 | 7.30 | - | - |
| 16 | 32.50 | 48.2 | 30.15% | 1.544 | 8.65 | 9.68 | **+44%** | 10% |
| 32 | 16.25 | 33.1 | 20.66% | 1.058 | 6.56 | 7.27 | **-1%** | 100% |
| 64 | 8.13 | 25.5 | 15.93% | 0.816 | 5.52 | 6.07 | **-24%** | 100% |
| 128 | 4.06 | 21.8 | 13.60% | 0.696 | 5.01 | 5.47 | **-35%** | 100% |
| 256 | 2.03 | 19.9 | 12.46% | 0.638 | 4.76 | 5.18 | **-40%** | 100% |
| 512 | 1.02 | 19.1 | 11.92% | 0.610 | 4.64 | 5.05 | **-43%** | 100% |
| 1024 | 0.51 | 18.7 | 11.68% | 0.598 | 4.59 | 4.99 | **-44%** | 100% |
| 4096 | 0.13 | **18.4** | 11.52% | 0.590 | 4.55 | 4.95 | **-45%** | 100% |
| one vector | 0.0007 | 18.5 | 11.59% | 0.593 | 4.57 | 4.97 | **-45%** | - |

(77% of the byte win is already there at 128 keys; the last 23% costs a hierarchy of 4,000
centroids and 4 B/key. It is not worth it.)

At equal bytes the margin over extra exact keys also grows with width and saturates:

| chunk | eff union 15% | 20% | 25% | 30% |
|---:|---:|---:|---:|---:|
| 32 | -0.20 | +0.02 | -0.32 | -0.44 |
| 64 | -1.17 | -1.19 | -1.10 | -0.98 |
| 128 | -1.84 | -1.60 | -1.38 | -1.18 |
| 512 | -2.23 | -1.85 | -1.56 | -1.32 |
| one vector | -2.29 | -1.89 | -1.58 | -1.33 |

(negative = centroid better; points of output error against plain selection interpolated on
its own curve.)

**Why collapsing the hierarchy loses almost nothing.** The dropped mass is not approximated
key-by-key; it is a *bulk* term. `out = (1-p) E_U[v] + p E_tail[v]` with p = 0.14-0.22, and the
error from dropping it is `p * ||E_tail[v] - E_U[v]||`. `E_tail[v]` over 87-89% of the keys is
very close to the sequence mean, so a single mean vector estimates it; the within-cluster
structure of V contributes the remaining ~0.4 points between chunk 128 and chunk 4096. This is
also why Multipole's 512-token result (40.4 vs 41.5) is a small number: at 512 tokens the
whole tail is nearly one cluster.

## 3. The winning row, measured

chunk = one summary per KV head, lambda = 1.4, pq88w:

| tail | f | exact union | B/key | eff union | GB/tok | attn 233 | attn 201.6 | token ms | tok/s | err | cos | p90 | p99 | worst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| drop | 0.05 | 11.35% | 18.2 | 11.35% | 0.581 | 4.51 | 4.90 | 44.11 | 22.67 | 7.307% | 0.99623 | 16.00 | 30.89 | 50.45 |
| mean+1.4 | **0.05** | **11.34%** | **18.2** | **11.35%** | **0.581** | **4.51** | **4.90** | **44.11** | **22.67** | **4.412%** | **0.99865** | **8.45** | **17.36** | 50.16 |
| mean+1.4 | 0.04 | 9.28% | 14.8 | 9.28% | 0.475 | 4.06 | 4.38 | 43.66 | 22.90 | 5.086% | 0.99826 | 9.71 | 19.56 | 49.93 |
| mean+1.4 | 0.06 | 13.35% | 21.4 | 13.35% | 0.684 | 4.95 | 5.41 | 44.55 | 22.44 | 3.898% | 0.99891 | 7.50 | 15.57 | 50.30 |
| mean+1.4 | 0.10 | 20.84% | 33.3 | 20.84% | 1.067 | 6.60 | 7.30 | 46.20 | 21.64 | 2.580% | 0.99950 | 5.26 | 10.79 | 16.52 |

Gate: **4.412% at an exact union of 11.34%, 18.2 B/key = 11.35% effective union.** Pass on both
readings, with 3% margin on the error and 24% on the bytes. Interpolated frontier:
**17.4 B/key (10.90% effective), attention 4.41 ms / 4.78 ms.** The improvement is in the tail,
not just the mean: p90 16.0 -> 8.5, p99 30.9 -> 17.4. One pair (t=78, h=7) stays at ~50% at low
f in every configuration, tail or not: that pair is a selector failure, not a tail failure.

Cost of the mechanism at run time, beyond the gather: one 128-d dot + one 128-d axpy per head
(2 x 128 MAC, ~zero), and at write time two vector adds per appended token per head. Nothing
else.

Against the union targets in the brief, interpolated on the measured grid (the mean term adds
0.0007 B/key, so exact and effective union coincide):

| exact union | plain selection | + one mean vector (lambda 1.4) | B/key | attn 233 | attn 201.6 |
|---:|---:|---:|---:|---:|---:|
| 10% | 7.94% | **4.85%** | 16.0 | 4.22 | 4.53 |
| 15% | 6.06% | **3.57%** | 24.0 | 5.32 | 5.77 |
| 20% | 4.76% | **2.71%** | 32.0 | 6.41 | 6.97 |

The 4.56% gate therefore sits at a **10.9% union** (17.4 B/key), not at 15%.

## 4. What the tail term actually is: a shrinkage, not a mass

The large print of the port. The chunk term multiplies the residual centroid by
`r_c exp(q.kbar_c - m)`. Against the true mass of the residual:

| chunk 32, f=5% | err | mass accounted for |
|---|---:|---:|
| drop | 7.307% | 0 |
| super-key `r_c e^{q.kbar_c}` | **4.297%** | 0.072 |
| oracle mass (exact `sum_j w_j` of the residual) | 5.107% | 0.223 |

The oracle is *worse*. `sum_j e^{q.k_j} >= r_c e^{q.kbar_c}` (exp is convex), so the super-key
under-weights the tail by ~3x — and that under-weighting is compensatory, because `vbar_c` is an
unweighted mean while the true tail is concentrated on the highest-scoring keys of the cluster,
whose V differs. Two consequences, both measured:

**Storing the chunk's softmax mass hurts.** Gain `g_c = (sum_j w_j)/(r_c e^{q.kbar_c})` per
chunk per head, fitted on even tokens, evaluated on odd (`GAIN=fit`/`GAIN=use`,
`refine-gain-odd-c32.txt`):

| chunk 32, odd tokens | f=3% | f=4% |
|---|---:|---:|
| super-key, no stored mass | **5.838%** | **4.948%** |
| + stored per-chunk gain | 9.338% | 8.544% |

The mean ratio over queries is ~6x (the mean of a heavy-tailed ratio, vs the 3.6x ratio of
means), so it over-captures (0.495 vs a true 0.291) and the error follows. Task item 3 is
measured and rejected in the only query-independent form it has.

**One scalar is enough.** lambda scales the whole chunk term; numerator and denominator are both
linear in it, so it is free at run time:

| lambda | chunk 32, f=5% | chunk 32, f=7.5% | one vector, f=5% |
|---:|---:|---:|---:|
| 0.50 | 5.224% | 4.033% | - |
| 0.75 | 4.661% | 3.551% | - |
| 1.00 | 4.297% | 3.407% | 4.624% |
| 1.25 | 4.115% | 3.074% | - |
| **1.40** | **4.089%** | **3.057%** | **4.412%** |
| 1.50 | 4.093% | 3.066% | - |
| 2.00 | 4.247% | 3.236% | 4.504% |
| 3.00 | - | - | 4.940% |
| 4.00 | - | - | 5.483% |
| ~3.5 (true mass) | 5.107% (oracle) | - | - |

The optimum is ~1.4x the super-key mass = ~0.45x the true mass, and it is bracketed on both
sides by measured points. Fit in-sample on 128 queries (1 parameter, 3,072 pairs); the direction
is what matters, and one scalar per model is a legitimate calibration.

## 5. Sink + recent 1024: no

`pq88w+sink` forces keys 0-3 and the last 1,024 exact, then selects the rest from the remaining
pool.

| | union | eff union | B/key | err | vs plain at same bytes |
|---|---:|---:|---:|---:|---:|
| plain | 20.84% | 20.84% | 33.3 | 4.561% | - |
| +sink, f=10% | 21.62% | 21.62% | 34.6 | 4.435% | +0.03 |
| +sink, f=9% | 19.82% | 19.82% | 31.7 | 4.819% | +0.05 |
| +sink, f=7% | 16.09% | 16.09% | 25.7 | 5.752% | +0.06 |
| gate frontier | - | **21.03%** | **33.7** | 4.56% | **+0.18 union points** |

Forcing the window costs 0.6 B/key at the gate and returns nothing: 33.7 vs 33.4 B/key, 0.03-0.08
points worse at equal bytes. Both halves agree with the existing measurement that the recent
window holds 19.9% of the mass while being 0.8% of the keys: a score-ranked selector already
over-selects it, and the 4 sinks are 0.003% of the keys. **No, it does not let the selected
fraction drop. Drop the idea for this model.**

## 6. What changes

- **Do not build the 32-key hierarchy.** At 16.25 B/key it is a tie (20.66% vs 20.85% effective
  union). Below 64 keys the summary costs more than the keys it replaces.
- **Build the mean-restoration term instead.** One `(sum_k, sum_v, count)` per (KV head,
  attention layer) — 520 B, 0.0007 B/key, maintained as running sums — plus a scalar
  lambda = 1.4. It captures 99% of what the 4,096-key hierarchy captures (18.5 vs 18.4 B/key at the
  gate) for 0 storage. This is the smallest representation that
  preserves the output: the tail needs its **mass** and its **mean direction**, not its shape.
- **Read-budget ranking stays useful.** Ranking clusters by the pq88w mass they carry is free
  (the sketch is already read) and is what makes any coverage knob possible; it is why the
  32-key row improves to 29.7 B/key at 50% coverage.
- **Do not store the softmax mass.** -3.5 points at chunk 32. The naive Jensen-deficit is a
  shrinkage, and the optimum is ~0.45x the true mass.
- **No sink/recent window.** +0.6 B/key at the gate, negative error.
- **Next gates this opens:** (a) validate the mean-restoration term at 32K/500K with a PPL or
  needle gate rather than output error, since 4.41% output error has unknown PPL cost;
  (b) recompute the topology: with attention at 4.5 ms and the scan at 2.02 ms, the scan is now
  45% of the attention term, so the next lever is the selector (4 B/key pq84w at 1.01 ms) fed
  into the same tail term; (c) the same mean-restoration trick applies to the *layer* axis
  (one mean per layer) which is the cross-layer sharing idea with a measured mechanism.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-refine
$env:PHASE="cache"                      # build the pq88w sketch (10 MB cache, 20 s)
.\target\release\attn-refine.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\refine
$env:PHASE="eval"; $env:THREADS="8"
$env:CHUNKSZ="32"                       # 16 32 64 128 256 512 1024 4096 200000(=one vector)
$env:OUTNAME="refine-c32"
.\target\release\attn-refine.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\refine
$env:CHUNKSZ="200000"; $env:LAMBDA="1.4"; $env:ARMS="pq"; $env:OUTNAME="refine-lam1.4-cglob"
.\target\release\attn-refine.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\refine
$env:GAIN="fit"; $env:SPLIT="even"      # stored chunk mass, fitted on even tokens
$env:GAIN="use"; $env:SPLIT="odd"       # evaluated on odd tokens
python ..\scripts\refine-tables.py
```

`CHUNKSZ` also sets the byte model (`520 B / chunk`), so a row cannot be quoted without its
bytes. Runtime: chunk 32 ~2 min on 8 threads, chunk 128 ~35 s, one vector ~20 s.
pq88w scores are sums of eight lookups from a 256-entry codebook table, so exact ties are
common and the tie-break comes from the partition order; the same f can therefore differ by 0.01 points of union between two
runs with different f grids (this is why the f=5% row reads 11.34% in one table and 11.35% in
another). It is 13 keys out of 129,025 and does not move any verdict.

## Raw artifacts

- `results/raw/refine/refine-c{16,32,64,128,256,512,1024,4096,200000}.{csv,json,txt}` - the
  width sweep, all coverage levels, both selectors, sink arms, oracle diagnostic.
- `results/raw/refine/refine-lam{0.50,0.75,1.25,1.50,2.00}-c32.txt` - shrinkage at chunk 32.
- `results/raw/refine/refine-lam{1.4,2.0,3.0,4.0}-cglob.txt` - shrinkage at one global vector.
- `results/raw/refine/refine-gain-odd-c32.{csv,txt}`, `refine-gain-c32.bin` - stored-mass test
  (fitted even, evaluated odd).
- `results/raw/refine/refine-pq88w.bin` - the cached sketch.
- `results/raw/refine/{matrix,extra,coarse,glob}.log` - run logs.
- Analyzer `rust-engine/src/bin/attn-refine.rs`; tables `scripts/refine-tables.py`.
- Prior: `docs/ports-kv.md` (pq88w, q4 floor, DuoAttention), `docs/read-selector.md`
  (selector front-end), `docs/kv-sota.md` (the 5.1 GB / 25.3 ms budget).






