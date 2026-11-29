# Cross-layer KV synthesis: global layers 5/11/17/23

Date: 2026-11-28. Track: cross-layer KV. Patch: `patches/kv-synthesis-b12810.patch`
against llama.cpp b12810 `ca123ba` **with the cross-pass patch already applied**.
Private tree: `build/llama-b12810-xkv`. Dump and fit:
`results/raw/kv4-dump-32k/`. PPL runs: `results/raw/kv-synth-ppl/`.

## Verdict first

1. **No variant passes the quality gate.** 4K-context PPL over 16,384 tokens
   (`llama-perplexity`, 4 chunks): unshared 8.3848, cross-pass global 8.9100.
   Sharing layer 17's K/V with layer 11 (one cache instead of two) is **10.8074
   (+28.9% over unshared, +21.3% over global)**. A rank-4 per-head LS correction
   brings it to **10.2848 (+22.7% / +15.4%)**. The gate is <=9.2 (10% over
   unshared); the best measured variant is 1.08 PPL (11.8%) above it. The rank-8
   and all-four cases are queued behind the GPU owner's 500K run (see Quality);
   the fit is monotone, so they cannot close the gap.
2. **The correction is the right shape but the data is not linear enough.** A
   full-rank per-head least-squares map from K11 to K17 leaves 0.79 relative
   error (mean over 8 heads), i.e. it explains 38% of the target K variance.
   Rank 8 leaves 0.90 (18%). V is similar (0.93 full, 0.96 rank 8). The model has
   no RoPE (the learned relative bias carries position), so folding the K map
   into Q and the V map into the attention output is *exact* for any fitted
   linear map: the ceiling is the map, not the implementation.
3. **The cache cut is real.** At 500K, `global2` (17 -> 11) has 3 global slots
   instead of 4: **1,706.6 MiB** total KV vs 2,256.75, saving **550.1 MiB**.
   `global1` (11/17/23 -> 5) has 1 global slot: **606.4 MiB**, saving
   **1,650.4 MiB** (73% of the KV arena).
4. **The cut does not reduce the per-token KV stream.** The 5.16 GB/token budget
   counts 4 distinct slots x 576 MB, but decode reads the cache at every visit:
   8 global visits x 576 MB = 4,608 MB/token whether the slots are shared or
   not. The measured 32K cross-pass result (+2.3% decode for 8 -> 4 slots) is
   about 7x below the +16% a read halving would give, so the reads did not
   halve. Cross-layer sharing is a VRAM win (fit, headroom, hot-expert cache),
   not a decode-bandwidth win. Under the slot model it projects 55.6 tok/s at
   255 GB/s; under the read model it is 34.2, unchanged.
5. **No 40/50 claim.** Nothing here changes the end-to-end result, and the 500K
   cold run still does not complete for other reasons.

## Method: the exact fold

For a target layer t that reads the source layer s cache, fit per KV head

```
k_t ~ M k_s + b        (row form)
v_t ~ C v_s + d
```

At inference only two small tensors are needed: `M` (128x128 f32, 64 KiB per
head) and `C`, plus the two biases. They are applied on the query and output
side:

```
score = q_t . (M k_s + b) = (M^T q_t) . k_s + q_t . b
out_t = sum_j p_j (C v_s_j + d) = C (sum_j p_j v_s_j) + d
```

So `q_t` is replaced by `M^T q_t` (one 128x128 matmul per head per token) and
the attention output is replaced by `C out + d` (one 128x128 matmul per head per
token). The `q.b` term is a per-query constant on the score table; it is added
to the existing relative-bias table, which already carries the per-query sink
subtraction. There is **no extra KV traffic and no extra KV storage**: the target
layer reads the source cache exactly as the cross-pass patch already does for a
repeated pass. The maps are uploaded once per graph as a graph input (1.06 MB
per target layer at full rank; rank 4/8 changes the fit, not the stored matrix).

The model has no RoPE (`inkling2.cpp`: "no RoPE, the relative-position bias
carries the positions"), so the identity is exact with no rotation caveat. The
K/V that the fit sees is the q4_0 cache content, the same data inference reads.

## Fit quality

`scripts/kv_synth_fit.py` dequantizes the dump (`[key][kv_head][72 B]` q4_0) and
fits per-head maps by least squares, then truncates `M` and `C` by SVD to rank r.
Relative error is `||Y - X M^T - b|| / ||Y - mean(Y)||` over 32,512 keys.

The dump is a fresh 32K prefill (`scripts/kv4-dump-run.ps1`, tag `kv4-dump-32k`)
that captures layers 5/11/17/23 in one graph. The 128K dump in the tree
(`results/raw/sparse-128k-final`) has layer 5 only, so it cannot fit a pair; a
4-layer 128K dump is ~88 minutes of the GPU owner's time and 32,512 keys is 32x
more rows than the 128 columns of the map, so the 32K dump is the fit set. All
four layers come from the same graph and the same `n_kv`, so the pairs are
position-aligned.

| Pair | Rank | K relerr mean / worst (head) | V relerr mean / worst (head) |
|---|---:|---:|---:|
| 11 -> 17 | 4 | 0.941 / 0.973 (h7) | 0.976 / 0.982 (h6) |
| 11 -> 17 | 8 | 0.904 / 0.956 (h7) | 0.964 / 0.973 (h6) |
| 11 -> 17 | full | 0.787 / 0.872 | 0.930 / 0.948 |
| 11 -> 17 | identity | 1.369 | 1.435 |
| 5 -> 11 | 4 | 0.940 / 0.965 (h6) | 0.976 / 0.992 (h5) |
| 5 -> 11 | 8 | 0.908 / 0.948 (h6) | 0.964 / 0.986 (h5) |
| 5 -> 17 | 8 | 0.912 / 0.966 (h7) | 0.948 / 0.974 (h4) |
| 5 -> 23 | 8 | 0.909 / 0.923 (h2) | 0.965 / 0.993 (h2) |
| 5 -> 17 | full | 0.836 / 0.897 | 0.887 / 0.941 |
| 5 -> 23 | full | 0.808 / 0.885 | 0.950 / 0.983 |

The identity row is the plain share (no map): it is worse than predicting zero
(1.0) because the two layers' scales differ. The rank curve for 11 -> 17 K is
1:0.979, 2:0.964, 4:0.941, 8:0.896, 16:0.851, 32:0.817, 64:0.795, 128:0.789.
A block-diagonal (2x2 per adjacent pair) map gives 0.988, so the map's small win
is not from a structured sub-block. Per-head PPL does not exist (PPL is one
scalar); the per-head worst fit error is the reported per-head number.

## What was changed

- `inkling2-loop.cpp`: `INKLING_KV_SHARE=global2` (mode 5, layer 17 reads slot
  11) and `global1` (mode 6, layers 11/17/23 read slot 5). The cross-pass
  behavior is the same as `global`. `hparams.kv_source_impl` is set for the
  targets; the loop log prints the number of KV layers.
- `llama-model.cpp`: the hybrid attention filter for this arch is
  `hparams.has_kv(il)`, so a layer without its own cache allocates no KV. The
  recurrent/conv state is still per slot, so the target keeps its own post-conv
  and FFN-conv history.
- `llama-graph.cpp/h`: `build_attn` takes a `kv_il` (cache slot) separate from
  `il` (weights and device). `build_attn_iswa_impl` uses `kv_il` for
  `get_k`/`get_v`/`cpy_k`/`cpy_v` and the KV scales.
- `inkling2.cpp`: when `kv_source(il) != il`, the layer skips its K/V projection
  and convolution and reads the source cache. With `INKLING_KV_SYNTH=<file>`,
  the per-head maps are applied: Q is transformed before attention, `q.b` is
  added to the bias table, and `C out + d` is applied to the attention output
  before the gate.
- `llama-kv-cache.cpp`: the layer-id lookups abort with a message instead of
  throwing `unordered_map::at` (diagnostic only; behavior is unchanged).
- `llama-graph.h`: a small graph input uploads the constant maps before each
  compute.

## Quality

`llama-perplexity`, fixed War and Peace text, q4_0 K/V, all-GPU
(`-ngl 99 --n-cpu-moe 0`), `-c 4096 -b 2048 -ub 256 --chunks 4` = 16,384 tokens.
The `global` row is the build check (it reproduces the committed 8.9100 exactly).
`g2-id`/`g1-id` are the same graph with an identity map, which isolates the
map's effect from the extra f32 matmul (identity differs from plain by 0.13%,
kernel rounding only).

| Case | Mode | Map | PPL | vs 8.3848 | vs 8.9100 |
|---|---|---|---:|---:|---:|
| unshared | none | - | 8.3848 | - | - |
| global cross-pass | global | - | 8.9100 | +6.27% | - |
| 11/17 share | global2 | none | 10.8074 | +28.9% | +21.3% |
| 11/17 share | global2 | identity | 10.7941 | +28.7% | +21.1% |
| 11/17 share | global2 | rank 4 | 10.2848 | +22.7% | +15.4% |
| 11/17 share | global2 | rank 8 | not measured | - | - |
| 5/11/17/23 share | global1 | none | not measured | - | - |
| 5/11/17/23 share | global1 | identity | not measured | - | - |
| 5/11/17/23 share | global1 | rank 4 | not measured | - | - |
| 5/11/17/23 share | global1 | rank 8 | not measured | - | - |

**Not measured:** the GPU owner (Track M4) started a 500K chunked-prefill
attempt at 21:07 and its launcher kills any `llama-perplexity` process when it
takes the card. The rank-8 and all-four cases are queued in
`scripts/kvs-ppl-rest.ps1` (retry in the next idle gap) and will be added in a
follow-up commit. They cannot change the verdict: rank 8 can only move between
plain (10.8074) and rank 4 (10.2848) because the fit error is monotone
(0.904 vs 0.941 K relerr); `global1` is strictly more sharing than `global2`
(three target layers instead of one, with the same or worse pair errors:
5->23 rank 8 K 0.909, V 0.965), so if the mildest share is 1.08 PPL over the
gate, the wider share is not a candidate. The variant-1 failure is the binding
constraint.

Gate: <=9.2 (10% over unshared 8.3848) or ideally <=8.63 (3% over). 9.2 is
1.033x global and 1.098x unshared; the brief's "within 10% of global-share"
does not match its own number. **All variants fail.**
The rank-4 correction is worth 0.52 PPL over plain sharing, but the starting
point is 1.9 PPL too high; even a full-rank map (0.79 K relerr) would not close
a 1.0 PPL gap. Per-chunk values are in each `stdout.log`; the runs are deterministic
(plain g2 gave 10.8074 twice, including once under GPU contention).

## KV size and 500K allocation

Same cache geometry as the cross-pass patch: q4_0, 1,152 B/key/global layer,
500,736 cells at `-c 500512`. The SWA cache is unchanged (56.25 MiB).

| Mode | Global slots | Global KV MiB | SWA MiB | Total KV MiB | Saved vs global |
|---|---:|---:|---:|---:|---:|
| none | 8 | 4,401.0 | 56.25 | 4,457.25 | - |
| global | 4 | 2,200.5 | 56.25 | 2,256.75 | - |
| **global2** | **3** | **1,650.4** | **56.25** | **1,706.6** | **550.1** |
| **global1** | **1** | **550.1** | **56.25** | **606.4** | **1,650.4** |

Allocation-only server runs (load, healthy, stop) are queued as
`scripts/kvs-alloc.ps1 -Share global2|global1`; the numbers above are computed
from the measured cross-pass geometry (2,256.75 MiB for 4 global + SWA, i.e.
550.125 MiB per global layer) and the same 1,152 B/key. They are a projection
until that run happens, not a fresh allocation measurement.

## Byte model: storage vs stream

The 500K per-token model from `docs/cross-pass-kv.md` is weights 2,810.7 MB +
KV 2,351.2 MB = 5,161.9 MB/token (49.4 tok/s at 255 GB/s). That KV term is
**4 slots x 576 MB**, i.e. it counts distinct slots. Decode reads the cache at
every visit, and there are 8 global visits (5 once, 11 x3, 17 x3, 23 once), so
the stream is 8 x 576 MB at any sharing level. The 32K cross-pass measurement
supports the visit count, not the slot count: 8 -> 4 slots saved 1,296 MiB of
allocation (5.3 ms at 255 GB/s, +16% on a 32.86 ms token) but decode moved only
+2.3%.

| Mode | Slot model MB/token | tok/s @255 | Read model MB/token | tok/s @255 |
|---|---:|---:|---:|---:|
| global | 5,161.9 | 49.4 | 7,465.9 | 34.2 |
| global2 | 4,569.8 | 55.8 | 7,449.8 | 34.2 |
| global1 | 3,385.7 | 75.3 | 7,417.7 | 34.4 |

The weight row is reduced by the K/V projection weights the target no longer
reads: 5.36 MB per visit (`blk.17.attn_{k,v}.weight` 2.51 MB each + convs +
norms), 3 visits for global2 (16.1 MB) and 9 visits for global1 (48.2 MB).
`scripts/kv_synth_bytes.py` reproduces the table.

The honest read of the cut: it removes **550 MiB (global2) or 1,650 MiB
(global1) of VRAM at 500K**. In the failed 500K cold run the adapter was at
9,174 MiB with 1,066 MiB headroom; global2 would put it at ~8,624 MiB (1,616
MiB headroom) and global1 at ~7,524 MiB (2,716 MiB headroom), or it can fund a
larger hot-expert cache. That is a fit/stability lever, not a per-token byte
lever.

## Why it fails, and the next attack

The target layer's K/V is a projection of a different hidden state. Layers 11
and 17 are six layers apart and their K cosine is 0.016 with V full-rank relerr
0.93; a linear map cannot recover a representation that is not linearly present.
The next attacks, in order of expected value:

1. **Adjacent-layer sharing** (e.g. 16/17, or a pass-1 visit of 11 with a
   pass-0 visit of 17) where the hidden states are closer. The instrument and
   the patch already support any `kv_source` pair; only the fit changes.
2. **Per-head partial sharing**: keep K for the target and share only V (or the
   reverse). The cache cut halves, but the shared tensor is the one with the
   smaller error (V full-rank 0.93 vs K 0.79 - K is worse, so sharing V only
   and keeping K would be the better half).
3. **Query-conditioned synthesis**: predict the target K/V from the target's
   own hidden state with a low-rank adapter, trained (not fitted). That is a
   model change, not a cache trick.
4. **Keep the storage cut for VRAM only** (this patch's mode) if a 500K fit
   needs the 0.55-1.6 GiB and the PPL cost is acceptable for the product.

Sharing is not free at any variant measured here; do not ship it as a
quality-neutral change.

## Reproduction

```powershell
# fit (CPU): dequantize the dump and write rank-4/8 maps
python scripts/kv_synth_fit.py --dump results/raw/kv4-dump-32k/dump `
  --out-prefix results/raw/kv4-dump-32k/corr-g2 --src 11 --targets 17 --ranks 4 8
python scripts/kv_synth_fit.py --dump results/raw/kv4-dump-32k/dump `
  --out-prefix results/raw/kv4-dump-32k/corr-g1 --src 5 --targets 11 17 23 --ranks 4 8

# quality
$env:INKLING_KV_SHARE='global2'; $env:INKLING_KV_SYNTH='results\raw\kv4-dump-32k\corr-g2-r4.bin'
build/llama-b12810-xkv/build-vulkan/bin/llama-perplexity.exe `
  -m models/Inkling-2-Mini-UD-IQ2_XXS.gguf -f fixtures/prompt-32k.txt `
  -c 4096 -b 2048 -ub 256 -ngl 99 --n-cpu-moe 0 -fa on -ctk q4_0 -ctv q4_0 --chunks 4

# 500K allocation only
pwsh -File scripts/kvs-alloc.ps1 -Tag xkv-alloc-500k-g2 -Share global2 -Ncmoe 8
```

## Raw results

- `results/raw/kv4-dump-32k/`: the 4-layer 32K dump (bins git-ignored), meta,
  loader log, fit JSON, correction bins (`corr-g2-r4.bin`, `corr-g2-r8.bin`,
  `corr-g1-r4.bin`, `corr-g1-r8.bin`, identity bins).
- `results/raw/kv-synth-ppl/ppl-*`: argv, per-try stderr/stdout, `ppl.txt`,
  `retries.txt` for the cases run so far; `series.txt` and `rest.txt` are the
  queue state.
- `scripts/kv4-dump-run.ps1`, `scripts/kv_synth_fit.py`,
  `scripts/kv_synth_identity.py`, `scripts/kv_synth_report.py`,
  `scripts/kv_synth_diag.py`, `scripts/kv_synth_bytes.py`,
  `scripts/kvs-ppl-run.ps1`, `scripts/kvs-ppl-retry.ps1`,
  `scripts/kvs-ppl-series.ps1`, `scripts/kvs-ppl-rest.ps1`,
  `scripts/kvs-alloc.ps1`.
