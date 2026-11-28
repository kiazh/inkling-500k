# Sparse KV: measured gate, q2 retrieval, and the honest limits

Status: measured on the real model at 128K and with GPU kernels at 128K/500K.
Nothing below is projected unless marked.

## Verdict first

1. **The 128K mass gate passes for per-head exact top-25% keys: 91.4% of key
   mass, attention-output relerr 2.07%, cos 0.9996** (3072 query-head pairs).
   The gate is real but only achievable if each query head selects its own keys.

2. **The GQA-byte-feasible version is weaker.** KV is shared by 3 query heads,
   so a shared 25% key set (the only way to read 25% of the bytes) selected by
   the q2 search copy captures **74.7% mass, relerr 5.65%, cos 0.9973**, with
   worst heads at 21% error. It misses the 90% mass gate. A 1-bit search copy
   gives 70.0% / 6.72%. Page granularity is worse (page 64: 49.3% / 11.5%;
   page 16: 58.9% / 8.8%).

3. **500K <= 8 ms is not met.** The measured q2 search scan is **1.131 ms/layer
   (144 MB, 127 GB/s) = 9.05 ms for the 8 global visits**, before any KV read
   or attention. The full top-256 chain is 1.393 ms/layer = 11.14 ms. A shared
   25% design reads 144 MB search + 144 MB K/V; at the measured scan bandwidth
   that is ~1.67 ms/layer = 13.4 ms for 8 visits. The 128K case is comfortably
   under 8 ms (0.60 ms/layer measured for the top-256 chain = 4.81 ms/8).

4. **No end-to-end quality claim.** The numbers above are attention-output
   error on real layer-5 Q/K/V, not needle/perplexity. A model-level test is
   still required. The 2% per-head error is promising; the 5.7-6.7% shared
   error is a real risk.

5. Quest (the plan's first method) is rejected by measurement: min/max page
   bounds at 25% of pages capture 65% of mass at 4K and 49% at 128K (page 64),
   with worst heads near zero. The mass is on individual keys, not pages.

## What the data actually says

The score is `qk/sqrt(128) + bias`, where `bias` is a learned relative-position
term (16 taps, extent 1024) plus a per-head sink, and `q`/`r` carry a log-scaled
position factor. At 4K the mass is extremely concentrated (90% of mass on 5.4
keys). At 128K the qk part alone is diffuse (90% of qk-only mass needs 86,018 of
129,152 keys), but the bias restores concentration: 90% of the real mass needs
24,176 keys on average, and the last-1024-token window carries only 10.2%.
The bias is therefore essential to both selection and the mass gate.

Real 128K dump (layer 5, 129,152 valid keys, 128 queries; 
`results/raw/sparse-128k-final`, `results/raw/sparse-kv/`):

| Selection at 128K | mass | output relerr | cos |
|---|---:|---:|---:|
| per-head exact top 10% keys | 0.818 | 0.045 | 0.9983 |
| per-head exact top 18.7% keys | 0.885 | 0.028 | 0.9993 |
| **per-head exact top 25% keys** | **0.914** | **0.021** | **0.9996** |
| per-head exact top 50% keys | 0.971 | 0.007 | 0.9999 |
| shared 25% keys, exact selection | 0.808 | 0.049 | 0.9975 |
| shared 25% keys, q2 selection | 0.747 | 0.057 | 0.9973 |
| shared 25% keys, 1-bit selection | 0.700 | 0.067 | 0.9965 |
| shared 25% pages (64), q2 | 0.493 | 0.115 | 0.9904 |
| shared 25% pages (16), q2 | 0.589 | 0.088 | 0.9948 |
| bias-only top 25% keys | 0.320 | 0.192 | 0.9742 |
| last-25% window | 0.333 | 0.211 | 0.9702 |
| q2 top 25% keys but q2 weights (no q4 K read) | - | 0.329 | 0.922 |

`output relerr` is `||sparse-dense||_2 / ||dense||_2` over the 128-dim attention
output, renormalized over the selected keys. `mass` is exact key mass captured.
Raw: `sparse-kv/bias-128k.txt`, `shared-128k.txt`, `q2-128k.txt`.

The last row matters: using the 2-bit scores as attention *weights* is not
acceptable (33% error). The q4 K must be read for the selected keys; the 2-bit
copy is a selector only.

## Instrument: real 128K Q/K/V

llama.cpp b12810 private patch (`patches/attn-dump-b12810.patch`):

- `INKLING_ATTN_DUMP=<dir>` dumps at a prefill ubatch past
  `INKLING_ATTN_DUMP_MIN_KV`: q (f32), q4 K/V cache, the per-(query,key)
  relative-bias index and table, the mask, and tensor shapes.
- `INKLING_PRELUDE_ONLY=1` builds only the 6-layer prelude, so 129K tokens take
  19 minutes instead of ~88. The dump is still the trained model at 129,151
  positions.
- Dumped tensors are marked `ggml_set_output` to stop ggml's buffer reuse from
  overwriting the bias table; without this the table was garbage past the first
  8 KB. The dump's K/V layout is `[key][kv_head][72 B]`, not `[kv][key]`; the
  offline tools read it accordingly.

Raw: `results/raw/sparse-128k-final/` (dump + stderr shapes + `dumps-run.log`).
The .bin files are ~262 MB and are not committed; rerun
`scripts/sparse-dump-run.ps1` to regenerate. The run is correctness, not speed.

Note: the GGUF says `loop.count=3`, not 2 as in MASTER-HANDOFF 0c. The 8 global
visits and 48 visits still follow (prelude 1 + core 6 + postlude 1), but the
two-pass expert multiplier in the handoff is a 3-visit core.

## Kernels

- `shaders/kv_q2_build.comp`: 2-bit search copy, 32 B codes + 4 B scale/key
  (36 B/key). Built once during prefill; 1.67 ms/layer at 500K in the bench.
- `shaders/attn_search.comp`: 64 blocks x 8 KV heads, per-thread top-2,
  block top-32, 2048 candidates/head, exact bias included, Q pre-scaled by
  `kq_scale`.
- `shaders/attn_rerank.comp`: exact q4 rerank of the candidates, top 256.
- `shaders/attn_sparse.comp`: exact q4 softmax + V over the 256 selected keys.
- `vk-bench sparse` (synthetic speed) and `vk-bench sparse-real <dump>`
  (real Q/K/V vs CPU dense).

Correctness: CPU selected-key check max |GPU-CPU| = 1.06e-6 at 500K synthetic
and 7.0e-7 at 128K real. Fixed bugs found by the real-data check: missing
`kq_scale` in the search; rerank lanes looping over all 4 q4 blocks instead of
owning one (`lane>>3`), which made exact scores wrong; bitonic direction.

**Prototype limitation:** the per-block 32-candidate cap is too small when the
mass concentrates in one block (the last block holds many top keys). On the
real 128K dump the final top-256 recall is 0.036 and the sparse output relerr
vs dense is 0.82, even though the first selected keys are exact ranks 0,1,2,3.
The offline q2 full-scan selection has 0.996 recall at 4K. A global threshold
or a larger per-block budget is required; the current kernel is a speed probe,
not a quality implementation.

## Measured GPU numbers

`results/raw/rust-vk-bench/`:

| Case | Result |
|---|---|
| 500K q2 build (prefill) | 1.667 ms/layer, 144 MB |
| 500K q2 search | **1.131 ms/layer, 127.4 GB/s** |
| 500K rerank | 0.165 ms/layer |
| 500K sparse top-256 | 0.031 ms/layer |
| 500K chain (search+rerank+sparse) | 1.393 ms/layer -> **11.14 ms / 8 visits** |
| 128K real q2 build | 0.396-0.691 ms (one-time) |
| 128K real q2 search | 0.406 ms, 91.5 GB/s |
| 128K real chain top-256 | 0.602 ms/layer -> **4.81 ms / 8 visits** |
| 25% keys, one-workgroup sparse kernel | 12.625 ms/layer, 34 GB/s (latency-bound; needs chunking) |

The search scan is ALU/latency-bound, not DRAM-bound: 4M keys/layer x
(3 dots x 128 dims + 128 2-bit decodes) at 1.13 ms is ~4 Tops/s, while the
memory is only 127 GB/s. A structure-of-arrays layout did not change it.
The dense q4 attention reference is 267 GB/s.

## Byte/time model at 500K (8 global visits)

| Design | K/V read | + search | ms / 8 visits at measured rates |
|---|---:|---:|---:|
| dense q4 (today) | 576 MB/layer | 0 | 17.5 (measured, 255-267 GB/s) |
| per-head 25% keys | ~58% union = 333 MB | 144 MB | ~15.6 (quality 2.1%) |
| shared 25% keys | 144 MB | 144 MB | **~13.4** (search 1.13 + KV 0.54) (quality 5.7%) |
| shared 50% keys | 288 MB | 144 MB | ~17.2 (quality 2.5%) |
| shared 25% with 1-bit search | 144 MB | 72 MB | ~8.9 at 127 GB/s; ~6.5 if memory-bound at 267 (quality 6.7%, not measured) |
| 128K shared 25% | 37 MB | 37 MB | ~4.4 measured scan + projected KV (quality 5.7%) |

To reach 8 ms at 500K the q2/1-bit scan must run at >=250 GB/s **and** the
attention KV read at the dense rate with a chunked kernel. Neither is measured
yet. The 1-bit sketch is the best byte/ALU lever; its quality cost is measured
(6.7% at 25%, 25% budget) but its kernel is not built.

## What this means for 50 tok/s

- At 128K the design is affordable: 4.8 ms of attention for 8 visits with the
  measured top-256 chain, and a 25% shared design is ~4.4 ms. That leaves room
  for the 9.25 ms experts + ~5.7 ms dense in a 20 ms token only if the expert
  path and overlap improve; attention is no longer the blocker at 128K.
- At 500K attention is still ~13 ms for the quality-viable shared 25% design,
  down from 17.5 but not the 8 ms gate. The total token stays ~29-31 tok/s.
- Per-head selection reaches 2.1% error but its GQA union (~58% of KV) costs
  ~15.6 ms; it is not the answer.
- DuoAttention/streaming heads are not supported: the last-1024 window holds
  only 10.2% of mass on average, and the top keys are not recent.

## Next (if this track continues)

1. Replace the per-block top-32 with a global threshold/histogram selection so
   a shared 25% key set is selected without the last-block cap; test q2 and
   1-bit on the real dump (the offline tools already give the quality target:
   5.7% / 6.7% relerr).
2. Implement the chunked share-key attention kernel (like `attn_q4`, gather
   list in chunks of 4096, combine) and measure 128K/500K; the current
   one-workgroup kernel is 34 GB/s and must not be used.
3. Optimize the scan (2 keys/thread for ILP, factor `d` out of the dot) and
   measure whether 1-bit reaches 250+ GB/s.
4. Only then run a 128K needle/perplexity comparison against dense. If the
   shared 5.7-6.7% attention error fails, the honest fallback is the 50% shared
   budget (2.5% error, ~17 ms) or per-head 25% (~15.6 ms): both improve on 17.5
   but neither reaches 8.

## Raw artifacts

- `results/raw/sparse-128k-final/`: dump meta/shapes/stderr, run log.
- `results/raw/sparse-smoke-4k/`: 4K dump, `sparsity.txt`, `coarse.txt`.
- `results/raw/sparse-kv/`: `sparsity-128k.txt`, `sparsity-128k-qkonly.txt`,
  `bias-128k.txt`, `q2-128k.txt`, `shared-key-128k.txt` (key granularity,
  page=1), `shared-page-128k.txt` (pages 16/32/64/128), stderr.
- `results/raw/rust-vk-bench/`: `sparse-500k-final.txt`,
  `sparse-real-128k.txt`, `sparse-25pct-contig-500k.txt`, `sparse-500k-soa.txt`.
- `patches/attn-dump-b12810.patch`, `scripts/sparse-dump-run.ps1`.
- Tools: `rust-engine/src/bin/{attn-sparsity,attn-coarse,attn-bias,attn-q2,attn-shared}.rs`.
