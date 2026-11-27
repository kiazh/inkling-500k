# Mask / compute-arena audit

Pinned source: llama.cpp `ca123ba76311290ec6ab041dd2058fed8d9f03d2` (b12810).

## What the source says

- `src/models/inkling2.cpp` builds the relative-position table with
  `ggml_mul_mat(attn_rel_bias, Rcur)` and passes it to `build_attn`.
- `src/llama-graph.cpp` has a dense-visibility `kq_mask` and a compact per-head bias
  (`bias_table` + `bias_indices`). The flash-attention path attaches the indexed bias with
  `ggml_flash_attn_ext_add_indexed_bias`.
- `build_attn_mha` has a dense fallback (`dense_bias_mask`) used when indexed bias is
  unavailable. A scheduler split count alone does not prove this fallback fired.
- `build_inp_mem_hybrid_iswa_rel` creates a dense mask whose first dimension is the KV
  view size. Its cost grows with context.

## Compute-arena measurements

| Case | Context | ub | Compute arena | Host compute | Splits |
|---|---:|---:|---:|---:|---:|
| 4K f16, stock | 8,192 | 512 | 181 MiB | 26 MiB | 2 |
| 4K q8, compact patch | 8,192 | 1024 | 391 MiB | 78 MiB | 2 |
| 32K q8, stock | 36,864 | 512 | n/m | n/m | 2 |
| 32K q8, compact patch | 36,864 | 1024 | 559 MiB | 246 MiB | 2 |
| 500K q4, compact patch | 500,736 | 1024 | 5,621 MiB | 2,964 MiB | 62 |
| 500K q4, compact patch | 500,736 | 256 | 3,246 MiB | 740 MiB | 62 |

The 3,246-5,621 MiB figure is the scheduler's compute arena, not a single mask tensor.
It includes all transient graph tensors that the scheduler reserves. A per-tensor
breakdown is not available from the release binary; `GGML_SCHED_DEBUG=2` at `-lv 4` did
not emit a usable split-by-split tensor list. The mask/bias tensors are the suspected
largest component because the arena scales with context and with the dense mask's
`n_kv` dimension, but that is an attribution hypothesis, not a measured decomposition.

A simple size check shows why the arena cannot be the whole dense per-head bias at once:

| Tensor at 500K, ub256 | Shape | Bytes if materialized |
|---|---|---:|
| visibility mask F16 | 500,000 x 256 | 244 MiB |
| relative-bias table F32 | 24 x 1,024 x 256 | 24 MiB |
| gathered per-head bias F32 | 24 x 500,000 x 256 | 11.5 GiB |

The measured arena is 3.2 GiB. The full per-head gather is 11.5 GiB, so the graph must be
reusing a smaller view, chunking it, or using a different dtype/layout. The 3.2 GiB is
therefore consistent with a mixed arena, not proof that a single dense bias tensor is
resident. This is the open attribution question, and it is why the next exact-path change
needs a per-tensor dump rather than another split-count guess.

## Chunked-mask PR #32752

| Item | Value |
|---|---|
| State | closed, not merged |
| Base | `19bc41dbb41e858eebc269b49ccdec1f0d28880c` |
| Head | `f08810c900a87b5ff80a847eaa7ae0aafd9f449c` |
| Files | `src/llama-graph.cpp`, `src/llama-graph.h`, `src/models/inkling2.cpp` |
| Method | split query rows into at most 16 chunks (`n_rows = max(32, (n_tps+15)/16)`) and build the per-head mask/bias per chunk |

The PR diff does not apply to b12810 directly (base mismatch, missing 3-way blobs). A
standalone build of the PR head was made instead:

- 4K q4, ub256: prefill **96.4 tok/s**, decode **17.7 tok/s**, compute arena 167 MiB,
  **194 scheduler splits**.
- Stock b12810 4K q4, ub1024: prefill 173.9 tok/s, decode 36.8 tok/s, compute ~small,
  2 splits.

The PR head is a regression on this machine (roughly half the 4K prefill, half the decode,
and 194 splits), and it predates the Vulkan indexed-bias support (#32898). It was rejected
and is not promoted. The stock b12810 binary remains the control.

## Status

- The exact 500K cold prefill has not been run; 20-28 h is a quadratic extrapolation from
  the measured 32K depth curve, not a measurement.
- The 500K allocation-only result is real: 500,736 cells, q4 KV, `--n-cpu-moe 14`,
  ub256, 9,501 MiB adapter, 0 MiB page-file delta.
- The next exact-path experiment would need a per-tensor arena dump or a minimal patch
  that chunks only the mask/bias while preserving the Vulkan indexed-bias path. The closed
  PR is a design reference, not a drop-in fix.
