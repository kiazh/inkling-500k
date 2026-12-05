# Per-layer KV precision for the shared global layers

Date: 2026-11-28. Track K. Patch `patches/kv-precision-b12810.patch` on top of
`patches/cross-pass-kv-b12810.patch`, llama.cpp b12810 `ca123ba76`. Private
tree `build/llama-b12810-xkvp` (the 500K run tree `build/llama-b12810-xkv` and
the stock tree `build/llama-b12810` are untouched).

## Verdict

**Rejected. Asymmetric K/V precision does not recover the cross-pass sharing
loss.**

1. q8K/q4V on the two shared global slots gives PPL **8.9048 (+6.20%)** vs the
   unshared 8.3848. The shared q4/q4 control is 8.9100 (+6.26%). Raising K from
   4.5 to 8.5 bpw recovers **1.0%** of the 0.5252 PPL gap and costs +489 MiB
   of 500K KV (+21.7%). The +3% gate (PPL <= 8.6364) fails by a wide margin.
2. Even q8/q8 on both shared slots gives 8.8860 (**+5.98%**), only 4.6% of the
   gap recovered, and its 500K KV (3,234.75 MiB / 3.16 GiB) also misses the
   3.0 GB byte gate.
3. All precision variants are within 0.024 PPL of each other (+/- 0.23 stderr).
   The +6.3% sharing loss is **not quantization noise**. Later passes read
   pass-0 K/V whose content comes from a different hidden state; more bits
   preserve the wrong content more accurately.
4. Byte gate: q8K/q4V is 2,745.75 MiB (2.68 GiB) at 500K, so it would have
   passed the byte gate. The quality gate is the blocker, not memory.
5. Global sharing stays at the q4/q4 result: PPL 8.9100, 500K KV 2,256.75 MiB.
   No precision variant is promoted. No 40/50 claim.

The 500K global-share cold run (`xkv-cold-500k-global-ncmoe8`) failed on its
own at ~124,928 prompt tokens (122,880 cached) at 04:32 with
`vk::Queue::submit: ErrorDeviceLost`, before decode. It was not disturbed; the
4K suite started only after the server process exited. The failure is a Track I
result, not a Track K result.

## Implementation

`llama_kv_cache` now accepts an optional `layer_type_cb`. The callback runs
once per cache layer, before the K/V tensors are created, and can change the
K and V types from the `-ctk/-ctv` defaults:

- `llama-memory.h`: `layer_type_cb`, next to `layer_filter_cb`.
- `llama-kv-cache.cpp/.h`: per-layer `type_k_il`/`type_v_il`, a per-layer type
  log line, and `mixed` in the cache summary.
- `llama-kv-cache-iswa`, `llama-memory-hybrid-iswa`, `llama-model`: the
  callback is threaded to the base (non-SWA) and SWA caches. The base cache
  holds the 4 global slots, the SWA cache the 40 SWA slots.
- `llama_model` gained two virtuals: `kv_slot_shared(il)` and
  `kv_slot_type(il, type_k, type_v)`. `llama_model_inkling2_loop` overrides
  them: a slot is shared when a later pass maps to the same slot, and only
  then does `INKLING_KV_PREC` apply.

`INKLING_KV_PREC` selects the shared-slot types (default `base`):

| value | shared K | shared V | note |
|---|---|---|---|
| `base` | default | default | control, q4_0/q4_0 in the runs below |
| `k8v4` | q8_0 | q4_0 | the main bet |
| `k4v8` | q4_0 | q8_0 | V-side test |
| `k5v4` | q5_1 | q4_0 | 6.0 bpw K, q6-class |
| `k5v5` | q5_1 | q5_1 | 6.0 bpw both |
| `k8v8` | q8_0 | q8_0 | reference, over the 500K byte gate |

`k6v4`/`k6v6` are rejected with an explicit error: q6_K has 256-element
blocks and the model head is 128 elements, so a q6_K row per head is not a
whole number of blocks (`ggml_row_size` would abort). q5_1 is 24 bytes per 32
weights = 6.0 bpw with 32-element blocks, so it is the available 6-bit-class
type here. Observed at load:

```
llama_model_load: error loading model: error loading model hyperparameters: inkling2_loop: q6_K needs 256-element blocks, head_dim is 128; use k5v4 or k5v5 (q5_1)
```

(`results/raw/kv-precision/q6k-rejected/`).

Runtime proof that only slots 11 and 17 change (4K, k8v4):

```
llama_kv_cache_iswa: creating non-SWA KV cache, size = 4096 cells
llama_kv_cache: layer  11: K (q8_0), V (q4_0)
llama_kv_cache: layer  17: K (q8_0), V (q4_0)
llama_kv_cache: size =   22.00 MiB (4096 cells, 4 layers), K (mixed): 13.00 MiB, V (mixed): 9.00 MiB
llama_kv_cache_iswa: creating     SWA KV cache, size = 1280 cells
llama_kv_cache: size =   56.25 MiB (1280 cells, 40 layers), K (q4_0): 28.12 MiB, V (q4_0): 28.12 MiB
```

## Quality

Same harness as Track I: `llama-perplexity`, War and Peace
`fixtures/prompt-32k.txt`, 4K context, `-b 2048 -ub 256`, `--chunks 4`
(16,384 tokens), `-ngl 99 --n-cpu-moe 0 -fa on -ctk q4_0 -ctv q4_0`. Each
variant ran alone; no other GPU job.

| variant | shared K/V | PPL | +/- | vs unshared | vs q4/q4 | gap recovered |
|---|---|---:|---:|---:|---:|---:|
| unshared | - | 8.3848 | 0.2187 | - | - | - |
| shared | q4/q4 | 8.9100 | 0.2324 | +6.26% | - | 0% |
| shared | q8/q4 | 8.9048 | 0.2324 | +6.20% | -0.06% | 1.0% |
| shared | q4/q8 | 8.8957 | 0.2319 | +6.09% | -0.16% | 2.7% |
| shared | q5_1/q4 | 8.9027 | 0.2322 | +6.18% | -0.08% | 1.4% |
| shared | q5_1/q5_1 | 8.8991 | 0.2324 | +6.13% | -0.12% | 2.1% |
| shared | q8/q8 | 8.8860 | 0.2318 | +5.98% | -0.27% | 4.6% |

The controls reproduce Track I exactly (8.3848 unshared, 8.9100 shared), so
the per-layer callback with `INKLING_KV_PREC=base` is a no-op as intended. The
V-side upgrade is slightly better than the K-side upgrade, but the
differences are inside the reported error and do not change the conclusion.
The PPL logs were captured without `-lv 4`; the cache geometry comes from the
separate one-chunk `-lv 4` probes saved as `cache.log`. The runner now passes
`-lv 4`, so a rerun records both in one pass.

## KV accounting

Measured at 4K (`-c 4096`: 4,096 base cells, 1,280 SWA cells) and projected to
the 500K cell count (500,736 base cells, 1,280 SWA cells). The projection is
linear in cells: 18.00 MiB x 500736/4096 = 2,200.50 MiB, exactly the measured
q4_0 500K base cache of `xkv-cold-500k-global-ncmoe8`.

| variant | 4K base MiB | 4K SWA MiB | 4K total MiB | 500K base MiB | 500K SWA MiB | 500K total MiB |
|---|---:|---:|---:|---:|---:|---:|
| unshared q4/q4 | 36.00 | 56.25 | 92.25 | 4,401.00 | 56.25 | 4,457.25 |
| shared q4/q4 | 18.00 | 56.25 | 74.25 | 2,200.50 | 56.25 | 2,256.75 |
| shared k8v4 | 22.00 | 56.25 | 78.25 | 2,689.50 | 56.25 | 2,745.75 |
| shared k4v8 | 22.00 | 56.25 | 78.25 | 2,689.50 | 56.25 | 2,745.75 |
| shared k5v4 | 19.50 | 56.25 | 75.75 | 2,383.88 | 56.25 | 2,440.13 |
| shared k5v5 | 21.00 | 56.25 | 77.25 | 2,567.25 | 56.25 | 2,623.50 |
| shared k8v8 | 26.00 | 56.25 | 82.25 | 3,178.50 | 56.25 | 3,234.75 |

The 500K columns are projections; no new 500K allocation run was needed
because the quality gate failed. The 3.0 GB gate would pass for k8v4,
k4v8, k5v4 and k5v5; k8v8 is over it.

## Byte and speed projection

Same method as `docs/cross-pass-kv.md`: weights 2,810.7 MB + KV (decimal MB). The ceiling uses 255 GB/s. The floor keeps the measured 16.26 ms non-attention time and the measured 17.54 ms attention component for 4,655.2 MB (265.4 GB/s). These are projections only.

| variant | KV MB | byte model MB | ceiling ms | ceiling tok/s | floor ms | floor tok/s |
|---|---:|---:|---:|---:|---:|---:|
| unshared q4/q4 | 4,655.2 | 7,465.9 | 29.28 | 34.2 | 33.80 | 29.6 |
| shared q4/q4 | 2,351.2 | 5,161.9 | 20.24 | 49.4 | 25.13 | 39.8 |
| shared k8v4 | 2,863.2 | 5,673.9 | 22.25 | 44.9 | 27.05 | 37.0 |
| shared k5v4 | 2,543.2 | 5,353.9 | 21.00 | 47.6 | 25.84 | 38.7 |
| shared k5v5 | 2,735.2 | 5,545.9 | 21.75 | 46.0 | 26.57 | 37.6 |
| shared k8v8 | 3,375.2 | 6,185.9 | 24.26 | 41.2 | 28.98 | 34.5 |

Because precision is not promoted, the shared q4/q4 row remains the active
500K configuration. No 40/50 tok/s claim until an end-to-end 500K request
measures it.

## What this rules out

The global-share loss is representational, not numerical. Sharing keeps the
pass-0 K/V and skips the K/V projections of later passes; those later passes
have different hidden states, so their queries attend over content that was
never computed for them. q8 does not fix that, and q8/q8 recovers only 4.6%
of the gap for 43% more KV than q4/q4.

Remaining levers for sharing, not tested here: share only one of the two
global core layers, share only the K or only the V side (requires a graph
change, not just a cache type), or accept the +6.3% PPL. Changing cache
precision is closed.

## Reproduction

```powershell
# patch order
git apply patches/cross-pass-kv-b12810.patch
git apply patches/kv-precision-b12810.patch

# build (same flags as the 500K tree)
cmake -S . -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON `
  -DGGML_BUILD_EXAMPLES=OFF -DGGML_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF `
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF `
  -DVulkan_INCLUDE_DIR=C:/msys64/ucrt64/include `
  -DVulkan_LIBRARY=C:/msys64/ucrt64/lib/libvulkan-1.dll.a `
  -DVulkan_GLSLC_EXECUTABLE=C:/msys64/ucrt64/bin/glslc.exe
cmake --build build-vulkan --target llama-perplexity -j 8

# one PPL variant
$env:INKLING_KV_SHARE = 'global'
$env:INKLING_KV_PREC  = 'k8v4'
build-vulkan/bin/llama-perplexity.exe -m models/Inkling-2-Mini-UD-IQ2_XXS.gguf `
  -f fixtures/prompt-32k.txt -c 4096 -b 2048 -ub 256 -ngl 99 --n-cpu-moe 0 `
  -fa on -ctk q4_0 -ctv q4_0 --chunks 4

# cache geometry only (one chunk, INFO logs)
build-vulkan/bin/llama-perplexity.exe -m models/Inkling-2-Mini-UD-IQ2_XXS.gguf `
  -f fixtures/prompt-32k.txt -c 4096 -b 2048 -ub 256 -ngl 99 --n-cpu-moe 0 `
  -fa on -ctk q4_0 -ctv q4_0 --chunks 1 -lv 4

# the full suite (waits for the 500K cold run to release the GPU)
pwsh -File scripts/kv-precision-run.ps1 -WaitIdle
```

## Raw results

- `results/raw/kv-precision/kvp-none/`: PPL `stderr.log`, `stdout.log`,
  `cache.log`.
- `results/raw/kv-precision/kvp-global-q4q4/`
- `results/raw/kv-precision/kvp-global-k8v4/`
- `results/raw/kv-precision/kvp-global-k4v8/`
- `results/raw/kv-precision/kvp-global-k5v4/`
- `results/raw/kv-precision/kvp-global-k5v5/`
- `results/raw/kv-precision/kvp-global-k8v8/`
- `results/raw/kv-precision/q6k-rejected/`: the q6_K load rejection.
- `results/raw/kv-precision/summary.csv`, `summary.md`, `wait.log`
- `results/raw/xkv-cold-500k-global-ncmoe8/failed.txt`: the Track I 500K run
  (device lost at ~124,928 tokens, 122,880 cached), which released the GPU before this suite.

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

