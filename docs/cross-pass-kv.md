# Cross-pass KV sharing: global core layers, 8 -> 4 visits

Date: 2026-11-28. Track I. Patch: `patches/cross-pass-kv-b12810.patch`
against llama.cpp b12810 `ca123ba76`. Private tree:
`build/llama-b12810-xkv` (the working `build/llama-b12810` tree is untouched).

## Verdict first

1. **Sharing only the global-attention core layers across passes passes the
   quality gate.** 4K-context PPL 8.3848 -> 8.9100 (**+6.27%**, 16,384 tokens)
   and 8.5989 -> 9.1488 (**+6.39%**, 28,672 tokens). The gate is <=10%.
2. **It halves the global KV.** 32K context: 324.00 -> 162.00 MiB global KV;
   total 380.25 -> 218.25 MiB. Slots 48 -> 44; global cache layers 8 -> 4; the
   40 SWA visits are unchanged.
3. **At 500K the byte model is 5,161.9 MB/token** (weights 2,810.7 + KV
   2,351.2), down from 7,465.9. At the measured 255 GB/s attention rate that is
   **20.24 ms = 49.4 tok/s ceiling**, not 50. Scaling the measured 33.8 ms
   kernel floor by the attention component (17.54 ms for 4,655 MB -> 8.87 ms
   for 2,351 MB) gives **25.13 ms = 39.8 tok/s**. No 50 claim until an
   end-to-end 500K run measures it.
   For the 128K reference: global KV saves 576 MB/token there, about 2.26 ms
   at 255 GB/s, so the 19.76 tok/s baseline projects to ~20.7 tok/s (+4.7%).
   The measured 32K gain is +2.3%, consistent with the smaller 162 MiB/token
   saving at that context.
4. **Sharing all core layers is rejected.** All-core gives the same byte win
   (SWA KV is only 47 MB) but PPL 13.2119 (**+57.6%**). SWA-only is also
   rejected: 10.1929 (**+21.6%**) and it saves only 23.6 MB/token.
5. **Pass-1-only also lands inside the PPL gate, but is not pursued.** PPL
   8.8676 (+5.76%) at 16,384 tokens and 9.0740 (+5.53%) at 28,672 tokens, but
   its decode run failed under Track E contention and it saves only 1,164
   MB/token (global 8 -> 6, SWA 40 -> 30), so its ceiling is ~40.5 tok/s.
   Global-only saves twice the KV at similar PPL and is the chosen path.
6. **The clean ub128 500K run still does not complete.** It prefilled
   **251,904 / 500,010 tokens (50.4%)** in **34,846 s (9.68 h)** at **7.24
   tok/s**, then lost the Vulkan device with memory flat for the preceding
   seven hours: 9,174.0 MiB adapter dedicated (1,066 MiB headroom), 1,412.4
   MiB shared, 2,200.5 MiB available RAM, page file 2,983 MiB (before 3,478;
   delta -496 MiB). No memory creep and no host-RAM pressure. The failure is
   a GPU driver/device hang, not an allocation failure. The late-context
   prefill projection is **~30.6 h to 500K**, at or over the 1,800-minute
   watchdog ceiling, so even a hang-free run was not comfortably deadline-
   safe. No completion, no decode measurement, no 40/50 claim.

## What was changed

The loop is `6 prelude + 3x12 core + 6 postlude`; the core layers 6-17 are
visited three times. The stock cache allocates one KV/conv slot per visit
(48). The patch maps a later core visit to the pass-0 slot and makes the
attention read-only for that visit:

- `inkling2-loop.cpp`: `visit_slot[pass][layer]`, `slot()`, `shared_slot()`,
  `conv_store_last()`. `hparams.n_layer_all` is the number of distinct slots,
  not the number of visits. The physical-layer expansion of extra slots uses
  `slot_phys`.
- `inkling2.cpp`: `build_layer(il, ip, ..., kv_read_only, conv_store_post)`.
  For a shared visit it does not build the K/V projections or convolutions;
  `build_attn(..., k_cur = nullptr, v_cur = nullptr, ...)` reads the pass-0
  K/V from the cache (the existing optional-K/V path in `llama-graph.cpp`).
  Q, R, the learned relative bias, the sinks and the FFN still run every pass.
  The pass-0 conv state is shared: `convolve(..., store)` skips the
  attn-post/FFN-post stores on all but the last visit of a shared slot, so the
  shared conv history is written once per token and every visit reads the
  previous token's state.
- `INKLING_KV_SHARE` selects the variant: `none` (48 slots, bit-identical to
  stock), `all` (24), `swa` (44), `global` (44), `pass1` (36).

Only the global core layers 11 and 17 are shared in the chosen mode. The
prelude/postlude global layers 5 and 23 are never shared. The 20 SWA physical
layers keep all 40 visits. Positions and masks are unchanged: the pass-0 K/V
is written at the normal positions and later passes read the same cache with
the same mask.

Runtime log, global mode, 4K context:

```
inkling2_loop: 3 passes, 44 cache slots, share mode 3 (global)
llama_kv_cache: size = 20.25 MiB (4608 cells, 4 layers), K 10.12, V 10.12
llama_kv_cache: size = 56.25 MiB (1280 cells, 40 layers), K 28.12, V 28.12
```

Baseline, same context:

```
inkling2_loop: 3 passes, 48 cache slots, share mode 0 (none)
llama_kv_cache: size = 40.50 MiB (4608 cells, 8 layers), K 20.25, V 20.25
llama_kv_cache: size = 56.25 MiB (1280 cells, 40 layers), K 28.12, V 28.12
```

## Quality

`llama-perplexity`, fixed War and Peace text, q4_0 K/V, all-GPU (`-ngl 99
--n-cpu-moe 0`), 4K context, non-overlapping chunks. Baseline and patched
binaries are built from the same tree; mode `none` reproduces the stock PPL
exactly (9.3410 / 8.3848).

| Eval | Mode | PPL | delta |
|---|---|---:|---:|
| 4,096 tok | none | 9.3410 +/- 0.4936 | - |
| 4,096 tok | **global** | **9.9156 +/- 0.5260** | **+6.15%** |
| 4,096 tok | pass1 | 9.8647 | +5.61% |
| 4,096 tok | swa | 11.3853 | +21.9% |
| 4,096 tok | all | 14.4135 | +54.3% |
| 16,384 tok | none | 8.3848 +/- 0.2187 | - |
| 16,384 tok | **global** | **8.9100 +/- 0.2365** | **+6.27%** |
| 16,384 tok | pass1 | 8.8676 | +5.76% |
| 16,384 tok | swa | 10.1929 | +21.6% |
| 16,384 tok | all | 13.2119 | +57.6% |
| 28,672 tok | none | 8.5989 | - |
| 28,672 tok | **global** | **9.1488** | **+6.39%** |
| 28,672 tok | pass1 | 9.0740 | +5.53% |

The `28,672 tok` row is 7 full 4K chunks from `fixtures/prompt-32k.txt`; the
perplexity tool reports the number of chunks it can evaluate, not the requested
`--chunks 8`.

**32K-context PPL was not measurable.** `llama-perplexity` aborts with
`std::bad_alloc` after tokenization for `-c 16384` and `-c 32768` with this
model, on both the stock b12810 binary and the patched binary, with `-b 2048
-ub 256` and `-b 512 -ub 128`. This is a tool/graph allocation limit, not the
patch. The 32K-context evidence is therefore a server run: 32,554 prompt
tokens, 128 generated tokens, both greedy and temp 1.0.

## Speed and KV at 32K

`llama-server`, `-c 36864 -b 2048 -ub 256`, `-ngl 99 --n-cpu-moe 0`,
q4_0 K/V, flash attention, one 32,554-token prompt, 128 tokens.

| Mode | slots | global layers | global KV | SWA KV | total KV | prefill tok/s | decode tok/s | temp 1.0 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 48 | 8 | 324.00 MiB | 56.25 | 380.25 | 66.78 | 30.44 | 29.46 |
| **global** | **44** | **4** | **162.00** | **56.25** | **218.25** | **67.72** | **31.14** | **30.16** |

Decode +2.30%, prefill +1.41% (prefill is within noise). The small 32K speed
gain is expected: halving 32K global KV saves 162 MiB/token, about 0.59 ms at
255 GB/s, on a 32.1 ms token. The same change saves 2,304 MB/token at 500K.

KV at other contexts (same cache geometry):

| Context | Mode | global KV | SWA KV | total | saved |
|---:|---|---:|---:|---:|---:|
| 4,608 | none | 40.50 MiB | 56.25 | 96.75 | - |
| 4,608 | global | 20.25 | 56.25 | 76.50 | 20.25 |
| 36,864 | none | 324.00 | 56.25 | 380.25 | - |
| 36,864 | global | 162.00 | 56.25 | 218.25 | 162.00 |
| 500K (model) | none | 4,608.0 MB | 47.2 | 4,655.2 | - |
| 500K (model) | global | 2,304.0 | 47.2 | 2,351.2 | 2,304.0 |

## Coherence at 32K, temp 1.0

Global, greedy: "The user wants a detailed, accurate summary of the provided
War and Peace EBook excerpt. I need to include main characters, setting, and
central events... The excerpt is from Leo Tolstoy's War and Peace, Book One:
1805, Chapters I-XV. It covers Anna Pavlovna Scherer's reception in July 1805,
Prince Vasili Kuragin, his daughter Helene, Princess Bolkonskaya (Lise),
Prince Andrew Bolkonski, Prince Hippoly..."

Global, temp 1.0: "The user wants a detailed, accurate summary of the Leo
Tolstoy War and Napoleon War and War chapters: 1805 CHAPTERS I-XII, CHAPTER
XV. Actually the provided text covers: - CHAPTER I: Anna Pavlovna Scherer's
reception; Prince Vasili Kuragin Anatole, the Empress, etc. - CHAPTER II:
Anna Pavlovna's drawing room soiree; Princess Bolkonskaya, the vicomte..."
Coherent with a small local repetition ("War and Napoleon War and War") that
does not destroy the answer. The baseline temp 1.0 output is cleaner but the
gate is coherence, not identity.

## 500K allocation

`-c 500512 -b 2048 -ub 256`, q4_0 K/V, global mode. Allocation only; the
server becomes healthy and is stopped before prefill. Baseline numbers are
from the handoff matrix.

| ncmoe | KV MiB | compute MiB (dev/host) | splits | adapter dedicated | adapter shared | available RAM |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 2,256.75 | 1,195.71 / 739.89 | 14 | 9,757.5 | 1,851.7 | 2,308.9 |
| **8** | **2,256.75** | **1,362.77 / 739.89** | **26** | **9,509.4** | **1,851.0** | **2,463.6** |
| 10 | 2,256.75 | 2,081.64 / 739.89 | 38 | 6,214.5 | 5,078.7 | 1,144.0 |
| 12 | 2,256.75 | 2,729.64 / 739.89 | 50 | 9,717.3 | 1,575.9 | 4,215.0 |

Baseline stock ncmoe6 at 500K: KV 4,491, compute 1,196, adapter 9,488, shared
4,377, available 155 MiB at the 17.6% failure. Global ncmoe8 keeps the same
class of compute but removes 2,234 MiB of KV and 2,526 MiB of shared memory;
adapter dedicated is 731 MiB under the 10,240 MiB card and host RAM has
2.46 GB free at load. ncmoe8 was chosen for the cold run.

ncmoe10 shows the shared-memory failure mode (5,079 MiB shared, 1,144 MiB
available) even though dedicated is low. ncmoe12 leaves 4,215 MiB available
but 523 MiB of dedicated headroom, less than ncmoe8.

## 500K cold run

### Attempt 1: ncmoe8, ub256 (failed at 24.6%)

Launched 2026-11-28 01:27 local as `xkv-cold-500k-global-ncmoe8` via
`scripts/run-cold.ps1` with `-Server build/llama-b12810-xkv/build-vulkan/bin/
llama-server.exe -KvShare global -Ncmoe 8 -Ctx 500512 -UBatch 256 -NPredict 256
-DeadlineMinutes 1800 -StallMinutes 15 -PagefileGrowthMiB 512`.

It prefilled **122,880 / 500,010 tokens (24.6%)** in **10,765.06 s
(2.99 h)** at **11.41 tok/s cumulative** (the last 2,048 tokens ran at
7.47 tok/s), then failed:

```
184.17.107.629 E ggml_vulkan: device lost on Vulkan0
184.17.110.821 E srv  update_slots: decode() failed: vk::Queue::submit: ErrorDeviceLost
```

Memory at failure (`counters.csv`, 04:31:51):

| Metric | Value |
|---|---:|
| GPU adapter dedicated | 9,996.7 MB (9,533 MiB of 10,240) |
| GPU adapter shared | 1,940.9 MB (1,851 MiB) |
| Available RAM | 6,008 MB |
| llama-server private bytes | 11,719 MB |
| Page file | 3,076 MiB (before: 3,115; no growth) |

This is **not** the baseline host-RAM failure. The stock ncmoe14 run failed at
88,064 tokens (17.6%) with 4,120 MiB shared, 155 MiB available RAM, and
53,171 hard faults/s. The global-share run reached **+34,816 tokens (+39.5%
progress)**, was faster at the failure point (11.41 vs 10.36 tok/s), and had
6.0 GB of host RAM free. It lost the Vulkan device with dedicated memory
within ~700 MiB of the card limit. The failure is a GPU-side device loss, not
a KV-allocation or host-swap failure.

Attempt 1 is a **partial** result: 24.6% of the cold prompt, no completion, no
decode measurement, no 40/50 claim.

### Attempts 2-4: ncmoe8, ub128 (contention, not results)

A smaller ubatch shrinks the compute buffer and buys dedicated headroom at the
same KV. Allocation only, `-c 500512`:

| Config | KV MiB | compute dev/host | adapter ded | adapter shared | avail RAM |
|---|---:|---:|---:|---:|---:|
| ub256 | 2,256.75 | 1,362.77 / 739.89 | 9,509.4 | 1,851.0 | 2,463.6 |
| **ub128** | **2,256.75** | **944.70 / 369.94** | **9,091.0** | **1,412.5** | **2,040.7** |

The 418 MiB smaller compute buffer moves dedicated from 9,509 to 9,091 MiB,
leaving 1,149 MiB below the 10,240 MiB card.

The first ub128 launch (tag `xkv-cold-500k-global-ncmoe8-ub128`, 04:33) was
killed at 04:34:32 by a concurrent `llama-perplexity` from another track
(`build/llama-b12810-xkvp`, started one second after launch). The client saw
`Unable to read data from the transport connection`; the server log ends at
graph reallocation with no model error. This is a shared-GPU contention
failure, not a result. It is preserved, not counted.

Attempt 3 (`xkv-cold-500k-global-ncmoe8-ub128b`) relaunched at 04:37 after the
GPU was clear, but a second concurrent `llama-perplexity` from the same other
track started during load; the server never became healthy. Also a contention
failure, also preserved and not counted.

Attempt 4 (`xkv-cold-500k-global-ncmoe8-ub128c`) launched at 04:52 after the
other track's precision series finished and its `done` marker was written, but
a concurrent 1-chunk `llama-perplexity` started at 04:52:47 and closed the
connection during load. Same contention failure, preserved. The directory was
archived as `xkv-cold-500k-global-ncmoe8-ub128c-contended` before attempt 5.

### Attempt 5: ncmoe8, ub128, clean (failed at 50.4%)

Launched 2026-11-28 04:58:59 as `xkv-cold-500k-global-ncmoe8-ub128c`
(port 8133, PID 15056) after the other track's PPL series and its
cache-geometry follow-up had finished. The GPU was idle before launch. The only
overlap was a 0.36 s q6_K metadata load rejection at 05:00:06 that failed
hyperparameter validation before allocating weights, so it was not a
competing GPU job.

It prefilled **251,904 / 500,010 tokens (50.4%)** in **34,846 s (9.68 h)**
at **7.24 tok/s cumulative** (the last 2,048 tokens ran at **4.29 tok/s**),
then failed:

```
580.29.152.821 I sched_graph_realloc: graph reallocation: nodes = 10847 (changed = 0), splits = 26, n_same = 984, n_diff = 0
581.01.204.412 E ggml_vulkan: device fault on Vulkan0: No fault detected
581.01.204.419 E ggml_vulkan: device lost on Vulkan0
581.01.206.629 E srv  update_slots: decode() failed: vk::Queue::submit: ErrorDeviceLost
```

Memory was flat for the last seven hours (`counters.csv`, 07:24 -> 14:39;
14:39:57 sample shown):

| Metric | At failure |
|---|---:|
| GPU adapter dedicated | **9,174.0 MiB** (flat from 07:24; 1,066 MiB below card) |
| GPU adapter shared | 1,412.4 MiB |
| Available RAM | 2,200.5 MiB |
| llama-server private bytes | 10,398.2 MiB |
| Page file | 2,983 MiB (18.21%; before 3,478; delta **-496 MiB**) |

There was no memory creep, no shared-memory spike, no page-file growth, and no
host-RAM pressure. The device was lost after a routine graph reallocation with
1,066 MiB of dedicated headroom and 2.2 GiB of RAM free. This is a GPU
driver/device hang, not an allocation failure. It reached **+129,024 tokens
(+25.8 points, 2.05x the ub256 progress)** beyond the ub256 failure and
**2.86x the old 88,064 stock wall**.

Prefill decayed from 13.38 tok/s at 122,880 tokens (9,186.63 s) to 9.10 at
184,320 and 7.24 at 251,904. The last 63 chunks fit a late linear marginal of
about 4.29 tok/s at 250K and project **500K at ~30.6 h**, at or just over the
1,800-minute (30 h) watchdog ceiling; a full quadratic fit over all chunks
gives 35-36 h. Either way, a hang-free run was not comfortably deadline-safe.

### Pivot allocation: ub64/ncmoe8 vs ub128/ncmoe10

Measured at `-c 500512 -b 2048`, q4_0 K/V, global share, same private build:

| Config | KV MiB | compute dev/host | splits | adapter ded | adapter shared | avail min | ded headroom |
|---|---:|---:|---:|---:|---:|---:|---:|
| ub128/ncmoe8 (attempt 5) | 2,256.75 | 944.70 / 369.94 | 26 | 9,091.0 | 1,412.5 | 2,040.7 | 1,149.0 |
| **ub64/ncmoe8** | **2,256.75** | **755.92 / 184.97** | **26** | **9,098.3** | **1,038.6** | **3,112.5** | **1,125.7** |
| ub128/ncmoe10 | 2,256.75 | 1,663.58 / 369.94 | 38 | 9,316.7 | 1,186.6 | 3,569.4 | 907.3 |

The old ncmoe10 row in the 500K allocation table (6,214.5 dedicated, 5,078.7
shared, 1,144 available) was the **stock** matrix, not global share. With
global KV the 10-layer CPU placement builds a 1,663.58 MiB compute buffer and
38 splits, so dedicated rises to 9,316.7 MiB and the stock spill disappears.
ncmoe10 therefore has **less** dedicated headroom than ncmoe8, not more.

ub64/ncmoe8 keeps dedicated essentially unchanged (9,098.3 vs 9,091.0 MiB)
but removes 374 MiB of shared GPU memory and frees 1,072 MiB more RAM than the
failed run; total GPU-visible memory is 10,137 vs 10,586 MiB. It is the pivot
with the most effective headroom.

**Measured pivot cost.** A clean ub64 probe (10,240 tokens, no competing job)
ran at **22.24 tok/s** versus **27.20 tok/s** for ub128 at the same token
count, **-18.2%**; the penalty is 17.2-18.3% at every 2K checkpoint. At that
factor the ~30.6 h ub128 projection becomes **~37 h**, well past the
1,800-minute ceiling. The probe was stopped after 10,240 tokens by operator
decision, not by a model fault, because no outcome can produce a 500K
completion inside the approved budget. It remains a valid device-stability
probe but is not a completion path. ub128/ncmoe10 keeps the ub128 ubatch and
speed but has less dedicated headroom (9,316.7 MiB), so it is not a better
completion path either.

### Final 500K status

**No end-to-end 500K completion.** The cleanest attempt is attempt 5:
**251,904 / 500,010 tokens (50.4%)** in 34,846 s at 7.24 tok/s, then
`vk::Queue::submit: ErrorDeviceLost` with flat memory. The shortfall is
**248,106 tokens (49.6%)**. The failure is GPU-side and time-based, not a
KV-allocation or host-swap failure: dedicated was 9,174 MiB of 10,240, shared
1,412 MiB, available RAM 2.2 GiB, and page file shrank by 496 MiB over the
run. The ub64 pivot was launched and measured, then stopped at 10,240 tokens
because it is 18.2% slower and projects ~37 h, far past the 1,800-minute
ceiling; no memory pivot adds meaningful dedicated headroom, and the prefill
curve alone is at/over the budget. The next step is a resumable/checkpointed
prefill or an operator deadline decision, not another memory placement.

Do not claim 500K success or 40/50 tok/s from the allocation, the 32K run, the
ub256 24.6% partial, or the ub128 50.4% partial. The only accepted 500K claim
is the end-to-end request result.

## Reproduction

```powershell
# build (private tree)
cmake -S build/llama-b12810-xkv -B build/llama-b12810-xkv/build-vulkan -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON `
  -DGGML_BUILD_EXAMPLES=OFF -DGGML_BUILD_TESTS=OFF `
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF `
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF `
  -DVulkan_INCLUDE_DIR=C:/msys64/ucrt64/include `
  -DVulkan_LIBRARY=C:/msys64/ucrt64/lib/libvulkan-1.dll.a `
  -DVulkan_GLSLC_EXECUTABLE=C:/msys64/ucrt64/bin/glslc.exe
cmake --build build/llama-b12810-xkv/build-vulkan --target llama-perplexity llama-server -j 12

# quality
$env:INKLING_KV_SHARE = 'global'
build/llama-b12810-xkv/build-vulkan/bin/llama-perplexity.exe `
  -m models/Inkling-2-Mini-UD-IQ2_XXS.gguf -f fixtures/prompt-32k.txt `
  -c 4096 -b 2048 -ub 256 -ngl 99 --n-cpu-moe 0 -fa on `
  -ctk q4_0 -ctv q4_0 --chunks 4

# 32K server run
pwsh -File scripts/xkv-run.ps1 -Tag xkv-32k-global -Fixture prompt-32k.txt `
  -KvShare global -Ctx 36864 -Ncmoe 0 -NPredict 128 -Port 8111
```

## Raw results

- `results/raw/xkv-smoke-{none,all,swa,global,pass1}/`: 4,096-token PPL.
- `results/raw/xkv-ppl-4k-16k-{none,all,swa,global,pass1}/`: 16,384-token PPL.
- `results/raw/xkv-ppl-4k-32k-{none,global,pass1}/`: 28,672-token PPL.
- `results/raw/xkv-slots-{none,global}*`: 4K cache geometry logs.
- `results/raw/cross-pass-kv/xkv-32k-{none,global}/`: server argv, stderr,
  load/done, greedy and temp-1.0 outputs.
- `results/raw/xkv-alloc-500k-global-ncmoe{6,8,10,12}/`: allocation logs.
- `results/raw/xkv-cold-500k-global-ncmoe8/`: 500K cold run.
