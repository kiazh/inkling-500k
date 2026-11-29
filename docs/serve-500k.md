# serve-500k: persistent 500K Q&A with a 4 GiB GPU expert bank

Status: 2026-11-29. **Measured.** Two decode paths are in the binary:
the original one-call split-K attention (**3.13 tok/s**, 320 ms/token) and the
new reduction-free two-pass attention (**4.05 tok/s**, 236 ms/token, p50
236 ms). The M6 baseline is 0.218 tok/s. Device 8.31 GB, expert cache 11.0-16.6
MB/token greedily, top-8 grouping on the GPU (0.9-1.0 ms record/token).
The two-pass attention gate is **44.8 ms/token vs 40** (pass A 1.32, pass B
4.28; V sum 3.78). The 25 tok/s end-to-end gate is **not met**; the attention is
no longer the majority, the 48-visit graph is ~190 ms. No 50 claim.

## Two-pass attention (Task 1)

Replaces the per-key subgroupClusteredAdd with:
- **Pass A** ttn_scores.comp: one thread per (kv head, key), 3 Q-head scores
  per 80 B q4 key, bias and tau included. 48.1 MB score buffer. **1.32 ms**.
- **Pass B1** ttn_stats.comp: one 256-thread WG per (head, 2048-key block),
  block max/sumexp partials. **0.32 ms**. Reduce ttn_stats_reduce.comp
  (sink included) **0.09 ms**.
- **Pass B3** ttn_vsum.comp: one 128-thread WG per (2 kv heads, 8192-key
  chunk), 2 dims per thread; 512 weights staged in shared; q4 V read once per
  kv head. **3.78 ms** (best of the 1/2/4-dim variants: 5.07 / 3.78 / 3.88).
  Reduce ttn_vsum_reduce.comp **0.10 ms**.
- One visit **5.60 ms**, **8 visits 44.8 ms/token**.
- Correctness at 16K on the real c0 checkpoint: **fast2 vs fast1 max_abs
  5.186e-5, cos 1.000000000**; fast1 vs slow 6.89e-5. Both above the >=0.99999
  gate.

The remaining 4.8 ms over the gate is the V sum (3.78 ms at 85 GB/s; 320 MB of
q4 V per visit). The next representations are a sparse/top-k V sum (the
softmax is concentrated) or a V layout that issues one load per dim, then a
fused score+V pass. The end-to-end 236 ms token is now ~190 ms visit graph +
~45 ms attention; Task 2 (visit fusion) is the larger lever.

## Measured

| run | context | tokens | tok/s | p50 | device | cold | coherence |
|---|---:|---:|---:|---:|---:|---:|---|
| M6 baseline `run71` | 499,995 | 256 | 0.218 | 4,537 ms | 3.96 GB | 920 MB/tok | War and Peace prose, drifts |
| M6 baseline (128K) | 128K | 256 | 0.413 | - | 3.96 GB | - | - |
| **serve-500k greedy** | 499,995 | 256 | **3.13** | 319 ms | **8.27 GB** | **11.0-16.6 MB/tok** | q_author starts `Leo Tolstoy.`, then loops |
| **serve-500k sampled** | 499,995 | 256 | **2.99** | 324 ms | 8.27 GB | 60.7 MB/tok | correct author sentence, then invented Q&A |
| **serve-500k sampled** | 114,688 | 128 | **4.38** | 218 ms | 8.27 GB | 73.5 MB/tok | coherent War and Peace detail |

The 114,688 run uses the `c7` checkpoint (7 x 16K); it is the closest measured
point to the 128K step-1 gate. It is **10.6x** the 0.413 tok/s M6 128K baseline.

### What is in the binary

1. **graph48's one-command-buffer fast attention, ported to the checkpoint
   state.** `attn_fast` (split-K q4, 4 clusters) + `attn_fast_combine` replace
   the one-query prefill kernel for the 8 global visits. A/B on the real 16K
   `c0` checkpoint: slow repeat cos 1.000000000; **fast vs slow max_abs
   6.890e-5, cos 1.000000000** (slow#1 256.8 ms, slow#2 233.0 ms, fast 185.5 ms
   on a cold bank). The check runs before the 500K checkpoint is loaded; a
   mismatch falls back to `attn_prefill_1`.
2. **Top-8 grouping on the GPU.** `slot_lookup.comp` maps the router ids to
   slots and updates the LRU; `expert_gather.comp` copies only misses; the
   existing dynamic GEMV kernels read `slots[e]`. The host records the whole
   token in **0.9-1.0 ms** and does no router download. The 48 visits + head are
   one command buffer, one submit per token (two command buffers ping-pong so
   the next recording overlaps the current GPU work).
3. **4 GiB hot-expert bank.** 3.35 GB pin (from the MCT1 trace plan) + 16 LRU
   tail slots/layer = 4.29 GB; unpinned experts live in a 4.21 GB host-visible
   store. Greedy 500K: **102,572 hits / 1,876 misses / 1,876 evictions**,
   4,542 MB cold over 257 tokens = **16.64 MB/token**; the three questions are 11.43, 11.05 and 16.64 MB/token, all under the 25 MB gate.
   The sampled trajectory explores more experts: 97,483 / 6,965, 60.7 MB/token.
   `dmoe` from the dynamic FFN matches the validated prefill_gemm/scatter path
   on the same layer-23 input to **cos 1.000000000, max_abs 3.8e-6**.

### The wall

The per-token wall is 317-325 ms, of which the attention is ~260 ms. The
`attn_fast` kernel was measured at **17.7-21.1 GB/s** at 4K (decode-opt.md) and
does not improve with context; 8 global visits read ~5.1 GB and cost ~260 ms at
500K. It is **one subgroupClusteredAdd per key** (96M reductions/token), not
bandwidth-bound. The remaining ~60 ms is the exact 48-slot visit graph
(norms/conv/control/FFN/post), which graph48 fuses to a ~20 ms token at 4K.
The 25 tok/s gate needs ~20 ms attention (255 GB/s, reduction-free) **and** a
~20 ms non-attention token. Neither is in this binary.

The cache plan is a second, smaller gap: 16.6 MB/token on the greedy path but
60.7 MB on the sampled path, because the pin was derived from a 32K trace and
the 500K sampled routing is more diverse. The 4 GiB LRU-only policy measured
22.6 MB/token in replay; a plan calibrated from the real 500K prefill router
would close this gap.

## Gate

| axis | target | measured | verdict |
|---|---:|---:|---|
| decode at 499,995 | >=25 tok/s | 3.13 | **FAIL** |
| device-local | <=9.5 GB | 8.27 | PASS |
| cold bytes/token | <=25 MB | 11.0-16.6 greedy / 60.7 sampled | PASS greedy, FAIL sampled |
| 256 coherent tokens | coherent | `Leo Tolstoy.` then repetition | **partial** |

The speed failure is diagnosed, not a mystery: the attention kernel's
per-key cluster reduction. The next build is a reduction-free two-pass
attention (score pass with one thread per key, softmax stats, V pass) plus the
graph48 visit fusions; those are the two levers that move 3.13 toward 25.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\slot_lookup.comp -o shaders\slot_lookup.spv
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O shaders\expert_gather.comp -o shaders\expert_gather.spv
cargo build --release --bin serve-500k --target-dir target-serve
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --questions ..\fixtures\serve-500k-questions.tsv `
  --plan ..\fixtures\serve-500k-expert-plan.txt --decode 256 --temp 0.7 --top-p 0.9
```

Offline checks: `--test-cache` (slot map, LRU, host gather; PASS), `--ref-16k`
(validated prefill_gemm path vs dynamic FFN), and `--check-only` (16K fast-vs-
slow attention). Raw logs: `results/raw/serve-500k/run70b-*` (greedy),
`run70c-*` (sampled), `run70d-114k*`, `dump-acts*.txt`, `ref16k.*`,
`check16k-*`, `attn16-*`, `transcript-fixed.txt`, `transcript-sampled.txt`,
`transcript-114k.txt`.
