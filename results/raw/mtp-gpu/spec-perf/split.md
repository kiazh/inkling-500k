# DSpark draft propose cost, Q8_0 vs Q4_K_M (2026-12-04)

All [M] unless marked [P]. RX 6700 10 GB, llama.cpp b12810 Vulkan, target
Inkling-2-Mini-UD-IQ2_XXS (7.90 GB), 4608 ctx, greedy, `--spec-draft-n-max 3`,
`-ngld 99`, 128 predicted tokens, 52 draft calls.

## Clean timings (`dur(b,g,a)` from `common_specu`)

| draft | file GB | draft dur ms | per call ms | decode tok/s | p95 ms |
|---|---:|---:|---:|---:|---:|
| Q8_0 + BF16 fold | 0.47 | 1083.292 / 52 | **20.83** | 30.54 | 81 |
| Q4_K_M | 0.21 | 475.244 / 52 | **9.14** | 33.90 | 72.1 |

- Q4 file: 204.23 MiB, 4.6492 bpw (llama-quantize log `quantize-q4.log`).
- Acceptance unchanged on the 128-token screen: 75/155, mean len 2.44,
  per-pos (0.712, 0.442, 0.288) Q4 vs (0.692, 0.442, 0.308) Q8.
- Gate `propose <= 10 ms` is **GREEN** via the Q4 pack (not a fused kernel).

## Why Q8 is 11.7 ms slower, not 2.4 ms

Byte model (n_max=3, 4 block rows; shared target head read once):
- Q8: file 503 MB + head 246 MB = 749 MB -> 5.63 ms at 133 GB/s.
- Q4: file 214 MB + head 246 MB = 460 MB -> 3.46 ms at 133 GB/s.
The byte delta is only ~2.2 ms. Under the perf logger both drafts run at
~24 ms/call (Q8 1247.580/52, Q4 1254.353/52): the logger serializes and
removes the difference. The clean 11.7 ms gap is therefore a **VRAM-fit
cliff** (7.90 target + 0.47 draft + KV/compute vs 10.2 GB free), not a fold
byte effect. [M]

## Per-dispatch count and split (GGML_VK_PERF_LOGGER, Q4 steady block)

One draft graph = **213 dispatches**, 16.57 ms sum (logger serialized;
clean wall 9.14 ms). Top lines:

| ms | n | op |
|---:|---:|---|
| 6.95 | 1 | MUL_MAT_VEC iq4_xs m=201024 n=4 k=2304 (shared target head) |
| 2.43 | 6 | MUL_MAT_VEC q4_K m=9216 n=4 k=2304 (FFN gate/up) |
| 1.96 | 3 | ARGMAX (200058) |
| 1.75 | 3 | FLASH_ATTN_EXT (1 full 4096 + 2 SWA 1536) |
| 0.68 | 3 | MUL_MAT_ADD MUL_MAT_VEC q4_K m=200058 n=1 k=256 (Markov fold) |
| 0.48+0.39+0.30+0.27+0.18+0.07 | 13 | remaining dense-layer matmuls |
| 0.14+0.09+0.02+... | 80 | CONCAT/CONT/CPY/ADD/SCALE/GET_ROWS tiny ops |

Shares: **head 42%, MTP layers 25%, ARGMAX 12%, attention 11%, fold 4-6%**.
Scaled to the clean 9.14 ms [P]: head 3.8, layers 2.3, ARGMAX 1.2, attn 1.0,
fold 0.4-0.7, misc 0.6.

The fold is only 3 matvecs (86 MB) at n_max=3 and is not the dominant term;
the shared 246 MB head is. Dispatch overhead at 1.23 us x 213 = 0.26 ms, so
megakernel fusion alone cannot reach 7 ms.

## Path to 7 ms [P]

1. Two-stage ARGMAX + sampling fused into the fold epilogue: 1.2 -> 0.2 ms.
   Also the place to implement T=0.6 draft sampling (current path has 3
   ARGMAX, i.e. greedy drafts).
2. Persistent fold kernel: keep each CTA's 256-wide row tile in LDS across
   the 3 Markov steps: 0.7 -> 0.3 ms.
3. Fuse the 3 dense layers / fix the q4_K GEMV occupancy: -0.5-0.8 ms.
4. Head batching with the verify graph (one 7-row read instead of 4+3) or a
   tree/lookahead: -2 ms, stretch.

1+2+3 = 6.8-7.3 ms. The Q8_0 layer kernels are faster than q4_K on this GPU
(1.71 vs 2.43 ms FFN), so a mixed pack (Q8 layers, Q4 fold) is the next
kernel experiment if VRAM allows.
