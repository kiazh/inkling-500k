# Prefill arena and expert streaming for the chunked 500K engine

Status: **CPU-only design, 2026-11-28.** This is a byte budget and a streaming
schedule for a 16K-token chunk at 500K context. No GPU job was run for this
document. It is not an end-to-end 500K result and it makes **no 40/50 tok/s
claim**. The measured anchors are `docs/prefill-chunk.md`,
`docs/prefill-chain.md`, `docs/prefill-gemm.md`, `docs/prefill-attn.md` and
`MASTER-HANDOFF.md` 0g.

The budget tool is `rust-engine/src/bin/prefill-plan.rs`. It reads the real
GGUF tensor table, applies the engine's repack layouts, and prints every number
below. It uses std only and does not initialize Vulkan:

```powershell
cd rust-engine
cargo build --release --bin prefill-plan
.\target\release\prefill-plan.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
```

Cargo auto-discovers `src/bin/prefill-plan.rs`; no Cargo.toml edit is needed. A
standalone build also works because the tool is std-only:

```powershell
rustc --edition 2021 -O src\bin\prefill-plan.rs -o target\prefill-plan.exe
```

Units: MiB = 2^20 B, GiB = 2^30 B, GB = 10^9 B. "4.4 GB" is treated as a
**4,400 MiB arena cap** (4,613,734,400 B). The resident weights are 4,399,884,800 B
= **4.400 GB decimal**; the 153.4 MiB of staging rings fit inside the 4,400 MiB
cap. If "4.4 GB" is read strictly as 4.4e9 B, the resident weights alone fill it
and the 153.4 MiB of rings must be budgeted as device workspace; the total device
demand below is unchanged. The tool uses the 4,400 MiB cap.

**Scope:** the 4.4 GB is the **weight/streaming arena**, not the whole 500K
working set. KV (2.44 GiB) and the chunk states/tile scratch (0.8 GiB) are
separate pools. Forcing all three into one 4.4 GB pool would be
**3,291.1 MiB short** (7,691.1 - 4,400.0); the design does not do that. The full
device demand is 7,691.1 MiB, under the 9,431 MiB ceiling.

## TL;DR

- **Arena:** 4,400 MiB. Resident dense weights plus core experts 7-17 are
  **4,196.1 MiB**; the 2 x 8-expert stream ring is 49.4 MiB, the checkpoint ring
  64 MiB, the head tile ring 32 MiB and alignment 8 MiB. Used **4,349.4 MiB**,
  slack **50.6 MiB**.
- **KV:** 4 shared global slots at 500,010 keys = **2,441.5 MiB**; 40 SWA slots
  at 1,024 keys = **50.0 MiB**; conv history for all 48 visits = **3.7 MiB**.
  KV+conv = **2,495.1 MiB**. The 4 global slots replace 8 global visits and save
  2,441.5 MiB.
- **Streaming:** prelude 0-5, layer 6 (three visits) and postlude 18-23 stream
  **4,201.9 MiB = 4.406 GB per chunk**. At 12.7 GB/s that is **346.9 ms**, which
  is 1.56% of the 22.27 s expert GEMM in the same chunk. A 2-deep 8-expert ring
  needs only 0.893 GB/s and has a 14.2x margin.
- **Device total:** 7,691.1 MiB (7.51 GiB), **1,739.9 MiB under** the 9,431 MiB
  (9.21 GiB) engine ceiling, 75.2% of the 10,224 MiB card. Zero shortfall for
  500K.
- **Old path:** the smallest measured llama.cpp global allocation, ncmoe8/ub64, needs
  **10,136.9 MiB**: 87.1 MiB under the raw card only because 1,038.6 MiB sits in
  shared host memory; it is **705.9 MiB over the 9,431 MiB engine ceiling**.
  Stock ncmoe14 needs **13,541 MiB**, **3,317 MiB over the card**. That is the
  capacity wall this arena removes.
- **Not measured:** the 48-visit order, the 4/8-expert grouped MoE at 16K, the
  stream ring, checkpoint resume, and any end-to-end chunk. No 40/50 claim.

## 1. Exact weight bytes: raw GGUF vs engine layout

The GGUF file is 8,486,237,632 B (7.90 GiB). The tensor data section is
**8,081.68 MiB**. The engine does not upload that raw layout: Q8_0, Q6_K, IQ1_S,
IQ2_XXS/XS/S and Q2_0 are repacked with an alignment pad, and BF16 sink/conv
projections become F32 on the device. The packed total is **8,401.53 MiB**, so
any VRAM budget must use the packed column, not the file bytes. Subtracting the
234.7 MiB token embedding gives 7.976 GiB, which matches the M10 repacked 7.97
GiB (gate/up 4.42 GB + down 3.14 GB + dense 0.75 GB + head 0.25 GB).

| Category | Raw MiB | Packed MiB | Repack |
|---|---:|---:|---:|
| Dense attention (24 layers) | 560.3 | 586.5 | +4.68% |
| Dense FFN/router (24 layers) | 28.3 | 28.3 | 0% |
| Loop control (12 core layers) | 108.4 | 108.4 | 0% |
| **Dense subtotal** | **697.0** | **723.2** | **+3.76%** |
| Core experts 6-17 (all) | 3,564.0 | 3,705.8 | +3.98% |
| Prelude experts 0-5 | 1,437.8 | 1,518.8 | +5.63% |
| Postlude experts 18-23 | 1,913.6 | 1,984.5 | +3.70% |
| **All experts** | **6,915.4** | **7,209.0** | **+4.25%** |
| Output head (IQ4_XS) | 234.7 | 234.7 | 0% |
| Token embedding (IQ4_XS) | 234.7 | 234.7 | 0% |

The dense subtotal includes all 24 layers' attention tensors, the per-layer
`ffn_norm`/`ffn_gate_inp`/`ffn_post_conv`/`ffn_res_query`/`exp_probs_b` tensors,
and the 12 core layers' `loop_*` F32 control tensors. The output head and token embedding are global and
are **not** in the resident set: the head streams through a 32 MiB tile ring once
per chunk, and the embedding is a CPU gather/dequant (0.11 s per 16K chunk in the
measured prototype).

Per-layer packed weights:

| blk | visits | attn | ffn | loop | experts | total |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 25.147 | 1.178 | 0.000 | 232.876 | 259.201 |
| 1 | 1 | 27.160 | 1.178 | 0.000 | 232.876 | 261.214 |
| 2 | 1 | 26.909 | 1.178 | 0.000 | 232.876 | 260.963 |
| 3 | 1 | 25.960 | 1.178 | 0.000 | 232.876 | 260.014 |
| 4 | 1 | 26.492 | 1.178 | 0.000 | 232.876 | 260.546 |
| 5 | 1 | 27.507 | 1.178 | 0.000 | 354.376 | 383.061 |
| 6 | 3 | 29.164 | 1.178 | 9.035 | 232.876 | 272.253 |
| 7 | 3 | 28.913 | 1.178 | 9.035 | 273.376 | 312.502 |
| 8 | 3 | 29.164 | 1.178 | 9.035 | 354.376 | 393.753 |
| 9 | 3 | 29.164 | 1.178 | 9.035 | 374.626 | 414.003 |
| 10 | 3 | 29.164 | 1.178 | 9.035 | 293.626 | 333.003 |
| 11 | 3 | 29.761 | 1.178 | 9.035 | 374.626 | 414.601 |
| 12 | 3 | 27.160 | 1.178 | 9.035 | 273.376 | 310.749 |
| 13 | 3 | 28.913 | 1.178 | 9.035 | 273.376 | 312.502 |
| 14 | 3 | 25.156 | 1.178 | 9.035 | 273.376 | 308.745 |
| 15 | 3 | 24.488 | 1.178 | 9.035 | 293.626 | 328.327 |
| 16 | 3 | 23.539 | 1.178 | 9.035 | 313.876 | 347.628 |
| 17 | 3 | 25.753 | 1.178 | 9.035 | 374.626 | 410.593 |
| 18 | 1 | 19.175 | 1.178 | 0.000 | 354.376 | 374.729 |
| 19 | 1 | 16.714 | 1.178 | 0.000 | 394.876 | 412.768 |
| 20 | 1 | 14.837 | 1.178 | 0.000 | 313.875 | 329.891 |
| 21 | 1 | 14.732 | 1.178 | 0.000 | 313.875 | 329.785 |
| 22 | 1 | 14.732 | 1.178 | 0.000 | 293.625 | 309.535 |
| 23 | 1 | 16.771 | 1.178 | 0.000 | 313.875 | 331.824 |

All values are MiB, engine-packed. The 48 visits are 0-5 once, 6-17 three times,
18-23 once.

## 2. The 4.4 GB arena

The arena is a single pre-allocated device allocation with fixed sub-buffers.
Nothing in it is reallocated per chunk; this is the property that the 251,904-token
llama.cpp run lost at the ~10 h graph reallocation.

| Pool | Bytes | MiB | % cap | Contents |
|---|---:|---:|---:|---|
| Dense attention | 614,960,640 | 586.472 | 13.33% | all 24 layers, packed |
| Dense FFN/router | 29,650,944 | 28.277 | 0.64% | 24 x 1.178 MiB |
| Loop control | 113,688,576 | 108.422 | 2.46% | 12 core layers x 9.035 |
| Core experts 7-17 | 3,641,584,640 | 3,472.886 | 78.93% | 128 experts x 11 layers |
| **Resident weights** | **4,399,884,800** | **4,196.057** | **95.36%** | **4.400 GB decimal** |
| Stream ring, 2 x 8 experts | 51,761,152 | 49.363 | 1.12% | 2 x 24.682 max group |
| Checkpoint ring | 67,108,864 | 64.000 | 1.45% | 2 global or 40 SWA payloads |
| Head tile ring | 33,554,432 | 32.000 | 0.73% | one 29.3 MiB tile, 8 passes |
| Alignment / reserve | 8,388,608 | 8.000 | 0.18% | 256 B sub-buffer alignment |
| **Arena used** | **4,560,697,856** | **4,349.420** | **98.85%** | |
| **Arena cap** | **4,613,734,400** | **4,400.000** | **100%** | |
| **Slack** | **53,036,544** | **50.580** | | |

### Why layer 6 streams and 7-17 are pinned

Pinning all core experts would make the resident set 4,428.9 MiB, which is
28.9 MiB over the 4,400 MiB cap before any ring. Exactly one core layer must
stream. Layer 6 has the smallest core expert set, **232.876 MiB**; its three
visits cost **698.6 MiB of PCIe per chunk (57.7 ms)**. Streaming layer 17 instead
would cost 3 x 374.6 = 1,123.9 MiB (88.5 ms), and streaming a prelude layer would
save less resident weight. Layer 6 is therefore the cheapest eviction.

Layer 6 could instead be parked in a 232.9 MiB chunk-local buffer using the
1,739.9 MiB device headroom, cutting the stream to 3,503.3 MiB/chunk (289.3 ms).
The plan keeps it streamed: the saved 57.7 ms/chunk is negligible, and the
headroom is reserved for the up-to-12 extra 144 MiB depth states and safety.

The pinned set is dense (all 24 layers) + core experts 7-17. The streamed set is
prelude 0-5, layer 6 x3, postlude 18-23. The output head is not resident; it is a
separate 234.655 MiB read, normally once at the end of the 500K prefill (or once
per chunk if per-chunk logits are required), through the 32 MiB ring. The token
embedding stays on the host.

## 3. KV: 48 visits, 44 cache slots (4 shared global + 40 SWA)

The engine layout is `[kv][max_keys][4 blocks][5 u32]` = **80 B per key per KV
head**, so K+V is **1,280 B per key**. This is the measured prefill-chunk layout,
not llama.cpp's compact 18 B/32-value block.

The 48 visits are 8 global + 40 SWA. Sharing the global visits 2:1 collapses the
8 global caches to 4, so the KV allocation is **44 cache slots**, not 48. Conv
and post-conv history is still budgeted for all **48 visits**, because each visit
has its own post state. This is the handoff 0g result "cache slots 48 -> 44";
the "4 shared global / 48" wording is read as 4 shared global KV slots within
the 48-visit schedule.

| Slot group | Slots | Keys/slot | Bytes | MiB |
|---|---:|---:|---:|---:|
| Shared global | 4 | 500,010 | 2,560,051,200 | 2,441.455 |
| SWA | 40 | 1,024 | 52,428,800 | 50.000 |
| **KV subtotal** | **44** | | **2,612,480,000** | **2,491.455** |
| Conv history | 48 | | 3,833,856 | 3.656 |
| **KV + conv** | **48** | | **2,616,313,856** | **2,495.111** |

- One global slot is 610.364 MiB; one SWA slot is 1.250 MiB.
- One conv-history slot is **79,872 B**: 3 rows each of K (1,024), V (1,024),
  attn post (2,304) and FFN post (2,304) F32. One slot per visit is
  3.656 MiB; if a shared global slot carries separate post-conv history for its
  second visit, add 0.42 MiB, covered by the 8 MiB alignment reserve.
- The 8 global visits (layers 5, 11, 17, 23, with 11/17 visited three times) are
  shared 2:1 to **4 slots**. Without sharing, 8 global slots + 40 SWA would be
  4,932.9 MiB of KV; sharing saves **2,441.5 MiB**.
- The engine KV alone is 234.7 MiB larger than the measured llama.cpp compact KV
  of 2,256.75 MiB at 500K (10.4%); with the 48 conv histories the state total is
  238.4 MiB larger. That is the price of the 80 B key format the prefill
  attention kernel consumes.

The four physical global layers are 5, 11, 17 and 23; layers 11 and 17 are
visited three times each but reuse one slot. The 48 visit count is unchanged; it
is the *cache* that drops from 48 to 44.

## 4. Activations, chunk state, checkpoint and workspace

The full device budget:

| Pool | Bytes | MiB | Notes |
|---|---:|---:|---|
| Weight arena | 4,613,734,400 | 4,400.000 | section 2, cap |
| KV slots | 2,612,480,000 | 2,491.455 | 4 global + 40 SWA (44 slots) |
| Conv state | 3,833,856 | 3.656 | 48 visits x 79,872 B |
| Chunk states | 754,974,720 | 720.000 | 5 x 16K x 2304 F32 |
| Tile scratch | 67,108,864 | 64.000 | M=256, section below |
| SWA window staging | 8,388,608 | 8.000 | 2 x 1.33 MiB blocks |
| Command/query workspace | 4,194,304 | 4.000 | push constants, timestamps, logits |
| **Device total** | **8,064,714,752** | **7,691.111** | **7.511 GiB** |
| Engine ceiling | 9,889,120,256 | 9,431.000 | 9.21 GiB |
| **Headroom** | **1,824,405,504** | **1,739.889** | **18.5% of ceiling** |

The device total uses 81.55% of the 9,431 MiB engine budget and 75.23% of the
10,224 MiB card. The remaining 793 MiB between the card and the engine budget is
the driver/desktop reserve.

### Chunk states: 720 MiB, five F32 buffers

The depth mix reads up to five states and produces up to three query outputs per
token. At 16K tokens the states cannot be tiled away because they span the chunk:

| Buffer | Bytes | MiB |
|---|---:|---:|
| `x0` (embedding + token norm anchor) | 150,994,944 | 144.000 |
| `prev` (running residual) | 150,994,944 | 144.000 |
| `y5`, `y11`, `y17` (block snapshots) | 452,984,832 | 432.000 |
| **Total** | **754,974,720** | **720.000** |

This is the x0/l5/l11/l17 depth-mix set carried by the 24-layer chain, plus the
running residual. It is F32; no q8 state compression is assumed. The per-tile
depth-mix output (3 queries x 256 tokens x 2304) is in the tile scratch, not here.
Five is the shader's maximum (`depth_mix_rows.comp` supports five states). If the
full 48-visit order needs a sixth state, add 144 MiB; the 1,739.9 MiB headroom
absorbs up to 12 more 144 MiB state buffers.

### Tile scratch: 64 MiB at M=256

The chunk is processed in 256-token tiles. Q, K/V and the projections are built
for the tile, K/V is appended to the slot, and attention for those 256 queries
runs over keys 0..tile_end. This is exactly the production M=256 attention shape
(876 ms for the last 256-query block at 500K, below the 4.9 TFLOP dispatch that
caused the TDR). It removes the 1.52 GB full-chunk activation set that the
current `prefill-chunk` prototype allocates.

| Scratch | MiB |
|---|---:|
| Norms (`dnorm`, `dnq`, `dnk`, `dnv`) | 9.000 |
| Depth-mix output (3 queries) | 6.750 |
| Q/gate/qc/attn/gated (5 x 3 MiB) | 15.000 |
| K/V/kc/vr (4 x 1 MiB) | 4.000 |
| R/Rclip (2 x 0.375) | 0.750 |
| O/post (2 x 2.25) | 4.500 |
| FFN (8.5 x 2.25) | 19.125 |
| Sink/dyn/small | 0.086 |
| Pad | 4.000 |
| **Total** | **64.000** |

The SWA path additionally uses a compact per-64-query window cache. The
production plan reuses one cache (2 x 8 heads x 1,088 keys x 80 B = 1.33 MiB)
per block, double-buffered in the 8 MiB staging pool. The prototype's 356 MiB
all-blocks window cache is not needed.

### Checkpoint

| Item | Bytes | MiB |
|---|---:|---:|
| One global slot payload | 640,092,672 | 610.440 |
| One SWA slot payload | 1,390,592 | 1.326 |
| Full host shadow (44 cache slots) | 2,615,994,368 | 2,494.807 |
| Append per 16K chunk | 139,829,248 | 133.352 |

The checkpoint is append-only for the 4 global slots and rolling for the 40 SWA
slots. Per chunk it writes **133.4 MiB** (4 x 20.08 MiB global append + 53.04 MiB
SWA refresh). At the measured 0.70-0.13 GB/s write rate that is **199.8-1,075.6
ms**; a full 2.44 GiB reload is **10.46 s** at 0.25 GB/s. The 64 MiB ring stages
either two global payloads (40.16 MiB) or all 40 SWA payloads (53.04 MiB), so the
append takes three passes and never allocates a new buffer.

The full 2.44 GiB host shadow lives on disk. Host RAM then stays near the 7.89 GiB
GGUF plus the 64 MiB ring; it does not need a second 2.44 GiB resident copy. A
device loss costs one chunk of compute (~4.4 min at the rates below), not the run.

## 5. Expert streaming schedule

### Resident vs streamed

| Set | MiB | Rule |
|---|---:|---|
| Dense, all 24 layers | 723.171 | always resident |
| Core experts 7-17 | 3,472.886 | always resident (3 visits each) |
| Prelude experts 0-5 | 1,518.756 | stream once per chunk |
| Layer 6 experts | 232.876 | stream three times per chunk (698.628) |
| Postlude experts 18-23 | 1,984.502 | stream once per chunk |
| Output head | 234.655 | stream at the end (or once/chunk for logits) through 32 MiB tiles |
| Token embedding | 234.655 | CPU gather/dequant |

Prefill is not decode caching. At 16K tokens and top-8, each of the 128 experts
sees ~1,024 tokens, so every expert in a visited layer is read. The decode
expert-cache hit rates (separate track) do not transfer: the working set of a
visited layer is the whole 128-expert tensor, not 8 experts, and a separate 4 GiB
cache cannot coexist with the 4.4 GB arena + 2.5 GiB KV + 0.8 GiB states inside
the 9.4 GiB ceiling. The visit-count pinning above is the only reuse that
survives at prefill shapes.

### Per-layer stream and compute

The PCIe column is the packed bytes at the measured **12.7 GB/s** pinned-upload
rate. The expert GEMM column is 16K tokens x top-8 x 15.92 MFLOP per expert-token
at **4.5 TFLOP/s** (463.9 ms per visit); dense GEMM is 197.6 ms per visit. These
are arithmetic from the measured per-visit MAC counts, not a new timing.

| blk | visits | experts MiB | residency | stream/chunk MiB | PCIe ms | expert GEMM s |
|---:|---:|---:|---|---:|---:|---:|
| 0 | 1 | 232.876 | stream x1 | 232.876 | 19.23 | 0.464 |
| 1 | 1 | 232.876 | stream x1 | 232.876 | 19.23 | 0.464 |
| 2 | 1 | 232.876 | stream x1 | 232.876 | 19.23 | 0.464 |
| 3 | 1 | 232.876 | stream x1 | 232.876 | 19.23 | 0.464 |
| 4 | 1 | 232.876 | stream x1 | 232.876 | 19.23 | 0.464 |
| 5 | 1 | 354.376 | stream x1 | 354.376 | 29.26 | 0.464 |
| 6 | 3 | 232.876 | stream x3 | 698.628 | 57.68 | 1.392 |
| 7 | 3 | 273.376 | pin | 0.000 | 0.00 | 1.392 |
| 8 | 3 | 354.376 | pin | 0.000 | 0.00 | 1.392 |
| 9 | 3 | 374.626 | pin | 0.000 | 0.00 | 1.392 |
| 10 | 3 | 293.626 | pin | 0.000 | 0.00 | 1.392 |
| 11 | 3 | 374.626 | pin | 0.000 | 0.00 | 1.392 |
| 12 | 3 | 273.376 | pin | 0.000 | 0.00 | 1.392 |
| 13 | 3 | 273.376 | pin | 0.000 | 0.00 | 1.392 |
| 14 | 3 | 273.376 | pin | 0.000 | 0.00 | 1.392 |
| 15 | 3 | 293.626 | pin | 0.000 | 0.00 | 1.392 |
| 16 | 3 | 313.876 | pin | 0.000 | 0.00 | 1.392 |
| 17 | 3 | 374.626 | pin | 0.000 | 0.00 | 1.392 |
| 18 | 1 | 354.376 | stream x1 | 354.376 | 29.26 | 0.464 |
| 19 | 1 | 394.876 | stream x1 | 394.876 | 32.60 | 0.464 |
| 20 | 1 | 313.875 | stream x1 | 313.875 | 25.92 | 0.464 |
| 21 | 1 | 313.875 | stream x1 | 313.875 | 25.92 | 0.464 |
| 22 | 1 | 293.625 | stream x1 | 293.625 | 24.24 | 0.464 |
| 23 | 1 | 313.875 | stream x1 | 313.875 | 25.92 | 0.464 |

Totals per chunk: **4,201.886 MiB = 4.406 GB of expert weights** streamed, **346.93 ms** PCIe,
**22.27 s** expert GEMM. The stream is **1.56%** of the expert GEMM and 0.13% of
the ~264 s average chunk compute. Over the 31 chunks of 500,010 tokens it is 136.59 GB /
10.75 s of PCIe.

### Ring and overlap

- Ring: 2 slots x 8 experts. The largest streamed expert is 3.085 MiB (layer 19),
  so a group is **24.682 MiB**; two groups are 49.363 MiB.
- One group transfers in **2.04 ms**. The GEMM for 8 experts at ~1,024 tokens
  each is **28.99 ms**. The ring therefore needs only **0.893 GB/s**, a 14.2x
  margin under 12.7 GB/s.
- Schedule: stream group g+1 while the GPU runs group g. A trip is `copy(g+1)`
  after `copy(g)` completes, both before `gemm(g+1)`; the wait is on the ring
  slot, not the whole layer. This hides the transfer behind the expert GEMM.
- With a dedicated transfer queue the 346.9 ms/chunk is off the critical path.
  On the current single compute queue the copies serialize, adding 346.9 ms per
  chunk (0.13%); either way the stream is not the wall. The measured
  `prefill-gemm` matmul is compute-bound at 4.1-4.9 TFLOP/s, not PCIe-bound.
- The 48-visit order is 0-5, (6-17) x3, 18-23. Streamed visits are 0-5, layer 6
  x3 and 18-23 (15 visits); pinned visits are 7-17 x3 (33 visits).

Sensitivity: at 4.1 TFLOP/s the per-visit expert GEMM is 509 ms and the chunk
expert GEMM is 24.4 s; at 4.9 TFLOP/s it is 426 ms / 20.4 s. The 346.9 ms stream
stays at or below 1.7% of expert GEMM in both cases.

## 6. Memory ceiling at ncmoe/ub settings and the exact 500K shortfall

Two ceilings matter:

- **Raw card:** 10,224 MiB total, 9,426 MiB free at idle (`common_param` in the
  500K logs).
- **Engine budget:** **9,431 MiB (9.21 GiB)**, the device-local heap budget used
  by the one-command-buffer engine. The 793 MiB difference is the driver/desktop
  reserve. The arena plan must fit this, not the raw card.

The measured llama.cpp 500K allocations with global KV sharing (compact KV
2,256.75 MiB in llama.cpp's slot layout) are:

| Setting | Splits | KV MiB | Compute MiB | Dedicated MiB | Shared MiB | Total MiB | vs 10,224 | vs 9,431 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ncmoe6, ub256 | 14 | 2,256.8 | 1,935.6 | 9,757.5 | 1,851.7 | 11,609.2 | +1,385.2 | +2,178.2 |
| ncmoe8, ub256 | 26 | 2,256.8 | 2,102.7 | 9,509.4 | 1,851.0 | 11,360.4 | +1,136.4 | +1,929.4 |
| ncmoe8, ub128 | 26 | 2,256.8 | 1,314.6 | 9,091.0 | 1,412.5 | 10,503.5 | +279.5 | +1,072.5 |
| **ncmoe8, ub64** | **26** | **2,256.8** | **940.9** | **9,098.3** | **1,038.6** | **10,136.9** | **-87.1** | **+705.9** |
| ncmoe10, ub256 | 38 | 2,256.8 | 2,821.5 | 6,214.5 | 5,078.7 | 11,293.2 | +1,069.2 | +1,862.2 |
| ncmoe10, ub128 | 38 | 2,256.8 | 2,033.5 | 9,316.7 | 1,186.6 | 10,503.3 | +279.3 | +1,072.3 |
| ncmoe12, ub256 | 50 | 2,256.8 | 3,469.5 | 9,717.3 | 1,575.9 | 11,293.2 | +1,069.2 | +1,862.2 |
| ncmoe14, stock | 62 | n/a | 3,246.0 | 9,408.0 | 4,133.0 | 13,541.0 | +3,317.0 | +4,110.0 |

The ncmoe6-12 rows are `results/raw/xkv-alloc-500k-global-*`; dedicated and
shared are the measured peak values, so their sum is an upper bound. The ncmoe14
row is the stock 500K allocation matrix (`MASTER-HANDOFF.md` §3); its KV is not
itemized. All rows are llama.cpp, not the Rust engine. The `vs 10,224` column is
against the raw card total; the card had **9,426 MiB free at idle**, so 10,136.9
MiB is 710.9 MiB over the memory that was actually available.

Exact shortfall, stated three ways:

1. **Smallest measured global allocation (ncmoe8/ub64):** 10,136.9 MiB total. It is
   **87.1 MiB under the raw 10,224 MiB card**, but only because **1,038.6 MiB is
   in shared host memory**. Against the 9,426 MiB actually free at idle it is
   **710.9 MiB short**, and against the 9,431 MiB engine ceiling it is
   **705.9 MiB short**. This is the setting that measured 22.24 tok/s vs 27.20 at
   10,240 tokens (-18.2%) in the ub64 pivot; it is not a spill-free 500K path.
2. **The 50.4% run (ncmoe8/ub128):** 10,503.5 MiB total = **279.5 MiB over the
   card / 1,072.5 MiB over the engine ceiling**, with 1,412.5 MiB shared. It
   reached 251,904 / 500,010 tokens (50.4%) then lost the device after 9.68 h.
3. **Stock ncmoe14:** 13,541 MiB total = **3,317 MiB over the card / 4,110 MiB
   over the engine ceiling**. The 500K working set sits at 11.0-13.2 GiB
   depending on placement; moving experts only shifts bytes between dedicated
   and shared, and every measured global setting is still over the idle free
   memory. That is the capacity wall.

A separate chunked-mask ncmoe14 load (the rejected f08810c path) projected
**17,473 MiB vs 9,426 MiB free = 8,047 MiB short** in
`results/raw/alloc-chunked-500k-ncmoe14/stderr.log`. It is recorded for
completeness, not as a recommended setting.

**Arena plan:** 7,691.1 MiB device. That is **1,739.9 MiB under the 9,431 MiB
engine ceiling** and 2,532.9 MiB under the raw card. The 500K shortfall for this
design is **zero**; the plan uses 81.55% of the ceiling.

## 7. Recommended allocation

| Pool | MiB | Recommendation |
|---|---:|---|
| Weight arena | 4,400.000 | pre-allocate one allocation; pin dense + core 7-17; stream layer 6 x3 and prelude/postlude once |
| KV slots | 2,491.455 | 4 global at 500,010 keys + 40 SWA at 1,024; allocate at startup, never grow |
| Conv state | 3.656 | 48 x 79,872 B; checkpoint with the slot |
| Chunk states | 720.000 | 5 x 16K x 2304 F32; do not compress |
| Tile scratch | 64.000 | M=256; one tile at a time |
| SWA staging | 8.000 | one double-buffered 64-query window cache |
| Command/query | 4.000 | one command buffer per chunk, attention split per M=256 block |
| **Total** | **7,691.111** | **81.55% of the 9,431 MiB ceiling** |
| Headroom | 1,739.889 | keep as reserve; do not grow the arena into it |

Implementation rules that follow from the budget:

1. **Do not reallocate.** Reserve the full 4,400 MiB arena, the 2,491.5 MiB KV and
   the 720 MiB state set at startup. The 251,904-token device loss happened
   immediately after a graph reallocation on a flat-memory run.
2. **Pin by visit count, not by layer size.** Dense is read every visit; core
   experts 7-17 are read three times; prelude/postlude and layer 6 are read once
   or three times but are cheaper to stream than to evict a larger core set.
3. **Use the 2 x 8-expert ring** and start `copy(g+1)` before `gemm(g+1)` is
   needed. The ring's required bandwidth is 0.893 GB/s, so even a single queue
   only adds 0.35 s per chunk.
4. **Checkpoint append-only.** 64 MiB device ring, 133.4 MiB per chunk, 2.44 GiB
   host shadow on disk. Do not rewrite the full 2.44 GiB every chunk.
5. **Tile at M=256.** This is both the measured attention shape (876 ms for the
   last block at 500K, below the TDR threshold) and the activation budget. The
   full-chunk 1.52 GB activation set of the prototype is not in this plan.
6. **Keep the output head and embedding out of the arena.** Head: 234.7 MiB
   streamed through 32 MiB tiles. Embedding: CPU gather/dequant, 0.11 s/chunk.

## 8. What this does not measure

- No GPU job and no end-to-end 500K run. The arena is a budget, not an allocation
  test.
- The 48-visit order, the 4-slot global sharing, the top-8 grouped MoE at 16K,
  the stream ring, and checkpoint resume are not wired end-to-end. The
  anchors are the M3 4-layer full MoE (4,495 tok/s, top-8 exact), the M2
  24-layer attention-only chain (1,389 tok/s) and the M1 global-layer chunk
  (17,173 tok/s).
- Attention and expert GEMM times are the measured kernel rates applied to the
  plan's shapes, not a new measurement. The 346.9 ms PCIe figure uses the
  measured 12.7 GB/s pinned upload.
- No 40/50 tok/s claim. The prefill budget in `docs/prefill-chunk.md` is
  133.6 min at the measured 1.77 TFLOP/s attention rate; this document only
  shows that the memory plan fits.

Next gates, in order: (1) wire the 48 visits and 4-slot global sharing into one
command buffer per chunk; (2) measure one 16K chunk with the 2-deep ring and the
133.4 MiB checkpoint append; (3) measure the first and last chunk end-to-end;
(4) confirm no graph reallocation across 31 chunks.

## 9. Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin prefill-plan
.\target\release\prefill-plan.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
```

Useful variants:

```powershell
# tighten or widen the arena
.\target\release\prefill-plan.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --arena-mib 4400

# sensitivity on the measured rates
.\target\release\prefill-plan.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --pcie-gbps 12.7 --tflops 4.1
.\target\release\prefill-plan.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --pcie-gbps 12.7 --tflops 4.9

# a different context length; KV scales with ctx
.\target\release\prefill-plan.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --ctx 500000
```

The tool prints `[ok]` for the arena cap, the 48-visit / 44-slot count and the
engine ceiling, and exits non-zero if any of them is violated. It does not touch the
GPU. The output used for this document is
`results/raw/prefill-arena/plan.txt`.
