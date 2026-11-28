# 1M context budget on the RX 6700 (10 GiB)

Date: 2026-11-28. CPU-only analysis; no GPU run. Tool:
`rust-engine/src/bin/ctx-plan.rs` (parses the real GGUF tensor table, does no
GPU work). Model: `models/Inkling-2-Mini-UD-IQ2_XXS.gguf`, 8,486,237,632 B
(7.903 GiB), 744 tensors.

Units: `MiB` = 2^20, `GiB` = 2^30, `GB` = 10^9. KV per-token rates are exact
for the two layouts in the tree: llama.cpp q4_0 is 18 B per 32 values, q8_0 is
34 B per 32 values; the Rust engine pads a 32-value block to 20 B (q4) or 36 B
(q8), so its q4 is 1,280 B/key and q8 is 2,304 B/key for K+V over 8 KV heads.
Head dim is 128; 24 Q heads / 8 KV heads.

## Verdict

1. **1M q4/q4 is memory-feasible only in the chunked, streamed-expert engine,
   not in llama.cpp.** The engine budget is 5,170 MiB KV + 1,166 MiB dense and
   token embedding + 763 MiB staging/workspace = **7,099 MiB of 10,240 MiB**,
   leaving **3,141 MiB** (2,629 MiB after a 512 MiB reserve) for a hot expert
   cache. That is ~2.6 GiB, less than half the ~5.2 GiB the same arena leaves at
   500K with global sharing.
2. **llama.cpp at 1M does not fit at any measured `ncmoe`/`ub` setting.** The
   best measured 500K placement, `ub64/ncmoe8`, projects to 11,506 MiB dedicated
   / 12,544 MiB GPU-visible: **short 1,266 MiB dedicated and 2,304 MiB
   GPU-visible**. `ub128/ncmoe8` is short 1,258.5 / 2,671 MiB. Raising `ncmoe`
   does not help: at 500K it only moves bytes between dedicated and shared
   memory (total working set ~10.5 GiB), and 1M adds 2,407.5 MiB of KV.
3. **q8 on the two shared core slots fits, but with very little margin.**
   7,218 MiB KV + 1,929 MiB = **9,147 MiB**, 1,093 MiB headroom and only
   **581 MiB** of expert cache after the 512 MiB reserve. **q8 on all four
   global slots does not fit**: 9,306 + 1,929 = **11,235 MiB**, **995 MiB over
   the card** (1,507 MiB over after the reserve). The promoted patch applies q8
   only to the shared slots 11/17; the outer global layers 5/23 stay q4. That is
   why the q8 total is 6,701 MiB, not 8,789 MiB.
4. **Time, not KV, is the remaining wall.** The measured component budget at 1M
   is 508.9 min global attention + 32.1 matmul + 4.8 SWA + 0.6 KV build =
   **546.4 min = 9.11 h**. This is not an end-to-end prefill. The measured 500K
   full path was 138.3 ms/token, which is **40.3 h at 1M if it stayed flat**,
   at least **10.3 h over the 1,800-min ceiling**. The chunked engine's
   48-visit non-attention path is unmeasured; the 4-layer full MoE result
   (4,495 tok/s at 16K) is the only evidence that it can close that gap.
5. **Checkpoints make a device loss cost one 16K chunk, not the run.** q4:
   80 MiB/chunk, 64 chunks, 5.37 GB total. q8-shared: 112 MiB/chunk, 7.52 GB.
   q8-all: 144 MiB/chunk, 9.66 GB. The 500K hang at 9.68 h is not fixed; a 1M
   run must be resumable.
6. **No end-to-end 1M run exists. No 40/50 tok/s claim.** This is a byte and
   component-time budget.

## Exact tensor sizes

From the GGUF tensor table, with no alignment padding. The model file adds
11,979,968 B (11.42 MiB) of metadata and alignment.

| Component | Bytes | MiB | GB |
|---|---:|---:|---:|
| Attention weights, 24 physical layers | 587,467,008 | 560.25 | 0.587 |
| FFN dense / router / per-expert scales | 29,650,944 | 28.28 | 0.030 |
| Loop control, 12 core layers (F32) | 113,688,576 | 108.42 | 0.114 |
| Output head | 246,071,808 | 234.67 | 0.246 |
| Token embedding | 246,062,592 | 234.66 | 0.246 |
| Experts + per-expert scales, 128 x 24 | 7,251,316,736 | 6,915.39 | 7.251 |
| **Tensor sum** | **8,474,257,664** | **8,081.68** | **8.474** |
| **Dense resident** (attention+FFN+loop+head) | **976,878,336** | **931.62** | **0.977** |
| Dense + token embedding | 1,222,940,928 | 1,166.29 | 1.223 |

The expert weights alone are 7,251,296,256 B; the extra 20,480 B is the
per-expert scales. This matches the 7.251 GB expert total in
`docs/MASTER-HANDOFF.md` 0b.

## KV at 1M with global cross-pass sharing

The loop is 6 prelude + 3x12 core + 6 postlude. The global-attention physical
layers are 5, 11, 17, 23. Cross-pass sharing maps the pass-1/2 visits of 11 and
17 onto their pass-0 slot, so there are **4 global KV slots**, **2 of them
shared** (read-only for later passes), and **40 SWA visits**. A shared slot is
still read by all three passes; sharing removes the K/V projection and a second
copy, not the attention compute.

At 1,048,576 tokens:

| Layout | Per shared layer | Per outer layer | 4 global slots | SWA, 40 x 1024 | Total |
|---|---:|---:|---:|---:|---:|
| llama q4/q4 | 1,152.00 MiB | 1,152.00 | 4,608.00 | 45.00 | **4,653.00** |
| llama q8/q8 shared | 2,176.00 | 1,152.00 | 6,656.00 | 45.00 | **6,701.00** |
| llama q8/q8 all | 2,176.00 | 2,176.00 | 8,704.00 | 85.00 | **8,789.00** |
| llama k8v4 shared | 1,664.00 | 1,152.00 | 5,632.00 | 45.00 | **5,677.00** |
| llama q5_1/q4 shared | 1,344.00 | 1,152.00 | 4,992.00 | 45.00 | **5,037.00** |
| engine q4/q4 | 1,280.00 | 1,280.00 | 5,120.00 | 50.00 | **5,170.00** |
| engine q8/q8 shared | 2,304.00 | 1,280.00 | 7,168.00 | 50.00 | **7,218.00** |
| engine q8/q8 all | 2,304.00 | 2,304.00 | 9,216.00 | 90.00 | **9,306.00** |

Per-layer byte rates and decimal sizes:

| Format | K+V bytes/key | 1M per global layer | 4 layers | 40 SWA |
|---|---:|---:|---:|---:|
| llama q4_0 | 1,152 | 1,207,959,552 B = 1.208 GB | 4.832 GB | 47.19 MB |
| llama q8_0 | 2,176 | 2,281,701,376 B = 2.282 GB | 9.127 GB | 89.13 MB |
| engine q4 | 1,280 | 1,342,177,280 B = 1.342 GB | 5.369 GB | 52.43 MB |
| engine q8 | 2,304 | 2,415,919,104 B = 2.416 GB | 9.664 GB | 94.37 MB |

The llama.cpp SWA allocation is actually 1,280 cells per layer (32 keys of
rounding), not 1,024; that is why the measured 500K q4 KV is 2,256.75 MiB
(2,200.5 base at 500,736 cells + 56.25 SWA) rather than 2,242.27 MiB from the
500,000-token table. At 1M the measured-geometry q4 total is 4,664.25 MiB
(4,608 + 56.25). The exact 1,024 ring is used for the engine and for the table
above.

The engine's implemented KV path is q4 (`q4_append_rows.comp`, `attn_q4.comp`);
the engine q8 rows are byte projections, not a kernel claim. q8 KV is implemented
in the llama.cpp patch (`INKLING_KV_PREC`). A 1M engine run would also need the
attention/append kernels exercised at a 1M stride; the measured prototypes stop
at 32K and the 500K projections.

**q8 semantics.** `q8/q8 shared` is the measured `INKLING_KV_PREC=k8v8` mode:
only slots 11 and 17 are q8; slots 5 and 23 stay q4, and the 40 SWA slots stay
q4. `q8/q8 all` is a uniform-q8 upper bound that the patch does not implement.
The 500K measured totals match this: q4 2,256.75 MiB, q8 shared 3,234.75 MiB,
q8 all would be 4,262.75 MiB at the measured 500,736 cells (4,235.39 MiB at
500,000).

## 128K / 256K / 500K / 1M table

llama-packed layout, global 4 slots + 40 SWA (1,024 keys). `q8s` = q8 on the 2
shared slots, q4 elsewhere; `q8all` = uniform q8.

| Context | q4 global | q4 SWA | q4 total | q8s global | q8s total | q8all total |
|---:|---:|---:|---:|---:|---:|---:|
| 128K | 576.00 | 45.00 | 621.00 | 832.00 | 877.00 | 1,173.00 |
| 256K | 1,152.00 | 45.00 | 1,197.00 | 1,664.00 | 1,709.00 | 2,261.00 |
| 500K | 2,197.27 | 45.00 | 2,242.27 | 3,173.83 | 3,218.83 | 4,235.39 |
| 1M | 4,608.00 | 45.00 | 4,653.00 | 6,656.00 | 6,701.00 | 8,789.00 |

Engine-padded layout, same geometry:

| Context | q4 global | q4 SWA | q4 total | q8s global | q8s total | q8all total |
|---:|---:|---:|---:|---:|---:|---:|
| 128K | 640.00 | 50.00 | 690.00 | 896.00 | 946.00 | 1,242.00 |
| 256K | 1,280.00 | 50.00 | 1,330.00 | 1,792.00 | 1,842.00 | 2,394.00 |
| 500K | 2,441.41 | 50.00 | 2,491.41 | 3,417.97 | 3,467.97 | 4,484.53 |
| 1M | 5,120.00 | 50.00 | 5,170.00 | 7,168.00 | 7,218.00 | 9,306.00 |

The 500K row uses 500,000 tokens. The measured allocation at `-c 500512`
(500,736 cells) is 2,256.75 MiB q4, 0.6% above the table.

## Weights / arena / checkpoint / workspace budget

The engine plan allocates once and streams experts through a fixed staging
buffer. It does not keep the 7.251 GB expert set resident:

| Item | MiB | Note |
|---|---:|---|
| Dense resident (attention, FFN/router, loop, head) | 931.62 | exact tensor bytes |
| Token embedding | 234.66 | exact; can be host-mapped instead (-235 MiB) |
| Expert staging | 476.84 | 500 MB fixed buffer, one visit |
| Activations / logits / workspace | 286.10 | 300 MB; 16K residual alone is 144 MiB |
| **Non-KV total** | **1,929.22** | |
| KV q4 engine | 5,170.00 | 2 shared + 2 outer, 40 SWA |
| **q4 total** | **7,099.22** | of 10,240 MiB |
| KV q8-shared engine | 7,218.00 | 2 q8 + 2 q4, SWA q4 |
| **q8-shared total** | **9,147.22** | of 10,240 MiB |
| KV q8-all engine | 9,306.00 | uniform q8 |
| **q8-all total** | **11,235.22** | over the card |

Fit on the 10,240 MiB adapter:

| Mode | KV | Total | Headroom | Cache after 512 MiB reserve | Verdict |
|---|---:|---:|---:|---:|---|
| q4/q4 | 5,170.0 | 7,099.2 | +3,140.8 | **+2,628.8** | fit |
| q8/q8 shared | 7,218.0 | 9,147.2 | +1,092.8 | **+580.8** | fit, tight |
| q8/q8 all | 9,306.0 | 11,235.2 | **-995.2** | **-1,507.2** | **SHORT** |

For comparison, the same q4 arena at 500K is 4,421 MiB (2,491 KV + 1,929), so it
leaves 5,819 MiB and 5,307 MiB after reserve. The 1M KV consumes 2,679 MiB of
that cache headroom.

These totals use one 500 MB expert staging buffer. Double-buffering it (+477 MiB)
leaves 2,152 MiB q4 / 104 MiB q8-shared after reserve; q8-all is then 1,984 MiB
short. The q8-shared fit is therefore real but has almost no cache margin.

Allocation granularity: the 7.1 GiB q4 figure assumes a single arena. If the
driver's `maxMemoryAllocationSize` is smaller, split it into KV (5.17 GiB),
dense (0.93 GiB), staging (0.5 GiB) and workspace (0.3 GiB); the byte total is
unchanged. The current prototypes allocate buffers separately, so this is a
host-wiring choice, not a new memory cost.

Checkpoint staging is host-side: one 16K slot set is 80 MiB (q4), 112 MiB
(q8-shared), or 144 MiB (q8-all). If it is double-buffered in VRAM instead,
subtract 160/224/288 MiB from the headroom.

**Keeping all experts resident is not an option.** All 8,474,257,664 B of
weights + 5,170 MiB KV + 476.84 MiB staging + 286.10 MiB workspace =
14,014.6 MiB, **3,774.6 MiB over the card**. That is why every 1M path must
stream experts.

Host RAM/disk: the full GGUF is 8.49 GB (7.25 GB of it experts), and the q4
checkpoint is 5.37 GB on disk. 16 GB RAM fits the mmap + 0.5 GB pinned staging +
runtime, but only if the checkpoint stays disk-backed. Caching the full q4
checkpoint in RAM adds 5.37 GB and is ~3.4 GB over 16 GB.

## Why llama.cpp cannot do 1M at ncmoe/ub

Measured 500K global-share allocations, then add the 1M KV delta of
2,407.5 MiB (4,664.25 - 2,256.75). These are lower bounds: they hold the 500K
compute arena. The mask/bias arena scales with context and with `ncmoe` (the
stock matrix spans 818-3,246 MiB), so a larger 1M graph only increases the
shortfall.

| Config | 500K dedicated | 500K shared | 1M dedicated | Over dedicated | 1M GPU-visible | Over visible |
|---|---:|---:|---:|---:|---:|---:|
| `ub128/ncmoe8` | 9,091.0 | 1,412.5 | 11,498.5 | **+1,258.5** | 12,911.0 | **+2,671.0** |
| `ub64/ncmoe8` | 9,098.3 | 1,038.6 | 11,505.8 | **+1,265.8** | 12,544.4 | **+2,304.4** |
| `ub128/ncmoe10` | 9,316.7 | 1,186.6 | 11,724.2 | **+1,484.2** | 12,910.8 | **+2,670.8** |

No placement closes it. At 500K, `ncmoe8 -> ncmoe10` moved 226 MiB from shared
to dedicated and left the 10,503 MiB total unchanged; `ncmoe0` is worse
(14,909 MiB total in the stock matrix). The 1M q8 rows are worse still, using
`ub64/ncmoe8` as the best base:

| Mode | 1M dedicated | Over dedicated | 1M GPU-visible | Over visible |
|---|---:|---:|---:|---:|
| q8 shared (2 q8 + 2 q4) | 13,553.8 | +3,313.8 | 14,592.4 | +4,352.4 |
| q8 all (4 q8) | 15,601.8 | +5,361.8 | 16,640.4 | +6,400.4 |

The exact q4 shortfall at the best measured placement is **1,265.8 MiB
dedicated / 2,304.4 MiB GPU-visible**. The exact uniform-q8 shortfall is
**995.2 MiB over the card in the streamed engine** (1,507.2 MiB after the
512 MiB reserve); llama.cpp is far worse.

## Checkpoints at 1M

64 chunks of 16,384 tokens. Only the newly appended 4 global slots are written;
the SWA rings are fixed-size and the conv history is 48 KiB per slot.

| Mode | Per chunk | Chunks | Global total | SWA ring | Disk total | Write at 0.70 GB/s | Reload at 0.40 GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| q4/q4 | 80.0 MiB | 64 | 5.369 GB | 50.0 MiB | 5.421 GB | 7.7 s | 13.6 s |
| q8/q8 shared | 112.0 MiB | 64 | 7.516 GB | 50.0 MiB | 7.569 GB | 10.8 s | 18.9 s |
| q8/q8 all | 144.0 MiB | 64 | 9.664 GB | 90.0 MiB | 9.758 GB | 13.9 s | 24.4 s |

The 80/112/144 MiB chunk matches the measured 84.09 MB four-slot checkpoint
(21.02 MB/slot) and its 120.4 ms write / 208.3 ms reload. The reload column is
the measured compact/re-expand/upload path (0.40 GB/s); the raw PCIe 3.0 floor
is 12.7 GB/s, i.e. 0.43/0.60/0.77 s for the three totals. A device loss costs
one 16K chunk plus the reload.

## Prefill time at 1M

Measured 500K anchors: global attention 115.7 min (8 visits, 1.77 TFLOP/s),
matmul 15.3 min, SWA 2.3 min, KV build 0.3 min = 133.6 min. Scaling attention
as N^2 and the rest linearly:

| Context | Global attention | Matmul | SWA | KV build | Component sum |
|---:|---:|---:|---:|---:|---:|
| 128K | 8.0 min | 4.0 | 0.6 | 0.1 | 12.6 min |
| 256K | 31.8 | 8.0 | 1.2 | 0.2 | 41.2 min |
| 500K | 115.7 | 15.3 | 2.3 | 0.3 | 133.6 min |
| 1M | **508.9** | **32.1** | **4.8** | **0.6** | **546.4 min = 9.11 h** |

This is a **component budget, not an end-to-end prefill**. The measured 128K
llama.cpp prefill was 24.63 tok/s (87.6 min for 129,434 tokens), far above the
12.6-min component sum. The 500K full path was 138.3 ms/token, which projects to
**40.3 h at 1M if it stayed flat** - at least 10.3 h over the 1,800-min ceiling,
and a lower bound because attention grows with context. The 500K run's last 2,048
tokens ran at 4.29 tok/s (233 ms/token), which projects ~68 h at 1M. The chunked
engine's 48-visit non-attention path is the missing measurement: the 4-layer
full MoE (3,644.7 ms for 16K = 4,495 tok/s) and 24-layer attention-only (1,389
tok/s) show the batched kernels work, but no 24-layer/48-visit MoE run exists.

## Is 1M possible?

- **Memory:** q4/q4 yes, in the streamed-expert engine only, with ~2.6 GiB of
  expert cache after reserve. q8 on the two shared slots yes, with ~0.58 GiB of
  cache. Uniform q8 no (995 MiB over the card). llama.cpp no at any measured
  `ncmoe`/`ub` (1,266 MiB dedicated / 2,304 MiB GPU-visible short at best).
- **Time:** the four measured components fit in 9.11 h, but the full path at the
  measured per-token rate is 40.3 h, 10.3 h over. 1M is possible only if the
  chunked engine's 48-visit non-attention path removes that gap; that is not
  measured.
- **Stability:** the only long run died at 251,904 / 500,010 tokens (50.4%) after
  9.68 h with flat memory. Checkpoints and a 16K chunk loop make that
  recoverable, but the driver hang itself is unresolved. A 1M run must be
  resumable; a single uninterrupted 9-10 h attempt is at the observed hang time.

No 1M completion and no 40/50 tok/s claim. The only accepted long-context result
remains 128K cold at 19.76 tok/s.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin ctx-plan
.\target\release\ctx-plan.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf
```

The tool prints the exact tensor table, the 1M KV per mode, the four-context
table, the 10 GiB fit, the llama.cpp 1M extrapolation, the checkpoint budget,
and the component-time table. It reads only the GGUF header and tensor table;
no Vulkan device is opened.

## References

- `docs/MASTER-HANDOFF.md` 0c (loop shape), 0g (global sharing, 500K failure).
- `docs/cross-pass-kv.md` (sharing variants, 32K KV, 500K allocation).
- `docs/kv-precision.md` (q8 semantics: only the 2 shared slots change).
- `docs/prefill-attn.md` section 7 (2.62 GB KV at 500K, 4.4 GB arena).
- `docs/prefill-chunk.md` (84.09 MB checkpoint, 21.02 MB/slot).
- `results/raw/gguf-tensors.txt`, `results/raw/loop-bytes.txt`.
