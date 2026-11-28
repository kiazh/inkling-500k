# Chunked prefill M2/M3: 4/24-layer chain, SWA fixed, 4-layer MoE

## M3 addendum (2026-11-28): FFN/MoE for layers 0-3

Added the real FFN for layers 0-3: router top-8 (`ffn_gate_inp` + `exp_probs_b`,
bias selection, unbiased sigmoid weights x8), IQ1_S gate/up expert GEMM, SiTU,
Q2_0 down expert GEMM, per-expert gate/up/down scales, weighted scatter sum,
FFN depth mix (`ffn_res_query`), FFN post-conv. Experts are **grouped by expert**
on the host after the GPU router: each expert's `n_e ~ 1024` tokens are gathered
into a contiguous tile, one prefill GEMM runs over the tile, and the result is
scattered/weighted back. The expert weight slice is selected by a `w_base`
push-constant word offset, so all 128 experts share one descriptor set and one
command buffer.

New kernels: `router_top8_rows`, `gather_rows`, `scatter_add_rows`, `situ_rows`,
`fill_zero`; `prefill_gemm.comp` gained a `w_base` push and a Q2_0 variant.

16-token validation (same-input per layer):
- MoE top-8 **ids exact** on all 4 layers; `eff_w` max_abs 4e-10.
- Standalone expert checks: IQ1_S gate/up **cos 1.0**, SiTU **1.7e-6**, Q2_0
  down **cos 1.0**.
- blk.0-2 all stages strict; blk.3 has 10 stage diffs of 1e-2..3e-2 from the
  earlier 1-2 q4 byte flips, not MoE wiring. Attention self-checks 2e-6.

16K chunk, 4 layers 0-3, grouped MoE:

| | chunk 0 | chunk 1 |
|---|---:|---:|
| wall | **3,644.7 ms = 4,495 tok/s** | 3,666.3 ms = 4,469 tok/s |
| GPU sum | 3,599.6 ms | 3,620.7 ms |
| attention-only M2 | 1,576.5 ms / 10,393 tok/s | 1,605.2 ms / 10,207 |

MoE adds ~2.0 s per 4-layer 16K chunk (about 55% of the full layer time).
Checkpoint slots grow to **21.05 MB** (FFN conv history included): 84.21 MB for
4 layers, 634.3 ms write, 221.9 ms reload. Chunk-1 boundary **1.05e-5**.

**24-layer MoE edge (exact):** layer 4's FFN uses `ffn_gate_up_exps` type **16
(IQ2_XXS)** and `ffn_down_exps` type **40 (NVFP4)**. Those GEMM variants are not
ported; `load_ffn` returns None for them. The 24-layer path is therefore kept
attention-only (1,389 tok/s, M2). The 48-visit order additionally needs loop
control and 48 slots. No 500K projection is updated from the 4-layer MoE result.

---

# Chunked prefill M2: 4/24-layer chain, SWA window fixed

Status: measured on the idle RX 6700, 2026-11-28. This is a **prefill
prototype**, not an end-to-end 500K run. It chains real physical layers with
real GGUF weights and the attention-input depth mix. FFN/MoE, the output
mix/head and the 48-visit loop are **not included**. 40/50 tok/s is not
claimed.

## TL;DR

- **SWA 1024 window is fixed.** The f64 reference was the first bug: it filtered
  scores by the window but then indexed V by the filtered-list position instead
  of the original key. The fast batched path also needed a per-64-query
  **compact window cache** (blocks start at the block-minimum window) plus a
  per-query `dd >= 1024` trim; chunk 1 needed `q0` in the copy.
- 4 layers (0-3), 16K chunk: **1,576.5 ms = 10,393 tok/s**; chunk 1 after the
  checkpoint **1,605.2 ms = 10,207 tok/s**. SWA boundary: **7.2e-6..1.24e-5,
  cos 1.0** at q0=0/512/1024/8192/16376; chunk-1 boundary **1.05e-5**.
- 24 pass-0 layers, 16K chunk: **11,799.3 ms = 1,389 tok/s**, **1.94x** the 716
  tok/s attention-only extrapolation; chunk 1 (32K prefix) **17,196.1 ms = 953
  tok/s**. The four global layers (5/11/17/23) grow with the prefix; SWA stays
  at 1024 keys.
- Checkpoint: 4 slots **84.09 MB**, write 624.3 ms, reload 205.1 ms; 24 slots
  **504.57 MB**, write 3,842.5 ms, reload 1,240.3 ms. Chunk 1 runs on the
  reloaded buffers.
- 16-token validation: all 24 Q8/Q6_K/Q5_K/Q4_K/IQ3_XXS types and the 3-query
  global depth mix run; attention self-checks **1.9-4.8e-6**. Seven stage diffs
  remain from 1-2 q4 byte flips (worst blk.9 attention 9.4e-2), not wiring.

## 1. SWA window fix

The first measurement said the window was ignored: at q0=1024 the GPU matched
full-prefix attention (cos 0.9995) and not the f64 1024-window (cos 0.78). Two
independent GPU paths (shared-staged and per-query) produced the same result,
which pointed at the reference. The CPU reference did:

```rust
for s in 0..=pos {
    if pos - s >= window { continue; }     // score list is filtered
    scores.push(score(s));
}
for (i, sc) in scores.iter().enumerate() {
    let v = decode_key(vcache, kv, i);      // BUG: i is not the key
}
```

It paired the windowed scores with the first 1024 V vectors instead of V[key].
The GPU was correct. The reference now carries the key index with each score.
After the fix, the per-query SWA kernel matched at q0=1024/8192/16376, and the
batched path was validated.

The fast batched path uses `attn_window.comp` over a compact cache:

- `window_copy.comp` copies, for each 64-query block, absolute keys
  `[max(0,qbase+1-1024) .. qlast]` into a per-block plane (capacity 1088) and
  writes `nkeys[b]` / `kbase[b]`.
- `attn_window.comp` is the validated `attn_prefill` math with
  `qkey = qi - kbase[b]`, key loop `0..nkeys[b]`, and a per-query
  `qkey - kk < 1024` trim (the block plane starts at the block-minimum window,
  so later queries have up to 63 extra old keys).
- The copy push carries `q0`, so chunk 1 copies absolute keys 16384.., not 0...
- The key loop is bounded by `nkeys[b]`; an earlier version could underflow
  `nend-kt` and lose the device on chunk 1.

## 2. 16K results

`run20-full4-fixed.txt`, `run22-24-full-fixed.txt`; real token ids 1000...

| Chain | chunk 0 | chunk 1 (32K prefix) |
|---|---:|---:|
| 4 layers (0-3) | 1,576.5 ms / 10,393 tok/s | 1,605.2 ms / 10,207 tok/s |
| 24 pass-0 layers | 11,799.3 ms / 1,389 tok/s | 17,196.1 ms / 953 tok/s |

The 716 tok/s extrapolation assumed all 24 layers at the global-layer cost.
The real pass-0 order has 20 SWA layers (1024 keys) and 4 global layers, so
the measured 24-layer rate is **1.94x** that extrapolation. Chunk 1 is slower
because the four global layers see a 32K prefix; SWA cost is flat.

### SWA boundary (layer 0, 16K cache, 8 queries)

| q0 | max_abs | cos |
|---:|---:|---:|
| 0 | 1.43e-6 | 1.000000000 |
| 512 | 1.00e-5 | 1.000000000 |
| 1024 | 1.24e-5 | 1.000000000 |
| 8192 | 9.54e-6 | 1.000000000 |
| 16376 | 7.15e-6 | 1.000000000 |
| chunk 1 @16384 | 1.05e-5 | 1.000000000 |

Global path (window=0) remains exact at 6.9e-5, cos 1.0.

## 3. Checkpoint

`run20-full4-fixed.txt`, `run22-24-full-fixed.txt`. One slot is K+V compact
`[kv][n_keys][80]` + three K/V/O conv-history rows = 21.02 MB.

| Slots | Size | Write | Reload |
|---:|---:|---:|---:|
| 4 | 84.09 MB | 624.3 ms | 205.1 ms |
| 24 | 504.57 MB | 3,842.5 ms | 1,240.3 ms |

The write rate is 0.13 GB/s on first touch (the earlier M1 run saw 0.70 GB/s);
reload is 0.21-0.25 GB/s. Chunk 1 runs directly on the reloaded buffers and its
layer-0 SWA boundary is 1.05e-5.

## 4. 24-layer types and validation

All 24 physical layers load and run in pass-0 order at 16 tokens:
Q8_0/Q6_K/Q5_K/Q4_K/IQ3_XXS dense GEMMs, BF16 sink/conv projections, F32
clips/conv, 3-query global depth mix, dynamic conv `dyn[head*4+lag]`, and block
states x0/l5/l11/l17. Attention self-checks against the GPU's own q4 cache are
**1.9-4.8e-6** on every layer.

Seven stage comparisons exceed the strict 1e-3 tolerance after 1-2 q4 byte
flips versus the CPU pre-cache vectors: blk.9 attention 9.4e-2, blk.14 post
1.1e-3, blk.22 attention 1.5e-3, etc. These are quantization sensitivity
(f32 GPU vs f64 CPU crossing a q4 rounding boundary), not a type or depth-mix
error; the quantizer check is 0 or 1 byte per layer.

## 5. Not included / next edges

1. FFN/MoE (IQ1_S/IQ2_XXS/XS/S gate-up, Q2_0/NVFP4 down, router top-8, SiTU,
   route sum). The chain is the attention sublayer plus residual/depth mix.
2. Output mix/head, sampling.
3. The true 48-visit order and per-input loop control. The 24-layer run is
   pass-0 only; cross-pass global KV sharing (11/17) is not wired.

## 6. Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
C:\msys64\ucrt64\bin\glslc.exe --target-env=vulkan1.3 -O -DWG=256 -DQPT=4 shaders\attn_window.comp -o shaders\attn_window.spv
C:\msys64\ucrt64\bin\glslc.exe -fshader-stage=compute -O shaders\window_copy.comp -o shaders\window_copy.spv
cargo build --release --bin prefill-chain
.\target\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layers 4
.\target\release\prefill-chain.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf --layers 24
```

Raw: `results/raw/prefill-chain/run20-full4-fixed.txt`,
`run22-24-full-fixed.txt`, `run21-24-small-fixed.txt`, `run16-window-fix.txt`.
Host: `src/bin/prefill-chain.rs`; kernels: `attn_window.comp`, `window_copy.comp`,
`depth_mix_rows.comp`, `prefill_gemm.comp`, `attn_prefill.comp`.
