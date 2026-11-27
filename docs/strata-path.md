# The corrected wall and the Strata path

Date: 2026-11-27 (evening). This corrects the bandwidth conclusion in
`docs/final-wall.md`.

## The error

`docs/final-wall.md` multiplied the **total** model size (7.85 GiB) by the decode
rate and concluded that 37.4 tok/s was 99% of the 320 GB/s peak. That is wrong for a
Mixture-of-Experts model. A token reads only the **active** experts: ~5.4B effective
parameters at ~2.06 bpw, or **~1.4 GB/token**, plus the KV cache.

Measured:

| Path | Tokens/s | Active weight bytes/token | Effective GB/s |
|---|---:|---:|---:|
| 4K prefill | 150 | 1.4 GB | ~209 |
| 4K decode | 37.4 | 1.4 GB | **~52** |

Prefill reaches 65% of peak; decode reaches 16%. The 4K decode is **latency/launch
bound**, not bandwidth bound. That is why a fused engine can go much faster without
changing the weights or the card.

## 500K traffic

| KV format | KV read/token | Active weights | Total | Theoretical at 320 GB/s |
|---|---:|---:|---:|---:|
| q4_0 | 4.78 GB | 1.4 GB | 6.18 GB | **51.8 tok/s** |
| fp8 | 8.25 GB | 1.4 GB | 9.65 GB | **33.2 tok/s** |
| fp16 | 16.5 GB | 1.4 GB | 17.9 GB | 17.9 tok/s |

So 40 tok/s at 500K is feasible with q4 KV and a fused engine, and a stretch with
fp8 KV unless MTP/speculative decoding amortizes the KV read across accepted tokens.
The earlier “528 GB/s / impossible” conclusion is withdrawn.

The remaining problem is **fit**, not bandwidth: llama.cpp's 500K placement totals
~13.5 GiB because it keeps whole expert layers and a 3.2 GiB CPU-expert staging
buffer. An engine with a **per-expert GPU cache** can keep only the hot experts on
the card and stream the rest, which changes the capacity equation.

## Strata

Strata has:

- an official **Windows RDNA2 package for gfx1030/gfx1031** (RX 6700 XT is in their
  benchmark table; the RX 6700 is the same architecture, 10 GB);
- a dedicated **`strata-inkling` Windows HIP RDNA2 engine**;
- a **per-expert VRAM cache** with a CPU pool for misses and a PCIe/CPU split
  (`--pcie-frac`, `PcieAuto`);
- native **DFlash 2/MTP** drafting;
- 500K context with rope scaling, KV `fp8`/`fp16` for Inkling on HIP.

Community numbers on the same architecture:

| Card | Context | Decode |
|---|---:|---:|
| RX 6700 XT, IQ2_XS | 2K | 30-32 tok/s |
| RX 6900 XT, IQ3_XXS | 4K / 16K | 38-45 tok/s |
| RX 6700 XT, official chart | stock | 17.8 tok/s |

The **SQ-10** pack is 10.47 GB and matches the original model's top-1 **92.35%**,
which is higher fidelity than the IQ2_XXS used in the llama.cpp runs (88.5% in
AtomicChat's table). It is not a further quality downgrade. SQ-15 is 96.68% and
13.36 GiB; SQ-20 is 100% and 18.02 GiB but will thrash on 10 GB VRAM + 16 GB RAM.

## Measured on the RX 6700 (2026-11-27 evening)

Strata 0.1.70 `strata-inkling` RDNA2 engine, SQ-10 pack, 512K context, fp8 KV,
DFlash 2 drafting, 4.86 GB VRAM expert cache + 3.91 GB RAM experts.

| Test | Result |
|---|---|
| 500K probe, plain code / chat | **8.16 / 8.74 tok/s** |
| 500K probe, drafted code / chat | 12.04 / 9.29 tok/s |
| Drafting gain | 1.25x mixed (needs 1.10x) |
| 4K prompt prefill | 73.0 tok/s |
| 4K prompt decode (server timings) | **10.3 tok/s** |
| 4K client-side burst | 57.8 tok/s — **artifact**; Strata buffers the stream |
| GPU use | 9.6 / 10.0 GiB, 52 C, Gen4 x16 |
| RAM use | 9.2 / 15.9 GiB |

The engine is **slower than llama.cpp on this card**: 4K decode 10.3 vs 37.4, 4K prefill
73 vs 150. The 10 GB RX 6700 is below the SQ-10 pack's 12 GB recommendation; the 4.86 GB
expert cache covers only part of the 10.5 GB pack, and the 500K fp8 KV leaves little
headroom. The 8-10 tok/s is expert-miss-bound.

The next test is the **existing IQ2_XXS weights** (7.9 GB, our current model, not a
further quantization) in the same engine: a 4.86 GB cache would cover ~75% instead of
~55%, and the active expert bytes drop from ~2.2 GB to ~1.4 GB/token. If that does not
raise 4K decode above ~20 tok/s, the Strata RDNA2 path is rejected for this card.

No 40 tok/s claim is made. The 24 GB RDNA3 engines (inkling-rocm: 81 tok/s at 16K,
~52 at 256K, 10.5 at 1M) are the class that reaches 40 at long context, not this 10 GB
card.
