# MoE offload on Vulkan, and what Basalt / GreenBoost actually transfer

Measured 2026-12-09 on the ROG Maximus XIII Hero / i7-11700KF / RX 6700 10 GB / 32 GB DDR4 box.
Question: now that system RAM doubled from 16 to 32 GB, does keeping the experts in host RAM and a
cache of the hot ones in VRAM beat pruning? Answer: no. 25.8 tok/s against 46.6.

## Measurements

All at `-c 250000`, `-fa on`, `-ctk q4_0 -ctv q4_0`, `-ub 256 -b 1024`, `-np 1`, unpruned
UD-IQ1_S (256 experts), decode of a 64-token answer after two warm-up requests.

| config | decode tok/s |
|---|---:|
| `norm208`, all 256->208 experts in VRAM, no offload | **46.6** |
| unpruned 256, weights overflow into VRAM's host-visible spill | 25.1 |
| `--cpu-moe --moe-cache-mib 5500`, `GGML_VK_DISABLE_HOST_VISIBLE_VMEM=1` | 9.6 |
| `--cpu-moe --moe-cache-mib 5500`, host-visible enabled | 20.7 |
| `--cpu-moe --moe-cache-mib 3000`, host-visible enabled | 25.8 |

Load with `--cpu-moe` reports `CPU_Mapped model buffer size = 7056.00 MiB` (the experts) and
`Vulkan0 model buffer size = 1496.75 MiB` (dense + shared expert), which is what the design
intends: the sparse part in RAM, the dense part on the GPU.

## Two results that contradict the published ones

**1. Host-visible memory must stay enabled for offload.** The launcher sets
`GGML_VK_DISABLE_HOST_VISIBLE_VMEM=1`, which is right for the all-in-VRAM case and wrong here: it
halves MoE-offload throughput (9.6 vs 20.7). Any future offload experiment has to unset it.

**2. A bigger expert cache is slower here.** 5500 MiB gives 20.7, 3000 MiB gives 25.8. That is the
opposite of what GreenBoost reports on CUDA, and it suggests the Vulkan cache path is not
bandwidth-bound but occupancy-bound: filling VRAM with cache reduces whatever headroom the
staging path needs.

## The bandwidth term, computed

Each token reads 8 of 256 experts per layer over 40 layers. On this model that is ~236 MiB per
token. At the ~11-12 GB/s that GreenBoost measures for a CUDA zero-copy T2 path, that is ~20 ms,
i.e. a ceiling near 50 tok/s. At the ~2.3 GB/s implied by the 9.6 tok/s result, it is ~104 ms,
i.e. 9.6 tok/s. The measured number matches the second, so the binding term is host-to-GPU
transfer efficiency, not cache policy.

GreenBoost gets its bandwidth from a kernel module that pins 2 MB hugepages and hands them to CUDA
via `cuImportExternalMemory` (DMA-BUF) or `cuMemHostRegister`. llama.cpp on Vulkan has no equivalent
path: it stages through a host-visible buffer. This is a platform gap, not a tuning knob.

## What is harvestable from each project

**Basalt** (github.com/jesdga95/basalt) requires an NVIDIA Blackwell GPU (sm_120) and CUDA 13, so
it cannot run here. Usable ideas:

- **Per-expert rounding against input statistics**: weighted scales plus GPTQ error feedback lowers
  KLD from 0.1191 to 0.0966 at the same size (top-1 +0.99 points). Needs a BF16 or FP8 source to
  quantize from; our only source is an IQ1_S GGUF, and requantizing a lossy quant is what produced
  the broken `q1_0` builds earlier.
- **Mixed-bitrate per-expert quantization** (STQ-Trellis, 1.50 to 4.00 bpw): exactly the right shape
  of idea for this box - keep all 256 experts and give the cold ones fewer bits instead of deleting
  them. Arithmetic does not close, though: at 250K the expert budget is ~6370 MiB against 7570 for
  all 256. Putting the coldest 48 at `q1_0` instead of IQ1_S saves ~454 MiB, and ~1200 is needed.
- **Architecture reference**: 40 layers = 30 gated delta-net (linear attention) + 10 QSA sparse
  attention with an indexer, 16 heads with 2 KV heads of 256, 4 hyper-connection streams of rank
  256, PLE on the second layer, 256 routed experts top-8 plus one shared. This explains why our KV
  at 250K is only ~1.7 GiB: only 10 of the 40 layers carry an attention cache.
- **PLE rows read from SSD** (`--ple-io direct`) instead of holding the table in RAM. We already do
  the equivalent with a CPU mmap of `per_layer_token_embd`.

**GreenBoost** (gitlab.com/IsolatedOctopi/greenboost) is a CUDA shim plus a kernel module on Linux,
so it also cannot run here. Its value is the measurement it publishes: Qwen3.8-35B-A3B on a 12 GB
card goes from 54 to 104-115 tok/s with `--moe-cache-mib` (upstream llama.cpp PR 29887), and
118-138 with MTP depth 2, while using *less* VRAM. That is the same model shape as ours and the
same flag we already have, which is why it was worth testing. It did not reproduce on Vulkan, for
the reason in the bandwidth section.

## Conclusion

At a 250,112-token window on this card, 46.6 tok/s with 208 of 256 experts selected by router norm
and 7/8 on the code gate remains the best measured configuration. MoE offload to host RAM tops out
at 25.8 tok/s, and the gap is a missing zero-copy path that would need a kernel driver, not a flag.

The next honest step past 46.6 is not memory layout. It is the per-token base cost: at 250K the
same model decodes at 46.6 while at 64K it decodes at 47.3, so context is nearly free and the
bottleneck is the ~21 ms of decode work itself.
