# Keyhole harvest: the architecture we kept describing, already running on Windows+Vulkan+AMD

Read 2026-12-10. Source: <https://github.com/iTroy0/Keyhole> (Apache-2.0).
Rust + **Vulkan (wgpu)** + Windows 11 + AMD. Runs **Qwen4-35B-A3B**, the same model we are fighting.

## Their numbers on a comparable box

RX 7900 GRE 16 GB, Ryzen 7 7800X3D, 32 GB DDR5, NVMe, Windows 11. Same model files as llama.cpp,
1,354-token code prompt, greedy, 3,000-token replies:

| workload (Qwen4-35B-A3B) | Keyhole | llama.cpp Vulkan |
|---|---:|---:|
| writing | **244.4 tok/s** | 45.5 |
| reading a 100,000-token prompt | **1,219 tok/s** | not run |
| Qwen3.8-Flash-Next 102 GB: writing | 61.5 | 5.3 |

Their exact mode (no stand-ins) is 36-73 tok/s; the 244 is their default mode, which stands in for
experts only the SSD holds and keeps the same most-likely token at 233-244 of 249 positions.
Those are their measurements on their hardware, not ours.

## Mechanism 1: the KV and the experts share one room (this is our sub-8,500 answer)

From `docs/architecture.md`:

> Only the 12 attention layers keep keys and values: 52 KB a position, 49 KB of it keys and values.
> Taken at load for 131,072 positions, that room left 1,165 experts in VRAM where the load that
> shares the room holds 3,470 at the same context. So the room is shared: each of the 24 key and
> value buffers **also holds the VRAM experts of two expert layers, in the part the context has not
> reached**. An expert is exactly 1,350 positions of one buffer. Every 1,350 positions the keys
> reach one more slot: 24 experts leave VRAM and 24 move to other slots, in about 1 ms, and
> **nothing is allocated or freed after the load**.

| context | experts in VRAM at load | at a full context |
|---|---:|---:|
| 65,536 | 3,537 | 2,385 |
| 131,072 | 3,470 | 1,142 |

This is the demand-paged KV we kept listing as future work, done *without* a pager: the KV grows
into space that already belongs to experts, and experts give way as the context fills. There is no
separate 1,717 MiB KV reservation and no sub-8,500 ceiling to hit - the budget is fixed at load and
re-partitioned as the conversation grows.

It also tells us the cost honestly: a full context still costs speed, because it evicts experts.

## Mechanism 2: Vulkan events instead of graph splits (their CPU/GPU overlap)

> The hand-off. A written token's GPU work is one submission, made during the token before. The two
> meet through memory that both keep mapped and **two Vulkan events a layer**: the GPU waits inside
> the submission for each layer's CPU sum, so **nothing is read back and nothing submitted between
> layers**.

> GPU and CPU at once... **No expert crosses the PCIe bus to be computed.**

Per-token breakdown from a real session of 110 requests (29.42 ms/token): layers 26.89 ms
(encoding+submitting 4.42, **idle until the picks 6.47**, CPU experts from RAM 9.88, waiting for
reads 4.93, experts read and summed 1.10), moves 0.98, rows 0.67, logits 0.42.

That is exactly the overlap our llama.cpp cannot express: our offloaded layers are graph splits with
a full backend synchronize each, so GPU_time + CPU_time instead of max(GPU, CPU).

## Mechanism 3: one mapped spare, and a measured warning that matches our problem

> The experts' VRAM buffers mapped for the CPU, on Qwen4-35B-A3B (measured, 2026-12-04). **Past
> about 2,900 of its experts (9.7 GB) in mapped buffers, the GPU's experts take twice as long (9.34
> ms a token for 4.32)** and the code reply is written at 52.7 tok/s for 72.9 and 73.4 with
> `KEYHOLE_BAR=0`; under that size the mapped buffers are as fast. Its `chat.sh` words set
> `KEYHOLE_BAR=0`.

This is direct evidence for the residency effect we suspected: mapped (host-visible) VRAM buffers
past a threshold roughly double GPU time, and the fix is to stop mapping them and use the copy
engine. Our runs map 5.7-7.6 GB, under their 9.7 GB threshold, which is consistent with our fast
configs working at all.

## Mechanism 4: cheap context tricks we have not done

- **Checkpoints**: 118 MB each in RAM (36 linear-attention states + conv windows + n-gram history),
  up to 8, **4.7 ms to keep and 4.3 ms to restore**. A reply sent back with one word changed re-read
  47 tokens in 0.97 s instead of 3,409 in 31.61 s.
- **Drafts from the context** (prompt lookup, up to 7 a pass) *beside* the model's own head: 7.4
  tokens per pass on a file being written again.
- **KV in 16 bits past 131,072 positions** (`KEYHOLE_KV16`), as a capacity trade.
- **A busy workgroup** that keeps the card's clock up while a piece waits for CPU experts.
- **Two long pieces through the layers together** (`pairs`): GPU runs one piece's layer while the CPU
  computes the other's experts - a 12,500-token prompt read in a quarter less time.

## Mechanism 5: the negative-results file is worth more than most papers

`docs/negative-results.md` is ~1,000 lines of measured-and-rejected work with numbers. Directly
relevant to us:

- **Prefetching experts from the next layer's router** (their version of our prefetch idea): the next
  router finds 62% of that layer's picks, but only 18-31% of the named-but-missing experts are then
  picked. 5 ahead gave 20.3 tok/s for 21.6; 10 two layers ahead, 14.0. **Removed.**
- **More drafts per pass**: 5 and 7 gained nothing on code (45.3 and 42.5 vs 45.24 with 3), because
  the CPU cost per position does not fall with pass length. Matches our MTP d2 > d4 result.
- **Reading experts from SSD in one piece per expert**: nope, the time is bytes over the drive rate.
- **A GPU cache of the CPU's next experts** (the "processor's cache as a tier"): promises 3.7%
  saving, measured 1.1-1.7%, not kept.
- **3-bit experts in RAM**: as far from exact as never-waiting for half the savings, and no faster
  under it.
- **All fixed weights in 4 bits**: KL 0.27 vs llama.cpp's and 88% same-top-token - i.e. the fixed
  weights are where quality lives, which is why they keep them at 8 bits.

## Can we run it here?

Constraints from their README: "Needs Windows 11, an AMD GPU with **16 GB**, 32 GB of RAM and an
NVMe SSD, the only setup tried so far." Our card is 10,224 MiB, so we are below their tested floor.

Two practical blockers beyond that:

1. **Our model file is IQ1_S, which their kernels do not implement.** They support IQ4_NL, IQ4_XS,
   Q4_K/Q5_K/Q6_K and Q8_0. Running Keyhole means their UD-IQ4_XS file (32 GB download) instead of
   our 18.43 GB IQ1_S, i.e. a *bigger* model on a *smaller* card.
2. With 10 GB total and ~1.2 GB to the desktop, VRAM would hold on the order of 1,900 experts
   (their 2,900-expert mapped-buffer threshold is above that, which is in our favour). Their own
   table at 1,899 experts in VRAM shows a 10,000-token prompt read at 680-732 tok/s; they do not
   publish a reply speed at that expert count.

**So: not a guaranteed win, but it is the only implementation of this architecture on our OS and
backend, and it is a 47 MB download plus a 32 GB model.** It is worth a try as a parallel track,
because if it runs at all it solves the problem we have been failing to solve in llama.cpp: experts
across three tiers, CPU and GPU concurrent, KV sharing the expert room.

## What to port if we stay in llama.cpp

Ranked by expected value for 250K + sub-8,500 + 80-100:

1. **Shared room for KV and experts.** Removes the 1,717 MiB KV reservation entirely: reserve one
   budget, let KV grow into expert slots as positions fill. This is the single change that makes
   sub-8,500 possible with the experts still on the GPU.
2. **Per-layer Vulkan events instead of graph splits** for CPU-computed experts. This is the
   overlap, and it is a bounded change in the scheduler compared with a full paged KV.
3. `KEYHOLE_BAR`-style policy: keep mapped VRAM below the threshold, use the copy engine above it.

## Honesty notes

- All Keyhole numbers above are **their** measurements on a 7900 GRE + 7800X3D, quoted with
  hardware and workload. Nothing here was run on our box.
- The 244 tok/s is their default (stand-in) mode, not exact mode. Exact mode is 36-73 tok/s on the
  same model, which is the honest comparison against our 7/8 code gate.
