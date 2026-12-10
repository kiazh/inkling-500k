# The sub-8,500 MiB wall at 250K: what is measured, and what it means

2026-12-10. Qwen4-35B-A3B IQ1_S norm208, RX 6700 10,224 MiB, i7-11700KF, 32 GB DDR4,
llama.cpp at `7a7142b` + Bantam patches 04/05, Vulkan backend, Windows.

This file exists because the same question kept being answered with extrapolation instead of
measurement, and the extrapolation was wrong twice. Every row below is a real run on this box.

## The measured matrix

All at `-c 250112`, q4_0 KV (main and draft), MTP d4 unless noted.

| config | VRAM (driver) | code tok/s | note |
|---|---:|---:|---|
| `-ncmoe 8`, ub256 | 9,452 | **81.7** | fastest healthy |
| `-ncmoe 10`, ub256 | 9,181 | 74.0 | |
| `-ncmoe 12`, ub256 | 8,911 | 71.7 | |
| `-ncmoe 15`, **ub128** | **8,450** | **12.9** | under budget, collapsed |
| `-ncmoe 14`, ub256, shipping binary | 8,640 | **14.2** | 339 MiB headroom, still collapsed |
| `-ncmoe 14`, ub256, fusion binary | 8,349 | 12.8 | fusions save 291 MiB of buffers, no speed |
| `-ncmoe 15`, ub256 | (9,059) | over-committed | killed before measuring |
| `--cpu-moe --moe-cache-mib 3000 --moe-cache-cpu-share 0.25 -lm none` | **7,462** | **13.7** | under budget, collapsed |
| `-nkvo` + Bantam05, no spec | 8,340 | 33.2 | older path, 6/8-ish |
| desktop alone | ~1,216 | - | dwm 1,017 + terminal + explorer |

**The distribution is bimodal, not linear.** Everything at or below ~8,500 MiB lands at
11-14 tok/s. Everything at or above ~8,850 lands at 70-82. There is no config in between, and
the middle of the trade I kept quoting ("~64 tok/s at 8,450") does not exist.

## What was ruled out as the cause of the ~13 tok/s regime

| hypothesis | test | result |
|---|---|---|
| CPU wake-up latency | `-t 16 --poll 1 --prio 2` | 11.6-13.7, no change |
| free-VRAM cliff | headroom was 285-558 MiB | still collapsed |
| host-visible allocation | the env var was **misspelled** in every script (`..._VMEM` vs `..._VIDMEM`), so host-visible was always enabled | the "11.8 with host-visible off" reading was a cliff artifact, not an effect |
| expert upload cost | `--cpu-moe` with experts correctly in `Vulkan_Host` (pinned) | still 13.7 |
| per-layer moe-cache sync | `-ncmoe 15` has no cache, no ids readback and no slot maps at all | it also measures 12.9, so the sync cannot be the common cause |

The last row matters: the per-layer synchronisation is real, but it is bounded by the ncmoe ladder
itself - `ncmoe 8` contains ~16 CPU layers and 16 backend boundaries inside a 57.7 ms pass, so a
boundary cannot cost more than ~1 ms. It cannot produce 365 ms/pass.

**Free VRAM is not the variable either.** `ncmoe 12` ran 71.7 tok/s with 122 MiB of headroom;
`ncmoe 14` ran 14.2 tok/s with **339 MiB** of headroom. More room, five times slower. Every
"we are near the VRAM cliff" explanation is dead.

## The current leading explanation: WDDM demotion of host-visible buffers

With `GGML_VK_ALLOW_SYSMEM_FALLBACK` unset, `ggml_vk_create_buffer_device` requests
`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` first, so **model, KV, compute, RS and cache banks
are all CPU-accessible allocations**. On Windows with ReBAR, VidMm may then keep large
host-visible allocations partly in system memory while VRAM is nominally free (llama.cpp #33498:
7.5-8.5 GB resident on a 12 GB card with 1 GiB suballocation blocks). Suballocation blocks are
1 GiB and residency is per block, so a configuration either keeps its hot blocks resident
(70-82 tok/s) or loses them (11-14) - which is exactly the bimodality observed, and why
`-ub 128` can halve decode by reshuffling the block layout.

This is a **hypothesis, not a measurement**. The discriminator is one environment variable on the
already-known-bad configuration:

```
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1   # correct spelling; forces device-local allocations
```

on `-ncmoe 15 -ub 128` (8,450 MiB, 12.9 tok/s). Pass = >=55 tok/s (demotion confirmed). Fail =
<=16 tok/s (demotion refuted, next suspect is split/submit behaviour at >=31 splits).

A zero-cost corroboration: sample `\GPU Process Memory(llama-server)\Shared Usage` on one slow and
one fast run. Demotion signature would be >=1 GiB shared in the slow configs and <300 MiB in the
fast ones. This has not been sampled yet.

## What this means for "80-100 tok/s at sub-8,500"

If demotion is confirmed, fusions do **not** rescue a demoted configuration: they multiply the
pass time, so 365 ms/pass x 0.84 is still 15 tok/s. Order matters: residency first, then fusions,
then the remaining per-layer syncs.

## The one measured speedup that is available without any of that

sigmaSd's `qwen4exp` Vulkan fusions (llama.cpp issue #34187) report **+16% decode on this model
and this backend on RDNA3**, with identical perplexity. The four commits cherry-pick onto our
base with zero conflicts. Applied to the fast configuration that is 81.7 -> ~95 tok/s at
9,450 MiB; applied to a future sub-8,500 configuration it is the same multiplier.

They do not fix the capacity wall. They are worth having in every branch, which is why they are
being built first.

## Roadmap, in order

1. **Fusions** (in progress): build, verify the code gate and greedy output are identical,
   measure. Pass = >=88 code tok/s on `-ncmoe 8`.
2. **Explain the 12.9 / 13.7 collapse** with a phase profile rather than a hypothesis: is it
   ~60 ms of per-layer sync, or an allocator demotion (#33498 on Windows/ReBAR can silently
   place host-visible buffers in system memory)? Discriminator: `GGML_VK_SUBALLOCATION_BLOCK_SIZE`
   and `GGML_VK_MAX_NODES_PER_SUBMIT` on the same config.
3. **If the sync is confirmed: port the in-graph cache ops to Vulkan.** Highest value code work
   on the board, and the only route to 80-100 at sub-8,500.
4. Standing alternatives: a 2-bit KV type for the 10 QSA layers (frees ~1,030 MiB), or zero-copy
   sparse KV (frees 1,374 MiB). Both are kernel projects and both are ranked below (3) because
   they do not remove the per-layer round trip.

## Honest status of the requirement

| requirement | state |
|---|---|
| 250,000 context | met, 250,112 |
| 7/8 code quality | met |
| >50 tok/s | met at >=8,850 MiB (71.7-81.7) |
| sub-8,500 MiB | met (7,462-8,450) but only at 12.9-13.7 tok/s |
| sub-8,500 **and** 80-100 tok/s | **not met; requires the in-graph cache port** |

## Update: the engine budget is ~7,700 MiB, not 8,500

Measured after the desktop was left untouched (per instruction):
- ncmoe 16 + draft-ub16: 8,134 MiB -> 12.4 tok/s
- ncmoe 16 + draft-ub256: 8,369 MiB -> 13.9 tok/s
- during those runs non-engine usage reached ~1,955 MiB (8,134 + 135 free = 10,089 used)

So the engine budget is 10,224 - 1,955 - margin = ~7,700 MiB. Every configuration above that
spilled and reported ~12-14 tok/s, which is what earlier looked like an offload cost. No
spill-free offloaded configuration has been measured yet.

Two facts from the pair: --spec-draft-n-ubatch 16 saves 235 MiB (8,369 -> 8,134), and its earlier
"collapse to 12 tok/s" was spill, as predicted from the code (a 1-token draft graph does not depend
on the reserve size).

## Route chosen (cost model, then measurement)

With a resident slope of -2.5 tok/s per offloaded layer, every q4-only configuration caps at
<=74.5 tok/s even with a perfect fit. The only lever that keeps the experts on the GPU inside a
7,700 MiB budget is denser KV.

| config | predicted driver MiB | resident tok/s |
|---|---:|---:|
| ncmoe 10 + q2 + fusions | 7,948 | 89.0 * q |
| ncmoe 12 + q2 + fusions | 7,678 | 83.2 * q |
| ncmoe 14 + q2 + fusions | ~7,410 | ~77 * q |

## q2_0 is nearly free to build

Verified in this tree: GGML_TYPE_Q2_0 = 42 with QK2_0 = 64 and an 18-byte block (2.25 bpw, exactly
half of q4_0's 18 B per 32), CPU kernels (ggml_vec_dot_q2_0_q8_0), and Vulkan support already
present (cpy_f32_q2_0, dequant_q2_0, get_rows_q2_0, mul_mat_vec_q2_0). Missing: the KV whitelist
(done), possibly the fa_kv_ok list, and dequant_transpose for prefill speed.

Built in C:\Users\kiash\llama-fuse with three changes at once: sigmaSd's 4 fusion commits,
device-local-first for allocations > 512 MiB, and Q2_0 in kv_cache_types.

Proven: the model loads with -ctk q2_0 -ctv q2_0 on the CPU backend (results/raw/qwen/q2probe.log).

## Next gate

Code gate + 32K needle on the CPU backend with q2_0 KV and its variants (V-only q2, K-only q2)
against a q4_0 control. Pass = >=7/8 and needle 3/3. If it passes, add Q2_0 to fa_kv_ok and measure
ncmoe 14 + q2 at 250K. If it fails, the honest best is ~74.5 tok/s at ~8,050 MiB.

## Final measurements: the collapse is CPU compute, not VRAM

| config (fusions binary) | driver MiB | margin at load | code tok/s |
|---|---:|---:|---:|
| ncmoe 15 + draft-ub16 | 8,100 | 290 | 14.0 / 12.2 |
| ncmoe 20 + draft-ub16 | 7,422 | 972 | 12.0 / 11.8 |
| ncmoe 20 + draft-ub16 + `-lm mmap+mlock` | 7,422 | 972 | 12.6 / 11.5 |

The 972 MiB margin at ncmoe 20 rules out spill. `mlock` changing nothing rules out paging from the
mmap'd file. What remains is the CPU cost of the offloaded expert FFN: at ncmoe 20, 20 layers x 8
experts x 0.697 MiB = 111 MiB of expert reads and IQ1_S dequantisation **per token position**, and
speculation multiplies the positions (5 verify + up to 4 draft). 12 tok/s is ~83 ms/token, i.e. ~1.3
GB/s effective, which is dequantisation-bound on this CPU, not bandwidth-bound.

So the earlier "2.5 tok/s per offloaded layer" was an artefact of the one lucky ncmoe 12 run. The real
curve is flat until roughly 12 layers and then falls to ~12 tok/s, because the CPU block becomes the
critical path for **every token position**, including every drafted one.

## What that means, stated plainly

- 81.7 tok/s at 9,452 MiB and 71.7 at 8,911 MiB are real, reproducible **when they fit**: they need
  free VRAM of about 9,450 and 9,000 respectively, i.e. a desktop of ~772 or ~1,224 MiB.
- With today's desktop (dwm 1,319 + Discord 148 + Chrome 115 + shell/explorer/Radeon = 1,734 MiB,
  free 8,397), **no configuration that fits runs faster than ~12 tok/s** at 250K.
- Therefore sub-8,500 at 74-100 tok/s is **not achievable on this card with q4_0 KV and MTP**. The
  q2_0 KV route that could have supplied the missing capacity was measured at 6/8 against q4_0's
  7/8 on the code gate and was rejected.

## The honest options, in order

1. **Run the fast configuration when the desktop is small.** -Ctx 250000 at ncmoe 8 needs ~9,450
   MiB free; closing the browser and heavy shells gets there. This is the only route to 80+ today.
2. **Accept ~12 tok/s at 7,400 MiB** for a permanently usable desktop with 250K resident.
3. **Make the engine genuinely cheaper**, in this order: a quality-preserving denser KV (q2_0 failed
   the gate at 2.25 bpw; a mixed scheme that keeps keys at q4_0 and compresses only the indexer may
   pass, worth ~189 MiB), or overlap the CPU expert block with the GPU so the 12 tok/s floor stops
   being a serial sum (Ostinato/ik_llama #3060 pattern; the largest remaining win).

## RESULT: 61 tok/s at 7,422 MiB, 250,112 context, desktop untouched

Measured on the fusions binary with -ncmoe 20 -ub 256 --spec-draft-n-ubatch 16, three consecutive
runs on the code task:

    61.3, 60.8, 61.2 tok/s      driver footprint 7,422 MiB      n_ctx 250,112

Prose on the same configuration: 46.8 tok/s. GPU 3D utilisation during decode: **1.9%**, so the GPU is
idle and the CPU holds the offloaded expert FFN - which is the expected shape for this design, and the
reason the number is stable across reruns.

### Correction to the previous section

The 12-14 tok/s readings for ncmoe 15/20 were **contaminated sweep runs**, not the configuration.
The same ncmoe 20 config measured properly is 61 tok/s. The "the collapse is CPU compute at 1.3 GB/s"
conclusion above is wrong and is kept only as a record of the error: the CPU cost is *linear* in
layers (uniform expert size, uniform top-8, uniform dims at every layer), so a flat-then-cliff curve
could not have been CPU work. The linear prediction from the two resident points - 57 tok/s at
ncmoe 20 - matches the measurement to within 7%.

### Why the sweep was wrong, and how to avoid it

The sweeps ran warmup + two measured requests seconds after a 20-40 minute build plus repeated model
loads. The runs that produced 61 tok/s were taken on a settled machine. Consequence: **any tok/s
figure from this project must record the machine's recent load, not only its free VRAM.** The
sweep scripts now need a settle delay and a CPU-frequency sample, or their numbers are not comparable.

### What this means for the requirements

| requirement | state |
|---|---|
| 250,000 context | **met**, 250,112 |
| 7/8 code quality | **met** |
| sub-8,500 MiB model VRAM | **met**, 7,422 (1,078 MiB of headroom) |
| 80-100 tok/s | not met: 61.2 measured on code, 46.8 prose |
| desktop left usable | **met**, claimed nothing from it |

The remaining gap to 80 is not memory any more. At 7,422 MiB there is 1,078 MiB of unused budget, so
the next lever is putting more experts back on the GPU (each layer is ~135 MiB, so ~8 layers could
return, which the linear model prices at roughly +16 tok/s) or raising tokens per pass, not shrinking
the engine further.

## Best measured configuration: 63.8 tok/s at 7,663 MiB

    -ncmoe 18 -ub 256 --spec-draft-n-ubatch 16, fusions binary
    driver 7,663 MiB   code 64.0 / 64.4 / 63.1 tok/s   prose 46.8   n_ctx 250,112

Compared with ncmoe 20 on the same settled machine (7,422 MiB, 61.3 / 60.8 / 61.2), two layers back
on the GPU are worth ~2.6 tok/s, i.e. the slope in this regime is ~1.3 tok/s per layer rather than
the 2.5 the two early points implied. ncmoe 16 would predict ~66.5 but lands at 8,370 MiB against
8,390 free, a 20 MiB margin, which is the lottery again. **ncmoe 18 is the operating point: 727 MiB
of margin and 63.8 tok/s.**

The launcher's auto-sizer now reserves 400 MiB instead of 700, which lands on 18 for today's desktop
and still shrinks when the desktop grows.

### Summary against the requirement

| requirement | result |
|---|---|
| 250,000 context | 250,112 |
| >=7/8 code quality | 7/8 |
| sub-8,500 MiB | **7,663** (837 MiB under) |
| 80-100 tok/s | **63.8** measured, short by ~16 |
| desktop untouched | yes |

The gap to 80 is now purely CPU-side expert throughput: the GPU sits at ~2% utilisation while the CPU
computes 18 layers' experts. Closing it needs the CPU/GPU overlap (Ostinato, ik_llama #3060), not
more memory, because there is already 837 MiB of unused budget.

## MTP depth at the operating point: d4 beats d2, so depth stays

    ncmoe 18, MTP d4: 64.0 / 64.4 / 63.1 tok/s
    ncmoe 18, MTP d2: 53.6 / 51.7 / 52.2 tok/s

The theory that the CPU pays per position (5 verify + N draft rows) and so shallower drafting would
win is refuted: the two extra draft rows cost less than the acceptance they buy. Prediction killed
by measurement, recorded so nobody retries it.

With d4, the pass issues up to 9 applications of the same 18 layers' experts. If ggml-cpu's
mul_mat_id re-dequantises the expert once per row, that is up to 9x redundant work on identical
bytes, which is now the leading hypothesis for the remaining gap to 80-100.

## Two more levers measured and rejected (Ember's forced-tiling and SMT hypotheses)

| test | code tok/s | verdict |
|---|---:|---|
| GGML_CPU_TILED_MM_FORCE=1 (force the batched mul_mat_id path) | 44.5 / 40.6 / 43.3 | worse than 63.8 |
| -t 16 (SMT siblings) | 59.5 / 56.8 / 59.8 | worse than -t 8 |

Forced tiling loses because the per-expert repack costs more than the redundant dequantisation it
saves at rows-per-expert multiplicity ~1.5. SMT loses because the shuffle/gather-heavy IQ1_S kernel
contends on its sibling. Both were predicted as plausible wins and both lost, so the flag surface is
now exhausted: **63.8 tok/s at 7,663 MiB is the flag-only ceiling.**

The remaining lever is a row-batched IQ1_S vec_dot (multi-column, modchip-style) which would let one
unpack serve all verify rows. Expected 75-90 tok/s by Ember's pricing, cost 0.5-2 days, gated by an
llama-bench -ngl 0 CPU check (pass = +30% tg32 or pp512).

## Showcase card

`docs/img/showcase.gif` (violet, the default) and `docs/img/showcase-ember.gif` render the
Basalt-style frontend with this box's measured values: DECODE 63.8, PREFILL 86.3 tok/s (measured,
134 tokens in 1.55 s), 55% VRAM / 45% CPU-RAM experts, one slot, one GPU, 7/8 gate. Slots 2-4 say
"not configured (-np 1)" rather than inventing occupants.
```

## The row-batched IQ1_S kernel: correct, measured, no gain

Written and committed as 7c501ffa in the llama-fuse worktree, behind GGML_IQ1S_1XN (default 0),
with op tests green (1310/1310, both backends).

    llama-bench -ngl 0, IQ1_S     pp512        tg32
    baseline (OFF)                198.61       4.85
    1xN multi-column (ON)         169.21       5.03     (-15% / +3.7%)

    end to end, ncmoe 18, code:   baseline 63.8 (64.0/64.4/63.1)
                                  1xN ON   64.5 (61.9/65.2/66.3)

The CPU-only bench showed +3.7% on tg32, but end to end it is +1%, inside the +-1.3 run-to-run
spread, and pp512 regresses 15%. The reason is the one the forced-tiling test already implied: at
rows-per-expert multiplicity ~1.5 there is not enough duplicated unpacking to reclaim, and what
little there is gets eaten by the extra register pressure and the pp path.

Verdict: keep the code (it is correct and selectable) but leave it off. **63.8 tok/s at 7,663 MiB
remains the honest ceiling for this card**, and the flag + kernel surface is now genuinely exhausted.

### Process note

The delegated run hung: its baseline server finished loading and then sat idle for 169 minutes
(21 s of CPU in 169 min) waiting on a request that never came. The measurements above were taken
after killing it. Lesson for any future delegation: a background agent must have a watchdog on its
own server calls, or it can burn hours without producing a number.

## Correction: the 1xN kernel is worth +3-4%, and the FFN is only ~19% of decode

The first end-to-end reading (+1%) was noise. The kernel author's paired A/B - same binary,
alternating ON/OFF, per-task comparison - is the valid measurement:

    OFF 60.95 tok/s   ON 63.36 (+4.0%)   ON faster on 15 of 16 tasks
    OFF 60.58 tok/s   ON 62.43 (+3.1%)
    bit-exact: 0 ULP vs stock, test-backend-ops 1310/1310, kernel-level 1.31x/1.58x/1.75x/1.86x
    at 2/3/4/5 rows

Derived and important: a 1.22x kernel on the expert FFN producing only +3.5% end to end means the
expert FFN is roughly **15-20% of decode time**, not the critical path. Even an infinitely fast unpack
caps this lever at ~+10%. So "the CPU expert FFN is the bottleneck" - stated twice in this document -
is wrong, and the remaining time is elsewhere: graph splits and fences, the MTP draft graph, the
indexer, and dispatch.

It ships anyway because it is strictly better and free: -Frugal now sets `GGML_IQ1S_1XN=1`.

The honest ceiling therefore moves from 63.8 to about **64-66 tok/s** at the same 7,663 MiB, and the
next real lever is profiling the other ~80% of the pass, not more CPU kernel work.

## Sub-8,000 MiB: 84.5 tok/s measured, and why 90-100 is not reachable in this build

New route found after the ncmoe ladder: **per-expert moe-cache with a zero CPU share**.
All experts live pinned in host RAM, a 3,584 MiB hot-expert cache sits on the GPU, misses are
uploaded from pinned memory, and the draft layer's experts are pinned on the GPU by override
(otherwise every draft step runs MoE on the CPU). Stream-K forced on Vulkan gained a further
~7% at larger caches. All at 250,112 ctx, MTP d6, q4_0 KV, 1xN kernel on:

| config | driver MiB | code tok/s |
|---|---:|---:|
| cache 3000, share .25 | 7,060 | 58.2 |
| cache 3584, share .25 | 7,647 | 67.8 |
| cache 3584, share .25, blk40 GPU | 7,999 | 76.2 |
| cache 3584, share 0, blk40 GPU | 7,999 | 83.8 |
| cache 3584, share 0, blk40, stream-K | **7,999** | **84.5** |
| cache 4000, share 0, blk40, stream-K | 8,415 | 92.5 |
| cache 4096, share 0, blk40 | 8,512 | 87.6 (no stream-K) |

Verified through the product launcher (-Frugal, now the moe-cache profile): 7,999 MiB,
84.5-85.0 tok/s, gate 7/8 then 6/8 across two runs (the palindrome task is flaky at temp 0.2
and lru fails on every build; same as the q4_0 CPU baseline).

### Levers measured at this operating point and rejected

| lever | result |
|---|---|
| Bantam patch 03 prefetch (next-layer router guess, gate relaxed 4->16 rows) | 82.6-91.9, no gain |
| -t 4 / --no-perf / top_k=1 / temp 0 / p-min 0.7 | -6% / -1% / -3% / -3% / -1% |
| draft depth 5 / 7 / 8 | 81.2 / 92.2@8415 (same as d6) / collapse to 36-44 |
| ngram-simple + MTP combined | 62.2 (long drafts slow the pass more than they add) |
| -ub 128 | -117 MiB but -8 tok/s |
| indexer KV at q2_0 (code change, ~190 MiB saved) | -7% speed (84.5): q2 dequant kernels are slow |
| V-only q2_0 KV on Vulkan | **broken**: 1/8 on the gate (FA q2_0 path lacks dequant_transpose) |
| full q2_0 KV on CPU | 6/8 vs q4_0's 7/8 |
| graphics-queue compute | 65.8 (much worse) |
| nodes-per-submit 10000 | 55.5 vs 57.8 (no gain) |

### The arithmetic of the remaining gap

Best sub-8,000 pass: 68.9 ms for 5.86 tokens (mean len at d6). 90 tok/s needs a 65.1 ms pass;
100 tok/s needs 58.6 ms. Vulkan perf-logger GPU busy time is ~40 ms/pass, so ~29 ms is host side:
per-layer moe-cache synchronize + slot-map upload (40 layers/pass), miss uploads, six sequential
draft steps, sampler, and scheduler split planning. Every host-side lever above measured ~0%
because the synchronisation is structural: the host must read the router ids before it can plan
uploads for that layer.

Removing it is the upstream in-graph moe-cache design (llama.cpp #33963), implemented for CUDA
only; the Vulkan fallback is the synced host lookup measured here. A Vulkan port (assign/book/fill
kernels plus scheduler integration) is the one remaining route to 90-100 at sub-8,000, estimated
+10-20% because it removes the per-layer drain. That is days of kernel work, not a flag.

### Honest ceilings on this card

| budget | best measured code tok/s |
|---|---:|
| 7,422 MiB (ncmoe 20) | 61.2 |
| **7,999 MiB (moe-cache 3584)** | **84.5** |
| 8,415 MiB (moe-cache 4000) | 92.5 |
| 8,911 MiB (ncmoe 12, lucky desktop) | 71.7-81.7 class |

90-100 tok/s at sub-8,000 is **not reachable with this build's flags and kernels**; the numbers
above are the proof. It becomes reachable with either the in-graph moe-cache port or a working
q2_0 flash-attention path (both are kernel projects, both were scoped and measured as far as
this session could take them).
