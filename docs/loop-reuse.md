# Loop-aware weight reuse: dependency proof, byte math, verdict

Date: 2026-11-27. Track C of the 24h program. Method: static analysis of llama.cpp
b12810 `src/models/inkling2-loop.cpp` and `src/models/inkling2.cpp`, plus exact byte
accounting from the GGUF tensor table. No GPU run. Raw numbers:
`results/raw/loop-bytes.txt` (produced by `scripts/loop_bytes.py`).

## Verdict

**No legal schedule reuses or overlaps the repeated reads of a core layer's weights.**
The loop is not a wavefront. It is a three-step fixed-point iteration, and every layer
of pass p+1 depends on the *last* layer output of pass p through the learned
depth-attention message. The exact forbidding edge is:

```
Y_p = output of physical layer 17 in pass p
  -> bank_out of mix(bank, bank_out, msg_query)
  -> control() on every Q, K, V and FFN input of every layer in pass p+1
```

Pass 1 layer 6 cannot start before pass 0 layer 17 completes. No layer of pass 1 can.
There is no partial start either: all four inputs of a looped layer are gated by the
message, so nothing of the layer can run early.

The weight-only saving, if the barrier did not exist, would be **690 MB/token** (one
core pass), taking 7.47 GB/token to 6.78 GB and the 255 GB/s ceiling from 34.2 to
37.6 tok/s. Removing two core passes would reach 41.9 tok/s at 255 GB/s. Both are
illegal. Skipping a pass *entirely* would also remove that pass's KV slots (1.15 GB),
which is a model change and is treated separately as a quality-gated experiment.

The legal loop-aware win is not weight reuse, it is **visit-aware expert placement**:
pin the 3x-read core experts (3.74 GB) and stream only the 1x-read prelude/postlude
experts (~0.22 GB/token). This cuts cold expert traffic roughly in half at the same
VRAM budget.

**Correction to the handoff.** Section 0c says "every physical layer runs twice".
False. The GGUF says `loop.start=6, loop.end=18, loop.count=3`: the 12 core layers run
three times, the 6 prelude and 6 postlude layers run once. Total visits are still 48
(6 + 36 + 6), so the byte total is close to the 2x24 estimate, but the graph is
`6 + 3x12 + 6`, not `2x24`. This matters for placement and for where the barrier is.

## 0. Actual loop shape and bytes

GGUF metadata (`scripts/gguf_meta.py`, 744 tensors, 63 metadata keys):

| Key | Value |
|---|---|
| `inkling2_loop.loop.start` | 6 |
| `inkling2_loop.loop.end` | 18 |
| `inkling2_loop.loop.count` | 3 |
| `inkling2_loop.attn_res.block_size` | 6 |
| `inkling2_loop.block_count` | 24 |
| `inkling2_loop.expert_count` | 128 |
| `inkling2_loop.expert_used_count` | 8 |

The cache-slot formula in `inkling2-loop.cpp:24` is
`n_slot = n_layer + (n_passes - 1) * (core_end - core_start) = 24 + 2*12 = 48`.
A 2-pass loop over all 24 layers would also give 48 slots, which is why the handoff
read it as 2x24. The `loop_*` tensors exist only in `blk.6` through `blk.17`, which
settles it: the core is 12 layers, visited 3 times.

| Section | Layers | Visits | Weight reads/token |
|---|---|---:|---|
| Prelude | 0-5 | 1 | 1x |
| Core | 6-17 | 3 | 3x |
| Postlude | 18-23 | 1 | 1x |

Visit-weighted per-token traffic from the exact tensor sizes (decimal MB, 1 MB = 1e6
bytes; MiB in the raw file):

| Component | MB/token | Notes |
|---|---:|---|
| Attention weights | 1,246.1 | 3x core + 1x outer |
| Experts, 8/128 active | 920.4 | 700.7 core + 94.2 prelude + 125.4 postlude |
| FFN dense / router | 57.1 | |
| Loop control (F32) | 341.1 | 3 x 113.7 MB |
| Output head | 246.1 | once |
| **Weights total** | **2,810.7** | |
| KV q4_0 at 500K | 4,655.2 | 4,608 global + 47 SWA |
| **Total** | **7,465.9** | |

At the measured 255 GB/s attention rate: **29.28 ms = 34.16 tok/s** ceiling. The
handoff's 7.21 GB / 28.3 ms / 35.3 tok/s is within 3.5%; the difference is per-layer
rounding (the exact attention sum is 1.246 GB, not 1.17 GB) and the 47 MB of SWA KV.

Resident set (not traffic) is smaller: dense 1.00 GB, all experts 7.25 GB, KV 4.655 GB.

## 1. What `bank` contains

Relevant code (`inkling2-loop.cpp:87-115`, `inkling2.cpp:191-206, 263-273`):

```cpp
for (int il = 0; il < start; ++il) {          // prelude 0..5
    cur = build_layer(il, il, cur, blocks);
}
auto * prelude = cur;                         // X6
const auto prelude_blocks = blocks;           // [input_0]

for (uint32_t pass = 0; pass < m.n_passes; ++pass) {
    std::vector<ggml_tensor *> bank;
    ggml_tensor * bank_out = nullptr;
    if (pass > 0) {
        bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
        bank_out = cur;
        cur = prelude;
        blocks = prelude_blocks;
    }
    for (int ip = start; ip < end; ++ip) {
        ...
        cur = build_layer(il, ip, cur, blocks,
                          mix(bank, bank_out, loop.msg_query), &loop);
    }
}
```

`blocks` is the list of residual-stream states at attention-residual block starts.
For this model the block size is 6, so the starts are layers 0, 6, 12, 18 (and 24).

- Prelude: pushes `input_0`. `prelude_blocks = [input_0]`.
- Pass 0: pushes `X6` (input to layer 6) and `X12_0` (input to layer 12).
  `blocks = [input_0, X6, X12_0]`.
- Pass 1: `bank = blocks[2:] = [X12_0]`, `bank_out = Y0` (output of layer 17).
- Pass 1: `blocks` resets to `[input_0]`, then pushes `X6` and `X12_1`.
- Pass 2: `bank = [X12_1]`, `bank_out = Y1`.
- Pass 2 output `Y2` feeds the postlude 18..23.

So `bank` excludes the first core block's input (`X6`) and contains exactly the later
core block boundaries. With a 12-layer core that is one state, `X12`. `bank_out` is
the previous pass's *last core layer* output, not the postlude output.

`mix` is a softmax attention over the normalized bank rows plus `bank_out`, with the
physical layer's `loop_msg_query` as 4 queries. The result is 4 messages (Q, K, V,
FFN), each a convex combination of `X12_p` and `Y_p`. The softmax denominator includes
`exp(score(Y_p))`, so every message depends on `Y_p` for every layer.

## 2. Dependency graph and the barrier

```
                    X6  (prelude output, used by all three passes)
                     |
  pass 0:  L6 -> L7 -> ... -> L11 -> X12_0 -> L12 -> ... -> L17 -> Y0
                                                                    |
                              bank edge: {X12_0, Y0} -> M1_i for every i in 6..17
                                                                    |
  pass 1:  L6 -> L7 -> ... -> L11 -> X12_1 -> L12 -> ... -> L17 -> Y1
                                                                    |
                              bank edge: {X12_1, Y1} -> M2_i for every i in 6..17
                                                                    |
  pass 2:  L6 -> L7 -> ... -> L11 -> X12_2 -> L12 -> ... -> L17 -> Y2
                                                                    |
  postlude: L18 -> ... -> L23 -> output mix -> norm -> head -> sample
```

Edges inside a pass: `L_i -> L_{i+1}` (residual stream).
Edges across a pass: `Y_p -> M_{p+1,i}` and `X12_p -> M_{p+1,i}` for all `i`.
Edges into a layer: `M_{p,i} -> control -> every Q/K/V/FFN input of L_i`.

**Lemma.** For p in {0,1}, no layer of pass p+1 can start before `L17` of pass p
completes.

Proof.

1. In `build_layer`, `messages != nullptr` for every looped layer. For j in {0,1,2},
   `inputs[j] = control(inputs[j], message(LOOP_CTRL_Q+j), ...)`, and the FFN input
   is `control(ffn_inp, message(LOOP_CTRL_FFN), ...)` (`inkling2.cpp:330-335, 410-412`).
2. The message tensor comes from `mix(bank, bank_out, loop.msg_query)`, built once per
   layer in the pass > 0 branch (`inkling2-loop.cpp:113`).
3. `mix` computes `softmax(states * query)` over all rows of `[bank; bank_out]` and
   returns `scores * states`. `bank_out` is a row, so every message value depends on
   it (its softmax weight is nonzero for finite scores).
4. `bank_out = cur` at the end of the previous pass, i.e. the output of layer 17.
5. Therefore every layer of pass p+1 has a data dependence on layer 17 of pass p.
6. The first layer of pass p+1 therefore cannot start before that output exists.

QED.

The cut vertex is `Y_p`. Removing `X12_p` alone would still leave the barrier; the
final output is the binding constraint. `X12_p` is available after layer 11, so absent
`bank_out`, pass 1 could have started after layer 11 (a 6-layer-deep wavefront). But
even then pass 1 layer 6 would run 5 layers after pass 0 layer 6, so the same layer's
weights would still be ~290 MB of traffic away, 3.6x the cache. The only adjacent
cross-pass pair is pass 0 layer 17 and pass 1 layer 6, which are different layers. The
brief's "run pass 0 layer i, then pass 1 layer i" is not reachable even without the
barrier, because pass 1 layer i needs pass 1 layer i-1 first. The `bank_out` edge
extends the dependency from layer 11 to layer 17 and removes the 6-layer wavefront too.

Consequences:

- The earliest start of pass 1 layer 6 is the completion of pass 0 layer 17. Not
  layer 18, and certainly not "pass 0 layer 24" (there is no pass 0 postlude; the
  postlude runs once, after pass 2).
- No pass-1 layer can start earlier than pass-0 layer 17, because all of them consume
  the same `bank_out`. There is no layer whose message happens to skip it.
- The precomputable part of pass-1 layer 6 is only the residual `mix(blocks, cur,
  attn_res_query)` and an RMS norm, a few thousand MACs. It is not worth scheduling.
- The legal topological order is a single chain of 48 layer evaluations
  (6 prelude + 36 core + 6 postlude), plus the head. There is no parallelism across
  visits. The loop is a recurrence, not a pipeline.

Answer to question 2: **no**, pass 1 layer i cannot start before pass 0 finishes its
core. The exact edge is `Y0 -> mix -> control -> inputs`, and it is present for every
pass-1 layer.

## 3. Cache reuse: residency does not help

VRAM residency is not reuse. In the all-GPU case the weights are already in VRAM; every
GEMV still pulls them through L2/DRAM. Only on-chip retention avoids the read, and the
on-chip cache is 80 MB. That is the constraint analyzed here.

Per-core-layer active set (weights actually read per visit, 8/128 experts, MiB):

| Layer | Active MiB | Layer | Active MiB |
|---|---:|---|---:|
| 6 | 51.28 | 12 | 52.17 |
| 7 | 53.60 | 13 | 53.60 |
| 8 | 59.50 | 14 | 50.54 |
| 9 | 60.77 | 15 | 51.26 |
| 10 | 55.07 | 16 | 51.63 |
| 11 | 61.09 | 17 | 57.82 |

Mean 57.5 MB, min 50.5 MB, max 61.1 MB. One layer fits in the 80 MB Infinity Cache
(the handoff says 96 MB, which is the 6700 XT; the 10 GB RX 6700 is 80 MB). Two
adjacent layers need 115 MB and do not fit.

The reuse distance is the killer. Between the end of visit p of layer i and the start
of visit p+1 of the same layer there are always exactly 11 other core layer visits
(layers i+1..17, then 6..i-1). That is:

- 627-637 MB of other core-layer weight reads;
- plus 588-1,163 MB of KV reads, depending on whether the gap spans the two global
  core layers (11 and 17). At 500K each global slot is 576 MB.

So the minimum traffic between two reads of the same weights is **1.21-1.80 GB**,
which is 15-22x the 80 MB cache. An ideal LRU cache retains the last ~1.4 layers
(80/57.5); the target layer was touched 11 layers ago, so it is gone with certainty.

There is a stronger, policy-independent bound. A cache of C bytes can hold at most C
bytes of weights. Even a clairvoyant cache that knows the whole schedule can therefore
avoid at most C bytes of re-reads per pass, no matter which layers it pins. With
C = 80 MB and a 690 MB pass, the absolute upper bound is 80/690 = 11.6% of one pass,
or 240 MB/token across the three passes (3.2% of total traffic). The wavefront saving
of 690 MB/token would need 690 MB of cache, 8.6x the card's capacity. The 4.6 GB/token
KV stream, which also flows through the cache, makes the practical number far smaller
than the bound.

Even if the barrier were removed, a pass-0/pass-1 wavefront would still not work:

- Layer i (57.5 MB) + layer i+1 (57.5 MB) = 115 MB > 80 MB, so layer i would be
  partially evicted before pass 1 layer i runs.
- For the two global core layers (11 and 17), the intervening KV read is 576 MB,
  seven times the cache, so the weights are guaranteed evicted.

Therefore the wavefront, even if legal, would save at most a fraction of one pass, and
only on SWA layers. The clean 690 MB saving is not physically reachable.

Answer to question 3: keeping the layer resident in L2/Infinity Cache between passes
does not work at 24 layers, and it does not work at 12 core layers either, because the
gap is 11 visits and 1.2-1.8 GB of intervening traffic.

## 4. Byte math and expected tok/s

Current exact total: 7,465.9 MB/token. At 255 GB/s: **29.28 ms = 34.16 tok/s** byte
ceiling. Measured serial floor (handoff): 33.8 ms = 29.6 tok/s, because the expert
kernels run at 57-125 GB/s, not 255.

Hypothetical weight-only reuse (same three passes, second/third weight read served
from cache, KV unchanged):

| Case | MB/token | 255 GB/s | measured-rate estimate |
|---|---:|---:|---:|
| Current | 7,465.9 | 29.28 ms, 34.2 tok/s | 33.8 ms, 29.6 tok/s |
| One core pass of weights removed | 6,775.6 | 26.57 ms, 37.6 tok/s | 29.7 ms, 33.7 tok/s |
| Two core passes removed | 6,085.3 | 23.86 ms, 41.9 tok/s | 25.6 ms, 39.1 tok/s |

The measured-rate column subtracts per-component times: one core pass is 233.6 MB of
experts (~2.3 ms at 100 GB/s), 328.8 MB of attention (~1.3 ms), 113.7 MB of loop
control (~0.45 ms), and 2.4 MB of FFN. Two passes subtract twice that.

So even the illegal best case (a single-pass core) lands at ~39 tok/s under the real
kernel rates, not 40. Loop reuse cannot be the path to 40 or 50 on this card.

Pass elimination is different: skipping a pass removes its KV slots too. One core pass
carries two global slots (layers 11 and 17), 1,152 MB of KV at 500K. A full early exit
after pass 1 would therefore save 690 MB of weights + 1,152 MB of KV = 1,842 MB,
taking the total to 5,624 MB and 22.05 ms = 45.3 tok/s at 255 GB/s (measured-rate
~39.7 tok/s). That is a model change, not a legal schedule; it is gated on the
convergence measurement in section 5.5.

## 5. Prototype plan for the Rust engine

Do not build a wavefront scheduler. Build the exact graph with the pass barrier, a
visit ledger that can falsify the proof, and the legal loop-aware wins below.

### 5.1 Exact scheduler, buffers, sync points

Rust-shaped pseudo-code for one decode step:

```rust
// Loop shape is fixed by GGUF: prelude 0..5, core 6..17 x3, postlude 18..23.
fn decode_step(x: &mut Buf, kv: &mut KvCache, bank: &mut Bank, w: &Weights) {
    for il in 0..6 {
        layer(il, x, kv.slot(il), None, w);
    }
    let x6 = x.snapshot();                 // 2304 f32 = 9 KB

    for pass in 0..3 {
        x.copy_from(&x6);                  // every pass starts from the prelude output
        let mut x12 = None;

        for ip in 6..18 {
            if ip == 12 {
                x12 = Some(x.snapshot());  // bank entry, copied before x is overwritten
            }
            let msg = if pass == 0 {
                None
            } else {
                Some(mix(bank.x12, bank.y, &w.msg_query[ip]))   // 4 x 2304 f32
            };
            // HARD BARRIER is implicit: msg needs the previous pass's Y.
            layer(ip, x, kv.slot(slot(pass, ip)), msg, w);
        }

        // pass barrier: copy the two tensors the next pass will consume
        bank.x12 = x12.unwrap();
        bank.y = x.snapshot();
        // submit + wait; no pass p+1 work may be enqueued before this point
    }

    for il in 18..24 {
        layer(il, x, kv.slot(il), None, w);
    }
    head(x);
}
```

Buffer lifetimes:

| Buffer | Size | Lifetime |
|---|---:|---|
| `x` residual stream | 9 KB | whole step |
| `x6` prelude snapshot | 9 KB | prelude end to pass 2 end |
| `bank.x12` | 9 KB | pass boundary to next pass end |
| `bank.y` | 9 KB | pass boundary to next pass end |
| `msg[4]` per layer | 36 KB | one layer |
| expert staging | <= 24.4 MB/layer | one layer, double-buffered |
| KV slots | 8 global x 576 MB + 40 SWA x 1.18 MB | persistent |

Sync points: after the prelude; after layer 17 of each pass (copy `bank.x12` at layer
12 and `bank.y` at 17); after pass 2; inside a layer, after attention (before the
router) and after the router (before the expert gather). The pass barrier is the only
one that cannot be moved. Do not enqueue pass p+1's first kernel in the same command
buffer before the `bank.y` copy completes.

### 5.2 Visit ledger: falsify the proof on real hardware

Instrument every visit with `(pass, phys_layer, t_start, t_end, bytes_read, kv_slot)`.
The proof predicts:

- pass 0 layer 17 ends before pass 1 layer 6 starts (timestamp ordering);
- per-visit time for the same layer is equal across passes within noise (no cache
  benefit);
- bytes read per core visit are 51-61 MB regardless of pass.

If pass 1 or 2 is measurably faster for the same layer, the cache model is wrong and
the barrier deserves a second look. This is a cheap experiment: no new kernels, just
timestamps around the existing dispatches. Gate: pass 1 layer i time <= 0.95x pass 0
layer i time would be evidence of reuse; expect 1.00x.

### 5.3 Visit-aware expert placement (the legal win)

The 3x core layers deserve 3x priority for VRAM residency. Current llama.cpp
`--n-cpu-moe N` places layers by index and does not know visit counts, so it can
offload core layers that are read three times.

Budget at 500K from the exact numbers:

```
KV                      4.655 GB
dense resident          1.002 GB   (attention 0.586 + ffn 0.057 + loop 0.114 + head 0.246)
core experts            3.737 GB   (layers 6..17, all 128 experts each)
token embd              0.246 GB
workspace               0.300 GB
----------------------------------
total                   9.940 GB   (card 10.74 GB)
spare for outer experts 0.800 GB
```

Cold expert traffic:

| Policy | Cold MB/token | At 12.7 GB/s PCIe | At 40 GB/s CPU |
|---|---:|---:|---:|
| Proportional 4.2 GB cache (58% of all experts) | ~386 | 30 ms | 9.7 ms |
| Visit-aware: all core + 0.46 GB outer | ~191 | 15 ms | 4.8 ms |
| Visit-aware with the 0.8 GB spare above | ~170 | 13 ms | 4.2 ms |

Placement pseudo-code:

```rust
// priority = visits(il) / expert_bytes(il); core layers are 3x, outer 1x
let mut budget = vram_expert_budget;   // after KV + dense + embd + workspace
for layer in layers_sorted_by_priority_desc() {
    if layer.expert_bytes <= budget {
        pin_all_experts(layer);        // resident, zero cold reads
        budget -= layer.expert_bytes;
    } else {
        pin_fraction(layer, budget);   // hottest experts only
        budget = 0;
    }
}
// Expected: core 6..17 fully pinned; prelude/postlude streamed or CPU-computed.
```

This is legal, exact, and directly uses the loop's visit counts. It does not reduce
the GPU's read of the pinned core weights; it reduces the PCIe/CPU cold path. The
handoff's 0.406 GB cold estimate assumes proportional coverage; the loop-aware number
is ~0.17-0.19 GB at the same budget. Gate: measure cold bytes/token and end-to-end
tok/s with `--n-cpu-moe` replaced by a visit-aware placement (or the Rust engine's
equivalent).

### 5.4 F16 loop-control tensors

The 12 core layers carry 12 loop-control matrices each, all F32 in the GGUF:
108.4 MiB resident, read 3x = 341.1 MB/token (4.6% of total traffic). Converting them
to F16 at load halves the read to 170.5 MB/token, saving 0.67 ms at 255 GB/s. They are
not part of the 2-bit weight budget, so this is not "further quantization" of the
model; still, check quality at 128K. This is a small, safe win, not a path to 40.

### 5.5 Convergence and routing probes (quality-gated, approximate)

Two measurements are worth doing because they are cheap and could be large:

1. **Pass convergence.** Dump `Y0`, `Y1`, `Y2` and the four `mix` messages for a real
   128K prompt. Compute `||Y2-Y1||/||Y1||` and the logit delta after the head. The
   loop starts all three passes from the same `X6`, so it is a fixed-point iteration.
   If pass 2 is within noise of pass 1, an early exit saves 690 MB of weights plus
   1,152 MB of KV (1.84 GB, ~8.5 ms at 255 GB/s), the only loop-specific change that
   could reach 40+.
2. **Routing stability.** Dump the top-8 expert IDs per visit and compute the Jaccard
   overlap between passes for each layer. Routing is `sigmoid(W_r * ffn_inp + b)` with
   a top-8; pass 1/2 inputs differ through the control, so the sets are not guaranteed
   equal. If they are highly stable, the expert *addresses* repeat, but the bytes are
   still read; stability helps only a host-side cache, not GPU bandwidth. Do not build
   a prefetcher on this: the next pass is 11 layers away, and two-queue overlap is
   already measured negative.

Instrumentation sketch: add a debug branch in `build_layer` that records `l_out` and
`selected_experts` (from `build_moe_ffn`) in a side vector, mark them as graph outputs,
and read them with `ggml_backend_tensor_get` after `graph_compute`. Run CPU-only at 4K,
8-16 tokens. Gate: if `||Y2-Y1||/||Y1|| > 0.05`, drop the early-exit idea; if < 0.01,
run a 128K quality check before claiming it.

Prior art, for context only (none of it is measured on this checkpoint): recurrent-depth
models are trained to converge, and convergence-based halting is a standard knob
(Fixed-Point Reasoners, arXiv:2606.18206; Looped Reasoning Finishes Earlier Than You
Think, arXiv:2610.18174; Geiping et al., arXiv:2502.05171). LoopFold
(arXiv:2610.35556) parallelizes loops by predicting later-loop inputs and correcting
them, which is the trained version of the "predict `bank_out`" idea rejected in section
6; it requires training the predictor and corrector, so it does not apply to a frozen
2-bit GGUF. The probe above is the gate for this model.

### 5.6 What not to build

- A wavefront scheduler. Section 2 proves it cannot start any pass-1 work early.
- A "keep layer i in L2" scheme. Section 3 shows the gap is 15-22x the cache.
- A prefetcher keyed on routing. It cannot cross the 11-layer gap, and overlap is
  negative on this driver.
- KV sharing between passes. Each visit has its own KV slot and its own K/V values
  (`build_attn(..., il)` uses the visit's cache slot); the values differ because the
  control changes the layer inputs. Not shareable.

## 6. Rejected alternatives

| Idea | Why it fails |
|---|---|
| Reverse pass-1 layer order to meet layer 17 first | Layer i+1 depends on layer i's output; reverse order changes the model. |
| Start pass 1 after `X12_0` (layer 11), before `Y0` | Every message needs `bank_out = Y0`; softmax includes it. |
| Predict `Y0` and correct later | Correction requires the full layer; prediction error is unbounded, no exact fallback cheaper than recompute. |
| Keep layer i weights in Infinity Cache across passes | 11 intervening visits, 1.2-1.8 GB of traffic, 15-22x the 80 MB cache. |
| Overlap pass 0 layer i+1 with pass 1 layer i | Pass 1 layer i cannot start before layer 17; the closest pair is pass 0 layer 17 and pass 1 layer 6, which are different layers. |
| Share KV between passes | Different K/V values per visit; 48 distinct slots are required. |
| Prefetch next pass's experts from routing | Next pass is 11 layers away; prefetched lines are evicted; overlap measured negative. |

## 7. Verdict and next gates

1. The loop is a hard serial recurrence. The `Y_p -> mix -> control` edge forbids any
   cross-pass overlap, for every layer, not just the first.
2. The weight-only saving is 690 MB/token per eliminated core pass, 9.2% of traffic.
   At 255 GB/s that is 34.2 -> 37.6 tok/s; with two of the three passes removed,
   41.9 tok/s. Illegal.
3. Cache residency cannot deliver it: the reuse distance is 11 layer visits and
   1.2-1.8 GB, versus an 80 MB Infinity Cache.
4. The legal loop-aware win is visit-aware expert placement: core experts 3x priority,
   cold traffic ~0.17-0.19 GB/token instead of ~0.39-0.41 GB at the same VRAM budget.
   Implement this in the Rust engine's expert cache before any other loop work.
5. The only loop-specific change that could reach 40+ is an early exit after pass 1,
   worth 1.84 GB/token including KV. It is a model change; measure pass convergence
   and quality before considering it.
6. The path to 40/50 remains sparse KV (Track A) and multi-token verification
   (Track B), not loop reuse.

## Appendix: source map and artifacts

- `build/llama-b12810/src/models/inkling2-loop.cpp:24` slot formula, `:87-115` graph.
- `build/llama-b12810/src/models/inkling2.cpp:191-206` `mix`, `:263-273` `control`,
  `:298-438` `build_layer`, `:408-428` MoE call.
- `build/llama-b12810/src/llama-graph.cpp:2362-2528` `build_moe_ffn` (router, top-k).
- Raw bytes: `results/raw/loop-bytes.txt`.
- Scripts: `scripts/gguf_meta.py`, `scripts/gguf_layers.py`, `scripts/loop_bytes.py`.
- No GPU run; no change to `docs/MASTER-HANDOFF.md`.
