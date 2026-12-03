# Cold experts on the CPU: what the arithmetic allows

Status: **CPU-only analysis. No GPU job was launched, no build, no source edit, nothing
committed.** Every number is tagged **[M]** measured (quoted raw log or counter), **[A]**
arithmetic from quoted shapes/bytes, or **[P]** projection. The one new measurement in this
document is an offline replay of an existing router trace (marked **[M]** with its method in
§3.2); it launched no GPU work.

Working tree: `C:\Users\kiash\inkling-500k`, default branch. Token under study: the 500K
`srv30` decode token, 5.10 GB GPU bank, p50 **64.2-66.1 ms** (`results/raw/speed-500k/dense2.md`,
`results/raw/serve-500k/run.jsonl`).

---

## 0. Verdict

**Yes, the cold experts can be computed on the CPU. No, it cannot be overlapped with the
attention or the dense work — not of this token and not of the next one.** The chain is a
strict serial recurrence: `x → attn → router → experts → x'`, and `attn(i+1)` needs `x'(i)`.
The router output for visit *i* does not exist until visit *i*'s attention has finished, so
the CPU cannot be given a head start. The only concurrency in the whole token is *inside one
FFN*: CPU cold experts vs GPU hot experts, both starting at the router and both ending at
`wsum`. That window is **107-164 µs per visit** and it is the entire design space.

Arithmetic-first consequence: the prize is exactly the PCIe gather, not the expert compute.

| quantity | value | source |
|---|---:|---|
| token p50 | 65.5 ms (66.1 / 64.2 / 65.6) | [M] `speed-500k/dense2.md`, `serve-500k/run.jsonl` |
| cold bytes, answer path | 29.98 MB/token | [M] `run.jsonl` `dec_cold_mb_tok` |
| cold bytes, run average | 41.90 MB/token | [M] `dense2.md` (3,687 MB / 88 tok) |
| cold experts/token | 12.4 (= 807 misses / 65 forwards) | [M] `run.jsonl` |
| PCIe gather on the critical path | **3.3 ms** (2.4-3.9) | [M]/[A] §1.3 |
| CPU cost of those experts | **1.2-2.4 ms** at 12.6-25 GB/s | [A] §2 |
| net, CPU does all cold experts | **−1.5 to −2.9 ms/token** | [A] §3.3 |
| net, CPU+PCIe split | **−2.0 to −3.0 ms/token** | [A] §3.3 |
| net, CPU does the router | **+1.4 ms** (regression) | [A] §2.4 |
| net, CPU does all experts | **+70 ms** (regression) | [A] §2.4 |

**Net answer: 65.5 → 62.5-63.5 ms for the split policy (15.75-16.0 tok/s, +3.1% to +4.8%);
the pure offload is 0.4-1.3 ms worse and is a net regression below 12.6 GB/s.**
And that is *before* the cheaper fix for the same bytes: the already-measured pin rebuild
(§5.1) cuts cold from 27.3 to 9.95 MB/token for zero quality risk and zero new code, after
which the CPU path is worth only 0.5-1.1 ms.

Ranked (detail in §5):

| # | lever | net ms/token | risk | status |
|---:|---|---:|---|---|
| 1 | marginal pin (`serve-500k-sampled-expert-plan.txt`) | −1.4 … −1.8 | none (identical ids) | measured, not landed |
| 2 | more bank VRAM (5.25-6.0 GiB) | −0.3 … −0.8 | VRAM-tight, co-tenant | projected, build has failed |
| 3 | CPU cold experts, split with PCIe | −2.0 … −3.0 | order-change QA + mailbox | **not built** |
| 4 | async transfer-queue `gather_dn` | −0.5 … −1.3 | bit-exact | not built |
| 5 | CPU router | +1.4 | — | kill |
| 6 | CPU all experts | +70 | — | kill |

---

## 1. What the engine actually does today

### 1.1 The bank / host-store / gather path

`Bank` is 24 `LayerBank`s (`serve-500k.rs:1575-1597`). Each layer owns a device-local
`gu` and `dn` slot array sized `n_slots * expert_bytes`, where `n_slots = n_pin + 26`
(`serve-500k.rs:1714-1724`, `TAIL_SLOTS_DEFAULT = 26` at `:78`). The pinned budget is
`BANK_BUDGET = 5*1024^3 - 256*1024^2 = 4.75 GiB` (`:86`); the remainder of the 128
experts per layer is packed into a **host-visible, non-device-local** store
(`serve-500k.rs:1666-1681`, packing at `:1733-1780`). With this budget the run prints
`pin 3.56 GB + tail 1.54 GB = 5.10 GB` bank and a **4.00 GB** host store; the `INKLING_BANK_GB=5.0`
variant prints 3.83 GB pin and a 3.73 GB host store (`docs/expert-pin.md` §3).

The engine log for the studied runs (`results/raw/speed-500k/dense2.err:8-9`):

```
  bank plan: pin 3.56 GB, tail 26 slots/layer 1.54 GB, host store 4.00 GB
  bank expert bytes: 1907712,1907712,1907712,1907712,1907712,2903040,1907712,2239488,
                     2903040,3068928,2405376,3068928,...,3234816,...,2571264
```

Those 24 numbers are bytes **per expert** (`gu+dn`), computed at `prefill-chain.rs:1166-1174`:

```
gu_expert_bytes   = 2304 rows * 9 blocks * packed_block   (52/68/76/84 B for IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S)
down_expert_bytes = 2304 rows * (1152/64) * packed_block (20 B for Q2_0, 36 B for NVFP4)
```

sum `= 59,056,128 B` over 24 layers, mean **2,460,672 B/expert**, range 1,907,712-3,234,816.

Per token the graph makes **48 visits** (`prefill-chain.rs:2475-2510`: 6 prelude + 3 passes
× 12 core + 6 postlude) × **8 experts = 384 expert requests**. The lookup is one
thread (`rust-engine/shaders/slot_lookup.comp`): pinned → hit; else an LRU tail slot; else a
miss appended to `miss[]` and `cold += expert_words`, where
`expert_words = gu_words4*4 + dn_words4*4 = expert_bytes/4` (`serve-500k.rs:2811-2813`).
So **1 miss = 1 expert = `per[layer]` bytes**, exactly.

`expert_gather.comp` then copies `miss[0]` experts from the host store into the GPU slots:

```
uint i = gl_WorkGroupID.x * 256 + gl_LocalInvocationID.x;
if (i >= p.words4) { return; }
dst[slot * p.words4 + i] = src[o + i];
```

dispatched as `((gu_words4+255)/256, 8, 1)` and again for `dn`, then a barrier
(`serve-500k.rs:2816-2820`). It is a shader load over PCIe, deliberately, so the **host stays
out of the token loop** (`expert_gather.comp` header comment; `serve-500k.rs:12`).

### 1.2 The token is one command buffer and one submit

`TokPipe::prepare` records all 48 visits + head into one command buffer
(`serve-500k.rs:2948-2961`), `commit` submits it, `wait` does `queue_wait_idle`
(`:2969-2980`). Measured cost of that host work: **`rec 1.4-1.6 ms` per 65.7 ms token**
(`dense2.err:32-34`: 65.7 / 64.8 / 66.3 ms, rec 1.6 / 1.4 / 1.4 ms). The host is idle
**~64 ms of every 65.5 ms token**, i.e. ~380
core-ms of 6-core capacity per token. Capacity is not the constraint; the dependency is.

### 1.3 What the gather costs on the critical path

Two independent instruments agree:

- **Cumulative ablation** (`results/raw/weight-path/bench-cum.txt:27,33,34`): baseline 60.31 ms,
  `-moe` → 6.84 ms saved (experts), `-router` → **5.12 ms** saved. The same file's repeat
  slopes (`bench-all.err:52,54,59,63`) price the pieces inside that 5.12: `rpt router`
  3.63 ms/token over 48 occurrences = **0.91 ms**, `rpt lookup` 2.10/4 = **0.53 ms**,
  `rpt ffnmix` ≈ 0.20. Remainder = **~3.5 ms = the gather**.
- **Bytes** [A]: 41.90 MB / 12.6 GB/s = **3.33 ms**; 29.98 MB / 12.6 GB/s = **2.38 ms**;
  42 MB / 3.9 ms = 10.8 GB/s effective.

Central value used below: **gather = 3.3 ms** (2.4 for the steady-state 30 MB, 3.9 for the
ablation upper bound). Note the 12.6 GB/s figure is the measured upload rate
(`docs/copy-path.md:103`, `docs/plan-50.md:90`), and the link is **PCIe 3.0 x16 on this
i7-8700** (`docs/model-candidates-2026.md:67`: "~11 GB/s real"), so **the gather is already at
the link limit. There is no PCIe headroom left; only fewer bytes.**

### 1.4 Why 41.9 and 30.0 are both true

`3,687.11 MB / 88 tokens = 41.90` counts the 23-token question prefill, which runs the same
m=1 graph with a cold LRU. The steady-state answer path is `1,948.60 MB / 65 forwards =
29.98` (`run.jsonl`). Any cold-path model must use 30 MB; the pin/docs use 27-30. The 41.9 is
a run average.

---

## 2. The CPU cost of the cold experts

### 2.1 Shapes

Per expert instance (`prefill-chain.rs` layout; `situ.comp` "gate_up layout [gate n_ff][up n_ff]"):

| | rows | K | MACs |
|---|---:|---:|---:|
| gate+up (`ffn_gate_up_exps`) | 2304 (1152 gate + 1152 up) | 2304 | 5,308,416 |
| down (`ffn_down_exps`) | 2304 | 1152 | 2,654,208 |
| **per expert** | | | **7,962,624 MAC = 15.93 MFLOP** |

Bytes per expert: 2,460,672 mean → **3.24 MAC/byte**. Cold set per token: 12.4 experts =
98.7 MMAC = 197 MFLOP, 30.0 MB [M]/[A].

### 2.2 The three bounds

**(a) ALU, int8 AVX2.** `vpmaddubsw`+`vpmaddwd` carries 32 MAC per ~1.5 cycles/core on
Coffee Lake → ~21 MAC/cycle/core → 6 cores × 3.6 GHz × 21 = **454 GMAC/s**, so 98.7 MMAC =
**0.22 ms**. This bound is *irrelevant*: the weights are not int8, they are
IQ1_S/IQ2/Q2_0/NVFP4, and the dequant is the ALU cost. Per 8 weights the GPU does an 8-term
f32 tree (`iq2xxs_gemv_dyn_fast.comp:44-56` `madd8`), and a CPU port needs ~6 vector ops per
8 weights (widen LUT → xor sign → mul → 3-op tree) = 7.96 M × 0.75 = 5.97 M vector ops per
expert → **~150-190 µs/expert** on 6 cores at 1.5 vector ops/cycle. So the *dequant* ALU, not
the MAC, is what binds.

**(b) Memory.** 2.46 MB/expert. The board is 2×8 GB DDR4-2666; the repo's own real number is
**~25 GB/s** (`docs/model-candidates-2026.md:68`), not the 41.6 GB/s spec. →
**98 µs/expert**.

**(c) The measured analogue.** The cleanest in-situ number in the repo is the `ncmoe` sweep
(`docs/500k-feasibility.md:39-48`, 4K, ub256, 128 tokens, the same UD-IQ2_XXS file — confirmed
by its all-GPU row: 26.4 ms for the 8.49 GB file = 321 GB/s, i.e. exactly one weight pass per
token):

| `--n-cpu-moe` | decode tok/s | p50 ms |
|---:|---:|---:|
| 0 (all GPU) | 37.4 | 26.4 |
| 14 (30 of 48 visits on CPU) | 12.6 | 78.4 |

Δ = **52 ms/token for 30 visits × 8 = 240 CPU expert instances = 217 µs/expert = 11.3 GB/s**.
That number contains llama.cpp's 62 graph splits and its CPU↔GPU sync, so it is a *lower
bound* on the kernel rate. The repo's own estimate for the same kernel is "CPU IQ1_S dequant:
~9 GB/s" (`docs/rust-engine.md:87`), and it rates this CPU at 0.4 TFLOP/s
(`docs/lowvram-methods-2026.md:55`).

**Working range: 11.3 GB/s (measured in situ, 217 µs/expert) to 25 GB/s (platform ceiling,
98 µs/expert); best realistic kernel 13-18 GB/s (137-190 µs/expert).**

Per token, 12.4 experts:

| CPU rate | µs/expert | CPU ms/token (12.4 experts) | vs PCIe 195 µs/expert |
|---:|---:|---:|---|
| 11.3 GB/s | 217 | 2.69 | 1.11x slower |
| 12.6 GB/s | 195 | 2.42 | parity |
| 15 GB/s | 164 | 2.03 | 1.19x faster |
| 20 GB/s | 123 | 1.53 | 1.59x faster |
| 25 GB/s | 98 | 1.22 | 1.99x faster |

**This is the crux: at 2 bpw the CPU is at best twice the PCIe link, and plausibly only at
parity.** The win therefore cannot come from bandwidth. It can only come from *overlap*.

### 2.3 Why not "store the experts as int8 so the llm.asm Q8 kernel applies"

Because the weights are not Q8_0 and an int8 *copy* does not fit. The cold store is 4.00 GB
at a mean **2.47 bpw** (59,056,128 B per 24-layer expert column / 24 × 7,962,624 weights); at
8.5 bpw the same 12.95 G weights are **13.8 GB** on a 16 GB box that already holds the 4.0 GB
store and a 2.6 GB checkpoint [A]. Materialising int8 per token is
worse still: 2.46 MB read + 8.0 MB write + 8.0 MB read = 18.5 MB of traffic per expert
(7.5x) → 0.6-0.7 ms/expert [A]. **Kill both.** What transfers from `llm.asm` is the
*instruction shape* (`vpmaddubsw`/`vpmaddwd` + F16 block scale), not the Q8_0 block layout;
the kernel must consume the IQ blocks directly, like llama.cpp's `ggml_vec_dot_iq2_xxs_q8_K`.

### 2.4 The router: a clean kill

Router weights are **f32 2304×128 per layer** = 1,179,648 B × 48 visits = **56.6 MB/token**
[M] (`results/raw/m1-residue/report.md:88`). Measured GPU cost: `rpt router` 3.63 ms / 4 =
**0.91 ms/token** (`bench-all.err:63`) — i.e. 62 GB/s, latency-bound on a 128-row GEMV.

On the CPU: 56.6 MB at 25 GB/s = **2.26 ms** plus 48 mailbox round trips, strictly serial
after the norm and before the experts. **Regression of +1.4 ms. Kill.**
The same arithmetic kills "all experts on the CPU": 860 MB/token (48 × 8 × 2.24 MB, [M]
`autonomous-log.md:5571`) at 25 GB/s = **34 ms**, at 11.3 GB/s = **76 ms**, against 6.84 ms
on the GPU. **Kill, 5-11x.**

---

## 3. Synchronisation: the critical path

### 3.1 The dependency is a straight line

Inside `record_visit` (`serve-500k.rs:2765-2860`) the order is fixed:

```
ffnmix → ffnctrl(j=3) → ffnnorm → router (p_route)
       → slot lookup → gather_gu + gather_dn → barrier
       → gu (IQ1_S/IQ2) → situ → dn (Q2_0/NVFP4) → wsum → ffnpost
```

The router reads the post-ctrl, post-norm activation, which is the output of that visit's
attention. The next visit's attention reads the residual after `p_ffnadd`. Therefore:

- **No overlap with attention/dense of the same token.** The router is downstream of them.
- **No overlap with the next token.** The next forward starts from an embedding that depends
  on this token's argmax, which depends on the whole 48-visit chain.
- **The only window** is between the router and `wsum`: **143 µs** for 8 experts (6.84 ms / 48),
  or **164 µs** from the repeat slopes (`rpt gu` 103.2 + `rpt dn` 61.2 µs/visit,
  `bench-all.err:52,54`), and 107-125 µs for 6-7 hot experts. That is the CPU's budget per
  cold visit.

The critical path per visit is therefore

```
today:     T = router + gather(k) + gemv(8)                     (gather is serial, §1.3)
proposed:  T = router + max( cpu(k_cpu) + mailbox , pcie(k-k_cpu) + gemv(8-k_cpu) )
```

and the token is `Σ_visits T` because nothing else can overlap.

### 3.2 How the cold set is distributed (measured)

The engine counters only aggregate per token. To get the per-visit count `k` I replayed the
**real router trace** (`results/raw/expert-pin/baseline-sampled.trace`, 1,273 forwards × 48
visits, temp 0.6, c30) through a line-for-line port of `slot_lookup.comp`'s allocate/evict
rule, using the engine's own per-expert byte line and the shipped pin plan, and filtering to
the answer path (`step >= np`, 1,024 forwards). Method = `scripts/expert-pin.py::simulate`
extended to record `k`; no GPU, no repo write. (Throwaway driver, not committed:
`%TEMP%\opencode\coldvisits.py` and `policies.py`; the model is 40 lines of the same LRU.)

| k (cold experts in a visit) | old pin (4.75 GiB, this tree) | new marginal pin |
|---:|---:|---:|
| 0 | 79.0% | 90.1% |
| 1 | 14.3% | 8.4% |
| 2 | 4.3% | 1.2% |
| 3 | 1.6% | 0.2% |
| 4 | 0.6% | 0.04% |
| 5 | 0.2% | 0.01% |
| 6-7 | 0.05% | 0 |
| **mean** | **0.312 /visit = 15.0 /token** | **0.117 /visit = 5.6 /token** |
| visits with k>0 | **21.0%** (10.1/token) | 9.9% (4.8/token) |

Two things this settles that a binomial model would get wrong:

1. **The tail is fatter than binomial.** k=4-7 exists, and a k=4 visit hands the CPU 4×195 µs
   against a 143 µs window — a guaranteed exposed stall of ~0.6 ms on that visit.
2. **The replay predicts 15.0 experts/token vs the engine's measured 12.4** on the greedy
   srv30 run. The trace is temp 0.6 / c30; greedy routing is more concentrated. Treat the
   *shape* as measured and the *absolute bytes* as the run's own counter (30.0 MB).

### 3.3 The three policies, with the measured `k` shape

Model per cold visit, GPU hot-expert cost 17.9 µs/expert, PCIe 195 µs/expert (12.6 GB/s),
mailbox 15 µs per cold visit. `P0` = today (copy all k, then 8 experts). `P1` = CPU does all
k, GPU still runs its 8-wide grid (masked at `wsum`). `P2` = split the k between CPU and PCIe
and shrink the GPU grid to `8-k_cpu`.

Savings are expressed as a fraction of the gather, so they transfer to whichever absolute
gather you believe (2.4 / 3.3 / 3.9 ms):

| CPU rate | µs/expert | P1 save | P2 save |
|---:|---:|---:|---:|
| 8 GB/s | 308 | **−0.39 ms (regression)** | 0.84 ms (29%) |
| 10 GB/s | 246 | 0.53 ms (18%) | 1.31 ms (45%) |
| **12.6 GB/s** | 195 | **1.29 ms (44%)** | **1.75 ms (60%)** |
| **15 GB/s** | 164 | **1.76 ms (60%)** | **2.02 ms (69%)** |
| **20 GB/s** | 123 | **2.34 ms (80%)** | **2.49 ms (85%)** |
| 25 GB/s | 98 | 2.54 ms (87%) | 2.71 ms (92%) |
| 40 GB/s | 61 | 2.83 ms (97%) | 2.97 ms (101%) |
| ∞ | 0 | 2.93 ms | 3.02 ms |

(The percentages are for the 4.75 GiB old-pin replay; the same table at the 5.0 GiB pin gives
44-46% / 60-63% at 12.6 GB/s and 87-94% at 25 GB/s — the shape is stable.)

Read the P1 row at 8 GB/s carefully: **at 8 GB/s the pure-offload design is a regression.** The
break-even is exactly 12.6 GB/s, i.e. parity with the copy it replaces. P2 never regresses
because it always leaves the PCIe path the share it is best at.

Applying the fractions to the measured gather:

| CPU rate | gather removed | net, 65.5 → | tok/s |
|---:|---:|---:|---:|
| 12.6 GB/s, P2 | 60% of 3.3 = 2.0 ms | 63.5 ms | 15.75 |
| 15 GB/s, P2 | 69% = 2.3 ms | 63.2 ms | 15.82 |
| 20 GB/s, P2 | 85% = 2.8 ms | 62.7 ms | 15.95 |
| 25 GB/s, P2 | 92% = 3.0 ms | 62.5 ms | 16.00 |
| ceiling | 3.3 ms | 62.2 ms | 16.08 |

### 3.4 The cost of putting the host back in the token loop

The current design's explicit virtue is "no host round-trip per layer". A CPU cold path
re-introduces **10.1 round trips per token** (21% of 48 visits, old pin) or 4.8 (new pin).

`bench_vseg` prices the naive implementation exactly (`serve-500k.rs:4113-4200`): one command
buffer per visit, `queue_submit` + `queue_wait_idle` each. Measured:

- **`vseg empty submit 0.135 ms`** (`results/raw/serve-500k/bench-vseg.txt:73`);
  0.107-0.160 ms across the sweep (`bench-vseg-sweep.txt`).
- 48 of those = **5.1-7.7 ms/token**, more than the entire 3.3 ms prize.
- The per-visit sum is **250.5 ms** vs 60-68 ms in-graph — a 3.9 ms/visit wave-drain penalty
  from submitting each visit cold.

So the handoff **must not be submit+wait**. It must be a wait *inside* one submission:
`vkCmdWaitEvents` on a host-set `vkSetEvent`, or a bounded spin in `wsum` on a host-coherent
flag, with a fallback to the gather if the CPU misses its deadline. In that form a wait costs
only the CPU lag, because the rest of the token is already queued behind it. Even so: 10 cold
visits × 15 µs of mailbox = 0.15 ms, which is why the model above charges it.

**Second unquantified risk:** any mid-token stall drains the GPU's wave pipeline at that
point. `vseg` shows an isolated visit costs 4.2-8.7 ms against 1.3 ms in-graph; that 3-6x is
wave/drain, and a `vkCmdWaitEvents` stall is a partial version of it. Assume the model above
is optimistic by 0.2-0.5 ms/token until measured.

---

## 4. Quality: the requant is *not* the risk; the summation order is

### 4.1 Every expert format in this file is exactly int8-carryable

Census from `results/raw/gguf-tensors.txt` (gate_up / down per layer):

| gu type | layers | dn type | layers |
|---|---:|---|---:|
| IQ1_S (19) | 0,1,2,3,4,6 | Q2_0 (42) | 17 |
| IQ2_XXS (16) | 5,7,8,12,13,14,18 | NVFP4 (40) | 7 |
| IQ2_XS (17) | 9,10,11,15,17,22 | | |
| IQ2_S (22) | 16,19,20,21,23 | | |

Decode forms (`scripts/iq_dequant.py:109-200`, cross-checked by the scalar refs in
`rust-engine/src/bin/graph48.rs:357-455`):

| type | value | int8 form |
|---|---|---|
| IQ2_XXS / IQ2_XS / IQ2_S | `db_b · g`, `g` ∈ int8 grid (256/512/1024 entries), `db_b` per 32 (XXS) or per 16 (XS/S) | **exact**: int8 × per-block f32 |
| Q2_0 (42) | `d · (q-1)`, `q` ∈ 0..3 | **exact**: int8 ∈ {-1,0,1,2} × per-64 f32 |
| IQ1_S (19) | `dl_b · (g + δ)`, `g` ∈ int8 grid, `δ = ±0.125` per 256 | **exact**: int8 dot + one rank-1 term `dl·δ·Σx` per block |
| NVFP4 (40) | `s_sub · v`, `v` ∈ E2M1 {0,±0.5,±1,±1.5,±2,±3,±4,±6}, `s_sub` per 16 | **exact** if mapped as `2v` ∈ int8 and `s/2` per 16 |

So an int8 CPU kernel that decodes on the fly is **lossless at the weight level**: zero
additional weight error. The only thing that would lose quality is *collapsing the block
structure* — e.g. forcing NVFP4's per-16 scale into a per-32 Q8_0 block. Don't.

### 4.2 What actually bites

The GPU kernel sums with a fixed f32 tree: 8-term balanced add inside `madd8`, four of those
added sequentially per 32-block, `acc += db*a0` per block, nine blocks reduced in shared
memory (`iq2xxs_gemv_dyn_fast.comp:44-56,66-88`). An int8 CPU kernel computes an exact int32
per-32 dot and applies `db` once — *more* accurate than the GPU, and therefore **differently
rounded**.

This repository has already measured what a "differently rounded but more accurate" GEMV
costs: `INKLING_FAST_FFNCTRL=1` replaced the bit-exact path with `f32_gemv`, saved 8 ms, and
scored **22/30 vs a 24/30 dense baseline over 3 seeds** (`results/raw/speed-qa3/summary.txt`,
`autonomous-log.md:7081-7090`); fused attention scored 20/30. The model is route-chaotic: a
1-ulp perturbation in one GEMV flips expert selection.

### 4.3 The gate

Because a CPU kernel **can** be bit-exact here — the CPU is memory-bound at 2 bpw, so paying
f32 tree order instead of int8 madd costs ~1.2-1.4x in ALU, which lands at 13-16 GB/s and is
still competitive — the gate should demand it:

- **G1 (bitwise).** 144 (x, expert) pairs from real GGUF bytes, CPU output bit-identical to
  `iq2xxs_gemv_dyn_fast` / `q2_0_gemv_dyn_fast` / the NVFP4 kernel. Reuse the P4 E1 gate
  (`autonomous-log.md:5596`: "E1 (144 bitwise pairs), E2 (16K QA 10/10), E3 (500K p50 <=60 ms,
  identical text)"). If bitwise, the QA risk is **zero by construction**.
- **G2 (if not bitwise).** 16K q16d1, 3 fixed seeds, **≥ 24/30** (not "within 2"). The repo's
  24/30 baseline and the 22/30 fast-control precedent are the bar.
- **G3.** 500K srv30, 3 questions, identical answer-id arrays and p50 ≤ 63 ms.

---

## 5. Ranked options and the smallest experiment

### 5.1 Rank 1 — the pin, because it removes the same bytes for free

`docs/expert-pin.md` §4, same checkpoint/bank/prompts, measured on the GPU:

| arm | hit | misses/tok | cold MB/tok | p50 ms |
|---|---:|---:|---:|---:|
| old pin (`fixtures/serve-500k-expert-plan.txt`) | 96.95% | 11.7 | **27.34** | 85.8 |
| new pin (`serve-500k-sampled-expert-plan.txt`, marginal/raw) | **98.99%** | **3.9** | **9.95** | **84.0** |

Δ = **−1.75 ms p50**, of which ~0.2-0.3 is the baseline arm's `--trace-routes`
instrumentation, so the clean estimate is **−1.4 to −1.5 ms**, matching the byte term
17.39 MB / 12.6 GB/s = **1.38 ms**. Zero-KL: all 8 answer-id arrays identical.

This matters for the CPU question for one reason: **it is the same prize, and it caps the CPU
track.** After it, cold is 9.95 MB/token → gather ≈ 0.8-1.1 ms, and the CPU can only save
0.5-1.1 ms (§3.3, new-pin rows). The CPU track should not be built before this lands.

Caveat, stated in the doc itself: the pin was fitted on the same 8 prompts and at temp 0.6;
the held-out number is 98.51% / 14.66 MB, and **the greedy arm is not measured**. The Dec 3
runs are greedy — a temp-0 trace is the one missing input, and it is a 10-minute GPU run.

### 5.2 Rank 2 — more bank VRAM

`docs/expert-pin.md` §6 (held-out): 5.25 GiB → 11.34 MB/tok, 5.50 → 9.03, 6.00 → 5.58.
So +0.5 GiB of bank ≈ −0.3 ms, +1.25 GiB ≈ −0.8 ms. The card has ~8.85 GB device-local used
against a 9.88 GB budget (`dense2.err:21`), but `build_bank` has already died twice at 5.37 GB
(`results/raw/phase-bank51b.log:19`). It is a co-tenant-sensitive knob, not a design.

### 5.3 Rank 3 — the CPU cold path (the question asked)

Build only if §5.1 is landed and the microbenchmark clears the gate. Design:

1. `slot_lookup` publishes `(layer, ids[8], effw[8], k)` and the `fn` page offset into a
   host-coherent mailbox, and marks the k misses as CPU-owned; `expert_gather` skips those ids
   (the slot keeps stale bytes and the GPU's lanes for them are discarded at `wsum`).
2. A persistent CPU worker reads `fn` (9,216 B), computes the k owners with the bit-exact
   kernel, and writes `Σ w_e · out_e` (9,216 B) plus a sequence word.
3. `wsum` waits for the sequence word (a bounded spin on host-coherent memory) and adds the
   mailbox partial instead of the CPU-owned lanes. The wait has **no correctness deadline** —
   the CPU always finishes, so the output is exact; the risk is only latency, and that is the
   exposure model of §3.3.
4. Bound the worst case: any visit with `k >= 3` is **not** CPU-owned and keeps its PCIe
   gather, so an overrun can never exceed 2 experts × T_cpu (≤ 0.5 ms). Route the rest with
   the `P2` split (`k_cpu ≈ 0.42 k`) if the microbenchmark shows the CPU is faster than the
   link.

Expected: **−2.0 to −3.0 ms/token**, 65.5 → 62.5-63.5 ms, 15.75-16.0 tok/s. Engineering cost
is the mailbox, not the kernel: ~300-600 lines and a real risk of a mid-token stall.

### 5.4 Rank 4 — the transfer-queue variant (same prize, no CPU, bit-exact)

`gather_gu` and `gather_dn` are two dispatches before one barrier (`serve-500k.rs:2816-2820`):
they already co-execute, so the win is not separating them from each other but overlapping the
`dn` copy — **41.5% of cold bytes** (§5.5) — with the `gu` **GEMV** that needs only `gu`
weights. That needs the `dn` gather on the transfer queue with a semaphore, issued after the
`gu` barrier: **−0.5 to −1.3 ms, bit-exact, no quality gate.** Cheaper than the CPU path and it
should be tried first if the goal is ms rather than the CPU mechanism.

### 5.5 Where the cold bytes are (for kernel scoping)

Cold-byte composition, old pin, trace replay:

| format | share of cold bytes | MB/token |
|---|---:|---:|
| dn Q2_0 | 27.2% | 10.2 |
| gu IQ1_S | 17.6% | 6.6 |
| gu IQ2_S | 16.1% | 6.0 |
| dn NVFP4 | 14.3% | 5.4 |
| gu IQ2_XXS | 13.9% | 5.2 |
| gu IQ2_XS | 10.9% | 4.1 |

**dn is 41.5% of cold bytes.** And layers 0-5 (prelude, one visit each, IQ1_S+Q2_0) carry
**41% of the cold bytes and 46% of the misses** — so an MVP covering only **IQ1_S + Q2_0**
(layers 0-4 plus L6) already addresses **~31% of the cold bytes** with two unpackers, not six.

### 5.6 The smallest first experiment

**E0 — CPU microbenchmark, no GPU, ~2 hours.** A new `rust-engine/src/bin/cpu-iq-bench.rs`
(or a `tools/` binary) that:

- reads one expert slab straight out of `models/Inkling-2-Mini-UD-IQ2_XXS.gguf`
  (`blk.0.ffn_gate_up_exps` = IQ1_S 1,078,272 B + `blk.0.ffn_down_exps` = Q2_0 829,440 B;
  then `blk.7` IQ2_XXS+Q2_0 and `blk.19` IQ2_S+NVFP4 for the other formats);
- runs 6 threads over 2304 rows, 100 reps, `QueryPerformanceCounter`, 3 warmups;
- reports **µs/expert, GB/s, GMAC/s**, and **max |Δ| and bit-diff count** against
  `graph48.rs::iq2xxs_row_ref` (scalar exact) *and* against a literal port of `madd8`'s tree;
- prints the implied token cost at 12.4 experts.

Kill criteria:

- **K1 (economics).** `µs/expert > 195` (i.e. < 12.6 GB/s) *and* the P2 split model at that
  rate saves < 1.5 ms → **kill the track as a copy replacement**. It can still only win by
  overlap, and §3.3's P2 row at 10 GB/s (1.31 ms) is the whole upside.
- **K2 (economics, upside).** `µs/expert > 246` (10 GB/s) → **kill outright**: P1 is a
  regression and P2 is under 1.5 ms.
- **K3 (quality).** If the bit-exact variant is > 1.6x the fastest variant **and** the fastest
  variant fails G1, require G2 at ≥ 24/30 before any engine work — the 22/30 fast-control
  precedent says a near-miss is not a free pass.
- **K4 (overlap).** If the best kernel cannot finish **1 expert in < 143 µs** (the 8-hot-expert
  window), the overlap design has no slack and the win collapses to the P2 split value.

**E1 — trace replay, no GPU, already done here.** The per-visit `k` distribution in §3.2 is
the second input the design needs, and it came from an existing trace. The one gap: that trace
is temp 0.6/c30, the served runs are greedy/srv30. A greedy `--trace-routes` run is the
missing measurement, and it is also the input Rank 1 needs.

**Decision rule.** If E0 gives ≥ 20 GB/s and bit-exactness, build Rank 3 and expect −2.5 to
−3.0 ms. If E0 gives 12-18 GB/s, build Rank 4 instead (−0.5 to −1.3 ms, no quality gate) and
land Rank 1. If E0 gives < 12.6 GB/s, the CPU is a smaller pipe than the PCIe link and the
answer to the question is "no, not profitably".

---

## 6. Honest scope

- The token is 65.5 ms in the Dec 3 window; earlier windows read 75-85 ms for the same code
  (`m1-residue/report.md:59-64`). All deltas here are same-window or byte-times.
- The gather's 3.3 ms is a cross-check of two instruments (ablation 3.5-3.9, bytes 2.4-3.3),
  not a single direct measurement of the gather kernel.
- The `k` distribution is a replay of a real trace through the engine's own LRU rule, not a
  counter the engine emits. The absolute cold bytes disagree with the greedy run by 20%
  (15.0 vs 12.4 experts/token); the shape is what is used, and §3.3 is expressed as a fraction
  of the gather so the disagreement cancels.
- The CPU rate is bracketed by a measured in-situ analogue (11.3 GB/s, `ncmoe` sweep) and a
  platform ceiling (25 GB/s). **No CPU IQ1_S/IQ2 AVX2 kernel exists in this repo, so the CPU
  side of every number here is [A]/[P], not [M].** E0 is what converts it.
- The mailbox latency (15 µs) and the mid-token wave-drain penalty (0.2-0.5 ms) are estimates,
  not measurements. They are the two numbers most likely to move the answer down.
- The pin result (Rank 1) is measured at temp 0.6 on 8 prompts; greedy is unmeasured. Its
  −1.4 ms is the byte term, and it is the same bytes the CPU track would chase.

## 7. Artifacts

Raw logs cited (all under `results/raw/`):

- `speed-500k/dense2.{err,md,out}` - bank plan, per-expert bytes, rec/wall, cold counters, p50
- `serve-500k/run.jsonl` - `dec_cold_mb_tok` 29.98 / 13.03 / 26.60, p50 66.1 / 64.2 / 65.6
- `weight-path/bench-cum.txt` - cumulative ablation, 60.31 baseline, `-moe` 6.84, `-router` 5.12
- `weight-path/bench-all.err` - `rpt router` 18.92 (`:63`), `rpt lookup` 10.95 (`:59`),
  `rpt gu` 103.17 (`:52`), `rpt dn` 61.19 (`:54`) us/occ; `ffn-bench` 154.6 / 177.7 GB/s hot
  (`:74,77`)
- `phase-bank51b.log` - 82.04 ms phase token, ffnctrl 67.36
- `serve-500k/bench-vseg.txt` - `vseg empty submit 0.135 ms`, per-visit sum 250.50 ms
- `expert-pin/baseline-sampled.trace` - the route trace replayed in §3.2
- `m1-residue/report.md` - additive 68.22 ms table
- `speed-qa3/summary.txt` - ffnctrl 22/30, fused 20/30, dense 24/30

Code paths cited:

- `rust-engine/src/bin/serve-500k.rs:78,86` tail slots / bank budget
- `:1619-1903` `build_bank`, `:1649-1653` bank plan + per-expert bytes, `:1716-1780` host-store packing
- `:1802-1807` slot/gather pipes, `:2809-2821` lookup+gather dispatch, `:2823-2850` gu/situ/dn/wsum
- `:2906-2991` `TokPipe` (one command buffer, one submit, `queue_wait_idle`)
- `:4113-4200` `bench_vseg` per-visit submit control
- `rust-engine/src/bin/prefill-chain.rs:1166-1174` packed block sizes / expert bytes; `:2475-2510` 48 visits
- `rust-engine/shaders/slot_lookup.comp` - LRU, `miss[]`, `cold` counter
- `rust-engine/shaders/expert_gather.comp` - PCIe shader load into the VRAM slot
- `rust-engine/shaders/iq2xxs_gemv_dyn_fast.comp:44-56,66-88` - `madd8` f32 tree, `acc += db*a`
- `rust-engine/src/bin/graph48.rs:357-455` - scalar exact IQ2 refs
- `scripts/expert-pin.py:150-197` - the bit-exact `slot_lookup` model used for the replay

Docs cited: `expert-pin.md` (pin A/B), `rust-engine.md:87` (~9 GB/s CPU dequant),
`model-candidates-2026.md:67-68` (PCIe 3.0 ~11 GB/s, DDR4 ~25 GB/s),
`500k-feasibility.md:39-48` (ncmoe sweep), `environment.md` (i7-8700, 2x8 GB DDR4-2666),
`autonomous-log.md:7018` (68.22 ms decomposition), `:7081-7098` (3-seed QA).
