# Above the ceiling: what raises the aggregate, what raises the ceiling, and two corrections to the frame

Research round, 2026-12-04. **No GPU was run for this document.** Every number that is ours
carries a raw artifact; every external number names its hardware and source. This is a ranked
transfer report plus arithmetic on already-measured cells, not a new benchmark.

Labels: **[M]** measured on this box, **[L]** measured elsewhere (hardware named), **[A]**
arithmetic or inference from measured terms, **[P]** projection with no measurement behind it.
Effort is in wall-clock engineering days, not GPU hours.

---

## 0. Three corrections to the frame, before the table

### 0.1 The concurrency ceiling is 2x too high: `ceiling.py` squares `n`

The frame's numbers (2 streams = **92** tok/s at 500K, **203** at 128K) come from
`skills/inference-optimisation/scripts/ceiling.py`. Its decode function ends:

```python
return m["bandwidth_gbs"] / ((verify + draft) / (accept * n)) * n
```

which is `bw * accept * n^2 / bytes`, not `bw * accept * n / bytes`. At `n = 1` both forms
agree, which is why the single-stream column (91 / 68 / 37) is right and the concurrency
column is not. Re-derived by hand from the same JSON [A]:

| streams | 16K | 128K | 500K | ratio vs solo |
|---:|---:|---:|---:|---:|
| 1 | 91 | 68 | 37 | 1.00x |
| 2 (frame) | 328 | 203 | 92 | 3.6x / 3.0x / 2.5x |
| **2 (corrected)** | **164** | **102** | **46** | **1.80x / 1.50x / 1.22x** |
| 3 (corrected) | 224 | 122 | 50 | 2.46x / 1.79x / 1.34x |

The prize for concurrency is **1.22x at 500K, not 2.5x** — and at 500K even that is
unreachable, because two full-length streams need **10.24 GB of KV** alone
(`kv_bytes_per_token` 10,240 x 500K) against a 10 GB card. Concurrency is a 16K-128K lever,
not a 500K lever. Anything ranked on the 92-tok/s cell is ranked on a bug.

### 0.2 Two lanes have already been measured, and the result is 0.98x

`docs/dual-request.md` + `results/raw/dual/lane-summary.json` [M]: at 131,072, same window,
32 steps, solo 139.51 ms = 7.17 tok/s; two lanes visit-interleaved 284.03 ms = **7.04 tok/s
aggregate (0.98x)**; lane-sequential 0.95x. The whole cache-level amortization is
**2.51 ms = 1.8%** of the second lane's token. Two lanes also diverge from solo at step 0
(shared `LayerBank` slot bookkeeping, not weights — solo is invariant to the tail).

So research question 1 is not "would batching help us": it is **"why does one forward with
M=2 rows cost two forwards in this engine"**. The answer is in that doc and it is structural:
each lane re-runs the entire 2,792-dispatch m=1 sequence, so the batch dimension never enters
a kernel. vLLM gets 4x because its GEMV/GEMM sees M=4. Ours sees M=1 twice.

### 0.3 "The decode is the floor" contradicts the record; the lane stride is still the term

`docs/plan-50.md` ends with "the decode is the floor and we are at it". The same page's
dequant isolation says the opposite [M, one session, same buffer, 1000 dispatches]:

| kernel | GB/s |
|---|---:|
| full GEMV | 141.1 |
| raw words, no dequant | 139.3 |
| **decode-free (no arithmetic at all)** | **140.2** |

Removing 100% of the arithmetic moves the rate by 0.8%. Occupancy T64/128/256/512 =
129.2/139.0/135.1/121.9 is flat. Three kernels 1.02x apart. **Arithmetic and occupancy are
not the term, so the compiler-flag family (unroll, `-O`, subgroup width) cannot be the term
either.** The last arm that was actually slower, `ffn_lane` at 95.4 GB/s, added an LDS stage
and 17 scalar LDS reads; that is a test of staging, not of the read.

What is left is exactly what the same night measured on the ladder: **4 B loads at a 4 B
lane stride read 298.8-316.9 GB/s; the same 4 B loads at a 68 B lane stride read 141.5** [M,
`ladder.log`]. That is 2.23x on identical bytes, and it is the whole 42%.

---

## 1. Where the 63.6 ms actually goes [A]

From the measured rates, not from the trace (the trace over-sums by 18%, `terms-5` §6):

| term | bytes | rate | ms | share |
|---|---:|---:|---:|---:|
| KV read (500K) | 5.12 GB | 255 GB/s [M] | 20.1 | 32% |
| attention weights | 2.811 GB | 141 GB/s [M] | 19.9 | 31% |
| experts | 0.945 GB | 141 GB/s [M] | 6.7 | 11% |
| per-kernel latency, head, copies, ramp | - | - | 16.9 | 27% |
| **total** | **8.70 GB** (excl. the last row) | 137 GB/s | **63.6** | |

At the ladder rate (315) the same bytes are **27.6 ms = 36.2 tok/s**, which is the frame's
37 tok/s ceiling to its rounding. So the 42% is not a mystery and it is not spread across ten
terms:

- **19.9 + 6.7 = 26.6 ms** is the weight read at 141 instead of 315. Fixable by layout.
- **16.9 ms** is fixed per-kernel cost. Fixable by merging kernels, not by scheduling streams.
- **20.1 ms** is KV at 255 GB/s, already 80% of peak. Fixable only by reading *fewer KV bytes*.

One more honesty note: the 2x window spread means "42%" is one cell of a range. The same
binary reads 52.2 ms (18.3-19.2 tok/s, 49-52%) in a good window and 94 ms (10.6 tok/s, 29%)
in a bad one [M, plan-50]. Every row below therefore carries a same-window control in its
gate.

**Reconciling with the charter's cell.** `AGENTS.md` states the binding term at 500K as
"KV read: 5.1 GB/token, 25.3 ms, 39% of the token", i.e. KV at ~202 GB/s. At the 255 GB/s the
KV path measures elsewhere it is 20.1 ms. The two decompositions differ only in which of KV
and weights is first:

| term | at 202 GB/s (charter) | at 255 GB/s |
|---|---:|---:|
| KV | 25.3 ms (39%) | 20.1 ms (32%) |
| weights + experts | 26.6 ms (41%) | 26.6 ms (42%) |

Both are ~40%. Neither dominates enough to ignore the other, and they have **different kinds
of lever**: the weight term has a *layout* lever that is bit-exact (#1), the KV term has a
*representation* lever that is quality-gated (#3, #4, #8). That is why #1 ranks first on
effort and #4 ranks first on bytes.

**What the table cannot reach, stated now.** #1 alone lands at 49-56 ms = 18-20 tok/s
(49-55% of ceiling). #1 + #4 lands at ~31 ms = ~32 tok/s. **The 50 cell needs #1 + #3 + #4
together**: 2 visits, one shared terminal KV bank, and the lane-contiguous weight read gives
`11.9 (weights) + 0.8 (KV) + ~8 (per-kernel, halved) = 20.7 ms = 48 tok/s`, against a ceiling
of `315 / 4.08 GB = 77 tok/s`. No single row reaches 50, and no row in this table is a
substitute for another.

---

## 2. The ranked table

★ = never tried on this project. "Effect" says whether the mechanism moves **efficiency**
(us toward the 37-tok/s ceiling), the **ceiling** itself, **aggregate** (tok/s across
streams), or **quality** (which multiplies everything else).

| # | mechanism | measured claim + hardware | effect | applies to us | effort | gate |
|---|---|---|---|---|---|---|
| **1** ★ | **8-lane thread-major weight permutation.** Store word `j` of block `b` at `(j*8 + b%8)*4` inside each 8-block group, so each lane's 4 B load is 4 B from its neighbour's. Pure permutation, same bytes, same arithmetic. | Same 180.49 MB, 1000 dispatches, one session: 4 B/lane at **4 B stride 298.8**, 8 B 316.5, 16 B 316.9 GB/s vs the bank's 68 B stride **141.5** [M, ladder.log]. Sector arithmetic: 32 lanes x 68 B = 2,176 B = 68 sectors of 32 B for 128 B used = **2.1x amplification**; 141.5 x 2.1 = 297 ≈ 298.8 [A]. Marlin pre-shuffles 16x64 tiles so each thread reads 16 contiguous B: A10 **3.9x** at batch 16-32 [L]. | efficiency: weights 19.9 → 8.9-14.3 ms, experts 6.7 → 3.0-4.8 | all four GEMV families (iq2 gu/dn, q4k/q5k qkv, o_proj, head) and the expert bank builder | 1 d bench, 4-6 d to ship | `ffn-r4-bench --layouts 68` as the control, then the same line with the `tr8` enum added: ≥ **250 GB/s sustained on the real 2.811 GB bank, diffbits 0** over 294,912 rows, same window |
| **2** ★ | **LoopCD at greedy** — decode the next token from the *last* loop's state minus the *early* loop's state (logit or hidden form). No training, no second model. | Apple, arXiv:2610.02185 (Oct 2026), Huginn-0125 3.5B (R=32), Parcae-1.3B, Looped-Qwen3: 7-benchmark MC mean **+0.74** (logit) / **+0.83** (hidden); code-gen 4-column mean **+5.13** at R=32. The hidden form "adds no extra forward computation" [L]. | quality at fixed greedy → unlocks A=**3.2138** instead of **1.9742**, i.e. **1.63x** at ≤128K | our model *is* a looped transformer with 8 visits; `o_r` per visit is already materialised for loop-sparse | 2-3 d | 500K QA ≥ **6/10 at greedy**, A(8) greedy unchanged 3.2138 on the 552 positions, 16K ≥9/10, 256-token parity vs no-CD |
| **3** ★ | **Halve the visits (8→4) with LoopCD.** Same paper, §4.3. | Halving R costs 0.17-1.29 points on the 7-bench MC mean; LoopCD at halved depth adds **0.75-1.29**, closing the deficit in **all six** settings (Huginn, Parcae, Looped-Qwen3) [L]. | ceiling: the loop axis drives the KV re-read and the 127 ms scores+vsum term; 8→4 is ~-20 to -30% of the m=4 pass | yes if our loop converges (Huginn-like). Our pass-0 KV reuse at +6.26% PPL says partially, not fully | 5-7 d | 16K QA ≥9/10 at 4 visits + LoopCD, 500K ≥6/10, fit-set PPL ≤ +3% |
| **4** ★ | **Terminal KV sharing**: all visits read the *last* visit's K/V bank. | arXiv:2610.06833 (Sep 2026): terminal sharing "keeps 4 of 12 banks and raises perplexity over the full cache by at most **0.85%**" at R=5 on Huginn; GSM8K unchanged; **collapses on Ouro**, which does not converge [L]. arXiv:2611.29704: reusing the first pass's K/V on later passes costs 0.01-0.03 nats "while halving the inference cache" [L]. | ceiling: **4 global banks, not 1** -> cache 5.128 -> **2.564 GB**, not 0.64; today's pass-0 share already keeps 4 banks, so **0 GB saved**; the read stays 5.128 GB unless the passes are fused (then 8.70 -> **6.14 GB/token**, 51 tok/s ceiling, not 4.22/75) [A]. Quality measured below | our falsifier is the *other* form: pass-0 replacement = **+6.26% PPL vs the +3% gate** [M, cross-pass-kv.md]. Terminal form measured 2026-12-04: K/V changes 42-105% across passes, r90 ~106/128; output proxy 27-64% vs the 6.15% gate [M, section 7.1] | 3-4 d | fit-set PPL ≤ +3%; then 16K QA ≥9/10; kill at +5%. **Dump gate failed 2026-12-04** |
| **5** ★ | **DRY: bounded, sequence-aware repetition penalty** (replace the family ban). | arXiv:2608.22761 (Aug 2026): **47% relative reduction in SER@4** over 16,566 generations, 3 models 1.5-7B, 3 seeds, 9 prompt families; distinct-4 0.958 → 0.975; highest MAUVE vs a fixed human reference; "at most decoding steps, for most candidate tokens, DRY leaves the distribution unchanged" [L]. Companion arXiv:2610.24715: hard truncation "can remove the exit outright" — which is exactly the 4-gram ban's measured failure [M, 2/10] | quality at greedy; deterministic logit post-process, so verification stays exact | yes, 1 day, replaces the normalized-family ban | 1 d | 500K QA ≥6/10 greedy; 0 divergence at gamma=0 vs no penalty on 256 tokens |
| **6** | **True rows-2 concurrency: merge the batch dimension into the GEMV groups** (`*_gemv_rows4` already exist and are bit-identical per row). | R9700 (gfx1201, 32 GB, ROCm 7.2.1), vLLM AWQ-14B, 32K, temp 0: N=1 **7.52**, N=2 **15.15**, N=4 **30.18** tok/s, per-request flat 7.56-7.60 [L]. gpt-oss-20b MoE (24 GB, vLLM): 35.1 / 70.0 / 133.9 / 241 at N=1/2/4/8 [L]. Our lanes without merging: **0.98x** [M]. | aggregate: corrected ceiling 1.50x @128K, 1.22x @500K (and 500K does not fit) | ≤128K only; needs per-lane bank bookkeeping first (+0.47 GB device/lane) | 7-10 d | 128K, 2 lanes, aggregate ≥ **1.35x** solo (per-lane ≤1.48x), bit-identical per lane for 32 steps |
| **7** ★ | **Live-session checkpoint**: persist the *post-question* KV + SWA window + conv + loop state, keyed on the exact token prefix. | vLLM 30K shared prefix: **19.7 s cold → 0.10 s warm** (190x) [L]. SGLang, 16 sessions x 8 turns, H100: p95 TTFT **1,420 → 310 ms**, hit 93.8%, effective **1,840 → 4,620 tok/s** [L]. A10G, 2,871-token prompt: TTFT **692.3 → 69.3 ms** (-90%), 2,870/2,871 tokens cached [L]. SGLang unified radix for hybrid FULL+SWA+MAMBA (Inkling-Small): **15.5K → 67.1K** effective input tok/s, hit 96.8%, TTFT 1.23 s [L]. | latency / effective input throughput, **not** decode tok/s: 1.8 s → ~0.09 s per turn | `--session` already grows the KV in-process; the missing piece is a checkpoint of the live state + per-component sidecars | 3-5 d | 3-turn session: `checkpoint_reads` = 1, turn-2 TTFT ≤ **0.15 s** at 128K, answer ids identical to the cold reference |
| **8** | **KV below 10,240 B/token** (E8-lattice / turbo2 class). | E8 lattice k2v2: **6.0x** (32,592 vs 196,608 B/tok, Qwen2.5-14B), near-baseline PPL, **100% needle 4K-16K** [L]. TurboQuant turbo2 = 0.27 B/value = 7.4x vs fp16 [L]; the vLLM study notes it compresses storage only and **does not support SWA/hybrid** [L]. | ceiling: 5.12 → 0.85 GB → **71 tok/s** | **no, not at equal quality today**: our 2-bit RTN is 23.6% and K9/V40 10.6% [M] — 2-6x worse than the literature because 8 visits compound the KV error | 10-14 d | 16K QA ≥9/10 **and** 500K ≥6/10 at ≤5,120 B/token; post-W_O ≤1.5%. Gate behind #3 |
| **9** | **Raise A at T=0.6**: TTT + HASS on the 56 M Markov head. | EAGLE-3 TTT: tau 4.83 → **6.62** (+37%) at T=0 [L]. HASS: +8-16% over EAGLE-2 at T=0 *and* T=1, holds 4.92 vs 4.40 [L]. Our cap with a perfect slot 0 is 2.55; measured 1.9742 [M]. | 1.22x on the *shipping* 0.6 path (1.97 → 2.4) | 56 M trainable params, 4-8 h on this card (already costed, terms-4 §5.4) | 5-7 d | A(8) ≥ **2.4** at T=0.6 on 552 positions, TV ≤0.01, greedy parity 0/256 |
| **10** | **2-pass distilled student** (8 visits → 2). | Distilled looped student prefills **1.79x** faster (arXiv:2610.06833) [L]; "Distill to Loop" 2 loops = **58% of teacher compute** at parity (diffusion) [L]; ELPSD (arXiv:2611.32452) self-distills the last loop toward the LoopCD distribution, no reward and no external teacher, exact reverse KL. | ceiling, the largest: KV and attention ÷4 → **62-100 tok/s** | unproven at 5.4B active on 10 GB; training is the blocker | 3-6 wk | 16K QA ≥9/10 at 2 visits **without** LoopCD; PPL ≤ +3% |

---

## 3. Question 1 — continuous batching on one small GPU

**How the engines do it.** vLLM packs a step's decode rows into one paged-KV attention call
plus one GEMM with M = number of scheduled sequences; the KV pool is block-addressed so a
sequence can enter or leave mid-flight (PagedAttention, SOSP'23: 2-4x over FasterTransformer/Orca
at equal latency, <4% KV waste). SGLang adds a radix tree over prefixes and an LPM schedule so
warm prefixes route to the replica that holds them. TensorRT-LLM's in-flight batching is the
same idea with a static graph. llama.cpp's server has `--parallel N` slots but no continuous
batching: measured aggregate **falls** as concurrency rises (gpt-oss-20b, 32.0 → 28.8 → 20.7
tok/s at N=1/2/4) [L] — that is the closest published analogue to what we built with `--lanes`.

**What is measured on a memory-bound card at long context.** The cleanest cell is the R9700:
same vendor, one card, 32K context, N=1→4 gives **7.52 / 15.15 / 22.69 / 30.18 tok/s** with
per-request latency flat at 7.56-7.60 [L]. Near-linear, zero degradation, AMD. That is what
"the batch dimension is in the kernel" looks like. Our 0.98x is what "the batch dimension is
a for-loop" looks like. The difference is not the scheduler; it is one GEMV seeing M=2.

**What breaks first, in order** [L/A]:
1. **KV capacity**, not the scheduler. At 500K we need 10.24 GB for two streams. The tool's
   own KV line says 2.68 GB per 256K stream, so the corrected 2-stream ceiling at 500K is
   arithmetically unreachable on a 10 GB card. Concurrency starts at ≤128K.
2. **Expert union.** The tool's union term is the honest one: `1-(1-6/128)^n`. At N=2 it is
   9.1% of the expert bank vs 4.7% at N=1, so the expert bytes nearly double — the dense read
   is the only part that amortises.
3. **Per-request degradation.** RTX 4070 12 GB, Qwen3.5-4B FP8, c1→c8: vLLM 5.28x aggregate
   but **-34% per request**; SGLang 6.94x and -13% [L]. The aggregate win is paid in latency.
4. **Padding cliffs in grouped MoE GEMMs** — the skill's own note: intermediate block sizes
   for M=17-48 rows cost -5%, and a 64-row M-block halves weight decode per row (+7% prefill
   on B390, bit-exact) [L]. At M=2 we are in the worst possible bucket for a grouped GEMM.
5. **The scheduler itself is not the term** at our scale: 16 sequences is where vLLM's own
   benchmark stops gaining (TTFT 6.4 s at 32 for no throughput) [L].

**Measured MoE batching at ≤10 GB: none found.** The nearest cells are gpt-oss-20b (3.6B
active, top-4-of-32) on a 24 GB card, near-linear to N=8 [L], and the B390's own MoE at 46 GiB
unified [L]. On a 10 GB card with 3.76 GB of weights the arithmetic allows exactly 2 streams
at 16K and 1 at 500K. **Reported as a gap, not a result.**

---

## 4. Question 2 — prefix caching and cross-turn KV reuse

**Measured TTFT reduction.** 30K shared prefix, vLLM: 19.7 s → **0.10 s** (190x) [L].
2,871-token prompt on an A10G: 692.3 → **69.3 ms** (-90%), with 2,870 of 2,871 tokens served
from cache [L]. 16 concurrent 8-turn agent sessions on an H100: p95 TTFT **1,420 → 310 ms**
and effective throughput 1,840 → 4,620 tok/s [L]. The skill's own measurement on B390-class
hardware: 66K-token turn-2 TTFT **36 s → 0.45 s**; 32K **29 s → 0.95 s** [L]. A 190x ratio is
the number that transfers, not the absolute milliseconds.

**How it is keyed.** vLLM hashes fixed 16-token blocks; the block hash chains the parent hash
plus the block's tokens, plus optional extras (LoRA id, multimodal hash, `cache_salt`). A hit
requires an identical *prefix*, so a single changed token invalidates every block after it.
SGLang keys a radix tree on the token sequence and resumes at the longest shared branch;
eviction is LRU over leaves. **What invalidates it:** any prefix token change, LRU eviction,
a replica move (needs prefix-aware routing), a quantisation/checkpoint change, and — the one
that matters here — **any per-model recurrent state that is not checkpointed with the KV**.

That last point is the whole difficulty for us. Our state per sequence is not just K/V: it is
K/V + the SWA window + conv history + the 8-visit loop state. SGLang's unified radix solves
the same problem for FULL+SWA+MAMBA by giving every component a page index and a sidecar pool
("one slot per component, the same prefix identity across GPU, host, and external tiers") [L].
Inkling-Small (FULL+SWA+MAMBA, 8xH200, 30 rounds) reaches **96.8% hit** and 1.23 s average
TTFT with that design [L]. We would need the same: one key = token ids, one checkpoint record
= {KV, SWA slot map, conv ring, visit index + loop state}.

**Our cell.** 1.8 s TTFT for a 128K re-prefill [M]. `--session` already keeps the process and
grows the KV, and `--ckpt-dir` already persists the document KV at 6.5 s / 500K [M]. So the
machinery exists; what is missing is that every turn resets `pos = ctx` and re-prefills the
question region, and a fresh process pays the 6.5 s disk read again. The fix is a checkpoint
of the *live* state, not a new cache. Expected: 1.8 s → ~0.09 s per turn, 0 decode tok/s.

Note the failure mode we already hit: the dual-lane run diverged at step 0 because two
sequences shared one LRU slot map. A prefix cache is the same bug class at larger scale —
key on identity, never on recency.

---

## 5. Question 3 — what separates a 42% engine from a 69% one

The B390's documented figure is **55% of ceiling** (53 of ~96 tok/s), with the remaining gap
in "the quantized GEMV kernels, at ~76 GB/s effective in the verify graph" [L] — 66% of that
card's 115 GB/s copy rate. The 69% in the frame is a later point on the same climb. Our
equivalent cell is 141 GB/s of 315 = **45%**, so we are starting *below* where the B390's GEMV
started. The patterns with measured before/after, in order of what they explain:

| pattern | measured before → after | hardware | explains |
|---|---|---|---|
| **Lane-contiguous global reads** (thread-major / pre-shuffle) | 141.5 → **298.8-316.9 GB/s** on the same 180.49 MB | RX 6700, this box [M] | 2.1x sector amplification at 68 B stride. **The whole 42%.** |
| same, external | 16 B/thread tiles: **3.9x** end-to-end at batch 16-32 | A10, Marlin [L] | the mechanism transfers across vendors |
| **Paged-KV decode at 99% of HBM** | **505-528 GB/s** at 32K, GQA 4 | RX 6800 XT, HIP [L] | proves the card class can hit peak when the tile is in registers |
| **Whole tile in registers, not LDS** | register double-buffer of the KV tile = **3x**; LDS bank conflicts = **58%** of achievable gain | RX 6800 XT [L] | why our `ffn_lane` LDS stage lost (95.4 vs 133.8) [M] |
| **Tile shape tuned to the card, not copied** | K tile 256→128 = **-11.96%**; K64 19% worse than K128; thread doubling neutral | RX 6700 XT, gfx1031 [L] | shape dominates thread count |
| same | 4,096→1,024 threads **48.5 → 56.9** tok/s; 256 threads "a small win over defaults copied from a larger card" | B70 / B390 [L] | |
| **Encode the format the hardware decodes natively** | chunk 1,024→4,096 + INT8 GEMMs = **+50% at 32K** | B390 [L] | format, not flags |
| **Persistent grid kills the launch tail** | 288 small launches → 1 indirect: marginal dispatch **1.23 us**, barriers 3.7 us | this box [M] | only worth ~10 ms of 339 |
| **Fusion under graphs is worth 0%** | three fusion attempts (fused GEMV, shared-expert, fold attention), all correct, **0% gain** | B390 [L] | fusing after a graph exists buys nothing; the time is inside the big kernels |
| **Compiler flags** | no A/B exists on this box. Unrolling/`-O`/subgroup **cannot** be the term: decode-free 140.2 vs full 141.1 | this box [M] | flat across all arithmetic |

So the answer to the question as asked is narrow and testable: **the 42%→69% delta is one
kernel property — the fraction of the copy bandwidth the quantized matvec achieves — and that
fraction is set by the address pattern, not by occupancy, LDS, descriptors, persistent CTAs,
or shader flags.** Our own numbers rule out every alternative: occupancy flat (129-139 across
T64-T512), arithmetic flat (140.2 decode-free), address *order* flat (141.5/141.6/141.7 for
contiguous/bank-scatter/routed), and only address *stride* moves it (141.5 → 315.4).

The one flag family that is not ruled out is **subgroup width**: `iq2xxs_gemv_dyn_fast_sg.comp`
exists, and a subgroup-8 broadcast would remove the per-key LDS re-reads that `terms-5` §1
counts at 1,536 per key in `scores`. That is a bandwidth-of-LDS question, not a DRAM one, and
it is already in the tree unmeasured. It is worth a same-window A/B, but it cannot close the
DRAM gap.

---

## 6. Question 4 — fixing greedy mode collapse cheaply

Our cell [M]: temp 0.6 + family ban = **6/10** at A=1.9742 (cap 2.55); greedy = **2/10** at
A=3.2138. The loop is mode collapse, not an n-gram cycle: under a 4-gram ban the stream varies
case and punctuation (`Anna Anna Anna:Anna ... annAnna`), so an exact 4-gram never repeats and
the ban does nothing. Every greedy comparison we have made is measuring collapse, not the model.

Three mechanisms, cheapest first:

1. **LoopCD (★, 0 training, ~0 throughput).** A looped model's earlier loop is a weak model
   of the same token; the last loop is the strong one. Contrast them at decode time. Measured
   on Huginn-0125 3.5B at R=32: +0.74 (logit form) and +0.83 (hidden form) on the 7-benchmark
   MC mean, **+5.13** on the code-generation 4-column mean, and the hidden form adds **no
   extra forward** [L, arXiv:2610.02185]. This is the only one of the three that is free and
   it is aimed exactly at looped models. Our `o_r` per visit already exists.
2. **DRY (★, 0 training, ~1 day).** 47% relative SER@4 reduction over 16,566 generations,
   distinct-4 0.958 → 0.975, best MAUVE [L, arXiv:2608.22761]. Deterministic and bounded, so
   it composes with exact verification (both target and draft apply the same logit rule).
   The companion paper explains why our ban failed: hard truncation "can remove the exit
   outright" — the loop locks because the escape token is *banned*, not because it is unlikely.
3. **Temperature-aware fine-tune of the 56 M head (not cheap, already costed).** TTT + HASS
   at T=0.6: EAGLE-3's TTT moves tau 4.83 → 6.62; HASS holds 4.92 vs EAGLE-2's 4.40 at T=1
   [L]. 4-8 h on one card for 20 M tokens, 6-12 h for 50 M, because the frozen target forward
   is the cost and the trainable set is 56 M (`terms-4` §5.4). Target A 2.4-2.6 → **1.22x**.

**Which to do.** #1 first: it is free, it is the only mechanism in the literature written
specifically for a looped model, and it directly attacks 2/10. #2 as a one-day companion that
also removes the family-ban hack. #3 is the correct answer only if the high-acceptance path
must stay at T=0.6 — and note that **raising A at 0.6 is worth more than fixing greedy at
500K**, because at 500K speculation is measured dead: a 2-row pass is 162.5 ms (81 ms/row)
against `A x m1` = 1.508 x 103 = 155 ms, so it loses by 5% at k=1 and by more at every larger
k. Greedy buys **zero** tok/s at 500K. It only pays at ≤128K, where A=3.2138 vs 1.9742 is
1.63x.

Training cost on one 10 GB card: LoopCD and DRY need **none**; the 56 M head fine-tune fits
(4-8 h, already measured as feasible); a 1-4B adapter for the full model does **not** fit
comfortably alongside the 8.26 GB engine — that is reported as a gap.

---

## 7. Question 5 — what raises the 37 tok/s ceiling itself

The ceiling is `315 GB/s / 8.70 GB per token`. Only three things move it: fewer bytes, fewer
visits, or a different read rate. Ranked by measured evidence per unit risk:

| mechanism | bytes/token | new ceiling | quality evidence | verdict |
|---|---:|---:|---|---|
| **visits 8→4 + LoopCD** (★) | ~6.2 GB | ~50 tok/s | halved-R deficit closed in 6/6 settings [L] | **best ceiling lever with evidence** |
| **terminal KV sharing** (★) | **6.14 GB** (KV term 2.564, not 0.64) | **51 tok/s** | +0.85% PPL (Huginn), collapses on Ouro [L]; ours: K/V 42-105% across passes, output 27-64% vs the 6.15% gate [M] | **measured negative; not a byte lever** |
| **KV at 6x** (E8/turbo2) | 4.43 GB | 71 tok/s | near-baseline PPL, 100% needle to 16K [L]; ours 10.6-23.6% error [M] | blocked by visit compounding |
| **2-pass student** | ~1.6 GB | 62-100 tok/s | ELPSD reverse-KL self-distillation, no reward [L] | highest ceiling, 3-6 wk |
| **loop-sparse 30%** | 9.92 GB | 48.4 tok/s [A] | +1.20% pre-W_O, passes the q4 cap [M] | already specified, not merged |

Two things are *not* levers and the record says so: the weight *format* below 2.125 bpw
(int4-dot has no SPIR-V spelling; int8 doubles the bytes and needs 564 GB/s to break even [M]),
and the KV read rate (255 GB/s is already 80% of peak; `breach-500k` §9 closed LUT/coalescing
variants).

The interaction nobody has recorded: **our KV quantisation errors are 2-6x worse than the
literature's because 8 visits compound them.** 2-bit RTN is 23.6% here vs "near-baseline" on a
1-pass model. So #3 (fewer visits) is a *prerequisite* for #8 (KV compression), not an
alternative to it — 4 visits should roughly halve the compounded error and could pull 3-bit KV
from 10.6% under the q4 cell. That is a testable prediction with existing qdumps.

### 7.1 Terminal KV sharing measured (2026-12-04, CPU) [M]

**Mechanism, exactly.** Each prefix token keeps only its **terminal** (last-pass) KV bank,
one per physical attention block, and every recurrence of a later token attends to that
bank (arXiv:2610.06833 §3.2). The paper's 1+2R+1 model at R=5 has 12 physical banks (1
prelude + 2 core x 5 + 1 coda) and keeps 4, one per distinct block; it assumes the recurrent
state is at a fixed point. Our model has 4 global physical layers (5/11/17/23) and 8 global
visits (11 and 17 three times). Terminal sharing keeps the pass-2 bank of each looped layer.

**The byte claim is 4x too low.** 8 visits = 8 banks = 8 x 0.641 GB = 5.128 GB (160 B
stride). Terminal sharing keeps **4 banks = 2.564 GB**, not 0.64 GB; 0.64 GB is one bank,
i.e. one physical layer, not four. Worse, **today's pass-0 share already keeps 4 banks**
(2.564 GB stride / 2.306 GB payload, the plan's 2.35 GB), so the terminal form saves **0 GB
of cache** versus the current engine. The read is 5.128 GB either way unless the three passes
are fused into one sweep over the bank; with fusion (orthogonal to which pass is kept) the
token is 8.70 - 5.128 + 2.564 = **6.14 GB**, ceiling 315/6.14 = **51 tok/s**, not
4.22 GB / 75 tok/s.

**The fixed-point premise is false at 16K.** The only real cross-pass K/V on disk is the 10
SWA loop layers (slots 6..16 pass 0, 24..34 pass 1, 36..46 pass 2; 1088-key window, q4,
same cells across passes):

| pass to pass | K rel L2 | V rel L2 | K cos | V cos | r90 (K, V) |
|---|---:|---:|---:|---:|---:|
| 1 -> 2 | 41.8-53.5 (46.4 mean) | 38.9-63.8 (52.5) | 0.85-0.92 | 0.83-0.92 | 101-108, 103-109 |
| 0 -> 2 | 56.9-104.9 (76.1) | 48.3-84.0 (70.8) | 0.51-0.82 | 0.51-0.82 | 101-108, 103-109 |

r90 = 101-109 of 128: the change is **full-rank**, not the rank-64 control delta. The global
qdump agrees: query change q1->q2 is 38.6-43.7%, q0->q2 is 54.5-64.8% (cos 0.77-0.92). Pass 2
is closer to pass 1 than to pass 0, but none is near a fixed point.

**Sensitivity and the radius curve.** Layer-5 f16 with the real 96 queries and bias/mask: a
rank-64 K/V perturbation of 5/10/20/46/70% gives **2.5 / 5.2 / 10.4 / 25.1 / 40.6%** output
error. Applying the measured pass-to-pass magnitudes to the global q4 K/V with the real
qdump queries gives, per replaced pass: pass 1 (46% K / 52% V) **30.7%** mean; pass 0 (76% /
71%) **59.8%**. Radius N = passes served by the terminal bank:

| N | replaced | error on replaced pass | pooled over 3 | banks | cache GB | vs today |
|---:|---|---:|---:|---:|---:|---:|
| 1 | none (terminal only) | 0 | 0 | 8 | 5.128 | +2.564 |
| 2 | passes 1-2 | 30.7 | 10.2 | 6 | 3.846 | +1.282 |
| 3 | passes 0-2 | 30.7 (p1), 59.8 (p0) | 30.1 | 4 | 2.564 | 0 |
| 4 | not defined (3 passes) | - | - | - | - | - |

The 6.15% q4-V-cell gate fails at N=2 and N=3 by 5-10x; the loop-sparse 10% baseline (+3.63%
over the exact pass) is 8.5x better. **Verdict: the terminal form is a quality swap, not the
50 cell.** The byte cut needs the fused pass sweep (read each of the 4 banks once), which is
a separate kernel and works with the pass-0 bank too. The terminal content itself needs the
pass-2 K/V capture (one 16K run with sharing off) before any PPL claim; the CPU dump gate is
negative.

---

## 8. The never-tried list (what is actually new here)

1. **8-lane thread-major weight permutation** — the record contains a lane-*contiguous LDS
   stage* (95.4 GB/s, falsified) and a *lane-contiguous global* GEMV that is only described,
   never built. The global permutation needs no LDS at all, and the ladder already measures
   its rate on the same bank (315.4). This is the highest-value unbuilt change in the repo.
2. **LoopCD at greedy** — never applied; the model is a looped transformer and the per-visit
   states are already dumped.
3. **Halving visits with LoopCD as the quality bridge** — the "fewer visits" question has been
   asked as "which visit can we drop" (all-token pass elimination, QA 4/10 [M]) but never as
   "drop half and guidance the rest", which is the form measured to work.
4. **Terminal KV sharing** — we tested pass-0 replacement (+6.26% PPL); the terminal form is
   the one with +0.85% PPL in the literature and it is a different tensor. **Measured
   2026-12-04: fails the 6.15% output gate by 4-10x (27-64%); the 0.64 GB claim is 4x off
   (4 global banks = 2.56 GB, equal to today's pass-0 share).**
5. **DRY as a bounded replacement for the family ban** — the ban is a hard truncation, which
   the 2026 paper shows can lock the loop rather than break it.
6. **Live-session checkpoint with per-component sidecars** — `--session` grows the KV but does
   not persist the live state; the SGLang unified-radix design is the missing schema.

---

## 9. Falsifiers and the single cheapest experiment

**Cheapest experiment (≈1 day, bit-exact, no quality risk):** repack 180.49 MB of the expert
bank into the 8-lane thread-major layout and run the existing bench with the fixed
per-dispatch timer, same window. The control command already exists:

```powershell
cd rust-engine
.\target\release\ffn-r4-bench.exe --experts 128 --layouts 68 --rounds 5 --iters 8
# the gate run is the same line with `tr8` added to --layouts
# (one enum arm in ffn-r4-bench.rs:761, plus a repack of the same tensor bytes)
```

Pass: `tr8` ≥ **250 GB/s sustained** and `diffbits 0` on all 294,912 rows. Kill: `tr8` < 180
(then the ladder does not transfer to the real bank and the 42% is something else). This one
cell decides 16-23% of the token and it is the only row in the table where the mechanism is
already measured at 2.23x on the same bytes.

**Cheapest zero-GPU experiment:** LoopCD-Hidden evaluated offline on the existing 500K qdump
(per-visit `o_r` is already stored for loop-sparse). Pass: greedy 500K QA ≥6/10 with A(8)
unchanged. Kill: <4/10 — then collapse is in the weights, not the readout, and only #9/#10
can move it.

**Pre-registered falsifiers:**
- #1 not ≥250 → the ladder's 4 B/4 B stride does not transfer; look at the expert gather's
  host-store path instead.
- #4 not ≤+3% PPL → our loop does not converge (Ouro-like); #3's premise dies with it.
  **Measured 2026-12-04: K/V 42-105% across passes, full-rank; terminal proxy 27-64% output
  error vs the 6.15% gate. The premise fails at 16K [M, §7.1].**
- #3 at 4 visits not ≥9/10 even with LoopCD → the visit count is load-bearing; only #10 moves.
- #7 turn-2 TTFT not ≤0.15 s → the sidecar state is not the missing piece, the disk read is.
- Any efficiency cell quoted without a same-window L68 control is invalid (the 2x spread).

---

## 10. Sources

**External, measured.**
- Kwon et al., *PagedAttention / vLLM*, SOSP 2023 (2-4x, <4% KV waste).
- Yu et al., *Orca*, OSDI 2022 (continuous batching, 36.9x over FasterTransformer).
- Zheng et al., *SGLang / RadixAttention*, NeurIPS 2024; SGLang blog *Unified Radix Cache*,
  2026-09-23 (Inkling-Small FULL+SWA+MAMBA: 15.5K→67.1K effective input tok/s, 96.8% hit,
  1.23 s TTFT; SWE-bench TTFT -16.6%); *HiCache*, 2026-10-19.
- AWS Builder Center, *Prompt Caching with SGLang RadixAttention*, 2026-07-31 (A10G,
  2,871 tokens: 692.3 → 69.3 ms, 2,870 cached).
- kt cloud, SGLang vs vLLM prefix caching on H200, 2026-12-03 (TTFT 10,453 → 4,642 ms).
- deepindeepsea, *R9700 vLLM Concurrency Benchmark*, 2026-05-28 (gfx1201, 32 GB, 32K:
  7.52 / 15.15 / 22.69 / 30.18 tok/s at N=1/2/3/4).
- intel-arc-pro-benchmarks, 2026-09 (gpt-oss-20b on vLLM, 24 GB: 35.1 / 70.0 / 133.9 / 241
  tok/s at N=1/2/4/8; llama.cpp without continuous batching: 32.0 → 28.8 → 20.7).
- Qiita, RTX 4070 12 GB, Qwen3.5-4B FP8, c1→c8: vLLM 5.28x (-34% per request), SGLang 6.94x
  (-13%).
- Liu et al. (Apple), *Decoding Looped Transformers Better for (Almost) Free*, arXiv:2610.02185
  (LoopCD; Huginn-0125 3.5B +0.74 logit / +0.83 hidden; code-gen +5.13; halved depth closed
  in 6/6 settings).
- *Towards Looped Models Done Right*, arXiv:2610.06833 (terminal KV sharing: 4 of 12 banks,
  ≤+0.85% PPL; distilled prefill 1.79x).
- *Loop-Count Schedules in Looped Transformers*, arXiv:2611.29704 (first-pass K/V reuse costs
  0.01-0.03 nats, halves the cache).
- *The Teacher Is Already Inside (ELPSD)*, arXiv:2611.32452 (self-distillation toward LoopCD,
  exact reverse KL, no reward).
- *Don't Repeat Yourself*, arXiv:2608.22761 (DRY: -47% SER@4 over 16,566 generations,
  distinct-4 0.958→0.975).
- *When Do Repetition Loops Lock?*, arXiv:2610.24715 (hard truncation removes the exit).
- *E8 Lattice Key Quantization*, arXiv:2610.15384 (6.0x, 32,592 B/tok, 100% needle 4K-16K).
- vLLM blog, *TurboQuant* study, 2026-05-11 (storage-only compression; SWA/hybrid unsupported).
- Frantar et al., *MARLIN*, arXiv:2408.11743 (16x64 pre-shuffled tiles, A10 3.9x).
- `2kiss/flash-attention-rdna2` (RX 6800 XT: paged-KV 505-528 GB/s = 99% HBM; register
  double-buffer 3x; LDS conflicts 58%).
- llama.cpp discussion #23310 (RX 6700 XT gfx1031: K tile 256→128 = -11.96%).
- Gong et al., *MonoMoE*, arXiv:2609.04244 (H200, 1.54x over vLLM grouped GEMM).
- `tools/inference-optimisation-skill` ceilings.md / levers.md (B390 55% of ceiling, GEMV at
  76 of 115 GB/s; B70 4096→1024 threads 48.5→56.9; B390 64-row M-block +7% bit-exact;
  66K turn-2 TTFT 36 s → 0.45 s; 32K 29 s → 0.95 s; fusion under graphs 0%).

**Ours.** `docs/plan-50.md` (ladder 141.5 vs 315.4; dequant isolation 141.1/139.3/140.2;
occupancy flat; 2x window spread), `docs/dual-request.md` + `results/raw/dual/` (0.98x,
2,792 dispatches, 2.51 ms = 1.8% sharing), `docs/terms-5.md` (§1 LDS re-reads, §5 1.23 us
marginal dispatch, §7 the 95-115 ms pass), `docs/ffn-r4.md` §1-2 (L80 probe withdrawn, 68 B
bank is 4-byte aligned), `docs/cross-pass-kv.md` (+6.26% PPL), `docs/breach-500k.md` §9 (what
is closed), `docs/agentic.md` (`--session`, 1.8 s TTFT, 6.5 s checkpoint read),
`docs/quality-500k.md` / `plan-50.md` (greedy 2/10, 0.6 6/10, A 3.2138 vs 1.9742),
`tools/ceiling-inkling.json` + `skills/.../scripts/ceiling.py` (the n^2 bug).

## Update: the thread-major repack measures 176.2 GB/s, below its own kill gate

R6's top lever was the 8-lane thread-major permutation (consecutive lanes read
consecutive 4 B words). Built and measured: **176.2 GB/s useful / 207.3
requested, diffbits 0** on the real 180.49 MB bank [M, `results/raw/ffn-r4/tr8.log`],
against 139.3 for the 68 B layout and 185.0-195.5 for the shipped kernel in the
same session. The sector amplification is gone (139 -> 207 requested) but the
repack pays +17.6% bytes and the decode floor is unchanged, so it is 5% *below*
the shipped kernel and below the 180 kill threshold. Killed; see
`docs/ffn-r4.md` 28.
