# R8: the 4-point gap is NoPE dilution, not KV; the 2x window is an MCLK state; the 128K cell is one fusion from 30

Research round, **2026-12-04**. **No GPU work was submitted for this document.** The only
device access was read-only ADL PMLog telemetry during another agent's capture (named below);
that is not a benchmark. Labels: **[M]** measured on this box (raw artifact named), **[L]**
measured elsewhere with the hardware named, **[A]** arithmetic on measured terms, **[P]**
projection with no measurement behind it, **[?]** not in the record.

Inputs read: `docs/ceiling-audit.md`, `docs/quality-500k.md` (all), `docs/qa-500k-audit.md`,
`docs/breach-500k.md`, `docs/above-ceiling.md`, `docs/rate-limit-windows.md`,
`docs/qk-cap-audit.md`, `docs/m1-audit.md`, `docs/terms-5.md`, `docs/what-worked-what-didnt.md`,
the tail of `docs/autonomous-log.md`, `results/raw/ab-an.log` / `ab-iq2.log` (same-window
visit-bench, committed in this round), and the publisher's card/paper.

New artifact this round: `scripts/window-gate.ps1` (one-command state certifier, CPU-only,
self-tested), `results/raw/window/adl-live-10s.txt` (10 s of live ADL under a 99% / 137 W
compute load), and the verdict JSONs from the self-test.

---

## 0. Verdict, in five sentences

1. **The 128K -> 500K drop is not KV precision.** It is the NoPE far field: the 1,024-token
   banded bias is **identically zero** beyond 1,024, so the 8 global visits are content-only
   there; at 500K the softmax is diluted (top-1 p **3.5%**, top-10 mass 10.4%, **130**
   effective keys, **42%** top-1 flips under the q4 sigma) and the losses are same-type entity
   confusions, not missing evidence. The publisher's own **MRCR v2 8-needle 256K-512K = 46.4%**
   measures the same degradation.
2. **Three of the brief's four candidate fixes are closed by measurement/architecture**:
   banded-bias scaling is a no-op (zero tail), sink calibration is a 6% effect with no QA gain
   (6/10 at 16K), KV normalisation is already exact (Q/K clip, unit-RMS V, offset statistic
   0.18-0.41 bits). The live one is **attention scale**: the model already applies
   `tau(pos) = 1 + 0.1 ln((pos+1)/8192)` (1.0679 at 16K, 1.4112 at 500K), and the NoPE
   length-generalisation paper's fitted requirement is ~4x steeper per doubling.
3. **The best training-free quality lever is retrieval-then-reread into the last 1,024
   tokens.** External R&R measures **+16 points** average QA; Lost in the Middle measures a
   **22-point** position swing; and it targets the only band in this architecture where the
   banded bias is nonzero and the KV can be exact bf16. Expected **6 -> 8-9**, cost ~2x decode,
   zero engine change.
4. **The 2x window is the MCLK DPM state.** 95/66 = **1.44**, and 1000/673 = **1.49**; the
   measured ladder is 315.5 / 200.4 / 141.7 GB/s. The control is a same-state, interleaved,
   median-of-6 A/B with the 160 MiB flush rate as the primary probe — **not** the ADL mem_clk
   sensor, which read **182-184 MHz at both idle and 99% / 137 W** on this box. One command:
   `scripts/window-gate.ps1`.
5. **At 128K the largest term is the weight stream (~20 of 45 ms)**, but the largest *measured
   single win* is the FFN-control fusion (**-10.6 ms**: 44.76 -> 34.16 ms, 29.3 tok/s), and
   the attention swap is **-4.4 ms** (44.76 vs 49.19, same window). Adding the bit-exact 72 B
   KV repack and the IQ4_XS lane map lands **29-33 ms = 30-34 tok/s at 9/10**.

---

## 1. Question 1: why a NoPE + SWA-1024 + 8-global model loses 4 points from 128K to 500K

### 1.1 The position budget is 1,024 tokens, then tau

The publisher's own architecture description (arXiv:2611.29092 §II) is explicit: position is
encoded by **depthwise short convolutions (width 4)** and an **additive relative bias of extent
R = 1,024**, plus a query-dependent sink. The paper's split-attention section states the
consequence: for a global visit at N > 1024, *"the additive relative bias is nonzero only on the
newest R = 1024 keys"*. The far prefix `[0, N-1024)` is attended with **zero positional bias**
[L]. Our engine agrees: the bias index is `min(d, 1024)`, and for `d >= 1024` it is `0`, which
`qk-cap-audit` verified as algebraically identical to the reference [M].

So beyond 1,024 tokens the only position-dependent term left in the score is **tau**:

```
tau(pos) = 1 + 0.1 * ln(max(1, (pos + 1) / 8192))
score    = (dot * scale + bias) * tau
```

`tau` is applied in every attention path (`attn_scores.comp:81`, `attn_fused4.comp:90`,
`attn_window.comp:240`, `attn_prefill2.comp:330`) [M, `qk-cap-audit` §1]. Its measured
sensitivity is the exact 16K-invisible / 500K-large profile:

| cell | tau | attention-output change | cos |
|---|---:|---:|---:|
| 16K | 1.0679 | - | - |
| 500K | 1.4112 | **18.13%** vs 16K tau (at the 16K geometry) | **0.796** |
| drop tau at 16K | 1.0 | 3.91% | 0.986 |

[M, `qk-cap-audit` §3.5]. The 16K -> 500K tau change alone moves the attention output 18%,
which is larger than q4's 5.26%/visit. This is the mechanism the publisher chose to compensate
for length; the question is whether its slope is right at 500K.

### 1.2 The measured curve, and what the losses actually are

| context | score | evidence |
|---|---:|---|
| 16K, old prefill | 6-10/10 depending on binary | [M] `qa-500k-audit` §3: same `q16d3` is 10/10 on the 13:17 K9 binary, 6/10 on v2fix, 8/10 with effort high |
| 128K, complete `c7` | **9/10** | [M] `quality-500k` §12.4 |
| 500K, complete `c30`/`srv30` | **6/10 machine, 5/10 quote-verified** | [M] `qa-500k-audit` §4 |

The 24 loss-events split **0 absent / 2 scorer / 22 model / 0 truncation** [M, `qa-500k-audit`
§6]. The 22 model losses are not random: they are **same-type entity confusions**, which is what
content-only retrieval over 30x more distractors produces:

| id | expected | 500K answer | the confusion |
|---|---|---|---|
| k01 | Anna Pavlovna Scherer | "Anna Mikhaylovna" (c30) / "Anna Mik DruDrubet" (srv30) | another Anna |
| k02 | Prince Hippolyte | "Prince HipHippoly ... Kuragin" (scorer miss) / "not stated" (srv30) | stutter or abstain |
| k08 | Lise | "Princess Mary is the only plausible wife" (c30) / "the only listed wife is Natasha" (srv30) | another wife |
| k10 | Andrew+Pierre+war+career+suit | "Prince Dessalles (the young tutor)" / "Andrew ... losing his son" | wrong summary |

The geometry says why: at 500K layer 23, **top-1 p = 3.5%**, top-10 mass **10.4%**, top-1
margin 0.410, about **130 effective keys**, and the top-1 key **flips 42%** under the
16K-measured q4 score noise [M, `attn_geometry.txt`, `qa-500k-audit` §7]. At 128K the same
model is 9/10; at 500K the query has 3.9x more keys competing for the same softmax mass and no
distance signal to suppress the extra distractors.

The k-set is a **primacy-zone test**: every passage is in the first 3.2% of the document, 484K
to 497K tokens from the question [M, `qa-500k-audit` §3]. The 20Q is the only spread fixture:
4/20, with passes at depths 0.71%, 5.56%, 39.78% and 99.96%, and the 6-39% and 40-99.9% bands
empty [M]. So 6/10 is not a 500K-wide score; it is a primacy score. A 60Q position-stratified
fixture is a prerequisite for any stronger claim (§7).

### 1.3 What the publisher measured, and what it did not

The model card's own evaluation table reports:

| benchmark | Inkling-2-Mini | what it means |
|---|---:|---|
| LongBench v2 | 66.9% | standard long-doc suite, not 500K |
| GraphWalks BFS 256K | 69.7% | graph walk, 256K |
| **MRCR v2 8-needle 256K-512K** | **46.4%** | the band we are in: multi-needle retrieval is **not** near 90% |
| NIAH quality in the 1M paper | 3/3 passkey at 8K, 16K, 32K | only to 32K; the paper's limitation says so |

[L] model card, [L] arXiv:2611.29092 §IV-C and §V. The 1M number is a **capacity** claim; the
publisher's own multi-needle number at 256K-512K is 46.4%. Our 6/10 on a primacy-zone
single-needle set is consistent with that, not evidence of an engine bug.

### 1.4 What the NoPE papers say about >128K

- Haviv et al. 2022 and Kazemnejad et al. 2023 established that a causal decoder without
  positional encodings still learns position implicitly, but extrapolates poorly; NoPE is
  *better* than RoPE out of distribution, not immune [L].
- **Wang et al., arXiv:2404.12224** (1.1B, TinyLlama backbone, trained at 2,048) is the
  measured curve and the fix:
  - base NoPE PG19 PPL: 2K **14.6**, 4K **326.9**, 8K **>1000**, 16K **>1000**;
  - uniform scale `lambda = 1.2/sqrt(d)`: 4K **16.0**, 8K **513.7**;
  - `lambda = 1.5/sqrt(d)`: 4K 20.2, 8K **45.3**, 16K **224.1**;
  - `lambda = 1.8/sqrt(d)`: 4K 42.4, 8K 69.1, 16K **198.8**;
  - head-based scale, 18K fine-tune: 2K 18.3, 4K 19.0, 8K 18.8, 16K **30.4**, passkey **81**,
    LongBench 17.0.
  The paper's rule is **1.2x at 2x length, 1.5x at 4x, 1.8x at 8x**, i.e. about **0.3 per
  doubling** [L]. The failure correlates with **attention entropy** (distraction), and the fix
  is a frozen-weight logit scale. Uniform scale hurts short PPL (2K 14.6 -> 30.4 at 1.8x);
  head-based scale avoids that (18K model: 2K +3.7 only) [L].
- **arXiv:2402.09371** finds length generalisation "not robust" across seeds and data order,
  and NoPE also degrades beyond the training length [L]. So the paper's curve is a mechanism,
  not a guarantee.

**Our tau is ~4.3x shallower than that rule.** `0.1 * ln(2) = 0.069` per doubling vs the
paper's ~0.3. But the absolute values do not transfer: the model is released with a 1M context,
so tau is part of its training distribution, not an OOD patch. The test is a **sweep**, not a
formula: multiply tau on the 8 global visits by `m` in `{0.9, 1.0, 1.1, 1.2, 1.32, 1.5}`,
measure the post-W_O error and the top-1 margin offline on the 500K qdump, then run QA on the
best one or two. `m = 1.32` is the value that makes 16K tau equal today's 500K tau — the
`qk-cap-audit` cell that moves the output 18.1% with cos 0.796 — so it is the high end of the
sanity range, not a recommended default.

### 1.5 The four candidate fixes: three closed, one live

| candidate | verdict | evidence |
|---|---|---|
| banded-bias scaling | **no-op for the far field** | the bias is identically zero for `d >= 1024` [L arXiv:2611.29092 §III-B; M `qk-cap-audit` §1]. Scaling it changes only the last 1,024 keys, which are already the exact recent window. It cannot move a 484K-distant needle. |
| sink calibration | **measured 6% effect, no QA gain** | first 16 keys are 5.4-6.3% of mass at 500K layer 5, 41-45% top-1 in the first 128; an f16 first-16/128 sidecar removes 5.99%/6.16% of the q4 output error; the 16K layer-5 sidecar scores **6/10**, no +1 [M, `quality-500k` 2026-12-03 23:10]. The 500K arm was blocked, but the effect size is 6%, not the 4 points. |
| KV normalisation | **already exact** | Q/K are L2-clipped at 22.627, V is unit-RMS, the offset-fragility statistic is **0.18-0.41 bits** (benign threshold 1.3) [L arXiv:2611.29092 §II-A]; 2.06-bit SRFT KV adds **+0.1296 PPL** (1.9%) and passes **3/3** 7-digit passkey at 8K/16K/32K [L]. K9/V40 beats its q4 control on mean/p90/worst [M]. Precision is not the 4-point term. |
| **per-layer / per-head attention scale** | **live, never swept** | tau exists and is position-dependent [M]; the NoPE paper measures the scale as the fix [L]; the 500K top-1 mass is 3.5% [M]. No experiment in the record changes tau or applies a per-head multiplier. |

One corollary: **do not spend KV bytes to fix 500K QA.** The 72 B repack and K9/V40 are speed
levers; the quality budget is in the attention distribution, not the cache precision.

---

## 2. The ranked table

Rank is expected product impact per engineering day, quality first, then the stability control
that makes every other number admissible, then the 128K speed cell. `★` = never tried on this
project. Effort is wall-clock days. Every gate names the pass and the kill.

| # | mechanism | measured claim + hardware | applies to us | effort | gate + command | label |
|---:|---|---|---|---|---|---|
| **1** ★ | **Retrieval-then-reread (R&R)**: retrieve top-k passages, put them in the **last 1,024 tokens**, answer again; optionally echo the question there. | R&R: **+16 points** average QA (GPT-4 Turbo / Claude-2.1, documents to 80K) [L, EMNLP 2024 Findings 2024.findings-emnlp.742]. Lost in the Middle: **75.8% first / 53.8% middle / 63.2% last** on GPT-3.5, 20 docs; closed-book 56.1% [L, 2307.03172]. Length alone still costs up to 4% on RULER QA2 at 32K even with perfect retrieval [L, EMNLP 2025 Findings]. | Our far field has **zero** positional bias; the last 1,024 keys are the only band where the bias is nonzero, and keeping them exact bf16 is a ~10 MB sidecar. It converts a 500K content-retrieval problem into a 1K local one. | 1 d harness + 1 CPU BM25/embedding pass | 500K 10Q **>=8/10**, 16K >=9/10, 3 seeds, same binary hash. `python scripts/qa_rr.py --fixture fixtures/qa-500k-gate.tsv --topk 4 --place tail` then the existing serve; **cheapest experiment in this doc** | [L]+[A] |
| **2** | **Window gate**: certify the MCLK state of every cell; interleave control/candidate/control; median of >=6. | Same binary: **52.2 / 57 / 63.6 / 78 ms** in four windows [M, `ceiling-audit` §5.1]; operator brief: **66 vs 95 ms** in one hour; 95/66 = **1.44** vs 1000/673 = **1.49** [M/A]. Live ADL under 99% / 137 W: **182-184 MHz**, same as idle [M, `results/raw/window/adl-live-10s.txt`]. | Every A/B in the project. Without it, a 1.5x state change is read as a kernel regression. | 0.5 d (script landed) | Cell is admissible only if the 160 MiB flush is **>=250 GB/s** before/after, and the control and candidate are in the same state; else rerun. `pwsh scripts/window-gate.ps1 -Tag <cell> -FlushBench rust-engine\target\release\ffn-r4-bench.exe -Command "<cell>"` | [M]+[A] |
| **3** | **FFN-control fusion**: one dispatch for `down_cur/down_msg/gain/forget` + F16. | **20.7 ms / 192 dispatches of 1.1 MB = 10.6 GB/s** (108 us per dispatch, 3.4 us of bytes) at 128K [M, `ceiling-audit` §4.3]. Same-window visit-bench: An **44.76 -> 34.16 ms** (-10.60), IQ2 **49.19 -> 38.61** (-10.58) [M, `results/raw/ab-an.log`, `ab-iq2.log`, committed in this round]. | Every token; the largest measured single win at 128K, and it is already specified. | 1 d | 128K p50 **<=35 ms**, 16K/500K QA unchanged, logits identical (or cos >= 0.99999). `serve-500k ... --count-commands --logits-hash` | [M] |
| **4** ★ | **Tau multiplier / per-head tau** on the 8 global visits. | tau 1.0679 @16K -> 1.4112 @500K; the change alone moves attention output **18.13%** (cos 0.796); dropping tau @16K is 3.91% [M, `qk-cap-audit` §3.5]. NoPE 1.1B: PPL 8K **326.9 -> 45.3** at lambda 1.5, 16K **>1000 -> 224.1**; head-scale 16K **30.4**, passkey **81** [L, 2404.12224]. | The model's tau slope is 0.069/doubling; the paper's fitted rule is ~0.3/doubling. One constant per global visit (or 8x8 per head). | 1 d CPU screen + 1 constant | Offline: post-W_O mean **<=1%** vs exact at the best `m`, top-1 margin up, 16K unchanged. GPU: 500K **>=7/10**, 16K **>=9/10**. `python scripts/tau-sweep.py --qdump results/raw/sel-fit/qdump-500k-fit.bin --mult 0.9,1.0,1.1,1.2,1.32,1.5 --metric post-wo` | [M]+[L]+[A] |
| **5** ★ | **Self-consistency over 5 samples at temp 0.6**, entity vote. | **+17.9 GSM8K, +11.0 SVAMP, +12.2 AQuA, +6.4 StrategyQA, +3.9 ARC** at 40 samples (PaLM-540B); gains saturate at 5-10; small models can get worse [L, 2203.11171]. Our single-sample seed range is 6-8/10 [M]. | Diagnostic: if 5 samples vote to 8/10, the answer is in the distribution and a verifier/selector is worth building; if not, the fix is in the readout or the weights. | 0.5 d harness | 5 seeds x 10Q, entity vote; **>=8/10** means readout-limited; cost 5x (105 s/Q at 66 ms/token). `1..5 | % { serve-500k ... --seed $_ --decode 320 --out sc-$_.txt }` then a 30-line vote scorer | [L]+[M] |
| **6** | **IQ4_XS / q4_K lane map**: port the q8_0 16-lane-per-block row map to the 4-bit GEMV. | q4_K **102.3 GB/s** on the real bank vs q8_0 247.9 and q5_K 199.5 [M, `fmt.log`]; same-architecture llama.cpp on RX 6800 (gfx1030) reaches **407 GB/s (79.5% of 512)** on Q4_0 and IQ4_XS-27B [L, llama.cpp #10879]. IQ4_XS is unmeasured; 102 is a floor, break-even for the attention swap is 130 [M/A, `ceiling-audit` §2.3]. | The 128K weight term (2.116 GB at 4.43 bpw) and the 500K attention block. | 1 d bench + 2 d ship | **>=250 GB/s** on the real 2.116 GB bank, diffbits 0; 128K <=35 ms; 9/10 unchanged. `ffn-r4-bench --formats q4k,iq4xs --lanes 16` | [M]+[L] |
| **7** ★ | **DRY** bounded repetition penalty, replacing the family ban. | **-47% relative SER@4** over 16,566 generations, 3 models 1.5-7B, 3 seeds, 9 prompt families; distinct-4 **0.958 -> 0.975** [L, 2608.22761]. The companion paper shows hard truncation can *remove the exit* [L, 2610.24715]. | Our decode is a documented reasoning loop; the family ban is a hard truncation and the stutter corrupts names (k01/k02/k07). | 1 d | 500K **>=7/10**, 16K >=9/10, gamma=0 parity 0/256. Add `--dry 0.8` to the sampler | [L]+[M] |
| **8** ★ | **LoopCD (hidden form) at greedy**. | **+0.83** on the 7-bench mean, **+5.13** code-gen, no extra forward (Huginn-3.5B R=32) [L, 2610.02185]; halved-R deficit closed in 6/6 settings [L]. | Greedy is **2/10** [M]; the per-visit `o_r` is already dumped. At 500K spec is dead, so this is a quality-only path. | 2-3 d | Greedy 500K **>=6/10**, A(8) 3.2138 unchanged on 552 positions, 16K >=9/10. Offline on the qdump first | [L]+[M] |
| **9** ★ | **60Q position-stratified fixture + binary hash + 3 seeds**. | k-set is 100% in the first 3.2%; 20Q is 4/20 with passes only at 0.71/5.56/39.78/99.96% and empty 6-39% / 40-99.9% bands [M, `qa-500k-audit` §3]. Same `q16d3` scores 10/10 / 6/10 / 8/10 across binaries [M]. | Without it, "500K = 6/10" is a primacy-zone number and no fix can be attributed. | 1 d CPU | A curve, not a count: 20 needles at 0-10%, 20 at 40-60%, 20 at 90-100%, 3 seeds, one binary hash. `scripts/build-qa-60q.py` + `qa-groundtruth.py` | [M]+[A] |
| **10** | **72 B KV repack** (drop the 8 dead scale bytes). | **-0.512 GB** at 500K, **-2.2 ms** at 237 GB/s, **bit-exact** (`max_abs = 0`) [M, `ceiling-audit` §3.1; `attn-bytes-audit` §5.2]. | 500K bytes and the 128K KV term (-0.134 GB, ~-0.5 ms); zero quality risk. | 1-2 d | `max_abs == 0`, bytes/key 72 on a real 500K visit. `serve-500k ... --bench-attn2-early` | [M] |
| **11** ★ | **DoLa layer contrast**: final coda layer vs an earlier layer's logits. | **+12.9** Truth x Info on LLaMA-7B (19.2 -> 32.1), **12-17 points** across LLaMA, training-free [L, 2309.03883]. | The loop's pass axis is LoopCD; the **layer** axis is untried. Our losses are entity identity, which a factual-contrast decode can sharpen. Cost: +1 head projection/token (~2.2 ms at 128K). | 2 d | 500K **>=7/10**, 16K >=9/10, no extra forward beyond the head. Two hidden taps + one head GEMV | [L]+[A] |
| **12** ★ | **Expert slab allocation** (15 experts per slab) to stop WDDM 2 MiB page rounding. | Basalt's 16 GB patch: slabs of 15; alone, each expert was rounded to 2 MiB and **40% of that memory was lost**; 870 -> **~60** experts left in RAM, 43.6 -> **90.1 tok/s** at 131K [L, Basalt card]. | Our 4.0 GB host-visible expert store and WDDM budget; freed capacity is KV/lane headroom at 500K. | 2 d | Host-visible bytes per expert <= 2 MiB rounding, no OOM, answers identical on 16 tokens. Allocation audit via `VK_EXT_memory_budget` + `\GPU Process Memory(*)\Shared Usage` | [L]+[M] |
| **13** | **Closed for quality**: KV precision cuts, ACT/sink calibration, banded-bias scaling. | 2.06-bit SRFT +0.1296 PPL / 3-of-3 passkey 32K [L]; K9/V40 better than q4 control [M]; ACT +7.30% avg on Llama-30B [L] but our sink sidecar is 6/10, no gain [M]; bias tail is zero [L/M]. | Keep K9/V40/72 B for **bytes**, not for QA. Do not re-run 2-bit KV expecting the 4 points. | - | Re-open only with a 500K f32 KV reference that shows the q4 error at 500K (today 5.34% is [P], imported from 16K) | [M]+[L] |

**What the table says in one line:** the quality gap is a distribution problem in the 8 global
visits and is attacked by prompt geometry (#1) or attention scale (#4), not by more KV bits;
the measurement problem is the clock (#2); the 128K speed problem is one fusion plus one kernel
map (#3, #6).

---

## 3. Question 2: measured techniques that lift long-context QA on a frozen model

| technique | measured delta | hardware / setting | cost | for us |
|---|---:|---|---|---|
| **R&R: reprompt + in-context retrieval** | **+16 points** avg QA | GPT-4 Turbo / Claude-2.1, docs to 80K [L, 2024.findings-emnlp.742] | 2 forwards + top-k retrieval | **Best fit.** Second pass sees the retrieved passages adjacent to the question, inside the 1,024-token bias window. |
| **Prompt ordering (evidence first vs middle vs last)** | **75.8 / 53.8 / 63.2%** | GPT-3.5, 20 docs [L, 2307.03172] | 0 (same tokens) | Our k-set is already at the **primacy** position (75.8% analogue) and still 6/10; the gain is in **shortening**, not reordering. |
| **Found-in-the-Middle attention calibration** | **6-15 pp** (v1; 10 pp in the ACL version), 22/24 cases | Vicuna-7B-16K, Tulu-2-7B [L, 2406.16008] | a per-document bias estimate | Needs a document-level attention read; our 8 global visits already expose scores. Medium effort, after #1. |
| **Self-consistency** | **+17.9 GSM8K, +11 SVAMP, +12.2 AQuA** at 40 samples | PaLM-540B [L, 2203.11171] | 5-40x decode | Diagnostic and a batch-QA product; not a single-stream feature. 5x at 66 ms = 105 s/Q. |
| **DoLa** | **+12.9 Truth x Info** (19.2 -> 32.1), 12-17 pts | LLaMA-7B/13B/33B [L, 2309.03883] | +1 head projection | Layer-axis contrast; cheap; targets entity/fact identity. |
| **LoopCD** | **+0.83** 7-bench mean, **+5.13** code-gen | Huginn-3.5B R=32 [L, 2610.02185] | 0 extra forward (hidden form) | Loop-axis contrast; only pays if greedy is the product or if it also helps at T=0.6 (unmeasured). |
| **DRY** | **-47% SER@4**, distinct-4 0.958 -> 0.975 | 3 models 1.5-7B, 16,566 gens [L, 2608.22761] | ~0 | Replaces the family ban; attacks the stutter directly. |
| **Re2: "Read the question again"** | **+2.68%** GSM8K CoT, **+4.00%** MultiArith; Llama-2-70B **+6.98%** GSM | 14 datasets, 112 tests [L, 2309.06275] | ~0 (repeat the question) | Fold into #1: echo the question at the end, after the retrieved passages. |
| **ACT: attention-sink calibration** | **+7.30%** avg on Llama-30B | training-free, classification/QA [L, 2024 ACT] | an input-adaptive calibration pass | Our sink probe is negative (6/10, 6% of q4 error); only revisit for **mid-sequence** harmful sinks, which we have not enumerated. |
| **Answer-format constraint** | no clean measured delta | - | 0 | Our 320-token ramble is a confounder: run a decode-32, "answer in one sentence" control before claiming a format win. The model card itself recommends output caps because of reasoning loops [L]. |

Two honest negatives that save work: **"just add more KV precision" is not on this list**
(§1.5), and **"reorder the existing 500K prompt" is not either** — the evidence is already at
the primacy position; the measured lever is *distance*, which is why R&R (a second, short
context) beats reordering.

---

## 4. Question 3: the 2x window spread, and how to detect/normalise it in one command

### 4.1 The arithmetic points at MCLK, not at the kernel

The operator's 66 vs 95 ms is **1.44x**. The RX 6700's memory DPM ladder and the measured
stream rates are:

| state | MCLK | theoretical (160-bit) | measured stream | ratio to state 3 |
|---:|---:|---:|---:|---:|
| 1 | 456 MHz | 145.9 GB/s | **141.7** (97.1%) | 2.23x |
| 2 | 673 MHz | 215.4 GB/s | **200.4** (93.0%) | 1.49x |
| 3 | 1000 MHz | 320.0 GB/s | **315.5** (98.6%) | 1.00x |

[M/A, `rate-limit-windows` §0-1; the 68 B pattern kernel, the control stream and the shipped
GEMV all land on the same ladder]. 95/66 = 1.44 is within 3% of state 3 / state 2. The earlier
2.2x sessions are state 1. The code is exonerated: the same binary, same 180.49 MB buffer and
same control-stream kernel read **315.5 GB/s** in one session and **130.0 hot / 87.2 cold** in
another [M, `rate-limit-windows` §1].

### 4.2 The causes, ranked

1. **MCLK DPM state** (dominant). The card can sit in state 1/2 under a compute-only Vulkan
   queue with no present/3D load; a 144 Hz VRR display and `GPU Workload = Graphics` are the
   known triggers [L amd#1655, Ubuntu #2169747, koboldcpp #978; M registry].
2. **Thermal / power throttle.** Idle edge was 52 C, 60-62 C in the new samples, three 0xD1
   bugchecks in five hours, and the state is not deterministic across reboots [M].
3. **A co-tenant or WDDM paging.** The dual-lane run and the 30-vs-41 tok/s Strata report show
   a 27% loss when a buffer is paged, not a uniform 2x [M/L]. The stream buffer is
   `DEVICE_LOCAL` and exonerated for the 2x [M].
4. **Submission / dispatch.** 1,000 dispatches in one submit read p10/p90 = 141.6/141.3 GB/s,
   flat across 64/180/512/2048 MB — clock, not dispatch [M, `rate-limit-windows` §6].
5. **Driver / WDDM cap.** The same driver, same binary reaches 315.5; Windows is not the cap
   [M].
6. **Memory placement.** `DEVICE_LOCAL|HOST_VISIBLE` on a no-ReBAR box is a separate trap; the
   stream is plain `DEVICE_LOCAL` and reads 315.5 in the fast session [M].

### 4.3 A new calibration caution: the ADL sensor is not the DPM read

The rate-limit document inferred the DPM state from the **rates** and recommended
`tools/adl-clock.py` as the live confirmation. This round read the sensor live during a 99% /
137 W compute load (the V40 capture) and at idle:

```
t=0  gfx=42  mem=182  util=7   W=27      (idle)
t=3  gfx=2517 mem=182 util=99  W=137     (full compute)
t=4  gfx=2514 mem=184 util=99  W=138
```

[M, `results/raw/window/adl-live-10s.txt`, 10 s, all 7 duplicate adapters]. `mem_clk` reads
**182-184 MHz at both idle and full load**, and one sample read 1144 MHz. Sensor 2 is the ADL
`PMLOG_CLK_MEMCLK` index (verified against the ADL enum), so the reading is real; it simply does
not map 1:1 to the 456/673/1000 DPM table on this board, and it does not move between idle and
load. It is a **secondary** number, not the state discriminator.

The primary probe is the kernel: the **160 MiB store flush** every bench already runs. Its
measured rate is **135 GB/s at state 1, 257 at state 2-3, 263-269 in the fast sessions** [M,
`ffn-r4/*.log`]. A cell that does not print it can be certified by running the flush bench
before and after.

### 4.4 The standard control, and what "normalise" can mean

- **Interleave**: control, candidate, control; compare a candidate only with its neighbours
  (the same config moved 53.8 -> 49.5 an hour apart [L, inference-optimisation skill §Noise]).
- **>=6 samples, median**, not mean; discard the cold first run and the first boot after a JIT
  cache miss.
- **Bootstrap 95% CI of median(B)/median(A)**; accept "faster" only if the CI is above 1.0.
- **Same binary hash, same bank, same prompt, same flags**; one GPU job at a time (`gpu-lock`).
- **Report the state with every number**: flush GB/s, mem_clk (secondary), p50/p95, effective
  GB/s = bytes/token / ms.
- **Normalisation is only valid for the bandwidth term.** `ms_ref = ms * (flush/315.5)` is a
  first-order correction for a bytes-bound kernel; it is **invalid** for the latency/dispatch
  part, which does not scale with MCLK. So the honest rule is: **do not rescale a 95 ms cell to
  66 ms; reject it and rerun in a fast window.** If a number must be quoted from a slow window,
  quote the state and the raw ms, never a normalised ms.
- **Kill criteria**: flush < 180 GB/s for a regression claim; flush < 120 or a co-tenant for any
  claim.

### 4.5 One command

`scripts/window-gate.ps1` (new, CPU-only; it runs the command you give it, samples ADL in a
background job, parses the `clock warm: ... (X GB/s sustained)` line from pre/in-run/post, and
prints a verdict + JSON):

```powershell
pwsh scripts/window-gate.ps1 -Tag ab-an `
  -FlushBench rust-engine\target\release\ffn-r4-bench.exe `
  -Command "cd rust-engine; .\target-serve\release\serve-500k.exe ..\models\inkling-ptqAn.gguf --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c7 --ctx 131072 --decode 32"
# ADMISSIBLE only if flush_gbs_min >= 250 and exit_code 0; otherwise exit 2 and rerun.
```

Self-test (idle, no GPU work): `selftest2` parsed a synthetic 263 GB/s line -> `FAST`;
`selftest3` parsed 135 -> `STATE1`, 70 ADL samples, exit 2. The JSON is in
`results/raw/window/selftest3-verdict.json`.

---

## 5. Question 4: 2025-2026 systems decoding a 20-30B MoE at 100K-500K on 10-16 GB

| system | model / hardware | context | quality | tok/s | mechanism | what to port |
|---|---|---|---:|---:|---|---|
| **Basalt** (Inkling-2-Mini NVFP4 pack + patch) | same 26B MoE, **RTX 5060 Ti 16 GB**, 288 GB/s, Linux | 131K (524K max-context) | **KLD 0.0059 mean**, PPL **+0.26%**, **96.6%** same top token vs BF16; fp8 KV; 20x512-token WikiText-2 | **90.1** at 131K (71-117 by prompt); **52-54** at 103K depth; **82.9** short chat at 524K | NVFP4 experts 12.81 GiB, **8-bit KV ~16 KiB/token**, **elastic KV** (starts 8K, grows into expert cache), experts in **slabs of 15** (2 MiB page fix), 1,024-row prompt chunks, DSpark drafter, CUDA graphs [L, HF card] | **slab allocation**, elastic KV, 1,024-row chunks. Note it spends **more** KV bytes/token than our q4 cell and still wins: the weight/engine path, not the KV bytes, is the 16 GB advantage. |
| **Strata** (native Inkling packs) | same model, **RX 6700 XT 10/12 GB** (our card class) | 1M native | SQ-10 **92.35%** same-word / 89.79% WikiText; SQ-15 **96.68%** / 95.97% | **17.8** on RX 6700 XT; 24 GB pack on 7900 XT 54.7+ | native loop execution, SQ-10/15/20 packs, inactive experts in RAM, 8-bit KV, DSpark [L, HF card] | Confirms the card class: the best native engine is **17.8 tok/s**, essentially our 16K/128K. The 30+ cell is not free on this card; it is a kernel win (llama.cpp 407 GB/s). |
| **Inkling 1M MLX** (SRFT) | same model, **32 GB Apple M6**, 150 GB/s | 256K / 512K / 1M | 2.06-bit KV: **+0.1296 PPL** (1.9%), 3/3 passkey at 8K/16K/32K; quality not measured >32K | **17.09 / 13.81 / 9.52** | orthonormal **SRFT** (calibration-free, unit-RMS V), **split far/near** with exact LSE merge, 2-bit Lloyd-Max, GQA-packed Metal kernel 73.4 GB/s [L, 2611.29092] | **SRFT** is the best-quality 2-bit KV in the record (+0.13 PPL, no calibration); **split far/near + LSE** is the exact form of our banded-bias boundary. It does not fit 10 GB (19.49 GiB), so port the codec, not the machine. |
| **Qwen3.6-35B-A3B** (llama.cpp `--n-cpu-moe`) | 35B-A3B, **RTX 5060 Ti 16 GB** / 12 GB | 128K | not reported | **21-35** at 16 GB/128K; **16-27** at 12 GB/128K; 31-53 at 32K | attention+KV on GPU, sparse experts in DDR5, `--n-cpu-moe 17` [L, community benchmark] | The offload policy is ours already; the missing piece is the 4-bit kernel rate, not the placement. |
| **MoE-Lightning** | Mixtral 8x7B / 8x22B, **T4 16 GB** | batch | throughput paper | up to **10.3x** vs FlexGen (batch) | CGOPipe CPU-GPU-I/O pipeline, paged weights, hierarchical roofline [L, 2411.11217] | Only if we batch; single-stream m=1 is not its cell. |
| **ExpertFlow** | DeepSeek/Qwen, **20 GB cap** | long | - | latency **96-99.9%** lower than baseline | expert predictor, two-tier LRU, cache-aware routing [L, 2510.26730] | A prefetch/LRU idea for the 4 GB host store; orthogonal to this round. |

**The gap.** No system in the sources found reports a **20-30B MoE at 500K on 10-16 GB with both
quality and tok/s**. Basalt is the closest (16 GB, 524K max-context, speed at 131K, quality on
20x512-token WikiText chunks); the SRFT paper is the closest at 512K with quality (32 GB);
Strata is the closest on our exact card (17.8 tok/s, no long-context quality). Our 6/10 at 500K
and 17 tok/s is therefore **at the 2026 frontier for 10 GB**, not behind it. The frontier's
mechanisms are: 4-bit weights on a 16 GB card (Basalt), a calibration-free 2-bit KV codec
(SRFT), and expert tiering. The 10 GB cell cannot take the first; it can take the second and
third.

---

## 6. Question 5: the 128K cell — what takes 22 tok/s to 30+ at 9/10

### 6.1 Where 45 ms goes

At 128K the bytes are **4.40 GB/token** for the IQ2 product cell (the 8.18 figure is the
500K cell), or **3.71 GB** for the An cell:

| term | IQ2 bytes | An bytes | rate | ms | share |
|---|---:|---:|---:|---:|---:|
| weights | 2.811 GB | 2.116 GB | 141 / ~102 GB/s | **19.9-20.7** | 44-46% |
| global KV + SWA | 1.342 + 0.052 GB | same | 255 GB/s | 5.5-7.0 | 12-16% |
| score plane | ~0.199 GB | same | 237 GB/s | 0.8 | 2% |
| head | 0.246 GB | same | 111 GB/s | 2.2 | 5% |
| FFN control / per-kernel latency / barriers | - | - | - | **10.6-20.7** | 24-46% |
| **total** | **4.40 GB** | **3.71 GB** | **98 / 83 GB/s** | **45** | |

[A on the measured terms; the 45 ms / 21.0 tok/s cell is [M] `plan-50` §12.7; the An 44.76 ms
cell is the same-window visit-bench. The 9/10 is `c7` on the k-fixture on its own binary, not
the same transcript as the 45 ms cell; the binary hash is the missing header the audit asks
for.] The largest **term** is the weight stream (~20 ms). The
largest **measured single win** is the FFN-control block: the same-window visit-bench moves
**44.76 -> 34.16 ms** (An) and **49.19 -> 38.61 ms** (IQ2) when `ffnctrl` is fused [M,
`results/raw/ab-an.log`, `ab-iq2.log`; the committed projection is 20.7 -> 8 ms, -12.7,
`ceiling-audit` §4.3]. At 83-98 GB/s effective, the cell is **latency-bound**, not
bandwidth-bound: 4.40 GB at 45 ms is 31% of the 320 GB/s peak.

### 6.2 What comparable engines do about the weight term

- **llama.cpp on gfx1030 (RX 6800)**: 7B Q4_0 **407 GB/s = 79.5% of 512**; Qwen3.8-27B
  IQ4_XS 28.4 tok/s at 14.35 GB -> **407 GB/s**; HIP 358-374 [L, #10879]. The mechanism is
  **16 lanes per quant block with m in registers** (`mmvq`, 16 lanes/block) and **Marlin's
  16x64 pre-shuffled tiles** (16 contiguous B per thread, 3.9x on A10) [L, Marlin 2408.11743].
- **Basalt on 16 GB**: 90.1 tok/s at 131K, but with **NVFP4 tensor-core experts** and a
  drafter (3.76 tok/step on code). It is not an m=1 GEMV cell; it is a format + batch cell.
- **Our q4_K at 102.3 GB/s** is 32% of peak, 4x below the same-architecture 407. That is a
  kernel, not the card: q5_K reads 199.5 GB/s at 5.5 bpw, so the 4.5 bpw kernel is anomalous
  (`ceiling-audit` §2.2, gate 7).

### 6.3 The recipe to 30+, and its gate

Start from the same-window An cell: **44.76 ms**.

| change | ms | running ms | tok/s | evidence |
|---|---:|---:|---:|---|
| An (IQ4_XS attention), measured | -4.43 vs IQ2 | **44.76** | 22.3 | [M] same-window visit-bench |
| + ffnctrl one dispatch | **-10.60** | **34.16** | **29.3** | [M] same-window; committed projection -12.7 [M/P] |
| + 72 B KV repack | -0.5 | 33.66 | 29.7 | [M] bit-exact, -0.134 GB at 128K |
| + IQ4_XS lane map on the 0.719 GB attention block (102 -> 250 GB/s) | -4.2 | 29.5 | **33.9** | [P] from the q4_K floor; if IQ4_XS is already at 200, this is only -0.7 (30.3 tok/s) |
| if the 4-bit kernel reaches 407 (llama.cpp gfx1030) | -5.3 | **28.4** | **35.2** | [L]+[P] |

Gate: 128K p50 **<=35 ms** after the fusion (29.3 tok/s), then **<=33 ms** (30.3) after the
lane map; 9/10 must hold and logits must be identical (fusion) / cos >= 0.99999 (kernel map).
The 30+ claim is robust at the **low** end of the lane-map range: 33.66 - 0.7 = **33.0 ms =
30.3 tok/s**. Kill: `ffnctrl` does not halve (then the 108 us/dispatch is DRAM latency, not
launch tail); the q4 bench stays <=102 GB/s (then the 4x gap is the format, not the lane map).

Why not attack KV first: at 128K the KV term is 1.342 GB = 5.3 ms at 255 GB/s. A 30% KV cut saves
1.6 ms — less than the fusion, and it carries a quality gate. The 128K cell is not KV-bound;
the 500K cell is.

---

## 7. Never-tried list, and the order to run it

1. **R&R / retrieval-reread into the last 1,024 tokens** (★). One CPU retrieval, one rebuilt
   prompt, one GPU QA run. Expected 6 -> 8-9; the cheapest experiment in this doc.
2. **Tau multiplier / per-head tau** (★). CPU qdump sweep first; one constant if it passes.
   Expected +0-2; the only architecture-specific knob left.
3. **Self-consistency N=5** (★). 5x decode; tells us whether the model knows and the readout is
   the loss. Expected +1-2.
4. **60Q position-stratified fixture + binary hash + 3 seeds** (★). Makes any future claim a
   curve, not a primacy count.
5. **DRY** (★), then **LoopCD-Hidden** (★), then **DoLa layer contrast** (★). All training-free;
   each attacks a different axis (stutter / loop pass / layer).
6. **FFN-control fusion + IQ4_XS lane map + 72 B repack** for the 128K 30+ cell.
7. **Expert slab allocation** (★) if 500K residency is the next wall.

**Pre-registered falsifiers.**
- R&R at 500K < 8/10 -> retrieval is not the loss; the model cannot use the evidence even when
  adjacent, and only tau/LoopCD/weights can move it.
- Tau sweep: no `m` raises the top-1 margin without >1% post-W_O error -> the trained tau is
  already at the model's optimum; close the attention-scale class (do not tune it further).
- Self-consistency 5-sample vote < 7/10 -> the correct answer is not in the sample
  distribution; stop building selectors and go to the weights/loop.
- ffnctrl does not reach 35 ms -> the 10.6 ms is not launch tail; the term is the 1.1 MB
  kernel's DRAM latency, and only a different data layout moves it.
- IQ4_XS/q4_K bench < 200 GB/s -> the 4x gap is the 2-bit-LUT format family, not the lane map;
  the 128K 30+ cell then needs the ffnctrl + 72 B only, and lands at ~29.7.

---

## 8. The twelve lines

1. **The 4-point 128K->500K gap is NoPE dilution, not KV**: bias is zero beyond 1,024, top-1
   mass is 3.5% at 500K, 42% of top-1 keys flip under q4 sigma, and 22/24 losses are same-type
   entity confusions; the publisher's MRCR 256K-512K is 46.4%.
2. **KV precision is exonerated three ways**: 2.06-bit SRFT is +0.13 PPL / 3-of-3 passkey at
   32K; K9/V40 beats q4; the offset statistic is 0.18-0.41 bits.
3. **Top quality lever: R&R** — retrieve, put the passages in the last 1,024 tokens, answer
   again: **+16 points** external, expected **6 -> 8-9**, cost ~2x decode, no engine change.
4. **Second: tau** — the model already has `1 + 0.1 ln((pos+1)/8192)` (1.0679 @16K, 1.4112
   @500K); the NoPE paper's fitted slope is ~4x steeper; sweep `m` on the qdump, expected +0-2.
5. **Third: self-consistency N=5** — +17.9 GSM8K at 40 samples, saturates at 5-10; 5x cost; if
   it votes 8/10 the answer is in the distribution.
6. **Then DRY** (-47% SER@4, 1 d) **and LoopCD/DoLa** (+0.83/+12.9 external, 2-3 d); the 60Q
   stratified fixture comes before any of them.
7. **The 2x window is MCLK**: 95/66 = 1.44, 1000/673 = 1.49; the ladder is 315.5/200.4/141.7
   GB/s.
8. **The ADL mem_clk is not the state read**: 182-184 MHz at idle and at 99%/137 W; use the
   160 MiB flush (`>=250 GB/s` = fast) as the primary probe.
9. **One command: `scripts/window-gate.ps1`** — samples ADL, parses the flush, prints
   `ADMISSIBLE`/`NOT-ADMISSIBLE` with a JSON; test with `-Command "Start-Sleep 2"`.
10. **128K: largest term is weights (~20/45 ms), largest measured win is ffnctrl (-10.6 ms:
    44.76 -> 34.16 = 29.3 tok/s)**; add 72 B repack + IQ4_XS lane map -> **30-34 tok/s**.
11. **External: Basalt 90.1 tok/s at 131K/16 GB (KLD 0.0059, +0.26% PPL), Strata 17.8 on our
    card, SRFT 13.81 at 512K/32 GB**; no 20-30B / 500K / 10-16 GB quality+speed cell exists.
12. **Cheapest experiment: R&R on the existing 500K prompt, 10Q, one GPU run** — expected 8-9;
    no engine change, no retraining, and it directly tests the only band the architecture can
    still see.

---

## 9. Sources

**Ours, measured.** `results/raw/quality-500k/` (`qa-audit.json`, `attn_geometry.txt`,
`attn_replay_500k.txt`, `c30-500k.md`, `srv30-500k-16kfixture.md`); `results/raw/qk-cap/`
(`kv_error.txt`, tau table); `results/raw/ceiling-audit/` (`audit.txt`, census);
`results/raw/ffn-r4/fmt.log` (q4_K 102.3, q5_K 199.5, q8_0 247.9); `results/raw/ffn-r4/*.log`
(clock warm 135 / 257 / 263-269); `results/raw/ab-an.log`, `results/raw/ab-iq2.log`
(same-window visit-bench, committed in this round); `results/raw/window/adl-live-10s.txt`
(new); `results/raw/window/selftest{2,3}-verdict.json` (new); `results/raw/k97/pack.log`;
`results/raw/kv-precision/`; `results/raw/dual/lane-summary.json`; `results/raw/disp/`.

**Ours, read.** `docs/ceiling-audit.md`; `docs/quality-500k.md`; `docs/qa-500k-audit.md`;
`docs/breach-500k.md`; `docs/above-ceiling.md`; `docs/rate-limit-windows.md`;
`docs/qk-cap-audit.md`; `docs/m1-audit.md`; `docs/terms-5.md`;
`docs/what-worked-what-didnt.md`; `docs/autonomous-log.md` (tail).

**External, measured.**
- Thinking Machines, `thinkingmachines/Inkling-2-Mini` model card, 2026-11-20: MRCR v2 8-needle
  256K-512K **46.4%**, GraphWalks BFS 256K 69.7%, LongBench v2 66.9%; 26.4B/3.4B active; 1M
  context; output-cap recommendation for reasoning loops.
- Bergach, *One Million Tokens in 20 GB: Calibration-Free 2-Bit SRFT KV-Cache Compression for
  Looped MoE Inference on Apple Silicon*, arXiv:2611.29092: banded bias extent 1,024 with zero
  tail; F_off 0.18-0.41 bits; 2.06-bit KV +0.1296 PPL, 3/3 passkey 8K/16K/32K; 17.09/13.81/9.52
  tok/s at 256K/512K/1M on 32 GB M6, 19.49 GiB peak; 73.4 GB/s kernel.
- Wang et al., *Length Generalization of Causal Transformers without Position Encoding*,
  arXiv:2404.12224: NoPE 2K PPL 14.6, 4K 326.9, 8K >1000; lambda 1.2/1.5/1.8 tables; head-scale
  16K 30.4, passkey 81; the 1.2/1.5/1.8 at 2x/4x/8x rule.
- Kazemnejad et al., *The Impact of Positional Encoding on Length Generalization in
  Transformers*, NeurIPS 2023; Haviv et al., arXiv:2203.16634; *Transformers Can Achieve Length
  Generalization But Not Robustly*, arXiv:2402.09371.
- Liu et al., *Lost in the Middle*, arXiv:2307.03172 / TACL 2024: 75.8 / 53.8 / 63.2%, closed-book
  56.1%, oracle 88.3%, 20 docs, GPT-3.5-Turbo.
- Hsieh et al., *Found in the Middle*, ACL 2024 Findings 2406.16008: 6-15 pp (v1; 10 pp ACL).
- *Can't Remember Details in Long Documents? You Need Some R&R*, EMNLP 2024 Findings
  2024.findings-emnlp.742: **+16 points** average QA, GPT-4 Turbo / Claude-2.1, <=80K.
- *Context Length Alone Hurts LLM Performance Despite Perfect Retrieval*, EMNLP 2025 Findings
  2025.findings-emnlp.1264: up to +4% RULER QA2 at 32K with recitation.
- Wang et al., *Self-Consistency Improves Chain of Thought Reasoning*, arXiv:2203.11171:
  +17.9 GSM8K, +11.0 SVAMP, +12.2 AQuA, +6.4 StrategyQA, +3.9 ARC (PaLM-540B, 40 samples).
- Chuang et al., *DoLa: Decoding by Contrasting Layers*, ICLR 2024 / arXiv:2309.03883: +12.9
  Truth x Info LLaMA-7B (19.2 -> 32.1), 12-17 points across LLaMA.
- Liu et al. (Apple), *Decoding Looped Transformers Better for (Almost) Free*,
  arXiv:2610.02185: LoopCD +0.74 logit / +0.83 hidden, +5.13 code-gen, halved-R 6/6.
- *Don't Repeat Yourself*, arXiv:2608.22761: -47% SER@4, 16,566 generations, distinct-4
  0.958 -> 0.975. *When Do Repetition Loops Lock?*, arXiv:2610.24715.
- Yu et al., *Unveiling and Harnessing Hidden Attention Sinks (ACT)*, 2024: +7.30% average on
  Llama-30B.
- Basalt, `nathaninline/Inkling-2-Mini-NVFP4-Basalt` model card, 2026: RTX 5060 Ti 16 GB,
  90.1 tok/s at 131K, KLD 0.0059, PPL +0.26%, 96.6% top token, 52-54 tok/s at 103K depth,
  82.9 at 524K short chat; slabs of 15, 2 MiB page 40% loss, elastic KV 16 KiB/token.
- Strata, `strata-engine/Inkling-2-Mini-Strata` model card, 2026: RX 6700 XT **17.8 tok/s**;
  SQ-10 92.35% / 89.79%, SQ-15 96.68% / 95.97%; 12/16/24 GiB packs, 8-bit KV, CPU-RAM experts.
- llama.cpp discussion #10879: RX 6800 (gfx1030) Vulkan 7B Q4_0 407 GB/s (79.5% of 512),
  Qwen3.8-27B IQ4_XS 28.4 tok/s (14.35 GB -> 407 GB/s); HIP 358-374.
- `2kiss/flash-attention-rdna2`: RX 6800 XT paged-KV 32K GQA 4 = 505-528 GB/s = 99% of HBM.
- Frantar et al., *Marlin*, arXiv:2408.11743: 16x64 pre-shuffled tiles, A10 3.9x.
- Cao et al., *MoE-Lightning*, ASPLOS 2025 / arXiv:2411.11217: up to 10.3x vs FlexGen on a
  T4 16 GB (batch). Shen et al., *ExpertFlow*, arXiv:2510.26730: <0.1% stall, 96-99.9% latency
  cut under 20 GB caps.
- Qwen3.6-35B-A3B `--n-cpu-moe` community benchmark, 2026: 16 GB / 128K **21-35 tok/s**
  (`--n-cpu-moe 17`), 12 GB / 128K 16-27; no quality number.
- ADL `PMLOG_CLK_MEMCLK` = sensor index 2, `PMLOG_CLK_GFXCLK` = 1 (ADL enum, verified against
  the public `adl_defines.h` mirrors).
- AMD RX 6700 specs (160-bit, 16 Gbps, 320 GB/s); Navi 22 DPM 96/456/673/1000 (amd#1655,
  amd#1403); Ubuntu #2169747 (RX 6700 stuck at 96 MHz, refresh toggle); koboldcpp #978
  (6900 XT MCLK 0, FreeSync off); memtest_vulkan #18 (6700 XT Windows 247-253 GB/s read).
- `tools/inference-optimisation-skill/references/methodology.md`: interleave control/candidate/
  control, >=6 samples median, bootstrap CI, discard cold first runs.

---

## 10. What this round changes, in one paragraph

Before this round the 4-point gap had two candidate causes (KV precision, the model's long-context
ability) and no lever that did not require retraining. The record now says the gap is the NoPE
far field's **content-only attention diluted by 4x more keys**, that KV precision is exonerated,
and that the two live levers are **prompt geometry** (R&R, +16 external, expected 6 -> 8-9) and
**attention scale** (tau, one constant, expected +0-2). It also says the 2x window is the MCLK
state (95/66 = 1.44 = 1000/673), that the ADL sensor cannot certify it, and that a single
command now does. At 128K, the cell is one fusion (-10.6 ms measured) and one lane map away from
30+ tok/s. No GPU was run; the next action is the R&R gate, and it is a single GPU run on the
existing prompt.
