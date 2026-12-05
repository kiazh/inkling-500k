# Ceiling audit: the five assumptions under the 8.70 GB / 42-45% cell

Research round, 2026-12-04. **No GPU was run for this document.** Everything below is
either a raw artifact already in the repo [M], a published measurement on named hardware
[L], or arithmetic on those two [A]. Where a number the brief assumes is not in the record,
it is marked [?] and a gate is given to fill it.

Inputs read: `docs/above-ceiling.md`, `docs/terms-4.md`, `docs/terms-5.md`,
`docs/plan-50.md` (last 5 entries), `docs/ffn-r4.md` 22-28, `docs/runtimes.md`,
`docs/attn-bytes-audit.md`, `docs/ptq-2026.md`, `docs/ptq-build.md`, `docs/ptq-routes-bc.md`,
`docs/ora-allocation.md`, `docs/kv-precision.md`, `docs/kv-sota.md`, `docs/k97-container.md`,
`docs/m1-audit.md`, the census JSONs (re-run this round), and `src/llama-quant.cpp`.

Arithmetic artifact: `scripts/ceiling_audit.py` -> `results/raw/ceiling-audit/audit.txt`.
Fresh censuses this round: `results/raw/ceiling-audit/census-*.json` (baseline, F16, An).
Census reproduces the shipped file exactly: 8.474 GB store, 2.6004 bpw, **2.81073 GB/token**.

Tag legend: **[M]** measured here, **[L]** external measured with hardware named,
**[A]** arithmetic on measured terms, **[?]** not in the record.

---

## 0. The six corrections, before the five items

| # | what the brief says | what the record says | delta | tag |
|---:|---|---|---|---|
| 1 | token = 8.70 GB = dense 2.812 + experts 0.86 + KV 5.12 + control 0.34 | **8.708 = 2.811 weights** (attention 1.244 + control 0.341 + dense 0.059 + experts 0.920 + head 0.246) **+ 5.121 global KV + 0.776 score plane**. The brief's four terms sum to **9.13 GB**: control is already inside the 2.811 and the score plane (0.776 GB) is missing. The 0.86-vs-0.920 expert gap is the known 12-core-layer visit weighting, not an error. | +0.42 GB in the breakdown, 0 in the total | [M]/[A] |
| 2 | the ceiling is `315 / 8.70 = 36.2 tok/s` | 315 GB/s is not reachable by a 2-bit LUT decode: that format's ISA cap is **176-187 GB/s** and its measured bank rate is **139.3-195.6 GB/s** [M, `fmt.log`]. At the *best measured* rate per term (weights 195.6, KV 267, score plane 237) the m=1 ceiling is **36.9 ms = 27.1 tok/s**; in the `fmt.log` session it is 42.6 ms = 23.5. The 63.6 ms cell is **58%** of the 27.1 ceiling, the 57 ms cell **65%**, the 52.2 ms window **71%**. | ceiling 36.2 -> **27.1 tok/s**; efficiency 42-45% -> **58-71%** | [M]/[A] |
| 3 | "attention 7.26 bpw ... 6-8% of the token" | the **term** is 1.244/8.708 = **14.3%**; the **saving** at 4.43 bpw is 0.525 GB = **6.0%**, and 0.695 GB = 8.0% with the F16 control step. The brief quoted the saving as the term. | term x2.4, saving unchanged | [M] |
| 4 | 2,912 dispatches at "16 us each" | measured marginal dispatch **1.23 us**, barrier **3.7 us** [M]. The 16 us is a **block of 3 dispatches + 3 barriers** (~5 us each) in the repeat-router ablation [M, `autonomous-log:2246`]. Total non-kernel cost is **9.8 ms of 82 ms** (12%), not 46.6 + 6.2. | 56.6 ms -> **9.8 ms** | [M] |
| 5 | KV read 5.12 GB, only sharing can cut it | the bit-exact **72 B cell** cuts 0.512 GB; **K9/V40 97.26 B/key/head** cuts to **3.113 GB** and measures *better* than its 144 B q4_0 control (5.50 vs 8.12 mean) [M, dump]. | 5.12 -> 4.61 -> **3.11 GB** | [M] |
| 6 | (unstated) "2-bit is the fast format" | true, and stronger than assumed: at m=1 a wider format cannot win at any price below peak. To match IQ2's 5.86 ns/row, q4_K needs **295 GB/s (92% of peak)**, q5_K **360 (113%)**, q8_0 **590 (184%)** [M/A, `fmt.log`]. Equal-bitrate widening is closed by arithmetic. The attention swap is exempt because 7.26 -> 4.25 is a **1.73x byte cut**, and its gain is an unresolved **-7.5 to +1.5 ms** (§2.3). | premise confirmed; the swap's 6 ms is unproven | [M]/[A] |

The rest of this document is the evidence for each row, then the gates.

---

## 1. Item 1 - the 7.26 bpw attention weights (1.244 GB/token)

### 1.1 The assumption

"Attention weights are 1.244 GB/token at 7.26 bpw; that is 6-8% of the token; it is what it
is." It has never been questioned in the plan.

### 1.2 Why it is 7.26, and why that is not a decision anyone made for this engine

The census is exact [M, `census-Inkling-2-Mini-UD-IQ2_XXS.json`]:

| class | bpw | GB/token | share |
|---|---:|---:|---:|
| attention (`attn_*`, 212 tensors) | **7.263** | 1.2439 | 44.3% of weights |
| loop control (144, F32) | 32.000 | 0.3411 | 12.1% |
| dense FFN (96, F32) | 32.000 | 0.0593 | 2.1% |
| experts (48, six types) | 2.372 | 0.9203 | 32.7% |
| head (`output.weight`) | 4.250 | 0.2461 | 8.8% |

Attention is not one format. It is **365.5 MiB of Q8_0 + 95.3 MiB Q6_K + 48.5 MiB Q5_K +
35.6 MiB Q4_K + 7.8 MiB IQ3_XXS + 8 MiB F32/BF16 vectors** [M, `ptq-2026` §0]. Two
mechanisms produced that:

1. **The parent file is banded.** `thinkingmachines/Inkling-2-Mini` keeps attention at
   BF16/F32 and experts at NVFP4 (layers 0-19) / MXFP8 (20-23) [L, parent
   `hf_quant_config.json`, reproduced in `ora-allocation` §2.3]. The last four layers get
   Q4_K/Q5_K on the attention side while layers 0-19 get Q8_0 — both shipped files show it.
2. **The UD recipe is sensitivity-ranked, not bytes/token-ranked.** Unsloth's dynamic
   GGUF allocates 5-8 bits to attention and 2-3 to expert FFNs because "attention layers
   are extraordinarily sensitive to bit reduction" [L, Unsloth recipe as quoted in
   `ptq-2026` §1.1]. That is a *file-size* objective. Under a bytes-per-token objective it
   is backwards on this model, because the loop band is read three times: **60 attention
   tensors read once average 6.34 bpw; the 60 loop-band tensors read three times average
   8.05 bpw** [M, `ptq-routes-bc` §1.1]. The heaviest bits sit on the bytes read most.

So 7.26 is the cheapest attention Unsloth's metric allowed at that file size, not an
allocation chosen for a 10 GB card with a 5.1 GB KV stream. No document in the repo has
ever defended it.

### 1.3 What the reference stacks do for attention vs FFN

| stack | attention | FFN / experts | ratio attn:experts |
|---|---|---|---|
| **llama.cpp, ftype IQ2_XXS** (our own base type) | q 2.06, k 2.06, **v 4.5 (Q4_K)**, o 2.06, gate 2.06 -> **~2.3 bpw** | IQ2_XXS 2.06; `output.weight` Q5_K 5.5; `token_embd` Q2_K | **1.1x** |
| **llama.cpp, Q4_K_M** | q/k/o/gate Q4_K 4.5, v Q4_K with Q6_K on `use_more_bits` layers -> **~4.6 bpw** | FFN Q4_K with Q6_K on 1/8 + every 3rd layer; output Q6_K | 1.0x |
| **vLLM AWQ/GPTQ** | uniform **4-bit**, group 128, every linear | uniform 4-bit, group 128 | 1.0x |
| **NVIDIA Qwen3.8-Flash-Next NVFP4** | **BF16 (16)** | experts NVFP4 4.5 | **3.6x** |
| **our file** | **7.26** | experts 2.37 | **3.1x** |

Two readings, both true:

- Against **llama.cpp's own IQ2_XXS recipe for this exact model shape** (128 experts,
  GQA 3), our attention is **3.2x heavier** (7.26 vs ~2.3). The rule that produces it is
  explicit in `src/llama-quant.cpp`: for ftype IQ2_XXS, `category_is_attn_v` (v, qkv, kv_b)
  is bumped to Q4_K when `n_gqa >= 4 || n_expert >= 4`; with `n_expert == 8` k goes to
  Q4_K and output to Q5_K; everything else in attention stays at the base 2.06 bits.
  **llama.cpp spends its attention bump on v only; we spent it on all five projections.**
- Against **NVIDIA's shipped 4-bit recipe**, our 3.1x ratio is *lower* than their 3.6x. So
  "7.26 is disproportionate" is not a general truth — it is a statement about this file and
  this byte budget.

The deciding evidence is therefore not the ratio but the measured quality cost on our own
model, which exists.

### 1.4 The measured quality cost of the cut [M, `ptq-build` §4.1]

All arms are one 4,096-token chunk, identical tokens, `llama-perplexity`, paired against
baseline 9.1612. Attention effective bpw includes the 27.4 MB of norms/clips/convs/rel/sink
vectors that no quantizer touches (they stay at 9.06).

| attention arm | eff bpw | GB/token (all weights) | d bytes | 4K PPL | d PPL | gate |
|---|---:|---:|---:|---:|---:|---|
| baseline Q8_0/Q6_K/Q5_K/Q4_K mix | 7.26 | 2.811 | - | 9.1612 | - | - |
| **An: IQ4_XS** | **4.43** | **2.116** | **-0.695** | 9.2392 | **+0.85%** | pass |
| **Bn: IQ3_S** | **3.65** | **1.989** | **-0.822** | 9.3245 | **+1.78%** | pass |
| Cn: IQ3_XXS recipe | 3.21 | 1.919 | -0.892 | 9.4884 | +3.57% | **fail (+3%)** |
| B: IQ3_S + IQ3_XXS head | 3.65 | 1.921 | -0.890 | 9.4716 | +3.39% | **fail (+3%)** |
| head alone IQ3_XXS | 7.26 | 2.572 | -0.239 | 9.3109 | +1.64% | pass |
| F16 control (no attention change) | 7.26 | 2.641 | -0.170 | 9.1656 | **+0.05%** | pass |

Read the table carefully, because two of its rows are traps:

- **An's 0.695 GB is two changes**: attention 7.26->4.43 is **0.525 GB** (6.0% of the
  token) and the F32->F16 control is **0.170 GB** (2.0%). The attention question alone is
  worth 0.525 GB, not 0.695.
- **Bn removes another 0.127 GB** (0.592 vs 0.719 of attention) and, at the same 4-bit rate,
  is ~1.2 ms faster than An, for another +0.93% PPL. The byte target is the only reason to
  take it; the head is the **worst trade on the board** (+1.64% PPL for 0.239 GB) and needs
  a new kernel. Drop it.

### 1.5 Corrected number, change, gate

- **Corrected**: the attention term is **14.3% of the token, not 6-8%**; the saving is
  **0.525 GB (6.0%)** at 4.43 bpw, inside the project's own +2% PPL gate at +0.85%.
- **Change**: re-quantize the 120 attention matmuls to IQ4_XS from the Q8_0 source with the
  existing imatrix (the file `models/inkling-ptqAn.gguf` already exists, 8.19 GB), and wire
  IQ4_XS into `load_quant_mat` / `MatGpu::new` / `dense_mat` plus a prefill GEMM (~1 day,
  `ptq-routes-bc` §3.2). Land the F16 control first: it is 5 small edits and +0.05% PPL.
  **Run §2.5's A/B before betting the day of wiring on it** — the PPL is proven, the time is
  not.
- **Gate**: 16K QA >= 9/10 at the fixed seed (PPL already passed). Kill at 7/10 — the WHT
  lesson is that error metrics can pass and QA can still lose 3 points.
- **Command**:

```powershell
# PPL is already measured (+0.85%). The open gate is QA, on the existing file:
cd C:\Users\kiash\inkling-500k\rust-engine
.\target-serve\release\serve-500k.exe ..\models\inkling-ptqAn.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag q16d1 --ctx 16384 --no-wht `
  --questions ..\fixtures\qa-gt16k-serve.tsv --decode 320 --think-budget 32 `
  --effort high --temp 0.6 --top-p 1.0 --out ..\results\raw\ceiling-audit\qa-An.txt
```

---

## 2. Item 2 - format vs decode cost: the row arithmetic, and the one exception

### 2.1 What is measured

A per-format A/B landed this session, on the same binary and box as the load ladder, and it
supersedes every cross-card estimate in the earlier draft of this audit [M,
`results/raw/ffn-r4/fmt.log`, 128 MB buffer, 300 dispatches each, per-dispatch median,
3072 values/row]:

| format | bpw | B/row | GB/s | ns/row | vs IQ2 per row |
|---|---:|---:|---:|---:|---:|
| q8_0 | 9.00 | 3456 | 247.9 | 13.94 | 2.38x |
| q6_K | 6.56 | 2520 | 229.4 | 10.99 | 1.88x |
| q5_K | 5.50 | 2112 | 199.5 | 10.59 | 1.81x |
| **q4_K** | **4.50** | **1728** | **102.3** | **16.89** | **2.88x** |
| **IQ2_XXS** | **2.125** | **816** | **139.3** | **5.86** | **1.00x** |

The same session's shipped-kernel control reads 201.2 GB/s cold / 145.9 hot on an 11.28 MB
bank; the earlier ladder session read 195.6 cold on 180 MB and 316.9 on the no-decode
ladder. The 2x session spread is present again, so every number below is a same-session
ratio, not an absolute.

### 2.2 The row arithmetic: no wider format can win at m=1

`time/row = bytes/row / rate`. At m=1 you must read one row of every output row, so the
only question is whether a format can spend its extra bytes fast enough. IQ2 does
**5.86 ns/row**. For a format with `B` bytes/row to match that, it needs `B / 5.86 ns`:

| format | B/row | rate needed to match IQ2 | as % of the 320 GB/s peak |
|---|---:|---:|---:|
| q4_K | 1728 | **295 GB/s** | 92% |
| q5_K | 2112 | 360 GB/s | **113%** |
| q6_K | 2520 | 430 GB/s | **134%** |
| q8_0 | 3456 | 590 GB/s | **184%** |

**This is the decisive result of the audit.** Every wider format needs at least **92% of the
card's peak** merely to tie, and all but q4_K need **more than the peak**; the measured q4_K
kernel is at 102.3 GB/s (32% of peak) and is 2.88x slower per row. Even a perfect q4_K kernel
(at q8_0's 247.9) would be 6.97 ns/row — still 19% slower than IQ2. So:

- **At equal bitrate, no format beats IQ2_XXS at m=1 on this card.** The format track for
  the experts is closed by arithmetic, not by a kernel accident.
- The "4-bit is 1.4x faster per byte" premise from the gfx1030 cross-card number
  (407/512 = 79.5%) is **false on this row arithmetic**. Per-byte rates are not comparable
  across bitrates; the row is the unit. The earlier draft's whole-dense Q4_K projection
  (11.6 ms, -4.0 ms) was built on that error and is withdrawn.
- q4_K's kernel is also anomalous (102 GB/s at 4.5 bpw vs q5_K's 199.5 at 5.5 bpw — more
  bytes, twice the rate). That is a kernel-quality difference, but the table above says even
  fixing it cannot make q4_K win per row.

### 2.3 The attention exception: 7.26 -> 4.25 is a bitrate cut, not a format upgrade

The shipped attention is at **7.26 bpw**, **1.7x the bitrate** of a 4-bit attention and
**1.73x its bytes per row**. So the comparison is not "q4_K vs IQ2 at equal bits" — it is
`1.244 GB at r_current` vs `0.719 GB at r_new`. Break-even:

```
r_new  >  (0.719 / 1.244) x r_current  =  0.578 x r_current
```

The record contains two very different `r_current`:

| estimate of the current attention rate | value | break-even r_new | outcome at r_new=102.3 |
|---|---:|---:|---|
| bench mix (65% Q8_0 247.9, 17% Q6_K 229.4, 9% Q5_K 199.5, 6% Q4_K 102.3) | ~224 GB/s | 130 GB/s | **+1.5 ms (loses)** |
| in-engine m=1 phase slope at 128K (q 3.48 + k 2.12 + v 1.02 + gate 4.41 + o 3.02 + rel/sink 0.45 = 14.5 ms for 1.244 GB) | **86 GB/s** | 50 GB/s | **-7.5 ms (wins)** |

IQ4_XS's own kernel rate is **not measured**; the closest measured 4-bit arm is q4_K at
102.3, and that kernel is 2x worse per byte than q5_K's, so 102 is a **floor**, not a
ceiling. The honest range for An's attention term is therefore **-7.5 to +1.5 ms, centred on
-3 to -6**. It cannot lose more than ~1.5 ms and it can win 7.5. The 6 ms in the plan is the
middle of the range, not a measurement.

The mechanism that makes the range this wide is worth naming: the current attention is a
*mix* (Q8_0/Q6_K/Q5_K/Q4_K) read 2.117 times per byte, and the engine's kernels for it are
dispatch-shaped at m=1 (48 dispatches of ~4.85 MB per visit). A single-format 4-bit
attention both removes 42% of the bytes and removes the mix, so it *caps* the term at a
single kernel's rate. That is a variance reduction even when it is not a speedup.

### 2.4 What that does to the token at 500K

Weights at the two bracketing rates, KV 5.121 GB at 267, score plane 0.776 GB at 237:

| cell | conservative (attn 86, IQ4_XS 102) | bench-mix (attn 224, IQ4_XS 200) |
|---|---:|---:|
| baseline weights (2.811 GB) | **24.5 ms** | **15.5 ms** |
| An weights (2.116 GB) | 16.3 | 12.9 |
| F16 control weights (2.641 GB) | 23.8 | 14.8 |
| all-Q4_K weights (2.993 GB) | 26.8 | 26.8 |
| baseline token (+19.2 KV +3.3 score) | **46.9 ms / 21.3 tok/s** | **38.0 / 26.3** |
| An token | 38.8 / 25.8 | 35.4 / 28.3 |
| An + K9/V40 token | **31.3 / 32.0** | **27.8 / 35.9** |

Read the two columns as the same engine in a bad and a good rate state. The attention swap
**collapses part of the spread**: the token goes 46.9/38.0 -> 38.8/35.4. It is not the six
milliseconds, but the removal of the 7-format mix and of the 8-point tok/s swing. The KV cut
is then the largest single lever left: 38.8 -> 31.3 ms in the bad state, 35.4 -> 27.8 in the
good one.

### 2.5 Change and gate

- **Change**: (a) F16 control (0.170 GB, +0.05% PPL, 5 edits) — small and certain; (b) **A/B
  the attention block in both formats before committing to An**; (c) do **not** widen the
  experts or the whole model to 4-bit — §2.2 closes that by arithmetic; (d) do not take the
  head cut (+1.64% PPL for 0.239 GB).
- **Gate for An** (the one number the record lacks): same-window A/B of the attention block,
  current mix vs IQ4_XS, on a real 500K visit. Pass: IQ4_XS block <= current block - 2 ms.
  Kill: IQ4_XS block > current + 1 ms (then the in-engine rate is already high and the swap
  is a bytes-only change for the KV-class work, not a time win).
- **Command** (one visit, best of 5, both files, alternating):

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
foreach ($m in @("Inkling-2-Mini-UD-IQ2_XXS","inkling-ptqAn")) {
  .\target-serve\release\serve-500k.exe "..\models\$m.gguf" `
    --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
    --bench-attn2-early --skip-fast-check 2>&1 |
    Tee-Object "..\results\raw\ceiling-audit\attn-ab-$m.log"
}
# pass: An's "one visit" is >= 2 ms below the baseline's on the same window.
```

The q4_K arm in `fmt.log` should still be re-run with the q8_0 kernel's lane map, because a
102.3 GB/s q4_K at 4.5 bpw is 32% of peak while q5_K reaches 62% — that gap is a kernel, and
if it closes, IQ4_XS's floor rises from 102 toward 200 and An's expected gain moves from the
bottom to the top of the range.

---

## 3. Item 3 - the 5.12 GB KV read

### 3.1 The ladder, measured

The KV cell is **80 B per key per head per tensor** (four blocks of `f16 scale + 16 B
nibbles`; 8 B of the scale word are never read). Per token: 8 global visits x 8 kv x
500,114 keys x 80 B x 2 tensors = **5.121 GB**, plus 0.052 GB of SWA = 5.174 GB. 5.121/8.708
= 58.8% of the token's bytes, read at 255-267 GB/s (80-83% of peak) [M].

| option | bytes/key/head (K+V) | GB/token | saved | measured quality | evidence |
|---|---:|---:|---:|---|---|
| engine 80 B cell (today) | 160 | 5.121 | - | control | [M] |
| **72 B repack** (drop the 8 dead B) | 144 | **4.609** | **-0.512** | **bit-exact** (`max_abs = 0`) | [M] design, `attn-bytes-audit` §5.2 |
| **K9/V40 container** | **97.26** | **3.113** (vs today's 160 B engine cell; 3.46 vs the 144 B control it was measured against) | **-2.01** | **5.501 mean / 20.36 p99 / 27.34 worst** vs the **q4_0 (144 B) control's** 8.118 / 20.02 / 40.49. The engine's 160 B cell has not been compared. | [M] 500K dump, `k97-container` |
| K q4_0/V q4_0 (144 B/head) | 144 | 4.609 | -0.512 | the K9 dump's control | [M] |
| K8/V4 asymmetric on shared slots | q8 K + q4 V | **+21.7%** (2,745.75 vs 2,256.75 MiB at 500K) | **-0.489 (cost)** | **+6.20% PPL**, vs +6.26% for q4/q4: recovers **1.0%** of a 6.26% loss | [M] `kv-precision` |
| KIVI-2 (external, 2-bit K ch + V tok) | 2-bit class | ~2.05 | -3.07 | GSM8K **-0.76 / -1.90 / -2.35** on Llama-2-7B/13B/Mistral; LongBench 44.27 vs 44.52 **at 4K** | [L] arXiv:2402.02750 |
| KVQuant 3-bit (external) | 3-bit | ~3.0 | -2.1 | **+0.07 PPL** at 4K; 128K sizes are estimates, not measured | [L] |
| PyramidKV per-layer 12% (external) | 12% of keys | 0.61 | -4.5 | matches full on LongBench; **32K result**; NIAH 100% with 128 entries on Llama-3-70B | [L] arXiv:2406.02069 |

### 3.2 What the evidence actually supports

- **K9/V40 is the best-evidenced cut, and it is ours.** 97.26 B/key/head against the 144 B
  q4_0 control, and it is **better on mean (5.50 vs 8.12), p90 (12.46 vs 13.19) and worst
  (27.34 vs 40.49)**. It is 0.34 points *worse* on p99 (20.36 vs 20.02) and passes the
  pre-registered 20.4 gate by 0.04 — that is "at the gate", not "past it". The engine side
  is a design + diff only; it has never been built. That is the gap. One honesty note: the
  control is q4_0 at 144 B/head, while the engine's cell is 160 B/head (it carries 8 dead
  bytes per key), so the 3.113 GB figure is the byte cut against the engine and the quality
  comparison is against the slightly lighter control. Both comparisons favour K9, but they
  are not the same control.
- **The 72 B repack is the only zero-quality-risk KV change in the project.** 0.512 GB,
  bit-exact, -2.2 ms at 237 GB/s. It touches the append/build path and five readers, which
  is why it keeps losing to cheaper-looking work; it should not.
- **KIVI-style K4V2 is not supported by the record at 100K+ on 20-30B.** KIVI's LongBench
  evidence is a 4,096-token maximum on 7-13B models; its 2-bit loses 0.76-2.35 GSM8K even
  with the fp16 residual window, and the paper itself says Falcon (MQA) needs 4-bit. The
  exact 4-bit-K/2-bit-V mix the brief asks about is not measured in any source found — it
  sits between KIVI-2 (~2.05 GB) and our q4/q4 (5.17 GB), so ~3.1 GB by interpolation [A].
  Our own asymmetric test is the closer analogue and it is decisive: **raising K from 4.5 to
  8.5 bpw recovers 1.0% of a 6.26% loss** — the loss is the cross-pass *content* mismatch,
  not precision. Cheap K/V asymmetry is not the lever we hoped.
- **Per-layer allocation is the one unexplored lever with a large addressable share.**
  75% of the KV bytes (6 of 8 global visits) are layers 11 and 17, read three times each;
  the 40 SWA layers are 1.0% of the KV bytes. A per-layer budget is therefore not
  "PyramidKV on 40 layers", it is "two layers". The counter-evidence is that those are
  exactly the loop layers whose error compounds 3x, and `kv-precision` shows their error is
  not precision-limited. It is a CPU dump experiment, not a kernel: re-encode layers 11/17
  at K 3-bit / V 3-bit in the existing qdump and measure the output error against the
  6.15% gate.
- **Smaller head_dim grouping is the wrong direction.** The cell already groups 32 values
  with one f16 scale; group 16 would add 8 B/key for finer scales (no measured gain), group
  64 would save 12 B/key (-0.78 GB) at coarser scales (unmeasured). K9's win comes from
  per-channel variable-rate levels, not from a smaller group.

### 3.3 Corrected number, change, gate

- **Corrected**: the 5.121 GB is not irreducible. **4.609 GB** is free (72 B, bit-exact);
  **3.113 GB** is measured better than its q4_0 control on the same dump (K9/V40).
- **Change**: land the 72 B repack first (one commit, gate `max_abs = 0`), then build the
  K9/V40 read path behind a flag. Do not spend on K8/V4.
- **Gate**: 72 B -> `dattn max_abs == 0` on a real 500K visit; K9/V40 -> post-W_O mean
  <= 1.5%, 16K QA >= 9/10, 500K QA >= 6/10, bytes <= 97.3 B/key.
- **Command**:

```powershell
# 72 B gate (bit-exact, one visit):
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --bench-attn2-early --skip-fast-check 2>&1 | Tee-Object ..\results\raw\ceiling-audit\kv72.log
# pass: "fused vs score-plane dattn: max_abs = 0.000e0", bytes/key 72
```

---

## 4. Item 4 - 2,912 dispatches and 1,675 barriers

### 4.1 Where "16 us" came from, and why it is 13x too high

The census is exact [M, `m1-audit`, `--count-commands` at 128K, card idle]: **2,912
dispatches, 1,675 barriers, 89 copies, 45 skipped-empty**; 865 are matmuls (761 GEMV + 104
row-tiled m=1 GEMM), 2,047 are elementwise/attention/control.

The 16 us number is from the repeat-router ablation: `p50 81.3 -> 84.3 ms` for one extra
block per layer, i.e. **16 us per block of 3 dispatches + 3 barriers ~ 5 us each** [M,
`autonomous-log:2246`]. The measured *marginal* costs are **1.23 us per dispatch** and
**3.7 us per barrier** [M, `spec-kernel` report §0, `plan-50` 10:00]. The per-segment
65-71 us floor in the `TRACE_OP` CSV is `queue_submit` + `queue_wait_idle` per segment, and
the trace over-sums the pass by 2.10x [M, `terms-5` §0]. So:

```
2,912 x 1.23 us  = 3.58 ms   (recording)
1,675 x 3.70 us  = 6.20 ms   (barriers)
                   ------
                    9.78 ms of an 82 ms token at 128K = 11.9%
```

Not 46.6 + 6.2 = 52.8 ms (64%). The brief's number would mean two thirds of the token is
launch overhead, which the decode-free control rules out: removing all arithmetic moves the
GEMV rate by 0.8% (140.2 vs 141.1) [M, `above-ceiling` §0.3].

### 4.2 External per-token counts

| stack | launches / token | note | source |
|---|---:|---|---|
| llama.cpp, 27B-class, CUDA | **~1,750** | recorded into one CUDA graph; turning graphs off cost **0.9%** because a token is ~15 ms of GPU work | [L] blog measurement, 2026 |
| llama.cpp, Llama-2-7B Q4_K_M, H100 | ~? | graphs: **143.35 -> 163.83 tok/s (+14%)**; graph execution itself ~40% faster | [L] llama.cpp issue #6763 (NVIDIA) |
| vLLM, 32-layer model | **~10 kernels/layer -> ~320-500** | "a step is a bit over 300 kernels" | [L] vLLM profiling write-up |
| vLLM, 60-layer | "several hundred" | 50-500 us/token of launch overhead, 10-20% at small batch | [L] |
| vLLM measured regime map | hundreds | graph latency reduction **2.9%-55.3%** on the same model, driven by batch and context | [L] |
| **our engine, 26B MoE, 48 layer-visits** | **2,912** | 61 per layer-visit; 121 per physical layer | [M] |

So 2,912 is:

- **1.7x llama.cpp's ~1,750** for a 27B dense model, on a model that executes **48
  layer-visits** (2x a 24-layer model) and 18 matmuls per visit against ~6 in a llama.cpp
  layer;
- **~6x vLLM's ~500** per token, or 61 vs ~10 per layer-visit;
- **not 10x the norm.** It is the high end of normal for an unfused engine with a loop.

The excess is itemised: 865 matmuls (18 per visit vs ~4 in llama.cpp), 384 control
dispatches (4 matrices x 4 j-values x 24 layers), 192 `ffnctrl`, 240 `ffnmix`, 536 `pre`.

### 4.3 What the fixes are actually worth

- **Graph capture is already effectively done**: the pass records into one command buffer
  with explicit barriers. There is no per-kernel CPU submit to remove at the pass level.
  The remaining host cost is the per-segment trace mode, not the shipping path.
- **The real cost is small kernels, not launch count.** `ffnctrl` is **20.7 ms for 192
  dispatches of ~1.1 MB = 10.6 GB/s** — 108 us per 1.1 MB dispatch, against 3.4 us of
  bytes [M, `terms-5` §3.3]. That is a 1 MB kernel that cannot fill 36 CUs, i.e. a fusion
  problem. One dispatch for the four matrices + F16 -> **8 ms** (-12.7).
- **Barriers are 6.2 ms** and are the price of the dependency chain. Only a persistent
  indirect grid removes them (-6 ms projected, `terms-5` §4.2).
- **The "1,200 dispatch" target is not reachable by GEMV merging.** A perfect 4x merge of
  all 865 matmuls is 2,263; reaching 1,200 requires fusing 1,063 of the 2,047 elementwise
  dispatches [M/A, `m1-audit`]. Gate on time, not on count.

### 4.4 Change and gate

- **Change**: (a) `f32_gemm4_ctl.comp` — one dispatch for `down_cur/down_msg/gain/forget`,
  F16 tensors (-12.7 ms, 20.7 -> 8); (b) `spec_persist.comp` + `vkCmdDispatchIndirect` for
  pick/gu/situ/dn/wsum/ctl (-6 ms, 192+96+96 launches absorbed). Do not chase 1,200.
- **Gate**: p50 <= 70 ms at 128K with bit-identical logits on the same seed; dispatch count
  is reported, not gated. Kill: any logit diff.
- **Command**:

```powershell
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c7 --ctx 131072 `
  --decode 8 --temp 0 --count-commands --logits-hash
# pass: p50 <= 70 ms, logits-hash identical to the legacy arm, dispatch <= 2,400 (not 1,200)
```

---

## 5. Item 5 - what "42-45% of the byte ceiling" really is

### 5.1 The denominator is unreachable by the format

`42-45%` is `8.708 GB / 63.6 ms = 136.9 GB/s` against 320. But **315 GB/s is the no-decode
ladder**, and the weight stream is a 2-bit LUT decode whose best measured bank rate is
**195.6 GB/s** (139.3 in the `fmt.log` session) with an [A] ISA cap of 176-187. At the best
measured rate per term — weights 195.6, KV 267, score plane 237 — the m=1 ceiling is
**36.9 ms = 27.1 tok/s**; in the conservative same-session state it is **42.6 ms = 23.5**.
Per-term:

| window | ms | GB/s | % of 320 | % of the 36.9 ms ceiling |
|---|---:|---:|---:|---:|
| good window | 52.2 | 166.8 | 52.1% | **71%** |
| plan cell | 57.0 | 152.8 | 47.7% | **65%** |
| above-ceiling decomposition | 63.6 | 136.9 | 42.8% | **58%** |
| bad window | 78.0 | 111.6 | 34.9% | 47% |

So the honest efficiency is **58-71% in normal windows** (67-82% against the conservative
42.6 ms ceiling). The 42-45% cell is the `above-ceiling` decomposition; the same binary
ranges from **35%** (bad window, 78 ms) to **52%** (good window, 52.2 ms) against 320. The 2x
window spread is the instrument problem, not an efficiency problem.

### 5.2 What the 60-70% engines actually measure

| engine / cell | number | what it is a fraction of | source |
|---|---|---|---|
| RX 6800 (gfx1030) Vulkan, 7B Q4_0 | **407 GB/s = 79.5%** | of 512 GB/s peak, dense 4-bit, every weight byte read | [L] llama.cpp #10879 |
| same, Qwen3.8-27B IQ4_XS | 407 GB/s = 79.5% | same | [L] |
| same, HIP | 358-374 = 70-73% | same | [L] |
| RX 6800 XT HIP, paged-KV decode 32K GQA 4 | **505-528 GB/s = 99%** | of HBM, attention kernel with the tile in registers | [L] flash-attention-rdna2 |
| B390 iGPU, 35B-A3B EXL3, c1 decode | **53 tok/s** | **78%** of the 68 tok/s no-spec byte ceiling; **55%** of the 97 tok/s pruned-draft ceiling it actually ran. GEMV at **76 of 115 GB/s = 66%** of copy | [L] skill `ceilings.md` |
| "a later point on the same climb, 69%" | 69% | **no measured cell in the record** | [?] |

Two corrections to the premise: the B390 cell is **78% of its plain byte ceiling but 55% of
the speculative ceiling it ran**, so "60-70%" depends entirely on which byte count is in the
denominator — the same mistake this audit is correcting in our own number. The only
unsourced figure is the "69%": there is no measured cell behind it [?]. The kernel-level
cells are 66-79.5%, and all of them are running **4-6 bit formats**.

### 5.3 The structural difference, and the four candidates that are ruled out

The structural difference is **how many bytes a row costs, then how many instructions a byte
costs, then how those bytes are addressed**. Measured:

- **Format**: IQ2_XXS costs **0.94 wave-instructions per byte** (30 lane-ops/byte) -> 176-187
  GB/s cap (55-59% of peak). A 4-bit K-quant decodes 8-32 values per 32-bit word with a few
  unpack/scale ops, i.e. roughly 2-10 lane-ops/byte, 3-15x cheaper -> DRAM-bound per byte, and
  it reaches 79.5% of peak on gfx1030 [L]. **But per row it still loses** (§2.2): 4-bit has
  2.1x the bytes and cannot spend them fast enough. The B390's +50% from "1,024 -> 4,096
  chunk + INT8 GEMMs" is a *format-with-more-bytes-but-far-fewer-ops* win in a compute-bound
  prefill, which is the regime where the row arithmetic does not apply [L].
- **Lane width**, once the decode is cheap: same 180.49 MB, same 4 B loads: **298.8 GB/s at a
  4 B lane stride vs 141.5 at 68 B** [M, `ladder.log`]; 2.1x sector amplification, and
  Marlin's 16 B/thread tiles measure 3.9x on an A10 [L]. B390's 64-row M-block (halves weight
  decode per row) is +7% bit-exact [L]. On IQ2_XXS this lever is **masked** by the 0.94
  instr/byte floor (the `tr8` arm below); on a format with 10-30x fewer instructions per byte
  it becomes the binding term again.
- **Ruled out, each with a measured control**:
  - queue submission: 1,000 dispatches in **one** submit, per-dispatch p10/p90 =
    141.6/141.3 GB/s, flat across 64/180/512/2048 MB -> clock, not dispatch [M,
    `rate-limit-windows`];
  - arithmetic/flags: decode-free **140.2** vs full **141.1** GB/s (0.99x), occupancy
    T64/128/256/512 = 129.2/139.0/135.1/121.9 [M, `ffn-r4` §22];
  - memory type: the expert bank is host-visible because it does not fit; moving it is a
    capacity decision, and the measured PCIe gather is 6 GB/s [M, `terms-5` §2.2];
  - warp scheduling: wave32 fixed; subgroup-64 untested, and it is an LDS question, not a
    DRAM one (`iq2xxs_gemv_dyn_fast_sg.comp` exists, unmeasured) [M].
- **The one layout arm that was supposed to prove the lane theory failed on the real bank**:
  `tr8` (thread-major 8-lane repack) measured **176.2 GB/s useful, 207.3 requested**,
  bit-exact, *below* the shipped kernel's 185.0-195.5 in the same session [M, `ffn-r4`
  §28]. That is the decisive experiment for this item: **once the decode floor is 176-187,
  no address permutation reaches 60% of peak.** The 42% is the format, not the schedule.
  (The 195.6 measured cold is 105% of the 187 cap, so the op-count model is ~5%
  pessimistic; the cap is an [A] estimate, not a hard edge.)

### 5.4 Change and gate

- **Change**: none in the scheduler. Two byte levers move the m=1 cell, and only one of them
  is unconditional:

  | recipe | GB/token | weight term (ms) | token at 500K (ms) | tok/s |
  |---|---:|---:|---:|---:|
  | baseline | 8.708 | 15.5-24.5 | 38.0-46.9 | 21.3-26.3 |
  | + An (attention 4-bit) | 8.013 | 12.9-16.3 | 35.4-38.8 | 25.8-28.3 |
  | + K9/V40 (attention unchanged) | 6.700 | 15.5-24.5 | 30.5-39.4 | 25.4-32.8 |
  | + both | 6.005 | 12.9-16.3 | **27.8-31.3** | **32.0-35.9** |

  The ranges are the two rate states of §2.3-2.4 (current attention 86-224 GB/s, IQ4_XS
  102-200 GB/s). Read them as: **the KV cut is the robust lever** (it wins in both states),
  and the **attention swap is a bet on one kernel rate** (it wins 7.5 ms if the current
  attention is at 86, loses 1.5 ms if the current is at 224 and IQ4_XS is at 102, and wins
  2 ms if both are at their best). Both together land at **31-36 tok/s at m=1**, not the ~50 the pure byte count implies.
- **Gate**: §2.5's attention-block A/B (decides whether An is a win or a wash) and the 72 B
  bit-exact KV gate (unconditional). The 50 tok/s cell is not this cell: at m=1 with both
  cuts the bytes are 6.005 GB and the measured kernels need ~28-32 ms; 50 at 500K remains
  the verify-pass cell (`A/(B/R + t_d)`), not an m=1 byte result.
- **Command**: `scripts/ceiling_audit.py` (CPU, seconds) prints the two ceilings and the
  per-recipe table; run it after every rate measurement and quote the window.

---

## 6. Gates in run order

| # | gate | pass | kill | cost | command |
|---:|---|---|---|---|---|
| 1 | attention-block A/B, current mix vs IQ4_XS, one 500K visit | An block >= 2 ms below | An block > current + 1 ms | 1 d wiring + 10 min GPU | `serve-500k --bench-attn2-early` on both files (§2.5) |
| 2 | 72 B KV cell | `max_abs == 0`, 72 B | any diff | 1-2 d code, 1 min GPU | `serve-500k --bench-attn2-early` |
| 3 | IQ4_XS attention (An) 16K QA | >= 9/10 | 7/10 | 10 min GPU | `serve-500k ... inkling-ptqAn.gguf` (§1.5) |
| 4 | F16 control | +0.05% PPL (done), QA >= 9/10 | 7/10 | 5 edits | same harness, `inkling-ptqF16.gguf` |
| 5 | ffnctrl one dispatch | 20.7 -> 8 ms, bit-identical | any diff | 1 d | `--count-commands` + logits-hash |
| 6 | K9/V40 read path | post-W_O <= 1.5%, 97.3 B/key | > 2% | 2-3 d | `--expert-union-diff` analogue for KV |
| 7 | q4_K kernel with the q8_0 lane map | >= 200 GB/s (then IQ4_XS's floor is the top of An's range) | <= 102 (no change) | 1 d | `ffn-r4-bench --formats q4k` |

Run 1 first: it is the one unresolved sign in the whole audit, it costs an afternoon, and it
decides whether the attention swap is a -7.5 ms win or a +1.5 ms wash. Gate 7 is its
companion: if q4_K's kernel is fixed to q8_0-class, An moves to the top of its range without
another engine change.

---

## 7. What this audit changes, in twelve lines

1. **Biggest overestimate: the 37 tok/s ceiling.** 315 GB/s is a xor-reduce ladder; the 2-bit
   weight stream's best measured bank rate is 195.6 (139.3 in the `fmt.log` session), so the
   achievable m=1 ceiling is **27.1 tok/s** and the engine is at **58-71%** of it, not 42-45%.
2. Second: the token identity. **8.708 = 2.811 weights + 5.121 KV + 0.776 score plane**;
   the brief's breakdown sums to 9.13 because it double-counts control and drops the plane.
3. **7.26 bpw attention is a Unsloth/parent artifact**, not a requirement: llama.cpp's own
   IQ2_XXS recipe gives this shape **~2.3 bpw** attention; Q4_K_M gives ~4.6.
4. **Measured cost of the cut**: 4.43 bpw = **+0.85% PPL, -0.525 GB (-6.0%)**; 3.65 bpw =
   +1.78%, -0.652 GB; 3.21 bpw = +3.57% (fail). F16 control = +0.05%, -0.170 GB.
5. **No format wins on bytes/rate at equal bits**: to match IQ2's 5.86 ns/row, q4_K needs
   **295 GB/s (92% of peak)**, q5_K 360 (113%), q8_0 590 (184%) [M/A, `fmt.log`]. The
   attention swap is the exception because 7.26 -> 4.25 is a **1.73x byte cut**.
6. **Its gain is -7.5 to +1.5 ms, not 6**: break-even is `r_new > 0.578 x r_current`. If the
   in-engine attention is at 86 GB/s, IQ4_XS at 102 wins 7.5 ms; if it is at 224, IQ4_XS at
   102 loses 1.5. The 6 ms in the plan is the middle of a range, not a measurement.
7. **KV cut with the best evidence: K9/V40, 97.26 B/key/head**, 5.12 -> **3.113 GB**, error
   **5.50 vs the 8.12 q4_0 control** (p99 20.36 vs the 20.4 gate — at it, not past it).
8. **Free KV step: the 72 B cell**, bit-exact, **-0.512 GB, -2.2 ms**, no quality gate.
9. **KIVI-style K4V2 has no 100K+/20-30B evidence** (LongBench was 4K, GSM8K -0.8..-2.4)
   and our own asymmetric test recovers 1% of a 6.26% loss. Not the lever.
10. **2,912 dispatches is not 10x**: llama.cpp ~1,750 on a 27B, vLLM ~300-500; at 1.23 us +
    3.7 us it is **9.8 ms of 82 (12%)**. The 16 us premise is per *3 dispatches + 3
    barriers*, and the trace over-sums by 2.1x.
11. **The robust cell is the KV cut, not the format swap**: m=1 at 500K goes 6.005 GB and
    **31-36 tok/s** with both, or 25-33 with the KV cut alone. The 50 cell remains the
    verify-pass cell; m=1 does not reach it on these kernels.
12. **Cheapest experiment: the attention-block A/B** (one visit, both files, alternating):
    it decides the only unresolved sign in items 2/5, and it is an afternoon. The q4_K arm
    with the q8_0 lane map is the one-day companion that moves An to the top of its range.

---

## 8. Sources

**Ours, measured.** `results/raw/ffn-r4/fmt.log` (per-format: q8_0 247.9 / q6_K 229.4 /
q5_K 199.5 / q4_K 102.3 / IQ2_XXS 139.3 GB/s; 5.86-16.89 ns/row); `results/raw/ffn-r4/ladder.log`
(316.9 / 315.4 / 298.8 GB/s; shipped shape28 195.6 cold / 184.8 hot);
`results/raw/ffn-r4/wall*.log`, `pattern*.log` (133.8-141.7 GB/s, three address orders
identical); `results/raw/ffn-r4/tr8.log` (176.2 / 207.3, diffbits 0);
`results/raw/ffn-r4/lane.log` (95.4); `results/raw/ptq-build/ppl.tsv`
(9.1612 / +0.05 / +0.85 / +1.64 / +1.78 / +2.58 / +2.87 / +3.39 / +3.57 / +5.30%);
`results/raw/ptq-routes/verify.txt` (32/32 fields); `results/raw/k97/pack.log`
(5.501 / 20.36 / 27.34, 97.257 B); `results/raw/kv-precision/` (8.9048 / 8.9100 / 8.8860);
`results/raw/disp/{count,visits,rpt,m1-all,e2e-legacy,e2e-fastffnctrl}.log` (2,912 / 1,675 /
865; 82 vs 76 ms); `results/raw/ceiling-audit/{audit.txt,census-*.json}` (this round);
`results/raw/combined-ab/Z-{two,fused}-*` (87 vs 77 ms, 2,912/1,891 vs 2,896/1,875).

**Ours, read.** `docs/above-ceiling.md`; `docs/terms-4.md`; `docs/terms-5.md`;
`docs/plan-50.md`; `docs/ffn-r4.md` §22-28; `docs/attn-bytes-audit.md`;
`docs/ptq-2026.md`; `docs/ptq-build.md`; `docs/ptq-routes-bc.md`; `docs/ora-allocation.md`;
`docs/kv-precision.md`; `docs/kv-sota.md`; `docs/lit-kv-2026.md`; `docs/k97-container.md`;
`docs/m1-audit.md`; `docs/runtimes.md`; `docs/memory-wall.md`; `docs/weight-path.md`;
`docs/copy-path.md`; `docs/rate-limit-windows.md`.

**External, measured.**
- llama.cpp `src/llama-quant.cpp`, `llama_tensor_get_type_impl`: the ftype IQ2_XXS
  `category_is_attn_v` -> Q4_K rule, `n_expert == 8` -> Q4_K k / Q5_K output, token_embd
  -> Q2_K, output -> Q5_K; and the Q4_K_M `use_more_bits` -> Q6_K rule. Read 2026-12-04.
- llama.cpp discussion #10879: RX 6800 (gfx1030) Vulkan 7B Q4_0 tg128 106.5 t/s (3.82 GB
  -> 407 GB/s); Qwen3.8-27B UD-IQ4_XS 28.4 t/s (14.35 GB -> 407 GB/s); HIP 93.6 / 26.1.
- llama.cpp issue #6763 (A. Gray, NVIDIA): CUDA graphs 143.35 -> 163.83 tok/s on
  Llama-2-7B Q4_K_M H100; graph execution ~40% faster.
- llama.cpp discussion #23310: RX 6700 XT gfx1031, K tile 256 -> 128 = -11.96%; K64 19%
  worse; thread doubling neutral.
- `2kiss/flash-attention-rdna2`: RX 6800 XT paged-KV decode 32K GQA 4 = 505-528 GB/s = 99%
  of HBM; register double-buffer 3x; LDS conflicts 58%.
- PrismML Bonsai 2 27B PQ2_0, RX 6800 XT Windows HIP: 44.94 t/s x 7.21 GB = 324 GB/s.
- KIVI, arXiv:2402.02750: 2-bit per-channel K / per-token V; GSM8K 12.74 vs 13.50 (7B),
  20.77 vs 22.67 (13B), 36.01 vs 38.36 (Mistral); LongBench 44.27 vs 44.52 at 4K; Falcon
  needs 4-bit.
- KVQuant, arXiv:2401.18079: 3-bit +0.07 PPL at 4K; 128K sizes estimated.
- PyramidKV, arXiv:2406.02069: 12% KV matches full on LongBench; 128-entry NIAH on
  Llama-3-70B.
- SAGE arXiv:2610.14745, CurveTQ arXiv:2610.09212 (2.25-2.29 bpw = 95.3-95.7% of BF16 on
  30-35B MoE, needs a trellis decoder); RPI/IBM arXiv:2604.06515 (uniform 2-bit experts
  -19.2%, uniform 3-bit -1.9%); Bielik arXiv:2603.04162 (IQ2_XXS 72.07 vs QuIP# 71.92).
- NVIDIA `Qwen3.8-Flash-Next-NVFP4` card: routed experts NVFP4, attention BF16, 125B -> 135
  GB, GPQA 92.0 -> 91.5.
- Tools skill `references/ceilings.md`: B390 115 GB/s copy, c1 53 tok/s (78% of the 68
  tok/s no-spec byte ceiling, 55% of the 97 tok/s draft ceiling), GEMV 76/115 GB/s;
  `references/levers.md`: B390 1,024 -> 4,096 + INT8 GEMMs = +50% at 32K,
  64-row M-block +7% bit-exact, fusing under graphs 0%.
- vLLM CUDA-graph write-ups (profiling notes): ~10 kernels per layer, ~300-500 launches per
  32-layer step, 50-500 us/token host overhead, 10-20% at small batch, 2.9-55.3% measured
  regime range.
- Blog measurement of llama.cpp on a 27B: ~1,750 launches/token; graphs off costs 0.9% at
  15 ms of GPU work per token.

## 2026-12-04 - R8 ffnctrl: 34.16 ms is the skip arm, not a fusion [M/A]

The R8 line "ffnctrl fusion -10.6 ms (44.76 -> 34.16, 29.3 tok/s)" is the
`--bench-visits ffnctrl` **ablation** arm: `A_FFNCTRL` skips the block. It measures the
block's cost, not a fused kernel (`results/raw/ab-an.log:32`, `ab-iq2.log`). The block is
**192 dispatches = 8/visit x 24 visits**: 4 control GEMVs (`down_cur`, `down_msg`, `gain`,
`forget`) + 4 elementwise stages (`msg`, `pair`, `add`, `apply`). At 108 us/dispatch and
1.1 MB of weights, the block is **10.6 GB/s** and 10.6 ms; the 34.16 cell does zero work.

The implemented real fast path is `INKLING_FAST_FFNCTRL=1`: the 4 old prefill GEMMs are
replaced by 4 f32 GEMVs. It keeps the 192 dispatches (4 GEMVs + 4 stages), drops barriers
1,675 -> 1,651, and measured, in one window:

| arm | p50 | tok/s | dispatch | barrier | source |
|---|---:|---:|---:|---:|---|
| legacy | 76.40 ms (rpt) / 82 ms (e2e) | 11.71 | 2,912 | 1,675 | `results/raw/disp/` [M] |
| fast ffnctrl | 66.74 ms (rpt) / 76 ms (e2e) | 12.95 | 2,912 | 1,651 | `results/raw/disp/` [M] |

So the real kernel swap is **-9.66 ms rpt / -6 ms e2e**, 91%/57% of the skip upper bound,
and it is the known **9/10-QA** path (16K; 128K c7 base is 9/10). It does **not** meet the
1e-6 gate: the f32 GEMV dot order differs from the prefill GEMM.

Projection, not measurement: if the An same-window fast path captures 9.0 of the 10.6 ms,
44.76 -> **35.8 ms = 27.9 tok/s**; the <=36 / >=27 gate is borderline [P]. The 30-34 tok/s
cell needs the 72 B KV repack (-0.5 ms, bit-exact) and the IQ4_XS lane map (-4.2 [P]) on
top. The true 1e-6 fusion (grouping the 4 old GEMMs 4 -> 2 and the 4 stages 4 -> 2, same
per-row order) is **not implemented**; it caps at 192 -> 96 dispatches and cannot save the
full 10.6 ms because the block's time is the 4 GEMV kernels, not the 192 launch count alone.
The GPU was held by the v40c 500K prefill (chunk 14/61 at 19:26) for the whole window; the
same-window gate is queued (`scripts/ffnctrl-gate.ps1`, `scripts/ffnctrl-queue.ps1`).

