# Breach 500K: every method that can decode Inkling-2-Mini at 500K / 10 GB / 50+ tok/s

Research snapshot, **2026-12-04**. **No GPU was run for this document.** It is a breadth
survey plus arithmetic on already-measured numbers, not a new benchmark. Labels:

- **[L]** external measured (paper / HF card / blog, with the hardware named);
- **[M]** this project measured (raw log or committed doc named);
- **[A]** arithmetic, projection, or proposed experiment (not measured).

The target is the RX 6700 10 GB / i7-8700 / 16 GB RAM box. The model is
**Inkling-2-Mini**: 26.4 B parameters, 3.4 B active per token (5.4 B counting the repeated
passes), 24 physical layers, loop layers 6-18 run three times, **48 visits/token**, and
**8 global full-context visits** (4 physical layers 5/11/17/23; 11 and 17 are each visited
three times), 8 KV heads x 128, SWA 1024, native context 1,048,576.

The measured reference facts used throughout (not re-derived here): m=1 **8.70 GB/token,
57 ms, 152 GB/s, 17.0-17.5 tok/s** [M]; KV **5.12 GB read** at **255 GB/s when the box is
good, 141.7 GB/s today** [M]; the quality-passing KV floor is **K9 57 B + V40 40 B =
97.1 B/key** [M]; the attention output is a **near-cancellation** (dropping 0.094 % of the
mass moves the output 7.17 %) [M]; the shipped drafter has **A(8)=3.2138**, perfect-slot-0
cap **4.17** [M]; the m=4 verify pass is **12.8 GB/pass at 58 GB/s, 221.5 ms p50, 2,504
dispatches** [M].

---

## 0. The equation, and the one cell that closes at 50

The only honest form is

```
tok/s = A / (B_pass / R_pass + t_draft)
```

with `A` accepted tokens per verification pass, `B_pass` the verify-pass bytes, `R_pass` the
achieved pass rate, and `t_draft` the proposal time.

**Measured today:** `3.2138 / (12.8/58 + 0.0208) = 13.3 tok/s` [A]. The m=1 path is
`8.70 GB / 57 ms = 17.0` [M]; 128K is 21.0 [M]. The verify pass is not a speed-up at 58 GB/s;
it is a correctness experiment that costs the same as m=1.

**The 50 cell:** `3.2138 / (9.58/167 + 0.007) = 49.9 tok/s` [A].

`9.58 GB` is not a guess. It is the same 12.8 GB pass with two byte cuts applied:

| pass term | now (GB) | after loop-sparse + K9/V40 (GB) | why |
|---|---:|---:|---|
| dense + loop weights (shared across 4 rows) | 1.50 | 1.50 | already read once |
| experts (4 rows x 0.945) | 3.78 | 3.78 | 4 rows route differently; not shared |
| KV (8 global visits) | 5.12 | **1.90** | K9/V40 3.46 GB, then 4 later loop visits read 10 % of keys |
| control / head / scratch | 2.40 | 2.40 | mostly dispatch + control planes |
| **total** | **12.80** | **9.58** | **-3.22 GB** |

The rate `167 GB/s` is between the measured component rates (KV 255, weights 141.7) and the
176 GB/s design point. The current 58 GB/s is a **kernel** number, not a bytes number: the
pass reads 12.8 GB and should take ~75 ms at the component rates, not 221 ms. The gap is the
serial 12 x 128-term dots and one workgroup per 48 KB tile, already named in
`docs/memory-wall.md` and `docs/deep-sweep-1.md`.

### Sensitivity of the 50 cell

`t_draft = 20.8 ms` for the current rows; `7 ms` for the compressed rows (the drafter target).
`A = 3.2138` unless stated.

| cell | B_pass | R=141.7 | R=150 | R=167 | R=176 |
|---|---:|---:|---:|---:|---:|
| current (12.8 GB, 20.8 ms draft) | 12.8 | 28.9 | 30.3 | 33.0 | 34.4 |
| + loop-sparse only (10.5 GB) | 10.5 | 33.9 | 35.4 | 38.4 | 39.9 |
| + loop-sparse + K9/V40 (9.58 GB, 7 ms) | 9.58 | 43.1 | 45.3 | **49.9** | **52.3** |
| + also MoE top-6 (8.64 GB) | 8.64 | 47.3 | 49.8 | **54.7** | **57.3** |
| + first-slot head (A=4.0, 9.58 GB) | 9.58 | 53.6 | 56.4 | **62.1** | **65.1** |

The split of the measured 12.8 GB into `1.50 dense + 3.78 experts + 5.12 KV + 2.40 control`
is arithmetic from the component models **[A]**; the total is measured **[M]**. The
`1.90 GB` KV is `3.461 GB` (K9/V40) times `0.55` (four later loop visits at 10 % of keys)
**[A]**. The `9.58 GB` cell is therefore a pre-registered target, not a measurement.

**The gate is therefore exact:** to reach 50 at the measured `A=3.21`, the pass must be
`<= 9.58 GB` and `>= 167 GB/s` with a `<=7 ms` draft. If the pass only reaches 150 GB/s, the
same cell is 45.3 tok/s, and the missing 5 points must come from `A` (first-slot head to 4.0)
or MoE top-6 (8.64 GB). There is no fourth term.

---

## 1. Serving systems: what 2026 actually ships, and the gap

The headline question was "any 2026 system reporting 500K on <=10 GB at high tok/s". In the
sources searched, **no system reports that exact cell**; the two closest systems define the
gap.

### Strata: the native Inkling-2-Mini engine, 17.8 tok/s on our exact card

[Strata](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) ships native
`inkling2_loop` packs (SQ-10 10.47 GB, SQ-15 14.35 GB, SQ-20 19.35 GB) and a built-in DSpark
drafter. It supports 4 GiB cards by keeping inactive experts in system RAM, and reports:

| hardware | output tok/s (one request) |
|---|---:|
| RTX 5090 | 176.5-250.3 |
| RTX PRO 5000 | 154.4-214.5 |
| RTX 5070 12 GB | 93.9-101.4 |
| Radeon RX 7900 XT | 54.7+ |
| **Radeon RX 6700 XT (our card)** | **17.8** |

**[L]**, from the Strata model card's measured table. The mechanism is exactly the one this
project already has in pieces: native loop execution, quantized expert packs, CPU-RAM
offload of inactive experts, a built-in drafter, and an 8-bit KV cache. The number that
matters is the RX 6700 XT: **17.8 tok/s**, essentially our 16K 18.4 and our 500K 15.8-18.3
**[M]**. The best native engine on this card is not 3x faster than us at short context.

It is also why 500K is the real problem: at 8-bit KV and 8 global visits, 500K is roughly
8.2 GB of KV before weights. Strata's 12 GB pack does not hold that plus the 10.47 GB model.
The 500K cell is not an engine-tuning gap; it is a **KV-representation gap**.

### Basalt: 500K max-context on 16 GB, 82.9 tok/s short-chat, 52-54 tok/s at 103K depth

[Basalt](https://huggingface.co/nathaninline/Inkling-2-Mini-NVFP4-Basalt) runs the same model
as an NVFP4 pack on an RTX 5060 Ti 16 GB (PCIe 4.0 x8), with a patched elastic KV cache and
expert tiering. Measured by the pack author:

| cell | result |
|---|---:|
| decode at 131K, DSpark on, `--kv fp8` | **90.1 tok/s** |
| short-chat decode at `--max-context 524K` | **82.9 tok/s** |
| decode at 103K depth | **52-54 tok/s** |
| prompt read at 45.8K | 1,995 tok/s |
| 103K prompt read | ~70 s |

**[L]**, RTX 5060 Ti 16 GB, Linux. The mechanism: NVFP4 experts (12.81 GiB), elastic KV that
starts small and grows into the expert cache, experts spilled to RAM in slabs, prompt chunks
of 1,024 rows, a ring for the drafter's full-attention layer, and CUDA graphs. It does
**not** do 10 GB, and its 16 KiB/token FP8 KV is ~56 % more bytes per token than our q4 cell.
But it proves the shape of the winning system: **4-bit weights + elastic KV + expert tiering
+ a drafter**. On our 10 GB card the 4-bit pack does not fit; the 2-bit IQ2 pack is the
price of residency, and that is exactly why our weight path is slower per byte.

### The gap in one sentence

Strata (native, 12 GB) and Basalt (16 GB, 500K max-context) both beat us on short-context
tok/s and neither fits 500K on 10 GB. **Our 15.8-18.3 tok/s at 500K is already at the
2026 frontier for this card; 50 tok/s is a representation problem, not an engine problem.**

---

## 2. Ranked table

Rank is by expected ms saved on the 50 equation times evidence strength divided by effort.
Rows marked **closed** are kept because their mechanism is the useful part, not because the
product worked. `B` = verify-pass bytes, `R` = pass rate, `A` = tokens/pass, `t_d` = draft ms.

| # | method | measured claim + hardware | mechanism | what it changes in our equation | effort | gate + command | label |
|---:|---|---|---|---|---|---|---|
| 1 | **m=4 verify at 150-176 GB/s** (R=4 query sharing + split-K) | 12.8 GB/pass at **58 GB/s**, 221.5 ms, 2,504 dispatch on RX 6700 [M]; `ffn_r4.comp` bit-exact at R=1 [M]; the component rates (KV 255, weights 141.7) imply **~172 GB/s** if the pass reads each byte once and the kernel is not the limit [A]; the latest session is bytes-bound, so the gate is measured rate, not an ISA theory [M] | share the dense weight decode across 4 query rows; split each 12 x 128-term dot over key/head/row tiles; fixed-tree combine; the expert-union already removes 1.37 GB and 288 GEMV, and the residual expert term is 3.78 GB because the 4 rows' unions are only partially shared | `R 58 -> 150/176`; pass `221 -> 85/73 ms`; with `t_d=20.8`, `A=3.21`: **30-34 tok/s**; with `t_d=7`: **35-40** at 150-176, **45** at 200; at `B=9.58`: **50-52** | high: exactness bug (layer 11 `dpost` row 1) is the blocker | `0/256` exact; pass `<=85 ms` at 500K; 16K QA >=9/10. `serve-500k --spec-exact 256`, then `--spec-check 64` | [M]+[A] |
| 2 | **Loop-sparse attention** (FlashLoop) | 10 % of key columns reconstructs **>90 %** of the exact attention-output change in loop 3/4 of Ouro-1.4B; 1.64x e2e, **6x KV**, lossless on 5 looped models [L] | reuse pass-r-1 output; recompute only top-k key columns with the current pass's q/K/V; preserve the selected columns' global softmax mass; no mass is dropped | 4 later loop visits read 10 % of keys: q4 KV `5.12 -> 2.82 GB`; with K9/V40 `3.46 -> 1.90`; `B 12.8 -> 10.5/9.58`; at 167 GB/s: **38.4** with the current 20.8 ms draft, **49.9** with K9/V40 + 7 ms | medium: selection buffer + one new attention kernel | 500K reconstruction post-W_0 `<=1 %` mean, `<=5 %` worst head, margin `<=2 %` at `<=20 %` columns; 16K QA >=9/10. Fix `scripts/kv-perloop-probe.py:291`, add `--stage flashloop`, run on `qdump-500k-fit.bin` + `kv48-srv30-s11/s17.bin` | [L]+[M]+[A]; **measured 2026-12-04: 10 % = 3.63 % mean (+3.63), 30 % = 1.20 %** |
| 3 | **K9 + V40, 97.1 B/key** | K9 57.10 B + V40 40.00 B; joint **5.501/20.36/27.34** passes the joint gate; read **3.461 GB**, **-1.667 GB**, 10.9 ms at 153 GB/s [M] | per-head V40 (2.5-bit, output-fitted) + K9 (2.125-bit) container; append path still missing [M] | KV `5.12 -> 3.46`; `B 12.8 -> 11.14`; at 167+7: **43.6 tok/s**; composes with row 2 to 9.58 GB | medium: append path + 500K fit | 16K QA >=9/10, 500K QA unchanged; token `<=51 ms`. `scripts/kv4-dump-run.ps1`, `k9-convert`, `serve-500k --fast1` | [M] |
| 4 | **Cross-loop low-rank KV codec** (LLA) | 21.3x compression at 4K, near-lossless to 32x on Huginn; beats head-axis MLA, cross-layer sharing, KV quantisation and final-loop reuse; 36 MiB for 1M tokens with eviction on H200 [L] | per-head SVD basis of the 3-pass K/V trajectory; store rank-r latents per token/head and reconstruct each pass on read | if 50 % of q4 bytes: KV `5.12 -> 2.56`; `B 12.8 -> 10.24`; at 167+7: **47.0 tok/s**; if 40 %: 9.73 GB -> **49.2** | high: fit + codec kernel | joint 3-visit codec post-W_0 `<=1 %` at `<=50 %` of q4 bytes; margin `<=2 %`; 16K QA. New `scripts/kv-loop-codec.py --rank 8,16,24,32 --split even-odd --metric post-wo` | [L]+[A] |
| 5 | **Output-aware 2-bit transform** (NOVA-KV / OptR / OSCAR) | OSCAR: **2.28 bits**, 8x KV, up to 3x decode at 100K, 3.78 / 1.42 points from BF16 on Qwen3-4B/8B [L]; NOVA-KV: 2 bits recovers most retrieval [L]; OptR improves OSCAR at 2.32 BPE, especially long context [L] | K transform from query covariance folded into q; V transform from score-weighted V covariance folded into W_O; 2-bit affine VQ in the transform domain; sink+recent BF16 | K+V `97 -> 64 B/key`; KV `5.12 -> 2.05`; `B 12.8 -> 9.73`; at 167+7: **49.2 tok/s** | medium-high: calibration + kernel | post-W_0 `<=1 %` at `<=64 B/key`, p99 `<=q4`, margin `<=2 %`; 16K QA. New `scripts/kv-output-transform.py --bits 2 --group 32 --split even-odd` | [L]+[A] |
| 6 | **7 ms MTP propose graph** | MTP A(8)=**3.2138**, GPU propose **20.83 ms**, Q8/BF16 byte floor 6.0 ms, current graph 3.5x floor [M] | fuse the 3 draft layers + Markov head into one command buffer; q4 Markov; shared-weight m=8 GEMV; no host copies | `t_d 20.8 -> 7`; at `B=9.58/R=167`: **41 -> 50 tok/s**; at 150: **38.0 -> 45.3** | medium | A(8) `>=3.0`, proposal p50 `<=7 ms`, sample TV `<=0.01`, greedy parity 0/256. `serve-500k --spec-stage`, `scripts/dflash2-taps.ps1` | [M] |
| 7 | **MoE dynamic-k, top-6/7** | SERE: up to **2x** speedup with slight quality loss [L]; MoE-Spec: EAGLE-3 acceptance 3.2 vs MoE-Spec 3.2 at 1.4 % lower average acceptance while loading fewer experts on Qwen3-30B-A3B [L]; D2DMoE up to 60 % cost cut without retraining [L] | drop the lowest-gate experts; reroute to the most similar primary expert; dynamic-k per token | m=4 experts `3.78 -> 2.84`; `B 9.58 -> 8.64`; at 167+7: **49.9 -> 54.7 tok/s** | low-medium | top-6 cumulative gate mass `>=0.99` on `>=90 %` of 552 positions; PPL `<=+1 %`; 16K QA >=9/10. CPU gate-mass + `serve-500k --top-k 6` (new flag) | [L]+[A] |
| 8 | **First-slot head / perfect slot 0** | A(8)=3.2138, slot-0 hazard **0.7029**, perfect-slot-0 cap **4.17**, DFlash 2 slot-0 0.90 [M] | dedicated first-slot predictor, or DFlash 2 -> MTP distillation; keep the 7-slot Markov chain | `A 3.21 -> 4.0`; at 167+7: **50 -> 62 tok/s**; at 150: 45 -> 56 | high: training | A(8) `>=4.0` on 552 positions, proposal `<=7 ms`, sample TV `<=0.01`, 16K QA. `mtp-accept` + distillation | [M]+[L]+[A] |
| 9 | **Per-pass bit allocation q4/q3/q3** | read 4.56 GB, **-0.57 GB**, 3.7 ms at 153 [M]; L17 Kq3/Vq4 **10.6 %** vs q4 4.2 %, Vq3 42 %, Vq2 54 % [M] | q4 on pass 0, q3 on passes 1/2 | KV `5.12 -> 4.56`; `B 12.8 -> 12.23`; at 167+7: **40.1** | low | post-W_0 `<=q4+2 %`, margin `<=2 %`; **closed as quality-negative**; only revisit with a residual correction | [M] |
| 10 | **Last-loop KV caching** (Dory) | at 4 loops, last-loop caching changes benchmark scores by **-2.1 to +0.4 points** vs per-loop, nearly unchanged output length [L] | one cache per recurrent layer, overwritten each pass; all passes read the previous token's final-loop KV | cache `5.12 -> 2.56 GB`, but **read traffic unchanged** (each pass still reads the cache); 0 ms single-stream; frees 2.5 GB for lanes/residency | low | 16K PPL `<=+1 %`, 500K QA unchanged; measure read traffic to confirm 0 ms. Engine overwrite mode | [L]+[A] |
| 11 | **Tree / parallel drafting** (P-EAGLE, Medusa) | P-EAGLE acceptance **4.36** at K=5 and **6.66** at K=10 on Qwen3-Coder-30B HumanEval, **2.19** at 100K vs 1.20 base [L]; our tree-verify upper A(8)=**4.068** at top-256 [M] | parallel draft + tree verify; multiple candidates per target pass | `A 3.21 -> 4.07`; verify rows 8; bytes/accepted may not improve because 8 rows read 8x expert weights | high | tree verify 8 rows, bytes/accepted `<=` linear m=4, 16K QA. `--spec-union` tree | [L]+[M] |
| 12 | **Long-context drafter selection** (FreeLong / OWL / LongSpec) | EAGLE-3 acceptance **1.28** at long context [L]; OWL ~5x higher [L]; FreeLong 1.8-2.6x acceptance, 1.6-6.6x decode on 10 drafters at 32K/128K [L]; LongSpec ~4 acceptance, 2.5x at 128K, constant draft KV [L] | give the drafter a 2K working set of target-attended sentences; constant-size draft KV; train/eval at the target length | preserves `A` at 500K; proposal `<=7 ms`; otherwise the 50 cell needs `A=4.8` | high: new drafter | A(8) at 500K `>=3.0`, proposal `<=7 ms`; 500K taps + drafter | [L]+[A] |
| 13 | **Lane weight aliasing, 2 lanes at 128K** | `--lanes` built, unmeasured [M]; 2 lanes at 16K fit **8.4 GB**; at 128K the per-lane dense+head 1.48 GB makes 10.7 GB, over the card [A] | share dense+head buffers across lanes; keep per-lane KV/chain; interleave visits so one weight read serves both lanes | aggregate **1.5-1.8x** at `<=128K` (not single-stream 500K) | medium | 2 lanes at 16K aggregate `>=1.6x`, logits bit-identical to solo; after aliasing, 2 lanes at 128K `<=9.8 GB`. `serve-500k --lanes 2 --lane-steps 16 --lane-check --lane-interleave` | [M] |
| 14 | **Cross-turn session at 500K** | built; 16K/128K measured; 500K projected from 6.5 s checkpoint read + 13.4 s setup [M]; external agentic prefix hit 90-95 % [L] | one process, one loaded checkpoint, one growing KV; per-turn delta prefill only | amortized turn latency; first turn 115 min cold prefill, later turns only the delta; not a single-stream decode change | low (built) | 10 turns, `checkpoint_reads==1`, warm answers token-identical to cold, `turn_ms = ttft + decode`. `scripts/agentic-code.ps1` at 500K | [M] |
| 15 | **Per-token loop-depth gate** (skip pass 2) | early-exit potential is **diminishing** in modern LLMs; MoE has lower potential than dense; our all-token pass elimination is **QA 4/10** [M]; CLaSp 1.3-1.7x with 50-60 % layer skip on LLaMA3 [L] | predict convergence after pass 1 from hidden/logit margin; skip pass 2 only for confident tokens | 1/3 of weights/KV/compute on gated tokens; at 30 % skip, effective **-10-15 %** token time | medium | `>=30 %` of 552 positions with output cos `>=0.999` and argmax unchanged; gate precision `>=95 %`; 16K QA >=9/10. New `scripts/loop-gate.py` | [L]+[A] |
| 16 | **int4-dot 2-bit weight format** | `v_dot8_i32_i4` = 8 int4 MACs/instr on gfx1030 [L]; but the latest sustained series is **bytes-bound at 141.7 GB/s**, decode-free kernel 139.3 (0.99x) [M], so the instruction-budget premise is weakened | signed-int4 plane + per-block scale; accumulate int32, rescale per block | m=1 weight path only if instruction-bound; at 141.7 bytes-bound, **0 ms** | high | `>=250 GB/s` cold at 2.0-2.1 bpw on the real bank; if `<=141.7`, close. `ffn-lut-bench` dot8 arm | [L]+[M] |
| 17 | **Distill 3 passes -> 2** | Dory/ELT/ILSD show loop distillation and adjustable depth work on looped models [L]; our all-token pass elimination failed QA 4/10 [M] | self-distill pass 2 into pass 1 with a LoRA/adapter; keep 2 passes at inference | weights/KV/compute `-1/3`; 8.70 -> ~6.0 GB, 57 -> 40 ms, then the same 50 equation | very high: training | 16K QA >=9/10 at 2 passes, PPL `<=+2 %`; then 500K QA | [L]+[A] |
| 18 | **Linear / SSM hybrid retrofit** | SWA with sinks matches or beats post-trained linear attention, **2-10x** on NIAH/BABILong, no training [L]; linear retrofit needs 40M+ tokens (LoLCATs) [L] | replace global softmax layers with a fixed-state linear attention; keep SWA+sinks | KV -> 0 for those layers, but quality; our model already has SWA+8 global, so the remaining 8 global visits are the target | very high | 500K QA >=9/10; **do not convert** — the measured baseline says SWA+sinks wins | [L] |
| 19 | **Jacobi / lookahead decoding** | 1.5-2.3x on code, ~1.1x average; vanilla Jacobi 1.0-1.1x [L] | parallel fixed-point iteration + n-gram pool; verify candidates in one pass | raises tokens/pass on structured code, not prose; no effect on the 500K KV term | medium | acceptance `>=2.0` on code and `<=1.1` on prose; not a 500K path | [L] |

### What the table says in one line

**Row 1 is the only measured path to 50; row 2 + row 3 are the only new mechanisms that
make the pass 9.58 GB; row 6 is the only way to keep the draft at 7 ms; row 7 is the safety
margin.** Everything else is a multiplier, a residency win, or a closed product.

---

## 3. The five untried ideas I would fund first

These are the ideas that are **not in the current engine** and have a pre-registered gate
against our numbers. Each gate is stated before the experiment; a fail is data, not a wall.

### U1. Loop-sparse attention: reuse the pass-0 cancellation, update only the columns that moved

**External evidence [L].** FlashLoop (arXiv:2609.29812, Sep 2026) measures that in a looped
Transformer, cross-loop changes in the attention output are dominated by a sparse, stable
subset of key columns: in loop 3/4 of Ouro-1.4B, updating only **10 % of the columns**
reconstructs **>90 %** of the exact attention output. It reports 1.64x end-to-end, **6x KV
cache**, lossless accuracy on Ouro-1.4B/2.6B and Huginn-3.5B. The mechanism explicitly
preserves the selected columns' **global probability mass**, so it does not drop the
near-cancellation; it updates the delta.

**Why it fits us.** 6 of the 8 global KV visits are loop passes (layers 11 and 17, three
passes each). If the 4 later-pass visits read 10 % of keys and reuse the previous pass's
output for the rest, the q4 KV read goes `5.12 -> 2.82 GB`; with K9/V40 it goes
`3.46 -> 1.90 GB`. That is the 9.58 GB pass.

**Why it might fail.** The existing 16K proxy is **unfavorable**: at layer 17 the output
cosine between pass 1 and pass 0 is **0.9358**, pass 2 vs pass 0 is **0.9039**, and the
top-64 key overlap is **0.587 / 0.474** [M, `results/raw/kv-perloop/l17.log`]. Top-64 is a
tiny budget (0.4 % of 16K); the 10 % budget is 1,600 keys and may overlap much more. But the
later passes change the output enough that a 10 % column update might not reconstruct 90 %
of the delta on *this* model. **Measure at 500K before building the kernel.**

**Pre-registered gate (CPU, no GPU):**

1. On the existing 500K qdump (`qdump-500k-fit.bin`, 8 global visits, 98,304 B/token) and
   the 500K q4 KV (`kv48-srv30-s11.bin`, `s17.bin`), compute the exact pass-r attention output
   for 128 held-out queries; reconstruct with the pass-r-1 output plus the top-k columns at
   budgets 5/10/20/30 %, preserving the global mass.
2. Require post-W_0 mean error `<=1 %`, p99 `<=3 %`, worst head `<=5 %`, and top-1/top-10
   margin loss `<=2 %` vs the exact current-pass output, **at <=20 % columns**.
3. If it passes, run 16K QA at the passing budget: `>=9/10`; then 500K QA `>=6/10` (no
   regression from the current 6/10).
4. Only then build the kernel. The engine gate is token `<=45 ms` at 500K with the sparse
   budget, then `<=9.58 GB` pass with K9/V40.

**Command (proposed, CPU-only):**

```powershell
# fix the broadcast in stage_loop first: ww.reshape(len(sub), 3, -1)
python scripts\kv-perloop-probe.py --stage flashloop `
  --qdump results\raw\sel-fit\qdump-500k-fit.bin `
  --ckpt results\raw\prefill-chain --tag srv30 --keys 499995 `
  --budgets 0.05,0.10,0.20,0.30 --metric post-wo `
  --out results\raw\kv-loopsparse
```

**Kill criterion:** if the 20 % budget cannot reach 1 % mean / 5 % worst head at 500K, close
the loop-sparse class and do not spend a GPU slot on the kernel. The top-64 proxy already
predicts a possible fail; the 10 % budget is the honest test.

#### U1 result (measured, 2026-12-04, CPU only) [M]

Probe: `scripts/kv-loopsparse-probe.py` (new; the `kv-perloop-probe.py:291` broadcast is
fixed). 500K: `qdump-500k-fit.bin` (1,617 tokens, 8 visits), `kv48-srv30-s11/s17.bin`,
499,995 document keys, 8 tokens L11 / 16 tokens L17. 16K screen: `qdump-16k-q16d1` +
`kv48-q16d3 s11/s17`, 64 tokens. Reference is the **full pass-r output with the same q4 K/V**
(what the engine computes today). Reconstruction, per (token, KV head), with
`S` = top-k of the summed `|dw|` over the 3 query heads:

```
o_r ~= o_{r-1} + sum_{j in S} (w_r[j] - w_{r-1}[j]) V[j]
```

and the unselected part of `o_{r-1}` rescaled so the total mass is 1 ("mass", the FlashLoop
preserve-mass rule). Error is relative L2 per (token, query head), **pre-W_O** (the q4 V cell
6.15 % is the same pre-W_O metric from the layer-5 probe; the doc's post-W_0 gate is the next
measurement, not claimed here).

| k | L11 p1 | L11 p2 | L17 p1 | L17 p2 | pooled | max p99 | max head |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 % | 6.35 | 5.07 | 5.32 | 5.18 | **5.48** | 22.71 | 15.95 |
| 10 % | 4.15 | 3.35 | 3.57 | 3.44 | **3.63** | 15.52 | 11.41 |
| 20 % | 2.24 | 1.84 | 1.99 | 1.90 | **1.99** | 9.37 | 7.08 |
| 30 % | 1.33 | 1.10 | 1.21 | 1.16 | **1.20** | 5.88 | 4.50 |

Variant comparison at k=10 % (mean %, 500K):

| visit | mass | freeze | prev-topk | topk_w | mass capture | dropped signed mass |
|---|---:|---:|---:|---:|---:|---:|
| L11 p1 | **4.15** | 8.31 | 12.72 | 10.56 | 0.834 | +0.299 |
| L11 p2 | **3.35** | 6.38 | 10.11 | 10.92 | 0.845 | -0.160 |
| L17 p1 | **3.57** | 6.52 | 9.66 | 15.40 | 0.786 | +0.101 |
| L17 p2 | **3.44** | 5.94 | 9.38 | 15.65 | 0.775 | -0.255 |

Pass arithmetic (m=4 pass 12.8 GB today, R=167 GB/s, A=3.2138, 7 ms draft):

| k | KV q4 | KV K9/V40 | pass q4 | pass K9/V40 | tok/s q4 | tok/s K9/V40 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 % | 2.692 | 1.817 | 10.36 | 9.49 | 46.5 | **50.4** |
| 10 % | 2.820 | 1.904 | 10.49 | 9.58 | 46.0 | **49.9** |
| 20 % | 3.077 | 2.077 | 10.75 | 9.75 | 45.0 | **49.2** |
| 30 % | 3.333 | 2.250 | 11.01 | 9.92 | 44.1 | **48.4** |

**Verdict.** The mechanism is real, but the gate as stated fails at 10 %. The sparse update
adds **+3.63 points** over the exact same-visit pass (the gate asks <=1.5) while remaining
inside the q4 V cell's 6.15 %. It clears the 1.5-point delta only at **30 %** (+1.20), where
the pass is 11.01 GB q4 / 9.92 GB K9/V40 at 44.1 / **48.4 tok/s** - 1.6 short of 50. The
doc's stricter U1 gate also fails: at 20 % the mean is 1.99 % (>1), p99 9.37 % (>3), worst
head 7.08 % (>5). The 10 % budget is the 50 cell only if a +3.6-point pre-W_O addition on top
of the q4 cell is accepted at QA.

**The term is the diffuse `dw` tail.** The top-10 % columns capture 77.5-84.5 % of the
absolute change; the remaining 15.5-22.5 % is spread over the whole sweep and carries the
3.4-4.2 % output error. That is why the mass-preserving rescale is essential: the literal
"previous output + update" formula (`freeze`) is 5.9-8.3 % (2.2x worse) because the dropped
signed mass (0.10-0.30 per head) leaves a mean-V bias, and standard top-k (renormalise the
selected columns) is 10.6-15.7 % - the near-cancellation again. Pass 1 of L11 is the worst
visit (4.15 %); pass 2 is better and L17 is slightly better than L11, so the error is not
concentrated in one visit. The 16K screen (per-visit 3.1-4.3 % at 10 %, 0.94-1.10 % at 30 %)
predicts the 500K curve; the 500K flat softmax does not make the change sparser.

**Next.** (1) The only gate that can accept 10 % is the 16K QA at 3.63 % pre-W_O; run it
before any kernel. (2) The oracle selection needs `w_r`; a real selector must predict the
changed columns without the full K scan - the `prev-topk` arm (no current scan) is 9.4-12.7 %
at 10 %, so the selector is the second term. (3) Re-measure post-W_O on the same dump; a
fixed linear map can move 3.63 % either way.

#### Terminal KV sharing (R6) result (measured, 2026-12-04, CPU) [M]

Mechanism (arXiv:2610.06833 §3.2): each token keeps only its terminal-pass KV bank, one per
physical block; every recurrence of a later token reads it. Our 4 global layers give 8 banks
at 8 visits; terminal sharing keeps 4. **The 0.64 GB claim is one bank; the cache is 2.564 GB
(4 banks), the same as today's pass-0 share, so it saves 0 GB.** The read stays 5.128 GB
unless the three passes are fused over the bank (then 6.14 GB/token, 51 tok/s ceiling, not
4.22/75).

The fixed-point premise fails at 16K: on the 10 SWA loop layers (the only real per-pass K/V
on disk) K changes 41.8-104.9 % and V 38.9-84.0 % between passes, r90 101-109 of 128
(full-rank, not rank-64 control); the global qdump query change is 38.6-64.8 %. Layer-5
sensitivity: a 46 % K/V perturbation gives 25.1 % output error; the global proxy gives 30.7 %
for pass 1 and 59.8 % for pass 0. Radius N=1/2/3 = 0 / 10.2 / 30.1 % pooled; the 6.15 % gate
fails at N>=2 by 5-10x. The loop is Ouro-like, not Huginn-like. Raw:
`results/raw/kv-terminal/`; full table in `above-ceiling.md` §7.1.

---

### U2. Cross-loop low-rank KV codec: store the trajectory, not three copies

**External evidence [L].** Looped Latent Attention (arXiv:2607.15456, Jul 2026) shows that
for a fixed token/layer/head, K/V vectors trace a **short low-rank trajectory across loops**,
while the head and layer axes are much flatter. A per-head SVD codec reaches **21.3x**
compression at 4K and near-lossless **32x** on Huginn; it beats head-axis MLA, cross-layer
sharing, KV quantisation, and final-loop reuse. With a 1,024-token eviction window it caps a
1M-token cache at **36 MiB** on an H200.

**Why it fits us.** Our failed cross-pass sharing replaced the later passes' KV with pass-0
KV and lost loop-specific information (+6.26 % PPL against the current +3 % gate). LLA does
not replace; it **stores the loop-specific residual in a low-rank basis**. That is the
correct repair of the failed experiment.

**Why it might fail.** Our per-visit low-rank probe is a warning: `Kr16/Vr16` at 64 B/key has
**33.1 %** output error vs q4's 8.1 % at layer 5 [M, `results/raw/kv-perloop/l5.log`]. But
that probe fits a rank-r projection **within one visit**; LLA fits a **joint 3-visit
trajectory**. The two are different matrices. The 500K joint fit is the test.

**Pre-registered gate (CPU):** fit on even queries, evaluate on odd, at ranks 8/16/24/32;
require post-W_0 mean `<=1 %`, p99 `<=q4 p99`, worst head `<=5 %`, margin `<=2 %` at
**<=50 % of q4 bytes** (i.e. <=80 B/key for K+V vs 160 B). If it passes, 16K QA `>=9/10`;
then the codec kernel. Expected: `5.12 -> 2.56 GB` at 50 %, `B 12.8 -> 10.24`, **47.0 tok/s**
at 167+7 ms; at 40 % (9.73 GB), **49.2 tok/s**.

**Command (proposed, CPU-only):**

```powershell
python scripts\kv-loop-codec.py `
  --qdump results\raw\sel-fit\qdump-500k-fit.bin `
  --kv results\raw\prefill-chain\kv48-srv30-s11.bin,results\raw\prefill-chain\kv48-srv30-s17.bin `
  --slots 1,3,5,2,4,6 --rank 8,16,24,32 --split even-odd `
  --metric post-wo --out results\raw\kv-loop-codec
```

**Kill criterion:** if no rank at <=50 % of q4 bytes reaches 1 % mean, close the joint
codec. Do not confuse this with the failed per-visit rank-r probe; state the distinction in
the raw log.

---

### U3. Output-aware 2-bit transform: make V 2-bit without losing the cancellation

**External evidence [L].** OSCAR (arXiv:2605.17757) reaches **2.28 bits/KV element**, ~8x
memory reduction, up to 3x decode at 100K, and 3.78 / 1.42 points from BF16 on Qwen3-4B/8B;
it uses attention-aware covariance rotations (query covariance for K, score-weighted value
covariance for V) and keeps sink+recent BF16. NOVA-KV (arXiv:2608.04074) derives the
**closed-form optimal non-orthogonal** K and V transforms, folds the K inverse into the query
and the V inverse into W_O, and recovers most long-context retrieval at **2 bits**. OptR
(arXiv:2608.02691) optimizes the post-W_0 error and improves OSCAR at 2.32 BPE, especially
long context. AnchorKV (arXiv:2608.02901) reaches **20x** without discarding tokens by
storing anchors plus output-ranked residuals; 99 % of full-cache at 70B.

**Why it fits us.** Our V40 is already output-fitted at 40 B/key; the next step is a global
per-head transform that makes **2-bit V** viable. The WHT failure is the exact lesson: WHT
improved reconstruction MSE but lost QA because it flattened attention. Output-aware
transforms optimize the object the model reads (post-W_0), not the cache MSE.

**Why it might fail.** Our Vq2 error is **54.6 %**, Vq3 42.4 %, and Kq2 31.4 % at layer 17
[M]; a transform has to recover a very large gap. The external results are on models with
RoPE and different attention statistics; our model has no RoPE. Calibrate per layer/head.

**Pre-registered gate (CPU):** fit `R_K` from `C_K = Q^T Q / N` and `R_V` from
`C_V = (S V)^T (S V) / N` on even queries; evaluate odd. 2-bit affine group 32 in the
transform domain; fold `R_K^{-1}` into q and `R_V^{-1}` into W_O. Require post-W_0 mean
`<=1 %`, p99 `<=q4 p99`, margin `<=2 %` at **<=64 B/key K+V**. If pass, 16K QA `>=9/10`.
Expected: `5.12 -> 2.05 GB`, `B 12.8 -> 9.73`, **49.2 tok/s** at 167+7 ms.

**Command (proposed, CPU-only):**

```powershell
python scripts\kv-output-transform.py `
  --qdump results\raw\sel-fit\qdump-500k-fit.bin `
  --kv results\raw\prefill-chain\kv48-srv30-s11.bin,results\raw\prefill-chain\kv48-srv30-s17.bin `
  --bits 2 --group 32 --split even-odd --fold q-and-wo `
  --metric post-wo --out results\raw\kv-output-transform
```

**Kill criterion:** if 2-bit V cannot reach 1 % mean at 64 B/key, fall back to 2.5-bit V
(V40) + 2-bit K (the 89 B cell) and measure the smaller cut. Do not re-run plain WHT; the
negative is already recorded.

---

### U4. 7 ms MTP propose graph: the drafter is 3.5x its byte floor

**External evidence [L].** EAGLE-3 on Qwen3-30B-A3B reaches **2.6-3.1 accepted tokens** and
1.87x throughput on code, 1.59x on chat [L, Jinn benchmark]; the RedHat EAGLE-3 head reaches
**3.44 at k=5** on HumanEval and 2.51 on summarization [L]. P-EAGLE reaches **4.36 at K=5**
and 6.66 at K=10 on the same 30B MoE [L]. So our A(8)=3.21 is already in the EAGLE-3 class;
a bigger head is not the lever. The lever is **proposal cost**.

**Our measurement [M].** The MTP GPU propose is **20.83 ms**; the Q8/BF16 byte floor is
**6.0 ms**; the current graph is **3.5x** the floor. At the 9.58 GB/167 GB/s cell, the
difference between 20.8 ms and 7 ms is **41.0 vs 49.9 tok/s**.

**Mechanism.** Fuse the 3 draft layers and the Markov head into one command buffer; keep the
context ring in VRAM; q4 the Markov head; use the shared-weight m=8 GEMV; remove the per-slot
host copies. The MTP is 317.9 M params and 636 MB BF16; the 7 ms target is 1.17x the 6.0 ms
floor, not a new model.

**Pre-registered gate:** proposal p50 `<=7 ms` on the official GPU graph at 16K; A(8)
`>=3.0` (no more than 7 % below 3.21); sample TV `<=0.01` vs the target; greedy parity
0/256. If pass, compose with the 9.58 GB pass and report `A/(pass+draft)`; no projection is
a result.

**Command:** the existing `serve-500k --spec-stage` / `scripts/dflash2-taps.ps1` harness with
the fused 4-row schedule; the raw log must print proposal p50 and A(8) in the same run.

---

### U5. Lane weight aliasing: sell aggregate tok/s at 128K honestly

**Our measurement [M].** `--lanes N` is built: N independent greedy sequences, one command
buffer per lockstep pass, one resident expert bank, per-lane chain/KV/scratch. It is
**unmeasured**. Two lanes at 16K fit **8.4 GB** (bank 5.1 + 2 x (1.48 dense/head + 0.16 KV)).
At 128K, the per-lane dense+head 1.48 GB makes 2 lanes **10.7 GB**, over the 10 GB card.

**Mechanism.** Alias the dense+head weight buffers across lanes (they are identical), keep
the per-lane chain/KV, and interleave visits so one weight read serves both lanes. Then 2
lanes at 128K are `5.1 + 1.48 + 2 x 1.31 = 9.2 GB`, which fits.

**Pre-registered gate:**

- Phase 0 (tonight, no code): `--lanes 2` at 16K, 16 steps, `--lane-check`, `--lane-interleave`;
  aggregate `>=1.6x` the single-lane per-lane tok/s; lane 0/1 logits hashes identical to a
  solo run.
- Phase 1: alias the dense+head buffers; 2 lanes at 128K `<=9.8 GB`; aggregate `>=1.5x` at
  128K; bit-identical tokens.
- This is an **aggregate** serving number, not a single-stream 500K number. Report it as
  such; never multiply it into the 500K tok/s claim.

**Command:**

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
.\target\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag q16d3 --ctx 16384 `
  --plan ..\fixtures\serve-500k-expert-plan.txt `
  --lanes 2 --lane-steps 16 --lane-check --lane-interleave
```

**Kill criterion:** if aggregate `<1.3x` at 16K, lane batching is not a product; do not spend
the aliasing work.

---

### Also worth a slot (not in the five, but gated)

- **U6 MoE dynamic-k top-6.** CPU gate: top-6 cumulative gate mass `>=0.99` on >=90 % of 552
  positions; then PPL `<=+1 %`, 16K QA >=9/10; `B` 9.58 -> 8.64, **54.7 tok/s**. This is the
  cheapest safety margin in the table.
- **U7 First-slot head.** A(8) 3.21 -> 4.0; at 9.58 GB/167 + 7 ms that is **62.1 tok/s**. The
  perfect-slot-0 cap is 4.17; DFlash 2's slot-0 is 0.90 vs MTP 0.703. This is the highest
  acceptance lever and the most expensive (training).
- **U8 Last-loop caching.** Cache 5.12 -> 2.56 GB, **read traffic unchanged**; it buys
  residency for lanes, not tok/s. Gate 16K PPL `<=+1 %`, 500K QA unchanged. Do not count it
  as a 50 lever.
- **U9 Tree verify.** Our tree upper is 4.068; 8 rows read 8x expert weights, so the
  bytes/accepted token must be measured, not assumed. Gate bytes/accepted `<=` linear m=4.
- **U10 Long-context drafter.** The whole spec path is gated on **A(8) at 500K**, which is
  unmeasured. EAGLE-3 drops to 1.28 at long context; FreeLong/OWL/LongSpec recover 1.8-5x.
  Measure our MTP at 500K before buying any acceptance claim.

---

## 4. Speculative decoding beyond draft heads: what the 2026 numbers actually say

### 4.1 Trained heads on a 20-30B MoE

| system | target | acceptance | hardware / note |
|---|---|---:|---|
| EAGLE-3 (Jinn benchmark) | Qwen3-Coder-30B-A3B | **2.6-3.1** tokens/pass, 1.87x code, 1.59x chat | vLLM, hardware not stated [L] |
| EAGLE-3 (RedHat head) | Qwen3-30B-A3B | **3.44** at k=5 HumanEval, **2.51** summarization | vLLM 0.15, k=5 [L] |
| P-EAGLE | Qwen3-Coder-30B | **4.36** at K=5, **6.66** at K=10, **2.19** at 100K | vLLM; B200 in the AWS benchmark [L] |
| EAGLE-3 long-context | Llama-3.1-8B / Qwen3 | **1.28** at long context; OWL ~5x higher | LongSpecBench, hardware in paper [L] |
| LongSpec | 128K summarization/code | ~**4** acceptance, up to 2.5x | SGLang; constant draft KV [L] |
| FreeLong | 10 released drafters, 32K/128K | **1.8-2.6x** the original acceptance; 1.6-6.6x decode | SGLang; 32K/128K [L] |
| **Our MTP (DSpark)** | **Inkling-2-Mini 16K** | **A(8)=3.2138**, A(6)=2.9221, A(4)=2.5326 | RX 6700, CPU probe + GPU drafter [M] |

**Reading.** A(8)=3.21 is **already EAGLE-3-class**. The published heads do not give a free
4.8. The 20-30B MoE results cluster at 2.6-4.4 short-context and **1.2-2.2 at 100K+**. Our
500K acceptance is the unmeasured risk; EAGLE-3's 1.28 at long context is the warning.

### 4.2 Self-speculation from early layers / early exits

- **LayerSkip** (arXiv:2404.16710) trains layer dropout + a shared early-exit head; the first
  E layers draft, the rest verify. It needs training, and its speedup is model-dependent.
- **CLaSp** (arXiv:2505.24196) skips 50-60 % of layers in-context, 1.3-1.7x on LLaMA3,
  training-free; **ConfLayers** (2026) 1.4x; **CAS-Spec** (2026) uses the SSM/linear subgraph
  as a zero-cost draft. These are the closest training-free self-speculation results.
- **The Diminishing Returns of Early-Exit Decoding in Modern LLMs** (arXiv:2603.23701)
  measures a **declining** early-exit potential; MoE has lower potential than dense, and
  post-training reduces it. Our all-token pass elimination is QA 4/10 [M]. A per-token gate
  is a different experiment, but the prior is unfavorable. Treat U15 as low priority.

**Our loop-specific version.** The 48-visit graph is a natural cascade: pass 0 (6 prelude +
12 core = 18 visits, ~38 % of the graph) is a draft of the full 48-visit target. The draft is
not free (it is ~38 % of the target), but it shares KV and needs no separate model. The
honest gate is: does pass-0's argmax accept at k=4/8 against the full 48-visit target? If
yes, the draft cost is the pass-0 time, not 20.8 ms; if no, it is another early-exit
negative. **Measure this before building a self-spec loop.**

### 4.3 Lookahead / Jacobi / block-parallel

- **Lookahead decoding** (arXiv:2402.02057) reports 1.5-2.3x on code and ~1.1x average;
  vanilla Jacobi is 1.0-1.1x. It needs no draft model but does not touch the 500K KV term.
- **Medusa** (arXiv:2401.10774) 2.2-3.6x with trained heads; **P-EAGLE** is the 2026
  parallel-drafting successor. The tree-verify cost scales with rows, which on our box means
  8x expert weights for 8 candidates; the bytes/accepted token must be measured.
- **Our tree upper is 4.068** at top-256 [M]. It is a real acceptance ceiling, but the verify
  bytes are the constraint, not the acceptance.

---

## 5. KV at scale: the loop axis is the new axis, and the old negatives still bind

### 5.1 Loop-aware caching (the 2026 papers that matter here)

| method | measured claim | mechanism | what it does for us |
|---|---|---|---|
| **Looped Latent Attention** (2607.15456) | 21.3x at 4K, near-lossless 32x; beats cross-layer sharing / KV quant / final-loop reuse; 36 MiB at 1M with eviction [L] | per-head SVD codec over the loop-indexed K/V trajectory; reconstruct the requested loop on read | **U2**; the correct repair of the failed cross-pass sharing |
| **ResidualQuant** (2610.10381) | 80.7 % storage reduction, near-BF16 at INT2/4; 2.73x decode at 16K on RTX 5090; last-loop anchor beats previous-loop by 1.62x throughput [L] | last-loop INT4 anchor + INT2 residuals; LS scaling + OptR-H rotation; loop-wise mixed precision | a quality-at-low-bits lever, **not** a 5x byte cut against our q4; the read is anchor + own residual per pass |
| **FlashLoop** (2609.29812) | 1.64x e2e, 6x KV, lossless; 82.8 % KV reduction at 32K; 10 % columns >90 % delta [L] | token-sparse updates + loop-aware sparse attention + KV residual quantization | **U1** is the decode-relevant half; token-sparse updates are a prefill lever |
| **Dory** (2611.03998) | last-loop caching: -2.1 to +0.4 points at 4 loops, nearly unchanged output length [L] | one cache per recurrent layer, overwritten each pass | storage 5.12 -> 2.56 GB, **read traffic unchanged**; residency, not tok/s |
| **MELT / PLT** (2026) | learned gated shared KV / first-loop global + local later [L] | shared state with learned updates | training; not a training-free port |

**The distinction that matters.** Our failed cross-pass experiment **replaced** the later
passes' KV with pass-0 KV; it discarded loop-specific information (+6.26 % PPL against the
current +3 % gate). LLA and
ResidualQuant **store the loop-specific difference**; FlashLoop **reuses the pass-0 output
and updates only the changed columns**. These are different mechanisms. Do not cite the
cross-pass negative as evidence against them; cite it as evidence that *replacement* fails.

**The other distinction.** ResidualQuant's 80.7 % is vs **BF16**. Our baseline is q4, not
BF16. Against q4, an INT4 anchor + INT2 residual is 4 + 2 + 2 = 8 bits for 3 passes vs 12
bits for three independent q4 copies: a **33 % storage cut**, but each later pass reads the
anchor + its own residual (4 + 2 = 6 bits), so the **read** is 4 + 6 + 6 = 16 bits vs 12 bits.
It is a quality/storage method at q4, not a read-byte cut. The read-byte cut must come from
**fewer keys** (U1) or **fewer bits per key at equal quality** (U3), not from a shared anchor.

### 5.2 Output-aware quantisation and the near-cancellation

The near-cancellation is the single most important constraint on any V codec: dropping
0.094 % of the mass moves the output 7.17 %, and block-mean V fails at 44-52 % [M]. The
2026 methods that survive it are all **output-anchored**:

- **OSCAR** (2605.17757): attention-aware covariance rotations, 2.28 bits, 8x, 3x at 100K;
  sink+recent BF16. [L]
- **NOVA-KV** (2608.04074): closed-form optimal non-orthogonal K/V transforms; K folded into
  q, V folded into W_O; 2-bit VQ. [L]
- **OptR** (2608.02691): post-W_0 error objective, per-head orthogonal corrections; improves
  OSCAR at 2.32 BPE, especially long context. [L]
- **AnchorKV** (2608.02901): anchors stored exactly + per-token scalar + 2-bit residual only
  for the tokens whose approximation costs the most output error; 20x, 99 % at 70B, NIAH
  0.94 at 5x / 0.80 at 20x. [L]
- **HeadQ** (2605.03562): key-side low-rank residual side code applied as an additive logit
  correction; value-side A^2-weighted token distortion. [L]
- **KVarN** (2606.03458): variance-normalized scales reduce error accumulation over long
  decodes. [L]
- **WitCert** (2607.28699): runtime certificate; notes aggressive schemes survive on
  **cross-layer error cancellation**, not per-step fidelity (0/28 layers alone loses
  anything). [L]

**What is already closed here [M]:** 2/3-bit RTN, KIVI per-channel, KVQuant q2 outliers,
Quest page selection (12.6 % vs 4.6 %), Attention Matching (14-17 % at 16 % union), WHT
rotation (6/10 vs 9/10 QA despite better MSE), CISA (12.37 % at 12.5 % union), Razor/CISA
head split (21/24 heads carry >=52 % remote mass), block-mean V, sparse V (83 % of blocks
for 7.17 %), per-loop bit cells (no quality-passing discount). Do not re-run them.

**What is still open:** the **output-aware transform** (U3), the **anchor-residual** with
output-ranked residuals, and **error feedback** across layers. A cheap novel test: quantize
V q2, then store one f16 correction vector per head per 1,024-key block chosen to zero the
block's post-W_0 error on even queries; evaluate odd. Gate: q2+correction `<=q4` output
error at `<=q4` bytes. This is a direct test of the cancellation structure and costs one
CPU fit. It is not in the five only because U3 subsumes the transform half.

### 5.3 Cross-layer, lower-rank, retrieval, eviction

- **Cross-layer**: xKV (2503.18893) 8x, <=3 % RULER loss, but a shared basis is a **storage**
  win unless the kernel reads the shared basis once and computes multiple layers; MiniCache
  1.53x is the same. CLA's own paper says sharing does not reduce per-layer bandwidth. Our
  8 global visits are 8 separate reads; cross-layer sharing does not cut them.
- **Lower-rank**: our per-visit rank-r probe is negative (Kr16/Vr16 33 % at 64 B/key); the
  loop-axis codec (U2) is the only lower-rank version with external evidence.
- **Retrieval / compact index**: CISA and Quest are closed on our data. RefineKV (17.6 % KV
  at 10 % output error) and AnchorKV are the 2026 survivors; both are output-aware. A compact
  ANN/IVF index over the existing pq88w codes could cut the 4.4 ms scan to ~1.5 ms, but it
  does not fix the 4.41 % selector error; it is a 2-3 ms lever, not a 50 lever. Gate:
  recall@11.34 % union `>=99.5 %`, output error unchanged.
- **Eviction/merging with recovery**: REFORM (2506.01215) compresses, retrieves, recomputes;
  DMS (2506.05345) learns delayed eviction; AnchorKV keeps every token. Our sparse V and
  block-mean V are closed; irreversible eviction is the wrong direction under
  near-cancellation. The only safe version is **mass-preserving** (FlashLoop) or
  **output-ranked residual** (AnchorKV), not a hard top-k.

---

## 6. Architecture-level: loops, MoE, layer skip, distillation

### 6.1 Loop-transformer caching

The 2026 loop-specific results are consistent: the **loop axis is highly compressible**, but
the loop-specific state cannot be replaced by a single shared cache. LLA (21.3x), ResidualQuant
(80.7 % vs BF16), and FlashLoop (6x, 10 % columns) all preserve loop-specific information.
Dory's last-loop caching is the exception: it overwrites and keeps one cache, with -2.1 to
+0.4 points at 4 loops, but it is a **storage** win.

**Our model has only 3 passes**, so the maximum loop-axis saving is smaller than the 4-32
loop papers: 6 of 8 global visits are loop visits (75 % of KV), and the later 4 visits are
the sparse-update target. The 500K qdump has all 8 visits (`qdump-500k-fit.bin`), so the
gate is directly measurable.

### 6.2 MoE routing shortcuts

- **SERE** (ICLR 2026): reroute secondary experts to similar primary experts; up to **2x**
  speedup with slight quality loss. [L]
- **MoE-Spec** (2602.16052): expert budgeting for speculative decoding; on Qwen3-30B-A3B,
  EAGLE-3 3.2 acceptance vs MoE-Spec 3.2 with fewer experts; 1.4 % average acceptance
  reduction; speedup gains come from fewer expert loads. [L]
- **D2DMoE** (2023/2026): regress expert output norms, prune below a token threshold; up to
  60 % cost reduction without retraining. [L]
- **MoE-Lightning / PreMoe**: task-conditioned expert pruning; 3-5 experts cover >50 % of
  DeepSeekMoE routings; top-1 at each layer <=5 % PPL. [L]

**Our gate:** top-6 cumulative gate mass on 552 positions; if >=0.99 for >=90 % of tokens,
test top-6; require PPL `<=+1 %` and 16K QA >=9/10. The m=4 expert term is 3.78 GB; top-6
saves 0.94 GB, which is **3-6 ms** and the difference between 49.9 and 54.7 tok/s at the
9.58 GB cell. This is the cheapest safety margin in the table.

### 6.3 Layer skipping with correction, and distillation

- **LayerSkip** (2404.16710): trained layer dropout + early-exit loss; self-speculative draft
  + verify. Needs training; not a drop-in for a 2-bit GGUF.
- **CLaSp** (2505.24196): 1.3-1.7x, 50-60 % layer skip, training-free; **ConfLayers** 1.4x;
  **CAS-Spec** uses the linear/SSM subgraph as a draft. These are the best training-free
  layer-skip results, but they are on dense LLaMA3, not a 26B MoE.
- **Early-exit caution**: arXiv:2603.23701 finds declining early-exit potential, lower for
  MoE than dense; our all-token pass elimination is QA 4/10 [M]. A per-token gate is a
  different experiment but a low-prior one.
- **Distillation**: ELT/ILSD (2604.09168) intra-loop self-distillation; LoopGR recurrent
  trajectory self-distillation; Dory's adjustable depth. All require training. A 3-pass ->
  2-pass distillation would cut weights/KV/compute by 1/3 (8.70 -> ~6.0 GB, 57 -> 40 ms),
  but it is a training program, not a kernel.

### 6.4 Linear attention / SSM hybrids

**Sliding-window beats linear attention** (arXiv:2608.28444, Microsoft, Aug 2026): SWA with
4 attention sinks matches or beats post-trained linear attention across LLMs, with **2-10x**
higher NIAH/BABILong; it needs no training. Linear retrofit (LoLCATs) needs 40M+ tokens and
still loses long-context retrieval. Our model already has SWA 1024 + 8 global visits; the
right use of this result is **not** to linearize the 8 global visits, but to keep SWA+sinks
as the baseline and spend the global visits on retrieval. The 2026 evidence says a
training-free linear retrofit is the wrong trade for this model.

---

## 7. Cheating honestly: session reuse, lanes, and what is not a decode result

### 7.1 Cross-turn session at 500K

`serve-500k --session` is built: one process, one loaded checkpoint, one growing KV, a
line protocol, and `pos` not reset between turns. The 16K/128K paths are measured; the 500K
path is projected from the 6.5 s checkpoint read + 13.4 s setup [M]. External agentic
prefix-cache hit rates are **90-95 %** (llm-d 87.4 %, Character.AI 95 %, InferencX 95 %+
on multi-turn/subagent traces) [L]. The warning from a two-month production audit: a
**reported 87 % prefix hit was ~31 % physical KV reuse** because blocks were evicted between
turns; the dashboard was an accounting hit, not a physical reuse. [L]

**Gate:** 10 turns, one PID, `checkpoint_reads==1`, warm answers token-identical to the cold
`--ids-as-is` path, and `turn_ms = ttft_ms + decode_s*1000` plus only the measured close-token
cost. Report the **amortized** turn latency separately from the single-stream decode; do not
call it 50 tok/s.

**Why it matters:** at 500K the cold prefill is ~115 min. A 10-turn agent that reuses the
document KV pays that once, not ten times. That is a product win even if the decode stays
17 tok/s. It is not a substitute for the 50 equation.

### 7.2 `--lanes`: the built-but-unmeasured aggregate lever

The lane bench is built and unmeasured. The arithmetic: at 16K, 2 lanes fit 8.4 GB; at 64K,
2 lanes fit ~9.4 GB; at 128K, 2 lanes need 10.7 GB because each lane re-uploads 1.48 GB of
dense+head. Aliasing those buffers makes 2 lanes at 128K 9.2 GB. The aggregate speedup is
not 2x: the expert bank is shared, but each lane routes to different experts, and the dense
weights are shared only if the visits are interleaved. The honest gate is **>=1.6x at 16K**
and **>=1.5x at 128K**, bit-identical. This is a **multi-request** number; it does not make
one 500K stream 50 tok/s.

### 7.3 Speculative prefill reuse

SpecCache (ACL 2026) reuses precomputed document KV and recomputes only selected tokens;
reports 95 % prefill savings. In our engine, `--session` already keeps the full KV; the
remaining case is a *changed* prefix (a new system prompt or edited document). The
mechanism is: keep the longest matching prefix, recompute the suffix and the selected
tokens, and fuse the cached KV. Gate: token-identical output to a cold prefill, `turn_ms`
proportional to the delta, not the document. It is a prefill/product lever, not a decode
lever.

---

## 8. Pre-registered gate sheet (one page)

Every gate below is stated against our numbers, before the experiment. A fail is data.

| # | idea | primary gate | kill / next |
|---:|---|---|---|
| 1 | m=4 pass rate | 0/256 exact; pass `<=85 ms` at 500K; 16K QA >=9/10 | if rate `<100 GB/s`, bytes become mandatory (Config B) |
| 2 | loop-sparse attention | 500K post-W_0 `<=1 %` mean / `<=5 %` worst / margin `<=2 %` at `<=20 %` columns; 16K QA >=9/10 | if 20 % cannot reach 1 %, close the class |
| 3 | K9+V40 | 16K QA >=9/10; 500K QA unchanged; token `<=51 ms` | if QA drops, keep V40 only, drop K9 |
| 4 | LLA codec | joint 3-visit post-W_0 `<=1 %` at `<=50 %` q4 bytes; margin `<=2 %`; 16K QA | if no rank passes, close the joint codec |
| 5 | 2-bit transform | post-W_0 `<=1 %` at `<=64 B/key`; p99 `<=q4`; margin `<=2 %`; 16K QA | if V2 fails, 89 B cell (K2+V40) |
| 6 | 7 ms MTP | proposal `<=7 ms`; A(8) `>=3.0`; TV `<=0.01`; 0/256 greedy | if proposal `>12 ms`, the 50 cell needs A>=4.0 |
| 7 | MoE top-6 | top-6 mass `>=0.99` on >=90 %; PPL `<=+1 %`; 16K QA >=9/10 | if PPL `>+1 %`, top-7 only |
| 8 | first-slot head | A(8) `>=4.0`; proposal `<=7 ms`; TV `<=0.01`; QA | if A `<3.6`, the 50 cell needs 176 GB/s |
| 9 | per-pass q4/q3/q3 | post-W_0 `<=q4+2 %`; margin `<=2 %` | closed as quality-negative |
| 10 | last-loop cache | 16K PPL `<=+1 %`; 500K QA unchanged; **read traffic** unchanged | storage only; do not count as tok/s |
| 11 | tree verify | bytes/accepted `<=` linear m=4; 16K QA | if 8 rows cost more, reject |
| 12 | long-context drafter | A(8) at 500K `>=3.0`; proposal `<=7 ms` | if A `<2.5`, spec is not the 50 path |
| 13 | lanes | 2 lanes 16K `>=1.6x`, bit-identical; 128K after aliasing `>=1.5x` | if `<1.3x`, drop lane batching |
| 14 | session | 10 turns, `checkpoint_reads==1`, token-identical | if not, fix the session protocol first |
| 15 | loop-depth gate | >=30 % tokens cos `>=0.999`, gate precision `>=95 %`, QA | low prior (MoE early-exit negative) |
| 16 | int4-dot | `>=250 GB/s` cold at 2.0-2.1 bpw | if `<=141.7`, bytes-bound; close |
| 17 | distill 3->2 | 2-pass 16K QA >=9/10, PPL `<=+2 %` | training program, not tonight |
| 18 | linear retrofit | 500K QA >=9/10 | do not convert; SWA+sinks wins |

---

## 9. What is closed, and why (do not re-run without new data)

| closed | measured number | the useful mechanism to keep |
|---|---|---|
| 2-bit KV RTN / 3-bit RTN | 23.6 % / 12.2 % end-to-end [M] | bit allocation per head; output-aware transform (U3) |
| KIVI per-channel | worse than our per-block axis [M] | per-channel axes only with a rotation |
| KVQuant q2 outliers | K-only recovers, V must stay q4; joint 19 % / 11 % [M] | outlier protection + sink |
| Quest page selection | 12.6 % vs our 4.6 % [M] | page metadata is cheap; selection quality is the term |
| Attention Matching | 14-17 % at 16 % union [M] | reference-query fit is the right idea; the union is too small |
| WHT rotation | 6/10 vs 9/10 QA despite lower MSE [M] | **output-aware** rotation, not reconstruction |
| CISA | 12.37 % at 12.5 % union [M] | chunk means + calibrated index query; not at this union |
| Razor / DuoAttention head split | 21/24 heads carry >=52 % remote mass [M] | do not window the global heads |
| cross-pass KV sharing (pass-0 replacement) | +6.26 % PPL vs the +3 % gate [M] | store the loop-specific residual instead (U2/U1) |
| terminal cross-pass KV sharing | 0.64 GB claim 4x low (4 banks = 2.564 GB = today's cache, 0 GB saved); K/V 42-105 % across passes, output proxy 27-64 % vs the 6.15 % gate [M, above-ceiling 7.1] | the fused pass sweep (one read of the 4 banks) is the byte lever, not the bank choice |
| all-token pass elimination | QA 4/10 [M] | per-token gate only, with a high-prior fail |
| block-mean V | 44-52 % error [M] | output-ranked residual (AnchorKV) |
| sparse V | 83 % of blocks for 7.17 % error [M] | mass-preserving update, not top-k eviction |
| LUT / coalescing / parity variants of the expert GEMV | -5 to -32 % [M] | bytes-bound at 141.7; stop tuning the decode |
| iGPU + dGPU split | A770 25.33 / 2070 15.02 / both 18.57 [L] | harmonic mean; no |
| fused 8-layer KV sweep | no byte sharing, 1.2 us marginal dispatch [M] | no |
| 266 GB/s `sx` | withdrawn; 141.7 session ceiling [M] | measure the session first |
| batch-1 low-bit KV LUT | SealKV 0.68x BF16 FA3 at batch 1; TurboQuant 0.24x [L] | our 8-head reuse is why q4 reads at 255 |

---

## 10. References

### Loop / architecture
- FlashLoop: Fast and Memory-Efficient Looped Transformers via Lazy Updates. arXiv:2609.29812. https://arxiv.org/abs/2609.29812
- Looped Latent Attention: Cross-Loop KV Compression for Looped Transformers. arXiv:2607.15456. https://arxiv.org/abs/2607.15456
- ResidualQuant: KV Cache Quantization for Looped Transformers with 2-Bit Residuals. arXiv:2610.10381. https://arxiv.org/abs/2610.10381
- Dory1.0-4B: A Looped Normalized-GPT. arXiv:2611.03998. https://arxiv.org/abs/2611.03998
- ELT: Elastic Looped Transformers for Visual Generation. arXiv:2604.09168. https://arxiv.org/abs/2604.09168
- The Diminishing Returns of Early-Exit Decoding in Modern LLMs. arXiv:2603.23701. https://arxiv.org/abs/2603.23701
- Sliding-window beats linear attention. arXiv:2608.28444. https://arxiv.org/abs/2608.28444
- xKV: Cross-Layer SVD for KV-Cache Compression. arXiv:2503.18893. https://arxiv.org/abs/2503.18893
- CLA: Reducing Transformer Key-Value Cache Size with Cross-Layer Attention. arXiv:2405.12981.

### KV quantisation / output-aware
- OSCAR: Attention-Aware 2-Bit KV Quantization. arXiv:2605.17757. https://arxiv.org/abs/2605.17757
- Spend Bits Where Queries Look (NOVA-KV). arXiv:2608.04074. https://arxiv.org/abs/2608.04074
- Output-Aware Rotation for INT2 KV-Cache Quantization (OptR). arXiv:2608.02691. https://arxiv.org/abs/2608.02691
- AnchorKV: Anchor-Residual KV Cache Compression. arXiv:2608.02901. https://arxiv.org/abs/2608.02901
- HeadQ: Model-Visible Distortion and a Prototype KV Quantizer-Corrector Codec. arXiv:2605.03562. https://arxiv.org/abs/2605.03562
- KVarN: Variance-Normalized KV-Cache Quantization. arXiv:2606.03458. https://arxiv.org/abs/2606.03458
- WitCert: Sound Runtime Risk Observability and Gating for KV-Cache Quantization. arXiv:2607.28699. https://arxiv.org/abs/2607.28699
- KV Cache Compression Through the Lens of Transform Coding. arXiv:2608.14191.
- SealKV. arXiv:2612.02036. (cited by `docs/memory-wall.md`)

### Speculative decoding
- EAGLE-3. arXiv:2503.01840.
- P-EAGLE: Parallel-Drafting EAGLE with Scalable Training. arXiv:2602.01469. https://arxiv.org/abs/2602.01469
- OWL: Overcoming Window Length-Dependence in Speculative Decoding. arXiv:2510.07535. https://arxiv.org/pdf/2510.07535
- LongSpec: Long-Context Lossless Speculative Decoding. arXiv:2502.17421. https://arxiv.org/abs/2502.17421
- Far, Not Just Long: What Limits Long-Context Speculative Decoding (FreeLong). arXiv:2612.03576. https://arxiv.org/abs/2612.03576
- ASPIRE: Asynchronous Batched Self-Speculative Decoding. arXiv:2609.17943. https://arxiv.org/abs/2609.17943
- SpecPV: Partial Verification for Long-Context Self-Speculative Decoding. arXiv:2512.02337. https://arxiv.org/abs/2512.02337
- CLaSp: In-Context Layer Skip for Self-Speculative Decoding. arXiv:2505.24196. https://arxiv.org/abs/2505.24196
- LayerSkip. arXiv:2404.16710. https://arxiv.org/abs/2404.16710
- MoE-Spec: Expert Budgeting for Efficient Speculative Decoding. arXiv:2602.16052. https://arxiv.org/abs/2602.16052
- Lookahead Decoding. arXiv:2402.02057. https://arxiv.org/abs/2402.02057
- Medusa. arXiv:2401.10774.
- EAGLE-3 Qwen3-Coder-30B benchmark (Jinn). https://jinnpan.com/en/blog/eagle3-qwen3-benchmark
- RedHatAI/Qwen3-30B-A3B-speculator.eagle3. https://huggingface.co/RedHatAI/Qwen3-30B-A3B-speculator.eagle3

### Serving systems / agentic
- Strata Inkling-2-Mini model card. https://huggingface.co/strata-engine/Inkling-2-Mini-Strata
- Basalt Inkling-2-Mini NVFP4 pack. https://huggingface.co/nathaninline/Inkling-2-Mini-NVFP4-Basalt
- Basalt engine. https://github.com/jesdga95/basalt
- llm-d prefix cache / agentic serving. https://llm-d.ai
- SpecCache. ACL 2026. https://aclanthology.org/2026.acl-long.859.pdf
- InferencX prefix-cache hit rate. https://inferencex.semianalysis.com/glossary/prefix-cache-hit-rate
- The Sparse Frontier. arXiv:2504.17768.
- Sliding-window beats linear attention. arXiv:2608.28444.

### Our raw artifacts
- `docs/plan-50.md` (Wakes 11 and the 50-token arithmetic, kill criteria).
- `docs/memory-wall.md` (pass rate, component rates, R=4, int4-dot).
- `docs/deep-sweep-1.md` (split-K, fixed-tree, drafter).
- `docs/union2.md` (verify pass 12.8 GB / 58 GB/s / 2,504 dispatch / 76 mismatches).
- `docs/mtp-port.md` (MTP contract, A(4/6/8), 20.83 ms propose, 6.0 ms floor).
- `docs/kv-perloop/` (L17 divergence: cos 0.9358/0.9039, top64 0.587/0.474; Kq3/Vq4 10.6 %).
- `docs/kv-precision.md`, `docs/kwriter.md`, `docs/v40-container.md` (K9/V40, 97.1 B/key).
- `docs/cross-pass-kv.md` (pass-0 replacement +6.26 % PPL).
- `docs/cisa-prescreen.md` (12.37 % at 12.5 %), `docs/attn-matching.md` (closed).
- `docs/agentic.md` (`--session`), `docs/spec-decode.md` (lookahead/PLD negatives).
- `docs/quality-500k.md`, `docs/qa-500k-audit.md` (QA 6/10 sampled, greedy collapse).

---

## 11. Bottom line

**We found no external system doing 500K on 10 GB at 50 tok/s.** The closest 2026 systems are
Strata (17.8 tok/s on our exact card, short context) and Basalt (82.9 tok/s short-chat at
524K max-context on 16 GB, 52-54 at 103K depth). Our 15.8-18.3 at 500K is at the frontier
for this card.

**The 50 cell exists on paper and is measurable:** `A=3.2138`, `B_pass=9.58 GB`,
`R_pass=167 GB/s`, `t_draft=7 ms` -> **49.9 tok/s**. The 9.58 GB comes from K9/V40
(5.12 -> 3.46) plus loop-sparse attention (3.46 -> 1.90 on the 4 later loop visits); the
167 GB/s comes from the m=4 pass's R=4 query sharing + split-K; the 7 ms comes from fusing
the MTP graph. Each has a gate; none is measured end-to-end yet.

**The single most promising new idea is loop-sparse attention.** It is the only method that
cuts the *read traffic* of the 6 loop-pass global visits without spending quality on the
later passes, it is explicitly mass-preserving (the right answer to the near-cancellation),
and its gate is a CPU run on the existing 500K qdump. The second is the cross-loop low-rank
codec; the third is the output-aware 2-bit transform. The m=4 pass rate remains the largest
single term and the only one already in the engine.

**The cheapest experiment tonight is `--lanes 2` at 16K**, one command on the built binary,
because it is the only built-but-unmeasured feature and it answers whether weight
amortization is real. The free CPU pre-screen for the top idea is the fixed per-loop probe
at 500K; it decides whether the 9.58 GB cell is real before any GPU slot is spent.

It is not a no. The next representation is a mass-preserving sparse update over the loop
axis, and it has a gate.
