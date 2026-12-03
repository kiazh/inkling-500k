# Inkling 500K — what worked, what didn't

Review brief, 2026-12-04. Everything here is from committed raw artifacts in this repo.
Tags: **[M]** measured, **[P]** projected, **[A]** arithmetic. No projections are presented as
measurements.

## 0. The setup

- **Box:** RX 6700 10 GB (320 GB/s VRAM), i7-8700 (6c/12t), 16 GB DDR4 (~45 GB/s), Windows,
  Rust + Vulkan (ash), no CUDA.
- **Model:** Inkling-2-Mini, 26B MoE / 5.4B active, IQ2_XXS 2.06 bpw. **No RoPE**
  (`rope.dimension_count = 0`); context declared 1,048,576; loop layers 6–18 run 3× (48 visits);
  8/128 experts; `qk_clip 22.627`; relative bias extent 1024; `tau = 1 + 0.1·ln(max(1,(pos+1)/8192))`;
  final logit softcap 30.
- **Engine:** custom GGUF loader, q4 KV block-32 (80 B/key/head), expert bank = 3.56 GB pinned +
  26 tail slots/layer (1.54 GB) + 4.00 GB host store; sampled expert plan; ~2,900 dispatches and
  1,419 barriers per token.
- **Gates:** 16K QA `fixtures/qa-gt16k.json` via `scripts/qa-groundtruth.py` (fixed seed;
  reference 9/10, best observed 10/10 two-pass); 500K product gate 20Q at 500K (≥18/20).
- **Equation:** `tok/s = 320 GB/s × efficiency / bytes_per_token`.

## 1. Headline numbers

| item | value | tag |
|---|---|---|
| Best 500K token | **56–57 ms p50 / 16.94–17.07 tok/s** | [M] `results/raw/best/combined.*` |
| Bytes/token | 8.35 GB (plan table) / 8.70 GB (combined arm) | [M]/[A] |
| Effective rate | 147–153 GB/s = **46–48% of 320** | [A] |
| 16K token | 43 ms / 18.4 tok/s (fused); 57 ms p50 on the two-pass QA runs | [M]/[P] |
| 16K QA | **10/10** two-pass, default bank, fixed seed; fused 7–8/10; plan reference 9/10 | [M] |
| 500K QA | complete `c30` **6/10**; clean `srv30` 4/20 category-driven; the earlier `srv31`/`srv128` tag loads were chunk-0 images (void) | [M] |
| Context curve | 16K **10/10 on the old q16d1**; the **v2 prefill 16K is 5/10** (q16d2, corruption); 128K old **9/10**; 500K old **6/10** (16K fixture) / **4/20** (20Q), v2 **6/10** (16K fixture) — **equal** | [M] |
| External frontier | 16.9 tok/s at 499K on a 16 GB 4090 laptop (q8 KV, 15 layers in RAM); 333 tok/s at 512K on 2×3090 with spec (48 GB, model fits) | [L] |

## 2. What worked (measured)

| lever | measured effect | evidence |
|---|---|---|
| Combined build: fast FFN control + sampled expert pin + bank plan | **56–57 ms / 17.0 tok/s at 500K**, cold 13.32 MB/tok | `results/raw/best/` |
| Prefill attention v2 | **1.316× at 475K** (59,269 → 45,051 ms), cos 1.0, max_abs 1.7e-6; 1.39× at 16K | `docs/prefill-attn.md`, plan-50 — **but the 16K QA is 5/10 vs the old prefill 10/10** (q16d2 vs q16d1, name corruption); a speed win that is a quality regression until fixed |
| Expert pin, sampled trace | +1.75 ms, **8/8 answers identical** | plan-50 ledger |
| Host store out of VRAM | **+3.73 GB freed** | plan-50 |
| FFN 28-row shape | **+8.3% at 16K**, output-identical | plan-50 |
| Barrier elision | **2,104 → 1,419**, bit-exact per cut | plan-50 |
| Dense GEMV kernels | **1.43–2.76× isolated** | plan-50 |
| V per-head 2.5-bit 40 B (`33233222`) | V-only **3.285–3.304%**; joint **6.831/20.80/41.30** or **6.179/21.20/41.74** (two fits) — all pass the q4 gate | `results/raw/vwriter/`, `results/raw/kwriter/` |
| **K9 97.26 B cell** (K 57.194 + V 40.063) | joint **5.501 / 12.46 / 20.36 / 27.34** vs gate 8.139/21.37/42.99; **3.46 GB at 500K (−1.66 GB)**, ~21.7 tok/s [P] | `docs/k97-container.md`, `scripts/k9_pack.py` |
| Dense V 40 B pack (`33233222`) | V-only **3.2515%**; joint with K q4 **6.1532 / 12.999 / 20.3437 / 41.7514**; **40.0031 B** (vs 40.063 in-memory, +0.0002 mean); patch passes `git apply --check`, shaders compile, both bins type-check | `docs/v40-container.md`, `results/raw/v40/` |
| K9 engine patch (build only) | read path + converter build at O2, **0 errors**; 4 global 16K slots packed at **97.10 B**; CPU verify Keff mean 0.11; **append implemented and verified** (`max |append − converter| = 0.0`, 0 norm mismatches); 16K QA staged, not run | `docs/k9-apply.md`, `results/raw/k9-apply/` |
| V3 48 B container (sparse 819 keys/head) | joint **7.0435 / 21.370 / 45.578** vs q4 8.1395; engine loads finite (`nan=0`) | `results/raw/v3-build/` |
| F16 control GEMV | **0.170 GB**, +0.05% PPL, dot error 8.6e-8, opt-in | `docs/f16-control.md` |
| Q/K cap, bias, tau | **correct** (Q/K cap 22.627, 0 rows over; bias index min(d,1024); tau verified at 9,216) | `docs/qk-cap-audit.md` |
| Bug fixes | early-EOS `tok_s=inf`/invalid JSON fixed; build OOM fixed (O2 profile) | commits `8a7ed31`, `ef6829d` |
| Methodology harvest | 214 new distinct sources, ranked with port verdicts | `docs/methodology-sweep-3.md`, `results/raw/research/sweep3.jsonl` |

## 3. What did not (measured)

| method | bytes / config | result | why it failed |
|---|---|---|---|
| 2-bit scalar KV | 64–104 B/key | oracle K 11.67%, V 10.60%, joint 15.8–17% vs q4 8.139% | rate–distortion bound; no rotation/allocation/codebook closes it |
| 3-bit KV | 120 B/key | 12.2% end-to-end | QA/precision |
| KIVI per-channel | published | worse than per-block axis | axis mismatch |
| Quest page selection | page-level | 12.6% vs our 4.6% | page granularity |
| Attention Matching | 16% union | 14–17%, 3–8× worse than pq88w | needs many more reference queries |
| WHT rotation | q4 | storage error −33% (4.23% vs 5.26%) but **QA 6/10 vs 9/10**; top1−top2 margin −3.2% | flattens attention; MSE is the wrong instrument |
| K 2-bit learned map (best of 15) | 32.9 B | **7.663% vs q4 4.338%**; joint 10.332/44.56/79.02 | top-key ranking on concentrated rows; extra bits don’t remove the bias |
| K variable-rate 48/56/60 B | 48–60 B | means pass (7.22/6.75/6.53), **p99 29.2/28.5/27.3 vs 21.37** | per-key ranking bias; more bits don’t fix |
| 1-bit QJL | 52 B | unbiased (bias +0.04) but σ 7.32 → p99 33–48 | variance too high |
| V 2-bit 32 B | 32 B | V-only 5.973% (better than q4’s 6.153) but joint p99 29.5/worst 45.2 | the K arm’s worst; V-exact floor 44.93 already above the 42.99 gate |
| Sparse KV 22% at 500K | ~1.13 GB read | 16K QA 9/10, but **82 ms / 11.8 tok/s vs 57 ms dense** | selector adds ~25 ms; the engine’s read uses 980 workgroups vs the 21k one-thread-per-row kernel |
| Fused attention | 0.77 GB score plane | 10 ms faster but **7–8/10 vs 9–10/10** | quality regression |
| Fast FFN control | −9 ms | **22/30 vs 24/30** at 16K | quality; opt-in only |
| PTQ route B | 1.921 GB, PPL +3.39% | **fails +3% gate**; engine loads 0/120 attention matmuls | IQ3_S absent; recipe bytes |
| PTQ route C | 1.919 GB, PPL +5.30% | **fails**; 48/120 load (q/k IQ2_S, output IQ3_S) | new kernels needed; PPL |
| Cross-pass KV sharing | 4.66 → 2.35 GB | **+6.26% PPL vs +3%** | later passes read the wrong content |
| P3 seq GEMV | 1-row / 4-row | bit-exact 312/312 but **71/72 ms vs 67** | stream limit; slower |
| Head candidate list | 0.25 → 0.2 GB | rejected on the exactness bound | Cauchy–Schwarz cannot exclude rows |
| k=4 verify pass | 299.3 ms (exact) / 442.8 ms (rows4) | **84.1 µs/dispatch**; 97 argmax mismatches (206 pre-Tp4); 52 ms needs 14.6 µs | dispatch-bound; SWA kernel reassociation; expert rows read 4× |
| 500K dense quality, first measurement | `srv31`/`srv128` tag loads | **the checkpoints were chunk-0 images** (16,384 valid of 499,995; 96.72% zeros): the 0/10, 1/20 and 8/10 measured padding, not context | the tag/header contract; `srv31`/`srv128` void |
| 500K complete `c30` (v2) | 500K, complete | **6/10** (10Q); 3 points below the 9/10 gate; name corruption in the long answer | the retrieval margin vs the q4 noise; the K9/V40 lower-error levers are the next test |
| 500K clean `srv30` | old prefill, complete | **4/20**, category-driven (passes at 3.5K, 200K, 213K, 499.8K; fails at 22K), ±1–2 run swing | not a distance cliff; the q4 softmax is flat (top-1 3.5%, ~130 effective keys) |
| Probe’s 250 GB/s block rate | 80 B padded layout; real bench run | **not admissible**: read_req/windows = 80.0 B (68 useful); the real-layout bench **failed its own validity gate** (cold faster than hot everywhere): R4 L68 23.1–23.2, R1 L68 82.7, L80 R4 23.3 | padding/clock artifact; the bank R4 rate is unmeasured, not proven |

## 4. The measured token ladder (plan-50, 10:35–11:30)

| term | ms | lever | state |
|---|---:|---|---|
| attention (KV 5.12 GB at 228–247 GB/s) | ~24.5 | 97 B KV cell / sparse | 97 B: −1.66 GB, ~−11 ms [P]; sparse speed-negative |
| FFN control | ~12.0 | F16 GEMV (0.170 GB) | +0.05% PPL, opt-in |
| FFN experts | ~10.4 | 860 MB/token at 82 GB/s in-graph | fixed for this model; union only helps m=4 |
| dense / loop | ~11.9 | 140 GB/s plateau | no byte cut |
| barriers | ~7.1 | 1,904 → 1,419 | −0.89 ms for the next 240 |
| copies | ~3.3 | 28 dispatches | 0.16–0.5 ms real |
| head | ~2.0 | 32K candidates | rejected on exactness |

## 5. The two routes to 50

1. **Verify (k=4):** read KV and weights once for 4 tokens. 1.9 GB/token at 250 GB/s =
   **7.6 ms of bytes**; needs a pass **≤52 ms** at 2.59 tokens/pass. Today: 299.3 ms exact
   (84.1 µs/dispatch), 1.46 tokens/pass with the stub drafter. Exactness is now diagnosed
   (SWA kernel reassociation at visit 0; patch B unifies the m=1 SWA kernel, exact by
   construction, −120 dispatches/token). The open mechanisms: expert union (1.37 GB and 288
   GEMVs removed) and the R4 shared-weight GEMV (one weight read for 4 rows).
2. **m=1 bytes:** KV 5.12 → 3.46 GB (97 B cell) and weights 2.811 GB at 250 GB/s (11.2 ms).
   The m=1 token becomes ~46 ms (~21.7 tok/s) [P]; the m=1 ceiling with zero KV is ~25 tok/s
   because the weights + FFN control + dense + barriers remain.
   *Convention note:* the plan's 144 B/key is payload only; the engine's actual q4 row is 160 B
   (with scales), so the combined 97.2 B cell (K9 57.194 + V40 40.003) is **3.11 GB (−2.01)** in
   engine stride, or 3.46 GB under the 144 B convention. The V40 pack alone (K q4 + V40) is
   3.842 GB in engine stride.

**The drafter:** Inco AI DFlash 2 (495M, 4 target-hidden taps, 5 Qwen3 layers, block 8,
selector) exists; vendor 2.59 tok/pass on mlx-dspark; not ported. The stub has A=0.

## 6. Quality

- 16K gate: **10/10** on the exact checkpoint, two-pass, default bank, fixed seed (`q16d1`).
  The plan’s reference is 9/10; the fused arm is 7–8/10 and is off.
- 500K gate: the complete `c30` (v2) scores **6/10**, the 128K `c7` **9/10**, the 16K **10/10 on the old `q16d1`** — but the **current v2 prefill is 5/10 at 16K** (`q16d2`, name corruption). The v2 prefill is a quality regression; its default must revert until fixed.
  The earlier 0/10, 1/20 and 8/10 were **chunk-0 images** (16,384 valid of 499,995; 96.72% zeros)
  and are **void**. The 500K is a 3-point gap, not a collapse: the clean `srv30` 4/20 is
  category-driven (passes at 3.5K, 200K, 213K, 499.8K; fails at 22K); q4 does **not** grow with N
  (5.34% at 500K vs 5.26% at 16K); the 500K softmax is flat (top-1 3.5%, ~130 effective keys, 42%
  of rows with a gap below one q4 error).
- Closed causes: Q/K clip (present, 0 rows over 22.627), relative bias (index min(d,1024), 0 for
  d≥1024 is algebraically identical to the reference’s −sink), tau (present; 16K→500K change is
  18.1% by design).
- Open causes: (1) the **tag/header contract** that silently loaded chunk-0 images — the direct
  bug; (2) q4 KV on the clean `srv30` 4/20 — 5.34% output error on the real 500K layer-23, flat
  softmax (top-1 3.5%, ~130 effective keys, 42% of rows with a gap below one q4 error); (3) the
  complete `c30`/`c7` scores. The external 4090 at 499K uses **q8_0** KV, which this 10 GB box
  cannot fit with the model.

## 7. What I would ask a reviewer

1. **The 4/10 at 500K.** With the Q/K clip, bias and tau verified correct at 16K and 500K, is
   the most likely cause the four-day-old checkpoint, the q4 KV (5.26%/visit, 14.6 flips/head),
   or the model’s effective long-context ability (declared 1M, no RoPE)? What is the cheapest
   discriminating test: fresh prefill (running), q8/f16 KV at 500K, or a stage-write diff against
   llama.cpp at 16K?
2. **The 97.26 B KV cell.** K 48 B base + 9 B 2-bit RaBitQ sketch (top-32 query directions) +
   V 40 B passes every dump term (5.501/12.46/20.36/27.34). The wall is the 27% perpendicular
   residual; 57 B K is the floor. Is this the right representation to port, or is the 112 B
   V-only cell (no sketch, simpler engine) the better product trade?
3. **The verify pass.** 3,560 dispatches at 84.1 µs; 52 ms needs 14.6 µs. Is the union + R4 GEMV
   enough, or is a persistent mega-kernel mandatory? Is 2.59 tok/pass realistic on this model at
   2.06 bpw?
4. **The weight path.** The 68 B bank reads ~135 GB/s cold; an 80 B padded layout measured ~250
   GB/s (17.6% more bytes, 1.85× bandwidth). Is padding the bank a legitimate representation
   change, and what should the real-layout bench gate be?
5. **The m=1 ceiling.** With 2.811 GB of weights at 250 GB/s and ~24.5 ms of KV attention, m=1
   tops out ~21–25 tok/s. Is there a representation that breaks that, or is the verify pass the
   only 50 path on this box?
6. **The q4 KV.** 552/2304 top-1 flips at 16K yet 10/10 QA. At 500K the projected 14.6 flips/head
   may be the retrieval failure. Is a mixed q4-K/q8-V or q5-K worth the bytes, or is the 97 B
   learned cell strictly better?
7. **The sparse read.** The engine’s selector uses 980 workgroups; the measured “one thread per
   selected row” kernel used ~21,000 and was 3.5× faster. Is the 25 ms gap a scheduling fix worth
   doing for the m=1 product, even though the verify path does not need the selector?
8. **The drafter.** DFlash 2 (2.59 tok/pass vendor) vs the stub’s 1.46. What acceptance should we
   demand at 2.06 bpw, and is there a cheaper acceptance source (prompt lookup failed at 1.06×)?
9. **The 500K prefill.** It runs ~2.5 h; the last 16K chunks take 383 s (43 tok/s) because the
   attention is O(n) per chunk. Is there a better chunk schedule/checkpoint decomposition for a
   10 GB box?
10. **The 50 number itself.** The external 4090 laptop does 16.9 tok/s at 499K with q8 KV; the
    2×3090 does 333 with spec because the model fits. Is 50 at 500K on 10 GB achievable by
    representation alone, or does it require the verify pass plus a drafter plus the 97 B KV plus
    the 80 B bank — i.e. all four at once?

## 8. Artifacts

- Plan: `docs/plan-50.md` (authoritative; wake-4 section at the end).
- Log: `docs/autonomous-log.md` (chronological, every result with its raw path).
- KV: `docs/kwriter.md`, `docs/k97-container.md`, `docs/v40-container.md` (pack bit-exact,
  patch not applied), `docs/k9-apply.md` (build + 16K pack; append missing),
  `docs/kv-precision.md`, `docs/kv-sparse-engine.md`, `results/raw/vwriter/`,
  `results/raw/kwriter/`, `results/raw/k97/`, `results/raw/v40/`, `results/raw/k9-apply/`.
- Verify: `docs/spec-exactness.md`, `docs/swa-unify.md`, `docs/spec-kernel/report.md`,
  `results/raw/spec-verify/`, `results/raw/swa-unify/`.
- Weights: `docs/weight-path.md`, `docs/wpath-mlp.md`, `docs/ffn-r4.md`, `docs/f16-control.md`,
  `docs/ptq-routes-bc.md`, `results/raw/wpath/`, `results/raw/ffn-r4/`.
- Quality: `docs/qk-cap-audit.md`, `docs/quality-500k.md`, `results/raw/qk-cap/`,
  `results/raw/quality-500k/`, `results/raw/qa-500k/`.
- Commits (main): `44ae3a2` K9 pack, `f17376c` 97 B cell, `cca6937` Q/K audit, `c3b4218` verify
  merge, `a8acc45` R4 bench, `2aebba7` F16 control, `7a56d1c` combined 17.0 tok/s.
