# Expert pin: built from the routing we serve

Date 2026-11-30. Status: **measured**, with one arm still blocked (clean baseline).
The bank's static pin was built from a 316-token **32K greedy** MCT1 trace
(`results/raw/moe-cache-tune-32k/run-640-0.trace`, transplanted to 24 layers by
`scripts/serve-500k-plan.py`). This document rebuilds it from a trace of **the
routing the served sampler actually produces**. No router change, no quality
cost: the two arms produce identical answer ids on all 8 prompts.

## 1. Instrument: dump the router's top-8 per visit

`serve-500k --trace-routes <file>` copies `acts.dids` (the 8 expert ids the
router chose for a visit) into a host-visible buffer after the router dispatch,
then appends 48 rows per token:

```
<token> <visit> <layer> <pass> <expert0> .. <expert7>
```

The copy is gated by the flag. Runs without `--trace-routes` record no extra
copies or barriers.

Measured trace (the baseline run, old pin):

| item | value |
|---|---|
| checkpoint | `c30`, 499,995 tokens, legacy q4 (`--no-wht`) |
| sampler | temp 0.6, top_p 1.0, engine's 1.1x penalty over the last 64 tokens |
| prompts | 8 (`fixtures/expert-pin-8q.tsv`), 128 decode forwards each |
| forwards traced | 1,273 (1,032 answer-path) |
| selections | 1,955,328 |
| raw trace | `results/raw/expert-pin/baseline-sampled.trace` (2.29 MB) |

The 500K checkpoint was used, not a 16K sibling, because routing depends on the
500K KV state and `c30` loads in seconds. The 16K sibling was used only for the
instrumentation smoke test.

## 2. Offline pin and a bit-exact cache model

`scripts/expert-pin.py`:

1. Scores every `(layer, expert)` by frequency, optionally multiplied by an
   exponential recency weight (`0.5 ** (age / half_life)`), or by the number of
   tail-only misses (the marginal value of pinning).
2. Fills the pin exactly like `build_bank`: `pin_budget = budget -
   TAIL_SLOTS * sum(per_layer_expert_bytes) - 4 MiB`, experts taken in rank
   order while they fit. Order can be raw weight or weight/byte.
3. Replays the trace through a bit-exact model of `slot_lookup.comp`: pinned
   experts hit; an unpinned expert hits if it is in the layer's 26-slot LRU
   tail; a miss takes the least-recently-used tail slot not already taken by an
   earlier id in the same dispatch. Cold bytes use the real per-expert
   `gu+dn` bytes printed by `build_bank`.
4. Writes the plan and a JSON manifest (pinned experts per layer, pin/tail/bank
   bytes, per-expert byte sizes, trace sha256, predictions).

Validation against the GPU on this exact trace:

| arm | simulated hit | measured hit | simulated cold | measured cold |
|---|---:|---:|---:|---:|
| old pin, answer path | 96.80% | 96.95% | 28.85 MB/tok | 27.34 MB/tok |
| new pin, answer path | 98.94% | 98.99% | 10.42 MB/tok | 9.95 MB/tok |

The residual 0.05-0.15 pp / 0.5-1.5 MB is the plan's tie-breaking plus byte
rounding; it is not a byte-accounting error.

## 3. Bank configuration and the host-store bug

The task's bank is 4.75-5.0 GiB with 26-30 tail slots. The shipped run uses
**5.0 GiB / 26 tail slots**:

| item | bytes |
|---|---:|
| pin | 3,828,000,000 (3.828 GB) |
| tail, 26 slots/layer | 1,535,459,328 (1.535 GB) |
| **bank (pin + tail)** | **5,363,459,328 (5.363 GB = 4.995 GiB)** |
| host store (unpinned experts) | 3.73 GB, system RAM |
| per-expert bytes | 1,907,712 .. 3,234,816; sum 59,056,128 |

The first 500K attempts failed with `allocate ... on type 1` even though the
bank math fit. The cause: `Gpu::create_buffer(host=true)` picked the first
`HOST_VISIBLE|HOST_COHERENT` memory type, which on this driver is
**DEVICE_LOCAL** (resizable BAR). The 3.73-4.00 GB "host store" was therefore
inside VRAM: chain 3.70 + bank 5.37 + store 3.73 = 12.8 GB on a 10.72 GB heap.
Preferring a non-device-local heap moves the store to system RAM, as the
`expert_gather` PCIe path was designed for. After that fix the same 5.0 GiB
bank builds and runs at 500K. This is an independent enabler: without it the
500K bank cannot be larger than ~4 GiB.

The host-heap preference is on `master` in `e6f45d3`; the worktree branch
`expert-pin` also carries the 16 MB staging cap (`d89e33b`) and the
`INKLING_TAIL_SLOTS` / per-heap diagnostics (`0c8a2fb`).

## 4. Measured A/B

Same checkpoint, prompts, sampler, 5.0 GiB / 26 tail, one token per forward.
Old pin = `fixtures/serve-500k-expert-plan.txt`; new pin =
`fixtures/serve-500k-sampled-expert-plan.txt` (marginal rule, below).
Answer-path counters (129 forwards/question, 1,032 total):

| arm | hit | misses/tok | cold MB/tok | full-cache cold | p50 ms | p95 ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| old pin, traced | 96.95% | 11.7 | **27.34** | 28.60 | 85.8 | 88.7 | 10.44 |
| new pin, clean | **98.99%** | **3.9** | **9.95** | 11.95 | **84.0** | **85.6** | 10.64 |

- **Cold gate (<= 20 MB/token): PASS.** 9.95 MB/token measured.
- **Token gate (>= 2 ms): FAIL as measured.** p50 delta **1.75 ms**
  (85.8 -> 84.0). The baseline p50 includes the `--trace-routes` copies
  (~48 copies + barriers/token, ~0.2-0.3 ms), so the clean delta is likely
  ~1.5 ms: the byte term is 17.39 MB/token / 12.6 GB/s = **1.38 ms**.
  A clean-baseline repeat was started at 03:42:39 and killed at 03:44:06 when
  another agent claimed the card (`.gpu-owner-bisect`, pid 4324); it produced
  **0 jsonl lines**. The delta above is therefore the traced-baseline delta,
  with that caveat, not a fabricated clean number.
- **Zero-KL check: PASS.** All 8 answer-id arrays are identical between the
  two arms. The pin changes residency, not routing or weights.
- Bank bytes before/after: 5.365 GB vs 5.363 GB (both 5.0 GiB budget; the
  2 MB difference is fill slack). The trade is **which** experts are resident,
  not how many bytes.

Raw: `results/raw/expert-pin/baseline-sampled.{err,out,jsonl,txt}`,
`new-sampled.{err,out,jsonl,txt}`, `ab.json`.

## 5. The ranking rule, out of sample

Fit on the first six prompts, hold out the last two whole prompts
(`q_quote`, `q_theme`; 309 forwards). This cannot leak neighbouring tokens.

| rule | order | held-out hit | held-out cold MB/tok |
|---|---|---:|---:|
| frequency | raw | 98.20% | 16.30 |
| frequency x recency (H=256) | raw | 98.23% | 16.07 |
| frequency | per byte | 98.42% | 15.21 |
| frequency x recency | per byte | 98.42% | 15.28 |
| marginal (tail-miss count) | raw | **98.51%** | **14.66** |
| marginal | per byte | 98.45% | 15.87 |

The shipped plan is **marginal, raw order**. It is still a frequency ranking
(the count of visits that miss the tail), corrected for the fact that a hot
expert already in the 26-slot tail has little marginal value. For cold bytes,
value per pin byte is the miss count itself, which is why raw beats per-byte
on this objective.

## 6. Does the bank cover sampled routing? Yes.

Budget sweep, same fitted rule, held-out prompts, 26 tail slots:

| bank GiB | pin GB | held-out hit | cold MB/tok |
|---:|---:|---:|---:|
| **4.75** | 3.56 | **98.09%** | **18.64** |
| 5.00 | 3.83 | 98.51% | 14.66 |
| 5.25 | 4.10 | 98.84% | 11.34 |
| 5.50 | 4.37 | 99.08% | 9.03 |
| 6.00 | 4.90 | 99.43% | 5.58 |
| 6.50 | 5.44 | 99.64% | 3.52 |
| 7.00 | 5.98 | 99.80% | 2.00 |
| 8.00 | 6.85 | 99.96% | 0.38 |

**98% at sampling is reached at 4.75 GiB**, the bottom of the allowed range;
no extra VRAM is required for the coverage goal. More VRAM still buys cold
bytes (5.25 GiB: -3.3 MB/token, -0.26 ms; 6.0 GiB: -9.4 MB, -0.75 ms) with
diminishing returns. This is not an entropy wall: the sampled routing is
covered by the bank at its current size.

## 7. Why the 3.5 ms premise did not reproduce

`docs/ports-flint.md` measured 60.7 MB/token at 93.3% on a **4 GiB bank with
16 tail slots** (and at temp 0.7/0.9). The current tree is **5.0 GiB with 26
tail slots**: the old pin already reaches 96.95% / 27.34 MB/token before any
recalibration. Growing the bank took most of the mismatch term. The remaining
pin win is 17.4 MB/token = **1.38 ms by bytes, 1.75 ms by p50** (baseline arm
still carries trace instrumentation), not 3.5 ms. The 2 ms token gate is not
met at this bank size. The cold gate and the 98% coverage gate are met.

This is a statement about this bank at these bytes, not a ceiling. The levers
that would move the token further are the ones already on the board: more bank
VRAM when Attention Matching frees KV (section 6 quantifies it), or a
recalibration at the smaller 4 GiB bank where the mismatch term is larger.

## 8. Greedy arm

Not measured. A greedy routing trace (`--temp 0`, same 8 prompts) is the next
run; without it the builder cannot predict greedy for this model. The old
docs' 98.2-98.8% / 11.0-16.6 MB/token are the old pin at greedy, not the new
pin. Do not read them as the new pin's greedy result.

## 9. Reproduction

Trace + baseline (old pin):

```powershell
cd wt-expert-pin\rust-engine
$env:INKLING_BANK_GB = '5.36870912'   # 5.0 GiB, decimal GB
$env:INKLING_STAGING_MB = '16'
.\target\release\serve-500k.exe ..\..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\..\results\raw\prefill-chain --ckpt-tag c30 --ctx 499995 `
  --plan ..\..\fixtures\serve-500k-expert-plan.txt `
  --questions ..\..\fixtures\expert-pin-8q.tsv --decode 128 `
  --temp 0.6 --top-p 1.0 --think-budget 0 --no-wht --skip-fast-check `
  --trace-routes ..\..\results\raw\expert-pin\baseline-sampled.trace ...
```

Pin + manifest:

```powershell
python scripts\expert-pin.py `
  --trace results\raw\expert-pin\baseline-sampled.trace `
  --per-bytes-log results\raw\expert-pin\baseline-sampled.err `
  --old-plan fixtures\serve-500k-expert-plan.txt `
  --bank-gib 5.0 --tail 26 --holdout-q 2 `
  --mode marginal --order raw `
  --out-plan fixtures\serve-500k-sampled-expert-plan.txt `
  --out-json results\raw\expert-pin\manifest.json `
  --sweep --sweep-holdout
```

New arm: same command with `--plan fixtures\serve-500k-sampled-expert-plan.txt`
and no `--trace-routes`. The queued clean-baseline / greedy arms and the exact
`--temp 0` trace command are in `docs/autonomous-log.md`.

## 10. Honesty notes

- The measured new arm is **in-sample** for residency: the pin was built from
  the same 8 prompts it is measured on. The unbiased number is the held-out
  last-two-prompts result (98.51% / 14.66 MB/token). Both are reported.
- The baseline arm was recorded with `--trace-routes`, the new arm without it.
  The p50 comparison therefore includes ~0.2-0.3 ms of baseline-only
  instrumentation; the byte term (1.38 ms) is the clean causal estimate.
- The 500K checkpoint is legacy q4 (`--no-wht`). The WHT 500K checkpoint does
  not exist yet; routing was not measured under WHT at 500K.
- The simulator's old-plan cold differs from the measured counter by 1.5
  MB/token (5.5%); it is used for comparisons, not to claim the absolute
  measured number.
- One card, several agents: the first successful 500K run required moving the
  expert host store out of VRAM. A later build_bank of our own wedged at 4/24
  layers with no co-tenant and was stopped (pid 2568, restartable); the fresh
  run completed. The merged-tree quality run (pid 11688) was never disturbed.
  The clean-baseline repeat was killed by the `wt-bisect` claim (`.gpu-owner-
  bisect`, pid 4324, 03:44:13) after 0 jsonl lines; that is why the A/B uses the
  traced baseline.
