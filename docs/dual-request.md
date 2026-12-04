# Weight-amortized multi-request decode (`--lanes N`)

Date: 2026-12-04. Status: **implemented and measured at 128K; both gates RED.**
Two independent sequences decoded in lockstep against one resident expert bank do
**not** amortize the weight read in this engine: aggregate **0.98x** solo (gate 1.5x),
and the two lanes are **not** bit-identical (first divergence at step 0).
The measured saving from sharing the weight read is **1.8% of the second lane's token**.
The term that blocks it is **dispatch/barrier latency, not bytes**.

Labels: [M] measured, [P] projected, [A] arithmetic.

## 1. What was built

`serve-500k --lanes N --lane-steps S [--lane-interleave] [--lane-check]`, one GPU job,
one command buffer per lockstep pass (`rust-engine/src/bin/serve-500k.rs`,
`Lane` / `build_lane` / `record_token_lanes` / `lane_bench`; driver `scripts/dual-run.ps1`).

- Each lane owns its own `Chain`: KV caches, conv history, all activation planes, its own
  `VisitPipes`, `Attn2` scratch, `p_fast/p_comb`, head scratch and logits readback.
- The **expert bank is shared** (5.1/3.0 GB resident: pinned slots + host store + tail).
- `--lane-interleave` records visit v of every lane back to back (`v0,lane0; v0,lane1; …`)
  so one weight page is read once and hit for the other lane out of the 96 MB Infinity
  Cache; the default records each lane's whole token in turn.
- The m=1 kernels are untouched. A lane's dispatch sequence is exactly the single-sequence
  token, so bit-identity is expected *by construction*; the L2/DRAM sharing is the only
  intended cross-lane effect.
- VRAM: the dense + head weights are **not** aliased (they live inside `Chain`), so lane
  1..N re-upload 1.48 GB each (16K) / 1.71 GB (128K) plus its KV. Aliasing them is a
  separate refactor and is not needed to answer the amortization question.

## 2. Same-window measurement (c7, 131072, temp 0, greedy, BANK 3.0 / TAIL 8)

One session, card otherwise idle, same binary, 32 steps per arm [M]:

| arm | p50 | per-lane | aggregate | ratio |
|---|---:|---:|---:|---:|
| solo, 1 lane | **139.51 ms** | 139.51 ms | **7.17 tok/s** | 1.00x |
| 2 lanes, visit-interleaved | **284.03 ms** | 142.02 ms | **7.04 tok/s** | **0.98x** |
| 2 lanes, lane-sequential (TAIL 16) | 295.30 ms | 147.65 ms | 6.77 tok/s | 0.95x |

Solo control for the sequential row is 139.78 ms with the same TAIL 16 bank [M].
Dispatch count is unchanged per lane (**2,792/token**; 178,688 for the 2-lane 32-step run),
i.e. the second lane buys **no** dispatch reduction — as designed for this first arm.

The whole amortization the cache can deliver is visible as the per-lane latency delta:
**144.52 ms marginal for lane 1 − 142.02 ms observed = 2.51 ms saved = 1.8%** of the
second lane's token. Handing the same weight page to a second sequence one dispatch later
is worth 1.8%; the other 98.2% is per-dispatch latency that the second lane repeats.

## 3. Gate (a): bit-identity — RED

| lane | first logit-hash diff | first token diff | dual vs solo token |
|---|---:|---:|---:|
| lane 0 | step **0** | step **6** | 220 vs 152468 |
| lane 1 | step **0** | step **0** | 220 vs 150354 |

Tokens 0..5 of lane 0 are identical to solo (150354,149879,149876,177966,6,82) and then
diverge; lane 1 diverges on its very first token. The logits already differ at step 0 for
both lanes.

Localization: the m=1 solo path is **invariant to the bank's dynamic state** — TAIL 8 and
TAIL 16 give the identical step-0 logits hash `1741ce4ac8a8592d` [M], so the static weight
bytes and the gather are exact. The only mutable state shared by the two lanes is the
per-layer `LayerBank` slot bookkeeping (`map`, `age`, `se`, `slots`, `miss`, `off_gu/off_dn`)
and the per-lane `clock` handed to `slot_lookup` (`1 + step*64 + vi + lane*4096`). Lane 0,
which runs first in every visit, survives six tokens; lane 1, which always runs after lane
0's lookups have aged the shared LRU, is wrong immediately. That is the signature of a
cross-lane hit/miss misclassification (a `map[e]` that still points at a slot whose expert
was reassigned), not of a weight or KV error.

Minimal fix: per-lane slot bookkeeping and per-lane tail slots (share only the pinned
slots + the host store), i.e. `LayerSmall` becomes per-lane and `clock` stays lane-local.
Cost at TAIL 8: +0.47 GB device per lane.

## 4. Gate (b): speed — RED, and the term is named

Bytes per token, per lane [A from the Dec-3 census + the measured 128K checkpoint]:
weights **2.811 GB** + KV **0.672 GB** + ~0.01 GB acts = **3.49 GB/token**.

| | aggregate bytes/s |
|---|---:|
| solo | 3.49 GB / 0.1395 s = **25.0 GB/s** |
| 2 lanes | 6.98 GB / 0.2840 s = **24.6 GB/s** |
| marginal lane 1 | 3.49 GB / 0.1445 s = **24.1 GB/s** |

Aggregate bandwidth does **not** rise when the second lane is added, and neither lane is
near the card's 320 GB/s (or the 135-190 GB/s cold GEMV rate). The token is not
bandwidth-bound: it is **2,792 dispatches and ~1,675 full pipeline barriers per token**
[from the earlier `--count-commands`] at 50 us/dispatch at 128K. Two lanes serialize
behind those barriers, so the second lane costs a second token's latency. Cache-hot weight
pages save 2.5 ms of it (section 2).

The "2 streams at 128K = 203 tok/s aggregate vs 68 single" ceiling [A from a bandwidth-only
model] does not survive contact with this graph: **7.04 tok/s measured**, 29x below it.
The model assumes the weight read is the only term; here it is 3.5% of the token.

Byte crossover, for the record [P]: KV is 5.25 KB/key/sequence (0.672 GB at 128K over 4
global layers) and the weights are 2.811 GB, so KV per sequence only equals the weight
bytes at **ctx ≈ 535K**. Every coding context (16K-128K) is weight-dominated (94% / 79% of
the per-token bytes), so the premise "the weights dominate" is correct — and irrelevant,
because the token is dispatch-bound at every context length. There is no context length at
which cache-level weight sharing turns into 1.5x.

## 5. 4 lanes

Not reached. 2 lanes at 128K already need **6.64 GB device-local + 5.31 GB host-visible =
11.95 GB** of process residency; each extra lane costs ~1.83 GB device-local at 128K, so
4 lanes is ~10.3 GB device-local against a ~9.9 GB heap and ~16 GB total against a WDDM
ceiling that refused allocations at 8.8-9.5 GB in 3 of 6 setup attempts (the successful
attempts landed at 10.6 GB). 4 lanes is arithmetically out at 128K and marginal even at
16K (~8.9 GB device + 5.9 GB host).

## 6. What this means for the product

The operator's 10-20 agents cannot be served by running more sequences through *this*
dispatch structure: each one costs a full token of latency. Concurrency becomes a win only
if the two lanes' dispatches are **merged**, which is a kernel-level change, not a
scheduling one:

1. **rows-2 GEMV groups** — the `*_gemv_rows4` kernels already exist and are documented
   bit-identical per row (`x` as `[rows][k]`, `y` as `[rows][n_out]`). Per visit, the
   {q,k,v,rel,sink,gate}, the 12 control projections and the {o} GEMV are ~1,440 of the
   2,792 dispatches; merging each group across 2 lanes would cut the per-token dispatch
   count per lane nearly in half and read each weight page once.
2. **rows-2 attention K/V decode** — `attn_fast_rows4` already decodes K and V once for
   four queries against one cache; independent sequences need a per-row KV base and
   query position (push-constant array), not a new kernel.
3. **Per-lane bank bookkeeping** (section 3) is a prerequisite for any of it.
4. Barriers must fall with the dispatch count; 1,675 drains per token is the floor that
   makes two lanes 2.1 tokens long.

## 7. Reproduce

```powershell
cd rust-engine
$env:INKLING_BANK_GB='3.0'; $env:INKLING_TAIL_SLOTS='8'
# solo control
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c7 --ctx 131072 `
  --plan ..\fixtures\serve-500k-expert-plan.txt --questions ..\fixtures\serve-500k-questions-1.tsv `
  --decode 32 --temp 0 --think-budget 0 --skip-fast-check --lanes 1 --lane-steps 32 --lane-check
# 2 lanes, visit-interleaved, same prompt both lanes
... --lanes 2 --lane-steps 32 --lane-check --lane-interleave
```

Raw: `results/raw/dual/lane-summary.json`, `s32.err` (solo), `d32i.err` (dual 32),
`i128.err` (dual 8), `lane1.err` (the alloc-failure attempt), `build.log`.
