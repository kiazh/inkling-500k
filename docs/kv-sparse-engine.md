# Sparse KV in the engine: the indirect in-place read wins 3.5x; wired, measured, and the quality gate fails

Status: measured on the RX 6700, 2026-11-30. **Stage 1 (the read) is decided and is a
win. Stage 2 (the selector kernel) is correct against the analyzer and now wired into
`serve-500k` behind `--sel-gpu`. Stage 3's original gate failed (9.1-21.8% at a 13.5%
union, 7/10 QA); section 9 finds the cause and fixes the fit: with a `Sigma_q` fitted on
the *same query regime* the selector is scored against, output error is **4.13-7.00%**
(3.2-5.6x better than the key-covariance fit) and cos passes. The QA gate stays at 7/10
with a different failure set. Raw logs: `results/raw/sel-gpu/`, `results/raw/sel-fit/`.

Frontier this builds on (`docs/refinekv-port.md`): pq88w at f=5% plus one `(k̄,v̄,count)` per
KV head per layer, λ=1.4 — **4.412% output error at an exact union of 11.34%, 18.2 B/key**.
The open question was never quality; it was whether 0.581 GB of scattered rows can be read
fast enough to beat the 5.12 GB dense read. It can.


## 1. The read: indirect in place, not a staging gather

`attn-sparse gather` allocates the true shape (8 KV heads × 500,000 keys × 80 B K + 80 B V),
selects 56,700 rows per head (11.34%), sorts them, and reads them with ~21,000 workgroups.
Every rep rotates the selection by a stride so the 96 MB Infinity Cache cannot serve the
previous rep (the eight global visits are eight different 72.6 MB sets and cannot share it).

| arm (11.34% union, 72.6 MB/visit) | ms/visit | GB/s useful | 8 visits |
|---|---:|---:|---:|
| dense stream of the same 640 MB (calibration) | 2.82 | **227.0** | 22.6 |
| separate K/V planes, 3 sectors/row | 1.22 | 59.6 | 9.8 |
| **interleaved K+V, 160 B rows, 5 sectors** | **0.80** | **90.5** | **6.4** |
| interleaved, one thread per row | 0.78 | 93.0 | 6.2 |
| staging gather (read + write + read-back) | 1.88 | 77.1 r+w | **15.0 - the loser** |

Three findings, in order of consequence:

1. **The old 34 GB/s figure was a latency probe, not a bandwidth.** It was one workgroup
   over 25% contiguous keys. At the real density with real parallelism the read is
   **90 GB/s**, 40% of the card's 227 GB/s stream rate. The gain over dense is **3.5x on
   the read** (22.6 → 6.4 ms for the eight visits).
2. **The staging gather is dead and measured dead.** Read 0.58 GB + write 0.58 GB + read
   it back is 15.0 ms — worse than reading dense. Read the selected rows **in place,
   indirectly inside the attention kernel**. That is also fewer bytes.
3. **K/V interleaving is worth 1.53x.** One key as a 32 B aligned 160 B row (80 B K then
   80 B V) is exactly 5 sectors, 100% used, one DRAM stream. Two separate 80 B planes are
   3 sectors each (96 B fetched for 80 B used) and two streams 320 MB apart: 1.22 → 0.80 ms.
   This is a cache-layout change, and the fused dense kernel already reads K and V of the
   same chunk in one workgroup, so it costs the dense path nothing.

Density sweep, interleaved (the shape of the wall): 100% 137 GB/s, 50% 105, 25% 89,
**11.34% 90**, 5% 261\*. \* the 5% row is a cache artifact — 36 MB fits in the 96 MB
Infinity Cache; the 11.34% set is 72.6 MB and does not.

## 2. The selector: right cost, wrong keys - two bugs, both found and fixed

`attn-sparse sel` scores the pq88w sketch on the GPU: one LUT per query head (2048 entries
from the whitened query), a per-head threshold from a 1/64 subsample found by 26 bisections,
then one scan pass per KV head that scores all three query heads of a KV head from one 8-byte
code and stream-compacts the union into chunk-ordered slots.

| stage (per token, 24 heads, 129K keys) | ms |
|---|---:|
| LUT build (24 heads) | 0.06 |
| thresholds (24 heads, subsample 1/64) | 0.06 |
| scan (8 KV heads x 64 chunks) | 0.07-0.13 |
| **union fraction produced** | **11.48% before, 12.23% after** |

At the true 500K geometry (codes tiled to 516,608 keys, `selb`): **4.31-4.34 ms for 8 layers
(59 GB/s of codes)** in steady state, see the A/B below. The same 32 MB with the streaming
pattern runs at 170-227 GB/s (0.14-0.19 ms). One first-run measurement after a co-tenant job
read 6.26 ms at the same streaming rate (`selb-500k-fixed.log`); it is a cold rather than a
steady-state number and is not used for the table.

**The correctness check failed at 21.1% error. It now passes at 4.217%.** Two separate
defects, both in the kernel, both invisible to the union fraction:

1. **Every token's LUT was built from token 0's query.** `pq_lut.comp` read
   `q[head*128 + c]` from a `[t][24][128]` buffer, and the push constant carried no token
   offset. The 21.3% "all tokens shared one selection buffer" bug fixed earlier had a
   sibling: the *table* was shared. Fixed by `qbase = t*24*128` in the push constant.
   Evidence: with the query forced to token 0, a CPU emulator of the same pipeline gives
   28.8% error and Spearman 0.303 against the analyzer's scores for the same head; with
   `q[t]` it gives Spearman 1.000, top-64 64/64, max score difference 2.9e-6.

2. **The bitmask was written by `subgroupBallot(...).x`, which is only right for a 32-wide
   subgroup.** On this card the compute subgroup is 64 wide, so the ballot's `.x` is the low
   half of the wave: every high word of 32 keys received the *previous* word's mask. That
   keeps the union count (a duplicated word has a similar count) and scrambles the keys; it
   also makes the last chunk emit keys past `n_keys` (e.g. 129083..129087 for a token with
   129083 valid keys, exactly the low word's bits 27..31 re-labelled into the high word).
   That out-of-range signature is what identified it. Fixed by building the mask per
   invocation with `atomicOr(bits[word], 1u << r)` - no subgroup-width assumption. Both
   paths now exist behind a separate `mask` push-constant field: `atomicOr` (default) and a
   width-dispatched ballot that reads `gl_SubgroupSize`; they measure identically (below).

Diagnosis method, now a permanent harness (`rust-engine/src/bin/pq-sim.rs`, CPU only):
`select` emulates LUT -> threshold -> scan and writes a GPSEL file the analyzer consumes;
`verify` compares a real GPU file key by key (after the fix: **0.0087% symmetric
difference**, all threshold-boundary ties); `gpucheck` compares a one-token dump of the
`lut`, `thr`, `cnt` and `sel` buffers stage by stage (`seldbg` in `attn-sparse`). The score
function itself now lives in exactly one place, `rust-engine/src/pqref.rs`, shared by the
analyzer and the emulator, because the defect was two copies of the same math drifting.

| arm (128 tokens x 8 KV heads, 3072 pairs, chunk 200000) | union | out err | cos | margin |
|---|---:|---:|---:|---:|
| analyzer's own exact top-5% (`pq88w`, `FGRID=0.05`) | 11.35% | 4.412% | 0.99865 | 1.743 |
| GPU selector, before the fix (`sel-gpu.bin`) | 11.48% | **21.111%** | 0.96643 | 17.099 |
| GPU selector, after the fix (`sel-gpu-fixed.bin`) | 12.23% | **4.217%** | 0.99875 | 1.703 |

The union moved 11.48% -> 12.23% because the old scan dropped roughly 40% of the keys it
should have selected (the duplicated-word defect). At 160 B/key that is 18.4 -> 19.6 B/key,
still inside the 15%-of-dense budget (24 B/key). Raw logs:
`results/raw/sparse-gpu/analyzer-{before,after}.log`, `verify-fixed.log`,
`gpucheck-fixed.log`, `baseline-f05.log`, `selb-500k-fixed.log`.

**What the fix costs: nothing measurable.** The two correct bitmask paths were alternated
inside one quiet window at the same clock state, both on the real LUT path (`selb`, 8
layers, 256 MB, four alternations): `atomicOr` **4.317-4.338 ms** and the width-dispatched
ballot **4.279-4.337 ms** (59.0-59.8 GB/s), streaming reference 170-227 GB/s
(`results/raw/sparse-gpu/selb-500k-ab.log`). The same 32 MB still streams 3-4x faster, so
the headroom is real, but it is not in the bitmask.

**Correction to the first report of this fix (commit 094753c).** That commit claimed the
correct bitmask cost 1.63x (4.33 vs 2.65 ms) and that a 32-wide subgroup request would
recover ~1.7 ms. Both numbers were wrong: `p.mode` in `pq_scan` is the *no-LUT bench
switch*, and the A/B had varied it, so "ballot" was measuring the synthetic-score path with
no LDS gather at all. With a separate `mask` push-constant field the two correct paths are
equal. A forced 32-wide subgroup was also measured (3.81-6.29 ms across two clock states,
both slower than the 64-wide default) - wave32 halves the bytes in flight, so it is not a
win either. The 2.65 ms figure is withdrawn; it was never a selector.

## 3. pq84w: measured, rejected

Halving the sketch to 4 B/key was the planned way to close the scan gap (2.0 → 1.0 ms).
It does not hold quality:

| sketch | union | out err | cos | margin/dense | p_tail | bytes/key |
|---|---:|---:|---:|---:|---:|---:|
| pq88w (8 bit, 8 B) | 11.35% | **4.412%** | 0.99865 | 1.743 | 0.101 | 18.2 |
| **pq44w (4 bit, 4 B)** | 11.62% | **7.608%** | 0.99490 | **1.868** | 0.115 | 14.2 |
| pq44w | 9.55% | 8.805% | 0.99339 | 2.092 | 0.127 | 12.9 |

-72% worse output error at the same union. Rejected. Note the margin column: the 4-bit
selector looks *better* on decision margin (1.868 vs 1.743) while being much worse on error.

## 4. Decision margin: the instrument works, and it has a measured limitation

The WHT investigation showed reconstruction error is not the gate: WHT reconstructed better
on every metric and lost 3 QA points because it flattened attention. `attn-refine` now reports
attention entropy, top-10 mass, max probability and top1-top2 margin against the dense row of
the same query, next to error and bytes.

| union | out err | cos | margin/dense | with tail item | maxp | top10 | p_tail |
|---:|---:|---:|---:|---:|---:|---:|---:|
| dense (reference) | - | 1.0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| **11.35%** | **4.412%** | 0.99865 | **1.743** | **1.480** | 1.407 | 1.402 | **0.101** |
| 13.35% | 3.898% | 0.99891 | 1.405 | 1.203 | 1.345 | 1.341 | 0.093 |
| 15.11% | 3.518% | 0.99909 | 1.334 | 1.156 | 1.302 | 1.299 | 0.086 |
| 20.84% | 2.580% | 0.99950 | 1.228 | 1.104 | 1.207 | 1.205 | 0.070 |
| 37.02% | 1.216% | 0.99987 | 1.089 | 1.036 | 1.088 | 1.087 | 0.040 |

**Sparse selection sharpens the row instead of flattening it** — the opposite of WHT's
mechanism (maxp 0.1670 → 0.1632, margin −3.2%). Dropping low-weight keys renormalises their
mass onto the winner. Every union tested passes the "lose no more than ~2%" gate easily.

**Limitation, measured:** margin cannot compare *selectors*, only *budgets of one selector*.
pq44w scores a higher margin (1.868) than pq88w (1.743) while being 72% worse on error,
because a worse selector drops more mass and sharpens more. Use margin to tune f; use error
and the QA gate to choose a selector. `p_tail` (10.1% of the answer mass is a mean vector,
not keys) is the sparse path's real perturbation and must be read beside the margin.

## 6. Token arithmetic (projected from measured pieces, not measured end to end)

Bytes per token with the sparse path, from the components that are measured:

| component | GB/token |
|---|---:|
| non-KV path (weights + experts, measured 39.6 ms) | 3.23 |
| sparse KV read (11.34% union, 8 visits) | 0.581 |
| pq88w sketch, 8 global layers x 32 MB | 0.256 |
| **total** | **4.07** |

Dense KV is 5.12 GB, so this is 8.35 → 4.07 GB/token, near the plan's 3.8 GB; the sketch
adds 0.256 GB the plan did not carry. At the measured rates the token is
**39.6 (non-KV) + 11.1 (sparse attention) = 50.7 ms = 19.7 tok/s**, against
20.3 + 39.6 = 59.9 ms = 16.7 tok/s with dense KV. That is **+3.0 tok/s at 500K**.

It is not bandwidth-bound: 4.07 GB in 50.7 ms is an effective 80 GB/s, **25% of peak**, so
the plan's form `tok/s = 320 x efficiency / bytes` only reaches 30-40 ms once the 39.6 ms
non-KV path is attacked. The KV work has taken 8.35 GB down to 4.07 GB; the binding term is
now squarely the non-KV 39.6 ms, exactly as the charter says.

## 7. Where the gates stand

| gate | target | measured | status |
|---|---|---|---|
| output error vs dense | ≤4.5% | **4.217%** (GPU selector, 12.23% union) | pass |
| analyzer's own top-f, same config | - | 4.412% | reference |
| cos vs dense | ≥0.998 | **0.99875** | pass |
| margin vs dense | ≥0.98 | **1.703** | pass |
| p_tail reported | - | 0.097 | pass |
| bytes | ≤15% of 160 B/key | **19.6 B/key (12.23%)** | pass |
| gather bandwidth | ≥150 GB/s | **90 GB/s** | under, but 3.5x better than dense |
| attention term | ≤8 ms | **~10.7 ms** (6.4 read + 4.33 scan) | **not met** |
| QA 16K, budget 32, fixed seed | ≥9/10 | **10/10 on main at 094753c and 04dd2d9** | pass, but not a selector result |

The attention term is 10.7 ms against 20.3-22.5 dense - still **-10 to -12 ms/token** - and
it is 2.7 ms over the gate. The remaining item is the scan's 3-4x gap to the streaming rate
(59 GB/s against 167-220), which the bitmask fix did not change: both correct bitmask paths
measure 4.29-4.32 ms for 8 layers, and a forced 32-wide subgroup is slower, not faster.
The next attack on that gap has to change what the scan reads or how it stages it, not the
mask write.

**QA gate, stated exactly.** `scripts/bisect-qa.ps1` ran `fixtures/qa-gt16k.json`
(`qa-gt16k-serve.tsv`, the same k01..k10 questions) at `--think-budget 32 --seed
11400714819323198485` (0x9e3779b97f4a7c15) on `main` at **094753c: 10/10, no failures**, and
at **04dd2d9: 10/10, no failures** (bisect log 05:38 and 05:46; score files
`results/raw/regression-bisect/main-allold-*-bank16.score.txt`). That is the gate that killed
WHT, and it passes - **but it runs the dense all-old attention path; `serve-500k` has no
selector flag, so this result says nothing about the selector.** The selector's evidence is
the analyzer table above. The step that would let the gate judge the selector is wiring
`sel-gpu` into the serve read path, not another kernel tweak.

For completeness, the same harness on the same fixture reads 9/10 (fail k02) on
`main-allfast` and 7-10/10 across the bisect's branch commits; those are host-model results
and are not attributable to this kernel either way.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-sparse --bin attn-refine --bin pq-sim
.\target\release\attn-sparse.exe gather          # the read: 90 GB/s, 6.4 ms/8 visits
.\target\release\attn-sparse.exe selb            # scan at 500K geometry: 4.33 ms/8 layers
$env:CAPTURE="0"; .\target\release\attn-sparse.exe sel   # stage times, no capture
$env:MODE="ballot"; .\target\release\attn-sparse.exe selb   # A/B the other mask path
# one-token internals (lut/thr/cnt/sel) + the stage-by-stage CPU comparison
.\target\release\attn-sparse.exe seldbg ..\results\raw\sparse-128k-final\dump `
    ..\results\raw\refine\refine-pq88w.bin ..\results\raw\sparse-gpu\dbg-fixed2 58
.\target\release\pq-sim.exe gpucheck ..\results\raw\sparse-128k-final\dump `
    ..\results\raw\refine\refine-pq88w.bin ..\results\raw\sparse-gpu\dbg-fixed2 58 h1
# the selection, then the analyzer's error at that exact union
$env:FRAC="0.055"; .\target\release\attn-sparse.exe sel `
    ..\results\raw\sparse-128k-final\dump ..\results\raw\refine\refine-pq88w.bin `
    ..\results\raw\sparse-gpu\sel-gpu-fixed.bin
$env:PHASE="eval"; $env:THREADS="8"; $env:CHUNKSZ="200000"; $env:LAMBDA="1.4"; $env:ARMS="pq"
$env:FGRID="0"; $env:GPU_SEL="..\results\raw\sparse-gpu\sel-gpu-fixed.bin"; $env:OUTNAME="margin-gpu-after"
.\target\release\attn-refine.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\refine
# CPU-only: emulate the kernel, prove it agrees with the GPU key by key, or write a GPSEL
.\target\release\pq-sim.exe verify ..\results\raw\sparse-128k-final\dump `
    ..\results\raw\refine\refine-pq88w.bin ..\results\raw\sparse-gpu\sel-gpu-fixed.bin h1
.\target\release\pq-sim.exe select ..\results\raw\sparse-128k-final\dump `
    ..\results\raw\refine\refine-pq88w.bin ..\results\raw\sparse-gpu\sel-cpu-h1.bin h1
```


## 8. The wiring: `--sel-gpu` is in the decode graph, and the gate is measured

Added 2026-11-30 07:05. `serve-500k --sel-gpu` (default off) runs attention mode 4 on every
global visit. Per visit, in the token's command buffer:

| stage | kernel | what it does |
|---|---|---|
| sketch (only when the cache grew) | `pq_encode` | q4 K row -> dequant -> `wkey` -> 8 nearest centroids -> 8 B code |
| LUT | `pq_lut` | per query head, 2048 entries from the current query |
| threshold | `pq_thresh_eng` | f-quantile of a 1/stride subsample of the live pool |
| scan | `pq_scan_eng` | union of the 3 query heads per KV head, chunk-ordered slots |
| attention | `attn_sel` | **reads the selected K/V rows in place through the index list** |
| tail | `tail_sel` | one (kbar, vbar, count) per head, exact residual, lambda 1.4 |
| combine | `attn_fused_reduce` | unchanged: selected chunks + forced window + tail + sink |

Design facts that matter:

- **No staging buffer.** `attn_sel` is `attn_fused4` with the dense key range replaced by
  `sel[idx]`; it writes the same (kv, chunk, head, dim) partials, so the reducer is shared.
- **The forced window is a chunk, not a special case.** Keys `[0,4)` and `[n-1024,n)` are
  excluded from the selector's pool and read unconditionally as chunk `n_chunks`; without
  that, a key could appear in both the selection and the forced window and be counted twice.
- **The tail is exact, not a mean over everything.** `attn_sel` accumulates the selected K
  and V row sums while it reads them, so `tail_sel` can use
  `kbar_res = (sum_all - sum_selected)/r` — the same residual the analyzer used — and the
  reducer folds it as an extra (max, sumexp, acc) record. `sum_all` is built once per
  checkpoint by `kv_rowsum`.
- **The engine fits its own codebook.** The measured pq88w used the *query* covariance as
  the whitening metric (`Sigma_q`, `docs/refinekv-port.md`); the engine has no reference-query
  pass, so the shipped fit uses the *key* covariance (`Sigma_k^+1/2` on keys,
  `Sigma_k^-1/2` on the query). Both keep `q_w . k_w = q . k` exactly; only the quantiser's
  residual metric differs. That substitution is measured below and it is expensive.
- `INKLING_SEL_FIT_FILE=<RFQP2>` swaps in the analyzer's fitted codebook for an A/B.

Correctness of the implementation, independent of quality: at 16K and at 500K the kernel's
output matches a CPU recomputation of the same selection, the same scores and the same tail
to **0.000%** (identical cos), and the CPU dense reference matches the dense kernel to
0.000% / cos 1.000000 (`results/raw/sel-gpu/audit-16k-fix3.log`,
`audit-500k-c30.log`). The selected K sums match the exact row sums bit for bit
(`cpu == ktot == sel` in the log). Three bugs were found and fixed getting there: the
per-dim K sum was accumulated only for each lane's own key subset (moved to the V phase,
where all 128 dims of a key are covered once across 64 lanes); the tail read one chunk
count past `n_chunks`; and `vbase` omitted the lane's 32-dim block offset, so lanes 16-63
read block 0 of every V row.

### 8.1 The four gates, measured

500K, checkpoint `c30`, layer 5, one real query (the 128K dump's q, token 0 — `SEL_TOK`
defaults to 0 and the log of every run in this section says token 0; the "token 127" in
the first draft of this heading was wrong), one visit.
"engine fit" is the shipped codebook; "analyzer cb" is the same pipeline with the measured
RFQP2 codebook.

| gate | target | engine fit | analyzer cb | status |
|---|---|---|---|---|
| output error vs dense | <=4.5% | **21.85%** | **9.12%** | **FAIL** |
| cos vs dense | >=0.998 | 0.97733 | 0.99599 | fail |
| margin vs dense | >=0.98 | **1.803** | **1.686** | pass |
| p_tail reported | - | 0.0536 | 0.0594 | pass |
| union (pool / all keys) | <=15% of 160 B | 13.48% / 13.66% | 13.48% / 13.66% | pass |
| QA 16K budget 32, fixed seed | >=9/10 | **7/10** (k07, k08, k10) | - | **FAIL** |

16K, same protocol (checkpoint `q16d1`): engine fit 12.55% / cos 0.99232 / margin 1.933 /
p_tail 0.0718; analyzer cb 11.42% / cos 0.99386 / margin 2.025 / p_tail 0.0732.
QA at 16K, same binary, same seed 11400714819323198485: **dense 10/10, selector 7/10**,
failing k07 (relationship: missing pierre), k08 (relationship: missing lise|liza) and k10
(summary). Raw: `results/raw/sel-gpu/qa-16k-{dense,sel-gpu}.{txt,score.txt}`.

So the selector *sharpens* the row — margin 1.69-2.03x dense, exactly as the analyzer
measured — and still loses the answer, because the mass it does not read is more than the
tail vector can carry at this union. p_tail 0.05-0.07 is the same order the analyzer
reported, which is why the error is the informative number and the margin is not.

### 8.2 Why the engine is 2-5x worse than the analyzer at a similar union

The instrument that explains it is the pq score against the true score, per head, over the
live pool (`SEL_DIAG=1`):

| fit | pq-vs-true Pearson | mass captured by the pq top-f | out err |
|---|---|---|---|
| engine (Sigma_k) | 0.39-0.75 | 0.12-0.84 of the row | 21.85% |
| analyzer cb (Sigma_q) | 0.13-0.74 | 0.11-0.997 | 9.12% |

The whitening metric is worth **2.4x on output error** (21.85 -> 9.12) at an identical union,
so the engine's fit is the first defect and it is fixable: the measured recipe needs the
query covariance, which needs a reference-query pass (the same blocker Attention Matching
has, `docs/plan-50.md` queue item 3). That is the next wiring change, not a kernel change.

What is *not* established: whether a Sigma_q fit in the engine closes the remaining 9.12% to
4.5%. The analyzer's 4.412% was measured on llama.cpp's 128K KV dump with 128 averaged
queries; this audit runs our own q4 caches with one dumped query from a different prefill.
The two numbers are not the same experiment, and no claim is made that they are. The
honest statement is: **the engine's selector at 13.5% union loses 9.1% of the output with
the best codebook we have, and that fails the 4.5% gate.**

**Section 9 answers that open question, and corrects the interpretation above.** The
Sigma_q fit does close the gap — to 4.1-7.0% depending on the query — but only when the
metric is fitted on the *same query regime* as the query being scored. The 9.12% "analyzer
codebook" row above is a matched metric (the analyzer's Sigma_q was fitted on the very dump
the audit query comes from) with a mismatched key corpus (llama's K, not ours); it is not a
ceiling, and our own matched fit beats it on both regimes (4.13% vs 9.12% on the document
query; 4.87% vs 43.26% on an answer query). Read 9.4 before quoting the 2.4x.

### 8.3 The token, flag on and off

500K, checkpoint `srv30`, 64 greedy tokens, same binary, alternating arms, two reps each
(`scripts/sel-token-ab.ps1`):

| arm | p50 | tok/s | cold MB/token | reps |
|---|---:|---:|---:|---|
| dense (reference) | **99 ms** | 9.69-9.71 | 41.90 | 2 |
| `--sel-gpu` | **84 ms** | 11.32-11.33 | 34.17 | 2 |

**-15 ms/token (-15.2%), +1.63 tok/s, -7.7 MB/token of cold traffic.** The absolute 99 ms is
not the plan's 60.1 ms row (different tree, `--no-wht`, score-plane default, machine state);
the A/B is same-binary and alternating, so the delta is the measurement.

The attention term, isolated at 500K on layer 5 (one visit, `run_timed`, best of 3, x8 for
the token's eight global visits): **dense 45.2 ms -> sparse 26.7 ms, -18.5 ms** (5.65 vs
3.34 ms/visit). In-graph the delta is 15 ms, so ~3.5 ms of the isolated gain is not recovered
in the token. Both agree in sign and order with the 6.4 + 4.3 + 0.3 projection; the read is
measured on **separate K/V planes** (60 GB/s), not the 90 GB/s interleaved layout, because
interleaving is a KV write-path change (prefill + append + checkpoint) that this wiring did
not touch.

### 8.4 What the wiring does not do

- It does not interleave K/V. That is the measured 1.53x on the read (60 -> 90 GB/s, ~3.3 ms
  per token) and it needs the prefill and append writers changed, not the sparse kernel.
- It does not fit Sigma_q. See 8.2.
- It does not run the selector for SWA layers (they keep the 1088-key window).
- The 16K context is a hostile regime for this method: the forced recent window is 6.3% of
  the keys and the rows are flatter (maxp 0.13 vs 0.16 at 500K), so the same union reads a
  larger fraction of the bytes than at 500K. At 16K the sparse visit measured **slower** than
  dense (5.76 vs 4.20 ms per eight visits); it is only a win when the context is long enough
  for the union to be a small fraction of the cache.

### 8.5 Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin serve-500k --target-dir target-sel
# four-gate audit at 500K, one visit, no bank (fits beside a co-tenant)
.\target-sel\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c30 --ctx 499995 --no-wht `
  --questions ..\fixtures\qa-gt16k-serve.tsv --bench-sel --sel-frac 0.055 --sel-lambda 1.4
$env:SEL_DIAG="1"      # pq-vs-true correlation and captured mass per head
$env:INKLING_SEL_FIT_FILE="..\results\raw\refine\refine-pq88w.bin"   # codebook A/B
# the 16K gate, selector in the path
.\target-sel\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag q16d1 --ctx 16384 --no-wht `
  --plan ..\fixtures\serve-500k-expert-plan.txt --questions ..\fixtures\qa-gt16k-serve.tsv `
  --decode 320 --think-budget 32 --temp 0.6 --top-p 1.0 --effort high `
  --seed 11400714819323198485 --skip-fast-check --sel-gpu --out qa-sel.txt
python ..\scripts\qa-groundtruth.py --fixture ..\fixtures\qa-gt16k.json --transcript qa-sel.txt
# the token, both arms
pwsh -File ..\scripts\sel-token-ab.ps1 -Repeats 2
```

## 9. The fit: a reference-query pass, Sigma_q, and the thing that actually decides it

Added 2026-11-30 08:20. Section 8.2 named the fit as the defect and asked for the query
covariance. This section measures it, and the answer is more specific than the question:
**a Sigma_q fit is worth 3.2-5.6x on output error, and it is only worth that when the
metric is fitted on the same query regime as the query it will score.** Cross-regime, a
Sigma_q is worse than the key covariance it replaced. That is the mechanism behind the
2.4x "codebook swap", and it is why a single fit cannot serve both document reading and
answer generation.

### 9.1 The reference-query pass: dump `dqc` for every global visit

`serve-500k` writes one `dqc` snapshot per global visit when `INKLING_QDUMP=<file>` is set.
`dqc` is rewritten by every visit, so each visit's 24x128 query is copied into its own slot
inside the token's command buffer (`QueryDump`), downloaded after the token completes, and
appended to a QDMP1 file:

```
"QDMP1\0\0\0", u32 n_slots, u32 nh, u32 hd, u32 n_tok, n_slots x u32 layer,
n_tok x n_slots x nh x hd f32        # [token][visit][head][dim]
```

The slot list is visit-indexed, not layer-indexed: the model visits layer 5 once and the
shared layers 11/17 three times each in one token, and each pass has its own hidden state,
so all eight global visits are real and distinct queries. The pass costs 96 KB of copy +
download per token (~65 ms/token here, so dump runs are not speed measurements); a dense or
sparse attention path can carry it, no selector is needed.

**The 500K run** (`results/raw/sel-fit/qdump-500k.log`): checkpoint `c30`, `qa-gt20.tsv`
(twenty questions disjoint from the k01-k10 gate), decode 320, temp 0.6, fixed seed.

| quantity | value |
|---|---|
| tokens captured | **6,549** |
| global visits per token | 8 (layers 5, 11 x3, 17 x3, 23) |
| rows per KV head, layer 5 | **19,647** (3 query heads x 6,549) |
| rows per KV head, layers 11/17 | **58,941** (3 x 3 x 6,549) |
| n / t, distinct tokens | 6,549 / 499,995 = **1.31%** |
| n / t, query rows, layer 5 | 19,647 / 499,995 = **3.93%** |
| file | 643.8 MB, 8 slots x 24 x 128 |

A second pass at 16K (`qdump-16k-q16d1.bin`, checkpoint `q16d1`, same 20 questions, decode
160) captured **3,863 tokens = 11,589 rows per KV head** for layer 5. It is the QA gate's
own regime and it is used for the gate's fit.

### 9.2 The spectrum: strongly anisotropic, so the whitening is a real mechanism

Eigenvalues of `Sigma_q[kv] = E[q q^T]` per KV head, layer 5, 500K, after the 1e-4 lmax clip
(`results/raw/sel-fit/audit-sigmaq/c30-499995-L5-q.qspec.csv`; the 16K fit prints the same
shape):

| kv | trace | lmax | lmin(eff) | cond | top1 % | top10 % | diag max/min |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 219.96 | 103.1 | 0.1429 | 721 | 46.9 | 63.5 | 128.5 |
| 1 | 250.74 | 57.42 | 0.1071 | 536 | 22.9 | 43.9 | 61.2 |
| 2 | 135.20 | 43.55 | 0.0873 | 499 | 32.2 | 55.4 | 16.8 |
| 3 | 510.59 | 274.9 | 0.2618 | 1050 | 53.8 | 82.5 | 368.7 |
| 4 | 290.25 | 139.6 | 0.2711 | 515 | 48.1 | 68.2 | 67.3 |
| 5 | 122.69 | 38.25 | 0.0341 | 1124 | 31.2 | 55.3 | 76.9 |
| 6 | 301.86 | 127.9 | 0.3188 | 401 | 42.4 | 64.4 | 82.2 |
| 7 | 133.00 | 22.54 | 0.0974 | 231 | 16.9 | 39.7 | 10.9 |

The spectrum is **not near-isotropic**: one direction carries 17-54% of the trace, the top
ten carry 40-83%, condition numbers are 231-1124 and the diagonal spans 11-369x. So the
whitening is not a no-op and the "if it is near-isotropic the whitening cannot be the whole
story" escape hatch does not apply here. The 128K dump's own fit has the same character
(lmax 164.2, cond 3054, top10 67.9%), reproduced independently by
`scripts/qdump-check.py` from the raw dump.

### 9.3 The audit at matched union, and the regime matrix

The union is an output of the threshold, so all comparisons below are at a swept `--sel-frac`
and the pairs quoted are at the closest union. One visit, layer 5, dense two-pass reference,
cos/margin/p_tail from `--bench-sel` with `SEL_DIAG=1`. `Sigma_k` is the old engine fit,
`Sigma_q(A)` is the 500K answer-regime fit, `Sigma_q(D)` is a fit on the 128K dump's 128
document queries through the same code path (`scripts/mk-qdump.py`), `anacb` is RFQP2.

**Query = a 500K answer token** (`qdump-500k-c30` token 3000, our own basis and regime):

| fit | union | out err | cos | margin | p_tail |
|---|---:|---:|---:|---:|---:|
| `Sigma_k` (before) | 12.52% | **27.13%** | 0.96559 | 1.979 | 0.1187 |
| **`Sigma_q(A)` (after)** | 12.12% | **4.87%** | **0.99890** | 1.645 | 0.0918 |
| `Sigma_q(D)` | 12.52% | 28.61% | 0.96123 | 2.066 | 0.1225 |
| `anacb` | 12.70% | 43.26% | 0.91028 | 2.266 | 0.1688 |

**Query = the 128K dump's document query** (token 0, the audit's original protocol):

| fit | union | out err | cos | margin | p_tail |
|---|---:|---:|---:|---:|---:|
| `Sigma_k` | 13.48% | 21.85% | 0.97733 | 1.803 | 0.0536 |
| `Sigma_q(A)` | 14.00% | 23.88% | 0.97175 | 1.399 | 0.0497 |
| **`Sigma_q(D)` (matched)** | 13.37% | **4.13%** | **0.99918** | 1.465 | 0.0446 |
| `anacb` | 12.69% | 9.12% | 0.99599 | 1.686 | 0.0594 |

The diagonal is the result. Off-diagonal, a Sigma_q fitted on the other regime is as bad as
or worse than the key covariance (23.9%, 28.6%), which is the deployment hazard: **the fit
is only as good as its calibration regime.** It is not a single-query accident — three
answer tokens at 500K, `--sel-frac 0.055`:

| answer query | `Sigma_k` | `Sigma_q(A)` | ratio |
|---|---:|---:|---:|
| token 1500 | 8.46% @13.10% | **4.37%** @12.07% | 1.9x |
| token 3000 | 27.13% @12.52% | **4.87%** @12.12% | 5.6x |
| token 4000 | 16.12% @13.55% | **7.00%** @12.85% | 2.3x |
| mean | 17.24% | **5.41%** | 3.2x |

`Sigma_q` is both better and far more stable across queries (range 2.6 points vs 18.7).
Against the 4.5% gate: **2 of 4 matched queries pass (4.13, 4.37), 2 miss (4.87, 7.00)**.
That is the honest after-number; it is not "the gate passes".

**16K** (checkpoint `q16d1`, `--sel-frac 0.055`, query from the 16K answer dump token 800):

| fit | union (pool / all) | out err | cos | margin | p_tail |
|---|---|---:|---:|---:|---:|
| `Sigma_k` | 13.67% / 19.09% | 9.68% | 0.99559 | 2.089 | 0.1196 |
| **`Sigma_q(A,16K)`** | 12.01% / 17.53% | **5.48%** | **0.99862** | 1.850 | 0.1030 |
| `anacb` | 12.81% / 18.28% | 28.04% | 0.96207 | 3.118 | 0.1925 |

At 16K the selector reads a much larger fraction of the keys (17.5% of all keys incl. the
forced window), the rows are flatter, and the same fit change buys 1.8x instead of 3-5x.

### 9.4 What the analyzer codebook's 9.12% actually was, and why 4.13 beats it

`anacb` is the same kernel, union and query with RFQP2 swapped in. It is **9.12% on the
document query and 43.26% on the answer query**. Its Sigma_q was fitted on the same 128K
dump the document query comes from; that is a matched metric. Its codebook, however, was
trained on llama.cpp's K, not the q4 cache this kernel scores. So:

- the "2.4x from the codebook" in 8.2 was **the metric's regime match**, not a better
  codebook. Our own fit, on our own K, with a matched metric, is **2.2x better than anacb**
  on the document query (4.13 vs 9.12) and **8.9x better** on an answer query (4.87 vs
  43.26).
- the residual advantage of fitting on your own K (2.2x) is measured here for the first
  time; it is a second, independent reason the engine must fit its own codebook.
- 9.12% is therefore **not a ceiling** and 4.5% is not out of reach: 4.13% is below both,
  and 4.87% is within 0.4 points of the gate.

Why the two Sigma_q estimates are near-orthogonal is measured, not assumed
(`scripts/qmetric-cmp.py`, trace-normalised Hilbert-Schmidt inner product of the two
metrics):

| pair | HS |
|---|---|
| 16K answer L5 vs 500K answer L5 (same regime, different doc and ctx) | **0.96-0.996** |
| 500K answer L5 vs 500K answer L11 (same dump, different layer) | 0.02-0.12 |
| 128K document L5 vs 500K answer L5 (same layer, different regime) | **0.03-0.16** |
| 128K document L5 vs our L11 / L17 / L23 | 0.02-0.08 |

Same regime, different document and a 30x context difference: the metric is the same
operator (0.96). Different regime at the same layer: as orthogonal as two different layers
(0.03-0.16), and it does not match any of our other global layers either, so it is not a
layer-index mix-up. Within a layer, at this model, **the query covariance is a property of
what the token is doing, not of the document**: document-reading and answer-generation
occupy nearly disjoint query subspaces. That is the whole finding compressed to one line.

### 9.5 The QA gate, same binary, same seed, failure set reported

16K, `q16d1`, budget 32, decode 320, temp 0.6, top-p 1.0, seed `11400714819323198485`
(0x9e3779b97f4a7c15), one binary, three arms:

| arm | score | failure set |
|---|---:|---|
| dense | **10/10** | - |
| `--sel-gpu`, `Sigma_k` (before) | **7/10** | k07, k08, k10 |
| `--sel-gpu`, `Sigma_q(A,16K)` (after) | **7/10** | **k01, k02, k07** |

The count does not move and the set does. That is the honest result and it is not
surprising: ten questions cannot resolve one question (the 3-seed experiment in
`docs/regression-bisect.md` has the same build swinging 7-10/10 across seeds). What the
selector's own instrument says is that its 16K output error halved (9.68 -> 5.48%) and its
cos now passes (0.99862). The gate needs the 3-seed protocol to say whether that is worth
a point; a single fixed-seed 7/10 is not evidence either way.

Two caveats stated plainly: the 16K geometry is hostile to this method (17.5% of all keys
read, forced window 6.3% of the cache), and the QA path also scores the question tokens,
which are a third regime the fit does not cover. The 500K decode path is where the fit
change pays.

### 9.6 What ships, what does not, and the next gate

- **The Sigma_q fit is a real 3.2-5.6x on the selector's output error and it is in the
  engine** (`INKLING_SEL_QDUMP` selects it; SLFIT2 records the metric so a Sigma_k cache
  can never be loaded as a Sigma_q fit). `--sel-gpu` stays off by default because the QA
  gate is unmoved.
- **A single Sigma_q is not deployable as-is.** It is excellent on the regime it was fitted
  on and worse than the old default on the other. The next gate is a **mixture metric**
  `Sigma = a Sigma_q(document) + (1-a) Sigma_q(answer)` (or a per-visit choice, since the
  visit index is known), audited on both query regimes at matched union, then the 3-seed
  QA protocol. The data for both halves already exists; the fit code takes a metric, so the
  mixture is a linear combination before the eigendecomposition, not a new kernel.
- **The reference-query pass is cheap and belongs to checkpoint build**, not to the token:
  6,549 tokens at 500K produced a 644 MB dump once, and the fit takes seconds.
- **The interleaved K/V read is untouched and remains the pure speed win** (60 -> 90 GB/s,
  ~3.3 ms/token, no quality gate). The fit work did not need it and did not block it.

### 9.7 Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin serve-500k --target-dir target-sel
# 1. reference-query pass (dense or sparse path; the selector is not needed)
$env:INKLING_QDUMP='..\results\raw\sel-fit\qdump-500k-c30.bin'
.\target-sel\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c30 --ctx 499995 --no-wht `
  --plan ..\fixtures\serve-500k-expert-plan.txt --questions ..\fixtures\qa-gt20.tsv `
  --decode 320 --think-budget 32 --temp 0.6 --top-p 1.0 --effort high `
  --seed 11400714819323198485 --skip-fast-check --out ..\results\raw\sel-fit\qdump-500k.run.txt
# 2. the audit, matched-union sweep: sigmak / sigmaq / anacb (scripts\sel-sigmaq-audit.ps1)
pwsh -File ..\scripts\sel-sigmaq-audit.ps1
# 3. the query-regime matrix: score a 500K answer query instead of the dump's document query
python ..\scripts\qdump-token.py ..\results\raw\sel-fit\qdump-500k-c30.bin 5 3000 `
  ..\results\raw\sel-fit\q500k-answer\q.bin
$env:SEL_DUMP='..\results\raw\sel-fit\q500k-answer'; $env:SEL_TOK='0'; $env:SEL_DIAG='1'
$env:INKLING_SEL_QDUMP='..\results\raw\sel-fit\qdump-500k-c30.bin'
.\target-sel\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c30 --ctx 499995 --no-wht `
  --questions ..\fixtures\qa-gt16k-serve.tsv --bench-sel --sel-frac 0.055 --sel-lambda 1.4 `
  --sel-fit-cache ..\results\raw\sel-fit\audit-ans --sel-refit
# 4. the QA gate, both fits, same seed (scripts\sel-sigmaq-qa.ps1)
pwsh -File ..\scripts\sel-sigmaq-qa.ps1
# 5. independent checks, no GPU
python ..\scripts\qdump-check.py ..\results\raw\sel-fit\qdump-128k-l5.bin 5 --eig
python ..\scripts\qmetric-cmp.py ..\results\raw\sel-fit\qdump-16k-q16d1.bin 5 `
  ..\results\raw\sel-fit\qdump-500k-c30.bin 5
```

Raw: `results/raw/sel-fit/{qdump-500k.log,qdump-16k.log,audit-sigmaq,c30-499995-L5-q.qspec.csv}`,
`results/raw/sel-gpu/sigmaq-audit-driver.log`, `sigmaq-{f0050..f0070}.{log}`, `ans-*.log`,
`sigmaq-q128-*.log`, `16k-*.log`, `qa-16k-{dense,sel-sigmak,sel-sigmaq}.*`,
`results/raw/sel-gpu/sigmaq-qa-driver.log`.
