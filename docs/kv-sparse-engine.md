# Sparse KV in the engine: the indirect in-place read wins 3.5x; wired, measured, and the quality gate fails

Status: measured on the RX 6700, 2026-11-30. **Stage 1 (the read) is decided and is a
win. Stage 2 (the selector kernel) is correct against the analyzer and now wired into
`serve-500k` behind `--sel-gpu`. Stage 3's original gate failed (9.1-21.8% at a 13.5%
union, 7/10 QA); section 9 finds the cause and fixes the fit: with a `Sigma_q` fitted on
the *same query regime* the selector is scored against, output error is **4.13-7.00%**
(3.2-5.6x better than the key-covariance fit) and cos passes. The QA gate stays at 7/10
with a different failure set. Raw logs: `results/raw/sel-gpu/`, `results/raw/sel-fit/`.

**Section 10 corrects the summary numbers in the paragraph above.** The 4.13% doc
error and the 4.37-7.00% answer errors were fitted on the same tokens they were
audited on (in-sample for the audited token). On a disjoint holdout the doc query
is **7.61%** and the answer queries are **4.40/5.03/6.92%**; the full mixture
curve is 5.88-15.51% mean and **no alpha passes the 4.5% gate**. The 3-seed QA
gate is measured nowhere yet: the GPU was held by a co-tenant (section 10.6).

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

## 10. The regime mixture, the question-prefill correction, and a blocked QA gate

Added 2026-11-30 10:40. Section 9 ended with a deployment hazard and a proposed
mixture. This section measures the mixture, finds that a large part of the
"answer" calibration set was not answer generation, and reports the gate that
could not be run because a co-tenant held the GPU. **The QA gate has no result
in this section.** That is a block, not a pass or a fail.

### 10.1 What was built

`serve-500k` now accepts both reference-query dumps and forms

```
Sigma_mix(alpha) = alpha * Sigma_q(doc) + (1 - alpha) * Sigma_q(answer)
```

before the eigendecomposition (`INKLING_SEL_QDUMP_DOC` + `INKLING_SEL_QDUMP` +
`INKLING_SEL_ALPHA`, default 0.5). The fit cache suffix records alpha
(`-mix{:04}`), so two alphas cannot share a codebook. One guard was added: a
layer with no document rows must not take `alpha * 0` at the doc endpoint,
because a zero metric clips to 1e-12 and the whitening blows up. Such a layer
keeps the answer metric. That matters for L11/17/23, since the document dump is
L5 only.

The binary was rebuilt at `-C opt-level=2`: the opt-level=3 build died in
rustc with `rustc-LLVM ERROR: out of memory` on this 15.9 GB box
(`results/raw/sel-gpu/build-mixture*.log`). Quality does not depend on the
optimisation level; timing from this binary does, and is not used below.

### 10.2 Correction: the "answer" dump contains question prefill

`serve-500k` dumps a query for every forward, including the per-question prompt
prefill. The counts, reconstructed from the run logs by
`scripts/qdump-regimes.py`:

| dump | tokens | generated | question prefill |
|---|---:|---:|---:|
| `qdump-500k-c30.bin` | 6,549 | 5,879 | **670 (10.2%)** |
| `qdump-16k-q16d1.bin` | 3,863 | 3,193 | **670 (17.3%)** |

So the fit called `Sigma_q(answer)` was a 90/10 blend at 500K and an 83/17 blend
at 16K. The 16K audit query at token 800 is a **prefill** token, not a generated
one. The 5.48% in 9.3 is therefore a question-regime number, not an answer
number. This does not change the doc-vs-answer orthogonality, but it changes
which regime each number belongs to.

The question regime is not a third orthogonal subspace. Trace-normalised
Hilbert-Schmidt overlap at L5, from `scripts/qmetric-cmp.py` on layer-5 subsets
(`results/raw/sel-mix/regime-hs.log`):

| pair | HS |
|---|---|
| generated vs question prefill (same 500K run) | **0.667-0.957** (mean 0.80) |
| 128K document vs question prefill | 0.019-0.113 |
| 128K document vs generated 500K | 0.026-0.162 |

The cluster is {answer, question}; document reading is the orthogonal one. That
is consistent with 9.4 and sharpens it: "what the token is doing" separates
document reading from everything that reads a question and writes an answer.

### 10.3 The held-out mixture curve

Protocol: 500K, checkpoint c30, one visit, layer 5, `--sel-frac 0.055`,
`--sel-lambda 1.4`. The fit excludes every audited token (the "as before"
holdout): answer skip `{1000,1500,2000,3000,4000,5000}`, doc skip `{0}`, so the
fit and audit are disjoint. The audited queries are 1 document query (doc-t0)
and 3 generated queries (ans-t1500/3000/4000). `scripts/sel-mixture-sweep.ps1`,
raw `results/raw/sel-fit/mixture/sweep.csv`; the per-row audit output is the
adjacent `a*-*.log.err` (the `.log` is stdout only).

| alpha | doc-t0 | ans-t1500 | ans-t3000 | ans-t4000 | mean (4 q) | worst |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 (answer) | 21.008 | **4.402** | **5.031** | **6.915** | 9.339 | 21.008 |
| 0.1 | 6.138 | 4.707 | 5.499 | 7.192 | **5.884** | **7.192** |
| 0.2 | 12.633 | 5.113 | 5.476 | 7.900 | 7.781 | 12.633 |
| 0.3 | 5.006 | 5.081 | 6.822 | 9.289 | 6.550 | 9.289 |
| 0.4 | 5.125 | 5.353 | 6.073 | 8.647 | 6.300 | 8.647 |
| 0.5 | 4.750 | 5.451 | **23.527** | 9.138 | 10.717 | 23.527 |
| 0.6 | 4.968 | 5.876 | **23.583** | 9.818 | 11.061 | 23.583 |
| 0.7 | 5.003 | 6.339 | **23.656** | 11.825 | 11.706 | 23.656 |
| 0.8 | 7.133 | 6.993 | 7.732 | 10.945 | 8.201 | 10.945 |
| 0.9 | 5.896 | 7.669 | 25.607 | 14.091 | 13.316 | 25.607 |
| 1.0 (doc) | 7.609 | 11.831 | 25.217 | 17.383 | 15.510 | 25.217 |

Unions are 11.8-13.6% of the pool, reported per row in the CSV; the comparison
is at a fixed fraction, not at a matched union. The sweep completed at 10:44;
all eleven alphas are measured. The 0.5-0.8 rows are from the same driver pass
and reproduce the earlier fresh-cache smoke; the alpha=1.0 row is the held-out
doc endpoint (doc token 0 excluded from its fit).

The doc column is the warning: 21.008 (alpha 0), 6.138 (0.1), 12.633 (0.2),
5.006 (0.3). The document query's error does not fall monotonically with doc
weight; one query is not a stable estimate of the doc regime, and the
single-doc-query mean is correspondingly noisy. That is why the 6-doc extension
was planned, and why the answer side, where the fit is the matched metric, is
the side the gate conclusion rests on.

The answer degradation is not a union artifact: ans-t4000's union is 13.24,
13.22, 13.26% at alpha 0.1, 0.2, 0.3 while its error rises 7.192 -> 7.900 ->
9.289%. At a matched union the mixture is still worse on the answer query, and
the doc query's non-monotonicity (6.138 -> 12.633 -> 5.006 at unions 13.39 ->
13.17 -> 13.08) is likewise a selection flip, not a budget change.

The step from alpha 0.4 to 0.5 is the sharpest: ans-t3000 goes **6.073 ->
23.527%** at unions **12.28 -> 12.23%**, a 3.9x jump for one alpha step at a
matched union. It is not an isolated point: alpha=0.6 gives **23.583%** at union
12.67% and alpha=0.7 gives **23.656%** at union 12.48%. The same query at
alpha=0.5 with the decode-only stripe fit is 6.004% (10.4), so the state is
fit-dependent, not an intrinsic property of alpha=0.5. This is a
codebook/selection state change, not a trade-off curve.

Alpha=0.8 then recovers to **7.732%** on the same query (doc-t0 7.133%), so the
23.5 state is not permanent either. The measured sequence on ans-t3000 is
5.031 (0.0), 5.499 (0.1), 5.476 (0.2), 6.822 (0.3), 6.073 (0.4), 23.527 (0.5),
23.583 (0.6), 23.656 (0.7), 7.732 (0.8). The doc sequence is 21.008, 6.138,
12.633, 5.006, 5.125, 4.750, 4.968, 5.003, 7.133. Neither is a function of
alpha in any smooth sense. The stable statement is the endpoint one: the matched
answer metric is best for answers (4.402/5.031/6.915); the matched doc metric's
held-out doc number is 7.609, and the best measured doc number is the alpha=0.5
mixture at 4.750, whose ans-t3000 is 23.527. No measured state is good on both
regimes.

**Gate arithmetic, measured, no projection about the missing rows.** A 4.5%
mean over the four queries requires the four errors to sum to <=18.0. For each
measured alpha, the first three queries already sum to:

| alpha | doc-t0 + ans-t1500 + ans-t3000 | t4000 needed for a 4.5 mean |
|---:|---:|---:|
| 0.0 | 30.441 | -12.441 (impossible) |
| 0.1 | 16.344 | **<=1.656** |
| 0.2 | 23.222 | -5.222 (impossible) |
| 0.3 | 16.909 | **<=1.091** |
| 0.4 | 16.551 | **<=1.449** |
| 0.5 | 33.728 | -15.728 (impossible) |
| 0.6 | 34.427 | -16.427 (impossible) |
| 0.7 | 34.998 | -16.998 (impossible) |
| 0.8 | 21.858 | -3.858 (impossible) |
| 0.9 | 39.172 | -21.172 (impossible) |
| 1.0 | 44.657 | -26.657 (impossible) |

Every observed ans-t4000 is 6.915-17.383. For alpha=0.1 and 0.3 the first-three
sum leaves room only if the fourth row were under 1.7%, which no answer query in
this audit has ever produced (the best is 3.806, ans-t5000, a different query);
the measured fourth rows are 7.192 and 9.289. Alpha=0.4's fourth row measured
8.647, and for alpha=0, 0.2 and 0.5-1.0 the sum is already over 18 before the
fourth query. So **every measured
alpha fails the mean gate on the measured queries alone**, and the failure is
not a missing-data artifact. The smallest worst-query value among the fully
measured rows is 7.192% at alpha=0.1; the alpha=0 endpoint's worst is 21.008%,
alpha=0.2's is 12.633%, alpha=0.3's is 9.289%, alpha=0.4's is 8.647%,
alpha=0.5's is 23.527%, alpha=0.6's is 23.583%, alpha=0.7's is 23.656%,
alpha=0.8's is 10.945%.

**What the measured points say.** The best complete row is alpha=0.1:
mean 5.884%, worst 7.192%. The gate in the task was mean <=4.5% on held-out
with the worst reported. The measured mean misses by 1.38 points and the worst
misses a 5% worst-case bound by 2.19 points. The curve is also not monotone:
doc-t0 goes 21.008 -> 6.138 -> 12.633 from alpha 0 to 0.1 to 0.2. Adding doc
weight does not smoothly buy doc accuracy; the selector's error is dominated by
discrete selection flips, not by a scalar trade-off.

**The gate is decided on the answer side, and the measured mixtures cannot
reach it.** The matched answer metric (alpha=0) already gives 6.915 on
ans-t4000 and 5.031 on ans-t3000. A mixture of that metric with the doc metric
can only trade answer precision for doc precision; at alpha=0.1 both target
queries get worse (7.192 and 5.499), and at alpha=0.2 they are 7.900 and 5.476.
For the four-query mean to reach 4.5 with doc-t0 at 4-6, ans-t4000 would have to
be about 4-4.5; the metric that is best measured on that query is at 6.915 and
every measured non-zero alpha moves it up. The mixture trades one regime for the
other, and the regime it loses on is the one that fails the gate. An unmeasured
alpha could in principle reverse that direction, but the burden is on it: the
matched metric is the best measured point on both target queries.

The diagonal is the per-visit choice, and the full sweep makes it measured for
this query set: doc-t0 uses alpha=1.0 (**7.609%**) and the three answer queries
use alpha=0.0 (4.402, 5.031, 6.915). Mean = (7.609 + 4.402 + 5.031 + 6.915)/4 =
**5.989%**, worst **7.609%**. That is above both the 4.5 mean and the 5
worst-case bound. The prior 4.13% doc number in 9.3 was in-sample (doc token 0
was in its fit) and does not survive a one-token holdout: the same query, held
out, is 7.609%. The held-out doc metric still beats the answer metric on a doc
query (7.609 vs 21.008), but by 2.8x, not 5x. On the doc side the best measured
point is the alpha=0.5 mixture at 4.750, but that state's ans-t3000 is 23.527.
There is no measured state that is good on both regimes. The per-visit diagonal
is the best *matched* combination, and it still fails the gate by 1.49 points on
the mean and 2.61 on the worst query.

### 10.4 The 4x fit sensitivity, and why one curve is not a smooth function

The same query, byte-identical `q.bin` and `bias.bin` (SHA256 checked), same
alpha=0.5, two fresh fits:

| fit data | L5 query rows | out err | union | log |
|---|---:|---:|---:|---|
| answer skip 6, doc skip 0 | 20,010 | **23.527%** | 12.23% | `results/raw/sel-mix/diag/a05-parentskip.log` |
| answer skip 1,845 (prefill + stripe), doc skip 0..5 | 14,478 | **6.004%** | 12.46% | `results/raw/sel-mix/smoke/a0.5/ans-t3000.log` |

The L5 mixture spectra are nearly identical: trace 329 vs 328, top1 24.6% both,
top10 59.0% vs 59.1%, clipped floor 2.69e-1 vs 2.63e-1. So the 4x gap is not a
shift in the spectrum summary; it is a change in the eigenvector/codebook
details from changing the fit tokens, and it flips which keys this query
selects. The two fits changed both the answer side (670 question-prefill tokens
plus a decode stripe) and the doc side (6 tokens), so this measurement does not
isolate which change did it. What it does establish is that **a single-fit
out-error is not a stable function of alpha**; a 10% change in the calibration
set can move one query by 4x. That is the reason the 3-seed QA protocol, not a
single audit row, is the gate.

### 10.5 Per-visit choice: the signal is free, the plumbing is not

The engine can know the regime at decode time for free. `record_token` is
called once per forward with `q0` and `token_idx`; the prompt prefill loop and
the decode loop are separate loops in `serve-500k`, and `record_visit` already
receives `q0`. A branch on `q0 < prompt_end` (or an `is_decode` flag passed
down) is exact, needs no new state, and costs nothing. The visit index is also
known (8 global visits/token), but the regime is a property of the token, not
the visit.

What is not free is the fit storage. The PQ codes are `wk @ (k - mu)` under the
metric, so each regime needs its own encoded K bank (32 MB/layer at 500K, 1 MB
at 16K) or a re-encode at the boundary. The current `SelState` holds one fit per
layer and binds it for the whole run. A per-visit choice therefore needs either
two `SelLayer` banks per layer or one bank plus a boundary re-encode. That is a
scheduling change, not a new kernel.

Deployment consequence, and it is the important one: **at 500K the selector is
only called during decode.** The 500K KV is loaded from the checkpoint; there
is no document-reading query in the serve path. Every `--sel-gpu` call at 500K
is answer generation, so the per-visit choice is moot there and the answer
metric is the whole requirement. The doc metric belongs to a future sparse
prefill path. At 16K the selector does run over the 670 question-prefill tokens,
but 10.2 shows those are answer-like (HS 0.67-0.96), so the answer metric covers
them far better than the doc metric would. A separate doc bank is not warranted
for the current QA path.

### 10.6 The 3-seed QA gate: fixed, armed, blocked

The protocol is written before the numbers in `scripts/sel-mix-qa3.ps1`:

- arms: dense, and `--sel-gpu` with `Sigma_q` fitted on the 3,193 generated 16K
  tokens (the 670 prefill tokens are excluded). Same binary, same checkpoint
  `q16d1`, same 10 gate questions, decode 320, temp 0.6, top-p 1.0, think
  budget 32.
- seeds: `0x9E3779B97F4A7C15`, `0x243F6A8885A308D3`, `0xB7E151628AED2A6A`
  (decimal 11400714819323198485, 2611923443488327891, 13249961062380153450),
  10 questions x 3 seeds = 30 samples per arm.
- rule: `>=27/30` and within 2 questions of dense keeps the flag on; `<=25/30`
  keeps it off; between is undecided.

**Status: no result.** A sibling session's `qa-16k-fused-ab.ps1` (PID 7676)
held the GPU from 10:12 with `INKLING_BANK_GB=0.8`, cold 390-399 MB/token, and
was on its first question at ~20 min when this section was written. The GPU
counter showed 90% utilization by that PID. Killing a co-tenant is not allowed;
starting a second 4 GB allocation beside it is how runs get corrupted. A later
attempt by this driver caught a gap, and a 500K co-tenant started in the same
second: the dense arm failed with `allocate 119439360 B ... in use 9.68 GB`. The
driver was stopped rather than retry into the same race. The sibling then
queued `after-sweep.ps1` (a one-seed 500K frac sweep and QA), which owns the
card next. Until a clean run exists, the flag decision is unchanged:
**`--sel-gpu` stays off by default**.

Resume:

```powershell
pwsh -NoProfile -File scripts\sel-mix-qa3.ps1 -Tag qa3 -WaitMinutes 360
```

### 10.7 What is measured, what is projected, what is blocked

- **Measured:** the mixture exists and is auditable; the 10.2 token split and
  HS matrix; the full alpha=0-1.0 curve (11 alphas, 44 audits); the measured
  per-visit diagonal (5.989 mean, 7.609 worst); the 4x fit sensitivity; the
  answer-side gate arithmetic.
- **Projected:** none of the gate numbers. The union lever (10.7's last bullet)
  is a next measurement, not a projected result.
- **Blocked:** the 3-seed 16K QA gate and the 6-doc-query extension. The GPU is
  held by a sibling session's after-sweep chain (a one-seed 500K frac sweep and
  QA), not by this experiment. The 16K driver is ready but stopped, to avoid a
  second OOM.
- **Next quality lever, not the mixture:** at alpha=0 the two target queries
  are 5.031 and 6.915 at unions 11.98% and 12.98%. A larger `--sel-frac` buys
  precision for bytes; the selector at a 15-18% union still reads 82-85% fewer
  KV bytes than dense. That sweep is running in the sibling chain, not here.

## 11. Strict holdout: the answer metric generalises, the document metric was self-fit

Added 2026-11-30 11:00. Section 10 measured the mixture and found the
question-prefill share. This section asks the prior question: does either
regime metric reproduce on tokens it was **not** fitted on? The answer is the
part that generalises, and the reason is calibration sample size, not the
mixture algebra.

### 11.1 The endpoint matrix at a strict holdout

Protocol unchanged: 500K, c30, one visit, layer 5, `--sel-frac 0.055`,
`--sel-lambda 1.4`. The fit excludes every audited token: answer skip
`{1000,1500,2000,3000,4000,5000}`, doc skip `{0}`. `out err`, not cos:

| query | `Sigma_k` (old) | `Sigma_q(answer)` (alpha 0) | `Sigma_q(doc)` (alpha 1) |
|---|---:|---:|---:|
| doc t0 | 21.847 | 21.008 | **7.609** |
| ans t1500 | 8.46 | **4.402** | 11.831 |
| ans t3000 | 27.13 | **5.031** | 25.217 |
| ans t4000 | 16.12 | **6.915** | 17.383 |

The answer diagonal survives the strict holdout: 4.402/5.031/6.915 = mean
**5.449** vs `Sigma_k` 17.24 = **3.16x**. The document diagonal does not: the
4.13 in 9.3 was fitted on the 128-token dump that contains token 0; with token
0 held out the same path reads **7.609%**, a 2.9x gain over `Sigma_k`, not the
5.3x claimed. The fit and audit were not disjoint for the document query.

### 11.2 Why: 381 rows cannot estimate a 128x128 operator

Leave-one-token-out whitening mismatch `q_t^T Sigma_{-t}^{-1} q_t`, with the
engine's 1e-4 clip. A matched metric has expectation 128:

| regime | rows | tokens sampled | mean | median | p95 | token 0 |
|---|---:|---:|---:|---:|---:|---:|
| answer (500K) | 19,638 | 239 | **130.2** | 128.1 | 176.8 | - |
| document (128K) | 381 | 128 | **229.8** | 228.4 | 329.6 | 286.7 (84th pct) |

The answer row is the LOO fit (three audited answer tokens held out; the
six-token strict fit of 11.1 has 19,629 rows). The answer metric is
essentially matched on held-out tokens; the document metric is 1.8x matched
and token 0 is worse than 84% of its own leave-one-out population. The
trace-normalised HS overlap between the two regimes is still 0.07 (section
9.4), so the regimes are orthogonal; orthogonality is not estimability. A
128x128 covariance needs thousands of query rows, not 128 tokens x 3 heads.
`scripts/sel-doc-cv.py`, `sel-answer-cv.py`;
`results/raw/sel-fit/mixture/{doc-cv,answer-cv}.log`.

This also explains the non-monotone doc column in 10.3: the doc metric is a
high-variance estimate, and moving alpha changes which noisy directions the
codebook uses. The 4.750 at alpha=0.5 is a shrinkage effect, not a better doc
regime: the LOO doc mismatch falls from 229.8 (alpha 1) to 169.0 (alpha 0.5)
and 166.4 (alpha 0.6), because the answer covariance regularises the
under-sampled doc covariance. `scripts/sel-doc-shrink-cv.py`.

### 11.3 The per-visit choice, with the measured doc number

The measured diagonal at the two pure endpoints is
`(7.609 + 4.402 + 5.031 + 6.915) / 4 = 5.989%`, worst 7.609. It is above the
4.5 gate by 1.49 points. Allowing the document side its best measured
shrinkage, alpha=0.5 (4.750), while generated positions keep the pure answer
metric, gives

```
(4.750 + 4.402 + 5.031 + 6.915) / 4 = 5.275%   worst 6.915%
```

still 0.78 points above the gate. The best single global mixture is alpha=0.1
at 5.884% mean / 7.192% worst. No measured composition reaches 4.5. The
per-visit choice is the right factorisation, but at this calibration it cannot
close the gap: the answer tail (t4000 6.915) and the doc estimate (4.750) are
the two terms, and the doc term is already regularised.

### 11.4 The 3-seed QA gate: 20/30 vs dense 24/30, flag stays off

The deployment path (`--sel-gpu`) scores generated positions only. Its metric
is the answer branch (alpha=0), fitted on the 16K reference dump with the 670
question-prefill rows held out (`results/raw/sel-fit/mix2/q16k.prefill.txt`);
the 16K gate questions k01-k10 are disjoint from the fit questions. Three
seeds, decimal `11400714819323198485`, `2611923443488327891`,
`13249961062380153450`, 10 questions each, 30 samples per arm, same binary
(`7b21507` + the mixture/QA commits, opt-level 2), checkpoint q16d1, budget 32,
decode 320, temp 0.6, top-p 1.0. Rule stated before the run: `>=27/30` and
within 2 of dense keeps the flag; `<=25/30` keeps it off; between is undecided.

| seed | dense | dense failure set | `--sel-gpu` | sel failure set |
|---|---|---|---:|---|
| `0x9E3779B97F4A7C15` | **10/10** | - | **6/10** | k02,k05,k08,k10 |
| `0x243F6A8885A308D3` | **7/10** | k02,k08,k10 | **7/10** | k02,k08,k10 |
| `0xB7E151628AED2A6A` | **7/10** | k01,k02,k10 | **7/10** | k02,k06,k10 |
| **total** | **24/30** | union k01,k02,k08,k10 | **20/30** | union k02,k05,k06,k08,k10 |

The selector is **20/30, delta -4 vs dense**, so the fixed rule reads **off**.
It is not close to the 27/30 keep threshold: even a perfect third seed would
have left it at 23/30. k02 and k10 fail in all three selector seeds; the
selector fixes k01 (dense-only failure) but adds k05 and k06. The dense total
24/30 reproduces the prior all-old 3-seed regression (10,7,7), so the arm is
comparable across builds.

One selector run (seed 2, try 1) died at 148 s with exit `-1073740791`
(`0xC0000409`) when a 500K co-tenant started on the same second; the retry ran
alone and is the sample reported. The failed try is logged in
`qa3-driver.log`; it is not counted. The 500K co-tenant is not killed.

The QA result does not contradict the error measurement; it bounds its value.
A 5.4% output error is enough to change 4 of 30 answers relative to dense at
16K, and the selector is not a quality win there. `--sel-gpu` stays off by
default. The 3.16x answer-regime error gain remains a real measurement, but it
has not converted into QA points at this context.

Raw: `results/raw/sel-fit/mixture/qa3/` (six complete runs, score files,
transcripts), `qa3-driver.log`, `qa3-console.log`; driver
`scripts/sel-mixture-qa3.ps1`. Docs: section 11.4; log entry `11:46`.

