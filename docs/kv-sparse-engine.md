# Sparse KV in the engine: the indirect in-place read wins 3.5x; the GPU selector is not yet correct

Status: measured on the RX 6700, 2026-11-30. **Stage 1 (the read) is decided and is a
win. Stage 2 (the selector kernel) is now correct against the analyzer (4.217% at a 12.23%
union, cos 0.99875) and costs 4.33 ms per token for 8 layers at 500K geometry.** No
end-to-end claim is made: the selector is not wired into `serve-500k`, so the QA gate cannot
see it yet. Raw logs: `results/raw/sparse-gpu/`.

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

