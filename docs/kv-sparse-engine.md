# Sparse KV in the engine: the indirect in-place read wins 3.5x; the GPU selector is not yet correct

Status: measured on the RX 6700, 2026-11-30. **Stage 1 (the read) is decided and is a
win. Stage 2 (the selector kernel) runs at the right cost but its selected set fails the
correctness check, so no end-to-end claim is made here.** Raw logs: `results/raw/sparse-gpu/`.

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

## 2. The selector: right cost, wrong keys

`attn-sparse sel` scores the pq88w sketch on the GPU: one LUT per query head (2048 entries
from the whitened query), a per-head threshold from a 1/64 subsample found by 26 bisections,
then one scan pass per KV head that scores all three query heads of a KV head from one 8-byte
code and stream-compacts the union into chunk-ordered slots.

| stage (per token, 24 heads, 129K keys) | ms |
|---|---:|
| LUT build (24 heads) | 0.06 |
| thresholds (24 heads, subsample 1/64) | 0.06 |
| scan (8 KV heads × 64 chunks) | 0.12 |
| **union fraction produced** | **11.48%** (in-process top-f: 11.34%) |

At the true 500K geometry (codes tiled to 516,608 keys, `selb`): **4.4 ms for 8 layers**
(53.5 GB/s of codes). The same 32 MB with the streaming pattern runs at **191-230 GB/s
(0.14-0.17 ms)**, so the scan has a 3-4x kernel headroom that is not ALU, not LDS, not
occupancy and not bytes — those were each measured and excluded (a no-LUT-gather variant is
within 3%; dropping the LDS staging changes nothing; 4x more workgroups buys 15%).

**The correctness check fails.** Feeding the GPU's selection into the trusted analyzer
(`GPU_SEL=... attn-refine`) at the same 11.48% union gives **21.1% output error and cos
0.966**, against **4.41% and 0.99865** for the in-process selection. The union *size* is
right; the *keys* are not. One bug was found and fixed on the way (all tokens wrote into one
`sel`/`cnt` buffer, so every token was scored with the last token's selection — that alone
read 21.3% at an identical union), and at least one more remains. **Lesson: the union
fraction is not a check on a selector. Only the analyzer's error, margin and p_tail are.**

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
| output error vs dense | ≤4.5% | **4.412%** | pass |
| margin vs dense | ≥0.98 | **1.743** | pass |
| p_tail reported | - | 0.101 | pass |
| bytes | ≤15% of 160 B/key | **18.2 B/key (11.35%)** | pass |
| gather bandwidth | ≥150 GB/s | **90 GB/s** | under, but 3.5x better than dense |
| attention term | ≤8 ms | **~10.8 ms** (6.4 read + 4.4 scan) | **not met** |
| QA 16K, budget 32, fixed seed | ≥9/10 | not run | **not met / not attempted** |

The attention term is 10.8 ms against 20.3-22.5 dense — still **−10 to −12 ms/token** — and
it is 2.8 ms over the gate. Both open items are kernel work, not statistics: the selector's
correctness, then its 3-4x headroom (the same bytes stream at 191-230 GB/s).

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-sparse --bin attn-refine
.\target\release\attn-sparse.exe gather          # the read: 90 GB/s, 6.4 ms/8 visits
.\target\release\attn-sparse.exe selb            # scan at 500K geometry: 4.4 ms/8 layers
$env:FRAC="0.05"; .\target\release\attn-sparse.exe sel     # the selection -> sel-gpu.bin
# correctness of that selection against the trusted analyzer (currently FAILS: 21.1%)
$env:PHASE="eval"; $env:THREADS="8"; $env:CHUNKSZ="200000"; $env:LAMBDA="1.4"; $env:ARMS="pq"
$env:GPU_SEL="..\results\raw\sparse-gpu\sel-gpu.bin"; $env:OUTNAME="margin-gpusel"
.\target\release\attn-refine.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\refine
```
