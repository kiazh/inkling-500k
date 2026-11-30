# Sparse KV in the engine: the gather is 90 GB/s, the staging buffer loses, the indirect read wins 3.5x

Status: measured on the RX 6700, 2026-11-30. Stages 1 (gather bandwidth) and the
decision-margin instrument are complete; the selector kernel and the tail term are in
progress. Raw logs: `results/raw/sparse-gpu/`.

The frontier this builds on is settled (`docs/refinekv-port.md`): pq88w at f=5% plus one
`(k̄,v̄,count)` per KV head per layer, λ=1.4, **4.412% output error at an exact union of
11.34%, 18.2 B/key, 33 KB of stored tail**. The open question was never the quality; it was
whether the 0.581 GB the sparse path reads can be read fast enough to beat the 5.12 GB dense
read. **It can: 3.55x faster on the read, and the layout that does it is not the one the
plan assumed.**

## 1. The number that decides: sparse read bandwidth at real geometry

`attn-sparse gather` allocates the true shape — 8 KV heads x 500,000 keys, 80 B of K and
80 B of V per key (640 MB per tensor) — picks 56,700 rows per head (11.34%), sorts them,
and reads them with tens of thousands of 128-thread workgroups. Three layouts, cold
(every rep rotates the selection by a stride, so no rep reads what the Infinity Cache kept
from the previous rep; the eight global visits are eight different 72.6 MB sets and cannot
share it).

| arm (11.34% union, 72.6 MB/visit) | ms/visit | GB/s useful | 8 visits |
|---|---:|---:|---:|
| dense stream of the same 640 MB (calibration) | 2.82 | **227.0** | 22.6 |
| separate K/V planes, 3 sectors/row | 1.22 | 59.6 | 9.8 |
| **interleaved K+V, 160 B rows, 5 sectors** | **0.80** | **90.5** | **6.4** |
| interleaved, one thread per row (10 uvec4) | 0.78 | 93.0 | 6.2 |
| interleaved + compacting write (the staging gather) | 1.88 | 77.1 r+w | 15.0 |

Density sweep, interleaved, cold (the shape of the wall):

| union | 100% | 50% | 25% | 11.34% | 5% |
|---|---:|---:|---:|---:|---:|
| GB/s | 137 | 105 | 89 | **90** | 261* |
| ms/visit | 4.66 | 3.05 | 1.80 | **0.80** | 0.12 |

\* the 5% row is a cache artifact, not a bandwidth: 36 MB of working set sits inside the
96 MB Infinity Cache and all six reps hit it. The 11.34% set is 72.6 MB and does not.

Three findings, in the order they matter:

1. **The gather is not 34 GB/s.** The previous 34 GB/s figure was one workgroup over 25%
   contiguous keys — a latency measurement. At the real density with real parallelism it is
   **90 GB/s**, 40% of the card's 227 GB/s streaming rate. The brief's 150 GB/s gate is
   **not met**, so the 4.5 ms attention projection is **not met** either: the honest number
   is 6.4 ms for the read plus the scan.
2. **The staging gather is the wrong design and is now measured as such.** Read 0.58 GB +
   write 0.58 GB + read 0.58 GB is 15.0 ms/visit-set — worse than reading dense. The
   win comes from reading the selected rows **in place, indirectly inside the attention
   kernel**, with no staging buffer. That is also fewer bytes than the plan assumed.
3. **K/V interleaving is worth 1.53x.** A key stored as one 160 B row (80 B K then 80 B V,
   both 32 B aligned) reads as exactly 5 sectors, 100% useful, one DRAM stream. Two
   separate 80 B planes read as 3 sectors each (96 B fetched for 80 B used) and split one
   row into two streams 320 MB apart. 1.22 ms -> 0.80 ms. This is a cache-layout change,
   not a kernel trick, and the fused dense kernel reads K and V for the same chunk in one
   workgroup, so interleaving costs the dense path nothing.

## 2. Cost of the whole attention term at 500K, measured pieces

| term | measured | source |
|---|---:|---|
| sparse read, 8 visits, interleaved | **6.4 ms** | this doc, 0.80 ms/visit |
| pq88w selector scan, 8 visits | 2.0 ms | `read-selector.md`, 32 MB/layer at 127 GB/s |
| unpack + 3-head dot + V sum on 11.34% of the keys | ~0.3 ms | 11% of the dense kernel's ALU |
| **total** | **~8.7 ms** | vs **20.3-22.5 ms** dense |

That is **-12 to -14 ms per token**, 1.6-1.7x on the attention term, and it is 0.7 ms over
the <=8 ms gate. The gap is the scan, not the gather: a 4 B/key sketch (pq84w) is 1.0 ms
instead of 2.0 and closes it. Recorded as the next lever, not as a ceiling.

## 3. Decision margin: the sparse path sharpens, it does not hedge

The WHT investigation (`docs/kv-wht.md`) showed a change can improve reconstruction error and
still lose QA because the winning key stops being decisive. That instrument is now in
`attn-refine` (`row_stats` / `dense_stats`): for every configuration it reports attention
entropy, top-10 mass, max probability and **top1-top2 margin**, each against the dense row of
the same query, next to error and bytes.

| union | out err | cos | **margin / dense** | with tail item | maxp / dense | top10 / dense | p_tail | entropy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dense (reference) | - | 1.0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 7.20 |
| **11.35%** | **4.412%** | 0.99865 | **1.743** | **1.480** | 1.407 | 1.402 | **0.101** | 2.97 |
| 13.35% | 3.898% | 0.99891 | 1.405 | 1.203 | 1.345 | 1.341 | 0.093 | - |
| 15.11% | 3.518% | 0.99909 | 1.334 | 1.156 | 1.302 | 1.299 | 0.086 | - |
| 20.84% | 2.580% | 0.99950 | 1.228 | 1.104 | 1.207 | 1.205 | 0.070 | - |
| 29.29% | 1.719% | 0.99976 | 1.130 | 1.055 | 1.129 | 1.129 | 0.052 | - |
| 37.02% | 1.216% | 0.99987 | 1.089 | 1.036 | 1.088 | 1.087 | 0.040 | - |

**The margin does not collapse at 11.34%; it rises 74%.** Dropping the low-weight keys
renormalises their mass onto the winner, so the row gets sharper, not flatter — the exact
opposite of the WHT mechanism (maxp 0.1670 -> 0.1632, margin -3.2%). By the new gate
("more than ~2% of the reference margin lost is suspect") every union tested passes with
margin to spare.

What the margin instrument **cannot** see is the 10.1% of the mass the tail term replaces
with a mean vector; that is `p_tail`, and it is the sparse path's real perturbation. Both
numbers are therefore reported together from now on: margin (is the decision still
decisive) and p_tail (how much of the answer is no longer keys). Error, bytes, margin,
p_tail — four numbers, never fewer.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-sparse --bin attn-refine
.\target\release\attn-sparse.exe gather          # stage 1: gather bandwidth
$env:PHASE="eval"; $env:THREADS="8"; $env:CHUNKSZ="200000"; $env:LAMBDA="1.4"
$env:ARMS="pq"; $env:FGRID="0.03,0.04,0.05,0.06,0.069,0.10,0.15,0.20"
$env:OUTNAME="margin-glob"
.\target\release\attn-refine.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\refine
```
