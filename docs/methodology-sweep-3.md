# Methodology sweep 3: 214 new sources, ranked against our binding terms

Status: 2026-12-03. Raw harvest: `results/raw/research/sweep3.jsonl` (214 records,
25 queries, deduped against the 272-paper crawl by arXiv base id). Six queries were
rate-limited (HTTP 429); they are listed at the bottom and are the next fill.
Every record keeps its query, abstract and a term score, so this is auditable.

Rule used for this sweep: a source only enters the port list if it names a **mechanism
that changes one of our measured terms** - KV bytes at 500K (4.6 GB), KV error at
2-3 bit, attention kernel utilization (45.6 GB/s of 320), dispatch count (3,560/pass),
or spec acceptance (0.46). Everything else is catalogued, not ported.

## Port order (what actually gets tested next)

1. **PAT - pack-forward-merge decode attention** (2511.22333). Our k=4 pass runs at
   45.6 GB/s because one query per CTA re-reads the shared 500K prefix. PAT packs
   queries that share a prefix, runs a multi-tile kernel, then merges. This is the
   exact shape of our 4-token verify (4 queries, one 500K prefix): it is the most
   direct fix for the 299 ms pass and costs no quality.
2. **CommVQ - RoPE-commutative additive VQ** (2506.18879). Codebook decode is a
   matmul and commutes with RoPE, so it folds into attention with no per-token
   search. This is the same algebra as the pending K-writer map (K'=PK, q'=P^-T q):
   if the codebook commutes, K stays 2-bit *and* the read stays a GEMV.
3. **HARP - learned butterfly rotation** (2605.29843). Initialises to RHT, then
   learns a two-sided orthogonal processor as sparse butterfly stages. We closed
   fixed WHT because it ignores the queries; HARP is the learnable version. Fit it
   on the existing V dump before building any new container.
4. **SpecMoEOff - spec decoding to enlarge the expert batch** (2508.21706). It
   confirms the 4-token pass is the right shape for MoE offload: one pass gives each
   selected expert 4x the work, hiding the I/O. It also contributes a CPU chunked
   attention verification kernel.
5. **APEX / Dovetail - CPU/iGPU co-execution** (2506.03296, 2412.18934). APEX
   overlaps CPU-offloaded KV/attention with GPU decode; Dovetail puts the draft on
   the weak device and verifies on the strong one. Relevant to the iGPU question,
   but the iGPU shares our DDR4, so the win is overlap, not capacity (see below).
6. **SANTA - sampled value aggregation** (2605.01910). Samples S post-softmax
   indices and gathers only those V rows, an unbiased estimator. Orthogonal to
   quantization: it cuts V *reads* without changing V storage. Test on the dump
   against the 42.99 worst-case gate before any kernel.
7. **E8-QAT - 2-bit lattice QAT** (2610.27699). Implicit E8 codebook, no search,
   matches FP on a 35B MoE at 2 bit. This is the fallback if the K-writer map fails:
   train the K writer into the lattice instead of fitting a linear map.

## The table (top scored, method read)

| id | method | measured claim | our term | verdict |
|---|---|---|---|---|
| 2511.22333 | PAT prefix-aware multi-tile decode | removes repeated prefix KV loads | attention 74 GB/s | **port: spec kernel** |
| 2506.18879 | CommVQ additive VQ, RoPE-commutative | long-context accuracy at low overhead | K 2-bit + read cost | **port: K map algebra** |
| 2605.29843 | HARP learned butterfly rotation | beats fixed RHT at extreme low bit | 2-bit V/K basis | **port: fit on dump** |
| 2508.21706 | SpecMoEOff | spec hides MoE offload latency | spec A=0.46, experts | **port: batch shape** |
| 2506.03296 | APEX CPU-GPU overlap | overlaps CPU KV/attention with decode | 47.7% BW util | test: scheduler |
| 2412.18934 | Dovetail CPU/GPU spec | draft on weak device, verify on strong | draft placement | test: iGPU draft |
| 2605.01910 | SANTA sampled V | 1.5x decode attention at 32K | V bytes/read | test on dump |
| 2610.27699 | E8-QAT 2-bit lattice | matches FP on 35B-A3B | K 2-bit writer | fallback |
| 2603.02631 | cross-family spec prefill | draft without shared tokenizer | prefill 1.5-2 s | no (not our wall) |
| 2507.15465 | MLA/MoE bottleneck analysis | MoE batching raises arithmetic intensity | why spec helps | context only |
| 2612.02987 | PACER HBF MoE | flash-memory expert streaming | no HBF on box | no |
| 2604.26103 | AMMA chiplet 1M attention | memory-centric attention | no chiplet | no |
| 2607.10186 | FlashAccel HBF | HBF bandwidth | no HBF | no |
| 2512.17073 | low-rank MoE compensation | bandwidth-efficient MoE | expert bytes | catalogue |

## The iGPU question, answered by the same sources

The 7.82 GB "heap 0" is the UHD 630's **shared system-memory heap**: it is the same
16 GB DDR4, exposed through the iGPU. It is a budget, not free capacity. The iGPU
reads that DRAM at DDR4 speed (~45 GB/s), while the RX 6700 has 320 GB/s of
device-local VRAM; moving KV into the shared heap would take bytes off the fast
pool and put them on the slow one, and every attention read would then cross the
PCIe/host boundary.

Where the literature says a second device helps is **overlap**, not storage:
APEX overlaps CPU-side KV/attention with GPU decode, and Dovetail puts the *draft*
on the weaker device while the target verifies. That maps to: draft model on the
iGPU, verify on the 6700. It does not map to putting the 500K KV in the iGPU heap.
The draft would also need its own weights in that same 7.8 GB, evicting the page
cache the expert bank depends on.

## Rate-limited queries (fill next)

`all:"sparse attention" AND all:"long context"`, `all:"quantized attention"`,
`all:"weight-only quantization"`, `all:"CPU-GPU" AND all:inference`,
`all:"KV cache" AND all:eviction`, `all:batch AND all:decode AND all:GPU`.

## What this sweep does not change

The 50 tok/s arithmetic stands: 8.70 GB/token at 57 ms is 153 GB/s (47.7% of 320);
50 tok/s needs <=5.45 GB/token at 85% or <=6.4 GB at 100%, and the m=1 dense loop
alone is 20.4 ms/token, so m=1 cannot reach 50 at all. The sweep supplies mechanisms
for the two real gates - the spec pass (PAT, SpecMoEOff) and the K 2-bit writer
(CommVQ, HARP, E8-QAT) - not a shortcut around them.
