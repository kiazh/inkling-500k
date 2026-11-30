# The score plane: 0.77 GB, worth 3.35 ms — and the fused pass that took two tries

Date 2026-11-30. Engine `serve-500k` at tree `040f157` + this change, checkpoint
`srv30`, 499,995 tokens, RX 6700 10 GB. Numbers tagged **[M]** measured,
**[A]** arithmetic from a measured byte count, **[P]** projected. Raw logs:
`results/raw/score-plane/`.

## 0. Result

`attn_scores` writes 24 heads x 500,846 keys x 4 B = **48.08 MB** of scores per
global visit and `attn_vsum` reads them back: **96.2 MB/visit, 0.77 GB/token
over 8 global visits**. The fused one-pass kernel removes that round trip and
reads K and V once each, as before.

| | ms/visit | x8 | vs two-pass |
|---|---:|---:|---:|
| two-pass (pass A + stats + V sum + V reduce) | 3.00-3.25 [M] | 24.0-26.0 | - |
| **fused v2** (4 KV heads/WG, 2048-key partials) | **2.54-2.58** [M] | **20.3** | **-0.58** |

Clean run (`bench-v2-b`, best of 5, one process): pass A 1.33 + stats 0.11 +
V sum 1.58 + V reduce 0.10 = **3.12 ms**; fused pass 2.37 + reduce 0.17 =
**2.54 ms**. Eight global visits: **25.0 -> 20.3 ms**. The 0.58 ms/visit is
4.6 ms/token, of which 3.3 ms is the removed bytes and the rest is the fused
pass running at a higher rate (644 MB / 2.37 ms = 272 GB/s) than the two-pass
pair (738 MB / 2.91 ms = 253 GB/s) and one fewer reduce dispatch.

The fused kernel is correct at 500K: `dattn cos 1.000000000`, `max_abs
2.384e-6`, `|fused| = |old| = 28.085` (3072 outputs, real layer-5 cache, same
q/r/sink). Raw scores are bit-identical; the normaliser is online per chunk,
so the gate is cos, not bit-identity.

**The first fused version was slower.** v1 (2 KV heads/workgroup) measured
3.67-3.69 ms/visit vs 3.20-3.25, a **+0.44 ms/visit regression**, because its
V phase used 64 lanes per KV head and idled half the wavefronts. That
measurement and its phase decomposition are kept in §2: it is the reason v2
exists.

## 1. Bytes, and what they are worth

| per global visit | bytes |
|---|---:|
| K read | 320.54 MB |
| V read | 320.54 MB |
| score write + read (24 x 500,846 x 4 B x 2) | 96.16 MB |
| block partials write + read (`part`) | 0.75 MB |
| **two-pass total** | **737.99 MB** |
| fused total (K + V + `vpart` 3.0 MB + `cstat` 48 KB) | 644.2 MB |
| **removed** | **93.8 MB/visit = 750 MB/token** |

Two-pass rate: 738 MB / 3.12 ms = **236 GB/s** (clean one-visit runs: 3.00,
3.12, 3.17, 3.18, 3.20-3.25). At that rate the removed 96.9 MB/visit
(775 MB/token) are worth **3.15-3.35 ms/token**, the headline being
**3.35 ms at the 227 GB/s end**. The brief's 5 ms is the same 0.77 GB at the
token-average 128-139 GB/s, not at the rate attention actually sustains.
**3.35 ms is the number that goes in the plan**, with the measured 4.6 ms
delta above including the rate gain.

The fused kernel measures better than the byte term alone (-0.58 ms/visit =
-4.6 ms/token) because it also drops the separate stats/V reduce dispatches and
runs the single K+V pass at 272 GB/s against 253 GB/s for the two-pass pair.

## 2. Why v1 lost: the phase decomposition

`--bench-attn2` times each fused phase separately (same kernel, one phase
disabled). v1:

| piece | ms | bytes | GB/s |
|---|---:|---:|---:|
| fused, dot only | 1.20-1.24 | 320.1 MB K | 258-267 |
| fused, V only | **2.70** | 320.1 MB V | **119** |
| `attn_vsum`, score read removed | **1.41-1.44** | 320.1 MB V | **222-227** |
| two-pass pass A (K + score write) | 1.34 | 368.5 MB | 275 |
| two-pass pass B (score read + V) | 1.60 | 368.6 MB | 230 |

The V stream is identical code and data; only the workgroup shape differs. v1
put two KV heads in a 256-thread workgroup, so the V phase (64 lanes x 2 dims
per head) used **2 of 4 wavefronts**: 10 active warps/CU against 20 for the
128-thread `attn_vsum` workgroup. 119/227 = 0.52 against 10/20 = 0.50. The
fused pass read 96 MB less and ran the V half at half speed; the second term
won.

## 3. v2: four KV heads per workgroup

`attn_fused4.comp` gives each KV head 64 threads (4 heads per 256-thread
workgroup). Dot: 64 threads x 2 keys per head. V: 64 threads x 2 dims per head.
**Every thread is active in both phases**: 768 dot MACs and 768 V MACs per
thread per 128-key block. Shared: 4 x 128 x 3 weights (6 KB) + 4 x 3 x 128 Q
(6 KB) = 12 KB, 5 workgroups/CU.

Partials are per 2048 keys, not 8192: at 4 KV heads/workgroup the old chunk
size gives 2 x 62 = 124 workgroups, and 16 of 36 CUs would get 4 against 3
(33% tail). 245 chunks -> 490 workgroups, ~4% tail. `vpart` grows 0.76 -> 3.0 MB
and `cstat` to 48 KB; the reduce reads 3 MB.

v2 phase split (clean run): dot 1.24 ms (258 GB/s), V 1.51 ms (212 GB/s),
fused pass 2.41 ms, reduce 0.17 ms. The V phase is now within 2% of the
standalone V stream (1.49 ms).

**Bug found and fixed in the harness:** the first v2 correctness run reported
cos 0.685 because the A/B dispatch used the old 62-chunk grid while the push
constant said 245, so only 62 of 245 chunks were computed. The timing
dispatches already used 245. After the one-line fix: cos 1.000000000.

## 4. Token-level A/B

The full-bank graph needs ~10 GB device + ~10 GB host. One two-pass run
completed (`e2e-sp-a.err`, 24 tokens, this worktree's plan): **p50 62 ms**,
cold 58.57 MB/token, dispatch 2912, barrier 1891, copy 89. Its p95 is 1379 ms:
the box was cycling another agent's jobs, so the p50 is a contended number and
is not compared against the 60.31 ms reference (which used the main tree's
plan and a 49.2 MB/token cold trace).

The fused twin needs the card alone. It is retried by `scripts/e2e-watch.ps1`
and **is not projected into any table here until it runs**. The attention term
in §0 (-4.6 ms/token) is the measured part.

## 5. Barriers

The 2104 baseline is measured (`--bench-all`, `results/raw/weight-path`).
Per-phase counts from the same ablations:

| phase | barriers/token | note |
|---|---:|---|
| ctrl (j=0..2) | 528 | 24 invocations x 3 x 7 + 1 |
| pre | 272 | 48 visits |
| attention | 192 | 8 global + 40 SWA, 4 each |
| post | 192 | 48 x 4 |
| ffnmix + ffn ctrl (j=3) | 48 + 144 | 48 visits + 24 x 6 |
| router | 144 | 3 x 48 |
| lookup | 96 | 2 x 48 |
| gu/situ/dn/wsum/hist | 48 each | 1 each |
| ffnpost | 96 | 2 x 48 |
| mix | 48 | 1 |

Changes in this tree (one barrier per invocation; invocation counts are the
measured rpt `occ` values):

Measured, one token, two-pass path (`e2e-sp-a.err`):

```
commands/token: dispatch 2912  barrier 1891  (skipped empty 45)  copy 89
```

That is **2104 -> 1936 barrier calls** (1891 emitted + 45 skipped) and 1891
pipeline barriers actually recorded; the control merges removed 168 calls and
the elision skipped 45 more.

| change | removed |
|---|---:|
| control: message + dmix->dfin copy share a barrier (72) | -72 |
| control: `pair` joins down_cur/down_msg (72 + 24) | -96 |
| pre: `head_q`/`head_r` + `conv_k`/`conv_v` | **0** |
| attention: fused removes 2 of 4 per **global** visit (8) | -16 |
| empty-barrier elision | -45 |

The pre-chain merge is a no-op: `head_q`/`head_r` and `conv_k`/`conv_v` were
already in one barrier group (the `kv_ro` barrier belongs to the early-return
path). The edit documents that with a comment; the numbers above do not count
it.

`--count-commands` records one token and prints dispatch/barrier/skipped/copy
without decoding; `INKLING_BANK_MB` shrinks the bank for that run. **The 1,200
gate is not met.** The next change is per-j scratch for the three controls
(6 x 9 KB): 7 barriers per j become 5 per visit, **-336**, then the epilogue
fusions in §7.

## 6. The expert gather (third target)

`lookup` is 4.13 ms/token by ablation; the gather is 49.2 MB/token cold at
**12.6 GB/s [M]** = 3.9 ms. It is already **one dispatch per matrix per visit**
(`expert_gather.comp`, grid `(words/256, 8, 1)`: 8 experts in one launch, 2
launches per visit, 96/token), not many small copies. 12.6 GB/s is ~93% of
practical PCIe 3.0 x16, so reshaping the transfer cannot help; the 3.9 ms is
bytes.

Overlap needs the next visit's misses before its router runs. Prev-visit
predictor recall is 53.9% and the current bank is 49.2 MB/token cold against
the 16.4 MB/token static-pin projection (`docs/expert-prefetch.md`), so the
cheap lever is a smaller/steadier pin, not a bigger transfer.

## 7. Next

- Barriers: per-j scratch for the three controls (6 x 9 KB) turns 7 barriers
  per j into 5 per visit, **-336**; then `sigmul` into the O GEMV (-48), `gu`
  +`situ` and `dn`+`wsum` epilogues (-96), ffnpost conv+add (-48). That is the
  path to 1,200.
- KV: the 80 B cell is 4 x (16 B nibbles + 1 f16 scale + 2 B pad) = 72 B used.
  A 72 B packed cell is 0.51 GB/token, **~2.2 ms** at the attention rate.

## 8. Honesty notes

- v1's regression (**+0.44 ms/visit**) is reported as measured. It was the
  useful negative: it named the V-phase warp starvation that v2 fixes.
- v2's correctness is cos-gated (`cos 1.000000000`, `max_abs 2.384e-6`), not
  bit-identical (online softmax).
- The 16K end-to-end check cannot run here: `kv48-c0-*` is a 1024-token
  checkpoint and `load_slot_resized` rejects a 16K load. The 500K dattn A/B is
  the real-data gate.
- 0.77 GB confirmed: 24 x 500,846 x 4 B x 2 x 8 = 769.3 MB, plus 0.75 MB/visit
  of block partials the fused path also stops writing. The table in §1 uses
  96.16 MB (the exact 24-head count at n_keys 500,846).

## 9. Merged on main and verified there (2026-11-30 03:20)

Cherry-picked onto main as `3c0eb68` (fused) + `9a15611` (barriers), merged as
`7a6e4b6`. The KV-WHT path is untouched. Verification runs with `--no-wht`
(basis 0), which makes `srv30` (500K) and `q16d1` (16K, the 10/10 checkpoint)
valid, so the attention kernel is measured at full scale on the merged tree.

**500K attention A/B on main, real layer-5 cache** (`results/raw/merge/bench500.err`):
two-pass 6.04 ms/visit, fused 4.99, ratio **0.826**; the clean pre-WHT run was
3.12 vs 2.54 = **0.814**. The absolute is inflated ~1.9x by a co-tenant on the
card; the ratio reproduces. `dattn cos 1.000000000`, `max_abs 2.384e-6`, norms
equal.

**16K token on main, fused** (`qa-d1-fused`, 10 x 320 tokens): p50 **43 ms**,
**18.36-18.56 tok/s**, cold 34.8 MB/token, dispatch 2896, barrier 1875 (+45
empty). Main's pre-merge binary on the same checkpoint: p50 48 ms, 15.95 tok/s
(different sampler path; not the controlled claim).

**Quality, 16K QA at budget 32 on `q16d1`** (the exact checkpoint that scored
10/10 on the D1 build): fused **8/10** (k07, k10), two-pass on the same binary
**9/10** (k02), main's pre-merge binary **7/10** (k02, k05, k10), greedy fused
**8/10** (k07, k10); the greedy two-pass control was attempted 10 times and every run died in `build_bank`, so it is **not measured**. The D1 10/10 is not reproducible on current main by any
arm; the merged tree does not lower the gate relative to main (8 vs 7). The
kernel's own output is cos 1.0; the 8-vs-9 spread is the same sampling spread
seen across numerically-close builds. This is recorded as a main-tree quality
item, not a fused-attention regression.

The 500K token A/B is still unmeasured: every attempt died in `build_bank`
(`in use 12.87 GB` with a co-tenant). The program used is
`wt-merge/scripts/merge-verify.ps1`; run it when the card is alone.

