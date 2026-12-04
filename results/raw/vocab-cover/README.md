# Draft LM-head vocabulary prune (d2t), 2026-12-04

All [M] unless marked [P]. CPU-only analysis; the GPU A/B is contaminated and
is not used as a result.

## Sample

14,352 emitted tokens, 1,651 distinct, 349/782 256-id blocks used. Sources:
the three `qa-500k-dense*.jsonl` transcripts (60 answers, exact `answer_ids`)
plus the 30 tap sequences (`dflash2-taps-think`, `dflash2-taps-t06`, `qNN.ids`).
A hot set of N tokens is the top N/256 blocks by total emitted frequency.

| budget | blocks | hot ids | emitted coverage | 554-pos slot coverage | draft argmax hot | A(4) | A(8) | greedy accepted slots |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8k | 32 | 8,058 | 71.27% | 68.28% | 87.18% | 1.3775 | 1.3590 | 0.17793 |
| 16k | 64 | 16,250 | 82.66% | 79.06% | 91.28% | 1.5653 | 1.5821 | 0.18953 |
| 32k | 128 | 32,634 | 93.17% | 92.73% | 97.89% | 1.7683 | 1.8175 | 0.20191 |
| **64k** | **256** | **65,402** | **99.14%** | **98.89%** | **99.54%** | **1.8650** | **1.9675** | **0.20835** |
| none | 782 | 200,058 | 100% | 100% | 100% | 1.8713 | 1.9742 | 0.20784 |

- A is the exact-rejection acceptance at T=0.6 with q renormalized over the hot
  rows (`a_i = 1 - TV(p_i, q_hot_i)`, cold q=0). The output law is still p;
  only the proposal is restricted.
- 64k costs **-0.34% A** and changes the greedy accept count by **+2/3878 slots**
  (a cold full-vocab argmax is occasionally replaced by a hot token the target
  accepts). 32k costs -7.9% A8; that is not "unchanged".
- The 64k coverage is sample-limited: the broad sample used only 349 blocks, so
  256 blocks cover 99.1%, not 100%. A general corpus will need a wider hot list.
- The sample is English Q&A on one book; code/multilingual blocks are not ranked.

## Pruned GGUF (row-copy, no requantization)

`scripts/build-pruned-draft.py` builds `dspark-Inkling-2-Mini-Q4_K_M-hot65536.gguf`
(273.4 MiB, vs 204.2 for Q4):

| tensor | type | shape | bytes |
|---|---|---|---:|
| `output.weight` (pruned copy of target head rows) | IQ4_XS | [2304, 65402] | 80.1 MB |
| `markov_w2.weight` | Q4_K | [256, 65402] | 9.4 MB |
| `markov_w2.bias` | F32 | [65402] | 0.26 MB |
| `d2t` | I64 | [65402] | 0.52 MB |
| `markov_w1.weight` | Q4_K | [256, 200058] | full, indexed by full id |

The fork's existing reduced-vocab path does the rest: `build_logits` scatters
the draft logits to the full vocabulary with `-inf` on cold rows via `d2t`, and
`build_dspark_markov_head` scatters the Markov bias the same way. The target
head is untouched and verifies the full vocabulary. No C++ change is needed;
the loader already creates `output` with `{n_embd, n_vocab_draft}`.

## Propose split

Before (Q4, clean 9.14 ms; 213 dispatches; perf-logger block 16.57 ms, whose
small-op timestamps are inflated):

| term | ms (logger) | share |
|---|---:|---:|
| shared target head 201024x2304 iq4_xs | 6.95 | 42% |
| 3 MTP layers | 4.12 | 25% |
| ARGMAX x3 | 1.96 | 12% |
| attention | 1.75 | 11% |
| Markov fold | 0.68 | 4% |
| rest (CONCAT/CONT/top_k/...) | ~1.1 | 6% |

After 64k prune [P]: head rows 32.5% -> 2.25 ms (logger-linear), fold 32.7% ->
0.22, d2t fill/scatter ~0.1, everything else unchanged. Projection 4.4-6.5 ms
(4.4 if the 6.95 ms head is real, 6.5 if the clean head share is 3.84). The
**<=5 ms gate is not measured.**

## Attempted GPU A/B (invalid, kept for the record)

Nov 28 static `llama-server` with d2t, same 4.6K screen:

| run | draft ms/call | decode tok/s | prefill tok/s | accept |
|---|---:|---:|---:|---|
| Q4 base | 17.03 | 24.47 | 140.4 | 75/155, 2.44 |
| hot64 | lost (watchdog) | 19.21 | 113.8 | not logged |
| hot32 | 7.43 | 6.80 | 49.1 | 74/158, 2.40 |

The hot32 target was contended (prefill 49 vs 140), so its e2e is invalid; the
hot64 process was killed before statistics. The base is 17.03 on this binary
vs **9.14** on the Nov 27 shared-lib deploy, i.e. the binary changes the draft
cost by 1.9x, confounding the prune. The same-window hot32 draft (7.43 vs
17.03) is a 2.3x cut, but no clean 64k number exists. The fast Nov 27 deploy
(`llama.dll` + `ggml-vulkan.dll`) predates d2t; the d2t build is the slower
static one. Needs a rebuilt fast shared-lib binary, not another guess.

## Draft-length sweep at 500K

A(k+1) from the 552-position T=0.6 curve; pass = 74.3 ms anchor + 88.23 ms per
extra row (74.3 = 500K single-row p50 from the QA JSONL, 339 = measured 4-row
spec pass); draft = 9.14 + 0.6(k-3) [P].

| drafts k | A(k+1) | pass ms | draft ms | tok/s |
|---:|---:|---:|---:|---:|
| **1** | 1.5082 | 162.5 | 7.94 | **8.85** |
| 2 | 1.7569 | 250.8 | 8.54 | 6.78 |
| 3 | 1.8713 | 339.0 | 9.14 | 5.38 |
| 4 | 1.9291 | 427.2 | 9.74 | 4.41 |

k=1 is best at 500K by +65% over k=3. The through-origin pass model
(339/4 per row) also gives k=1 (8.50/6.69/5.38/4.45), and at 4.6K k=1 still
wins at T=0.6 (29.2/26.5/23.1/20.1 tok/s). The low T=0.6 acceptance, not the
context, makes the first draft the only one that pays.

## Needs the card

1. Clean same-binary A/B: baseline vs hot64, with the fast Nov 27 shared-lib
   build rebuilt with d2t (or the d2t graph ported into it). No server until
   the 500K pass window is released.
2. Per-k verify pass at 500K (2/3/5 rows) to replace the interpolated 88.2 ms
   marginal row.
