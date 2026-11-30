# RazorAttention CPU pre-screen: the 128K layer-5 split is not bimodal, so the arms were not run

Status: CPU-only, 2026-11-30. **No GPU binary was launched.** The card is running P3 Gate 2.
Data: `results/raw/sparse-128k-final/dump` (q4_0, layer `il=5`, 128 queries, 24 query heads
= 8 KV heads x 3, valid prefix 129,025-129,152 keys). Scale `kq_scale=0.0883883461`.

Analyzer: `scripts/razor-prescreen.py`.
Raw: `results/raw/razor-prescreen/razor-mass.json`.

## Verdict first

**No-go for RazorAttention on this layer, because the premise is false here.** The remote
attention mass is not bimodal with a small retrieval group and a large local group. It is a
**high plateau with a 3-head low tail**: 21 of 24 heads have >=52% of their softmax mass
outside the 1,028-key recent window; the median is 91.5%; only 1 head is below 5%, 2 below
20%, and 3 below 50%. At the 12.5% budget only 3 heads can be full, so Arm A would put
**21 of 24 heads** on window+compensation while those 21 heads carry 52-99.9% of the remote
mass. That is a forced null experiment, not a test of RazorAttention.

Per the brief's stop condition, **Arms A/B/C were not run.** The distribution is below.

## Method

For every query `t` and query head `h` (24 heads), the dense softmax over the exact q4_0
K/V plus the dump bias table was computed, and three masses were accumulated:

- **Remote**: sum of weights for keys `0 .. n-1028` (outside the recent window).
- **Remote no-sink**: Remote minus the first 4 keys (the engine's sink).
- **Sink**: sum of weights for keys `0..3`.
- **Recent**: sum of weights for the last 1,028 keys.

All 128 queries x 24 heads = 3,072 head-query samples. The per-head mean is stable enough:
the high group is 0.52-0.999, the low tail 0.022-0.324, and no threshold in [0.05, 0.50]
puts more than 3 heads on the local side. The largest gap between adjacent sorted means is
0.196 (0.324 -> 0.520), not a clean two-population gap; 21 heads form a continuum above
0.52.

## Per-head remote mass, sorted

`head` is the global query head (0-23); `kv`/`q` are the KV group and the query head inside
it. `Remote` includes the sink; `Remote no-sink` excludes the first 4 keys; `Recent` is the
last 1,028 keys. p10/p90 are across the 128 queries.

| Head | KV | q | Remote | p10 | p90 | Remote no-sink | Sink | Recent |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 3 | 2 | 0.999 | 0.998 | 1.000 | 0.987 | 0.012 | 0.001 |
| 23 | 7 | 2 | 0.992 | 0.987 | 1.000 | 0.986 | 0.007 | 0.008 |
| 6 | 2 | 0 | 0.986 | 0.976 | 0.996 | 0.986 | 0.000 | 0.014 |
| 3 | 1 | 0 | 0.985 | 0.972 | 0.995 | 0.983 | 0.002 | 0.015 |
| 13 | 4 | 1 | 0.982 | 0.973 | 0.999 | 0.953 | 0.028 | 0.018 |
| 15 | 5 | 0 | 0.977 | 0.947 | 0.994 | 0.976 | 0.000 | 0.023 |
| 17 | 5 | 2 | 0.963 | 0.914 | 0.996 | 0.962 | 0.000 | 0.037 |
| 8 | 2 | 2 | 0.950 | 0.926 | 0.997 | 0.950 | 0.000 | 0.050 |
| 7 | 2 | 1 | 0.947 | 0.886 | 0.992 | 0.947 | 0.000 | 0.053 |
| 12 | 4 | 0 | 0.941 | 0.873 | 0.989 | 0.918 | 0.023 | 0.059 |
| 19 | 6 | 1 | 0.933 | 0.858 | 0.985 | 0.928 | 0.005 | 0.067 |
| 18 | 6 | 0 | 0.921 | 0.826 | 0.988 | 0.916 | 0.005 | 0.079 |
| 22 | 7 | 1 | 0.908 | 0.799 | 0.993 | 0.893 | 0.015 | 0.092 |
| 9 | 3 | 0 | 0.904 | 0.758 | 0.991 | 0.894 | 0.011 | 0.096 |
| 2 | 0 | 2 | 0.898 | 0.797 | 0.978 | 0.898 | 0.000 | 0.102 |
| 20 | 6 | 2 | 0.879 | 0.631 | 0.998 | 0.877 | 0.003 | 0.121 |
| 10 | 3 | 1 | 0.865 | 0.615 | 0.996 | 0.865 | 0.000 | 0.135 |
| 14 | 4 | 2 | 0.752 | 0.349 | 0.969 | 0.725 | 0.027 | 0.248 |
| 1 | 0 | 1 | 0.734 | 0.139 | 0.986 | 0.734 | 0.000 | 0.266 |
| 21 | 7 | 0 | 0.675 | 0.281 | 0.970 | 0.675 | 0.000 | 0.325 |
| 0 | 0 | 0 | 0.520 | 0.201 | 0.840 | 0.520 | 0.000 | 0.480 |
| 16 | 5 | 1 | 0.324 | 0.069 | 0.709 | 0.324 | 0.000 | 0.676 |
| 5 | 1 | 2 | 0.174 | 0.001 | 0.742 | 0.174 | 0.000 | 0.826 |
| 4 | 1 | 1 | 0.022 | 0.000 | 0.047 | 0.022 | 0.000 | 0.978 |

Summary: mean **0.801**, median **0.915**, min **0.022**, max **0.999**, sd **0.266**.
Counts: remote <0.05 = **1**, <0.10 = **1**, <0.20 = **2**, <0.30 = **2**, <0.40 = **3**,
<0.50 = **3**, <0.60 = **4**, >=0.50 = **21**.

Histogram (remote mean): 0.0-0.2 = **2**, 0.2-0.4 = **1**, 0.4-0.6 = **1**,
0.6-0.8 = **3**, 0.8-1.0 = **17**. This is a plateau, not two modes.

## Why the split is not bimodal

A bimodal Razor split needs a large local group and a small retrieval group. This is the
opposite: **21 retrieval heads, 3 local heads.** The three low heads are 4, 5, and 16
(remote 0.022, 0.174, 0.324); every other head is above 0.52. There is no threshold that
produces the example condition `>=8 of 24 local`; the maximum local count is 3.

Natural thresholds: 2 full heads + 22 recent windows = **9.1%**; 3 full heads + 21 recent
windows = **13.2%**. The 12.5% budget lies between them, so a binary head split cannot hit
12.5% without giving the boundary head a partial cache, which is no longer Razor's binary
split. Giving full KV to heads 11, 23, 6 and window+compensation
to the other 21 would drop most of the remote mass carried by heads 0, 1, 2, 3, 7, 8, 9,
10, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22. The expected output error is dominated by that
choice, so running Arm A would not be a fair test of the method.

## What would change the verdict

- **A different global layer.** The dump contains only layer 5. RazorAttention's split is
  layer- and model-dependent; a layer with >=8 heads below 0.20 would be a real candidate.
  Profile the other seven global layers before running the arms. The analyzer can be pointed
  at another layer's dump; the current dump has no such layer.
- **A different head score.** Remote mass is RazorAttention's premise; a learned retrieval
  score or a query-conditional score could rank heads differently. That is a different
  method (DuoAttention-style gate), not the training-free Razor split.
- **A different context/checkpoint.** The 500K checkpoint or a different query regime may
  have a more local split; the 128K layer-5 document dump does not.

## Arms A/B/C: not run, by design

The brief's stop condition is explicit: if the split is not bimodal, say so and stop; do not
force it. The planned arms (for a future bimodal layer) were:

- **A:** top-R heads full KV, local heads last 1,028 keys + one compensation token, total
  budget 12.5% of dense bytes, boundary head partial.
- **B:** uniform PQ selector at 12.5% keys on every head.
- **C:** uniform exact top-k at 12.5% keys (the stated "full KV for all heads at 12.5% keys
  with PQ" is identical to B, so the exact-key version is the stronger control).

No arm table is reported because the head split that defines Arm A does not exist on this
layer. Reporting a forced 3-retrieval/21-local arm would be a null experiment.

## Consequence for the ranking

RazorAttention drops out of the first GPU slot. Its 70% reduction and LongBench deltas
depend on a retrieval/local split that this checkpoint does not have at layer 5. The
mechanism is not disproven for other layers or models; it is disproven as a **training-free
layer-5 128K lever** here.

The next candidates from `docs/lit-kv-2026.md` are the uniform-budget selectors (pq88w,
Squeezed) and RotateKV; CISA is already closed. If another global layer shows >=8 local
heads, re-run this pre-screen on that layer before spending a GPU hour.

## Reproduce

```powershell
C:\Users\kiash\AppData\Local\Programs\Python\Python312\python.exe `
  scripts\razor-prescreen.py --mass-only
```

Runtime ~2 min on the CPU. The script stops after the mass table when `--mass-only` is set;
the arm code is intentionally not executed until a bimodal layer is found.
