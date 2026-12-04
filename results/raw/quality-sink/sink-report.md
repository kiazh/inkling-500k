# SealKV sink probe: real sink mass, real error share, the 16K gate

Status 2026-12-03. CPU-first; the GPU was contended (device allocations failed
at 11.9-12.8 GB in use by other jobs), so the 500K QA arm is not measured.
Labels: **[M]** measured, **[P]** projected, **[A]** algebraic/static.

## What was asked and what was measured

SealKV (2612.02036) claims the first 16 tokens are 1.5% of the KV cache but 38%
of the attention-output error under low-bit K. The discriminator is the mass on
the first P keys and the q4 error that slice contributes. Both are measured
here on the real data:

- 16K layer-5 f16 truth: `results/raw/kv16-16k/dump` (16,160 keys, 96 queries,
  real bias, f16 K/V). The first P keys are replaced by q4 and the output error
  is compared with the full-q4 error.
- 500K: `qdump-500k-k` (c30) and `qdump-500k-fit` (srv30) x the matching q4 K
  plane, layer 5 (slot 0) and layer 23 (slot 7). Far bias is exactly 0, so the
  first-P mass and top-1 position are exact; the last-1024 column is the
  far-tail proxy (the true recent window is the near pass, whose bias table is
  not in the Q dump).

Scripts: `scripts/quality_sink_perhead.py`, `scripts/quality_sink_error_share.py`
(+ `quality_sink_mass.py`). Raw: `sink_perhead.{json,txt}`,
`sink_error_share.{json,txt}`, `sink_mass.{json,txt}`.

## 1. The mass table [M]

Aggregate over all query heads. "Uniform" is the same number of keys over the
same cache; the ratio is the concentration.

### 16K layer-5 f16 truth, n = 16,160, 48 queries

| slice | mass mean | median | p90 | max | uniform | top-1 in slice |
|---|---:|---:|---:|---:|---:|---:|
| first 16 | 1.96% | 0.12% | 6.2% | 62.6% | 0.099% | 12.2% |
| first 128 | 2.83% | 0.43% | 8.2% | 67.2% | 0.792% | 14.6% |
| last 1024 | 29.02% | 17.9% | 87.3% | 100% | 6.34% | 46.9% |

The first 128 keys are 0.79% of the cache and carry 2.83% of the mass (3.6x
uniform); the top-1 key is in the first 128 for 14.6% of rows (18x uniform).
The recent 1024 keys carry 29% of the mass and 46.9% of the top-1 keys.

### 500K, far 498,971 keys

| dump / layer | first16 mass | first128 mass | first128 top-1 | far-tail1024 mass |
|---|---:|---:|---:|---:|
| c30 L5 | 5.38% | 9.06% | 45.3% | 0.12% |
| srv30 L5 | 6.28% | 9.80% | 41.1% | 0.18% |
| c30 L23 | 1.92% | 3.67% | 26.6% | 0.16% |
| srv30 L23 | 1.83% | 3.48% | 23.1% | 0.27% |

Uniform shares: first16 0.0032%, first128 0.026%. The first 128 keys are 0.026%
of the cache and carry 9.8% of layer-5 mass (380x uniform) and 41% of the
layer-5 top-1 keys (1,570x). The 500K layer-5 sink is much stronger than the
16K one.

## 2. The error share (the SealKV 38% claim) [M]

16K layer-5 f16 truth, 48 queries. Reference = f16 K/V; full = q4 K/V; sink =
q4 except the first P keys use f16 K/V.

| P | full q4 rel | sink rel | error removed | cache share |
|---:|---:|---:|---:|---:|
| 16 | 5.226% | 4.913% | **5.99%** | 0.099% |
| 128 | 5.226% | 4.904% | **6.16%** | 0.792% |
| 1024 (window) | 5.226% | 4.875% | **6.71%** | 6.34% |

The first 128 keys are 7.8x over-represented in the output error (0.79% of the
cache, 6.16% of the error), not SealKV's 25x (1.5% -> 38%). The last 1024 keys
are 6.34% of the cache and 6.71% of the error, i.e. proportional: the recent
window is **not** an error outlier. The sink is real but cache-wide weak; the
window is not a lever at all by this metric.

### Per head: the sink is head-selective [M]

Fraction of that head's q4 output error removed by the first 128 keys:

| head | 16K L5 | 500K L5 top-1 in first128 |
|---|---:|---:|
| h12 | **64.4%** | 70.8% (c30) |
| h22 | 22.8% | 79.2% (c30) |
| h13 | 23.6% | 75.0% (c30) |
| h14 | 18.6% | 91.7% (c30) |
| h11 | 9.1% | 91.7% (c30) |
| h9 | 5.6% | 41.7% (c30) |
| other 18 heads | ~0% | mostly < 10% |

The 16K sink error is carried by 5-6 heads; 12 of 24 heads are unaffected. The
500K layer-5 sink heads are h6, h8, h11, h14, h15 (20-36% mass in the first
128); the layer-23 sink heads are h12, h14, h21, h22, h23.

## 3. The gate

**Stated before the run:** 500K >= 8/10 (from 6), or 16K +1 with 500K not
worse.

- **16K, sink on (layer 5, P=128): 6/10.** Failures k02 (missing hippolyte),
  k05 (missing 40000), k08 (missing lise/liza), k10 (summary rubric). The
  binary's current 16K reference is 6-8/10; 6/10 is the low end, **no +1** [M,
  `16k-sink.md`, `16k-sink.score.txt`]. The sink-off arm of the same binary
  failed at device allocation (11.9 GB in use by another job), so the same-binary
  off baseline is not measured; the 6-8/10 reference is the task's number.
- **500K: not run.** The srv30 QA arms failed at device allocation with
  11.9-12.8 GB already in use by other jobs (the 500K path needs 13.12 GB
  allocated). The lock was valid and the runs were retried, but the device was
  never free enough; this is an environment block, not a sink result [M for the
  allocation failures, `500k-off.err`, `500k-sink.err`].
- **Gate result: FAIL / not measured.** 16K is not +1; the 500K is unmeasured.

## 4. What was implemented (opt-in, not shipped)

The engine has an opt-in sink path: `INKLING_SINK=1`, `INKLING_SINK_DIR`,
`INKLING_SINK_P`. `attn_scores.comp` and `attn_vsum.comp` read a f32 sidecar
for `key < sink_keys`; the rest is the shipped q4 path, byte-for-byte
(`sink_keys = 0`). The sidecar is built from a 16K chunk-0 prefill of the 500K
prompt (`scripts/build_sink_from_prefill.py`, `scripts/qa-sink.ps1`). The
layer-5 sidecar matches the q16d3/srv30 checkpoint at **cos 0.994, rel 10.95%**
(the q4 error), i.e. the pre-quant f16 K/V [M, `sink_sidecar_prefill.json`].

The deeper sidecars (layers 11/17/23) do **not** match the old checkpoints: the
current prefill's visit 11/17/23 K first 128 has cos 0.16 vs q16d3 s11/s17, and
visit 47 is needed for the final layer 23. The current prefill trajectory has
moved since the q16d3/srv30 checkpoints; only layer 5 is checkpoint-compatible.
The sink arm therefore applied layer 5 only, at the first global visit.

Bytes: 128 keys x 8 heads x 128 dims x 4 B x 2 (K+V) = 1.05 MB for layer 5;
all four layers would be 4.2 MB at 500K, still free (0.02% of the 5.1 GB KV).

## 5. Decision

1. **The sink is not dead, but it is not the 500K lever.** It is a 6% effect on
   the q4 output error at 16K layer 5 (7.8x over-represented), concentrated in
   5-6 heads, and it did not add +1 at 16K (6/10). SealKV's 38% is not this
   model's number.
2. **The recent window is proportional**, not an error outlier (6.34% of cache,
   6.71% of error), so making the last 1024 f16 is not indicated by the error
   table, even though it carries 29% of the 16K mass.
3. **The 500K mass is far more concentrated** than 16K (9.8% of mass and 41% of
   top-1s on 0.026% of keys at layer 5), so the 500K sink arm remains the one
   worth one quiet-window run; the 16K result does not settle it.
4. **The next lever is not the sink.** The 500K failure is not explained by a
   6% q4-error slice; it is the prefill/state or the head. The sink sidecar is
   an opt-in diagnostic, default off.
