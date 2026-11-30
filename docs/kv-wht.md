# WHT rotation on the KV write and read path: -33% storage error, zero bytes

Status: measured on the real model, CPU only, 2026-11-29. **Engine-integrated
2026-11-30, then held back (opt-in `--wht`) after the 16K QA gate: the storage
error improves on every head and the tail, but the fixed-seed budget-32 score
fell 10/10 -> 6/10. See "Engine integration" below.** Two dumps, one layer (il=5):
`results/raw/kv16-16k/dump` (**f16** K/V, 16,160 keys, 96 queries, 2,304 pairs) is the
instrument; `results/raw/sparse-128k-final/dump` (**q4_0**) supplies the end-to-end
selector numbers and the layout check. No GPU job, no re-prefill. Analyzer:
`rust-engine/src/bin/attn-ports.rs` (`PHASE=f16`, `PHASE=check`).

## Verdict

**Rotating K and V with a 128-point orthonormal Hadamard on the head dim, per (token, KV
head), before the existing q4_0 /8 quantiser cuts the dense storage error from 8.14% to
5.44% at the same 144 B/key, and the end-to-end error from 10.06% to 8.17% at a 21% union.**
cos 0.996622 -> 0.998114. p99 21.37 -> 16.58. It is a drop-in for the current container:
no format change, no extra bytes, one 128x128 matvec per query head and one per output.

It does **not** buy a bit: WHT + q3 is 11.94% at 112 B, 2.2x the q4 error for 22% fewer
bytes. The rotation is a quality win, and quality is the current blocker.

This confirms `docs/ports-flint.md` §1.3 independently (their 5.258% -> 4.191% at 16,384
keys; ours 8.14% -> 5.44% at 16,160 keys with a different reference/query set — same
direction, larger relative cut). Flint's `/7` grid was not used; our `/8` with clipping is
the right grid, as they found.

## The transform and why it is free at read time

```
R = H_128 / sqrt(128)            (orthonormal Walsh-Hadamard on the head dim)
k~ = R k,  v~ = R v              (write path, once per (token, KV head))
codes = q4_0(k~), q4_0(v~)       (unchanged container: [d:f16][16 B] per 32 values)
```
Read path, per (query, head):
```
q~ = R q                         (one 128x128 matvec = 16K MAC)
score = q~ . k~_hat + bias       (bias added after the dot, unchanged)
out  = R^T ( sum_j w_j v~_hat_j )  (one 128x128 matvec per output)
```
`R` is symmetric and `R^2 = I`, so the same routine is the inverse; no extra storage and no
per-key work. Verified on f32: `max |H(H(x)) - x| = 7.15e-7` (one ulp scale).

Why it helps: q4_0's per-block absmax spends the grid on the largest element of each
32-value block. After a Hadamard the block's values are near-Gaussian, the block max drops
relative to the RMS, and the same 16 levels cover the vector with less relative error.
Alternatively: the rotation spreads a single-channel outlier by sqrt(128) = 11.3x, which is
what Flint's comment says. Note this only pays when the scale is *shared across many dims*
(per-block or per-token); with a per-channel scale the outlier is already isolated, which is
why the KIVI axis test and the rotation result are two views of the same fact.

## Measured, f16 reference, 16,160 keys, 2,304 pairs

| storage | B/key total | err | cos | p90 | p99 | worst |
|---|---:|---:|---:|---:|---:|---:|
| q4_0 blk32 direct (today) | 144 | **8.14%** | 0.996622 | 13.29 | 21.37 | 42.99 |
| **WHT + q4_0 blk32** | 144 | **5.44%** | **0.998114** | 9.84 | 16.58 | 35.78 |
| WHT + q4_0 per-head (2 B scale) | 132 | 5.42% | 0.997704 | 10.94 | 21.02 | 44.51 |
| signed DHD + q4_0 blk32 | 144 | 5.32% | 0.998198 | 9.56 | 16.21 | 45.80 |
| WHT V only | 144 | 6.05% | 0.997519 | 10.42 | 19.83 | 45.11 |
| WHT K only | 144 | 7.61% | 0.997271 | 12.54 | 18.58 | 36.47 |
| WHT + q3 blk32 | 112 | 11.94% | 0.990754 | 20.67 | 40.94 | 79.53 |
| WHT + q4 K, q2 V | 106 | 16.92% | 0.982529 | 31.14 | 47.34 | 56.12 |



Both sides benefit and V benefits more (V-only 6.05% vs K-only 7.61%), which is consistent
with V carrying the larger share of the joint q4 error on the f16 dump (8.14% for both sides
together, against 1.89% for K alone and 2.27% for V alone on the q4 dump).

End to end, pq88w selector (8 B/key) + union read at the stored format, 128K-dump queries:

| storage | f | union | err | KV read at 500K |
|---|---:|---:|---:|---:|
| q4_0 direct | 0.10 | 21.31% | 10.06% | 4.75 ms |
| WHT + q4_0 | 0.10 | 21.31% | **8.17%** | 4.75 ms |
| WHT + q4_0 per-head | 0.10 | 21.31% | 8.79% | 4.35 ms |
| q4_0 direct | 0.25 | 45.04% | 8.44% | 10.26 ms |
| WHT + q4_0 | 0.25 | 45.04% | **5.97%** | 10.26 ms |

(The union/pq88w numbers on the f16 dump are ~21.3% at f=0.10, the same as the 128K dump's
20.84% within one query set; the end-to-end table uses the 128K selector run and the f16
storage measurement, both measured.)

## Round-trip and layout proofs

```
results/raw/ports/layout-check.txt
  q4_0 block re-encode, 20,063 sampled blocks of the q4 dump's k.bin:
    standard layout (dim j, dim j+16): 100.0000% byte-identical
    old layout (dim 2j, dim 2j+1)     : 0.0000% byte-identical
    stored scale equals max_signed/-8 : 100.0000%

results/raw/ports/ports-f16.txt
  WHT self-inverse on f32: max |H(H(x)) - x| = 7.153e-7
  q4_0 round-trip (encode -> dequant -> encode) on f16 K: 0/16384 blocks differ
```

The layout check is the one that matters for the WHT path: it proves the container is
llama.cpp's standard q4_0 and that our dequant now matches it bit-for-bit. The round-trip
check proves the quantiser is idempotent on its own grid, so rotating before quantising and
inverse-rotating after dequantising introduces no second rounding.

## Bytes at 500K

The engine's KV block is 20 B per 32 values (5.0 bpw, `[d:f16][qs:16][pad:2]`) = 80 B per
head per token; llama.cpp's is 18 B (4.5 bpw) = 72 B. The rotation changes neither. At 500K,
8 KV heads, 8 visits:

| format | B/key K+V | dense read | at 20.84% union |
|---|---:|---:|---:|
| engine q4 (80+80) | 160 | 5.10 GB | 1.06 GB |
| llama.cpp q4 (72+72) | 144 | 4.59 GB | 0.96 GB |
| engine q4, per-head V (80+66) | 146 | 4.67 GB | 0.97 GB |

So the WHT is **0 B**. The per-head V variant (`WHT V per-head`, 132 B on the llama.cpp
container) is a 8.3% byte cut for +0.02 points of mean error, but a worse tail
(p99 21.0 vs 16.6); it is not recommended until a needle/PPL gate clears the tail.

## What is left before shipping

1. **Kernel integration.** The write kernel rotates k/v after the projection and before the
   q4 pack (one 128-point WHT per key per head: 896 add/sub, ~0.1% of a 128-dim matvec).
   The read kernel rotates Q once per (query, head) and the output once per (query, head)
   in the epilogue. Both exist as scalar reference code in `attn-ports.rs::rotate`.
2. **Tail gate.** p99 improves (21.37 -> 16.58) but the single worst pair moves 42.99 ->
   35.78, i.e. still a 36% worst-case error. A 32K PPL and a needle run are required; the
   mean is not enough. This mirrors `docs/ports-flint.md` §1.4.3.
3. **Second layer and longer context.** One layer, 16K keys, 96 queries. The direction is
   consistent across five variants, but the magnitude may not hold at 128K-500K; dump one
   more global layer at 128K in f16 and re-run `PHASE=f16`.
4. **Interaction with the selector.** The pq88w sketch should be built from the f16 K at
   write time (it is, in this measurement), so the rotation does not touch selection. If
   the sketch were built from the rotated f16 K, the whitening is an isometry and the
   result is unchanged within noise.

## Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin attn-ports
$env:PHASE="check"; $env:OUTNAME="ports"
.\target\release\attn-ports.exe ..\results\raw\sparse-128k-final\dump ..\results\raw\ports
$env:PHASE="f16"
.\target\release\attn-ports.exe ..\results\raw\kv16-16k\dump ..\results\raw\ports
```

Raw: `results/raw/ports/ports-f16.csv`, `ports-f16.txt`, `ports-union-*.csv`,
`layout-check.txt`, `f16.log`.

