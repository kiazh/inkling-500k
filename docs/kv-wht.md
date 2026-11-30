# WHT rotation on the KV write and read path: -33% storage error, zero bytes

Status: measured on the real model, CPU only, 2026-11-29. **Engine-integrated
2026-11-30, then held back (opt-in `--wht`) after the 16K QA gate: the storage
error improves on every head and the tail, but the fixed-seed budget-32 score fell
9/10 -> 6/10 (three WHT runs, the last at a shrunken bank to rule the allocator
out). See "Engine integration" below.** Two dumps, one layer (il=5):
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

## Engine integration (2026-11-30): the proxy improved, the QA gate failed

Implemented in `prefill-chain.rs` / `serve-500k.rs`:

- `shaders/head_norm_rot.comp`: the existing per-head clip/RMS norm, with the
  `H_128/sqrt(128)` butterfly fused after the norm. One workgroup per 128-value head
  vector. It is used for Q, K and V; the relative-bias head stays on the old shader.
- `shaders/sigmul_wht.comp`: the attention-output sigmoid gate with the inverse
  rotation fused **before** the gate (the gate is diagonal in the model basis, so
  `(R x) * g != R(x * g)`).
- Checkpoints carry a KV-basis byte (`1` = rotated); loading a checkpoint with the wrong
  basis is refused. `--wht` opts in, `--no-wht` is the default.
- `serve-500k --seed` is now explicit. The sampler was already fixed-seed
  (`0x9e3779b97f4a7c15`); the flag makes that part of the protocol.

### Engine-side storage error (not the analyzer dump)

`prefill-chain --probe-q4 5 --probe-nq 32` runs the real engine through layers 0..5 at
16K, then compares the engine's q4 cache against an f64 attention over the **same
post-norm f32 K/V**, and builds the direct (unrotated) q4 cache from the same data. One
layer (global, il=5), 32 queries x 24 heads = 768 pairs, score/rel-bias/sink/tau identical
to the GPU path.

| storage on the same engine data | mean | p50 | p90 | p99 | worst | cos |
|---|---:|---:|---:|---:|---:|---:|
| WHT + q4 | **4.23%** | 3.24 | 8.84 | **14.50** | **40.57** | **0.997922** |
| q4 direct | 5.26% | 4.40 | 10.01 | 18.57 | 50.78 | — |

Per-head WHT mean %, heads 0..23: `3.20 5.32 1.31 0.84 8.60 11.02 2.17 1.77 5.69 7.65
7.80 7.07 2.07 7.25 5.04 3.02 3.54 1.59 2.44 2.43 6.00 3.72 1.16 0.77`.
Per-head direct: `5.82 7.37 1.81 0.84 9.47 12.38 2.31 1.98 5.73 8.29 9.06 9.80 2.98 8.72
5.36 4.50 4.50 2.56 3.89 3.68 8.14 4.17 1.73 1.13`.
**Every head improves or ties; the p99 and the worst pair also improve.** The engine cache
equals `q4_0(f32 post-norm K/V)` to 2 bytes (fp16 scale ties). `dattn` matches the q4 CPU
attention at max_abs 1.8e-4, cos 1.0. This is not an implementation bug: Q, K and V are in
the same rotated basis and the inverse is applied once, before the gate.

The f16 transform gates:

```
f64 unscaled H twice / 128, every f16 K/V value: bits differ 0/33,095,680, max_abs 0
f32 H/sqrt(128) twice, every value:             bits differ 18,642/33,095,680 (0.056%,
                                               1 f16 ulp), max_abs 1.9e-6
f16 attention, rotated vs unrotated:            max_abs 1.5e-4, cos 1.000000000
```

The f32 transform is not bit-identical for 0.056% of values because an f32 sum cannot
represent the exact 128-term sum when a vector's dynamic range exceeds 13 bits; the
exact-arithmetic f64 form is bit-identical. For the q4 path this is irrelevant (the q4
error is 4-5%, the transform noise 1e-7).

### Cost

`wht-bench` dispatches the exact per-token shape (Q 24 + K 8 + V 8 head vectors x 48
visits, plus 24 output vectors x 48) on the real shaders: **0.041 ms/token** of WHT ALU
(rot=1 minus rot=0, and sigmul_wht minus sigmoid_mul). Full 16K serve at the same bank:
p50 43 -> 44/45 ms, within the 1 ms p50 resolution; the 16K prefill goes 219.4 -> 199.8
tok/s (GPU sum 54.4 -> 59.7 s = +0.33 ms/token of prefill). The rotation is not a speed
cost at decode.

### The gate

`fixtures/qa-gt16k.json`, 10 questions, `--ctx 16384 --decode 320 --think-budget 32
--temp 0.6 --top-p 1 --effort high`, fixed seed, bank 5.8 (the bank is a cache; its
contents do not change logits):

| run | score | cold traffic |
|---|---:|---:|
| baseline `q16d1`, gate run (unfixed seed) | 10/10 | 26.82 / 28.11 MB/tok |
| **baseline `q16d1`, fixed seed - the reference** | **9/10** | 15.29 MB/tok |
| **WHT `q16wht`, three fixed-seed runs** | **6/10** | 20.23 / 17.08 / 49.91 MB/tok |
| WHT, budget 0 | 8/10 | - |
| baseline, budget 0 | 6/10 | - |

**The 10/10 was unfixed-seed luck; the honest fixed-seed baseline is 9/10.** Its single
failure is k02, and that failure is shared: the baseline answers "the little Princess
Bolkonskaya fetched her own work bag" (wrong fact), the WHT arm answers "fetching her
workbag was Prince HipHippolyte" (right fact, but the token is mangled by a repetition loop,
so the keyword `hippolyte` does not match). k02 is therefore a wash on the scorer and a WHT
*would-have-won* on the fact. The real WHT regressions are k01, k06 and k10.

The WHT run had *less* cold traffic, so the expert bank is not the explanation. Our
failing IDs were k01, k02, k06, k10; the gate run's were k06 and k10. The answers are
marginal loops, so the exact failing set moves between samples, but the pass count is
6/10 twice against 9-10/10.

The cleanest single regression is k06 ("How old was Pierre when he returned to Moscow
from abroad?"), where the baseline retrieves the age and the WHT path does not:

```
baseline: ... The little princess ... He was twenty.<|end_message|>
WHT:      ... Pierre has been educated abroad, but the novel does not state an exact
          age for him at that moment. ...
```

A 4.23% mean output error is not a retrieval-rank guarantee: the rotated q4 changes the
score of a marginal key enough to lose the fact. That is the missing instrument; the
storage error never measured rank.

### The fixed-seed confirmation, at the shrunken bank (2026-11-30)

The first fixed-seed WHT attempt died in the bank build:

```
bank plan: pin 4.26 GB, tail 26 slots/layer 1.54 GB, host store 3.30 GB
bank: 16 / 24 layers, host store 1.96 GB
Error: A device memory allocation has failed
```

4.26 + 1.54 + 3.30 + 1.48 (chain) = 10.58 GB against a 10 GB card. Earlier runs allocated
the same and survived by spilling host-visible memory into shared memory; this one did not.
The A/B does not need a maximal bank, only an identical one, so it was re-run at
**pin 3.42 GB, 20 tail slots/layer, host store 4.14 GB** (`INKLING_BANK_GB=4.60`,
`INKLING_TAIL_SLOTS=20`; the slot count is now an env knob instead of a `const`). Device
total 6.08 GB instead of 10.58 GB, build clean.

The bank is a **cache, not a numeric choice**: pinned experts and host-store experts are the
same bytes from the same repack (`build_bank`, `pin_gu`/`off_gu`), so the pin/tail split
cannot move a logit. Re-running the baseline at the shrunken bank would therefore reproduce
9/10, and the comparison is valid without it.

Result, fixed seed `0x9e3779b97f4a7c15`, identical question set, identical sampler:

| arm | k01 | k02 | k06 | k10 | score |
|---|---|---|---|---|---|
| baseline, pin 4.26 / 26 slots | PASS | FAIL | PASS | PASS | **9/10** |
| WHT, pin 3.42 / 20 slots | FAIL | FAIL | FAIL | FAIL | **6/10** |

Raw: `results/raw/wht/seed-b32-base.{txt,score.txt}`,
`results/raw/wht/ab-wht.{txt,jsonl,log,score.txt}`, `results/raw/wht/ab-wht.exit.txt`.
The 6/10 reproduces the earlier two fixed-seed runs at a different bank, so it is a
property of the rotation and not of the allocation.

**Decision: the rotation is held back (default `--no-wht`).** A proxy win of -33% mean
storage error that costs 3-4 QA points is a regression; the metric was the wrong
instrument. This is the same trap as the selector pages: the mean improved and the task
did not. The code stays for a future attempt with a different read container (per-head
scales, or a rotation applied only to V where the gain was largest and the tail was not
worse in the analyzer). The next gate is the QA pass count, not the storage error.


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


## Final: the mechanism of the QA regression (2026-11-30)

The engine probe and the QA disagree on the same checkpoint. This is the table the
project should keep:

| same bytes, same 16K checkpoint | KV error (mean) | p99 | QA (fixed seed, b32) |
|---|---:|---:|---:|
| direct q4 | 5.26% | 18.57 | **9/10** |
| **WHT q4** | **4.23%** | **14.50** | **6/10** |

WHT wins on mean, p99, worst pair, and 24/24 heads (4.23 vs 5.26 on the engine probe;
the f16-dump analyzer's own 2304-pair run is 8.14 direct vs 5.44 WHT). No implementation bug:
cache == `q4(f32 K/V)` to 2 bytes, `dattn` == CPU q4 attention at 1.8e-4, cos 1.0; the
f16 transform is 0 bit flips at f64 and 0.056% at 1 f16 ulp at f32. The answer changed:
baseline k06 **"He was twenty."**; WHT k06 **"the novel does not state an exact age."**

### Mechanism measurement (CPU only, no GPU)

`attn-ports PHASE=f16`, layer 5, 2304 (query, head) pairs. Entropy/top-10/maxp/margin
are over the softmax of the same key scores that produce the output; the K/V error
cosine and the signed output decomposition use the q4-dequant minus f32 reference.

| storage | entropy | top10 | maxp | top1-top2 margin | K/V err cos | |eK| | |eV| | bias | orth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f32 reference | 5.9327 | 0.3274 | 0.1670 | 0.1243 | — | — | — | — | — |
| q4 direct | 5.9728 | 0.3221 | 0.1642 | 0.1222 | +0.0126 | 2.574 | 1.345 | -0.0334 | 0.0685 |
| WHT q4 | 5.9758 | 0.3223 | 0.1632 | **0.1203** | +0.0050 | 2.083 | 1.037 | -0.0170 | 0.0499 |

- **Hypothesis A (attention smoothing): partially supported.** Both q4 paths flatten the
  distribution relative to f32. WHT is *not* closer to the f32 distribution: entropy is
  0.003 nats higher and the top1-top2 margin loses 3.2% of the reference (0.0040) against
  direct's 1.7% (0.0021); maxp loses 2.3% against 1.7%. Top-10 mass is essentially tied.
  The effect is small but it is in the direction of hedging: the best key is a little less
  clearly ahead of the second. "The novel does not state an exact age" is what a shrunken
  decision margin looks like in prose. This is the plausible causal story, not a proof.
- **Hypothesis B (K/V error correlation): rejected.** The per-key K/V error cosine is
  *lower* for WHT (+0.005 vs +0.013) and both output-error components improve: the
  systematic shrinkage bias is -0.017 vs -0.033 and the orthogonal error is 0.050 vs
  0.069. The rotated q4 error is smaller and less correlated; there is no correlated-error
  penalty.
- **Hypothesis C (sampling variance): cannot be excluded on the pass count.** 6/10 Wilson
  95% is 31.3-83.2%; 9/10 is 59.6-98.2%; Fisher exact two-sided p = 0.303. Two 6/10 runs
  establish that the checkpoint reproduces, not that the 3-point difference is significant
  on ten questions. The mechanism signal above is deterministic and independent of the
  sampler, which is why the verdict stands, but the pass-count interval is wide.

The instrument that was missing is **retrieval rank / decision margin**, not output MSE.
A representation can reduce the norm of every K/V error and still move the top key's
score enough to lose one fact. The next WHT attempt (per-head scale, or V-only) should be
gated on a rank/margin measurement and the QA pass count, not on the mean.

Raw: `results/raw/wht/wht-mechanism.ndjson` (mechanism rows + QA rows + intervals),
`results/raw/ports/wht-mech-mechanism.csv`/`.txt`, `results/raw/ports/wht-mech.log`,
`results/raw/wht/qa-interval.txt`, and the QA NDJSON transcripts
`results/raw/wht/seed-b32-base.jsonl`, `qa16k-wht-b32.jsonl`, `qa16k-wht-b0.jsonl`.
Reproduce: `PHASE=f16 OUTNAME=wht-mech attn-ports ..\results\raw\kv16-16k\dump ..\results\raw\ports`.

> A representation that reconstructs KV better across every metric produced worse answers,
> because the metric we were optimising is not the one the model uses. **The QA gate is the
> only instrument that catches this.**

The positive results worth keeping: `wht-bench` (`--probe-q4` and the head-vector
microbench) is a reusable engine-error instrument, and the transform itself is clean
(0/33,095,680 f16 bit flips at f64; 18,642/33,095,680 = 0.056% at 1 f16 ulp at f32).
`--wht` remains an opt-in experiment; `--no-wht` is the default.
