# Head candidate list: no cheap bound proves exact greedy, so the 0.2 GB item is dropped

Status: CPU/source only, 2026-11-30. **No GPU binary was launched; no engine code was
edited.** The card is held by P3 Gate 2.

Verdict: **no-go.** The head is 246.05 MB and 2.02 ms. The plan's "32K candidate list:
0.2 GB saved, exact-for-greedy" is not provable with a cheap sketch: on the real head and
the real `finaln` vectors, every row-norm, block-norm, and sub-block-norm bound includes
**all 201,024 rows**; a low-rank projection is no better on a 2,048-row sample. The
fallback is 100% and the net is zero (or negative).
A static 32K list has no bound; its argmax recall is unmeasured, and the real logits
contain a **0.0037** capped top1-top2 margin (0.0135 raw), which any approximate list can
flip. Keep the full head for greedy. A candidate list for sampled top-p changes the
partition function and is not acceptable. Drop the item.

## 1. What the head is

From `rust-engine/src/bin/prefill-chain.rs` and
`rust-engine/shaders/iq4xs_gemv_warp.comp`:

- `output.weight` is **IQ4_XS**, ggml type 23. Dims `[2304, 201024]`: **201,024 rows x
  2,304 values**. The tokenizer is **200,058** tokens (`vocab_size_unpadded`); the 966
  padded rows (201,024 - 200,058) are computed but never softcapped or argmaxed.
- Row layout: **9 blocks x 256 values = 2,304**. Each block is **136 B = 34 u32**:
  `d` f16, `scales_h` u16, `scales_l` 4 B, `qs` 128 B. Each block has 8 sub-blocks of 32
  values, each with a 6-bit scale `ls`; the value is `d * (ls - 32) * iq4(code)`.
  Row bytes = 9 x 136 = **1,224 B**. Total = 201,024 x 1,224 = **246,053,376 B =
  246.05 MB** (0.229 GiB).
- Shipped kernel: one warp per row, 8 rows/workgroup, 25,128 workgroups; the 8-lane
  `iq4xs_head2/3` variants are bench-only and bit-identical. The 2.02 ms phase is
  **121.8 GB/s** on 246.05 MB, not 320 GB/s.
- Final norm: `MixPush5` over five 2,304-value states (`x0`, `blocks[0..2]`, `prev`) with
  `output_res_query`, then RMS norm with `output_norm.weight`, then the head GEMV. There
  is no head bias. The `finaln` vectors in `results/ref-logits` have L2 norm
  **157.4-162.2**.
- Logits: 201,024 f32. Softcap over the first 200,058: `30 * tanh(x/30)`. Argmax over the
  first 200,058; ties go to the **lowest index** (`argmax.comp`). The host `logitsh`
  buffer is 200,058 x 4 = 800,232 B.

Validation that the source model is the one measured: dequantising `output.weight` and
dotting row 13 with `engine-16kq1.finaln.f32` gives **41.984146**; softcapping gives
**26.557121**, versus the stored `engine-16kq1.logits.f32[13] = 26.557117` (max_abs
**3.5e-6**). Rows 0, 1000, 200000 agree to 1.1-3.5e-6. The ref-logits are capped; raw
logits are recovered with `30 * atanh(capped/30)`.

## 2. Greedy vs sampled

- **Greedy** needs only the index of the maximum capped logit over 200,058. Softcap is
  monotonic, so the raw argmax and the capped argmax are the same, but the cap compresses
  the top: `d capped/d raw = 1 - tanh^2(raw/30)`. At raw 42 that is **0.218**, so a raw
  margin of 0.0135 becomes a capped margin of 0.0037. Exact greedy needs a bound that
  resolves that, or the full head.
- **Sampled top-p** needs the whole distribution: `sample_logits` applies the last-64
  repetition penalty, divides by temperature, exponentiates all 200,058, sorts for top-p,
  and renormalises. A 32K subset changes the partition function and the top-p cutoff. It
  is not exact even in principle; the user's instruction not to use a candidate list for
  sampling is correct.

## 3. The bounds, measured on the real head and real `finaln`

Write the exact logit of row `r` as

```
z_r = sum_{b=0}^{8} sum_{s=0}^{7} d_{r,b,s} sum_{i=0}^{31} q_{r,b,s,i} x_{b,s,i}
```

with `q` the signed IQ4 code and `d*(ls-32)` the sub-block scale. The following are valid
upper bounds for any row. All were evaluated for all 201,024 rows on
`engine-16kq1.finaln` (x norm 162.18, raw max 41.984). The row-norm lower bound was also
checked on the other seven finaln/logits pairs (x norm 157.4-162.2, raw max 35.5-42.0)
and exceeds their raw max in every case; the block/sub-block margins on the engine pair
are 3.4x and 2.9x, so the other pairs' ~3% lower x norm cannot close them.

| Bound | Formula | Min over rows | Raw max | Rows with bound >= max | Fallback |
|---|---|---:|---:|---:|---:|
| Row norm (Cauchy-Schwarz) | `‖w_r‖ · ‖x‖` | **161.0** | 41.98 | **201,024 / 201,024** | 100% |
| 9 block norms | `Σ_b ‖w_{r,b}‖ · ‖x_b‖` | **142.1** | 41.98 | **201,024 / 201,024** | 100% |
| 72 sub-block norms | `Σ_{b,s} ‖w_{r,b,s}‖ · ‖x_{b,s}‖` | **120.7** | 41.98 | **201,024 / 201,024** | 100% |
| Low-rank rank-64 + residual | `abs(<U_r,Vx>) + ‖R_r‖ · ‖x‖` | sample residual 0.906; bound ~147 | 41.98 | sample rows all included | ~100% (sample) |
| Low-rank rank-1024 + residual | same | sample residual 0.329; bound ~53 | 41.98 | sample rows all included | ~100% (sample) |

The row norms are the reason: IQ4_XS rows are **0.993-1.009** (mean ~1.000), so
`||w_r|| * ||x||` is 161 for every row, 3.8x the raw max. Block and sub-block Cauchy
bounds are tighter per unit but still 120-142. The low-rank spectrum is flat on a
2,048-row sample: rank 64 captures **18.0%** of the energy (residual 0.906), rank 1024
captures **89.2%** (residual 0.329); a rank-1024 sketch itself is 201,024 x 1024 x 2 B =
**411 MB**, larger than the head, so it is not cheap.

The required residual for a zero-mean sketch to prune is `raw_max / ||x|| ~= 0.26` of the
row norm. Rank 1024 is 0.329; rank 64 is 0.906. A 4-bit row sketch is 1,152 B/row =
**231.6 MB**, only 6% below the 246 MB head and still needs a residual bound; an 8-bit
sketch is 463 MB, worse than the head. There is no cheap exact bound in this family.

**Failure mode.** The bound is conservative: a row whose bound exceeds the included max
is kept, not proven to win. When the bound excludes nothing, the algorithm must fall back
to the full head. The real logits make this worse: `serve-16kq1d1.step0` has top1
**25.5646**, top2 **25.5609**, capped margin **0.0037** (raw margin **0.0135**). A sketch
whose error exceeds 0.004 can change the token; the IQ4_XS dequant itself is exact to
3.5e-6, but any cheaper sketch is far above that.

**Heuristic recall, for context only (not a bound).** Six ref-logits dumps have matching
prompt ID files on disk. The prompt distinct sets are 192-2,787 tokens; the argmax is
inside the prompt set in **6/6** dumps, so a prompt-unigram list would have 0 fallback on
those six. That is why the lever looks plausible for document QA, and it is not exactness:
`serve-16kq1d1` is a near-tie between tokens 149879 and 13, both in the prompt; a list that
includes one but not the other is still wrong. The token-bank51 log contains hashes and
argmaxes, not the 200K logits, so its recall is unmeasured.

## 4. Arithmetic

Full head: 246.05 MB / 2.02 ms = **121.8 GB/s**.

| Item | Bytes | ms at 121.8 GB/s | Note |
|---|---:|---:|---|
| Full head | 246.05 MB | 2.020 | measured |
| 32K candidate rows | 40.11 MB | 0.329 | theoretical, if the list is correct |
| 8K candidate rows | 10.03 MB | 0.082 | |
| Row-norm sketch | 0.80 MB | 0.007 + scan | 201K x f32 |
| 9 block norms | 3.62 MB | 0.030 + scan | 201K x 9 f16 |
| 72 sub-block norms | 28.95 MB | 0.238 + scan | 201K x 72 f16 |
| rank-64 U + residual | 26.8 MB | 0.220 + scan | 201K x 64 f16, plus V |
| 4-bit row sketch | 231.6 MB | 1.90 | no byte win |
| 8-bit row sketch | 463.1 MB | 3.80 | worse than head |

**Expected fallback on the real logits is 100%** for the three exact norm bounds: the
smallest (sub-block, 120.7) is still 2.9x the raw max 41.98, so no row can be excluded.
The low-rank sample is also above the max on every sampled row, but it is not a per-row
certificate. The cost is therefore full head **2.02 ms + 0.007-0.238 ms** of sketch,
i.e. **-0.007 to -0.238 ms net** (a loss), not -1.4 to -2.3 ms. If the 32K list is read
before the fallback check, add 0.329 ms, making it worse.

A **static** 32K list (no bound) has expected cost `0.329 + q * 2.02` ms, where `q` is the
miss rate. Break-even against the full head is `q = 0.837` (recall 16.3%, the random
rate); a 1.0 ms saving needs `q <= 0.342` (recall >=65.8%); a 1.5 ms saving needs
`q <= 0.094` (recall >=90.6%); the full 1.69 ms saving needs `q = 0` (recall 100%). A
99.5% recall still makes 1 token in 200 wrong and is not exact. No stored 32K list exists
to measure recall; the ref-logits dumps have the full 200,058 logits, but the list
definition is not saved, so its recall remains unmeasured (same conclusion as
`docs/lever-audit.md` 1.2).

`results/raw/token-bank51-verify.log` contains logits **hashes and argmaxes**, not the
200K logits. The 200K logits used here are `results/ref-logits/*.logits.f32` (200,058
each) with matching `*.finaln.f32`; that is the real data.

## 5. Honest alternatives

1. **Keep the full head for greedy.** 246.05 MB / 2.02 ms is the exact cost; there is no
   proved 0.2 GB cut. This is the only exact option without training.
2. **Candidate list for sampled top-p: no.** It changes the distribution and the top-p
   cutoff; the plan already says this is not acceptable. Do not ship it.
3. **Drop the item from the queue.** Mark the 32K list "heuristic, recall unmeasured,
   not exact"; it should not be counted as a -1.4/-2.26 ms lever.
4. **A learned/trained bound is a separate project.** A cluster tree or a learned
   per-row certificate could be trained to make a verifiable upper bound tight; that is
   training plus a validation campaign, not an inference patch. It is not justified for
   2 ms at the current head rate.

## 6. What would change the verdict

- A **certified** per-row bound with residual norm < 0.26 of the row norm on every row,
  and a sketch whose bytes plus scan are below the 246 MB head. None of the cheap bounds
  above is close.
- A **measured 100% argmax recall** list on a held-out 4K/32K/500K logit set, plus a
  fallback that detects misses. A static list with recall <100% is an approximation, not
  an exact greedy path; the 0.0037 near-tie shows the risk.
- A **different head representation** where the rows are not near-uniform (e.g., a
  low-rank or clustered head trained with a certified bound). That is a model change.

## 7. Reproduce

The analysis is CPU-only; no engine code was edited. The head dequant and bound
arithmetic are reproducible from:

- `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` (`output.weight`, IQ4_XS, 201,024 x 2,304)
- `results/ref-logits/engine-16kq1.finaln.f32` + `.logits.f32`
- `results/ref-logits/serve-16kq1d1.step0.finaln.f32` + `.logits.f32`
- `scripts/gguf_inventory.py` (tensor table/offset)
- `rust-engine/shaders/iq4xs_gemv_warp.comp` (row/block layout)
- `rust-engine/src/bin/head-test.rs` (CPU/GPU exactness, softcap, tie rule)

The bound counts were computed by dequantising all 201,024 rows in 4,096-row chunks and
evaluating the four bounds against the raw max recovered from the capped logits. The
dequant check on the top row is 3.5e-6 max_abs; the bounds are therefore on the actual
head, not a proxy.
