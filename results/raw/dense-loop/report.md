# The dense/loop 20.42 ms at m=1: bytes, barriers, and the smallest patches

Status: **CPU-only audit. No GPU job was launched, nothing was built, no source file was
edited, nothing was committed.** Only this file was written.

Scope: the `dense / loop` row of the m=1 500K decode token —
`pre 11.39 + post 5.84 + ctrl j=0..2 2.17 + mix/hist 1.02 = 20.42 ms`
(`results/raw/weight-path/bench-cum.txt:27-36`). The token it belongs to is the all-fast
arm (60.31 ms baseline). Today's token is **64 ms dense / 57 ms with `INKLING_FAST_FFNCTRL`**
(commit `8f3dc06`: "best token 57 ms / 16.7 tok/s with the fast control"), so the row is
**36 % of the 57 ms token** and 28.98/64 = **45 % of the 64 ms one** once the separate
FFN-control j=3 term (8.56 ms) is added. The 8.56 ms row is *not* analysed here except as a
neighbour; `docs/weight-path.md` §"Task 1" owns it.

Label convention, used on every number:

| tag | meaning |
|---|---|
| **[M]** | measured, raw artifact cited |
| **[C]** | counted from the source in this session (line refs given) |
| **[A]** | arithmetic on a measured per-byte rate or per-command cost |
| **[P]** | projected, not measured |

Read for this report: `docs/m1-audit.md`, `docs/weight-path.md`, `docs/engine-graph.md`,
`results/raw/m1-residue/report.md`, `results/raw/llm-asm/report.md`,
`results/raw/bar-overnight/report.md`, `results/raw/weight-path/bench-all.err`,
`bench-cum.txt`, `results/raw/token-bank51-verify.log`,
`rust-engine/src/bin/serve-500k.rs`, `prefill-chain.rs`, and the shaders named below.

---

## 1. Bottom line

The 20.42 ms is **not** a bandwidth problem and **not** an occupancy problem. It is
**10.07 ms of weight bytes at the box's measured read ceiling plus 10.35 ms of m=1 graph
latency** — and the latency half is made of three things, none of which a kernel *rate* fix
can reach:

| term | ms | share | what it is | reachable by |
|---|---:|---:|---|---|
| weight bytes at 140.6 GB/s | **10.07** [A] | 49 % | 1.416 GB of q/k/v/o/rel/sink/gate + ctrl F32 | **fewer bytes only** (not a kernel) |
| non-weight kernels (RMS, clip/rot, conv, q4 append, sigmul, hist) | **2.18** [M] | 11 % | 1,632 tiny dispatches, < 0.1 ms of actual ALU | kernel fusion |
| pipeline barriers | **3.30** [A] | 16 % | 892 × 3.7 µs; only 68 are deletable | kernel fusion (not merging) |
| dispatch launch + exposed dependency latency | **4.87** [P] | 24 % | the residual, consistent with the token-wide 8.18 ms hot/cold bridge | kernel fusion |

The single most important measured fact: **the dense GEMVs are already at the read
plateau.** q runs at 136 GB/s and the whole dense read was measured at 142 GB/s against a
140.6 GB/s cold stream (`docs/weight-path.md:924-928`, `:705`). There is no GB/s left in
them. The fast multi-row kernels measure 1.28-2.76× *isolated* (`docs/m1-audit.md:187-200`)
but only **3.0 ms / 2.9 % in-token** (`docs/m1-residue.md:281`), because the in-token kernel
was already at the ceiling.

So the fixable/irreducible split is:

* **Irreducible at this representation: 10.07 ms (49 %)** — 1.416 GB at 140.6 GB/s.
  Nothing in the kernel space moves it; only fewer bytes per token does.
* **Fixable without touching a reduction tree: 1.8-2.5 ms** — five patches (four fusions and
  one barrier delete), each of which removes dispatches *and* barriers (the barrier delete
  list is exhausted: 0.25 ms left, `1466a02`).
* **Fixable only by changing summation order: +3.0 ms** — the dense GEMV remap, which is
  QA-blocked at 16K (`docs/regression-bisect.md:255-266`).
* **Not fixable without a graph change: the remaining 7.8-8.5 ms.** Vulkan pipeline barriers
  are submission-global, so 1,675 full barriers make the token a serial chain of GPU stage
  latencies. The only lever is fewer, bigger dispatches — which is why every patch below is a
  *fusion*, not a merge and not an occupancy fix.

---

## 2. The byte basis — 1.416 GB, not 1.64 GB

`docs/m1-residue.md:85` attributes "1.64-1.70 GB" to this row. Two of its three parts do
not belong to it:

| part | quoted | correct for this row | why |
|---|---:|---:|---|
| attention weights (q,k,v,o,rel,sink,gate) | 1.244 | **1.244** | 48 visits, unchanged [M] `docs/ptq-2026.md:32-39` |
| loop control | 0.341 | **0.170** | `ptq` counts 3 passes × 4 j; decode runs control on **24 visits** (pass 1,2) and **j=0..2 only** here — j=3's 56.6 MB belongs to the 8.56 ms row [C] |
| "dense FFN" | 0.059 | **0** | that 0.059 GB is `ffn_gate_inp` (router, 48 × 1.18 MB = 56.6 MB) and is already inside the router/lookup row [C] `docs/weight-path.md:874` |
| dynk/dynv | — | **0.0024** | 2 × 32 × 2304 × 4 B × 4 visits [C] |
| **total** | 1.644 | **1.416** | |

Arithmetic [C]: ctrl = 4 × 64 × 2304 × 4 B = 2.359 MB per j; j=0..2 × 24 visits =
7.078 MB × 24 = **169.87 MB**. Attention weights split q/k/v/gate/rel/sink = 73.68 % vs
o = 26.32 % of the row-parameter count (3072+1024+1024+3072+384+24 : 2304×3072).

Consequence: the rate is **69.4 GB/s**, not the 80 GB/s in the briefing, and the floor is
**10.07 ms**, not 11.7. The quoted 80 GB/s over-counted the bytes by 16 %.

> The two numbers that *are* right in the briefing: 20.42 ms and the sub-phase split. The
> 1.64 GB basis is the only correction.

---

## 3. Sub-phase decomposition

All per-kernel µs are the **hot-repeat marginal** from `bench-all.err:39-71`
(`(N=5 − N=1)/4/occ`); all "measured ms" for a phase are the **cumulative ablation**
(`bench-cum.txt:28-35`). The two methods measure different things and the difference is the
subject of §4.

### 3.1 The table

| phase | bytes [A] | measured ms [M] | implied GB/s | floor @140.6 | excess | verdict |
|---|---:|---:|---:|---:|---:|---|
| pre | 0.919 | **11.39** | 80.7 | 6.54 | **4.85** | small-kernel latency + barriers |
| post | 0.327 | **5.84** | 56.1 | 2.33 | **3.51** | barriers + 3-kernel chain |
| ctrl j=0..2 | 0.170 | **2.17** | 78.3 | 1.21 | **0.96** | **at the byte floor** (see 3.4) |
| mix + hist | 0.000 | **1.02** | — | 0 | **1.02** | pure latency |
| **row** | **1.416** | **20.42** | **69.4** | **10.07** | **10.35** | |

### 3.2 pre — 11.39 ms, 0.919 GB, 80.7 GB/s

Kernel shapes at m=1 [C]:

| kernel | file:line | lanes | workgroups | WG barriers |
|---|---|---:|---:|---:|
| q, gate (Q8_0) | `q8_0_gemv.comp:5,45-55` | 64 | 3072 each | 7 |
| k, v (Q8_0) | same | 64 | 1024 each (skipped on 4 `kv_ro` visits) | 7 |
| rel (Q8_0, 384 rows) | same | 64 | 384 | 7 |
| sink (F32, 24 rows) | `f32_gemv.comp:5` | 64 | 24 | 7 |
| q/gate/rel on Q6_K/Q5_K/Q4_K layers | `q6_k_gemv.comp:5,35-61` | 64 | n_rows | 7 |
| norms (3 per visit) | `rms_rows.comp:3,26-30` | 256 | **1 each** | 9 |
| head_q, head_r (clip + optional WHT) | `head_norm_rot.comp:15,48-54` | 128 | (1, 24) | 7 (+7 WHT; WHT off by default, `prefill-chain.rs:108`) |
| conv_k, conv_v | `conv_rows.comp:10` | 256 | 4 (1024 channels) | 0 |
| append_k, append_v | `q4_append_rows.comp:8` | 64 | **1** (32 of 64 active) | 0 |

Hot-slope budget [M] (`bench-all.err:40-50`): q 2.802, gate 2.975, k 1.143, v 0.411,
rel 0.043, sink 0.049, dyn 0.078, norms 1.177, headqr 0.057, conv 0.235, append 0.331 =
**9.30 ms**. Ablation says 11.39. Of the 4.85 excess over the byte floor:

* **1.80 ms** is the nine non-weight dispatches per visit (norms 1.18 + headqr 0.06 +
  conv 0.24 + append 0.33) [M]. Their ALU is < 0.05 ms — this is launch and dependency
  latency, at roughly 8 µs per 1-WG kernel against a 2.44 µs dispatch floor.
* **0.89 ms** is the five barriers × 48 at 3.7 µs [A]. All five are true RAW
  (`serve-500k.rs:2536,2556,2573,2578,2607`) and none is deletable without fusing.
* **0.96 ms** is the GEMV part running at 122.5 GB/s hot instead of 140.6 [A].
* **1.20 ms** is unexplained (ablation-order / cold-vs-hot) — called out in §6.

> Why the norms cost 24.5 µs for three 1-WG kernels: `rms_rows.comp` reads 2304 floats with
> 256 threads and runs an eight-step shared-memory tree, so it is ~1 µs of work behind ~7 µs
> of launch + one-workgroup occupancy. Fusing the three planes into one 3-WG dispatch is the
> largest single item in P4 (§5).

### 3.3 post — 5.84 ms, 0.327 GB, 56.1 GB/s

| kernel | file:line | lanes | workgroups | WG barriers |
|---|---|---:|---:|---:|
| sigmul | `sigmoid_mul.comp:4` | 64 | 48 | 0 |
| O GEMV (Q8_0, k=3072) | `q8_0_gemv.comp:5` | 64 | 2304 | 7 |
| conv_post | `conv_rows.comp:10` | 256 | 9 | 0 |
| add / copy | `add_rows.comp:4` | 256 | 36 | 0 |

Four dispatches and **four pipeline barriers** per visit (`serve-500k.rs:2296,2299,2304,2313`).
The O GEMV is the only byte carrier: 0.327 GB at the 140.6 floor is 2.33 ms, and the hot
slope (37.17 µs × 48 = 1.78 ms) is *faster* than the floor, i.e. L2-hot on repeats — the
cold O is the 57 µs/visit that 0.327 GB implies [A]. The remaining 3.51 ms excess is:

* cold O vs hot slope: **+0.95** [A]
* four barriers: **0.71** [A]
* three tiny kernels + their two intra-block barriers: **0.20** [M] (`ffnpost` slope
  4.19 µs/visit; it wraps sigmul and the conv+add pair, so one occurrence is
  sigmul + conv + add + 2 barriers)
* **1.65** unexplained [P]

This is the worst-closing row in the table and the one where the ablation-order bias is
largest, because it is measured third, after attention and pre have been removed (§6).

### 3.4 ctrl j=0..2 — 2.17 ms, 0.170 GB, 78.3 GB/s

Path: `record_ctrl_grp` (default, `serve-500k.rs:2204-2245`) — five stage-grouped barriers
for all three j's, then one consumer barrier (`:2682`). Each stage: msg+copy → pair+down_cur+
down_msg → add → gain/forget → apply, with the four F32 GEMVs on `f32_gemv.comp` (64 lanes,
grid 64 or 2304, 7 WG barriers).

The measured hot slope is **50.49 µs/visit × 24 = 1.212 ms**, and 0.170 GB / 140.6 GB/s =
**1.208 ms**. The control block is **at the byte floor to within 0.3 %**, barriers included.
Its 0.96 ms ablation excess is entirely order/latency, and the row has **no kernel lever**
except the 0.15 ms `add` fold in §5. (This is the same conclusion as `docs/bar-cut.md`: the
five stages are true RAW within each j and 15 → 5 barriers was the only merge available; it
landed and measured 78 → 77 ms.)

### 3.5 mix + hist — 1.02 ms, zero bytes

5 dispatches (1 depth mix + 4 `hist_step`) and 3 pipeline barriers per visit:
`depth_mix_rows.comp` (256 lanes, grid (1,nq), ~10 WG barriers per state) and four
`hist_step.comp` 1-WG dispatches (`:2865`), then the tail barrier (`:2893`). Hot slopes:
mix 1.05 + hist 2.77 = 3.82 µs/visit = **0.18 ms** [M].
**1.02 ms for zero bytes** — this row is 100 % launch/dependency latency and is the clearest
proof that the phase total is not a byte term. 0.16 ms of it is a provably redundant barrier
(§5, P6).

---

## 4. Where the 10.35 ms of non-byte time actually is

Three independent measurements bound it, and they agree:

1. **Command count.** 1,675 barriers and 2,912 dispatches per token [M,
   `speed-qa3/s2611923443488327891-ffnctrl.err`]. The dense/loop phases own ~19 barriers and
   ~34 non-GEMV dispatches per visit [C]: copy_pre 1, mix 1, ctrl 5, pre 5, post 4, ffnmix 1,
   hist 1, tail 1 = 19 (minus the 20 elided `copy_pre` barriers) → **892 barriers**, and
   ~34 tiny dispatches → **1,632 of the token's 2,912 dispatches (56 %)**. At the measured
   marginals that is 892 × 3.7 µs = **3.30 ms** [A] and 1,632 × 2.44 µs = **3.98 ms** [A].
2. **The landed scratch cut.** 240 barriers removed for **1 ms measured** (77 vs 78 ms,
   identical transcripts, QA 10/10) = 4.17 µs/barrier [M, `41c5928`, `docs/bar-cut.md`
   §"G3"]. So 3.7 µs is the right multiplier at this graph shape, not an over-estimate.
3. **The token-wide bridge.** The hot-slope sum is 50.89 ms and the token 59.07 ms — an
   8.18 ms hot/cold + barrier bridge [M, `docs/weight-path.md:142`]. The dense/loop share of
   the barrier count is 53 %, i.e. ~4.4 ms of that bridge, which is the same order as
   (3.30 + part of 3.98).

Put together: 10.07 bytes + 2.18 non-weight kernels + 3.30 barriers + 4.87 launch/latency =
20.42 ms. The 4.87 is the least certain term and it is **not** attributable to bytes: the
phase slopes sum to 12.68 ms against a 20.42 ms ablation, and the 7.74 ms difference has the
same shape as the token's own 8.18 ms method bias.

**This is the number that kills the "occupancy" hypothesis.** q's default kernel launches
3,072 workgroups of 64 threads = 6,144 warps, i.e. 4.3 occupancy waves at the 40-wave/CU
limit on 36 CUs, and still measures 136 GB/s. Q6_K at k=2304 uses **9 of 64 lanes**
(`q6_k_gemv.comp:35`, `for b = tid; b < 9`) and measures the same 136 GB/s, because 3,072
independent workgroups × 9 lanes is already enough memory-level parallelism. The lane waste
costs scheduling slots, not bandwidth — which is exactly why the isolated 2.4× of the
28-row kernel collapses to 2.9 % in-token.

---

## 5. Patch ranking

Ordered by expected ms on the 20.42 row. "Exact" means bit-identical outputs (same per-row
summation order, same elementwise expressions); every QA loss this project has measured on
this path came from a **reduction-tree change**, never from a dispatch merge — the control
scratch merge was 0 differ and QA 10/10 (`41c5928`).

| # | patch | sites | ms | basis | exact? | QA gate |
|---:|---|---:|---:|---|---|---|
| **P1** | **Dense GEMV remap** (`INKLING_DENSE_FAST=1`: warp-per-row Q8, 28/21-row K-types) | 7/visit | **3.0** | [M] 108→105 ms at bank 1.6 GB; 3.1 [P] at 4.75 GB | **no** — 32-lane tree | drops 16K q16d1; opt-in, blocked |
| **P2** | **Fused post chain**: sigmul + O + post-conv + residual add → 1 dispatch, 1 barrier | 48 | **0.20 / 0.88 / ≤2.3** | [M] marginal / [A] command count / [P] if §3.3's 1.65 is these kernels | **yes** if built from `q8_0_gemv.comp` | logits hash + 24/30 |
| **P3** | Append K/V folded into head_k/head_v | 44 | **0.38** | [A] 2 dispatch + 1 barrier @ 44 | yes (same `f16_rne`, same clamp) | logits hash |
| **P4** | Small folds: norms 3→1, hist 4→1, conv_k+v, head_q+r, head_k+v | 48 | **0.94** | [A] 8 dispatch/visit removed | yes | logits hash |
| **P5** | ctrl `add` folded into `down_msg` | 24 | **0.15** | [A] 1 dispatch + 1 barrier | yes (`a+b` same order) | logits hash |
| **P6** | Delete `hist_step → copy_post` barrier on the 44 visits whose `copy_post` has no hist range | 44 | **0.16** | [A] 44 × 3.7 µs; [C] `bar-overnight` §3.2(a) | yes (pure ordering) | barrier counter |
| **P7** | Any further barrier merge | — | **≤0.25** | [C]+[A] `1466a02`: only 68 deletable barriers remain | yes | — |
| **P8** | SiTU/SiLU fused into the GU expert epilogue (llm.asm #2) | 48 | **0.25** | [M] `situ` slope 5.30 µs × 48 | yes (copy the `situ_rows` formula) | — |
| **P9** | K-split GEMV with a documented tree (llm.asm #1) | 104 | **0** here / 7.9 on the j=3 row | [M] 8.56→0.62 exists, 22/30 | **no** | 22/30 vs 24/30 |
| **P10** | Occupancy / wave / rows-per-WG work on the dense GEMVs | — | **~0** | [M] already 136-142 GB/s | varies | — |

Notes that decide the ranking:

* **P1 is the only >1 ms item and it is QA-blocked.** Its price is not the kernel, it is the
  summation order: the warp-per-row tree is 32-lane, the reference is a 64-lane tree, and a
  pure order change already measured 22/30 vs 24/30 on this model
  (`docs/autonomous-log.md:7082`). Do not re-open it without a 3-seed run.
* **P2 is the first patch worth measuring** even though P6 is smaller, because P6's 0.16 ms
  is below the ±0.3-0.5 ms p50 noise and can only be proven by the barrier counter. P2 is
  the only patch whose delta the existing `--bench-cum` post row can resolve.
* **P8 is outside this row.** It touches the experts (6.84 ms), not the 20.42. Its measured
  bound is 0.25 ms, not the −1.2 ms in `results/raw/llm-asm/report.md:159`: that upper bound
  assumes the whole dispatch+barrier marginal (6.17 µs) is exposed, and the measured
  `ffnpost` block (3 dispatches + 2 barriers = 4.19 µs) shows the in-graph marginal is
  smaller than the NOP floor, not larger.
* **P9 does not touch this row.** The 20.42 ms carries no row-tiled GEMM at all — the 104
  m<8 launches are the j=3 control (96) and dynk/dynv (8), which the 8.56 ms row owns. A
  K-split GEMV applied to q/gate buys nothing because they are already at the read plateau.
* **P10 is a negative result worth recording.** `q6_k_gemv_fast` at 28 rows/WG is a
  single-wave launch (110 WGs × 256 threads = 880 warps = 24 warps/CU) and reads 2.4× faster
  in isolation, yet the in-token dense pair is 3.0 ms / 2.9 %. Occupancy is not the binding
  term at m=1; the serial small-kernel chain is.

**Sum of the exact patches (P2 low + P3 + P4 + P5 + P6) = 1.83 ms;
P2 high = 2.51 ms.** With P1, 4.8-5.5 ms. That leaves 7.8-8.5 ms of the 10.35 ms excess
reachable only by a graph change (§8).

---

## 6. Honesty notes

* **The 4.87 ms "launch + latency" row is a residual, not a measurement.** It is what is
  left after bytes (10.07, arithmetic), the measured non-weight kernels (2.18, `bench-all.err`
  slopes) and counted barriers (3.30, 892 × 3.7 µs). It is consistent with 1,632 tiny
  dispatches at 2.4-3.1 µs and with 53 % of the token's 8.18 ms bridge, but it is not
  independently measured and it is the largest soft number in this report.
* **The per-phase split is a fixed-order cumulative ablation** (`bench-cum.txt`), so a row's
  value includes the exposure it creates for the rows after it. That is why `post` closes to
  55 % and `pre` to 89 %: `post` is measured third, when attention and pre no longer hide
  anything. The row total (20.42) is solid; the split between `post` and `ctrl` is not.
* **The 20.42 ms was measured on the all-fast arm (60.31 ms).** The current 57 ms token has
  the j=3 control on the fast path, which changes the graph shape slightly. The dense weights
  and the 48 visits are unchanged, so the row is expected to be unchanged, but it has not
  been re-ablated on today's binary.
* **`norms` is declared at 64 occurrences** (`serve-500k.rs:4060`) while the code dispatches
  136 times (44 visits × 3 + 4 `kv_ro` visits × 1) [C]. This report uses 48 blocks
  (1.18 ms), the conservative reading; 64 would make it 1.57 ms and shrink the residual.
* **The cold O GEMV is inferred**, not measured: 0.327 GB / 140.6 GB/s = 57 µs/visit vs the
  37.17 µs hot slope. The 0.95 ms correction follows from that. If O is genuinely at
  183 GB/s cold, §3.3's unexplained term grows to 2.6 ms and P2's upper bound grows with it.
* **No patch in this report was built or run.** P2's bracket (0.20-2.3 ms) is the honest
  width of an unbuilt fusion; the low end is measured, the high end is a hypothesis about
  where §3.3's unexplained 1.65 ms lives.
* **The 140.6 GB/s ceiling is the box's measured cold read rate**, not a spec number
  (`docs/weight-path.md:701-712`). It is what makes 10.07 ms a floor rather than a target.

---

## 7. The smallest first patch, and the exact A/B

### 7.1 Smallest (4 lines, zero risk, bit-exact)

Delete the `hist_step → copy_post` barrier on the 44 visits where `copy_post` has no history
range. Patch shape (from `results/raw/bar-overnight/report.md` §4, top 3):

```rust
// serve-500k.rs:2862-2872
 if !abl(A_HIST) {
     for h in vp.hist.iter().flatten() { gpu.dispatch(cmd, &h.0, ...); }
-    gpu.barrier(cmd);
+    let post_reads_hist = sh.is_some()
+        && (v.shared && v.pass == 2 || is_sg && v.pass == 0);
+    if post_reads_hist { gpu.barrier(cmd); }
     if let Some((p, push)) = &vp.copy_post { gpu.dispatch(cmd, p, ...); }
 }
```

Why it is safe [C]: between `:2868` and the tail barrier `:2893` the only dispatches are the
four `hist_step` kernels (writing `l.hist_*`) and `copy_post`, whose range set is
`[dffnout → prev]` + optionally `[dffnout → block_out]` + the hist ranges **only** on
`shared && pass==2` (il 11/17) and `is_sg && pass==0` (il 11/17) — `build_visit_pipes`,
`serve-500k.rs:2461-2485`. `dffnout` is already ordered by the `ffnadd` barrier at `:2859`.
On the other 44 visits the tail barrier at `:2893` already orders the `hist_step` writes
before the next visit's `conv` read.

Value: **0.16 ms [A]** (44 × 3.7 µs). Gate, in order (both `INKLING_HIST_BAR` arms are the
proposed gate env; neither exists yet):

```powershell
# 1. counter: 1,651 -> 1,607 emitted barriers, 0 diff on the cum table
scripts/m1-audit.ps1 -Tag histbar-on  -Mode rpt -ServeArgs "--bench-cum" -Extra "INKLING_HIST_BAR=1"
scripts/m1-audit.ps1 -Tag histbar-off -Mode rpt -ServeArgs "--bench-cum" -Extra "INKLING_HIST_BAR=0"
# expect: `commands/token: ... barrier 1651` vs `1607`; `cum -mixhist` 1.02 ms in both
# 2. bit-identity of the token stream
scripts/m1-audit.ps1 -Tag histbar-off -Mode dump -Extra "INKLING_HIST_BAR=0"
# expect: the 8 logits hashes equal the -Mode dump baseline
```

Do **not** claim the 0.16 ms from a p50 pair — it is below this box's noise. Claim the
counter and the absence of a regression.

### 7.2 First patch that pays (and is measurable)

**P2, the fused post chain.** One new shader, `q8_0_gemv_post.comp`, = `q8_0_gemv.comp`
verbatim (64 lanes, one row per workgroup, the same 72-block `for b = tid; b < n_blocks`
partial and the same six-step tree) plus the epilogue that already exists in
`q8_0_gemv_warps_gated.comp:40,72-73` — with the **four-tap conv history** added, which the
shipped gated kernel omits (it hard-codes `h0=h1=h2=0`, i.e. token 0 only, `:5`). Inputs:
`xq` (dq), `gate` (dgate), `hist_post` (3 rows), `prev`, `pc`; output: `res` (or the block
copy). Sibling variants for Q6_K/Q5_K O layers (42 Q8, 1 Q6, 5 Q5 per `docs/m1-audit.md:126`).

It replaces four dispatches and four barriers with one dispatch and one barrier
(`serve-500k.rs:2290-2313`) while keeping every row's summation order and every elementwise
expression identical — the same class of change as the control-scratch merge that measured
0 differ, QA 10/10, 78 → 77 ms.

```powershell
# same binary, two arms, 500K srv30, alternating; the cum branch runs first and returns,
# so this is a cum-only run (serve-500k.rs:5265). INKLING_FUSED_POST is the proposed gate.
scripts/m1-audit.ps1 -Tag dpost-off -Mode rpt -ServeArgs "--bench-cum" -Extra "INKLING_FUSED_POST=0"
scripts/m1-audit.ps1 -Tag dpost-on  -Mode rpt -ServeArgs "--bench-cum" -Extra "INKLING_FUSED_POST=1"
# read: `cum -post  p50  5.84 ms`  ->  <= 4.9 ms ; dispatches 2912 -> 2768 ; barriers 1651 -> 1507
#      (`cum baseline` must move by the same amount, not more)

# exactness gate (bit compare, not cos)
scripts/m1-audit.ps1 -Tag dpost-off -Mode dump -Extra "INKLING_FUSED_POST=0"
scripts/m1-audit.ps1 -Tag dpost-on  -Mode dump -Extra "INKLING_FUSED_POST=1"
# expect: identical 8 logits hashes, `logits nan=0/200058`

# quality gate: 16K q16d1, 3 seeds, 10 questions; dense reference is 24/30
scripts/bisect-qa.ps1 -Tag dpost-qa -Worktree . -Extra "INKLING_FUSED_POST=1"
```

Accept, and label which: **post row ≤ 5.64 ms** is the guaranteed floor from command count
alone (0.20 ms); **≤ 4.9 ms** confirms the high end (0.94 ms) and would mean §3.3's
unexplained 1.65 ms really is those three kernels. Dispatches −144, barriers −144, identical
logits hashes, **24/30** (not 22/30). Reject on any hash difference or a QA drop — a
post-chain fusion has no arithmetic reason to move a single bit, so any movement is a bug,
not a trade.

---

## 8. After the patches: what is left, and what would move it

If P2-P6 land, the row projects to **17.9-18.6 ms**, and 10.07 of that is still bytes. The
**7.8-8.5 ms** of non-byte time that survives is ~604 barriers (~2.2 ms), ~960 tiny
dispatches (~2.3 ms) and ~3.3-4.0 ms of exposed chain latency. None of the three following
attacks reaches it, and this is the one structural conclusion worth carrying forward:

* **Not by merging barriers.** Only 68 of 1,675 are deletable (`1466a02`); the other 1,607
  are true RAW.
* **Not by occupancy or waves.** The kernels are at 136-142 GB/s of a 140.6 GB/s stream.
* **Not by per-buffer dependencies.** A Vulkan pipeline barrier is a submission-global
  execution dependency, so "run conv while q is in flight" is not expressible inside one
  command buffer. The graph is a serial chain and stays one.

The two things that *would* move it:

1. **Fewer bytes.** 1.244 GB of the 1.416 GB is attention weights at 7.26 bpw from an 8.5-bit
   source. `docs/ptq-2026.md:77-78` screens the candidates: attention 7.26 → 4.25 (IQ4_XS)
   takes 1.244 → 0.728 GB, F32 → F16 control takes 0.170 → 0.085 GB. On this row that is
   **−0.60 GB**, i.e. **−3.5 to −4.3 ms [P]** (10.07 → 5.8-6.6 ms: the low end uses the
   head's measured IQ4_XS rate of 122 GB/s, `docs/m1-residue.md:89`, the high end the 140.6
   plateau). Quality-gated by PPL + 16K QA, and it needs an IQ4_XS dense GEMV that keeps up
   with the 140 GB/s stream.
2. **A persistent / megakernel graph** that walks the 48 visits without a barrier per stage.
   Not built, not in this report, and the largest remaining item once the fusions land.

Both are representation changes, not kernel tuning — which is the same conclusion the
weight-path work reached for the experts: at m=1 this box's bottleneck has moved from
arithmetic to the number of serialised GPU stages and the number of bytes each stage reads.
