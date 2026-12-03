# The m=1 dispatch/overhead residue in the 500K token

Status: CPU-only audit. No GPU job was launched, no source file was edited, nothing was
committed. Every number below is either quoted from an existing raw log (marked **[M]**) or
derived by arithmetic from quoted shapes/bytes (marked **[A]**); the few projections are
marked **[P]**.

Scope: the steady-state 500K decode token of `serve-500k` on `srv30` (499,995 keys), which
is an m=1 graph (one query row, 48 layer/loop visits). The question prefill is the same
m=1 token repeated 23-36 times and is called out separately.

Raw-log root: `results/raw/`. Code root: `rust-engine/`.

---

## Bottom line

1. **The token is still 104 row-tiled GEMMs at m=1.** The count is in the newest 500K logs:
   `m1-audit: ALARM 104 ... in token 0` (`results/raw/spec-verify/breakdown2.log:36`,
   `results/raw/spec-verify/breakdown3.log:36`, `results/raw/spec-verify/stage10.log:37`,
   `results/raw/token-freedbank.log:36`). The names/grids are in
   `results/raw/token-bank51-verify.log:46-59`: 24 x `ctrl_down_cur` (1,1,1),
   24 x `ctrl_down_msg` (1,1,1), 24 x `ctrl_gain` (18,1,1), 24 x `ctrl_forget` (18,1,1),
   4 x `dynk` (1,1,1), 4 x `dynv` (1,1,1) = **104**.
2. **The 104 cost 8.2-8.7 ms of a 67-68 ms token.** Arithmetic: 356.47 us/visit x 24 visits =
   **8.56 ms** (`results/raw/weight-path/bench-rpt-oldctrl.txt:53`). Same-session 500K pair:
   67.31 -> 59.07 ms = **8.24 ms** (`bench-rpt-oldctrl.txt:27` vs `results/raw/weight-path/bench-all.err:39`).
   Same-commit 16K pair: 59.8 -> 50.4 ms = **9.4 ms** (`results/raw/regression-bisect/ffnctrl-old-040f157.err:37-136`
   vs `ffnctrl-new-040f157.err:37-181`), and TTFT 2372 -> 2041 ms over 36 question tokens =
   **9.2 ms/token** in the same pair.
3. **The residue is 0.7% of the token's bytes and 12.7% of its time.** The 104 read
   58.98 MB/token (56.62 MB of F32 ctrl weights + 2.36 MB dyn) = 0.7% of 8.35 GB and 2.1% of
   the 2.811 GB weight term, but run at ~6.8 GB/s instead of the 140 GB/s cold plateau.
   At 140 GB/s the same bytes are 0.42 ms, so the excess is **~8.2 ms**.
4. **The fast removal already exists and is QA-blocked.** `INKLING_FAST_FFNCTRL=1` routes the
   four j=3 matrices through `f32_gemv` (`serve-500k.rs:2786-2789`), saves the 8 ms, and scores
   **8/10 vs 10/10** on the 16K q16d1 gate at the same commit/bank/seed
   (`ffnctrl-new-040f157.score.txt` vs `ffnctrl-old-040f157.score.txt`).
5. **The bit-exact removal is slower.** The P3 sequential GEMV is 312/312 bit-exact and
   10/10 QA, but measured **71-72 ms vs 67 ms** (`docs/m1-audit.md:667-677`,
   `results/raw/m1seq-p3c/g3b.log:120-122`). The 104 is therefore not "missing code": a
   bit-exact replacement exists, but its dependent FADD chain is 4-5 ms slower than the
   64-lane GEMM waste it removes.
6. **What is missing is the clean 500K same-binary A/B.** The `ab-clean` driver was written
   for it, but the m1 arm died at checkpoint load (`results/raw/ab-clean/m1-base-r1.err:23`)
   and the driver spent the rest of its 10-minute window waiting on a co-tenant
   (`results/raw/ab-clean/driver.log:10-70`). The 16K pair and the 500K dense pair are clean;
   the 500K 104 pair is cross-binary.

---

## 1. The m=1 token: measured terms

### 1.1 Which "500K token" is being decomposed

All are `srv30`, 499,995 keys, greedy unless noted. They are not the same machine window,
which is why the total moves:

| state | p50 | dispatch / barrier / copy | m1 audit | raw |
|---|---:|---|---|---|
| all-fast arm (0 GEMMs), 5 GB bank, Nov 29 | 60.31 (sum table) / 59.07 (rpt) | 2912 / 2104 / 89 | `clean: 0` | `results/raw/weight-path/bench-cum.txt:27`; `bench-all.err:20,39` |
| current default (104), 5 GB bank, Nov 30 09:52 | **67** | 2912 / 1915 / 89 | ALARM 104 | `results/raw/token-bank51-verify.log:152-153` |
| current default, freed bank, Nov 30 09:13 | **68** | 2912 / 1915 / 89 | ALARM 104 | `results/raw/token-freedbank.log:42-43` |
| current default, sustained window, Nov 30 11:20 | **78** | 2912 / 1915 / 89 | ALARM 104 | `results/raw/ab-clean/main-two-r1.err:122-123` |
| current default, Dec 3 sampled (temp 0.6, 257 forwards) | **75-77** | 2912 / 1915 / 89 | ALARM 104 | `results/raw/spec-verify/breakdown2.log:55,56,78,99` |

The 60.31 arm predates the barrier merges (2104 vs 1915 barriers), so its absolute is not the
current graph minus the 104; the *delta* is the valid number. The 78 ms row is the same code
and counts as the 67 ms row (the plan calls this machine state, not code:
`docs/plan-50.md:421-425`).

### 1.2 Reconciled additive table (the only table that sums to a measured total)

The project's 67.0 ms table (`docs/spec-verify.md:163-173`, from `docs/plan-50.md:396-410`) is
a hybrid: some rows are phase ablations, some are byte-times (dense/loop = 1.70 GB at
143 GB/s), and its copies row (3.3 ms) is superseded by the measured 0.27 ms. The additive
table below uses only the same-window cumulative ablation (`bench-cum.txt`, baseline
60.31 ms, drops sum to 58.06 + 2.25 residual) and swaps in the measured old j=3 control
(8.56) for the fast one (0.64). It sums to **68.22 ms**, against 67-68 ms measured on the
current default.

| term | ms | bytes attributed | rate / byte-time | raw citation | status |
|---|---:|---:|---|---|---|
| attention (8 global + 40 SWA, score plane included) | **24.76** | 5.971 GB + 0.111 GB staging | 241 GB/s | `bench-cum.txt:28`; 3.16 ms/visit x 8 = 25.3 in `results/raw/serve-500k/bench-attn2-foldstats2.txt:32` | [M] |
| dense / loop (norms, q/k/v/rel/sink/gate, headqr, conv, append; O + post-conv/add; ctrl j=0..2; mix+hist) | **20.42** | 1.64-1.70 GB of weights (attention 1.244 + loop control 0.341 + dense FFN 0.059 = 1.644; the plan quotes 1.70) | 80-83 GB/s in-token; 143 GB/s plateau -> 11.5-11.9 ms byte-time | pre 11.39 + post 5.84 + ctrl 2.17 + mixhist 1.02, `bench-cum.txt:29-31,35` | [M] |
| **FFN control j=3 (96 of the 104)** | **8.56** | 0.0566 GB (a subset of the 0.341 GB loop control) | **6.6 GB/s**; 0.40 ms at 140 GB/s | 356.47 us/visit x 24, `bench-rpt-oldctrl.txt:53` | [M] |
| **FFN experts** (GU, SiTU, DN, wsum, ffnpost) | **6.84** | 0.860 GB | 126 GB/s | `bench-cum.txt:33`; rpt gu 103.2 + dn 61.2 us/visit, `bench-all.err:52,54` | [M] |
| router / lookup / gather / ffnmix | **5.12** | ~0.106 GB (router 56.6 MB + 49 MB PCIe gather) | ~3.9 ms is the 12.6 GB/s gather | `bench-cum.txt:34`; `docs/plan-50.md:90` | [M]/[A] |
| head | **2.02** | 0.246 GB | 121.8 GB/s | `rpt head 2018.45 us`, `bench-all.err:64`; 246.05 MB / 121.8 GB/s, `docs/head-candidates.md:6,27,111` | [M] |
| copies | **0.27** | 2.10 MB moved (28 `copy_ranges` dispatches, 89 `vkCmdCopyBuffer`) | ~7.8 GB/s | `bench-cum.txt:36`; `docs/copy-path.md:19,21` | [M] |
| barriers (embedded in the rows above; **do not add**) | 7.14 serial bound / 8.18 measured bridge | 0 | 1,915 x 3.73 us | `token-bank51-verify.log:153`; `bench-all.err:68-69`; `docs/weight-path.md:142` | [M]/[A] |
| fills / x0 / submit | **0.23** | - | - | 2.25 residual - 2.02 head, `docs/weight-path.md:97` | [M]/[A] |
| **total** | **68.22** | **8.25-8.35 GB** | 122 GB/s | 67-68 measured, table above | [M] |

Notes:
- The phase rows (attention through fills/x0/submit) are additive; the barriers row is a memo
  row, not additive. The byte column is attribution, not additive: the 1.64 GB dense/loop
  row *contains* the 1.244 GB of attention weights and the 0.341 GB of loop control; the
  0.0566 GB j=3 bytes are a subset of that 0.341 GB. The additive byte census is §1.3.
- **FFN as a whole** = 8.56 (control) + 6.84 (experts) + 5.12 (router/lookup/ffnmix) =
  **20.52 ms**. The experts row is a sub-row of that, as the task's "experts" term.
- **Barriers are inside the rows, not a separate additive row.** 1,915 barriers x 3.73 us =
  **7.14 ms** if every barrier were serial and unmasked (`token-bank51-verify.log:153`;
  barrier marginal = 6.17 - 2.44 us in `bench-all.err:68-69`). The measured total
  barrier/latency bridge is **8.18 ms** (hot-slope sum 50.89 vs token 59.07,
  `docs/weight-path.md:142`). Both are consistent with 7.1 ms embedded in the 68.2 ms.
- The plan's rows map as: its FFN control 12.0 = 8.56 (the 96) + 2.17 (ctrl j=0..2) + ~1.3
  (its share of barriers); its experts 10.4 = 6.84 + ~3.5 of the gather/lookup; its
  dense/loop 11.9 is the 143 GB/s byte-time of 1.70 GB, while the measured phases are 20.42
  because of cold/dependent reads and small-kernel latency. Its copies 3.3 is wrong; the
  measured copy cost is 0.27 ms (`docs/copy-path.md:164-165`).
- The 67-68 measured vs 68.22 reconstructed is within the 1-2 ms state noise. The Dec 3
  75-77 ms row is a different window/sampler and is not used for the residue arithmetic.

### 1.3 Byte census (additive)

| term | GB/token | bpw / basis | source |
|---|---:|---|---|
| KV, q4, 8 global + 40 SWA | **4.66** | q4, 500K | `docs/plan-50.md:527-538`; `docs/lowvram-methods-2026.md:75` |
| score plane (write+read) | **0.776** | 8 x 96.02 MB + 40 x 0.197 MB | `docs/attn-bytes-audit.md:241-243` |
| attention weights (Q/K/V/O/rel/sink/gate) | **1.244** | 7.26 bpw | `docs/ptq-2026.md:32-39` |
| loop control (F32) | **0.341** | 32 bpw, read 3x | same |
| dense FFN (F32) | **0.059** | 32 bpw | same |
| experts | **0.920** | 2.37 bpw, 48 visits x 8 | same |
| head | **0.246** | 4.25 bpw, 201,024 rows | same; 246.05 MB in `docs/head-candidates.md:27` |
| **total** | **8.25-8.35** | 2.811 GB weights + 4.66 KV + 0.776 score | Dec 3 census + `docs/flint-lexi-gap.md:41-43` |

The older 8.35 GB basis is 5.12 GB KV + 0.776 GB score + 2.47 GB weights
(`docs/flint-lexi-gap.md:41-43`); the Dec 3 census gives 2.811 GB weights + 4.66 GB q4 KV +
0.776 GB score = 8.25 GB. Both are quoted because different logs use different bases; the
difference is 0.1 GB and does not move the residue share (0.7%).

---

## 2. The m=1 dispatch residue

### 2.1 What the detector counts, and why 104

`m1_note` (`prefill-chain.rs:69-85`) increments one relaxed atomic only for
`M1_KIND_GEMM && m < 8` (lines 70-71). The only two helpers that call it with `GEMM` are
`MatGpu::dispatch` (`prefill-chain.rs:1043-1055:1053`) and `ExpGemm::dispatch`
(`:1290-1300`). `serve-500k` drains the counter at `serve-500k.rs:3002` (discard setup
counts) and `:3071-3079` (alarm / `clean: 0`). So 104 means 104 *launches recorded into
token 0's command buffer*, not 104 names.

Default flags, 48 visits, 24 of them `v.pass > 0`:

| site | gate | dispatches per visit | visits | count |
|---|---|---:|---:|---:|
| FFN control j=3: `ctrl_down_cur`, `ctrl_down_msg`, `ctrl_gain`, `ctrl_forget` | `fast_ffnctrl` requires `INKLING_FAST_FFNCTRL` (`serve-500k.rs:2782-2783`), else `l.record_ctrl(..., 1, 3, ...)` (`:2789`) -> four `MatGpu::dispatch` (`prefill-chain.rs:2335,2336,2340,2341`) | 4 | 24 | **96** |
| `dynk`, `dynv` | `fast_dyn` requires `INKLING_FAST_DYN` (`serve-500k.rs:2015`); else `dv.dynk/dynv` are `None` and `pre_rest_v` falls through to `o.dispatch(gpu, cmd, 1)` (`:2544-2554`) | 2 | 4 | **8** |
| | | | | **104** |

The 24 is 12 loop layers x 2 passes (passes 1 and 2); pass 0 does not run the control path
(`docs/bar-cut.md:56-66`). The 8 is the four non-SWA, non-`kv_ro` visits (layers 5, 11, 17, 23
on pass 0). `ALARM 8` in `results/raw/m1-audit/base-probe-rpt.err:20` is the same counter with
j=3 already on the fast path, i.e. 104 - 96 = 8 (`docs/m1-audit.md:354-356`).

The detector is a whitelist: `ExpGemm::dispatch` is dormant on decode, and every other matmul
on the path is a GEMV with an explicit rows-per-workgroup. A future row-tiled kernel added
outside these two helpers would be invisible. That caveat is from `docs/m1-audit.md:449-453`
and is still true in the current tree.

### 2.2 The six names, shapes, grids and cost

All grids are from the real run `results/raw/token-bank51-verify.log:46-57` (dyn at 46-47,
ctrl at 54-57). Cost per dispatch: the four ctrl values are **inferred** by dividing the
measured 356.47 us/visit by 4 (the split between the 64-row and 2304-row pair was not
measured separately); the dyn values are **measured** repeat slopes from
`results/raw/m1-audit/base-probe-rpt.err:52-53`.

| name | shape (rows x k) | type | grid at m=1 | per token | us each | ms/token |
|---|---|---:|---|---:|---:|---:|
| `ctrl_down_cur` (j=3) | 64 x 2304 | F32 | (1,1,1) | 24 | ~89.1* | 2.14 |
| `ctrl_down_msg` (j=3) | 64 x 2304 | F32 | (1,1,1) | 24 | ~89.1* | 2.14 |
| `ctrl_gain` (j=3) | 2304 x 64 | F32 | (18,1,1) | 24 | ~89.1* | 2.14 |
| `ctrl_forget` (j=3) | 2304 x 64 | F32 | (18,1,1) | 24 | ~89.1* | 2.14 |
| `dynk` | 32 x 2304 | F32 | (1,1,1) | 4 | 7.57 | 0.030 |
| `dynv` | 32 x 2304 | F32 | (1,1,1) | 4 | 11.92 | 0.048 |
| **total** | | | | **104** | | **8.63** |

*356.47 / 4 = 89.12 us. The all-four measurement is the hard number; the per-matrix split is
an assumption of symmetry.

Bytes: the four ctrl matrices are 4 x 64 x 2304 x 4 B = 2,359,296 B/visit; x 24 =
**56,623,104 B (56.6 MB)**. The dyn pair is 2 x 32 x 2304 x 4 B = 589,824 B/visit; x 4 =
**2,359,296 B (2.36 MB)**. Total **58.98 MB/token**.

### 2.3 Why each is a residue: the tile is 128 rows x 64 tokens

All six dispatch `prefill_gemm_f32.spv`, compiled from `shaders/prefill_gemm.comp`. The tile
is `RT = 128` rows by `TT = 64` tokens, 256 threads, 4 output rows x 8 tokens per thread
(`prefill_gemm.comp:46-47`, `:335-338`). `MatGpu::dispatch` sets
`grid = ((n_rows + 127)/128, (m + 63)/64, 1)` (`prefill-chain.rs:1052`). At m=1:

- **grid.y is always 1**, so there is one token tile and 63 of its 64 token lanes are
  zero-filled (`prefill_gemm.comp:323-332`). The kernel still stages all 64 lanes as zeros,
  and the one active thread group multiplies 8 lanes of which 7 are zero.
- **64-row matrices**: grid.x = 1. One workgroup on one CU. Of the 256 threads, only the
  `tg = 0` group (32 threads, `tid & 7 == 0`) passes `tok0 + tb < 1`
  (`prefill_gemm.comp:335-341`); the other 224 threads skip the FMA loop but still hit the
  barriers. 64 of 128 rows are live, 1 of 64 token lanes is live: the WG produces 64 of
  its 8192 outputs (0.78%).
- **2304-row matrices**: grid.x = 18, so 18 WGs on 18 CUs, but each WG still uses 32/256
  threads and 1/64 token lanes. Every weight tile is read once per token instead of being
  amortized over 64 tokens, so the arithmetic intensity is 64x lower than the design point.
- **32-row dyn**: grid.x = 1, 32 of 128 rows live, 1 of 64 token lanes: 1/256 of the tile.

The measured consequence is the rate: 2.36 MB of weights per visit in 356.5 us = **6.6 GB/s**,
21x below the 140 GB/s cold plateau and 48x below the 320 GB/s peak. The same j=3 visit on the
fast path (4 `f32_gemv` + 3 other dispatches + 5 barriers) measures 25.65 us/visit
(`bench-all.err:65`), i.e. 2.36 MB / 25.65 us = 92 GB/s including its barriers. The isolated
dense GEMV A/B shows 42.8 us for a 3072x2304 Q6_K matrix vs 103.7 us for the GEMM at the same
shape (`results/raw/m1-audit/kern-mats.err:46-48`).

This is a *residue*, not a correctness bug: `prefill_gemm.comp` guards rows (`:94`, `:315-319`),
x reads (`:323-332`), the token group (`:341`) and stores (`:373-383`), so the m=1 result is
the same arithmetic as row 0 of an m=64 tile. The cost is occupancy, never content
(`docs/m1-audit.md:393-409`).

### 2.4 Cost, three ways

| method | value | raw |
|---|---:|---|
| hot repeat slope, old j=3 | **356.47 us/visit x 24 = 8.56 ms** | `results/raw/weight-path/bench-rpt-oldctrl.txt:53` |
| 500K same-session pair (old vs fast j=3) | 67.31 -> 59.07 = **8.24 ms** | `bench-rpt-oldctrl.txt:27` vs `bench-all.err:39` |
| 16K same-commit/bank/seed pair (6 questions x 320 tok) | 59.8 -> 50.4 = **9.4 ms** | `regression-bisect/ffnctrl-old-040f157.err:37-136` vs `ffnctrl-new-040f157.err:37-181` |
| same pair, TTFT over 36 question tokens | 2372 -> 2041 = **9.2 ms/token** | `ffnctrl-old-040f157.err:23` vs `ffnctrl-new-040f157.err:23` |
| same-window cumulative ablation at the 82 ms token (whole j=3 block, not only the GEMMs) | 82.04 -> 67.36 = **14.68 ms** | `results/raw/phase-bank51b.log:53,57` |
| P3 bit-exact replacement (all 104, 0 dispatches) | 71-72 vs 67 = **-4 to -5 ms (slower)** | `docs/m1-audit.md:667-677`; `results/raw/m1seq-p3c/g3b.log:120-122` |

The 8.24-9.4 ms band is the GEMM term. The 14.68 ms ablation is an upper bound for the whole
j=3 control block (four GEMMs + msg + pair + add + apply + 6 barriers); the non-GEMM part is
~6 ms and the fast path keeps it. The 8.56 ms is the number to use for "the 104".

Share of the token:
- time: 8.63 / 67 = **12.9%**; 8.63 / 68.22 = **12.7%**.
- bytes: 58.98 MB / 8.35 GB = **0.71%**; of the 2.811 GB weight term = **2.10%**.
- excess over the 140 GB/s plateau: 8.63 - 0.42 = **8.21 ms**.

### 2.5 Exact code locations

| piece | location |
|---|---|
| counter, per-dispatch increment, dedup of printed lines | `prefill-chain.rs:56-85` (increment 70-71, print 81-84) |
| row-tiled GEMM launcher and grid | `prefill-chain.rs:1043-1055` (grid 1052, `m1_note` 1053) |
| F32 shader selection | `prefill-chain.rs:1013-1019` (`GEMM_F32_SPV`), pipe/bind 1036-1038 |
| default j=3 control, four GEMM calls | `prefill-chain.rs:2312-2346` (calls 2335, 2336, 2340, 2341; 6 barriers for j=3) |
| fast-vs-old gate | `serve-500k.rs:2775-2790` (`fast_ffnctrl` 2782-2783; fast 2786; old 2789) |
| fast j=3 control (4 `f32_gemv`, 5 barriers) | `serve-500k.rs:2049-2091` (dense calls 2071-2072, 2081-2082; barriers 2065,2077,2079,2087,2090) |
| m=1 routing helper | `serve-500k.rs:1984-1993` (`dmat`, `dense_or_old`) |
| ctrl DMats for all four j already built | `serve-500k.rs:2028-2039` |
| dyn build (opt-in) and fall-through | `serve-500k.rs:2015-2027`, `:2544-2554` |
| shader tile / guards | `shaders/prefill_gemm.comp:46-47`, `:87-88`, `:94`, `:315-341`, `:373-383` |

### 2.6 Smallest fix for each

| row | why residue | smallest fix | code change | measured | QA |
|---|---|---|---|---|---|
| `ctrl_down_cur` (24) | 64 rows in a 128x64 tile, one WG, 1/64 token lanes | route j=3 through `record_ctrl_v` (existing 4 `f32_gemv` path) | one branch: `serve-500k.rs:2786-2789` | **8.2-9.4 ms saved** | 8/10 vs 10/10 -> blocked |
| `ctrl_down_msg` (24) | same | same | same | same | same |
| `ctrl_gain` (24) | 18 WGs but 1/64 token lanes | same | same | same | same |
| `ctrl_forget` (24) | same | same | same | same | same |
| `dynk` (4) | 32 rows of 128, 1/64 token lanes | enable `INKLING_FAST_DYN=1` (builds `dmat` at 2016-2027) | env or default flip | **0.06-0.08 ms** | part of the same fast family; not separately QA'd |
| `dynv` (4) | same | same | same | same | same |
| all 104, bit-exact | the GEMM order is load-bearing | `f32_gemv_seq` one thread/row ascending k (P3) | new SPV + `dense_mat` arm (m1seq branch) | **-4.0 ms** (slower) | 10/10, rejected |
| all 104, dispatch-only | 4 launches/visit | fuse the 64-row pair and the 2304-row pair into 2 launches | new kernel / concatenated rows | **0.12 ms** [A] | bit-exact feasible |

The "smallest fix" for the j=3 rows is literally the existing branch: the fast path and all
four DMats are already built (`serve-500k.rs:2028-2039`); the gate at `:2782-2783` is the only
thing keeping the GEMMs.

### 2.7 Adjacent m=1 overhead (not the 104)

These are m=1 costs that the GEMM counter does not see. They are listed so the 8.6 ms is not
mistaken for the whole m=1 overhead.

| item | measured | raw |
|---|---:|---|
| old one-WG-per-row dense GEMVs (q/k/v/gate/o/rel/sink) | q 58.5, gate 60.1, o 39.7, k 13.9, v 11.8, rel 5.9, sink 1.3 us/occ -> **~9.1 ms** of dense projections over 44-48 visits; fast remap isolated 1.28-2.76x | `results/raw/serve-500k/bench-rpt.txt:28-37`; `kern-mats.err:46-88` |
| dense GEMV remap, 500K same-bank pair | 108 -> 105 ms = **3.0 ms** (bank 1.6 GB, 219-240 MB/tok cold) | `token512-olddense-012cacd-bank16.err:30` vs `token512-fastdense-012cacd-bank16.err:30` |
| dense GEMV remap, projected at the 5 GB bank | ~3.1 ms (per-type speedups x occurrences) | `docs/m1-audit.md:124-135` |
| dispatch/barrier floor | 2.44 us per extra tiny dispatch, 6.17 us per dispatch+barrier -> barrier **3.73 us**; 1,915 barriers = **7.14 ms** serial bound, **8.18 ms** measured bridge | `bench-all.err:68-69`; `docs/weight-path.md:142-150` |
| copies | 0.27 ms, 28 `copy_ranges` + 89 `vkCmdCopyBuffer`, 2.10 MB | `bench-cum.txt:36`; `docs/copy-path.md:19-24` |

The dense GEMV remap is in the same QA family: `INKLING_DENSE_FAST` is opt-in because the
16K q16d1 gate dropped when the multi-row kernels were default
(`docs/regression-bisect.md:255-266`). At the 5 GB bank the 3.1 ms projection was never
e2e-confirmed; at the 1.6 GB bank it measures 3.0 ms.

**The 104 is also paid outside the decode loop.** The question prefill is 23-36 m=1
`record_token` calls, so it pays the same 8.6 ms/token (TTFT 2372 vs 2041 ms over 36 tokens
in the 16K pair). The counter also fires in the m=4 spec-verify log (ALARM 104 on a 458.4 ms
pass, `spec-verify/breakdown2.log:36,38`). The spec worktree's recorder still passes `1`
to `record_ctrl` for j=3 (`C:\Users\kiash\inkling-500k-wt\spec\rust-engine\src\bin\serve-500k.rs:2562`),
so the rows4 pass pays the same 104 launches at m=1; whether that is also correct for the
other three rows is a separate open item (the pass already has 206 argmax mismatches vs m=1,
`docs/plan-50.md:512-520`).

---

## 3. Ranked fixes by expected ms/token saved

Ranking is by expected saving if the fix were applied alone. "Blocked" means the speed is
real but the quality gate fails today.

| rank | fix | arithmetic | ms/token | evidence | gate | verdict |
|---:|---|---|---:|---|---|---|
| 1 | Fast j=3 control (`INKLING_FAST_FFNCTRL=1`) | 24 x (356.47 - 25.65) us = 7.94; + 24 barriers x 3.73 us = 0.09; total 8.03 | **+8.0** | 8.24 at 500K, 9.4 at 16K, 9.2 via TTFT | **QA 8/10 vs 10/10** | blocked |
| 2 | F16 control weights for the four j=3 matrices (not built) | 56.6 -> 28.3 MB at 6.6 GB/s: 356 -> 178 us/visit; 24 x 178 us = 4.28 | **+4.3 [P]** | projection only; F16 control passes PPL +0.05% (`docs/autonomous-log.md:6512`, `docs/lossless-weights-2026.md:102`), no kernel A/B | unknown (not bit-exact) | not built |
| 3 | Dense GEMV remap (`INKLING_DENSE_FAST=1`, adjacent) | 108 -> 105 ms at bank 1.6; projected 3.1 at 5 GB | **+3.0** | same-bank 500K pair; isolated 1.28-2.76x | same QA family; 16K drops | blocked at 5 GB (opt-in) |
| 4 | Fuse the 4 j=3 GEMVs into 2 launches (bit-exact) | 2 launches saved/visit x 24 x 2.44 us = 0.117 | **+0.12 [A]** | dispatch marginal from NOP probe | bit-exact feasible | not built |
| 5 | Fuse the j=3 add/gain/forget/apply (adjacent barrier cut) | 96 barriers x 3.73 us = 0.358 | **+0.36 [P]** | `docs/bar-cut.md:78` | new kernel | not built |
| 6 | dynk/dynv fold (`INKLING_FAST_DYN=1`) | 4 x (7.57 + 11.92) us = 0.078 | **+0.08** | measured slopes | part of the fast family | blocked with #1 |
| 7 | P3 sequential GEMV (all 104, bit-exact) | 71-72 vs 67 ms | **-4.0 to -5.0** | measured, 312/312 bit-exact, 10/10 | 10/10 | **rejected: slower** |

Notes:
- #1 and #2 are alternatives, not additive: #2 only helps while the row-tiled GEMM is kept.
- #4 and #5 do not remove the 64-lane waste; they only remove launch/barrier overhead.
- The 7.9 ms ffnctrl term is the largest one that is both measured and removable with
  existing code. It is blocked by 2 QA points on a 10-question set at one seed; the project's
  rule is 3 seeds (`docs/plan-50.md:255-260`), and the combined fast path measured 9/10 at
  another seed (`docs/m1-audit.md:305-314`), so the size of the QA cost is still uncertain.
  It is not a speed uncertainty.
- At the 8.35 GB / 140 GB/s plateau the token floor is 59.6 ms. The fast arm is 60.31 (1.2%
  over); the 104 arm is 68.2 (14% over). The 104 is the measured delta that separates the two
  arms and it alone accounts for the 8.6 ms.

---

## 4. Measured vs inferred; what a clean A/B needs

### 4.1 Measured

- 104 row-tiled GEMM launches, names and grids: `token-bank51-verify.log:46-59` (and the
  ALARM line in four Dec 3 logs).
- 2,912 dispatches, 1,915 barriers, 89 copies: `token-bank51-verify.log:153`;
  `breakdown2.log:56,78,99`.
- 356.47 us/visit old j=3, 25.65 us/visit fast j=3: `bench-rpt-oldctrl.txt:53`,
  `bench-all.err:65`.
- 8.24 ms 500K delta; 9.4 ms 16K delta; 9.2 ms TTFT delta: the pairs cited in §2.4.
- QA 10/10 old vs 8/10 fast: `ffnctrl-old-040f157.score.txt`, `ffnctrl-new-040f157.score.txt`.
- P3 71-72 ms vs 67: `m1seq-p3c/g3b.log:120-122`; 312/312 bit-exact: `docs/m1-audit.md:630-645`.
- 3.73 us barrier marginal (2.44 us dispatch, 6.17 us dispatch+barrier): `bench-all.err:68-69`.
- 24.76 ms attention, 6.84 ms MoE, 0.27 ms copies: `bench-cum.txt:28,33,36`.
- 2.02 ms head, 246.05 MB: `bench-all.err:64`, `docs/head-candidates.md:27`.
- 108 vs 105 ms dense pair at bank 1.6: `token512-*dense-012cacd-bank16.err:30`.

### 4.2 Inferred

- The 89.1 us per ctrl matrix: 356.47 / 4. The measured unit is the visit.
- The 58.98 MB residue: shapes x counts x 4 B, exact arithmetic, but no byte counter on those
  dispatches.
- The 8.21 ms "excess over plateau": assumes 140 GB/s is the right reference for these
  matrices; the measured effective rate is 6.6 GB/s.
- The m=4 pass inherits 8.6 ms: grid.y is provably 1 for m=4, but the m=4 control time was not
  isolated in `--spec-breakdown` (the breakdown has no ffnctrl row).
- F16 control +4.3 ms, dispatch fusion +0.12 ms, j=3 barrier fusion +0.36 ms: projections.
- Dense remap +3.1 ms at the 5 GB bank: projected from isolated kernels; only the 1.6 GB
  bank pair is measured.
- The 8.35 vs 8.25 GB total: two byte bases in the logs; the difference does not affect the
  0.7% share.

### 4.3 A clean A/B

The 104 path is runtime-switchable in one binary, so the A/B does not need two builds:

```
arm A (104):  INKLING_OLD_FFNCTRL=1 INKLING_FAST_DYN=1
arm B (8):    INKLING_FAST_FFNCTRL=1 INKLING_FAST_DYN=1
```

With `INKLING_FAST_DYN=1` in both arms, the only difference is the 96 j=3 GEMMs, and the
arm fingerprint is unambiguous:

- arm A: `m1-audit: ALARM 96`, `barrier 1915`
- arm B: `m1-audit: clean: 0`, `barrier 1891`

(`results/raw/regression-bisect/premerge-060bf6e-oldffnctrl.err:24` shows the ALARM 96 when j=3 is old and dyn is fast;
`token512-main-allfast-bank16.err:25,32` shows clean 0 / 1891. 1915 - 1891 = 24, exactly the
one-barrier-per-visit j=3 difference; both logs also report 45 empty barriers skipped.)

What the pair must hold fixed:
1. **Same binary**, same commit, same shader hashes. Use the env switches, not two builds.
2. **Same bank**: assert the `bank plan:` line is identical (`pin 3.56 GB, tail 26
   slots/layer 1.54 GB`, `token-bank51-verify.log:15`) and `max_keys`/checkpoint tag `srv30`
   are identical.
3. **Same seed** `0x9e3779b97f4a7c15`, greedy (`temp 0`) for a deterministic stream, plus
   `--logits-hash` on the first 8 steps. The fast path changes the summation order, so the
   transcript is expected to differ; the logits hash is the correctness artifact, and the
   16K QA is the quality gate.
4. **Same window**: alternate A/B/A/B/A/B in one driver, 64 decode tokens per run, p50 of the
   last 10, no co-tenant. Reject any run with `GPU busy`, `allocate ... failed`, or a
   non-identical bank plan. The `ab-clean` driver is the right shape; its m1 arm died at load
   (`ab-clean/m1-base-r1.err:23`) and the rest of its 10-minute window was spent waiting on a
   co-tenant (`ab-clean/driver.log:10-70`), so no 500K pair exists.
5. **3 seeds for QA**, 16K q16d1, 10 questions. The measured fast arm is 8/10 at one seed and
   the combined fast path is 9/10 at another; a single seed cannot resolve the gate
   (`docs/plan-50.md:255-260`).
6. **A k=4 arm** if the spec path is the target: the j=3 GEMMs stay at grid.y=1 for m=4, so
   the same 96 should cost the same ~8.6 ms per verify pass. Measure it with and without the
   fast j=3 path; this is the only way to know whether the residue is amortized by the pass.

What already satisfies most of this:
- The 16K `ffnctrl-old/new` pair at commit `040f157`: same commit, same bank plan
  (`pin 3.56/tail 26`), same q16d1 checkpoint, same seed, six 320-token runs each, 4 minutes
  apart. Delta 9.4 ms, QA 10/10 vs 8/10. This is the cleanest existing A/B of the 96.
- The 500K `token512-olddense/fastdense` pair at `012cacd`: same bank 1.6, same seed, 64
  tokens, 108 vs 105. This isolates the dense GEMV remap, not the 104.
- The 500K `bench-rpt-oldctrl` vs `bench-all` pair: same session and bank plan, 67.31 vs
  59.07, but not alternating and not proven same binary.

What is missing: the 500K, same-binary, alternating pair for the 96. It is one script run on a
quiet card.

---

## Appendix: raw-log index

| file | what it contains |
|---|---|
| `results/raw/token-bank51-verify.log` | current 104 path, 64-token greedy, 67 ms p50, the 19 m1-audit lines, 2912/1915/89 |
| `results/raw/token-freedbank.log` | same path, 68 ms p50, ALARM 104 |
| `results/raw/ab-clean/main-two-r1.err` | 78 ms sustained, same counts, ALARM 104; the intended m1 arm died |
| `results/raw/spec-verify/breakdown2.log` | Dec 3 m=1 (75 ms) and m=4 (458 ms) runs, ALARM 104, 2912/1915/89 |
| `results/raw/weight-path/bench-cum.txt` | the additive cumulative ablation, 60.31 ms baseline |
| `results/raw/weight-path/bench-all.err` | fast j=3 (25.65 us), NOP probes (2.44/6.17), rpt baseline 59.07 |
| `results/raw/weight-path/bench-rpt-oldctrl.txt` | old j=3 356.47 us/visit, 67.31 ms baseline |
| `results/raw/regression-bisect/ffnctrl-old-040f157.*` | 96-GEMM arm, 59.8 ms, 10/10 |
| `results/raw/regression-bisect/ffnctrl-new-040f157.*` | 0-GEMM arm, 50.4 ms, 8/10 |
| `results/raw/regression-bisect/token512-*dense-012cacd-bank16.err` (two files: olddense, fastdense) | 108 vs 105 ms dense pair |
| `results/raw/regression-bisect/token512-main-{allold,allfast}-bank16.err` | 116 vs 104 ms, ALARM 104 vs clean |
| `results/raw/regression-bisect/premerge-060bf6e-oldffnctrl.err` | ALARM 96, the j=3-only old arm |
| `results/raw/m1-audit/base-probe-rpt.err` | ALARM 8, dynk 7.57 / dynv 11.92 us/occ |
| `results/raw/m1-audit/kern-mats.err` | isolated old-vs-fast GEMV A/B, 1.28-2.76x |
| `results/raw/phase-bank51b.log` | 82.04 ms phase table, ffnctrl ablation 14.68 ms |
| `results/raw/m1seq-p3c/g3b.log` | P3 bit-exact, 72 ms vs 67 |
| `results/raw/serve-500k/run.jsonl` | Dec 3 p50 74.8-76.6 ms, 11.5-11.7 tok/s |
| `docs/m1-audit.md`, `docs/weight-path.md`, `docs/plan-50.md`, `docs/bar-cut.md`, `docs/attn-bytes-audit.md`, `docs/copy-path.md`, `docs/spec-verify.md` | the analyses the numbers come from |

No file outside this report was written; no commit was made.
