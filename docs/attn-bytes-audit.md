# Attention bytes audit, 500K decode

Date 2026-11-30. Engine `serve-500k`, checkpoint `srv30`, document 499,995 tokens,
`max_keys` 500,114, RX 6700 10 GB. Method: **code read + existing raw logs, CPU only**.
No GPU job was launched for this audit (another agent holds the card); every command a
measurement would need is written out in §7.

Tags: **[M]** measured (raw log cited), **[A]** arithmetic from the code plus a measured
time or rate, **[P]** projected from a measured term.

---

## 0. Verdict

| question | answer |
|---|---|
| Default attention path | **two-pass, on all 48 visits** (`attn_scores` → `attn_stats_reduce` → `attn_vsum` → `attn_vsum_reduce`) |
| Is `fused` used by default | **No.** Only with an explicit `--fused`, and then **only the 8 global visits** |
| Hybrid (global fused / SWA two-pass) | That hybrid exists, but **only as `--fused`**; it is not the default. The 40 SWA visits are two-pass **unconditionally** — `--fused` does not reach them |
| `--scoreplane` | **Not parsed anywhere.** It is a silent no-op that happens to select the default (two-pass) today |
| Attention traffic / token | **5.971 GB** [A] (5.908 global + 0.062 SWA) + 0.111 GB SWA window staging = **6.081 GB** |
| Same bytes at 132–140 GB/s | 42.6–45.2 ms |
| Measured | **24.2–26.2 ms** [M] = **228–247 GB/s** |
| Mismatch | 45.2 vs 26.2 = **+72 %** (> 10 %). The 45 ms figure is the *token-average* rate (132 GB/s) applied to attention bytes; it is not an attention-local measurement |
| Largest removable term | **Turn on the fused global pass**: 0.776 GB + 2 dispatches/visit → **−4.6 ms/token** [M per-visit A/B ×8]. Already built and cos-gated at 500K; currently off because its token A/B was read backwards (§1.3) |

The one sentence: *the default is two-pass everywhere, attention is bytes-bound at
~230 GB/s (not latency-bound, not 45 ms), and the score plane is still 13 % of its bytes
because the fused kernel that removes it is sitting behind a flag for an inverted reason.*

---

## 1. Which path actually runs

### 1.1 The flag logic

`rust-engine/src/bin/serve-500k.rs:4763-4767`:

```rust
let sel_want = flag(&args, "--sel-gpu");
let mut attn_mode: u8 = if sel_want { 4 }
    else if no_fast_req { 0 }
    else if flag(&args, "--fused") { 3 }
    else if flag(&args, "--fast1") { 1 } else { 2 };
```

* No flag → `attn_mode = 2` (two-pass).
* `--fused` → `attn_mode = 3` (fused), global only.
* `--sel-gpu` → 4, `--no-fast-attn` → 0, `--fast1` → 1. None of those is the default.
* `flag()` is `args.iter().any(|a| a == name)` (`:2888`) — a literal argv scan. There is no
  env var or config file that can turn fused on (`env::var` uses in this file are all
  bank/plan/sel/dump settings, `:82-5149`).
* `"--scoreplane"` appears **only in comments** (`:4756`, `:4761`) and in the code comments
  of two scripts. `rg -n scoreplane` over the crate returns no `flag(&args, ...)` call.
  So the line *"`--scoreplane` is kept as an explicit alias for the default"* is true only
  by accident: the flag is ignored, and the default is two-pass.

### 1.2 Where the mode is consumed

`record_visit`, `:2493-2529`:

```rust
if !abl(A_ATTN) {
if l.is_swa {
    if let Some(w) = attn2.win.as_deref() {
        for _ in 0..rn(R_ATTNS) { w.dispatch(gpu, cmd, li, q0, n_keys); }   // :2496
    } else {
        l.record_attn(...);
    }
} else if attn_mode == 2 {
    for _ in 0..rn(R_ATTNG) { attn2.dispatch(gpu, cmd, li, q0, n_keys); }   // :2501
} else if attn_mode == 3 {
    for _ in 0..rn(R_ATTNG) { attn2.dispatch_fused(gpu, cmd, li, q0, n_keys); } // :2503
} else if attn_mode == 4 { ... } else if attn_mode == 1 { ... }
```

Two facts follow, and they are the whole answer to task 1:

1. **The SWA branch (`:2494-2499`) never looks at `attn_mode`.** `attn2.win` is built
   unconditionally at `:4679` (`Attn2::new(&gpu, &chain, WINDOW_CAP, true)`), and its only
   call site is `w.dispatch(...)` — the two-pass dispatcher. So all 40 SWA visits are
   two-pass under every flag.
2. The global branch is two-pass unless `--fused` (or `--sel-gpu`/`--fast1`/`--no-fast-attn`)
   is passed.

`Attn2::dispatch` (`:517-547`) is the two-pass: 4 dispatches, 4 barriers.
`Attn2::dispatch_fused` (`:549-573`) is 2 dispatches, 2 barriers. Both clamp SWA to 1024
keys (`:519`, `:554`) while keeping the buffer stride at `max_keys` (= 1088 for the window
instance, from `prefill-chain.rs:101`).

So: **default = two-pass at `:2501` + two-pass at `:2496`. `--fused` = hybrid (global fused,
SWA two-pass). There is no flag that makes everything fused.**

### 1.3 Why it is off — and the raw logs say the sign is inverted

The comment at `:4758-4762` is the justification:

```
// Two-pass attention is the default. The fused one-pass kernel measured
// 2.54 vs 3.12 ms/visit in the bench (cos 1.0) but 87 vs 77 ms p50 in the
// real 500K graph on 2026-11-30 -- a 10 ms regression. It stays behind
// `--fused` until its in-graph occupancy is explained.
```

The token A/B it refers to is `results/raw/combined-ab/`. Both runs carry identical build and
setup signatures — `FFN weights 7.56 GB`, `chain ready … allocated 3.96 GB`,
`bank plan: pin 3.56 GB, tail 26 slots/layer 1.54 GB`, `allocated 13.11 GB total` — i.e. the
same executable on the same checkpoint, and the command counts identify the arm unambiguously:

| run | dispatch | barrier | p50 | attention mode |
|---|---:|---:|---:|---|
| `Z-two-1` (`Z-two-1.err`, `.txt`) | 2912 | 1891 | **87 ms** | two-pass (`:2501`) |
| `Z-two-2` | 2912 | 1891 | **87 ms** | two-pass |
| `Z-fused-2` (`Z-fused-2.err`, `.txt`) | **2896** | **1875** | **77 ms** | fused (`:2503`) |

2912 − 2896 = **16 dispatches**, 1891 − 1875 = **16 barriers** — exactly the “fused removes
2 of 4 per global visit (8)” row in `docs/score-plane.md:153`. The arm that is 10 ms faster
is the fused arm. **The comment has the two arms swapped**: it reports the two-pass number
(87) as “fused” and the fused number (77) as the comparator.

Caveats, stated honestly: those runs were 30–60 s apart during a contended window, and the
cold expert traffic differed (45.63 vs 33.01 MB/token). 12.6 MB/token at the measured
12.6 GB/s PCIe rate is ~1 ms, so cold traffic explains about a tenth of the 10 ms; the rest
is not explained by cache state. The fused arm ran *last*, so drift would bias against it.
The clean, contention-free measurement is the per-visit bench: **3.12 → 2.54 ms/visit**
(`docs/score-plane.md:20-25`, `-4.6 ms/token`), and `merge-verify`'s 500K A/B reproduced the
ratio under a co-tenant (6.04 vs 4.99, 0.826 vs 0.814 clean).

**Conclusion for task 1: the default path is two-pass because of an inverted A/B, not because
fused lost.** Fixing the comment is free; flipping the default needs the QA gate in §5.1.

---

## 2. One global visit, buffer by buffer

Constants: `NH=24`, `NKV=8`, `HD=128` (`prefill-chain.rs:145-147`), `ATTN_CHUNK=8192`,
`FUSED_CHUNK=2048` (`serve-500k.rs:98,103`). Global `n_keys = q0+1 ≈ 500,114`,
`n_blocks = ceil(n_keys/256) = 1954`, `n_chunks = ceil(n_keys/8192) = 62`,
`n_chunks_fused = ceil(n_keys/2048) = 245`.

Buffers are allocated once in `Attn2::new` (`:477-515`): `scores` 48.0 MB, `part` 0.375 MB,
`stats` 192 B, `vpart` sized for the fused 245 chunks (3.0 MB buffer; the two-pass path
writes/reads only 0.76 MB of it in 62 chunks), `cstat` 47 KB.
Every visit reuses them; nothing in this path crosses PCIe (the run reports `d2h 0.00 MB`,
`token-freedbank.log`).

### 2.1 Pass A — `attn_scores.comp` (`SCORES_SPV`), grid `(1954, 8, 1)`, 256 thr

| dir | buffer | bytes | note |
|---|---|---:|---|
| read | `q` (`acts.dqc`) | 12,288 | 24 × 128 f32, staged in shared per workgroup |
| read | `K` (`l.kcache`) | **320,072,960** | `8 kv × 500,114 keys × 80 B`; each 256-key workgroup reads 20 KB contiguous (`attn_scores.comp:49`) |
| read | `r` (rel rot) | 1,536 | 8 × 3 × 16 f32 |
| read | `rb` (rel bias table) | 65,536 | only for `dd < extent=1024`, 16 f32/entry (`:71-79`) |
| write | `scores` | **48,010,944** | 24 heads × 500,114 × 4 B (`:84-86`) |
| write | `part` | 375,168 | per-head per-block (max, sumexp) (`:118-123`) |

### 2.2 Pass B2 — `attn_stats_reduce.comp`, grid `(24, 1, 1)`

| dir | buffer | bytes |
|---|---|---:|
| read | `part` | 375,168 |
| read | `sink` | 96 |
| write | `stats` | 192 |

24 workgroups for the whole card (36 CUs) → **this dispatch is latency, not bandwidth**:
0.75 MB moved in 0.11 ms = 6.8 GB/s [M, `docs/score-plane.md:20`].

### 2.3 Pass B3 — `attn_vsum.comp` (`VSUM_SPV`), grid `(4, 62, 1)`, 128 thr

| dir | buffer | bytes | note |
|---|---|---:|---|
| read | `scores` | **48,010,944** | 1024-float rows, read in 512-key (2 KB) contiguous chunks per head (`attn_vsum.comp:55-57`) |
| read | `V` (`l.vcache`) | **320,072,960** | 8 × 500,114 × 80 B (`:71`, `:78`) |
| read | `stats` | 192 | |
| write | `vpart` | 761,856 | `8 kv × 62 chunks × 3 heads × 128 dims × 4 B` (`:114-120`) |

### 2.4 Pass B4 — `attn_vsum_reduce.comp`, grid `(12, 1, 1)`

| dir | buffer | bytes |
|---|---|---:|
| read | `vpart` | 761,856 |
| read | `stats` | 192 |
| write | `dattn` | 12,288 |

0.77 MB in 0.10 ms = 7.7 GB/s [M] — also latency.

### 2.5 Totals, one global visit

| term | bytes | share |
|---|---:|---:|
| K | 320,072,960 | 43.3 % |
| V | 320,072,960 | 43.3 % |
| score plane (write + read) | 96,021,888 | **13.0 %** |
| `part` (write + read) | 750,336 | 0.10 % |
| `vpart` (write + read) | 1,523,712 | 0.21 % |
| q + r + rb + sink + dattn | 91,744 | 0.01 % |
| **total** | **738,533,600 B = 738.5 MB** | |

Measured wall: **3.12 ms** clean (pass A 1.33 · stats 0.11 · V sum 1.58 · V reduce 0.10)
[M, `docs/score-plane.md:20-21`], i.e. **237 GB/s**. 8 visits = **5.908 GB, 24.2–25.0 ms**.

The fused path for the same visit is 646.3 MB (K + V + `vpart` 3.0 MB write/read + `cstat`
47 KB ×2 + `dattn`), 2.54 ms measured → **254 GB/s** aggregate, 272 GB/s for the pass alone.
Removed: 92.2 MB/visit, 2 dispatches, 2 barriers.

### 2.6 One SWA visit (×40)

Attention proper: K 655,360 + V 655,360 + score plane 196,608 + `part`/`vpart` 25,536 +
`dattn` 12,288 ≈ **1.55 MB**, measured **48.4 µs/visit** (`rpt attns`: 7.74 ms/token for 40
visits, ÷4 repeats, `results/raw/decode/w1-bench-rpt.err`) = **32 GB/s**. Latency-bound:
4 dispatches + 4 barriers and ≤32 workgroups per visit.

**Plus a staging copy that is not in that number**: `pre_rest_v` `:2456-2461` passes
`ring = l.is_swa && mkeys == WINDOW_CAP`, which is true at 500K (SWA cache = 1088 keys), so
`:2374-2393` runs `window_copy.comp` (`WCOPY_SPV`) every SWA visit before attention:

| dir | buffer | bytes |
|---|---|---:|
| read | `kcache` + `vcache` | 1,392,640 (via `(start+j) % max_keys`, `window_copy.comp:46`) |
| write | `wck` + `wcv` | 1,392,640 |
| (then) read | `wck` + `wcv` in attention | 1,310,720 |

4.10 MB of traffic to serve 1.31 MB of keys — **111 MB/token of pure staging**, plus one
dispatch and one barrier per SWA visit. It is bit-exact removable (§5.3).

---

## 3. Bytes/token vs the 45 ms premise

### 3.1 The model

`G = 8` global visits, `S = 40` SWA visits, `M = 500,114`, `W = 1024`:

```
per global visit  = 2·NKV·M·80 + 2·NH·M·4 + 2·(NH·1954·8) + 2·(NKV·62·3·128·4) + misc
                  = 640.15 MB   + 96.02 MB  + 0.75 MB       + 1.52 MB              + 0.09 MB
                  = 738.5 MB
per SWA visit     = 2·NKV·W·80 + 2·NH·W·4 + small
                  = 1.311 MB   + 0.196 MB  + 0.03 MB = 1.55 MB
token             = 8·738.5 MB + 40·1.55 MB = 5.908 + 0.062 = 5.971 GB
score plane       = 8·96.02 MB + 40·0.197 MB = 0.776 GB  (13.0 %)
K + V             = 5.121 + 0.052           = 5.173 GB  (86.6 %)
```

### 3.2 Check against 45 ms at the “140 GB/s plateau”

| assumed attention time | implied rate over 5.971 GB |
|---|---:|
| 45.2 ms (the number in the brief / `plan-50.md:226`) | **132 GB/s** |
| 42.6 ms (140 GB/s) | 140 GB/s |
| **26.2 ms (measured, `rpt attng` + `rpt attns`)** | **228 GB/s** |
| 24.2 ms (measured, `rpt attng` alone) | 247 GB/s |

The bytes are consistent with **either** story depending on which time you believe, so the
time has to be settled from the logs, not the bytes:

1. **Cumulative ablation, in-graph, same binary, `max_keys 500306`**: removing
   “global + SWA attention” drops the token from 60.31 to 35.55 ms → **24.76 ms**
   [M, `docs/weight-path.md:85`], and the table sums to the measured 60.31 with a 2.25 ms
   residual.
2. **In-graph repeat slope, same binary**: `rpt attng` 64.34 → 161.28 ms at 5 repeats,
   `(161.28 − 64.34)/4 = 24.24 ms` for 8 global visits; `rpt attns` `(71.80 − 64.06)/4 =
   1.94 ms` for 40 SWA visits; total **26.18 ms** [M, `results/raw/decode/w1-bench-rpt.err`].
3. **Clean one-visit `run_timed`, best of 5**: 3.12 ms [M, `score-plane.md:20`] × 8 = 25.0 ms
   + SWA ≈ **26.9 ms**.

Three independent methods agree at **24.8–26.9 ms**. The 45.2 ms number traces to
`docs/kv-sparse-engine.md:372` — “isolated at 500K on layer 5 (one visit, `run_timed`,
best of 3, ×8)” = **5.65 ms/visit**, i.e. 1.86× the clean 3.03–3.12 ms/visit. That factor
matches the 1.9× co-tenant inflation that `docs/score-plane.md:212` documents for the same
kind of run (“two-pass 6.04 ms/visit … the absolute is inflated ~1.9x by a co-tenant; the
ratio reproduces”). 45.2 / 1.86 = 24.3 ms.

**Mismatch: 45.2 vs 26.2 ms = +72 %, far outside 10 %.** What it implies:

* The 45 ms term is **not** evidence of a latency-bound attention path. It is the
  **token-average** rate (8.35 GB / 68 ms = 123 GB/s; 5.971 GB / 45.2 ms = 132 GB/s — the
  same plateau as the whole-token number) applied to attention bytes. This is the exact
  bookkeeping error `plan-50.md:80-83` warns about for the score plane (“5 ms is the same
  bytes at the token-average 128–139 GB/s, not at the rate attention actually sustains”).
* The attention path itself runs at **228–247 GB/s**, 71–77 % of the card’s 320 GB/s peak,
  and each phase is at its own plateau (pass A 277, pass B 233, fused pass 272 GB/s). It is
  **bytes-bound**, so the lever is fewer bytes, not more occupancy.
* What *is* latency-bound is small and local: the two reduce dispatches (0.21 ms/visit =
  1.7 ms/token for 1.5 MB) and the 40 SWA visits (1.94 ms for 1.55 MB = 32 GB/s).
* Corollary for the token equation: attention is 24.8–26.2 ms of 68 ms (**36–39 %**), still
  the largest single term, but the ~31 ms of non-attention work inside the 68 ms is where
  the 123 GB/s average comes from (expert gather at 12.6 GB/s PCIe, dense weights at
  142 GB/s, 1891 barriers), not attention.

### 3.3 A structural fact that closes one obvious idea

The 8 global visits are **4 physical layers**: `is_swa = il % 6 != 5` (`prefill-chain.rs:1225`)
makes layers 5, 11, 17, 23 global, and the loop visits layer 11 and layer 17 **three times
each** (passes 0/1/2) plus 5 and 23 once (`results/raw/visit-plan.txt`). So 4 of the 8
global visits are re-reads of the same two K/V caches.

They cannot be fused or cached: pass *p*’s query for layer 11 only exists after pass *p−1*
has traversed layers 12…17, 6…11. There is no point in the graph where two passes’ queries
for the same layer coexist. The 3× read is inherent to the loop, not a scheduling miss.

---

## 4. Every remaining score-plane / staging round-trip

### 4.1 Decode, default path

| # | round-trip | per visit | per token | where |
|---|---|---:|---:|---|
| 1 | score plane write → read | 96.02 MB | **0.776 GB** | `attn_scores.comp:84-86` → `attn_vsum.comp:55-57` |
| 2 | `part` write → read (block max/sumexp) | 0.75 MB | 6.0 MB | `:118-123` → `attn_stats_reduce` |
| 3 | `vpart` write → read (per-chunk V partials) | 1.52 MB | 12.2 MB | `attn_vsum.comp:114-120` → `attn_vsum_reduce` |
| 4 | SWA window copy read → write → read | 2.78 MB | **0.111 GB** | `pre_rest_v:2374-2393` → `window_copy.comp` → attention |
| 5 | SWA score plane + partials | 0.22 MB | 8.9 MB | as #1–3 at `W=1024` |

Not round-trips: `dattn` is written once and consumed by the post stage; `dqc` is copied to
`q.buf` only under `INKLING_QDUMP` (`:4944-4947`, default off); there is no per-token H2D/D2H
in this path (`d2h 0.00 MB`).

Total removable-by-restructure: **0.776 GB (fused) + 0.111 GB (SWA in-place) + 0.027 GB
(partials)** = 0.914 GB/token, 15.3 % of attention bytes. In ms: 4.6 (fused, which already
absorbs the global reduce latency) + ~0.5 (SWA staging bytes) + ~0.3 (SWA reduce dispatch).

### 4.2 Prefill, m > 1 (`prefill-chain`)

| # | round-trip | bytes | where |
|---|---|---|---|
| 1 | **none** — `attn_prefill2_q4d1` does online softmax in shared, bindings 0–6 only (q, k, v, r, rb, sink, out) | — | `prefill-chain.rs:97`, `:2235-2258`, `attn_prefill2.comp:80-86,110-111` |
| 2 | SWA window staging, per 64-query block per layer | 2 × 696 KB written + read | `prefill-chain.rs:1966-1970`, `:2162-2186`, `:2200-2205` |
| 3 | KV append (q4 build) | 1,280 B/token/layer, once | `:2189-2198` — necessary, not a round trip |

`INKLING_ATTN_V2=0` restores the old `ATTN64_SPV` for A/B (`prefill-chain.rs:1965`); that
kernel is the one that needs a score plane, and it is not the default.

Sizing #2: 40 SWA layers × (500,000/64) blocks × 1.39 MB ≈ **0.87 TB** of copy traffic per
cold 500K prefill (≈ 3.8 s at 230 GB/s, **0.04 %** of the 151.7 min wall). Prefill is
compute-bound (12.3 PFLOP at 2.16 TFLOP/s ≈ 95 min of the 151.7). **Removing the prefill
staging is not a lever**; it is listed only because it is the last staging round-trip left.
The prefill *is* re-reading K/V once per 64-query tile (`m/64` ≈ 7813 reads of 5.12 GB ≈
40 TB ≈ 174 s at 230 GB/s, ~2 % of wall) — also not a lever.

---

## 5. Next removable terms, in order of ms

Each row is one change, its byte term, its expected time, and the exact gate. Nothing here
was run for this audit.

### 5.1 `--fused` global attention as the default — **−4.6 ms** [M]

* Bytes: 92.2 MB/visit × 8 = **0.738 GB/token**, plus 2 of 4 dispatches and 2 of 4 barriers
  per global visit (16 dispatches, 16 barriers per token).
* Time: 3.12 → 2.54 ms/visit [M, `score-plane.md:20-25`]; measured again at 500K on the
  merged tree as 6.04 → 4.99 (ratio 0.826, co-tenant inflated 1.9×, `score-plane.md:210-214`);
  token pair 87 → 77 ms with 2912/1891 → 2896/1875 (§1.3).
* Gate (both must pass):
  1. **cos ≥ 0.999999** and `max_abs ≤ 1e-5` on a real 500K layer visit. Already measured:
     `cos 1.000000000`, `max_abs 2.384e-6`, `|fused| = |old|` [M, `score-plane.md:27-29`].
  2. **QA ≥ 9/10** on `q16d1` at 16K, budget 32, **3 seeds at temp 0.6 + 1 greedy seed**, and
     fused must not be worse than the two-pass arm on the same seeds. Current single run:
     fused **8/10**, two-pass on the same binary **9/10**, main pre-merge **7/10**
     [M, `score-plane.md:221-228`]. **This gate is not yet cleared** — 8/10 is one question
     short, and the 7/10 on the older main build is the same sampling spread, so it needs
     3 seeds to separate signal from noise. Do not land on 8/10.

### 5.2 72-byte KV cell instead of 80 — **−2.2 ms** [A], bit-exact

* Bytes: the 80 B cell is `4 × (f16 scale in the low half of a u32 + 16 B nibbles)` = 20 u32
  = 80 B, of which **8 B (the four high halves) are never read** (`attn_scores.comp:53`,
  `attn_vsum.comp:77`). Packing the four f16 scales separately gives 72 B/key/kv head:
  **−8 B × 8 kv × (500,114 × 8 visits + 1024 × 40) × 2 tensors = 0.517 GB/token**.
* Time: 0.517 GB at 237 GB/s = 2.18 ms (2.03 ms if fused is already on, at 254 GB/s).
* Gate: **bit-exact** — same f16 bits, same nibbles, same accumulation order in `dot3`, so
  `dattn` must be identical (`max_abs = 0`, not just cos 1.0), on a real 500K visit; plus
  QA ≥ 9/10 (expected identical). This is the only remaining *arithmetic-neutral* KV saving.
* Risk: touches the append/build path (`q4_append`, `q4_build`), `attn_scores`, `attn_vsum`,
  `attn_fused4`, `attn_prefill2_q4d1`, `window_copy` — wide blast radius, hence ranked below
  the one-flag change even though it is safer numerically.

### 5.3 SWA: read the ring in place, and merge the reduces — **−0.7 to −1.2 ms** [P]

* Bytes: the window copy (0.111 GB/token) plus one dispatch + one barrier per SWA visit.
  0.111 GB at 237 GB/s = **0.47 ms**; the extra dispatch + barrier ≈ 6 µs × 40 = 0.23 ms.
  So the window copy alone is ≈ **0.7 ms**.
* Time: merging `attn_vsum` + `attn_vsum_reduce` for the SWA instance removes one more
  dispatch + barrier per visit (≈ 0.23 ms [P]). Total ≈ **0.9–1.2 ms**.
  The change removes 2 of the 7 dispatches a SWA visit records (append×2 + wcopy in
  `pre_rest_v`; scores + stats + vsum + vred in attention), not 2 of 4.
* Gate: window copy removal is **bit-exact** (`window_copy.comp:36` already computes the same
  `start`, `len`, `%max_keys` — the attention kernel just has to index it); the reduce merge
  changes fp32 addition order → **cos ≥ 0.999999**; QA ≥ 9/10 for both.
* Do **not** just point `--fused` at the SWA instance: `attn_fused4` at `W=1024` is
  `(NKV/4) × ceil(1024/2048) = 2 × 1 = 2 workgroups` of 256 threads for the whole card
  (`serve-500k.rs:567`, `attn_fused4.comp:24,48`). That is less parallelism than the current
  32-workgroup score pass. SWA needs its own shape (1 WG per KV head, or 1 WG per 2 heads).

### 5.4 Sparse KV — **−18.5 ms** [M], **blocked by its gate**

* Bytes: 5.12 → ~2.4 GB at a 5 % union (measured variants: 11.34 % union → 0.581 GB read).
* Gate: ≤ 4.4 % error at ≤ 8 % union **and** QA ≥ 9/10. Current: 21.85 % error, QA 7/10
  (`plan-50.md:253`, `docs/kv-sparse-engine.md:372`). Fails badly; the scan kernel is also not
  correct yet. Nothing here should move until the selector passes.

### 5.5 Not worth doing

* Prefill window staging (§4.2): 0.04 % of prefill wall.
* Merging the global `stats`/`vred` reduces separately: subsumed by 5.1 (fused replaces all
  four dispatches with two).

---

## 6. Proposed diffs (not applied)

### 6.1 Make fused the default, with `--two-pass`/`--scoreplane` as the explicit control

```diff
--- a/rust-engine/src/bin/serve-500k.rs
+++ b/rust-engine/src/bin/serve-500k.rs
@@ -4755,16 +4755,17 @@
-        // The fused one-pass attention is the default: it reads K and V once and
-        // never materialises the 48 MB score plane. `--scoreplane` keeps the
-        // old two-pass path for A/B; `--fused` still selects the default.
-        // Two-pass attention is the default. The fused one-pass kernel measured
-        // 2.54 vs 3.12 ms/visit in the bench (cos 1.0) but 87 vs 77 ms p50 in the
-        // real 500K graph on 2026-11-30 -- a 10 ms regression. It stays behind
-        // `--fused` until its in-graph occupancy is explained. `--scoreplane` is
-        // kept as an explicit alias for the default so old A/B scripts still run.
+        // Fused one-pass attention is the default for the global visits: it
+        // reads K and V once and never materialises the 48 MB score plane.
+        // 3.12 -> 2.54 ms/visit clean; 87 -> 77 ms p50 at 500K with 2912/1891
+        // -> 2896/1875 dispatches/barriers (results/raw/combined-ab/). The
+        // earlier note that called this a 10 ms regression had the arms
+        // swapped. `--two-pass` / `--scoreplane` restore the score plane for
+        // A/B; SWA stays two-pass either way.
         let sel_want = flag(&args, "--sel-gpu");
         let mut attn_mode: u8 = if sel_want { 4 }
             else if no_fast_req { 0 }
-            else if flag(&args, "--fused") { 3 }
-            else if flag(&args, "--fast1") { 1 } else { 2 };
+            else if flag(&args, "--fast1") { 1 }
+            else if flag(&args, "--two-pass") || flag(&args, "--scoreplane") { 2 }
+            else { 3 };
```

Two landmines to fix in the same commit:

* The flag test above adds `--scoreplane` explicitly. Without that, once the default flips,
  `scripts/merge-verify.ps1:68` and `scripts/qa-controls.ps1:59` would silently A/B fused
  against fused.
* The 16K A/B (`:4769-4917`) sets `attn_mode = 2` on a fused mismatch (`:4914`) — that stays
  correct, but the warning text at `:4913` should say “fused mismatch; using two-pass”.

### 6.2 72 B KV cell (sketch)

```
current, per (kv,key), 20 u32 = 80 B:
  b = 0..3:  [ u32: low16 = f16 scale d_b | high16 UNUSED ][ u32 x4: 16 B nibbles ]
  = 4 x 20 B = 80 B, 8 B never read

proposed, group of 8 keys, two planes = 576 B / 8 keys = 72 B/key:
  scales : 8 keys x 4 blocks x f16           =  64 B, contiguous, 16 B aligned
  nibbles: 8 keys x 4 blocks x 16 B          = 512 B, contiguous, 16 B aligned
  dot3/attn_vsum read d from  scales[kv*M*4 + (key*4 + b)]
                   nib  from  nib[kv*M*16 + key*16 + b*4 .. +3]
```

No arithmetic change → the gate is bit-identity of `dattn`, which makes it falsifiable in one
run. Readers to touch: `attn_scores.comp:49-66`, `attn_vsum.comp:48,71-82`,
`attn_fused4.comp:56-93`, `attn_prefill2.comp:115-269`, writers `q4_build.comp`,
`q4_append.comp`, `q4_append_rows.comp`, plus `window_copy.comp:39-53` and the
`(u64, *80)` size arithmetic in `serve-500k.rs:2454-2455,2519` and `prefill-chain.rs:1482-1483`.

### 6.3 SWA in place + one reduce (sketch)

```diff
-        let ring = l.is_swa && mkeys == WINDOW_CAP;      // -> window_copy every visit
+        let ring = false;                               // attention indexes the ring itself
```
```
// ScorePush / VSumPush gain:  uint ring, uint k0;
// key -> kk = ring != 0 ? (k0 + key) % max_keys : key
// attn_scores.comp:49   base = (kv*p.max_keys + kk) * 20u
// attn_vsum.comp:48,71  vbase + kk*20u
```
and in `attn_vsum.comp`, accumulate straight into `dattn` (zeroed per visit) with fp32
atomics, dropping `attn_vsum_reduce` for the SWA instance. Gate: window removal bit-exact,
atomic order cos ≥ 0.999999.

---

## 7. Commands a measurement would need (card alone, one at a time)

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin serve-500k --target-dir target-serve
```

**Kernel A/B, one visit, best of 5 — fits beside a co-tenant (no expert bank):**

```powershell
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --bench-attn2-early --skip-fast-check 2>&1 | Tee-Object ..\results\raw\attn-bytes\bench-attn2.log
```

Pass if: `one visit` ≤ 3.25 ms, `fused one visit` ≤ 2.60 ms, ratio ≤ 0.85,
`fused vs score-plane dattn: max_abs <= 1e-5 cos >= 0.999999`.
(That harness prints `score plane removed: … MB/token`, which should read 769 at 500,846.)

**Token A/B, same binary, alternating, greedy.** Until §6.1 lands, `--two-pass` does not
exist yet: run **no attention flag** for the two-pass arm and `--fused` for the other. After
§6.1, replace the empty flag with `--two-pass`.

```powershell
$c = '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf','--ckpt-dir','..\results\raw\prefill-chain',
     '--ckpt-tag','srv30','--ctx','499995','--plan','..\fixtures\serve-500k-expert-plan.txt',
     '--questions','..\fixtures\serve-500k-questions-1.tsv','--skip-fast-check',
     '--decode','64','--temp','0','--top-p','1.0','--logits-hash'
for ($r=1; $r -le 3; $r++) {
  .\target-serve\release\serve-500k.exe @c             --out "..\results\raw\attn-bytes\two-$r.txt"
  .\target-serve\release\serve-500k.exe @c --fused     --out "..\results\raw\attn-bytes\fused-$r.txt"
}
```

Pass if, over 3 alternating pairs: fused p50 ≤ two-pass p50 − 3 ms, dispatch 2896 vs 2912,
barrier 1875 vs 1891. (That is what `Z-two-*`/`Z-fused-*` in `results/raw/combined-ab/` did;
they are the pair whose sign the code comment has backwards.)

**QA gate, 16K `q16d1`, budget 32, 3 seeds + greedy:**

```powershell
$q = '..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf','--ckpt-dir','..\results\raw\prefill-chain',
     '--ckpt-tag','q16d1','--ctx','16384','--no-wht','--plan','..\fixtures\serve-500k-expert-plan.txt',
     '--questions','..\fixtures\qa-gt16k-serve.tsv','--decode','320','--think-budget','32',
     '--effort','high','--skip-fast-check'
foreach ($s in 1..3) {
  .\target-serve\release\serve-500k.exe @q --fused    --temp 0.6 --out "..\results\raw\attn-bytes\qa-f$s.txt"
  .\target-serve\release\serve-500k.exe @q --scoreplane --temp 0.6 --out "..\results\raw\attn-bytes\qa-s$s.txt"
}
.\target-serve\release\serve-500k.exe @q --fused --temp 0 --out ..\results\raw\attn-bytes\qa-f-greedy.txt
```

Pass if fused ≥ 9/10 on at least 2 of 3 seeds and never below the two-pass arm on the same
seed. Score with `scripts/`-style manual grading as in `docs/qa-groundtruth.md`.

---

## 8. Honesty notes

* No new measurement was taken for this document. Every [M] is a cited line in an existing
  raw log or doc; every [A]/[P] is labelled.
* The 45 ms premise is contradicted by three independent measurements of the same attention
  kernels at the same `max_keys` (24.76 / 26.18 / ~26.9 ms). I have said so rather than fitting
  the byte table to 45 ms. If the operator still believes 45 ms, the implication is the
  opposite of “latency-bound”: it would mean attention runs at the token-average 132 GB/s,
  which the per-phase timings (277 / 233 / 272 GB/s) rule out.
* The fused default is proposed with an **open QA gate** (8/10 vs 9/10, single seed). It is
  the largest removable term and it is already built, but it must clear §5.1 before landing.
* The 72 B cell is bit-exact in principle but has the widest blast radius of anything here;
  it needs the append/write path changed in the same commit as five readers.
* The `rpt` slope method (repeat a phase 5×, divide by 4) measures marginal cost under load;
  its sum over all phases (194 ms) exceeds the 66.5 ms baseline, so it is not additive — it
  is used here only for the attention term, where its 26.18 ms agrees with the cumulative
  ablation’s 24.76 ms to 6 %.
* `--scoreplane` being unparsed is currently harmless (default == two-pass) and becomes a
  silent A/B corruption the moment §6.1 lands. Fix both in one commit.
* The 8 global visits are 4 physical layers with 3× re-reads on two of them; that is the
  loop architecture, not a bug, and it is not recoverable without changing the graph.
