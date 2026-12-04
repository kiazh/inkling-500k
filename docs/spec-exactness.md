# k=4 verify pass: root cause of the argmax mismatches

Status: CPU-only static analysis + replay of the committed logs, 2026-12-03.
**No GPU binary was launched** (serve-500k, prefill-chain, attn-*, v3-test and every
Vulkan tool stayed closed; the card is held), **no cargo build** was run on shared
sources, and no engine source was edited. Raw artifacts: the committed logs under
`results/raw/spec-verify/` (read-only) and the derived table
`results/raw/spec-exactness/ledger.txt` (`ledger.py` in the same folder reproduces it
from those logs). Code is cited from the spec worktree
`C:\Users\kiash\inkling-500k-wt\spec\rust-engine` at `201a20f`.

Tags: **[M]** measured (raw log or code count), **[P]** projected, **[A]** arithmetic.

> **Update 2026-12-03 21:30.** After `Tp4w` (§4) the SWA substitution is gone:
> the visit-0 table is all `0.00e0` and the first residual moves to visit 6,
> layer 6 pass 0. §10 identifies it as the pass-2 short-conv history in the
> m=1 reference and in `SpecHist`, not a copy length. The §0-§9 analysis below
> is the pre-Tp4w record and is kept unchanged.

---

## 0. Verdict

**The first numeric divergence in the whole m=4 pass is the SWA attention kernel, and
it is a kernel substitution, not a wiring bug.**

- At visit 0 (layer 0, pass 0) the m=4 pass reproduces the m=1 forward **exactly** on
  every input-side buffer: `dnorm/0..3 = 0.00e0`, `dq = 0.00e0`, `dk = 0.00e0`,
  `dv = 0.00e0`, `dkc = 0.00e0`, `dvr = 0.00e0`, `dqc = 0.00e0`, `drc = 0.00e0`,
  `dsink = 0.00e0` **[M, `stage9.log:44`]**. The only non-zero entry is
  `dattn/0 6.20e-6 … dattn/3 1.05e-5`, and the harness names
  `FIRST DIVERGENCE: visit 0 (layer 0 pass 0) dattn row 3 max_abs 1.049e-5`
  **[M, `stage9.log:46`]**.
- Layer 0 is an **SWA** layer (`is_swa = il % 6 != 5`, `prefill-chain.rs:1225`), and
  the two paths run **different kernels** there: the m=1 reference runs
  `Attn2::dispatch` (two-pass: `attn_scores` + `attn_stats_reduce` + `attn_vsum` +
  `attn_vsum_reduce`, `serve-500k.rs:2496-2502`), while the m=4 pass runs
  `attn_window.comp` (one-pass online softmax, 16-lane clustered dot,
  `serve-500k.rs:3681-3682` → `prefill-chain.rs:2214-2234`). Mathematically equal,
  numerically not: 1.049e-5 **[M]**.
- That 1e-5 is then multiplied by two discrete steps — the **q4 KV quantiser** and the
  **MoE top-8 router** — so it is not "noise that might stay small". One q4 nibble is
  ~1/8 of the block max (`q4_append_rows.comp:68-86`), i.e. **~1e7×** the 1e-7
  difference that produced it, and it is written once into the KV cache. The measured
  consequence is a **10.38 max_abs / cos 0.94864 logit difference in the very first
  pass** **[M, `exact4b.log:40`]**, before any history repair is used.

Candidate attribution:

| plan candidate | verdict | evidence |
|---|---|---|
| (a) rows4 GEMVs (4× expert bytes, 384 GEMVs) | **not the mismatch cause** — a pure *cost* defect | `dq/dk/dv = 0.00e0` at visit 0 **[M]**; the rows4 kernels are the same 64-lane tree per row (`q6_k_gemv_rows4.comp:1-6`) |
| (b) four-query attention | **cause** — but the *SWA* four-query path, not the global one | visit 0 is SWA; the global split-K was already replaced by Tp4 and is not the first divergence; 206→97 when it was replaced **[M]** |
| (c) history repair | **not the first divergence**; unproven at visits ≥1 | state exact at the start of pass 0 **[M]**; repair index arithmetic is correct after `762a557`; the pass-1 logit gap is consistent with the §2 amplifiers but also means a second divergence *source* at visit ≥1 cannot be excluded from these logs |

Two corrections to the record fall out of the logs:

1. **The pass is 97 mismatches, not 206, since the exact global attention landed.**
   `206 = 193 row + 13 emit` and `97 = 87 row + 10 emit` **[A]**; the plan's 206 is the
   pre-Tp4 number.
2. **The `A/B row0 max_abs 0 cos 1.0` in `201a20f` is a self-comparison, not a green.**
   At `li == 0` the A/B calls the *global* `Attn2`, whose `per_layer[0]` is `None` for an
   SWA layer, so `dispatch` returns without writing; `ab4` and `ab1` are then the same
   buffer **[M, code: `serve-500k.rs:3690-3698` + `519-520`]**. It cannot be used as
   evidence that Tp4 is exact.

---

## 1. The exact divergence point

Everything below is the first pass of `--spec-check 2` at 500K `srv30` (question prefill
23 tok, `pos0 = 500018`), the run that produces exactly **one** mismatch.

### 1.1 The visit-0 state table (m=4 vs m=1, max_abs)

| buffer | row 0 | row 1 | row 2 | row 3 |
|---|---:|---:|---:|---:|
| dnorm | 0 | 0 | 0 | 0 |
| dq | 0 | 0 | 0 | 0 |
| dk | 0 | 0 | 0 | 0 |
| dv | 0 | 0 | 0 | 0 |
| **dattn** | **6.20e-6** | **4.77e-6** | **5.72e-6** | **1.05e-5** |
| do | 2.24e-7 | 2.16e-7 | 1.79e-7 | 2.01e-7 |
| dpost | 5.96e-7 | 9.24e-7 | 9.54e-7 | 4.77e-7 |
| dmoe | 1.31e-6 | 1.97e-6 | 1.67e-6 | 1.67e-6 |
| prev | 1.43e-6 | 1.91e-6 | 2.15e-6 | 1.91e-6 |
| dkc / dvr | 0 | 0 | 0 | 0 |
| dqc / drc / dsink | 0 | 0 | 0 | 0 |

[M, `stage9.log:44`; identical table in `stage8.log:44`]

Reading it: the whole input side of the layer is bit-identical (norms, conv, rope, the
q/k/v **rows4 GEMV**, the KV append rows, the per-row rel-bias, the per-row sink). The
attention **output** is the first thing that differs, and it differs in the 1e-5 range
that a reassociated sum produces. `do` contracts it by ~0.04 (the o projection),
`dpost`/`dmoe`/`prev` then re-amplify by ~2× each — the profile of a passive residual
carrying a 1e-5 input, not of a new divergence source.

### 1.2 The first argmax flip

`--spec-check 2` gives **1 mismatch** in **2 passes** **[M, `stage5/6/7/8/9.log`, and
`exact4.log:45`, `exact4b.log:45`]**:

```
pass 2 pos 500019 x0 150409
SPEC MISMATCH pass 2 row 3: m=4 argmax 171960 vs m=1 150409 (pos 500022)
```

(Pass numbering in the printout is post-increment: "pass 2" is the second pass, the one
that starts at pos 500019.) Row 0 of that pass matches; **row 3 at pos 500022 flips**.
The logits of *all four rows* already differ by 6.80–10.38 with cos 0.95–0.98 in the
first pass **[M, `exact4b.log:40-43`]**, so the flip is an argmax near-tie inside a
10-unit logit error, not a 1e-5-scale event.

### 1.3 Minimal repro

```
serve-500k --spec-check 2        # 500K srv30, one question; 2 passes, 1 mismatch, wall 1.9 s
```
[M, `stage5.log:50-55`: `2 passes, 2 emitted, 1 mismatch`, `pass p50 311.9 ms`,
`wall 1.84 s`]

This is the smallest failing case: 8 row-comparisons, ~2 s of GPU, one mismatch, and it
is not contaminated by the accept loop (A = 0 on both passes because the stub drafter
repeats `x0`, `spec_stub` at `serve-500k.rs:3928-3930`). Pass 0's row 0 argmax agrees
with m=1, so the KV prefix at pos 500018 is identical in both arms and the comparison at
pos 500022 is legitimate.

The 64-token run is the *cascade*, not the defect: the first **emit** mismatch is at
pass 4 **[M, `exact4b.log:48`]**, and 96 of the 97 counts come at or after it, when the
spec pass and the m=1 reference attend to different prefixes. Only **1** mismatch exists
strictly before the first emit mismatch **[A, `ledger.txt`]**. Therefore:

> the 97 is an overestimate of the kernel defect *rate* and an underestimate of the
> requirement: one early flip is enough to destroy the whole pass.

This is also why the gate must use the **oracle** drafter (`--spec-exact`), not the stub:
with the stub, `pos` advances by 1 per pass and the two arms diverge in *input* after the
first flip, so no count beyond that point measures the kernel.

---

## 2. Why 1e-5 does not stay 1e-5: the two discrete amplifiers

The plan's implicit model ("a 1e-5 residual is small, so cos 0.99999 is enough") is
wrong for this graph. Two operations are not continuous in the sense that matters.

### 2.1 The q4 KV quantiser turns 1e-7 into ~1e-2, permanently

`q4_append_rows.comp` computes a per-32-element block scale from the block max and then
a 4-bit code:

```glsl
float d = mx / -8.0;                                  // :78
int q0 = int(clamp(x[xb + j] * id + 8.5, 0.0, 15.0));  // :83  id = 1/d
```

[M, `q4_append_rows.comp:68-86`]

- A pre-quantisation difference of 1e-7 flips a nibble when the value sits within 1e-7
  of a rounding boundary. The dequantised value then jumps by one step `d ≈ |max|/8`,
  i.e. **~1e-2 on a typical K element** — a 1e5–1e7 amplification.
- The scale itself is chosen by `argmax |x|` over the block (`:68-77`). If two elements
  are within 1e-7 at the top, the *winner can change*, and the whole 32-element block
  re-quantises with a different `d`.
- The cache is written **once** at an absolute key (`:88-92`), so the flip is permanent:
  every later query and every later pass that attends to that key sees the changed
  vector. There is no averaging-out.

This is the step that makes "bit-exact or nothing" literal, and it is why the measured
pass-1 logit gap (10.38) is two to three orders of magnitude larger than the visit-0
residual (1e-5): the residual reaches the K/V projection of the next visit, and the
quantiser converts it to a step.

### 2.2 The router is the second step

Top-8 of 128 is a discrete selection (`RoutePush { n_used: 8 }`,
`record_visit_spec` at `serve-500k.rs:3729-3731`). A 1e-4 shift in the gate logits flips
the 8/9 choice when the gap is smaller than the shift; the FFN output then changes by
one expert's contribution (~1/8 of the FFN, and the FFN is a large fraction of the
residual). `dmoe/0 = 1.31e-6` at visit 0 shows **no** flip there **[M]**, which is
consistent: the flip happens later in the pass.

Consequence for the design: a kernel that is "cos 1.0 up to 1e-6" is not a verifier.
Only the identical expression tree is.

---

## 3. Candidate elimination, with code evidence

### 3.1 (a) The rows4 GEMVs are exact; they are a cost defect only

- The rows4 kernels are the m=1 kernel with four accumulators and the **same per-row
  statement order and the same 64-lane tree**
  (`q6_k_gemv_rows4.comp:1-6,60-90`; `serve-500k.rs:2940-2957` builds one pipe per
  quant type and dispatches `(n_rows,1,1)` workgroups).
- Measured: `dq/dk/dv = 0.00e0` for all four rows at visit 0 **[M, `stage9.log:44`]**,
  and `dkc/dvr = 0.00e0` **[M]** for the appended KV rows. If the rows4 dot differed by
  even one ulp, `dq` would be nonzero.
- The real rows4 defect is bytes and launches: `record_experts4` loops the four rows and
  re-runs slot/gather/gu/dn per row (`serve-500k.rs:3573-3624`), i.e. 4 × 0.86 GB of
  expert reads and 384 GEMV dispatches. That is the union's job (candidate A in the
  plan), **not** an exactness item. Recorded so it is not re-blamed: *the 4× expert read
  fails on cost at 3.44 GB/pass, not on exactness.*

### 3.2 (b) The attention: the SWA kernel is the substitution

The m=1 and m=4 SWA paths are different algorithms on the same key set:

| | m=1 reference (two-pass) | m=4 pass (`attn_window`) |
|---|---|---|
| score | thread-serial 128-term ascending dot, `attn_scores.comp:50-68` | 16-lane clustered tree over 8-dim/lane partials, `attn_window.comp:224-239` |
| softmax | block max → block sumexp → tree over blocks (`attn_scores.comp:89-124`, `attn_stats4.comp:22-46`) then global max/rescale (`attn_stats_reduce.comp`) | running max with `acc *= exp(m-score)` per key (`attn_window.comp:242-256`) |
| V | 8-key unroll, lane-pair, ascending, then chunk sum (`attn_vsum.comp`, `attn_vsum4_reduce.comp:26-30`) | per-key `acc += pnew*vvv` on 8 dims/lane (`attn_window.comp:257-260`) |
| normaliser | `stats.sumexp` incl. sink | `lx` incl. sink as the initial max |

The key **set** is identical — I checked it because a window off-by-three would be a
much bigger bug. `window_copy.comp:33-37` sets `start = qbase + 1 - 1024`,
`len = qlast - start + 1`; with `n_q = 4, b0 = 0` that is `start = q0-1023, len = 1027`
(`pre_rest_v4` ring branch, `serve-500k.rs:3503-3523`). In `attn_window.comp`,
`kvbase = (qblk*cache_stride + kv*max_keys)*KW` (`:193`), `qkbase = kbase[qblk]`,
`qklast = qlast - qkbase` (`:135-138`), and the per-key bound is
`if (qkey - kk >= 1024u) continue` (`:221`). For row `t`, `qkey = 1023+t`, so the admitted
compact indices are `[t, 1023+t]` → absolute `[q0+t-1023, q0+t]`, exactly the 1024-key
window the m=1 kernel sees at `pos = q0+t` (`start = q0+t+1-1024`, `n_keys = min(pos+1,1024)`,
`qpos = n_keys-1`, `Attn2::dispatch` at `serve-500k.rs:519-548`).

So the SWA substitution is *not* a window bug and *not* a causal-bound bug: it is two
mathematically equivalent summations that disagree in fp32 at 1e-5. That is exactly the
error class the pass cannot tolerate (§2).

Two supporting facts:

- The fused **global** four-query split-K (`attn_fast_rows4`) *was* a real bug, with a
  different signature: rows 1–3 returned row 0's argmax on every pass (row-collapse)
  **[M, `g1.log` pass 1: m=4 rows `150409,150409,150409,150409`]**. Replacing it with the
  exact two-pass Tp4 removed that signature: pass 1 of `exact4.log`/`exact4b.log` has all
  four rows correct **[M]**.
- Tp4 (`attn_scores4.comp:52-58,82-88` and `attn_vsum4.comp:47-116`) is a *re-expression*
  of the m=1 two-pass, not a re-derivation: same 128-term serial dot in the same order,
  same 256-lane block max/sum tree, same 8-key V unroll, same ascending chunk sum. Its
  only structural differences are `n_keys = q0+4` with keys `> q0+t` written as `-1e30`
  (`attn_scores4.comp:90-120`), and the consequent extra 256-key block and extra
  2048-key chunk when `q0+4` crosses a boundary (`Tp4::dispatch`,
  `serve-500k.rs:3082-3117`). Both contribute **exactly 0** — a masked block has
  `sumexp = 0` so `0 · exp(-1e30 - m) = 0`, and a zero V partial added at the end of an
  ascending sum is an identity. It is therefore *expected* to be bit-exact — but this has
  never been measured (the A/B was vacuous, §0), so it is a gate item, not a conclusion.

### 3.3 (c) The history repair

Exonerated as the *first* divergence:

- At the start of pass 0 the state is exact (`dnorm/dq/dk/dv = 0`), which requires the
  conv history to be exact, and `dkc/dvr = 0` requires the per-row conv+append to be
  exact **[M]**.
- The repair arithmetic is right after `762a557`: `snapshot` stores slot 2→row 0,
  slot 1→row 1, slot 0→row 2 (`serve-500k.rs:3349-3362`), `capture` writes batch rows at
  stack rows 3..6 (`:3378-3384`), and `repair(A)` copies `3+A-lag → slot lag`
  (`:3387-3397`). For A=0 that is `[row 0, t-1, t-2]`, which is the correct history for
  the next position; for A=3 it is `[row 3, row 2, row 1]`. No branch, no host
  arithmetic beyond A.
- The first flip is in pass 2 while pass 1's logits are already 10 units off, i.e. the
  divergence is created *inside* a pass, before any repair is consumed.

What is **not** excluded: a second, larger divergence at visits ≥ 1 that the stage dump
cannot see, because `dump_report` stops at the first buffer above 1e-5
(`serve-500k.rs:4291-4302`) and visit 0's `dattn` is 1.049e-5 — *just* over the
threshold. If the true visit-1 `dnorm` were O(1) (an earlier binary reported 1.925,
`autonomous-log.md:6544-6550`), the dump would never print it. So the honest statement
is: **the first divergence is proven to be the SWA attention; whether it is the only one
is what the 256-position gate decides.** §5 gives the discriminating experiment.

---

## 4. Patch design A — exact SWA two-pass for four rows (`Tp4w`)

Goal: make the m=4 SWA attention the *same expression* as `Attn2(swa)` per row, without
touching the m=1 path, so the product baseline does not move.

### 4.1 Why the current single 1027-key plane cannot be made exact

The m=1 kernel's block statistics are taken over **four 256-key blocks starting at
compact index 0**. Row `t` of the shared 1027-key plane lives at compact indices
`[t, 1023+t]`; its four blocks would start at `t, 256+t, 512+t, 768+t`. A different block
partition changes the block maxima and therefore the `sum · exp(blockmax − max)` rounding
of the normaliser — a 1e-7-level difference, which §2 turns into a visible one. So the
plane must be **per-row aligned**: row `t`'s window at slots `0..1023` of plane `t`.

That costs 4 × 1024 × 80 B × 4 KV heads = **1.31 MB per SWA visit** built (plus 2.6 MB
read by scores+vsum), 52 MB built and 105 MB read per pass **[A]**, against 0.05 GB of
SWA KV — ~0.6 ms/pass at 250 GB/s, not the term.

### 4.2 File and line

**(1) Build four aligned planes — one `window_copy` dispatch.**
`window_copy.comp:27,33-37` hardcodes `BQ = 64`, so `n_q = 4` produces one 1027-key
plane. Add a push field `uint bq;` and replace `BQ` by `p.bq` in those two places
(`qbase = p.q0 + (b - p.b0) * p.bq`, `if ((b - p.b0) * p.bq >= p.n_q) return`,
`qlast = min(qbase + p.bq - 1, p.q0 + p.n_q - 1)`). Pass `bq = 64` from the m=1 path
(`pre_rest_v4` non-ring and ring branches, `serve-500k.rs:3514-3520,3532-3538`) so its
behaviour is byte-identical, and `bq = 1` from the spec path: block `b = t` then has
`qbase = q0+t`, `qlast = q0+t`, `start = q0+t+1-1024`, `len = 1024`, and writes plane
`b = t` because `dst = ((b*n_kv_heads + kv)*window_cap)*20 + i` (`:41`). One dispatch,
grid `(4, NKV, ceil(1088*20/256))`.

**(2) Four-query windowed two-pass — two shader variants.**
Take `attn_scores4.comp` and `attn_vsum4.comp` and add a per-row plane:
- scores: `uint base = ((t*NKV + kv)*max_keys + key)*20` instead of `(kv*max_keys+key)*20`
  (`attn_scores4.comp:67`), with per-row `len_t = min(q0+t+1, 1024)`,
  `query_pos = len_t-1`, `tau_t = 1.0`, and `if (key < len_t)` instead of
  `key < p.n_keys` (mask `-1e30` otherwise, `:115-119`). `dd = (len_t-1) - key` replaces
  `qp - key` (`:94`).
- vsum: `vbase = ((t*NKV + kv)*max_keys)*20 + g*5` (`attn_vsum4.comp:45`), same 8-key
  unroll and same lane mapping.
- `attn_stats4.comp` and `attn_vsum4_reduce.comp` are reused unchanged with
  `n_blocks = 4`, `n_chunks = 1`, `n_heads = 24`, `n_q = 4`.
Alternatively add one `uint win` push flag to the two existing shaders and branch; a
separate SPIR-V is lower risk and matches the existing `_rows4` convention.

**(3) Wire it.** Add `tpw: Tp4w` to `Attn4` (`serve-500k.rs:3002-3010`), build it next to
`tp` in `Attn4::new` (`:3121-3137`), skipping nothing (all 24 layers), and replace the
SWA branch of `record_visit_spec`:

```rust
// serve-500k.rs:3681-3682 today
if l.is_swa {
    l.record_attn(gpu, cmd, acts, m, q0, n_keys, 0, 1, true);   // attn_window
} else {
    for _ in 0..rn(R_ATTNG) { attn4.dispatch(gpu, cmd, li, q0); }
}
```
with `attn4.dispatch_swa(gpu, cmd, li, q0, q0)` for SWA layers (scores4w → stats4 →
vsum4w → reduce4, one barrier each), and keep the `!abl(A_ATTN)` guard.

**(4) Invariants the patch must not break.** `pre_rest_v4`'s ring branch currently also
appends K/V per block (`:3506-3513`); keep the append loop exactly as is (it is already
exact: `dkc/dvr = 0`), and only change the wcopy geometry.

### 4.3 Exactness argument

Row `t` of `Tp4w` reads the same 1024 dequantised K/V values as `Attn2(swa)` at
`pos = q0+t`, in the same compact order `j = 0..1023`, with the same `dd = 1023-j`,
`tau = 1`, the same rel-bias row and the same sink. Every arithmetic step is therefore
the same statement in the same order: the 128-term serial dot, the 256-lane block
max/sum tree, the block reduction, the 8-key V unroll and the one-chunk reduce. The
per-row accumulators are independent, as in `q6_k_gemv_rows4`. So this is bit-exact **by
construction**, not by tolerance.

### 4.4 Cost

| | today | Tp4w | delta |
|---|---:|---:|---:|
| dispatches / SWA visit | 2 (1 wcopy + 1 attn_window) | 5 (1 wcopy + 4) | **+3** |
| barriers / SWA visit | 2 | 5 | **+3** |
| dispatches / pass (40 SWA visits) | 80 | 200 | **+120** **[A]** |
| KV built / read per visit | 0.33 MB | 1.31 / 2.62 MB | +1.0 MB built, +2.3 MB read → +0.6 ms/pass at 250 GB/s **[A]** |

---

## 5. Patch design B — unify the m=1 SWA decode on `attn_window` (free, but a baseline move)

Instead of building a second exact kernel, delete the *difference*: make the m=1 SWA
decode path also run `attn_window`. Then the m=4 pass and the m=1 reference are the same
kernel, and the equality is exact for a reason that is stronger than §4.3 and costs
nothing.

- **Why it is exact.** `attn_window` is *chunk-boundary invariant*: the only stateful
  per-key operations are `mx`, `lx`, `acc` and they see the same key sequence in the same
  order whether the compact window starts at index 0 (n_q=1) or index 3 (n_q=4); the
  `BK=128` staging and the `barrier()` between chunks (`attn_window.comp:195-264`) touch
  no fp state. The per-query loop already reads/writes `qv[(qi-q0)*NH+head]`,
  `sr[(qi-q0)*r_stride]`, `sinkv[(qi-q0)*sink_stride]`, `ov[(qi-q0)*NH*head]`
  (`:164-172,180-190,266-280`), so a query in a 4-row dispatch computes the same
  expression as the same query in a 1-row dispatch. Only the *window* differs by
  construction, and §3.2 shows the admitted key set and `dd` are identical.
- **The change** is one line of routing, not a kernel: in `record_visit`
  (`serve-500k.rs:2496-2502`) drop the `attn2.win` preference for the decode path so the
  SWA branch calls `l.record_attn(...)` (= `attn_window`) as the `else` arm already does;
  and skip building `attn2.win` (`:6183`). `Attn2` for the window then disappears from the
  decode path entirely.
- **What it costs.** The m=1 token loses **120 dispatches and 120 barriers**
  (40 SWA visits × 3), i.e. **−3.1 ms at the measured 25.8 µs/dispatch** **[P]** and
  −0.44 ms at the 3.7 µs barrier floor **[A]**. The verify pass is unchanged.
- **What it risks.** The product's m=1 output changes at the 1e-6 level, which §2 says is
  not nothing. This is a **baseline re-freeze**, not a free swap: it needs the 64-token
  id run and the 16K QA at 3 seeds, and the historical `token-bank51-verify.txt` ids may
  legitimately move. Note the engine is already inconsistent here — SWA *prefill* uses
  `attn_window` (`prefill-chain.rs:1966-1971`) while SWA *decode* uses the two-pass — so
  B removes an existing inconsistency rather than creating one.

Recommendation: **A is the exactness fix that does not touch the product; B is the one
that buys back the dispatch budget.** Do A to clear the gate, run B's 3-seed QA in
parallel, and only then decide which one the 52 ms route can afford (§7).

### 5.1 The discriminating experiment if A does not reach 0/256

If A lands and mismatches remain, they are at visits ≥ 1 and the dump must be widened:
print the max_abs for **every** visit and buffer (not just the first above 1e-5), and run
`--spec-exact 2` so the history is clean. Then:
- if the first >1e-5 is still `dattn` at a SWA visit → another SWA-layer-specific
  substitution exists (e.g. `dynk/dynv` on the layer-11/17 slots);
- if it is `dnorm` at the first `v.shared` visit → the shared-history staging is the
  next defect, and the fix is in `SpecHist::caps`/`copy_pre`
  (`serve-500k.rs:3317-3341,3645-3649`), not in attention.

---

## 6. The gate: 0 mismatches over 256 positions

**G-A (primary, exactness).**
```
serve-500k --spec-exact 256      # 500K srv30, one question
```
64 passes × 4 rows = **256 row comparisons**, full acceptance every pass, so the spec
pass and the m=1 reference always see the same 4-token sequence and the KV prefix stays
in sync. `spec-check: PASS` and `0 mismatch(es)`; also require `0` `SPEC EMIT MISMATCH`
lines. ~64 × (8 m=1 forwards + 1 pass) ≈ 55 s of GPU plus load **[A]**.

Caveat to state before the run: **`--spec-exact` has never been executed on the card.**
Every logged pass in `results/raw/spec-verify/` has A=0 (1.0 tokens emitted per pass:
`63 passes, 64 emitted`), which is the stub's signature, not the oracle's. Its harness
path (`spec_run:4039-4045` drafts = greedy, `4151` A=3, `pos += 4`) is correct by
inspection, but it is unproven, so G-A's first run is also a harness test. If it errors,
run `--spec-check 8` and compare the first-divergence line only.

**G-B (robustness, duplicate token).**
```
serve-500k --spec-check 256      # 256 passes x 4 rows, stub drafter (x0 repeated)
```
Only meaningful after G-A: once a single row 0 flips, the stub arm's input history
differs from the reference's and every later count is invalid (§1.3). Report it as a
pass/fail on the first divergence, not as a rate.

**G-C (the other half of the exactness claim).** One run with the A/B fixed (§8.1) at
**layer 0 (SWA)** and **layer 5 (global)** must print `max_abs 0.000e0 cos 1.000000000`
for both. Until then, "Tp4 is exact" is an argument, not a measurement.

---

## 7. Expected pass-time effect

All per-dispatch arithmetic uses the measured pass: **299.3 ms / 3560 dispatches = 84.1
µs** [M/A, `exact4b.log:356,362`], with the m=1 token's 25.8 µs as the optimistic bound
[`breakdown2.log:56`].

| change | dispatches/pass | Δ vs today | pass time |
|---|---:|---:|---:|
| today (Tp4 global + `attn_window` SWA) | 3560 | — | **299.3 ms [M]** |
| A: `Tp4w` (4 two-pass + 1 wcopy per SWA visit) | 3680 | +120 | **+3.1 to +10.1 ms → 302–309 ms [P]** |
| B: unify the m=1 SWA on `attn_window` | 3560 | 0 | **0 ms on the pass [A]**; −120 dispatches on the m=1 token → 67 → ~64 ms [P] |
| the proof-only variant (4 × `attn_window` n_q=1) | 3800 | +240 | +6.2 to +20.2 ms [P] |

Two things this table changes in the plan:

1. **The exact-attention "premium" is negative, not +9–12 ms.** The exact global two-pass
   replaced the fused split-K and actually runs **2 more dispatches and 2 more barriers
   per global visit** (2 → 4, i.e. +16 per pass) **[A: code counts, `serve-500k.rs:3082-3117`
   vs `git show d945c69:.../serve-500k.rs` `Attn4::dispatch`; g1 predates the command
   counter (`b8da89d`, 01:01), so its count is arithmetic on the graph, not a reading]**,
   yet the pass went **442.8 → 299.3 ms** (−143.5 ms, −32.4 %)
   **[M, `g1.log:308` vs `exact4b.log:356`]**. So the saving is not a dispatch-count
   effect: the fused rows4 kernel was both wrong *and* slow (48.9 MB of 520-float
   partials over 245 chunks, grid `NH*n_chunks` = 5,880 WGs).
   `docs/spec-kernel/report.md` §4 ("the exactness premium is only +2.86 GB, +9–12 ms")
   is contradicted by the measurement. (Cross-run; the graphs differ only in the global
   attention kernel, and the documented token spread is 66–78 ms, so a 143 ms gap is not
   thermal.)
2. **The pass is dispatch-bound, so an exactness fix that adds dispatches moves away from
   52 ms.** For 52 ms at 3560 dispatches you need **14.6 µs/dispatch** [A] — 5.8× better
   than today's 84.1 µs. Even at the m=1 rate (25.8 µs) 3560 dispatches is **91.8 ms**
   [A]. The union removes 288 GEMV launches (384→96) → 3272 dispatches → 84 ms at the m=1
   rate [A]. So the 52 ms route needs *both* fewer dispatches and a better per-dispatch
   rate: B (which removes 120) is worth more than A (which adds 120) by 240 dispatches,
   i.e. ~6 ms at 25.8 µs [A]. That is the frame in which the choice between A and B
   should be made, and it is why `docs/plan-50.md`'s "52 ms composition" remains
   withdrawn until the dispatch count is in the table.

---

## 8. What was tested and failed (recorded, per the charter)

| hypothesis | where it failed | next method |
|---|---|---|
| rows4 GEMVs cause the mismatch | `dq/dk/dv/dkc/dvr = 0.00e0` at visit 0 **[M]**; same tree per row in `q6_k_gemv_rows4.comp:1-6` | keep the rows4 exactness claim; attack them only as bytes (union) |
| the global four-query split-K is the whole story | replacing it removed the row-collapse and 109 of 206 counts, but 97 remain **[M/A]** | localize the first divergence (done: SWA) |
| the history repair is the first divergence | state is exact at the start of pass 0; repair index arithmetic correct after `762a557` **[M]** | keep as the second-order suspect; widen the per-visit dump if G-A fails (§5.1) |
| "exact attention costs +9–12 ms" | exact two-pass measured **143.5 ms faster with 16 more dispatches** **[M/A]** | delete the premium from the cost model |
| `A/B row0 max_abs 0 cos 1.0` proves Tp4 | it compares the spec buffer to itself (global `Attn2` has `None` at an SWA layer) **[M, code]** | §8.1 |

### 8.1 The 3-line A/B fix (do this first; it is the cheapest GPU run in the plan)

`serve-500k.rs:3690-3698` must select the *window* Attention for SWA layers and a global
layer for the global kernel, and must place the reference dispatch before the copy:

```rust
// today: a2 = attn2 (global); per_layer[0] is None -> dispatch is a no-op
// fix:    let a2 = if l.is_swa { attn2_win } else { attn2 };
//         compare at li == 0 (SWA) AND li == 5 (global)
```
Expected: `6.2e-6` at layer 0 (the defect) and `0.000e0` at layer 5 if Tp4 is exact. Cost
one `--spec-check 2` run, ~2 s of GPU **[M, wall 1.84 s]**. This single run decides
whether A/B is one kernel or two, before any kernel is written.

---

## 9. Summary (10 lines)

1. The first divergence in the m=4 pass is **visit 0, layer 0 (SWA), `dattn` row 3 =
   1.049e-5**; every input-side buffer at that visit is exactly 0 **[M, `stage9.log:44,46`]**.
2. Layer 0 is SWA, and the m=4 pass runs `attn_window` (online softmax, clustered dot)
   while the m=1 reference runs the two-pass `Attn2` window kernel
   **[code: `serve-500k.rs:2496-2502,3681-3682`]**.
3. The key sets and relative distances are identical — this is fp reassociation, not a
   window or causal-bound bug **[code: `attn_window.comp:193-221`, `window_copy.comp:33-37`]**.
4. The rows4 GEMVs are exonerated: `dq/dk/dv/dkc/dvr = 0.00e0` **[M]**. Their defect is
   cost (3.44 GB/pass, 384 GEMVs), not exactness.
5. The history repair is not the first divergence; the state is exact at pass 0 and the
   repair index math is correct after `762a557` **[M]**.
6. The 1e-5 is amplified by the q4 KV quantiser (one nibble ≈ |max|/8, written once) and
   by the top-8 router; the measured result is **10.38 max_abs logits in pass 1**
   **[M, `exact4b.log:40`]**, so "bit-exact or nothing" is literal.
7. Minimal repro: **`--spec-check 2`** → 2 passes, **1 mismatch**, pass 2 row 3 at
   pos 500022, wall 1.84 s **[M, `stage5.log`]**.
8. Of the 97 counts, only **1** precedes the first emit mismatch; the rest are the
   cascade after the input histories diverge **[A, `ledger.txt`]**.
9. Patch A (`Tp4w`, four row-aligned 1024-key planes, `scores4w`/`vsum4w` + reuse
   stats/reduce) is bit-exact by construction and costs **+120 dispatches → +3 to +10 ms
   [P]**; patch B (unify the m=1 SWA on `attn_window`) is exact for the same reason and
   costs **0 ms on the pass, −120 dispatches on the token**, but re-freezes the baseline.
10. Gate: **`--spec-exact 256` → 0 mismatches over 256 rows**, plus the fixed A/B
    (§8.1) showing `0.000e0` at layer 0 and layer 5. The pass is dispatch-bound
    (84.1 µs/dispatch), so the exactness fix must be dispatch-neutral to keep 52 ms
    reachable — which is the argument for B.

---

## 10. Post-Tp4w residual: the layer-6 pass-2 short-conv history

Status: CPU static analysis + a CPU replica of the history stack, 2026-12-03.
Worktree `C:\Users\kiash\inkling-500k-wt\union2`, commit `52360d4`. No main source
was edited; no GPU run by this analysis (the card was on the 16K bench/QA jobs
while it was written). Tags **[M]** measured, **[P]** projected, **[A]** arithmetic.

### 10.1 The measured fingerprint

The widened dump (`cf578a5`) prints every divergence. At pass 1, with `Tp4w`
on, the first 40 lines are (`g1-dumpall-tp4w.log`):

| visit | layer/pass | buffer | row 0 | row 1 | row 2 | row 3 |
|---|---|---|---:|---:|---:|---:|
| 6 | L6 p0 | dattn | 0 | **1.141** | **2.021** | **1.119** |
| 6 | L6 p0 | dkc | 0 | **7.604** | **4.769** | **6.097** |
| 6 | L6 p0 | dvr | 0 | **3.047** | **4.159** | **3.373** |
| 8 | L7 p0 | dnorm | 0 | 1.288 | 1.686 | 2.052 |
[M, `results/raw/union2/g1-dumpall-tp4w.log`]

`dnorm/dq/dk/dv` at visit 6 are exact for all four rows (<1e-5; they are
earlier in the visit-major scan than `dattn`, so they are not in the list).
So the raw K/V going into the conv is bit-identical, and the conv output
(`dkc`, `dvr`) is the first thing that differs. **Row 0 is exact and rows
1..3 are not.** That is the signature of a batch-history defect, not a
kernel or a copy-length defect.

### 10.2 Why row 0 is exact and rows 1..3 are not

`conv_rows.comp` gives row `t` of a four-token block:

```
row 0: hist0, hist1, hist2
row 1: x0,    hist0, hist1
row 2: x1,    x0,    hist0
row 3: x2,    x1,    x0
```

Row 0 never reads a batch row; rows 1..3 read an increasing number of them.
Row 0 is exact, so `hist0..2` are correct. The difference must be the `x`
rows, i.e. which pass's raw K/V the batch uses for its own earlier rows.

The m=4 batch's `x0..2` are the pass-0 `acts.dk` rows of the same block.
The m=1 reference's `hist` for rows 1..3 is `LayerGpu::hist_*`. The three
loop passes share that scratch: pass 1/2 do `copy_pre` from their slot into
`l.hist_*`, `hist_step`, then `copy_post` back, so at the end of a token
`l.hist_*` holds the **pass-2** state. With `INKLING_PASS0_HIST` off (the
serve default; also what every gate used), the next reference token's pass-0
conv therefore reads pass-2 taps. This is the known behavior recorded in
`autonomous-log.md:3803-3808`: *the three loop passes share `LayerGpu::hist_*`,
so at a chunk/token boundary the layer's own buffers hold pass 2's short-conv
history and pass 0 continues from it.*

The reference has four rows at four positions, i.e. four tokens, so:

| row | m=4 batch taps | m=1 reference taps (PASS0_HIST off) |
|---|---|---|
| 0 | hist0, hist1, hist2 | hist0, hist1, hist2 |
| 1 | **P0(r0)**, hist0, hist1 | **P2(r0)**, hist0, hist1 |
| 2 | **P0(r1), P0(r0)**, hist0 | **P2(r1), P2(r0)**, hist0 |
| 3 | **P0(r2), P0(r1), P0(r0)** | **P2(r2), P2(r1), P2(r0)** |

Rows 1, 2, 3 differ in exactly 1, 2, 3 taps. The measured `dkc` differences
(7.604, 4.769, 6.097) are of the order of the pass-0 vs pass-2 layer-6 input
difference, which is O(1), times the conv weights. The bucket is exactly the
observed row set. **[A, code + `conv_rows.comp`]**

The second, independent defect is in `SpecHist::new`. It pushed the layer
sites on **every** pass:

```rust
caps[vi].push(layer_site[li][2]);          // post
caps[vi].push(layer_site[li][3]);          // ffn
if !v.shared {
    caps[vi].push(layer_site[li][0]);      // k
    caps[vi].push(layer_site[li][1]);      // v
}
```

so the pass-1/2 captures overwrote the pass-0 rows in the 7-row stack, and
`repair(A=3)` wrote `stack[6,5,4]` (the pass-2 rows) into `l.hist_*`. The
layer-6 site after one full pass is `[204,203,202]`, i.e. pass 2 tokens
4,3,2; with the pass-0 gate it is `[4,3,2]` **[M, `hist-index-check.log`
C3]**. This is not a length or offset error.

### 10.3 The copy lengths are correct

CPU replica of the Rust indices (`hist-index-check.py`, same folder; 184
sites, 8.57 MB arena) **[M/A]**:

| site | rows | row bytes | capture (4 rows) | repair (3 rows) |
|---|---:|---:|---:|---:|
| L6.k / L6.v | 1024 | 4096 | src 0 -> stack+12288, 16384 B | stack row 6/5/4 -> slot 0/1/2, 4096 B each |
| L6.post / L6.ffn | 2304 | 9216 | src 0 -> stack+27648, 36864 B | 9216 B each |

`snapshot` (slot 2,1,0 -> stack 0,1,2), `restore` (inverse) and `repair`
(`3+A-lag -> slot lag`) are index-correct. The 1024/2304 split, the 7-row
stack and the offsets all check out. The defect is **which pass's rows the
layer site captures**, and the reference's own per-token history.

### 10.4 Patch (worktree `52360d4`)

1. `SpecHist::new`: capture the layer sites only when `v.pass == 0`. Passes
   1/2 are already captured through their slot sites; the shared layers keep
   their pass-0 K/V and pass-2 post/FFN captures.
2. `--spec-*` forces the per-(pass, layer) history for the reference arm
   (`INKLING_PASS0_HIST` semantics, set before `Chain::new`). Plain serve
   keeps its documented default. This makes the reference's pass-0 taps
   `P0(r0..2)` and agrees with the batch; the repair writes the pass-0 rows.
3. `INKLING_HIST_TRACE=1` logs the layer-6 site table (rows, stack, capture
   dst and length, repair offsets), the caps of visits 6/18/30, and the
   repair row mapping. This is the instrumentation the brief asked for.

Prediction, stated before the GPU run: visit 6 is all `0.00e0`; the first
remaining divergence, if any, is the SWA `attn_window` n_q=1 vs n_q=4
reassociation at layer 0/1..5 (2.86e-6 scale) under `Tp4w` off, and nothing
above 1e-5 under `Tp4w` on. Gate: `--spec-exact 256` (Tp4w on) -> 0/256 x3,
then the 64 ids, then the 16K QA.

