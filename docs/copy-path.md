# The copy path: 28 dispatches, 89 `vkCmdCopyBuffer` calls, and the 4.03 ms that is routing

Date 2026-11-30. Engine `serve-500k`, checkpoint `srv30`, `max_keys` 500,306.
Method: **source read + existing raw logs, CPU only.** No GPU job was run for this audit
(the card is held); every measurement command is written out in §7.

Tags: **[M]** measured (raw log cited), **[A]** arithmetic from the source plus a measured
rate, **[P]** projected.

---

## 0. Verdict

| question | answer |
|---|---|
| What does `A_COPIES` disable? | **28 `copy_ranges` dispatches** — the per-visit history staging (`copy_pre`), not the 89 `vkCmdCopyBuffer` calls |
| Why does the copy count stay at 89? | `gpu::COPIES` counts only `cmd_copy` (`gpu.rs:590`); the staging is a compute dispatch, so it appears in `dispatch`, not `copy` |
| The 28, by identity | 20 extra-slot history loads + 6 shared/`is_sg` history loads + 2 `reset_prev` loads = 28 (**exactly** the dispatch delta 2912→2884) |
| Bytes they move | **2,095,104 B/token** (2.10 MB), all device-local |
| Cost of one copy at 144 µs? | **No.** 4.03 ms ÷ 28 is a bookkeeping artifact. Three independent bounds put the whole block at **≤ 0.25 ms** (§2) |
| The 89 calls | 72 ctrl plane→`dfin`, 8 `dpost`→`res`, 5 head-state gather, 1 H2D input row, 3 D2H (4 B, 800,232 B, 16 B) |
| PCIe | **85 of 89 are device-local.** 4 cross the boundary: 9,216 B H2D + 800,252 B D2H — exactly the dense-residency probe, confirmed to the byte |
| 28 vs PCIe | The 28 staging dispatches cross **nothing**; they are 100 % device-local |
| Ranked removable | logits D2H (0.064 ms) → per-slot history (−76 dispatches) → `dfin` alias (−72 copies) → head gather (−4) → `dpost`→`res` (−8). Total ≈ **0.16–0.5 ms**, 0.2–0.7 % of a 68 ms token |

The one sentence: *the phase table's `copies` row measures a state-corrupting ablation whose
routing diverges, not the copy cost; the real copy path is worth about a third of a
millisecond, and three quarters of that is the 800 KB logits download that greedy decode does
not need.*

---

## 1. What `A_COPIES` disables, exactly

### 1.1 The one call site

`serve-500k.rs:2430-2437` is the only block guarded by `A_COPIES`:

```rust
if !abl(A_COPIES) {
    if let Some((p, push)) = &vp.copy_pre {
        for _ in 0..rn(R_COPY) { gpu.dispatch(cmd, p, bytemuck::bytes_of(push), (push.n, 1, 1)); }
    }
}
gpu.barrier(cmd);
```

`p` is `COPY_SPV` = `copy_ranges.comp`, local size 256, one workgroup per range, up to six
source and six destination buffers named in the push constant (`copy_ranges.comp:10-28`,
`build_copy_pipe` at `serve-500k.rs:2151-2172`). **There is no `vkCmdCopyBuffer` here** —
that is why the ablation drops `dispatch` and `barrier` by 28 and leaves `copy` at 89.

Note also `copy_ranges.comp`'s own comment at `:3-9`: *“The decode token makes
~1000 copies of 4-30 KB each … a vkCmdCopyBuffer of that size costs ~2.8 us regardless of
size, so the command count, not the bytes, is the cost.”* This kernel is the consolidation
that already happened.

### 1.2 The 28, enumerated from `make_visits`

`prefill-chain.rs:2471-2504` builds the 48 visits. `copy_pre` exists iff at least one range
is pushed (`serve-500k.rs:2233-2255`): `sh` (shared or `is_sg` pass 0), `extra`
(`slot != phys`), or `reset_prev`.

| group | visits | count | ranges pushed | bytes |
|---|---|---:|---|---:|
| extra-slot history load | pass 1/2, `il ∈ {6..10, 12..16}`, slot 18..29 / 30..41 | **20** | `hk, hv, hp, hf` | 79,872 |
| shared-history load | `il ∈ {11,17}` × pass {0,1,2} | **6** | `hk, hv, hp, hf` | 79,872 |
| `reset_prev` only | `(il 6, pass 0)`, `(il 18, pass 0)` | **2** | `prev ← state_buf` | 9,216 |
| | | **28** | | **2,095,104** |

Range sizes come from `serve-500k.rs:2229-2231`: `nk = 3·NKV_ROWS·4 = 12,288 B`,
`np = 3·2304·4 = 27,648 B`, `nbf = 2304·4 = 9,216 B`.

Source/destination pairs (`serve-500k.rs:2241-2254`):

| range | source | destination | size |
|---|---|---|---:|
| `hk` | `chain.shared_hist[0/1].hk` or `chain.slots[slot-24].hk` | `l.hist_k` | 12,288 |
| `hv` | same, `.hv` | `l.hist_v` | 12,288 |
| `hp` | same, `.hp` | `l.hist_post` | 27,648 |
| `hf` | same, `.hf` | `l.hist_ffn` | 27,648 |
| reset | `l.state_buf(acts, src)` — `src=1` → `acts.blocks[0]` (il 6), `src=7` → `acts.blocks[2]` (il 18) | `acts.prev` | 9,216 |

Cross-check: 26 × 79,872 + 2 × 9,216 = **2,095,104 B**. 28 dispatches + 28 barriers is
exactly the measured delta (`visit-bench copies ... dispatch 2884.0 barrier 1887.0`).

**All of it is device-local.** `chain.slots`, `shared_hist`, `l.hist_*`, `acts.prev` and
`Acts::state*` are created with `buf(...)` (`host=false`), i.e. `DEVICE_LOCAL`
(`gpu.rs:237-241`). Nothing in `copy_pre` touches PCIe.

For completeness the sibling block, under `A_HIST` (`:2632-2641`), is `copy_post`: 48
dispatches, 2,254,848 B (`prev ← dffnout/res` 48 × 9,216; block-out 6 × 9,216; extra-slot
write-back 20 × 79,872; shared write-back 2 × 55,296; `is_sg` write-back 2 × 24,576).
So the whole history-staging subsystem is **76 dispatches and 4,349,952 B/token**.

---

## 2. Why one “copy” is not 144 µs

`4.03 ms / 28 = 143.9 µs`. Three independent bounds say the block is worth ≤ 0.25 ms:

**(a) The bytes cannot do it.** 2.10 MB at even 100 GB/s is 0.021 ms; at the measured
12.6 GB/s PCIe rate it would be 0.166 ms — and none of it is PCIe. For 2.10 MB to take
4.03 ms the copy would have to run at **0.52 GB/s**, 400× below the card's streaming rate.

**(b) The commands cannot do it.** 28 dispatches + 28 barriers. At the engine's documented
per-command order (2.8 µs, `copy_ranges.comp:4`) plus 3.7 µs per barrier that is 0.18 ms; even
at an implausible 10 µs per dispatch it is 0.38 ms. The 28 barriers exist only because
`cmd_copy`/`dispatch` bumps `gpu::WORK`, which defeats the barrier-elision at
`gpu.rs:648-653`; removing the dispatch removes both.

**(c) The in-graph repeat measurement says ≈ 0.** `--bench-rpt copy` repeats the copy phase
5× and takes `(n5 − n1)/4`, which is immune to cross-config drift. Eight independent raw
logs, same phase, occ 48:

| log | slope | per occurrence |
|---|---:|---:|
| `results/raw/weight-path/bench-all.err:66` | −1.35 ms | −7.01 µs |
| `results/raw/weight-path/bench-rpt-oldctrl.txt:54` | −0.06 ms | −0.29 µs |
| `results/raw/ffn-shape/rpt16-shape28.err:50` | −0.03 ms | −0.15 µs |
| `results/raw/m1-audit/kern-rpt.err:48` | −0.01 ms | −0.03 µs |
| `results/raw/m1-audit/c16k2-dynfix-rpt.err:121` | +0.02 ms | +0.11 µs |
| `results/raw/m1-audit/base-probe-rpt.err:48` | +0.11 ms | +0.58 µs |
| `results/raw/m1-audit/base-before-rpt.err:47` | +0.14 ms | +0.75 µs |
| `results/raw/m1-audit/dynfix-rpt-rpt.err:121` | +0.21 ms | +1.12 µs |

Median ≈ 0; the largest positive slope over 76 extra dispatches is **0.21 ms**.
`docs/weight-path.md:109` records the same conclusion independently: *“copies … 0.27 [ms]
cumulative + rpt copy −7 us”*.

### 2.1 What the 4.03 ms actually is: routing divergence, not copy cost

The phase-table configs are **single-bit removals, not cumulative** (`serve-500k.rs:3499-3500`
stores one bit per config). `A_COPIES` is unlike `A_ATTN` or `A_GU`: it does not remove
compute, it **leaves the shortconv history and the residual `prev` stale**. `hist_k/v`,
`hist_post`, `hist_ffn` feed the convs that produce `dnk/dnv/dpost/dffnout`; `prev` feeds
the depth-mix. Corrupt those and the router sees different inputs, picks different experts,
and the expert bank's miss count moves by megabytes — several ms either way.

The same table proves the mechanism, because **eight rows get slower when work is removed**:

| config | dispatches removed | Δ p50 |
|---|---:|---:|
| `post` | 184 | **+1.36 ms** |
| `ffnmix` | 240 | **+2.44 ms** |
| `router` | 144 | **+3.13 ms** |
| `situ` | 48 | **+0.73 ms** |
| `dn` | 48 | **+2.57 ms** |
| `wsum` | 48 | **+0.50 ms** |
| `ffnpost` | 96 | **+1.82 ms** |
| `hist` | 240 | **+4.43 ms** |
| — `copies` (subject row) | 28 | **−4.03 ms** |

A monotone cost table cannot have a positive Δ for a removal. `hist` (which also corrupts
state) swings +4.43 ms; `copies` swings −4.03 ms. This is the same failure mode already
recorded at `plan-50.md:204-205`: *“the first fused A/B reported +19 % when the controlled
term was +8 % because the arms diverged in routing.”*

Corroboration from the ablation's own counters: `ctrl` removes 576 dispatches **and**
`copy 89 → 17` (`plan-bank51b.log`), i.e. the 72 ctrl copies are correctly attributed, and the
remaining 17 is exactly 8 + 5 + 1 + 1 + 1 + 1 (§3). The accounting is right; the *timing*
interpretation of a state-corrupting arm is not.

**Conclusion: the 4.03 ms is not a copy budget to attack.** The honest copy budget is
≤ 0.25 ms for the 28 staging dispatches and ≤ 0.21 ms [M, repeat-slope bound] for all 76.
The phase-table method needs a fix (repeats, not removals) before it is used to pick targets.

---

## 3. The 89 `vkCmdCopyBuffer` calls, classified

`gpu::COPIES` is incremented once per `cmd_copy` (`gpu.rs:589-605`), which issues one
`vkCmdCopyBuffer` with one `VkBufferCopy`. The default token records 89. They decompose as:

| # | group | count | src → dst | size each | bytes | host? |
|---|---|---:|---|---:|---:|---|
| A | control plane staging | **72** | `acts.dmix + row·9216` → `acts.dfin` | 9,216 | 663,552 | dev |
| B | block residual | **8** | `acts.dpost` → `acts.res` | 9,216 | 73,728 | dev |
| C | head state gather | **5** | `x0`, `blocks[0..2]`, `prev` → `head.states + i·9216` | 9,216 | 46,080 | dev |
| D | token input row | **1** | `x0h` → `acts.x0` | 9,216 | 9,216 | **H2D** |
| E | sampled id | **1** | `h.idx` → `idxh` | 4 | 4 | **D2H** |
| F | logits | **1** | `h.capped` → `logitsh` | 800,232 | 800,232 | **D2H** |
| G | bank counters | **1** | `bank.counters` → `cnth` | 16 | 16 | **D2H** |
| | | **89** | | | **1,592,828** | |

**None of the 89 is a KV append or an attention partial.** The KV append is a compute
dispatch (`p_append_k` / `p_append_v`, `q4_append_rows.comp`) inside `pre_rest_v`
(`:2189-2202`), and the attention `scores` / `part` / `vpart` buffers are consumed in place by
the next kernel and never copied (see `docs/attn-bytes-audit.md` §2). So the classification the
question asks for is: **KV appends 0, attention partials 0, logits/D2H 3, input H2D 1, staging
85** (A = 72 control planes, B = 8 block residuals, C = 5 head inputs).

### A. 72 control plane copies — `:2061`

`record_ctrl_v`, called 3× per visit (`:2449-2451`, `js = [0,1,2]`) for every visit with
`v.pass > 0` (24 visits). `row = 0` for SWA layers, `j` for global. The visit's mix kernel
(`MIX_ROWS_SPV`, `n_queries = l.nq`, bound at `:2192`) writes all control planes into
`acts.dmix`; `pair`, `down_cur` and `apply` are built against `acts.dfin`
(`prefill-chain.rs:1923, 1927`), so each plane is copied out before use.

Cross-check: `ctrl` ablation leaves **17** copies → 72 are here. ✓

They cannot be merged into one multi-region `vkCmdCopyBuffer`: each copy is consumed by
`pair`/`down_cur`/`apply` **before the next `j` overwrites `dfin`**, so the three copies in a
visit are separated by dependent dispatches.

### B. 8 block-residual copies — `:2113`

`record_post_v`: for `l.il % 6 == 0` (layers 0, 6, 12, 18; 8 visits in the 48-visit plan)
`res ← dpost`; every other layer instead accumulates with `p_add` (`:2115-2116`).

### C. 5 head-state gather copies — `:2815`

`[x0, blocks[0], blocks[1], blocks[2], prev]` are contiguous sources into `head.states`
(5 × 9,216 = 46,080 B) because `head.mix` is the single-buffer depth-mix. The code comments
this itself (`:2812-2813`): *“the per-visit mix uses DEPTH_MIX_ROWS with direct bindings, so
the six-way gather copy the single-buffer mix needed is gone”* — true for visits, not yet for
the head.

### D–G. 4 host-crossing copies

| call | size | why |
|---|---:|---|
| `:2781` `x0h → acts.x0` | 9,216 | the CPU writes the token embedding into host-visible `x0h` (`TokPipe::commit` → `map_write`, `:2737`), then moves it to device-local `acts.x0` at the head of the token |
| `:2834` `h.idx → idxh` | 4 | the sampled token id; host reads it in `wait()` (`:2753`) |
| `:2835` `h.capped → logitsh` | 800,232 | the full capped logits vector; host reads it in `wait()` (`:2759`) and samples (`:5182`) |
| `:2836` `bank.counters → cnth` | 16 | cache hit/miss counters for the run report |

### Not in the 89 (default off)

`:2469` qdump copy (`INKLING_QDUMP`), `:2576` route trace (`--trace-routes`), `:2648-2651`
pass-0 snapshot and `:2802-2805` restore (`INKLING_PASS0_HIST`), `:2791` per-visit `prev`
snapshots (`INKLING_VISDUMP`), `:4502` state dump. All are 0 in the 89-copy token.

---

## 4. The host boundary, and the probe's numbers

`Gpu::create_buffer(..., host=true)` deliberately prefers **system RAM** over
`DEVICE_LOCAL|HOST_VISIBLE` (`gpu.rs:242-253`), so `x0h`, `idxh`, `cnth` and `logitsh` are
host memory and every transfer to them is PCIe.

`gpu::cmd_copy` counts `H2D_COPY_BYTES` / `D2H_COPY_BYTES` when exactly one side is host
(`gpu.rs:592-597`). Therefore:

```
H2D per token = D = 9,216 B
D2H per token = E + F + G = 4 + 800,232 + 16 = 800,252 B
```

**The dense-residency probe is confirmed exactly**, to the byte:
`results/raw/dense-residency/h2d-2tok.err` reports
`host-src cmd_copy +9216 bytes, host-dst cmd_copy +800252 bytes` on every step.

**The 28 are not part of it.** The `A_COPIES` dispatches move 2.10 MB between device-local
buffers and never cross the boundary; the probe's 809,468 B/token comes from the four
`vkCmdCopyBuffer` calls D–G, which are *not* touched by `A_COPIES`.

### 4.1 Is any of it on the critical path?

* **D (9,216 B H2D)** is the first command of the token (`:2781`, immediately after three
  `cmd_fill`s), so every visit waits for it. 9 KB at ~12.6 GB/s is ~0.7 µs. Keep.
* **F (800,232 B D2H)** is the last command before the final barrier (`:2835`), and
  `TokPipe::wait` then calls `queue_wait_idle` (`:2750`) before mapping it. So the GPU is
  busy until the copy completes and the host is blocked until idle: **~64 µs per token of
  unavoidable serial time when the copy is recorded** (800,232 B at 12.6 GB/s), plus the
  host-side mapping. On a 68 ms token that is 0.09 %; on the 82 ms contended token in
  `plan-bank51b.log` it is 0.08 %.
* **E (4 B)** and **G (16 B)** are negligible bytes but sit in the same `wait()`.

The expensive part is not the 800 KB per se, it is that **greedy decode does not need it**.
At `temp == 0` the host takes the GPU argmax (`:5183`, `out = argmax`) and `lg` is used only
by `--logits-hash` (`:5173-5180`). The copy is recorded unconditionally.

---

## 5. Ranked consolidation list

Ordered by expected ms. Gates are as requested: **bit-exact `max_abs == 0`**, or
**`cos ≥ 0.99999` + QA ≥ 9/10** (the repo's reference gate is 9/10, `plan-50.md:201-203`;
10/10 is the aspiration). Nothing here was run.

| rank | change | commands | bytes | ms [A] | gate |
|---:|---|---:|---:|---:|---|
| 1 | **Conditional logits download** (`temp>0` or `--logits-hash` only) | −1 | −800,232 PCIe | **0.064** | bit-exact (greedy argmax identical; hash unchanged when requested) |
| 2 | **Per-slot conv history** (delete `copy_pre` + `copy_post`) | −76 | −4,349,952 | **0.05–0.21** [M bound] | bit-exact |
| 3 | **`dfin` alias to `dmix + row·9216`** (delete the 72 ctrl copies) | −72 | −663,552 | **0.03–0.20** [A, per-copy 0.4–2.8 µs] | bit-exact |
| 4 | **Head gather: 5 regions → 1 command** | −4 | 0 | **0.006** | bit-exact |
| 5 | **`conv_post` writes `res` for `il%6==0`** | −8 | −73,728 | **0.011** | bit-exact |
| 6 | GPU-side sampling (removes D2H entirely, incl. E) | −1 | −4 | ~0 | needs the host RNG ported exactly; out of scope |
| — | `x0` H2D row | 0 | 0 | 0 | keep (0.7 µs, on the critical path) |

Notes per row:

1. **Logits (§5.1).** One flag threaded into `record_token`; skip `:2835` and skip the
   `map_read` at `:2759`. Saves 800,232 B of PCIe and, more importantly, the ~64 µs the GPU
   spends executing the copy inside the token. For sampled decode the logits are genuinely
   needed; a GPU sampler is the long-term fix, not this change.
2. **Per-slot history (§5.2).** The staging exists because `hist_*` is shared per *layer*
   while a layer can be visited up to three times with different slots. Give each visit (slot)
   its own `hist_k/v/post/ffn` + `prev` instead of copying in and out: 48 visits × 89,088 B ≈
   4.3 MB extra VRAM against ~1.0 GB of device-heap headroom (9.88 GB budget vs 8.85 GB
   device-local in `plan-bank51b.log`).
   The visit's conv/ffnconv pipes move from `LayerGpu` to `VisitPipes` (they are already
   built per visit for other reasons). Semantics are identical by construction: each visit
   reads exactly the bytes it used to copy in, and writes exactly the bytes it used to copy
   out. This is the largest single command-count cut in the file and it is bit-exact.
3. **`dfin` alias (§5.3).** `dmix` already holds the three planes. Bind the control's `dfin`
   descriptor to `dmix` with `buffer_offset = row·9216` (SWA: always 0) and delete the copy.
   Needs a `Gpu::bind_at(&pipe, &[(buf, off)])` variant (Vulkan allows `offset` in
   `VkDescriptorBufferInfo`). Watch the 4th `apply` variant, which writes `dfin`: it then
   writes `dmix[row]`, which is dead after `j`, so that is still correct.
4. **Head gather (§5.4).** Either one `vkCmdCopyBuffer` with 5 `VkBufferCopy` regions (each
   region may name a different source buffer — legal, and zero shader change), or bind
   `head.mix` to the 5 buffers the way `DEPTH_MIX_ROWS` already does and delete it entirely.
   The multi-region version is 20 lines and bit-exact; do it first.
5. **`dpost`→`res` (§5.5).** For `il%6==0`, `conv_post` can write `acts.res` directly; `dpost`
   is overwritten by the next visit's `msg` before any read (`:2054`, `:2032`), and
   `copy_post` uses `dffnout`/`res`, not `dpost`.

**Combined: −161 commands, −5.1 MB of device-local traffic, −0.8 MB of PCIe, ≈ 0.16–0.5 ms.**
That is the whole prize. It is 0.2–0.7 % of a 68 ms token, not 6 %.

---

## 6. Proposed diffs (not applied)

### 6.1 Conditional logits download

```diff
--- a/rust-engine/src/bin/serve-500k.rs
+++ b/rust-engine/src/bin/serve-500k.rs
@@ -2766,7 +2766,7 @@
     fn record_token(gpu: &Gpu, cmd: vk::CommandBuffer, chain: &Chain, bank: &Bank,
         vps: &[VisitPipes], p_fast: &[Option<Pipe>], p_comb: &Pipe, attn2: &Attn2,
         sel: Option<&SelState>, qd: Option<&QueryDump>, head: &HeadStatic, x0h: &Buf, idxh: &Buf, cnth: &Buf,
-        logitsh: &Buf, q0: usize, token_idx: usize, attn_mode: u8) {
+        logitsh: &Buf, need_logits: bool, q0: usize, token_idx: usize, attn_mode: u8) {
@@ -2834,7 +2834,9 @@
         gpu.cmd_copy(cmd, &h.idx, 0, idxh, 0, 4);
-        gpu.cmd_copy(cmd, &h.capped, 0, logitsh, 0, (h.n_unpadded * 4) as u64);
+        if need_logits {
+            gpu.cmd_copy(cmd, &h.capped, 0, logitsh, 0, (h.n_unpadded * 4) as u64);
+        }
         gpu.cmd_copy(cmd, &bank.counters, 0, cnth, 0, 16);
```

and in `TokPipe::wait`, `if self.need_logits { ... map_read(logitsh) ... } else { Vec::new() }`,
with `need_logits = logits_hash || temp > 0.0 || dump_prefix.is_some()` computed once at the
call site (`:5089-5108`).

### 6.2 Per-slot history (sketch)

```
VisitPipes gains: hist_k, hist_v, hist_post, hist_ffn, prev (per visit), and per-visit
conv_k/conv_v/conv_post/ffnconv pipes bound to them.
record_visit: drop `copy_pre`; the visit's own buffers already hold its state.
record_token: drop `copy_post`; the write-back is the buffer itself.
build_visit_pipes: allocate 79,872 B (4 hist) + 9,216 B (prev) per visit (~4.3 MB total).
```
Gate: run the same 64-token greedy decode with `--logits-hash` and compare all 64 hashes;
they must be identical (the bytes are the same bytes).

### 6.3 `dfin` alias

```diff
-            let row = if l.is_swa { 0 } else { j };
-            gpu.cmd_copy(cmd, &acts.dmix, (row * m * 2304 * 4) as u64, &acts.dfin, 0,
-                (m * 2304 * 4) as u64);
```
plus, at pipe build time (`prefill-chain.rs:1923-1928`):
```rust
let dfin_view = |row: usize| -> BufView { BufView { buf: &acts.dmix, off: (row * 9216) as u64 } };
for j in 0..3 { pair[j] = pipe_bound_to(dfin_view(j), &acts.dpost, dinv); ... }
```
(Pipe variants are per layer, so SWA builds one variant at offset 0, global builds three.)

### 6.4 Head gather, one command with five regions

```diff
-        for (i, src) in [&acts.x0, &acts.blocks[0], &acts.blocks[1], &acts.blocks[2], &acts.prev].iter().enumerate() {
-            gpu.cmd_copy(cmd, src, 0, &head.states, (i * 9216) as u64, 9216);
-        }
+        gpu.cmd_copy_multi(cmd, &[
+            (&acts.x0, 0, &head.states, 0),
+            (&acts.blocks[0], 0, &head.states, 9216),
+            (&acts.blocks[1], 0, &head.states, 18432),
+            (&acts.blocks[2], 0, &head.states, 27648),
+            (&acts.prev, 0, &head.states, 36864),
+        ], 9216);
```
with `cmd_copy_multi` issuing one `cmd_copy_buffer` with N `VkBufferCopy` regions and
counting `COPIES += 1` (so `--count-commands` reads 89 → 85, then 13 after §6.3 + §6.5).

### 6.5 `conv_post` writes `res` for block-start layers

```diff
-        if l.il % 6 == 0 {
-            gpu.cmd_copy(cmd, &acts.dpost, 0, &acts.res, 0, n);
-        } else {
+        if l.il % 6 == 0 {
+            // conv_post was bound to res for this layer at build time.
+        } else {
             let ap = StorePush { n: (m * 2304) as u32 };
             gpu.dispatch(cmd, p_add, bytemuck::bytes_of(&ap), grid64(m * 2304));
         }
```
i.e. bind `l.p_conv_post` to `acts.res` when `il % 6 == 0`, else to `acts.dpost`.

---

## 7. Measurements the card holder should run (one at a time)

**A. Marginal cost of the copy phase (the number that matters).** Repeats, not removals, so
routing cannot diverge:

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
$env:INKLING_RPT_ONLY='copy'
.\target-serve\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 `
  --plan ..\fixtures\serve-500k-expert-plan.txt --questions ..\fixtures\serve-500k-questions-1.tsv `
  --decode 24 --temp 0 --top-p 1.0 --skip-fast-check --bench-rpt `
  2>&1 | Tee-Object ..\results\raw\copy-path\rpt-copy.log
```
Expect a `rpt copy occ 48 n1 … n5 … slope …` line. Pass if `|slope| ≤ 0.30 ms`; that
confirms ≤ 0.25 ms and closes the 4.03 ms question. (Eight historical runs: median ≈ 0,
max +0.21 ms.)

**B. Copy count and bytes after each consolidation.**

```powershell
.\target-serve\release\serve-500k.exe <same args> --count-commands --h2d-report
```
Pass if: `copy 89 → 85` after §6.4, `→ 13` after §6.3, `→ 5` after §6.5, and `4` with
`--temp 0` after §6.1, with `host-dst cmd_copy +20 bytes` (4 + 16) instead of `+800252`.
Dispatch falls by exactly the number of removed copies. Barriers fall only where the removed
command was the *only* work since the previous barrier — the 28 `copy_pre` dispatches (−28,
which is the measured `A_COPIES` delta); the 72 ctrl copies and the 8 post copies sit next to
other dispatches and remove no barrier.

**C. Bit-exact gate for §6.2/§6.3/§6.4/§6.5.** Same binary, two runs, greedy:

```powershell
.\target-serve\release\serve-500k.exe <same args> --decode 64 --temp 0 --logits-hash `
  --out ..\results\raw\copy-path\before.txt 2> ..\results\raw\copy-path\before.err
# apply the change, rebuild, repeat as after.txt / after.err
fc /b ..\results\raw\copy-path\before.txt ..\results\raw\copy-path\after.txt
```
All 64 `logits-hash step N` lines must match bit-for-bit. §6.1 must additionally reproduce
them with `--temp 0`, and QA at 16K budget 32 must stay ≥ 9/10 for the sampled path.

**D. Do not re-measure this with `visit-bench copies`.** That arm corrupts state and its Δ is
a routing artifact (§2.1). If the table is regenerated, add a `--bench-rpt` column for every
phase that touches the residual stream, and mark single-bit removals of stateful phases as
"not a timing".

---

## 8. Honesty notes

* No measurement was taken for this document; every number is either a source reading, an
  arithmetic bound from a cited rate, or a cited raw log.
* I am **contradicting the 4.03 ms target**, not fitting it. The evidence is threefold:
  the byte rate it would imply (0.52 GB/s), the command ceiling (0.18 ms), and eight
  in-graph repeat slopes (median 0, max +0.21 ms). The phase table also contains eight rows
  whose sign is impossible, including `hist` at +4.43 ms.
* The routing-divergence explanation is a mechanism, not a proven cause. It is testable:
  run the `copies` arm with `--logits-hash` and compare the 64 token ids against the
  baseline. If the ids diverge, the arm is measuring routing. That test is #D in §7.
* §6.2 is a refactor, not a kernel change; it is bit-exact by construction but it touches the
  visit pipe construction, so it needs the full 64-token hash check, not just a spot check.
* The 72 ctrl copies **cannot** be collapsed into one multi-region command: each plane is
  consumed by `pair`/`down_cur`/`apply` before the next plane overwrites `dfin`. The only
  exact fix is the offset alias in §6.3.
* The 800 KB logits copy is load-bearing for `temp > 0` sampling (`:5182`); §6.1 removes it
  only for greedy/hash-free runs and does not pretend to speed up sampled decode.
