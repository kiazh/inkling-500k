# qk-dump design: engine vs reference at the same token

Status: design + minimal diff, **not applied**. The card is held by `srv31`
(PID 9660) and `rust-engine/src/bin/serve-500k.rs` belongs to the merge agent.

## Why

The audit (docs/qk-cap-audit.md) proves the cap is present from artifacts, but the
engine and llama.cpp have never been diffed stage by stage on the *same token*:
the reference dump is llama.cpp's own forward pass, and the engine's Q dump is only
`dqc`. A stage dump gives the four missing comparisons and would settle any future
"is this op right at 500K" question in one GPU run instead of a 2-hour prefill.

## What exists already

`StageDump` (`serve-500k.rs:4760`) already allocates 16 host-visible buffers and
`capture` (`:4777`) copies, per visit and row:

| idx | name | len | meaning |
|---:|---|---:|---|
| 0 | dnorm | 2304 | normed attn input |
| 1 | dq | 3072 | Q proj, **pre-clip** |
| 2 | dk | 1024 | K proj, pre-conv |
| 3 | dv | 1024 | V proj, pre-conv |
| 4 | dattn | 3072 | attention output |
| 9 | dkc | 1024 | **K after conv + clip** |
| 10 | dvr | 1024 | V after conv + RMS |
| 11 | dqc | 3072 | **Q after clip** |
| 12 | drc | 384 | **R after clip** |
| 13 | dsink | 24 | **sink logit** |
| 14/15 | kvk/kvv | 160 | one q4 K/V row, all 8 heads (gated by `INKLING_DUMP_KV`, `:3185`) |

`record_visit` already accepts `dump: Option<&StageDump>` and calls `capture`
(`:3183-3188`). `TokPipe::prepare` already takes `dump, dump_row` (`:3246-3247`) and
every decode caller passes `None, 0`. So the decode path is one argument and one
write away; no new buffer, kernel or struct.

## Diff (3 hunks, ~30 lines)

Apply to `rust-engine/src/bin/serve-500k.rs` at `0e21785`.

1. after `let mut tp = TokPipe::new(...)` (`:7181`): allocate the dump when
   `INKLING_STAGE_WRITE` is set;
2. at the decode `tp.prepare` (`:7213-7214`): pass `stage.as_ref(), 0`;
3. after `tp.wait` (`:7216`): for the first 8 decode tokens, write row 0 of
   visit `(layer 5, pass 0)` as raw f32.

Bound: 14 files x 25,560 floats = 1.4 MB/token, 8 tokens, ~11 MB. One run.

## Comparison recipe (the point of the patch)

Run at 16K where the reference exists:

```
$env:INKLING_STAGE_WRITE='..\results\raw\qk-cap\stage16k'
$env:INKLING_DUMP_KV='1'
.\target-sub-d\release\serve-500k.exe ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-tag q16d1 --ctx 16384 --decode 8 --questions ..\fixtures\qa-gt16k.json
```

Then, with `t` = the query row of the last question token in
`results/raw/kv16-16k/dump/l5_*` (`qpos` from the mask), `tau = tau_of(q0)`:

| check | engine stage | reference | pass |
|---|---|---|---|
| Q clip+scale | `dqc * tau` | `l5_q[t]` | cos >= 0.9999, max_abs <= 1e-3 |
| K conv+clip | `dkc` | `l5_k[q0]` (f16->f32) | cos >= 0.9999 |
| V conv+RMS | `dvr` | `l5_v[q0]` | cos >= 0.9999 |
| R clip | `drc * tau` | solve `rel_bias[:, :1024] @ r = bias[t,:, :1024] + sink` | cos >= 0.999 |
| sink | `dsink` | `-bias[t, :, 1024]` | max_abs <= 1e-3 |
| q4 K | `kvk` | q4_0(`dkc`) | exact |

The sink row is the cheapest and sharpest: the audit proves `row 1024 == -sink`
algebraically; this check verifies it numerically on the engine's own sink, and
would catch any future change to the far-bias rule.

At 500K there is no external reference, so the same dump is used for self-checks:
`‖dqc‖ <= 22.627417` per head, `‖dkc‖ <= 22.627417`, `‖dvr‖ = sqrt(128)`, and
`dbias(d=1024) == 0` (the last one is derivable from `drc` and the rel_bias weight
on the host).

## Rollback

The patch is inert without `INKLING_STAGE_WRITE`; `stage` is `None`, `prepare` gets
`None, 0` exactly as today, and nothing is written. No behaviour or allocation
change on the default path.
