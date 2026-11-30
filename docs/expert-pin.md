# Expert pin: built from the routing we serve

Date 2026-11-30. Status: measured on the 500K checkpoint.

The expert bank's static pin was built from a 316-token **32K greedy** MCT1 trace
(`results/raw/moe-cache-tune-32k/run-640-0.trace`, transplanted to 24 layers by
`scripts/serve-500k-plan.py`). At the sampling we actually serve (temp 0.6-0.7),
that pin covered 93.3% of the router's top-8 and pulled 60.7 MB/token cold over
PCIe. This document rebuilds the pin from a trace of **the routing the served
sampler actually produces**, with no router change and no quality cost.

## 1. Instrument: dump the router's top-8 per visit

`serve-500k --trace-routes <file>` copies `acts.dids` (the 8 expert ids the
router chose for a visit) into a host-visible buffer after the router dispatch,
then appends 48 rows per token:

```
<token> <visit> <layer> <pass> <expert0> .. <expert7>
```

The copy is gated by the flag. Runs without `--trace-routes` record zero extra
copies or barriers and their token timing is unaffected.

Run:

```powershell
serve-500k ..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf `
  --ckpt-dir ..\results\raw\prefill-chain --ckpt-tag c30 --ctx 499995 `
  --plan ..\fixtures\serve-500k-expert-plan.txt `
  --questions ..\fixtures\expert-pin-8q.tsv --decode 128 `
  --temp 0.6 --top-p 1.0 --think-budget 0 --no-wht --skip-fast-check `
  --trace-routes ..\results\raw\expert-pin\baseline-sampled.trace ...
```

`c30` predates the WHT KV basis, so `--no-wht` is required. The sampler also
applies the engine's usual 1.1x logit penalty over the last 64 sampled tokens;
the trace is of that exact path, not a bare softmax.

**Why the 500K checkpoint.** The routing decision depends on the 500K KV state,
and the 500K `c30` checkpoint loads in seconds. The 16K sibling was not used for
the shipped pin; it was used only for the instrumentation smoke test. (A 16K
trace is a valid fallback when the 500K checkpoint is unavailable, but it is a
different context and is not the evidence below.)

Trace coverage: 8 prompts (the 4-question QA set plus author/natasha/quote/theme),
128 decode forwards each. The prompt tokens are in the trace too; predictions
below are reported both over the whole trace and over the answer-path forwards
only.

## 2. Offline pin and a bit-exact cache model

`scripts/expert-pin.py`:

1. Scores every `(layer, expert)` by frequency, optionally multiplied by an
   exponential recency weight over the trace (`0.5 ** (age / half_life)`), and
   optionally by the marginal tail-only miss count.
2. Fills the pin exactly like `build_bank`: `pin_budget = budget -
   TAIL_SLOTS * sum(per_layer_expert_bytes) - 4 MiB`, experts taken in rank
   order while they fit.
3. Replays the trace through a bit-exact model of `slot_lookup.comp`: pinned
   experts hit; an unpinned expert hits if it is in the layer's 26-slot LRU
   tail; a miss takes the least-recently-used tail slot that is not already
   taken by an earlier id in the same dispatch. Cold bytes are charged at the
   real per-expert `gu+dn` byte size.
4. Writes the plan and a JSON manifest (pinned experts per layer, pin/tail/bank
   bytes, per-expert byte sizes, trace sha256, predictions).

The model is validated against the GPU: on the 27-forward 16K smoke trace
(`q16wht`, old pin) it reproduces the kernel's own counters exactly. Old-plan
simulation: hit 91.91%, cold 75.67 MB/token. Measured: hits 9529, misses 839
(91.91%), cold 2042.99 MB / 27 forwards = 75.67 MB/token. The same replay is
used for every prediction below.

## 3. Results

… (filled from the raw logs)

## 4. Honesty notes

… (filled from the raw logs)
