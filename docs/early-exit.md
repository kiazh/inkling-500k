# Early exit: loop.count=2 is rejected on quality

Status: measured on the real model at 4K and 32K. This closes the
"remove one core pass" lever. Nothing below is projected unless marked.

## Verdict first

1. **The override works exactly as hoped mechanically.** `--override-kv
   inkling2_loop.loop.count=int:2` gives 36 visits (6 prelude + 2x12 core + 6
   postlude), `n_layer=36`, and 25% less KV (96.75 -> 72.57 MiB at 4K, 380.25
   -> 285.19 MiB at 32K). No GGUF copy or tensor patch is needed; no tensor
   shape depends on `loop.count`.

2. **The speed lever is real: +34% decode.** 4K 33.41 -> 44.82 tok/s, 32K
   30.41 -> 40.76 tok/s, prompt +34-36%, all-GPU. It is the largest measured
   decode gain from a single structural change so far, but it is unusable
   because the model no longer produces coherent text.

3. **Quality collapses.** 4K perplexity 8.38 -> 14.49 (**+72.8%**) over 16,384
   tokens (4 chunks); at 1K context it is 3.33 -> 7.49 (+125%); at a single 4K
   chunk 9.34 -> 15.18 (+62.5%). The gate was 10-15%. Generation degenerates
   into repeated words at both 4K and 32K.

4. **The 3-pass count is a trained fixed point, not a convergence point.**
   count=4 is also bad: PPL 14.10 (+68.1%), essentially the same as count=2.
   Both off-by-one counts land near 14 while count=3 is 8.4. Running more
   passes does not help, so "early exit after pass 2" is not a milder version
   of the trained computation; it is a different, out-of-distribution function.

5. **Even if quality had held, this was not a 50 lever by itself.** The
   count=2 traffic estimate at 500K is 5,609 MB/token = 45.5 tok/s at the
   255 GB/s ceiling, or ~39-40 tok/s scaled from the measured 33.8 ms kernel
   floor. 50 still needs sparse KV and engine work.

## Method

Model `models/Inkling-2-Mini-UD-IQ2_XXS.gguf`, b12810 `ca123ba76`, q4_0 K/V,
flash attention on, `-ngl 99 --n-cpu-moe 0` (whole model on the RX 6700).
Server `build/llama-b12810/build-vulkan/bin/llama-server.exe` (the b12810 tree
with the local attention-dump patch; Release `-O3 -DNDEBUG`), perplexity
`build/b12810-vulkan/llama-perplexity.exe`. Each speed point is a fresh cold
server and one 128-token request at temp 0; temp 1.0 is a second 128-token
request on the same server.

The loader reads `loop.count` in `load_arch_hparams`, validates it (`>=2` for a
fixed loop), sets `n_layer_all = 24 + (count-1)*12`, duplicates the physical
layer weights into the extra cache slots, and builds `count` core passes in
`graph`. KV overrides are applied by `llama_model_loader::get_key` before the
arch loader runs, so the metadata file is untouched. The perplexity tool was
re-checked with `-lv 4`: count=2 logs n_layer=36, count=4 logs n_layer=60
(`results/raw/early-exit/slotcheck-c2`, `slotcheck-c4`).

## Memory

| Context | count | visits | KV total | RS | compute | ready |
|---:|---:|---:|---:|---:|---:|---:|
| 4,608 | 3 | 48 | 96.75 MiB | 3.66 MiB | 91.52 MiB | 14.54 s |
| 4,608 | 2 | 36 | 72.57 MiB | 2.74 MiB | 84.05 MiB | 12.37 s |
| 36,864 | 3 | 48 | 380.25 MiB | 3.66 MiB | 138.77 MiB | 14.41 s |
| 36,864 | 2 | 36 | 285.19 MiB | 2.74 MiB | 131.30 MiB | 12.37 s |

The KV drop is exactly 6/8 of the global layers and 28/40 of the SWA visits.
Model buffer is unchanged at 7,847.03 MiB. The ready-time difference is the
smaller KV/compute allocation and graph reserve, not a different model load.

## Speed

Greedy 128 tokens, then an independent temp 1.0 sample:

| Context | Prompt tokens | count | prompt tok/s | decode tok/s | temp 1.0 tok/s |
|---:|---:|---:|---:|---:|---:|
| 4,608 | 3,843 | 3 | 146.94 | 33.41 | 32.59 |
| 4,608 | 3,843 | 2 | 199.23 | **44.82** | 43.27 |
| 36,864 | 32,554 | 3 | 67.63 | 30.41 | 29.49 |
| 36,864 | 32,554 | 2 | 90.63 | **40.76** | 39.24 |

The gain is +34.1% / +34.0% decode and +35.6% / +34.0% prefill. No
llama-server or vk-bench process was visible before any run; the 32K pair is
the cleanest because both runs were after shader warm-up. The 4K count=3
absolute is 33.4 here vs 38.4 in the Track G all-GPU control; the count ratio
is identical at 32K, so the relative result is robust. Raw `4k-c3`, `4k-c2`,
`32k-c3`, `32k-c2`. The stock-binary 4K run `4k-c3-stock` is excluded: it ran
at 13.74 tok/s, inconsistent with Track G's 38.39 on the same binary, and a
Track E server appeared during the session. Do not use it.

## Quality

`llama-perplexity` on the fixed War and Peace text `fixtures/prompt-32k.txt`,
non-overlapping chunks, q4 KV, all-GPU. The +/- is the tool's standard error.

| Eval | Context | count | PPL | delta |
|---|---:|---:|---:|---:|
| 2,048 tok | 1,024 | 3 | 3.3329 +/- 0.2152 | - |
| 2,048 tok | 1,024 | 2 | 7.4916 +/- 0.5523 | +124.8% |
| 4,096 tok | 4,096 | 3 | 9.3410 +/- 0.4936 | - |
| 4,096 tok | 4,096 | 2 | 15.1753 +/- 0.8697 | +62.5% |
| 16,384 tok | 4,096 | 3 | 8.3848 +/- 0.2187 | - |
| 16,384 tok | 4,096 | 2 | 14.4907 +/- 0.4083 | **+72.8%** |
| 16,384 tok | 4,096 | 4 | 14.0961 +/- 0.3737 | +68.1% |

Shorter context makes it worse, not better (1K: +125%), so this is not a
long-context effect. The count=4 control is decisive: 2 and 4 passes both land
near 14, while 3 passes is 8.4. The model was trained for exactly three passes.

Generation agrees:

- 4K, count=2, greedy: "The user wants a detailed summary ... Anna Empress
  Empress Pavlovna Empress Pavlovna Empress Empress Empress ... Napoleon
  Napoleon Napoleon ..."
- 4K, count=2, temp 1.0: "The user wants a detailed summary of the 181
  chapters' \"181 Chapter\"; I should the excerpts ... The Eighth Text ..."
- 32K, count=2, greedy: repeats "The user wants a detailed summary of the novel
  excerpt..." to the token limit.
- 32K, count=2, temp 1.0: invents "Chapter XVI" and "Adam naively duly
  respond".
- count=3 outputs at both contexts are coherent summaries of the opening of
  War and Peace.

The needle test was not run: the gate failed at perplexity by 5x and at plain
coherence, which a needle cannot rescue.

## Bytes and the 50 target (estimate)

From `results/raw/loop-bytes.txt`, count=3 = 2,810.70 MB weights + 4,655.19 MB
KV = 7,465.89 MB/token. One core pass is 690.31 MB of weights; dropping the
third pass also drops 1,152 MB of global KV and 14.16 MB of SWA KV:

    count=2 = 2,120.39 MB weights + 3,489.03 MB KV = 5,609.42 MB/token
    255 GB/s ceiling: 22.00 ms = 45.5 tok/s
    scaled from the measured 33.8 ms floor: 25.4 ms = ~39.4 tok/s

No 500K run was made. Quality fails at 4K, and a 500K prefill would cost hours.

## Why it fails, and what would be needed

The loop is not a refinement stack. Every pass starts from the prelude output,
and pass p>0 re-reads the previous pass's block outputs and `bank_out` through
the `mix`/`control` gates. The output head consumes the last pass's blocks. The
model has `loop.varying=false` and was trained with a fixed count of 3; passes
1 and 2 are distinct learned transformations. A count=2 run removes the final
transformation and feeds the postlude a representation it never saw in
training. The count=4 result confirms the converse.

A real early exit would require training or distilling a model that is trained
with a variable/anytime loop, or a trained exit head that predicts when the
state is sufficient. Neither exists for this checkpoint. Removing only part of
the third pass (e.g. the last residual block) would save ~0.35 GB/token and is
not supported by `loop.count`; it would need a patched graph and would still
face the same out-of-distribution problem.

## Consequence for the 50 target

- Early exit is closed. The measured 29-30 tok/s floor at 500K stands.
- The remaining legal levers are the sparse-KV design (5.65% shared 25% error,
  ~13.4 ms/8 visits, quality still unproven) and engine-level kernel/overlap
  work. Neither has an end-to-end 50 result.
- Do not claim 40/50 from this track. The only measured number here is +34%
  decode at 4K/32K for a model that no longer produces coherent text.

## Raw artifacts

`results/raw/early-exit/`:
- `summary.md` - all tables and excerpts in one file.
- `override-check/` - 4K count=2 smoke; log shows the override and n_layer=36.
- `4k-c3/`, `4k-c2/`, `32k-c3/`, `32k-c2/` - argv, stderr, load, done, sse,
  output.txt (greedy), output2.txt (temp 1.0).
- `ppl-1k-c3/`, `ppl-1k-c2/`, `ppl-4k-c3/`, `ppl-4k-c2/`, `ppl-16k-c3/`,
  `ppl-16k-c2/`, `ppl-16k-c4/` - perplexity logs.
- `slotcheck-c2/`, `slotcheck-c4/` - `-lv 4` logs proving n_layer=36/60.
- `4k-c3-stock/` - excluded contended run, kept for the record.

Runner: `scripts/early-exit-run.ps1`.
