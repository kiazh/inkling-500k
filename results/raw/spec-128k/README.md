# 128K speculative-decoding raw results

Build: `research/spec-long/llama-src` (llama.cpp b12810 `ca123ba76` plus a
private patch that sets `n_rs_seq >= 8` for ngram drafts, so a K+1 verification
batch rolls back through the recurrent state without a full KV checkpoint).
Binary: `research/spec-long/build-spec/bin/llama-server.exe`.

Model: `models/Inkling-2-Mini-UD-IQ2_XXS.gguf` (mainline layout; sha256 in
`models/Inkling-2-Mini-UD-IQ2_XXS.gguf.sha256`).

Context: `-c 135168`, q4_0 K/V, `-fa on`, `-ub 256`, `--n-cpu-moe 6`, `-t 8`.
Prompt: `fixtures/prompt-128k.txt` (War and Peace + "write a detailed summary"),
129,434 tokens after the template.

Sampling: temp 1.0, top_p 1.0, top_k 0, min_p 0, seed 42 (per the Mainline
support note; temp 0 loops on small quants).

Slot reuse: the cold control request prefills once and stops with `n_predict=0`,
then saves the prompt-only slot KV. Every other config restores that slot and
runs with `cache_prompt=true`; the restored sequence is exactly the prompt, so
the first sampled token uses the saved recurrent state and no rollback is needed
before generation.

Runs:

- `spec-128k-control`: `ngram-map-k4v`, min_hits 65000 (never drafts); measures
  the patched-build plain cost with the same draft lookup overhead.
- `spec-128k-mapk-k3`: `ngram-map-k`, n=2, m=3.
- `spec-128k-mapk-k8`: `ngram-map-k`, n=2, m=8.
- `spec-128k-k4v-k3`: `ngram-map-k4v`, n=2, m=3.
- `spec-128k-k4v-k8`: `ngram-map-k4v`, n=2, m=8.

Each directory has `result.json`, `stderr.log`, `stdout.log`. The slot file is
under `research/spec-long/slots/` and is not committed (about 1.2 GB at 128K,
10 MB at 4K).

## 4K measured (temp 1.0, all GPU)

Context 4608, `--n-cpu-moe 0`, prompt `fixtures/prompt-4k.txt` (3,843 tokens),
256 generated, `--ctx-checkpoints 1`, slot restore `cache_n=3839`.

| run | tok/s | mean len | tokens/pass | ms/pass | speedup |
|---|---:|---:|---:|---:|---:|
| 4k-stock-clean (stock build, no spec) | 36.30 | 1.00 | 1.000 | 27.55 | 1.00 |
| 4k-control (patched, never drafts) | 35.18 | 1.00 | 1.000 | 28.42 | 1.00 |
| 4k-k4v-k3 (n=2 m=3) | 4.79 | 2.05 | 1.213 | 252.5 | 0.136 |
| 4k-k4v-k3-fixed (fixed draft len) | 2.84 | 2.07 | 1.219 | 425.0 | 0.081 |

The k4v-k3 run has 67 `sched_graph_realloc` events in 256 tokens. The verify
batch shape alternates between 1 and draft+1, and the draft length adapts, so the
Vulkan graph/pipelines rebuild each pass. Draft time is 0.56 ms total. The
fixed-draft patch did not help and is reverted. The stock path cannot measure the
intrinsic verify cost at batch 1 on Vulkan; see `docs/spec-decode.md` section 3.1.
