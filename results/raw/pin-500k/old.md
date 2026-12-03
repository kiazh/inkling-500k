# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500125, decode 64, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who War War and Peace is who War and War and Peace is. War and Peace is a novel by Leo Tolstoy. Need answer who War and Peace is. Need be careful: War and Peace is a novel by Leo Tolstoy. The user asks "Who wrote War and War and Peace?"
```

- question 23 tokens, answer 64; TTFT 1694 ms
- decode 4.36 s = 14.44 tok/s; p50 66 ms, p95 69 ms
- cache: hits 31879, misses 1529, evictions 905, cold 3687.11 MB (41.90 MB/tok)
- KV +0.22 MB, end pos 500082; allocated 13.12 GB

## q_natasha — Which character marries Natasha Rostova at the end of the novel?

```
The user is asking which character Natasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha
```

- question 34 tokens, answer 64; TTFT 2407 ms
- decode 4.23 s = 14.89 tok/s; p50 64 ms, p95 68 ms
- cache: hits 36582, misses 1050, evictions 1050, cold 2525.48 MB (25.51 MB/tok)
- KV +0.25 MB, end pos 500093; allocated 13.12 GB

## q_summary — Summarize the central events of the novel.

```
The user asks: "Summarize the main events of the novel.

The user wants a summary of the main events of the novel. The novel is Leo Tolstoy's "War and Peace. The user wants a summary of the main events. I should provide a clear, accurate summary of the main events of
```

- question 26 tokens, answer 64; TTFT 1839 ms
- decode 4.30 s = 14.64 tok/s; p50 66 ms, p95 69 ms
- cache: hits 33352, misses 1208, evictions 1208, cold 2913.49 MB (32.02 MB/tok)
- KV +0.23 MB, end pos 500085; allocated 13.12 GB

