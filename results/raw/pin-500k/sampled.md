# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500125, decode 64, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who War War and Peace is who War and War and Peace is. War and Peace is a novel by Leo Tolstoy. Need answer who War and Peace is. Need be careful: War and Peace is a novel by Leo Tolstoy. The user asks "Who wrote War and War and Peace?"
```

- question 23 tokens, answer 64; TTFT 1639 ms
- decode 4.24 s = 14.86 tok/s; p50 64 ms, p95 66 ms
- cache: hits 32634, misses 774, evictions 166, cold 1942.88 MB (22.08 MB/tok)
- KV +0.22 MB, end pos 500082; allocated 13.12 GB

## q_natasha — Which character marries Natasha Rostova at the end of the novel?

```
The user is asking which character Natasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha
```

- question 34 tokens, answer 64; TTFT 2325 ms
- decode 4.19 s = 15.05 tok/s; p50 64 ms, p95 65 ms
- cache: hits 37159, misses 473, evictions 457, cold 1213.22 MB (12.25 MB/tok)
- KV +0.25 MB, end pos 500093; allocated 13.12 GB

## q_summary — Summarize the central events of the novel.

```
The user asks: "Summarize the main events of the novel.

The user wants a summary of the main events of the novel. The novel is Leo Tolstoy's "War and Peace. The user wants a summary of the main events. I should provide a clear, accurate summary of the main events of
```

- question 26 tokens, answer 64; TTFT 1772 ms
- decode 4.21 s = 14.98 tok/s; p50 64 ms, p95 66 ms
- cache: hits 34068, misses 492, evictions 492, cold 1261.74 MB (13.87 MB/tok)
- KV +0.23 MB, end pos 500085; allocated 13.12 GB

