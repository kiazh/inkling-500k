# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131135, decode 8, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who wrote War and War
```

- question 23 tokens, answer 8; TTFT 2152 ms
- decode 0.60 s = 11.71 tok/s; p50 82 ms, p95 87 ms
- cache: hits 10059, misses 1845, evictions 1653, cold 4812.49 MB (150.39 MB/tok)
- KV +0.08 MB, end pos 131103; allocated 10.12 GB

