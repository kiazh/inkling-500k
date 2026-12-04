# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131135, decode 8, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who wrote War and Peace
```

- question 23 tokens, answer 8; TTFT 1880 ms
- decode 0.54 s = 12.95 tok/s; p50 76 ms, p95 79 ms
- cache: hits 10101, misses 1803, evictions 1611, cold 4683.76 MB (146.37 MB/tok)
- KV +0.08 MB, end pos 131103; allocated 10.12 GB

