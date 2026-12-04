# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 32768 tokens
- max_keys 32844, decode 8, sampler: greedy (temp 0)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific question about
```

- question 36 tokens, answer 8; TTFT 4871 ms
- decode 0.92 s = 7.57 tok/s; p50 129 ms, p95 130 ms
- cache: hits 16161, misses 735, evictions 152, cold 1856.20 MB (41.25 MB/tok)
- KV +0.11 MB, end pos 32812; allocated 10.66 GB

