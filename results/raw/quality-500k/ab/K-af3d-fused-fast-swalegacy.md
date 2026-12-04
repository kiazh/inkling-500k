# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131172, decode 32, sampler: greedy (temp 0)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific factual question about the Leo Tolstoy War and Prince Vas Vasili's Anatole Princess Mary Bolkon Bolkon Bol
```

- question 36 tokens, answer 32; TTFT 1810 ms
- decode 1.48 s = 20.99 tok/s; p50 45 ms, p95 47 ms
- cache: hits 25432, misses 680, evictions 122, cold 1729.88 MB (25.07 MB/tok)
- KV +0.17 MB, end pos 131140; allocated 11.18 GB

