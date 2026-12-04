# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131172, decode 32, sampler: greedy (temp 0)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific question about the War and Peace text. I need to find who suggested to Prince Vasili that Anatole should marry Princess
```

- question 36 tokens, answer 32; TTFT 5304 ms
- decode 4.59 s = 6.76 tok/s; p50 144 ms, p95 147 ms
- cache: hits 25403, misses 709, evictions 149, cold 1801.79 MB (26.11 MB/tok)
- KV +0.17 MB, end pos 131140; allocated 11.18 GB

