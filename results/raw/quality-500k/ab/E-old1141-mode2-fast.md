# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131172, decode 32, sampler: greedy (temp 0)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific factual question about the Leo Tolstoy War and Peace passage. I need to find who suggested to Prince Vasili that Anatole
```

- question 36 tokens, answer 32; TTFT 4285 ms
- decode 3.64 s = 8.52 tok/s; p50 114 ms, p95 115 ms
- cache: hits 25405, misses 707, evictions 145, cold 1799.14 MB (26.07 MB/tok)
- KV +0.17 MB, end pos 131140; allocated 11.18 GB

