# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131172, decode 32, sampler: greedy (temp 0)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific question about the War and Peace passage. I need to find Princess Mary Bolkon Bolkon Bolkonskaya Princess Mary Bol
```

- question 36 tokens, answer 32; TTFT 4237 ms
- decode 3.58 s = 8.66 tok/s; p50 112 ms, p95 114 ms
- cache: hits 25438, misses 674, evictions 115, cold 1718.27 MB (24.90 MB/tok)
- KV +0.17 MB, end pos 131140; allocated 11.18 GB

