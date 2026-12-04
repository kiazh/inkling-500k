# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131172, decode 32, sampler: greedy (temp 0)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user asks: Who suggested to Prince Vasili that Anatole should Scherer Anatole Princess Mary Bolkon Bolkonskaya?

Need answer from text
```

- question 36 tokens, answer 32; TTFT 2395 ms
- decode 2.01 s = 15.46 tok/s; p50 61 ms, p95 63 ms
- cache: hits 25454, misses 658, evictions 106, cold 1665.02 MB (24.13 MB/tok)
- KV +0.17 MB, end pos 131140; allocated 11.18 GB

