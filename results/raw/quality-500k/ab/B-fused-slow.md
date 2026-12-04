# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131172, decode 32, sampler: greedy (temp 0)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific question about the War and Anna Scherer maid of honor scene. Need answer who suggested to Prince Vasili that Anatole should
```

- question 36 tokens, answer 32; TTFT 4576 ms
- decode 3.94 s = 7.86 tok/s; p50 122 ms, p95 133 ms
- cache: hits 25422, misses 690, evictions 125, cold 1755.59 MB (25.44 MB/tok)
- KV +0.17 MB, end pos 131140; allocated 11.18 GB

