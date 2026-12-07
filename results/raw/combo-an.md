# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\inkling-ptqAn.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131172, decode 32, sampler: temp 0.6 top_p 1 seed 0x9e3779b97f4a7c15 (sampled)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user asks: "Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?"

We need answer based on War
```

- question 36 tokens, answer 32; TTFT 2746 ms
- decode 2.56 s = 12.12 tok/s; p50 74 ms, p95 81 ms
- cache: hits 25262, misses 850, evictions 233, cold 2131.16 MB (30.89 MB/tok)
- KV +0.17 MB, end pos 131140; allocated 10.87 GB

