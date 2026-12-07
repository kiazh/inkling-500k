# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\inkling-ptqAn.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131172, decode 32, sampler: temp 0.6 top_p 1 seed 0x9e3779b97f4a7c15 (sampled)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific question based on the provided text: "Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya
```

- question 36 tokens, answer 32; TTFT 1813 ms
- decode 1.78 s = 17.46 tok/s; p50 49 ms, p95 54 ms
- cache: hits 25143, misses 969, evictions 352, cold 2487.41 MB (36.05 MB/tok)
- KV +0.17 MB, end pos 131140; allocated 10.87 GB

