# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\inkling-ptqAn.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500095, decode 32, sampler: temp 0.6 top_p 1 seed 0x9e3779b97f4a7c15 (sampled)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific question who suggested to Prince Vasili that Princess Mary Bolkonskaya should marry Anatole. Let's look at the
```

- question 36 tokens, answer 32; TTFT 3618 ms
- decode 3.28 s = 9.46 tok/s; p50 96 ms, p95 106 ms
- cache: hits 25401, misses 711, evictions 115, cold 1778.73 MB (25.78 MB/tok)
- KV +0.17 MB, end pos 500063; allocated 12.81 GB

