# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\inkling-ptqAn.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `srv30`, document 250000 tokens
- max_keys 250100, decode 32, sampler: temp 0.6 top_p 1 seed 0x9e3779b97f4a7c15 (sampled)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user asks: "Who suggested to Prince Vasili that Anatole Princess Mary Bolkonskaya?" Wait, exact wording: "Princess Mary
```

- question 36 tokens, answer 32; TTFT 2736 ms
- decode 2.59 s = 11.96 tok/s; p50 73 ms, p95 84 ms
- cache: hits 25433, misses 679, evictions 90, cold 1690.98 MB (24.51 MB/tok)
- KV +0.17 MB, end pos 250068; allocated 11.50 GB

