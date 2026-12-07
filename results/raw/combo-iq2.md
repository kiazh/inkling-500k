# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 131072 tokens
- max_keys 131172, decode 32, sampler: temp 0.6 top_p 1 seed 0x9e3779b97f4a7c15 (sampled)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user asks: "Who suggested Princess Mary Bolkonskaya to Prince VasAnatole? No, the phrasing is Princess Mary BolBolkon bol
```

- question 36 tokens, answer 32; TTFT 2895 ms
- decode 2.71 s = 11.42 tok/s; p50 78 ms, p95 91 ms
- cache: hits 25298, misses 814, evictions 209, cold 2060.33 MB (29.86 MB/tok)
- KV +0.17 MB, end pos 131140; allocated 11.18 GB

