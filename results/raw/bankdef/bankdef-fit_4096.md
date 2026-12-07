# serve-500k transcript — 4 GiB GPU expert bank

- model: `C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `C:\Users\kiash\inkling-500k\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500058, decode 8, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who War War and Peace
```

- question 23 tokens, answer 8; TTFT 4083 ms
- decode 1.21 s = 5.76 tok/s; p50 171 ms, p95 172 ms
- cache: hits 11179, misses 725, evictions 341, cold 1831.98 MB (57.25 MB/tok)
- KV +0.08 MB, end pos 500026; allocated 12.52 GB

