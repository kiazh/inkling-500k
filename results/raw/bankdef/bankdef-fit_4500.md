# serve-500k transcript — 4 GiB GPU expert bank

- model: `C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `C:\Users\kiash\inkling-500k\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500058, decode 8, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who War War and Peace
```

- question 23 tokens, answer 8; TTFT 4058 ms
- decode 1.21 s = 5.78 tok/s; p50 170 ms, p95 171 ms
- cache: hits 11345, misses 559, evictions 180, cold 1413.95 MB (44.19 MB/tok)
- KV +0.08 MB, end pos 500026; allocated 12.52 GB

