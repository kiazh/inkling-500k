# serve-500k transcript — 4 GiB GPU expert bank

- model: `C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `C:\Users\kiash\inkling-500k\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500058, decode 8, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who War War and Peace
```

- question 23 tokens, answer 8; TTFT 3998 ms
- decode 1.20 s = 5.84 tok/s; p50 168 ms, p95 169 ms
- cache: hits 11499, misses 405, evictions 72, cold 1029.09 MB (32.16 MB/tok)
- KV +0.08 MB, end pos 500026; allocated 12.52 GB

