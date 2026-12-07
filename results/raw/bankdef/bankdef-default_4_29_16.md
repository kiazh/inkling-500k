# serve-500k transcript — 4 GiB GPU expert bank

- model: `C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `C:\Users\kiash\inkling-500k\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500066, decode 16, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who War War and Peace is by. War and Peace is a
```

- question 23 tokens, answer 16; TTFT 4063 ms
- decode 2.59 s = 5.80 tok/s; p50 169 ms, p95 172 ms
- cache: hits 14278, misses 698, evictions 314, cold 1756.92 MB (43.92 MB/tok)
- KV +0.10 MB, end pos 500034; allocated 12.53 GB

