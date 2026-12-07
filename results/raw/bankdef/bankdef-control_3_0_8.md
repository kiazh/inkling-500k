# serve-500k transcript — 4 GiB GPU expert bank

- model: `C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `C:\Users\kiash\inkling-500k\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500066, decode 16, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who War War and Peace is by. War and Peace is a
```

- question 23 tokens, answer 16; TTFT 4227 ms
- decode 2.69 s = 5.58 tok/s; p50 177 ms, p95 178 ms
- cache: hits 13141, misses 1835, evictions 1643, cold 4745.64 MB (118.64 MB/tok)
- KV +0.10 MB, end pos 500034; allocated 12.05 GB

