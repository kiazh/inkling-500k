# serve-500k transcript — 4 GiB GPU expert bank

- model: `C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `C:\Users\kiash\inkling-500k\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500066, decode 16, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user is asking a simple factual question about the Leo Tolstoy Leo
```

- question 23 tokens, answer 16; TTFT 3787 ms
- decode 2.40 s = 6.25 tok/s; p50 157 ms, p95 160 ms
- cache: hits 13135, misses 1841, evictions 1649, cold 4736.19 MB (118.40 MB/tok)
- KV +0.10 MB, end pos 500034; allocated 12.05 GB

