# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `srv30`, document 131072 tokens
- max_keys 131159, decode 32, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who wrote War and War and Peace. The prompt includes Leo Tolstoy's War and Peace. Need answer who wrote it. Need be careful
```

- question 23 tokens, answer 32; TTFT 3532 ms
- decode 4.66 s = 6.65 tok/s; p50 147 ms, p95 150 ms
- cache: hits 20428, misses 692, evictions 100, cold 1738.67 MB (31.05 MB/tok)
- KV +0.14 MB, end pos 131127; allocated 11.18 GB

