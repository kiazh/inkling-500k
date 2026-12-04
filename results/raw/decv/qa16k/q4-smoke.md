# serve-500k transcript — 4 GiB GPU expert bank

- model: `C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `C:\Users\kiash\inkling-500k\results\raw\v40\ckpt16k` tag `q16d3`, document 16384 tokens
- max_keys 16462, decode 8, sampler: temp 0.6 top_p 1 seed 0x1 (sampled)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a factual question
```

- question 36 tokens, answer 8; TTFT 4240 ms
- decode 0.94 s = 7.45 tok/s; p50 124 ms, p95 126 ms
- cache: hits 16221, misses 675, evictions 96, cold 1699.94 MB (37.78 MB/tok)
- KV +0.11 MB, end pos 16428; allocated 10.58 GB

## k02 — Who fetched the little princess's workbag at Anna Pavlovna's soiree?

```
We Prince Andrew BolAndrew bolBolkon
```

- question 38 tokens, answer 8; TTFT 4385 ms
- decode 0.92 s = 7.62 tok/s; p50 121 ms, p95 124 ms
- cache: hits 17280, misses 384, evictions 343, cold 983.55 MB (20.93 MB/tok)
- KV +0.12 MB, end pos 16430; allocated 10.58 GB

