# serve-500k transcript — 4 GiB GPU expert bank

- model: `C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `C:\Users\kiash\inkling-500k\results\raw\v40\ckpt16k` tag `q16d3`, document 16384 tokens
- max_keys 16462, decode 8, sampler: temp 0.6 top_p 1 seed 0x1 (sampled)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user asks: "On the assumption
```

- question 36 tokens, answer 8; TTFT 12169 ms
- decode 1.19 s = 5.89 tok/s; p50 153 ms, p95 157 ms
- cache: hits 16209, misses 687, evictions 111, cold 1738.42 MB (38.63 MB/tok)
- KV +0.11 MB, end pos 16428; allocated 10.56 GB

## k02 — Who fetched the little princess's workbag at Anna Pavlovna's soiree?

```
We Prince HipHippolyte? No
```

- question 38 tokens, answer 8; TTFT 4819 ms
- decode 1.14 s = 6.14 tok/s; p50 146 ms, p95 156 ms
- cache: hits 17233, misses 431, evictions 390, cold 1097.10 MB (23.34 MB/tok)
- KV +0.12 MB, end pos 16430; allocated 10.56 GB

