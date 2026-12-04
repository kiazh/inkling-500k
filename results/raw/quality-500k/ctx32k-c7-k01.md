# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 32768 tokens
- max_keys 32964, decode 128, sampler: greedy (temp 0)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific question about the War and Peace Project Gutenberg text. I need to find who suggested to Prince Vasili that Anatole should<|end_message|><|message_model|><|content_text|>Anna Pavlovna Scherer Princess Bolkonskaya Princess Bolkonskaya Princess Bolkonskaya Princess Bolkonskaya Princess Bolkonskaya Princess Bolkonskaya Princess Bolkonskaya Princess Bolkonskaya Princess Bolkonskaya Princess Bolkonskaya Princess Bolkonskaya Princess Bolkon Princess Bolkon Princess Bolkon Princess Bolkon Princess Bolkon Princess Bolkon Princess Bolkon Princess Bolkon
```

- question 36 tokens, answer 128; TTFT 3932 ms
- decode 13.34 s = 9.52 tok/s; p50 102 ms, p95 105 ms
- cache: hits 61833, misses 1143, evictions 521, cold 2890.68 MB (17.52 MB/tok)
- KV +0.42 MB, end pos 32932; allocated 10.66 GB

