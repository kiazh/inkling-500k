# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `c7`, document 32768 tokens
- max_keys 32847, decode 8, sampler: greedy (temp 0)
- fast attention: not checked

## k01 — Who suggested to Prince Vasili that Anatole should marry Princess Mary Bolkonskaya?

```
The user is asking a specific factual
```

- question 36 tokens, answer 8; TTFT 13183 ms
- decode 6.60 s = 1.06 tok/s; p50 48 ms, p95 6295 ms
- cache: hits 16155, misses 741, evictions 152, cold 1866.82 MB (41.48 MB/tok)
- KV +0.11 MB, end pos 32812; allocated 10.66 GB

## k02 — Who fetched the little princess's workbag at Anna Pavlovna's soiree?

```
The user is asking a specific factual
```

- question 38 tokens, answer 8; TTFT 7967 ms
- decode 6.30 s = 1.11 tok/s; p50 47 ms, p95 5996 ms
- cache: hits 17201, misses 463, evictions 432, cold 1176.39 MB (25.03 MB/tok)
- KV +0.12 MB, end pos 32814; allocated 10.67 GB

## k03 — In which city was Count Bezukhov dying?

```
The user is asking a factual question
```

- question 27 tokens, answer 8; TTFT 7497 ms
- decode 0.35 s = 20.21 tok/s; p50 47 ms, p95 48 ms
- cache: hits 13074, misses 366, evictions 362, cold 946.56 MB (26.29 MB/tok)
- KV +0.09 MB, end pos 32803; allocated 10.67 GB

## k04 — In which city did Anna Pavlovna's opening soiree take place?

```
The user asks: In which city did
```

- question 33 tokens, answer 8; TTFT 7488 ms
- decode 0.35 s = 19.96 tok/s; p50 47 ms, p95 47 ms
- cache: hits 15409, misses 335, evictions 335, cold 874.64 MB (20.82 MB/tok)
- KV +0.10 MB, end pos 32809; allocated 10.67 GB

## k05 — How much did Anatole cost Prince Vasili each year?

```
The user is asking a specific factual
```

- question 29 tokens, answer 8; TTFT 7344 ms
- decode 0.41 s = 16.88 tok/s; p50 57 ms, p95 58 ms
- cache: hits 13823, misses 385, evictions 385, cold 1003.87 MB (26.42 MB/tok)
- KV +0.09 MB, end pos 32805; allocated 10.67 GB

## k06 — How old was Pierre when he returned to Moscow from abroad?

```
The user is asking a specific factual
```

- question 29 tokens, answer 8; TTFT 7929 ms
- decode 6.68 s = 1.05 tok/s; p50 56 ms, p95 6326 ms
- cache: hits 13858, misses 350, evictions 350, cold 909.40 MB (23.93 MB/tok)
- KV +0.09 MB, end pos 32805; allocated 10.67 GB

## k07 — Who was the illegitimate son of Count Bezukhov?

```
The user is asking a factual question
```

- question 30 tokens, answer 8; TTFT 7900 ms
- decode 6.79 s = 1.03 tok/s; p50 57 ms, p95 6437 ms
- cache: hits 14228, misses 364, evictions 364, cold 934.45 MB (23.96 MB/tok)
- KV +0.10 MB, end pos 32806; allocated 10.67 GB

## k08 — Who was Prince Andrew Bolkonski's wife?

```
The Princess Bolkon Bolkon Bol
```

- question 28 tokens, answer 8; TTFT 13752 ms
- decode 0.41 s = 16.97 tok/s; p50 56 ms, p95 56 ms
- cache: hits 13500, misses 324, evictions 324, cold 831.60 MB (22.48 MB/tok)
- KV +0.09 MB, end pos 32804; allocated 10.68 GB

## k09 — Who told the story of the Duc d'Enghien at Anna Pavlovna's soiree?

```
The user asks: Who told the story
```

- question 39 tokens, answer 8; TTFT 14094 ms
- decode 5.84 s = 1.20 tok/s; p50 57 ms, p95 5477 ms
- cache: hits 17643, misses 405, evictions 405, cold 1042.52 MB (21.72 MB/tok)
- KV +0.12 MB, end pos 32815; allocated 10.68 GB

## k10 — Summarize the conversation between Prince Andrew and Pierre in Andrew's study.

```
The user wants a summary of the conversation
```

- question 32 tokens, answer 8; TTFT 13416 ms
- decode 0.45 s = 15.60 tok/s; p50 57 ms, p95 67 ms
- cache: hits 15012, misses 348, evictions 348, cold 898.12 MB (21.91 MB/tok)
- KV +0.10 MB, end pos 32808; allocated 10.68 GB

