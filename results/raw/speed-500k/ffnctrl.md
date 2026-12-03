# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500125, decode 64, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who War War and Peace War and Peace by Leo Tolstoy. Need answer who War and Peace was written by. Need be careful: War and War and Peace is Leo Tolstoy Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo
```

- question 23 tokens, answer 64; TTFT 1505 ms
- decode 3.79 s = 16.61 tok/s; p50 57 ms, p95 60 ms
- cache: hits 32114, misses 1294, evictions 670, cold 3106.75 MB (35.30 MB/tok)
- KV +0.22 MB, end pos 500082; allocated 13.12 GB

## q_natasha — Which character marries Natasha Rostova at the end of the novel?

```
The user is asking a factual question about the novel's ending: which character Natasha Natasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha Ro
```

- question 34 tokens, answer 64; TTFT 2131 ms
- decode 3.76 s = 16.74 tok/s; p50 56 ms, p95 60 ms
- cache: hits 36481, misses 1151, evictions 1151, cold 2774.73 MB (28.03 MB/tok)
- KV +0.25 MB, end pos 500093; allocated 13.12 GB

## q_summary — Summarize the central events of the novel.

```
The user asks: "Summarize the central 1812 Napoleonic war novel." The provided text is Leo Tolstoy's "War and 1812 Napoleonic war novel." Need summarize central events of the novel. Need be careful: The text is Leo Tolstoy's "War and
```

- question 26 tokens, answer 64; TTFT 1635 ms
- decode 3.89 s = 16.22 tok/s; p50 59 ms, p95 62 ms
- cache: hits 32966, misses 1594, evictions 1594, cold 3808.12 MB (41.85 MB/tok)
- KV +0.23 MB, end pos 500085; allocated 13.12 GB

