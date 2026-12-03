# serve-500k transcript — 4 GiB GPU expert bank

- model: `..\models\Inkling-2-Mini-UD-IQ2_XXS.gguf`
- checkpoint: `..\results\raw\prefill-chain` tag `srv30`, document 499995 tokens
- max_keys 500125, decode 64, sampler: greedy (temp 0)
- fast attention: not checked

## q_author — Who wrote War and Peace?

```
The user asks who War War and Peace War and Peace by Leo Tolstoy. Need answer who War and Peace was written by. Need be careful: War and War and Peace is Leo Tolstoy Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo Leo
```

- question 23 tokens, answer 64; TTFT 1482 ms
- decode 3.78 s = 16.68 tok/s; p50 56 ms, p95 59 ms
- cache: hits 32706, misses 702, evictions 107, cold 1753.27 MB (19.92 MB/tok)
- KV +0.22 MB, end pos 500082; allocated 13.12 GB

## q_natasha — Which character marries Natasha Rostova at the end of the novel?

```
The user is asking a factual question about the novel's ending: which character Natasha Natasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha RoNatasha Ro
```

- question 34 tokens, answer 64; TTFT 2078 ms
- decode 3.76 s = 16.77 tok/s; p50 56 ms, p95 58 ms
- cache: hits 37152, misses 480, evictions 451, cold 1232.05 MB (12.44 MB/tok)
- KV +0.25 MB, end pos 500093; allocated 13.12 GB

## q_summary — Summarize the central events of the novel.

```
The user asks: "Summarize the central 1812 Napoleonic war novel." The provided text is Leo Tolstoy's "War and 1812 Napoleonic war novel." Need summarize central events of the novel. Need be careful: The text is Leo Tolstoy's "War and
```

- question 26 tokens, answer 64; TTFT 1603 ms
- decode 3.78 s = 16.69 tok/s; p50 57 ms, p95 59 ms
- cache: hits 33994, misses 566, evictions 566, cold 1468.94 MB (16.14 MB/tok)
- KV +0.23 MB, end pos 500085; allocated 13.12 GB

