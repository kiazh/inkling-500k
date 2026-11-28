# Early exit: loop.count=2 measured and rejected

Date: 2026-11-27 late / 2026-11-28. Track H.

Verdict: **rejected on quality**. Removing one core pass raises 4K perplexity
from 8.38 to 14.49 (+72.8%) and degenerates generation into repetition at both
4K and 32K. A count=4 control is equally bad (14.10, +68.1%), so the 3-pass
loop is a trained discrete computation, not a convergence curve that can be
truncated. The speed lever is real (+34% decode) but unusable.

## Binary, model, override

- Model: `models/Inkling-2-Mini-UD-IQ2_XXS.gguf`, 8,486,237,632 B.
- Server: `build/llama-b12810/build-vulkan/bin/llama-server.exe`, b12810
  `ca123ba76` plus the local attention-dump patch; Release, `-O3 -DNDEBUG`.
- Perplexity: `build/b12810-vulkan/llama-perplexity.exe`, same b12810 commit.
- Override: `--override-kv inkling2_loop.loop.count=int:2`.
  The loader accepts it without touching the GGUF:
  `validate_override: Using metadata override (int) 'inkling2_loop.loop.count' = 2`.
- All runs: `-ngl 99 --n-cpu-moe 0 -fa on -ctk q4_0 -ctv q4_0`, i.e. the whole
  model on the RX 6700. Threads 8/8.

The loader expands `n_layer = 24 + (count-1)*12`:

| count | visits | n_layer | core passes |
|---:|---:|---:|---:|
| 3 | 48 | 48 | 3 |
| 2 | 36 | 36 | 2 |

No tensor shape depends on `loop.count`, so no GGUF copy or tensor patch was
needed. `loop.varying=false` allows only fixed counts and the loader rejects
count < 2. The perplexity tool was re-checked with `-lv 4`: count=2 prints
n_layer=36 and count=4 prints n_layer=60 (`slotcheck-c2`, `slotcheck-c4`).

## Memory: slots drop as predicted

| Context | count | KV global | KV SWA | KV total | RS buffer | compute | ready |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,608 | 3 | 40.50 MiB | 56.25 MiB | **96.75 MiB** | 3.66 MiB | 91.52 MiB | 14.54 s |
| 4,608 | 2 | 30.38 MiB | 42.19 MiB | **72.57 MiB** | 2.74 MiB | 84.05 MiB | 12.37 s |
| 36,864 | 3 | 324.00 MiB | 56.25 MiB | **380.25 MiB** | 3.66 MiB | 138.77 MiB | 14.41 s |
| 36,864 | 2 | 243.00 MiB | 42.19 MiB | **285.19 MiB** | 2.74 MiB | 131.30 MiB | 12.37 s |

KV is exactly 6/8 of the global layers and 28/40 of the SWA visits, i.e. -25%.
Model buffer is unchanged at 7,847.03 MiB; the 2 s ready-time difference is the
smaller KV/compute allocation and graph reserve.

## Speed: +34% decode, still not 50

Greedy 128 tokens; temp 1.0 is a second 128-token sample; both on the same
server and binary per context.

| Context | count | prompt tok/s | decode tok/s | temp 1.0 tok/s |
|---:|---:|---:|---:|---:|
| 4,608 (3,843 tok) | 3 | 146.94 | 33.41 | 32.59 |
| 4,608 (3,843 tok) | 2 | 199.23 | **44.82** | 43.27 |
| 36,864 (32,554 tok) | 3 | 67.63 | 30.41 | 29.49 |
| 36,864 (32,554 tok) | 2 | 90.63 | **40.76** | 39.24 |

Decode gain is +34.1% at 4K and +34.0% at 32K; prefill gain +35.6% / +34.0%.
The 32K pair is the cleanest: both runs were after all shader/JIT warm-up and
before the Track E server appeared. 4K absolute count=3 is 33.4 here vs 38.4
in the Track G all-GPU control; the count ratio is identical at both contexts,
so the relative result is not a warm-up artifact. Raw: `4k-c3`, `4k-c2`,
`32k-c3`, `32k-c2`.

Excluded: `4k-c3-stock` measured 13.74 tok/s on the stock release binary; that
is inconsistent with Track G's 38.39 on the same binary, and a Track E server
appeared during the session. Do not use it.

## Quality: the gate fails by ~5x

`llama-perplexity`, fixed War and Peace text (`fixtures/prompt-32k.txt`),
non-overlapping chunks, q4 KV, all-GPU.

| Eval | Context | count | PPL | delta vs count=3 |
|---|---:|---:|---:|---:|
| 2 chunks (2,048 tok) | 1,024 | 3 | 3.3329 +/- 0.2152 | - |
| 2 chunks (2,048 tok) | 1,024 | 2 | 7.4916 +/- 0.5523 | **+124.8%** |
| 1 chunk (4,096 tok) | 4,096 | 3 | 9.3410 +/- 0.4936 | - |
| 1 chunk (4,096 tok) | 4,096 | 2 | 15.1753 +/- 0.8697 | **+62.5%** |
| 4 chunks (16,384 tok) | 4,096 | 3 | 8.3848 +/- 0.2187 | - |
| 4 chunks (16,384 tok) | 4,096 | 2 | 14.4907 +/- 0.4083 | **+72.8%** |
| 4 chunks (16,384 tok) | 4,096 | 4 | 14.0961 +/- 0.3737 | **+68.1%** |

The +/- is the tool's standard error; the deltas are ~7-15 sigma. The 10-15%
gate is missed by a factor of five. Shorter context does not help: at 1K the
deficit is larger (+125%), so this is not a long-context effect. The count=4
control is the key evidence: both 2 and 4 passes land near PPL 14, while the
trained count=3 lands at 8.4. The loop is an exact 3-step computation.

## Qualitative degeneration

count=3, 32K, greedy (coherent): "The user wants a detailed, accurate summary
of the provided Project Gutenberg EBook excerpt of War and Peace by Leo
Tolstoy. I need to include main characters, setting, and central events..."

count=2, 4K, greedy: "The user wants a detailed summary of the provided text.
I need to summarize the main characters, setting, and the conversation between
Anna Empress Empress Pavlovna Empress Pavlovna Empress Empress Empress Empress
Empress Napoleon Napoleon Napoleon Napoleon Napoleon Empress Empress..."

count=2, 4K, temp 1.0: "The user wants a detailed summary of the 181 chapters'
\"181 Chapter\"; I should the excerpts. This is fictional dialogue ... The
Eighth Text ... edge 4286 words"

count=2, 32K, greedy: loops "The user wants a detailed summary of the novel
excerpt. I need to summarize the plot, characters, setting, and events."
count=2, 32K, temp 1.0: invents "Chapter XVI", "Adam naively duly respond".

Full outputs: `4k-c2/output.txt`, `4k-c2/output2.txt`, `32k-c2/output.txt`,
`32k-c2/output2.txt`; count=3 counterparts in `4k-c3`, `32k-c3`.

## Byte model at 500K (estimate, not a run)

From `results/raw/loop-bytes.txt`: count=3 weights 2,810.70 MB + KV 4,655.19 MB
= 7,465.89 MB/token. Removing one core pass removes 690.31 MB of weights and
1,166.16 MB of KV (global 8->6 visits = 1,152 MB; SWA 40->28 visits = 14.16 MB):

    count=2: 2,120.39 MB weights + 3,489.03 MB KV = 5,609.42 MB/token
    at 255 GB/s: 22.00 ms = 45.5 tok/s ceiling
    scaled from the 33.8 ms measured kernel floor: 25.4 ms = ~39.4 tok/s

So even if quality had held, the measured floor projection is ~39-40 tok/s,
not 50; 50 would still need the sparse KV/engine work. No 500K run was made
because the quality gate failed at 4K.

## Reproduction

    pwsh -File scripts/early-exit-run.ps1 -Tag 4k-c2 -Fixture prompt-4k.txt \
      -Ctx 4608 -LoopCount 2 -Temperature 0 -Temperature2 1.0 -NPredict 128

    llama-perplexity.exe -m models/Inkling-2-Mini-UD-IQ2_XXS.gguf \
      -f fixtures/prompt-32k.txt -c 4096 -b 2048 -ub 256 -ngl 99 \
      --n-cpu-moe 0 -fa on -ctk q4_0 -ctv q4_0 --chunks 4 \
      --override-kv inkling2_loop.loop.count=int:2

## Raw files

- `override-check/`: 4K count=2 smoke run; log shows n_layer=36 and the
  override line.
- `4k-c3/`, `4k-c2/`, `32k-c3/`, `32k-c2/`: argv, stderr, load, done, sse,
  output.txt, output2.txt.
- `ppl-1k-c3/`, `ppl-1k-c2/`, `ppl-4k-c3/`, `ppl-4k-c2/`, `ppl-16k-c3/`,
  `ppl-16k-c2/`, `ppl-16k-c4/`: perplexity stderr with final estimates.
- `slotcheck-c2/`, `slotcheck-c4/`: `-lv 4` perplexity runs that log n_layer=36
  and n_layer=60, proving the count=4 control actually built 60 visits.
- `4k-c3-stock/`: excluded contended stock-binary run.
