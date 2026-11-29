# results/ref-logits

Ground-truth logits from llama.cpp b12810 (CPU) for the first 512 tokens of
`fixtures/prompt-500k.ids`. See `docs/ref-logits.md` for the full writeup and the exact
commands. Regenerate with `pwsh -File scripts/ref-logits-dump.ps1`.

Primary reference (stock default flash-attn):

- `llama-b12810-cpu-fa.logits.f32` - 200058 float32 LE, position 511
- `llama-b12810-cpu-fa.first4096.f32` - first 4096 logits, same order
- `llama-b12810-cpu-fa.top32.tsv` - rank, id, logit, text
- `llama-b12810-cpu-fa.argmax.tsv` - 512-row top-1/top-2 series
- `llama-b12810-cpu-fa.meta.json` - build and context facts

Secondary (`flash-attn off`): the same five files with `-nofa`.

Support:

- `prompt-512.ids` - 512 int32 LE ids, sha256 `262ecd64...bc10d8`
- `prompt-512.txt` - detokenized prefix
- `fa-vs-nofa.txt` - measured spread between the two llama.cpp CPU attention paths

Do not compare more than the first 200058 engine logits: llama.cpp never emits the 966
padding rows that the engine carries up to 201024.
