# Qwen4-35B-A3B at 250K: the q1_0 expert configuration

Status: **decode at the 40–50 tok/s target, at a 262,144-token window.**
Measured 2026-12-07. This supersedes every earlier decode number for this model.

## What was measured

| test | result | artifact |
|---|---:|---|
| decode, shallow depth, q8_0 KV | **50.77 ± 0.41 tok/s** | `results/raw/qwen/q1gpu-tg.txt` |
| decode at depth 32,768, q4_0 KV | **50.73 tok/s** | `results/raw/qwen/long-pp32k.txt` |
| prefill 32,768 tokens | **116.74 tok/s** | `results/raw/qwen/long-pp32k.txt` |
| decode, ctx 262,144 configured, q4_0 KV | **50.41 / 49.16 tok/s** | `results/raw/qwen/spec-q1-250k.log` |
| load time at ctx 262,144 | 8 s | same |

For comparison, the same model with its original IQ2_xxs/xs/s experts:

| config | decode |
|---|---:|
| experts on CPU, attention/SSM on GPU | 13.0–13.7 tok/s |
| everything on CPU | 3.23 tok/s |
| **experts on GPU as q1_0** | **50.4–50.8 tok/s** |

## What changed

Only the 123 routed-expert tensors. Requantized `iq2_xxs / iq2_xs / iq2_s / iq3_xxs / q4_K`
→ `q1_0`, 9.09 GiB → **4.32 GiB**. Everything else is byte-identical: the 11.00 GiB
`per_layer_token_embd` table, attention, the 31 SSM layers, shared experts, norms.

Verified from the output header: 912 tensors, expert total 4.32 GiB across 123 tensors,
all other type buckets unchanged (`results/raw/qwen/requant.log`).

Why this is the winning move: at 262,144 with q4_0 KV the GPU holds

```
experts (q1_0)        4.32 GiB
other weights         ~1.7 GiB
KV + indexer cache    ~1.9 GiB   (q4_0; q8_0 costs 3.3)
                     ---------
                     ~7.9 GiB  of 10 GB
```

so the expert term — ~65 ms of the 73 ms/token that dominated the old configuration —
moves from 6 CPU cores to a 320 GB/s device. Decode goes 13.7 → 50.8 tok/s (3.7×).

Equally important: **it stopped the wedging.** The old configuration wedged the Vulkan
device twice while prefilling a long prompt (see `docs/gpu-tdr-and-prefill.md`). The new
one completed a 32,768-token prefill in 9.6 min and a 262,144-token context load in 8 s
with no fault. Unproven whether that is the smaller expert working set, the smaller
`-ub 256`, or both.

## Exact invocation

```
llama-server \
  -m models/qwen4/Qwen4-35B-A3B-q1-0exp.gguf \
  -ngl 99 \
  -ot per_layer_token_embd=CPU \
  -fa on -ctk q4_0 -ctv q4_0 \
  -c 262144 -ub 256 -b 1024 -t 6 -np 1
```

`-ot per_layer_token_embd=CPU` is required: that tensor is 11.00 GiB and is read by
`GET_ROWS` at 72 bytes/token, so it must stay a file-backed mapping instead of consuming
VRAM. `--fit off` when you want `-c` honoured exactly rather than silently reduced.

## How it was built

```
python tools/gen-tensor-types.py q1_0 tools/qwen4-exp-q1-0.types
llama-quantize --allow-requantize --max-buffer-size 512 \
  --tensor-type-file tools/qwen4-exp-q1-0.types \
  in.gguf out.gguf Q1_0 6
```

`gen-tensor-types.py` emits one rule per tensor: 789 pinned to the type they already have
(so `llama-quant.cpp:3630` copies them verbatim), 123 pointed at the new type.
Dry run predicts 22,302 → 17,418 MiB; actual output 17.02 GB.

**`--max-buffer-size 512` is not optional on this box.** The default slab is 8 GiB; the
11 GiB table then thrashes against 3.4 GB of free RAM and the job sits at 0 MB/s of output
indefinitely (observed for 20 min, 8.41 GB working set, no disk I/O). With 512 MiB slabs
the same job finished in **1.6 minutes**.

## Open — do not treat as settled

1. **Decode at depth 262,144** — running now (`-d 262144`), needed because the QSA indexer
   scores the whole key set per token and that grows with context.
2. **Quality of q1_0 on the experts is unmeasured.** 1 bit is aggressive. Coherence spot
   checks pass (the model reproduces a passage verbatim and explains a Kalman filter
   sensibly), but that is not a score. The 10-question set in
   `fixtures/qa-gt16k.json` scored through `scripts/qa-groundtruth.py` is the gate.
3. 500K needs ~6.6 GiB of KV; with 6 GiB of weights that does not fit in 10 GB. 250K is
   the supported window on this card.
