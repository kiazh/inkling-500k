# Unbound v3 at 8.4 GB for the 500K engine

Status: 2026-11-29. CPU/disk only. No GPU compute or allocation was run, and
no inference was run; the `llama-cli -n 1` smoke test was skipped because
`.gpu-owner-m5` exists. An initial dry-run on the stock build enumerated Vulkan
devices before the CPU-only sandbox existed; it allocated nothing. Every
subsequent quantizer run used `build/b12810-cpu-quant/`, which has no
`ggml-vulkan.dll`. Every file size below is measured on disk; every quality
statement is marked projected or unmeasured.

## 0. Result

| Item | Value |
|---|---|
| Source | `models/Inkling-2-Mini-Unbound-v3-Q8_0.gguf` |
| Source size | 27,820,099,264 bytes (27.820 GB) |
| Source tensors | 704 |
| Output | `models/Inkling-2-Mini-Unbound-v3-IQ2_XS-500K.gguf` |
| Output size | 8,345,097,152 bytes (8.3451 GB, 7.7720 GiB) |
| Output SHA-256 | `4a6d5a20f646ecb2adf06f10c17ab7c76c980903db0ae1d8f83dad75f3611029` |
| Derived loadable file | `models/Inkling-2-Mini-Unbound-v3-IQ2_XS-500K-BF16sink.gguf` |
| Derived size | 8,346,894,272 bytes (8.3469 GB, 7.7737 GiB) |
| Derived SHA-256 | `3fd0e93c06f8e4ed8405c19e272bf51644d5a9e26fa26b7627c7b80c60cff083` |
| Load audit | PASS, 1 test, 0 failed; 32 BF16 contracts pass, 40 scale fallbacks resolve |
| Output tensors | 704 |
| Limit | 8.4 GB |
| Fit | yes, 54,902,848 bytes (54.9 MB) under the limit |
| imatrix | official `ggml-org/Inkling-2-Mini-GGUF/imatrix.gguf`, 90,752,032 bytes |
| Quantizer | `llama-quantize` b12810 (`ca123ba76`), CPU, 4 threads, 1 GiB buffer |
| Inference | none |

The output type histogram is in section 5. It uses only types the engine's
`type_layout` accepts: F32, Q8_0, IQ4_XS, IQ2_XS, Q2_0.

## 1. Why the 11.16 GB IQ2_M is not the 500K checkpoint

`Inkling-2-Mini-Unbound-v3-IQ2_M.gguf` is 11,156,525,856 bytes (11.16 GB). The
500K configuration needs a 2.62 GB KV cache (4 shared global slots + 56 MB SWA
rings). The host has 15.86 GB of RAM and about 9.7 GB usable while Windows runs:

```
11.16 GB weights + 2.62 GB KV = 13.78 GB  >  9.70 GB usable
```

That is 4.08 GB over the usable budget before any activation, workspace, or
file cache. The gap cannot be closed by mmap alone when the whole expert store
is paged through the same RAM.

The 8.4 GB target is a **store** budget for the engine's streaming path, not an
all-resident budget. Even 8.4 GB + 2.62 GB = 11.02 GB is above 9.7 GB if every
weight were resident. The 500K engine does not keep every expert resident: the
integration plan budgets a 4 GiB hot-expert cache, 2.62 GB KV, about 1 GB dense
weights, and a stream buffer, about 7.6 GB of the 10 GB card. The requant exists
so the file plus the hot cache fit that design.

The IQ2_M also spends its bytes unevenly:

| IQ2_M tensor class | Type | Bytes |
|---|---|---:|
| attention q/k/v/output/gate (120) | Q8_0 | 0.662 GB |
| gate/up experts (24) | IQ2_S | 5.223 GB |
| down experts (24) | IQ4_NL | 4.586 GB |
| token_embd / output | IQ3_S / Q5_K | 0.517 GB |
| rest | F32/BF16 | 0.155 GB |

The down experts at IQ4_NL are 4.5 bpw because `ffn_down_exps` rows are 1152
wide. That one choice costs 4.59 GB, 41% of the file. It is the first thing a
500K requant has to change.

## 2. Source, imatrix, and the 704-tensor fact

The requant source is the public Q8_0 release:

```
https://huggingface.co/nokeepai/Inkling-2-Mini-Unbound-GGUF/resolve/main/Inkling-2-Mini-Unbound-v3-Q8_0.gguf
size   27,820,099,264 bytes
sha256 a497670d6d9ac3be262953c0679dc064bc92ba8af198e6f7073bc3d41f7efd2a
```

The official imatrix exists and is public, not private:

```
https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/resolve/main/imatrix.gguf
size   90,752,032 bytes
sha256 553662ef0d5e3d047e5753bf8275c26bbdd4306c60ddf6dc9f46c7f49f19452a
```

Its provenance, from the ggml-org model card: computed from the BF16 model on
bartowski's v6 calibration data, conversations rendered through the model's
chat template. The v3 IQ2_M carries the matching markers
`quantize.imatrix.file=imatrix.gguf`, `entries_count=392`, `chunks_count=1770`,
dataset `inkling2-loop-calibration-v6.txt`. The official file is therefore the
same calibration basis the IQ2_M author used, not a substitute.

It is an imatrix for **base** Inkling-2-Mini. Unbound v3 changes attention and
expert weights, so the importance weights are an approximation for those 192
tensors. Whether that approximation helps on v3 is unmeasured; using it is still
the closest match to the IQ2_M author's recipe.

### 744 vs 704

The integration plan's gate says "744 tensors". The v3 files do **not** have
744. Both the v3 IQ2_M and the Q8_0 source have **704** tensors: the 40
`ffn_gate_up_exps.scale` / `ffn_down_exps.scale` tensors present in the Unsloth
base IQ2_XXS are absent from the v3 BF16 conversion. They exist for layers
**0-19 only** (20 layers x 2; layers 20-23 already used MXFP8 in the original
checkpoint and never had these scales). They are 1D F32 tensors of 128 values
(512 bytes each, 20,480 bytes total); they are not needed by a Q2_0/IQ2_XS
expert layout.

Measured compatibility, base (744) vs v3 Q8_0 source (704):

```
base 744, source 704, common 704
only source 0, shape mismatches 0, only base 40
only base = blk.{0..19}.ffn_{down,gate_up}_exps.scale
```

Every v3 tensor exists in the base model with an identical name and shape.
Nothing else is missing. The correct verification target is therefore the
actual source, 704 tensors, not the stale 744 number. The output matches the
source exactly; no fake scale tensors are synthesized.

The engine already treats a missing scale as 1.0 in
`graph48.rs:1452-1453`, `layer-attn.rs:1414-1419`, and
`prefill-chain.rs:1066-1073` (static code evidence, not a run). The one
hard-required read was in the `layer-test` diagnostic binary, which is patched
in this commit (`rust-engine/src/bin/layer-test.rs:454`). The equal-results test
on the base model is queued in section 7.

## 3. The 1152-row expert trap

`ffn_gate_up_exps.weight` is `[2304, 2304, 128]`; `ffn_down_exps.weight` is
`[1152, 2304, 128]`. The first dimension is the row length that a block quant
must divide.

| Type | Block | 2304 % block | 1152 % block | bpw |
|---|---:|---:|---:|---:|
| IQ2_XS | 256 | 0 | 128 (fails) | 2.3125 |
| IQ2_XXS | 256 | 0 | 128 (fails) | 2.0625 |
| IQ2_S | 256 | 0 | 128 (fails) | 2.5625 |
| Q2_K / Q3_K / Q4_K / Q5_K / Q6_K | 256 | 0 | 128 (fails) | 2.6-6.6 |
| **Q2_0** | **64** | **0** | **0** | **2.25** |
| Q4_0 / Q8_0 | 32 | 0 | 0 | 4.5 / 8.5 |
| Q1_0 | 128 | 0 | 0 | 1.125 |

`llama-quantize` does not pad a row to make a 256-block fit. It falls back:
IQ2_XS -> IQ4_NL (4.5 bpw), which is exactly the 4.59 GB down-expert line in the
IQ2_M. The only sub-4-bit type in the engine that divides 1152 is Q2_0, at
2.25 bpw, block 64. The base IQ2_XXS already stores 17 layers of down experts
as Q2_0, so the kernel is not new. That is why the recipe uses Q2_0 for
`ffn_down_exps` and IQ2_XS for `ffn_gate_up_exps`, rather than IQ2_XS for both.

## 4. Recipe and exact command

| Tensor class | Count | Type | Why |
|---|---:|---|---|
| `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_gate` | 120 | Q8_0 | their recipe; attention is cheap relative to experts |
| `ffn_gate_up_exps` | 24 | IQ2_XS | 2304-wide rows, imatrix-calibrated |
| `ffn_down_exps` | 24 | Q2_0 | 1152-wide rows; the only fitting sub-4-bit engine type |
| `token_embd`, `output` | 2 | IQ4_XS | requested; 4.25 bpw |
| everything else | 534 | source type (F32/Q8_0) | norms, routers, loop controllers, convs, clips |

Every tensor gets an explicit anchored rule; the positional fallback type is
never used. The rules are generated from the source GGUF, so a name or shape
change fails the build instead of being silently quantized.

The 704 rules are in `results/unbound-v3/unbound-v3-tensor-types.txt`. The
command that was run (line-wrapped for the document; the script invokes it
exactly):

```powershell
build\b12810-cpu-quant\llama-quantize.exe `
  --allow-requantize `
  --imatrix models\imatrix-Inkling-2-Mini.gguf `
  --max-buffer-size 1024 `
  --tensor-type-file results\unbound-v3\unbound-v3-tensor-types.txt `
  --override-kv general.name=str:Inkling-2-Mini-Unbound-v3-IQ2_XS-500K `
  models\Inkling-2-Mini-Unbound-v3-Q8_0.gguf `
  models\Inkling-2-Mini-Unbound-v3-IQ2_XS-500K.gguf.part `
  IQ2_XS 4
```

`build\b12810-cpu-quant\` is a hardlink copy of the b12810 binaries with
`ggml-vulkan.dll` omitted. `llama-quantize` does not need a GPU; removing the
backend means it cannot even enumerate a Vulkan device while the M6 run owns
the card. The tool then loads only the RPC and CPU backends.

The dry-run that gated the run (same flags plus `--dry-run`, no output path)
reported 7,947.08 MiB of tensor payload (2.5571 bpw), which projects to
8,345,094,766 bytes with the planned 11,977,408-byte header. The final file is
8,345,097,152 bytes (header 11,977,664): 54.9 MB under 8.4 GB. The dry-run is
the number that gates the run; the final size is measured on disk.

`--allow-requantize` is required because the source is Q8_0, not BF16/F32. This
is double quantization: Q8_0's error is small (ggml-org measures KL 0.0030 vs
BF16 on wikitext-2), but the IQ2_XS error is now relative to a Q8_0
reconstruction, not the original BF16. The size is exact; the quality delta from
this extra step is unmeasured.

## 5. Result

| Type | Tensors | Bytes | GB |
|---|---:|---:|---:|
| IQ2_XS | 24 | 4,713,873,408 | 4.7139 |
| Q2_0 | 24 | 2,293,235,712 | 2.2932 |
| Q8_0 | 176 | 686,380,032 | 0.6864 |
| IQ4_XS | 2 | 492,106,752 | 0.4921 |
| F32 | 478 | 147,523,584 | 0.1475 |
| **payload** | **704** | **8,333,119,488** | **8.3331** |
| header | | 11,977,664 | 0.0120 |
| **file** | **704** | **8,345,097,152** | **8.3451** |

Effective bits per weight over 26,070,385,152 parameters: 2.5571 bpw of tensor
payload (2.5608 bpw including the header). For comparison, the IQ2_M is
3.4235 bpw and the Unsloth base IQ2_XXS is 2.6041 bpw, so this file is slightly
smaller than the base model that already runs in the engine, while moving
attention from a Q4_K/Q5_0/Q8_0 mix to Q8_0 everywhere and moving the down
experts from a Q2_0/NVFP4 mix to uniform Q2_0.

Measured bytes by class:

| Class | Tensors | Type | Bytes | GB |
|---|---:|---|---:|---:|
| attention q/k/v/output/gate | 120 | Q8_0 | 661,782,528 | 0.6618 |
| gate/up experts | 24 | IQ2_XS | 4,713,873,408 | 4.7139 |
| down experts | 24 | Q2_0 | 2,293,235,712 | 2.2932 |
| token_embd | 1 | IQ4_XS | 246,053,376 | 0.2461 |
| output | 1 | IQ4_XS | 246,053,376 | 0.2461 |
| preserved (norms/routers/loop/rel/conv) | 534 | F32 + Q8_0 | 172,121,088 | 0.1721 |
| **total** | **704** | | **8,333,119,488** | **8.3331** |

## 6. Verification

`scripts/unbound_v3_verify.py` compares the output to the source and the plan.
It passed all 14 checks:

```
PASS tensor count equals source - 704 vs 704
PASS tensor count is 704
PASS tensor names and order identical
PASS dims identical
PASS every output name exists in the base model - 0 outside
PASS every output shape equals the base shape
PASS output-only names: none
PASS omitted base tensors are only ffn_*_exps.scale - 40 omitted
PASS per-tensor types match plan
PASS all types in engine kernel list - F32, IQ2_XS, IQ4_XS, Q2_0, Q8_0
PASS metadata keys identical (allow-list ignored)
PASS metadata values identical (allow-list ignored)
PASS preserved tensors byte-identical - 654 tensors, 0 differ
PASS size <= 8.4 GB - 8,345,097,152 bytes = 8.3451 GB = 7.7720 GiB
```

Additional facts:

- The 40 base-only `.scale` tensors are absent from **both** source and output;
  the output did not invent them.
- Preserved tensors (everything not in the two expert classes, token_embd, or
  output; this includes the 120 attention Q8_0 -> Q8_0 copies) are copied at
  the source type: 654 tensors, 0 hash mismatches.
- Metadata difference is limited to `general.name` (intentional),
  `general.file_type` (7 -> 20), and the four `quantize.imatrix.*` keys the
  quantizer adds. `general.quantization_version` stayed at 2. All architecture
  and tokenizer values are identical, including the full 200,058-token and
  424,413-merge arrays.
- Every type used is in `rust-engine/src/gguf.rs::type_layout`: F32 (0),
  Q8_0 (8), IQ4_XS (23), IQ2_XS (17), Q2_0 (42). No new kernel is
  needed: `graph48.rs` already handles gate/up kind 17 and down kind 42,
  `layer-attn.rs` allows 17/42, and `prefill-chain.rs` maps 17 to the 74-byte
  block and 42 to the 20-byte packed block.

No `llama-cli` smoke test was run. `.gpu-owner-m5` is present and the GPU is
owned by the M6 500K prefill run. Free RAM was 7.62 GB before the quantize.
Private commit peaked at 1.48 GB; the mmap'd source pushed the working set to
10.0 GB of evictable file cache and system free RAM to 313 MiB, so the run
trimmed `EmptyWorkingSet` every 10 s (`scripts/trim-ws.ps1`), which restored
free RAM to about 10 GB. Page-file use moved from 2.61 GB to a 5.66 GB peak.
The quantize itself took 779,084 ms (13.0 min) on 4 threads with a 1 GiB row
buffer.

## 6.1 Derived BF16-sink file: the actual load blocker

The first load audit (`docs/gguf-load-audit.md`, commit `b7fc7d9`) found that the
blocker was **not** the 40 absent scales. All four scale read sites already
default to `vec![1.0; n_expert]`, and base layers 20-23 already exercise that
default. Do not add fake scales.

The real stop was:

```
blk.0.attn_sink_proj.weight: expected BF16, got 8
```

The decode loader hard-requires GGML type 30 (BF16) for 32 small tensors; the
Unbound source stores them as Q8_0:

| Class | Count | Shape | Q8_0 each | BF16 each | BF16 total |
|---|---:|---|---:|---:|---:|
| `blk.{0..23}.attn_sink_proj.weight` | 24 | [2304, 24] | 58,752 | 110,592 | 2,654,208 |
| `blk.{5,11,17,23}.attn_{k,v}_conv_proj.weight` | 8 | [2304, 32] | 78,336 | 147,456 | 1,179,648 |
| **total** | **32** | | **2,036,736** | | **3,833,856** |

`scripts/gguf_bf16_surgery.py` rewrites exactly those 32 tensors. The source is
not re-quantized and no other tensor is touched:

- 32 type words change from Q8_0 to BF16 in the tensor-info table.
- 687 offset words move; every payload after a target shifts by the cumulative
  growth. All shifts are multiples of 32, so alignment is preserved.
- The 32 targets are dequantized row-by-row with the same fp32-to-BF16 rounding
  as `ggml_compute_fp32_to_bf16` (round-to-nearest-even, NaN quieting).
- The other 672 tensors are copied byte-for-byte, including their alignment
  padding. The header changes only inside the 32 type words and 687 offset
  words: **1,803 bytes total, all metadata bytes unchanged** (including
  `general.name`, which still says `...-IQ2_XS-500K`; only the file name says
  `BF16sink`).

Result: **8,346,894,272 bytes = 8.3469 GB = 7.7737 GiB**, 53.1 MB under 8.4 GB.
Growth is 1,797,120 bytes (1.71 MiB). SHA-256
`3fd0e93c06f8e4ed8405c19e272bf51644d5a9e26fa26b7627c7b80c60cff083`.

Verification (independent re-read of both files, `bf16sink-manifest.json`):

| Check | Result |
|---|---|
| 704 names, shapes, offset order identical | PASS |
| 32 targets BF16, 672 other types unchanged | PASS |
| 672 non-target payloads byte-identical by SHA-256 | PASS |
| 32 target payloads changed (Q8_0 -> BF16) | PASS |
| metadata keys and full values identical (63 keys, full tokenizer arrays) | PASS |
| offsets 32-byte aligned, non-overlapping, payload ends exactly at EOF | PASS |
| size 8.3469 GB <= 8.4 GB | PASS, 53.1 MB headroom |

CPU load test (`rust-engine/tests/gguf_load_audit.rs`, `INKLING_GGUF` pointed at
the derived file):

```
[count] PASS: 704 tensors, 704 unique names
[layout] PASS: offsets aligned, sorted, non-overlapping, payload ends exactly at EOF
[type contract] PASS: every hard tensor has a type the loader accepts
[scale inventory] PASS: Unbound has 0; base has 40 (layers 0-19); base layers 20-23
  already take the 1.0 default
[lookup] PASS: 692 hard requests resolve; 60 optional names absent (48 scales + 12 loop probes)
test result: ok. 1 passed; 0 failed; finished in 0.04s
Unbound loadability: type contract PASS
```

No GPU, no inference, no `prefill-chain.rs` edit. The derived file is a
disk-side fix; `prefill-chain.rs` is unchanged.

## 7. Measured, projected, unmeasured

**Measured (on disk / in the quantizer log):**

- source and output byte sizes and SHA-256 where listed;
- 704 tensor names, dimensions, and offset order equal to the source;
- per-tensor types equal to the generated plan;
- preserved tensor payloads byte-identical (SHA-256);
- metadata equality outside the allow-list;
- the output fits 8.4 GB;
- derived BF16-sink file: 32 type words, 687 offsets, 672 payloads
  byte-identical, 32 targets Q8_0 -> BF16, full metadata identical, layout/EOF
  clean, CPU type-contract audit PASS.

**Projected (not measured):**

- quality. The expected penalty is the IQ2_XS/Q2_0 penalty plus a small
  double-quantization term. No PPL, KL, GSM8K, HumanEval, refusal, or
  thinking-token measurement was made. The IQ2_M card reports GSM8K 94.0 and
  HumanEval 100.0 at 3.4235 bpw; this file is at 2.5571 bpw, so those numbers
  do not transfer.
- engine load and speed. The derived file passes the CPU header/type audit
  (`gguf_load_audit`), but no tensor payload read, GPU load, or inference has
  been run with the Rust engine.
- 500K decode with this checkpoint. The 2.62 GB KV and the 4 GiB expert cache
  are unchanged by the requant; the expert bytes per token fall with the
  smaller types, but no timing was run.

**Unmeasured and blocked on the GPU:**

- PPL/KL against BF16 on the same calibration and wikitext sets;
- a coherence/thinking-token comparison against base and against IQ2_M;
- a `llama-cli -n 1` load smoke (skipped by the `.gpu-owner-m5` rule);
- any VRAM/RAM residency measurement for 8.34 GB store + 2.62 GB KV + cache.

### Queued optional-scale gate (GPU, not run)

The engine change is a default, not a new kernel: when the scale tensor exists
(base), read it; when it is absent (v3), use 1.0. Base layers 0-19 have all 40
tensors; base layers 20-23 already take the 1.0 default, so that branch is
already exercised on the base model. The derived BF16-sink file makes all 24
layers take it. The gate:

1. With the GPU free, run `layer-test` (or the decode harness) on the **base**
   744-tensor model, before and after this commit. The two runs must produce
   byte-identical hidden state/logits for the same input. This proves the
   patch did not change the existing path.
2. Run the same harness on `Inkling-2-Mini-Unbound-v3-IQ2_XS-500K.gguf`. It
   must load without a missing-tensor error and produce finite, coherent
   output. Compare the scale-default path against an explicit `[1.0; 128]`
   scale injected at load, if the harness supports it; they must be identical.
3. Record the base before/after hashes and the v3 load result in
   `docs/autonomous-log.md`.

This gate is not run here: `.gpu-owner-m5` is present and the M6 500K prefill
run owns the card.

## 8. Reproduce

```powershell
# 1. fetch source + official imatrix (resumable; waits for a competing curl)
powershell -NoProfile -File scripts\unbound-v3-fetch.ps1

# 2. inventory, rules, dry-run, quantize, verify
powershell -NoProfile -File scripts\unbound-v3-requant.ps1

# dry-run only
powershell -NoProfile -File scripts\unbound-v3-requant.ps1 -DryRunOnly

# derived loadable file: 32 Q8_0 -> BF16, nothing else changes
python scripts\gguf_bf16_surgery.py `
  --src models\Inkling-2-Mini-Unbound-v3-IQ2_XS-500K.gguf `
  --dst models\Inkling-2-Mini-Unbound-v3-IQ2_XS-500K-BF16sink.gguf `
  --manifest results\unbound-v3\bf16sink-manifest.json `
  --tsv results\unbound-v3\bf16sink-manifest.tsv
```

Artifacts:

- `results/unbound-v3/unbound-v3-source-inventory.json` (full Q8_0 tensor table)
- `results/unbound-v3/output-inventory.json`
- `results/unbound-v3/bf16sink-inventory.json`
- `results/unbound-v3/imatrix-inventory.json` (392 entries x 4 stat tensors)
- `results/unbound-v3/unbound-v3-quant-plan.json`
- `results/unbound-v3/unbound-v3-tensor-types.txt`
- `results/unbound-v3/unbound-v3-verify.json`, `verify.log`
- `results/unbound-v3/source-compat.json` (base 744 vs v3 704)
- `results/unbound-v3/bf16sink-manifest.json`, `bf16sink-manifest.tsv`
- `results/unbound-v3/bf16sink-surgery.log`, `bf16sink-load-test.log`
- `results/unbound-v3/quantize-mem.csv`, `dryrun.log`
- `logs/unbound-requant-*.log`, `logs/unbound-fetch.log`
