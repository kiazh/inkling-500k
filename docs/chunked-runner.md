# Chunked 500K prefill runner and checkpoint/resume scheduler

Status: built 2026-11-28. The scheduler and the single-chunk engine mode are
implemented and dry-run verified. **No GPU run was launched in this track** because
`graph48.exe` (Track M4) owns the GPU; the runner correctly refuses to start while
another llama/prefill process is active. This is a prefill prototype, not an
end-to-end 500K run. **No 40/50 tok/s claim.**

Inputs read: `docs/prefill-chunk.md`, `docs/prefill-chain.md`,
`rust-engine/src/bin/prefill-chunk.rs`, `scripts/run-cold.ps1`.

## 1. What was added

| File | Change |
|---|---|
| `scripts/chunked-prefill.ps1` | 500K → 16K chunk planner, per-chunk engine scheduler, checkpoint scanner, retry/resume policy, metrics, `-DryRun`, 32K/64K tests |
| `rust-engine/src/bin/prefill-chunk.rs` | single-chunk mode (`--pos`, `--n-tokens`, `--tokens`, `--load`, `--save`, `--slots`, `--json`), append-only delta checkpoints, adaptive attention submit size |
| `docs/chunked-runner.md` | this document |

The original `prefill-chunk.exe <gguf> [--small]` two-chunk demo is unchanged when no
chunk flags are passed. The new mode is selected by any of `--pos`, `--n-tokens`,
`--tokens`, `--load`, `--save`, `--json`.

## 2. Usage

```powershell
cd C:\Users\kiash\inkling-500k

# plan only, no GPU work, no tokenization, no files written
.\scripts\chunked-prefill.ps1 -DryRun

# 32K smoke test (2 chunks)
.\scripts\chunked-prefill.ps1 -Test32K

# 64K checkpoint I/O test (4 chunks, 24 slots = 504.57 MB per chunk)
.\scripts\chunked-prefill.ps1 -Test64K -Slots 24

# full 500K run (31 chunks: 30 x 16384 + 8480)
.\scripts\chunked-prefill.ps1 -TotalTokens 500000 -Slots 4

# resume is automatic: rerun the same command after a device loss
.\scripts\chunked-prefill.ps1 -TotalTokens 500000 -Slots 4

# throw away the checkpoint chain and restart from token 0
.\scripts\chunked-prefill.ps1 -Restart
```

Common parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `-TotalTokens` | `500000` | prompt tokens to prefill |
| `-ChunkTokens` | `16384` | chunk size, 1..16384 |
| `-Slots` | `4` | checkpoint replicas per chunk (1..24) |
| `-PromptFile` | `fixtures\prompt-500k.txt` | real prompt source |
| `-TokenIdsFile` | empty | pre-tokenized little-endian u32 ids |
| `-CheckpointDir` | `results\raw\<tag>\checkpoints` | delta chain + manifest |
| `-Engine` | `rust-engine\target\release\prefill-chunk.exe` | chunk engine |
| `-MaxRetries` | `2` | retries per chunk after the first attempt |
| `-ChunkTimeoutMinutes` | `30` | kill a hung chunk and retry it |
| `-DryRun` | off | print the plan only |
| `-Test32K` / `-Test64K` | off | set 32768/65536 tokens and the matching prompt |
| `-NoTokenize` | off | use the engine's synthetic ids 1000+pos |
| `-AllowShortPrompt` | off | accept fewer tokens than `-TotalTokens` |
| `-AllowBusyGpu` | off | bypass the GPU-owner guard (only when known idle) |

Tokenization is CPU-only (`llama-tokenize --ids --no-bos --no-op-offload`) and is done
once into `results\raw\<tag>\tokens.u32`. `-DryRun` does not tokenize. For exact parity
with `scripts/run-cold.ps1` / the server chat template, pass the server's token ids as a
binary little-endian u32 file via `-TokenIdsFile`; the server path itself is not used
for the resumable run (see §10).

## 3. Chunk plan and checkpoint dimensions

For a 16,384-token chunk the engine writes one delta per slot:

```text
payload = K new keys + V new keys + K conv history + V conv history + post conv history
        = 2 * 8 heads * 16384 keys * 80 B
          + 2 * 3 * 1024 * 4 B + 3 * 2304 * 4 B
        = 20,971,520 + 24,576 + 27,648
        = 21,023,744 B
slot    = 64 B header + payload = 21,023,808 B = 21.02 MB
```

| Slots | Per 16K chunk | 500K run (31 chunks) |
|---:|---:|---:|
| 4 | 84.10 MB | 2.57 GB |
| 24 | 504.57 MB | 15.40 GB |

The last chunk is 8,480 tokens, so its delta is 10.91 MB/slot (43.63 MB/4 slots,
261.76 MB/24 slots). Numbers are also printed by `-DryRun`.

These are I/O dimensions, not a claim that 24 real layer slots fit in 10 GB at 500K.
Slot 0 is canonical; slots 1..N-1 are byte-identical replicas, exactly as in the
`prefill-chunk` prototype. A real 4-global-layer run would put `blk.5/11/17/23` in
the four slots; the current single-layer engine writes replicas to measure the I/O.

## 4. Delta checkpoint format

64-byte header, little-endian:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | magic `INKPD01\0` |
| 8 | 4 | `q0` first token position in this delta |
| 12 | 4 | `n_tokens` keys in this delta |
| 16 | 4 | `max_keys` cache capacity |
| 20 | 4 | `n_kv` heads (8) |
| 24 | 8 | payload length |
| 32 | 8 | FNV-1a hash of payload |
| 40 | 24 | reserved, zero |

Payload order: K `[kv][n][80]`, V `[kv][n][80]`, K history `3*1024*4`, V history
`3*1024*4`, post history `3*2304*4`. The format is append-only: chunk `k` writes keys
`k*16384 .. (k+1)*16384`, never rewrites earlier keys. Conv history in each delta is
the three most recent raw K/V/O rows at the end of that chunk, so the next chunk starts
from the correct taps.

File naming: `chunk-<q0:08>-slot<slot>.bin`; slot 0 is read on resume. Writes go to a
`.tmp` file and are renamed; slot 0 is `fsync`ed, so a crash cannot leave a partial
canonical delta.

## 5. Resume after a device loss

The scheduler scans the checkpoint directory at startup:

1. For chunk `i`, require `chunk-<pos>-slot0.bin` with matching magic, `q0`, `n_tokens`,
   and `64 + payload_len == file size`, plus all configured slot replicas.
2. Stop at the first missing/invalid chunk. All later files are stale tail; they are
   moved to `<checkpoints>\stale\<timestamp>\` before the run so they cannot confuse
   the loader.
3. Pass `--load <checkpoints>` to the engine for chunk `i > 0`. The loader reads every
   slot-0 delta with `q0 < pos`, requires contiguous coverage `0..pos`, verifies each
   payload hash, and rebuilds the `[kv][max_keys][80]` K/V caches plus end-of-chunk
   conv history. Deltas at `q0 >= pos` are ignored (this matters when retrying a chunk
   that already wrote a stale slot 0).
4. If a chunk fails after `MaxRetries + 1` attempts, the run stops and records the
   failure point. Rerunning the same command resumes at that chunk, not at token 0.

A crash between writing slot 0 and updating `manifest.json` is also safe: the scanner
trusts a valid slot-0 delta and synthesizes a `complete` record marked
`recovered: true` with zero timing.

Retries are per chunk. Failure classes recorded in the manifest and CSV:
`device_lost` (`VK_ERROR_DEVICE_LOST` / TDR), `timeout`, `out_of_memory`,
`checkpoint_error`, `checkpoint_verify`, `checkpoint_slots`, `exit_<code>`.

## 6. Metrics

`results\raw\<tag>\metrics.json` and `metrics.csv` record, per chunk:

- `pos`, `n_tokens`, `status`, `attempts`
- `wall_s` (process wall), `tokens_per_s` (engine layer rate), `gpu_ms`
- `process_tokens_per_s` (tokens / process wall, CSV only)
- `checkpoint_slot_bytes`, `checkpoint_total_bytes`
- `failure_class`, `failure`, `engine_json`

The summary records completed chunks, tokens done, aggregate tokens/s, total
checkpoint bytes, retries, `resume_from_chunk`, `resume_from_token`, and
`failure_point`. Engine stdout/stderr and JSON are under
`results\raw\<tag>\engine\chunk-<pos>-attempt<N>.*`.

`manifest.json` is written atomically after every attempt. It also stores the config
(`total_tokens`, `chunk_tokens`, `slots`). A config change or `-Restart` quarantines
the old delta chain instead of silently mixing incompatible checkpoints.

## 7. TDR / submit sizing at 500K

The old `prefill-chunk` split attention into 64-query-block submits, which is ~0.9 s at
32K keys but ~14 s at 500K keys and trips the Windows TDR. The new
`attn_blocks_per_submit(n_keys)` targets ~1.6 TFLOP per submit:

| Prefix | Blocks/submit | Queries/submit |
|---:|---:|---:|
| 16K | 64 | 4096 |
| 32K | 64 | 4096 |
| 64K | 31 | 1984 |
| 128K | 15 | 960 |
| 256K | 7 | 448 |
| 500K | 4 | 256 |

This matches the measured production shape in `docs/prefill-chunk.md` (M=256 per
dispatch at 500K, ~0.9 s) and keeps every submission below the TDR limit.

## 8. GPU ownership guard

Before a real run the script enumerates `Win32_Process` for
`llama*`, `prefill*`, `vk-bench`, `layer-seq`, `layer-test`, `graph48`,
`attn-q2`, `attn-shared`. If any is present it exits 3 with the PID, name, and command
line. `-DryRun` still prints the plan and exits 0, with `gpu_busy=True` and
`would_abort=True`.

During this build `graph48.exe --profile` (Track M4) and later `prefill-chain.exe
--layers 24 --small` were the owners, so no GPU job was launched. The 32K/64K runs are
ready for the next idle window:

```powershell
.\scripts\chunked-prefill.ps1 -Test32K -Slots 4
.\scripts\chunked-prefill.ps1 -Test64K -Slots 24
```

Expected checkpoint writes are 168.19 MB (2 chunks, 4 slots) and 2.02 GB (4 chunks,
24 slots). These are I/O projections; the actual per-chunk tokens/s will be whatever
the engine writes into `metrics.json`.

## 9. Dry-run evidence

```text
chunks              = 31 (30 x 16384 + last 8480)
checkpoint/chunk    = 21.02 MB per slot, 84.10 MB for 4 slots
checkpoint total    = 2566.48 MB (2.57 GB) for 31 chunks
resume_from         = chunk 0, token 0
gpu_owner_check     = busy (graph48.exe, prefill-chain.exe)
dry_run=ok  gpu_busy=True  would_abort=True
no GPU work launched, no checkpoint or manifest written
```

Scheduler resume check: with two synthetic complete slot sets covering 0..32768 (no GPU,
no payload), `-Test32K -DryRun` reported both chunks `done` and
`resume_from = chunk 2, token 32768`, proving the scan/stop/quarantine path. This is a
format/scan check only, not a KV correctness run.

CPU-only scheduler integration: a mock `.cmd` engine wrote valid sparse delta headers
and JSON for a 2-chunk 32K run. A forced `ErrorDeviceLost` on chunk 1 produced
`status=failed`, `chunks=1/2`, `resume_from=chunk 1 token 16384`. Rerunning the same
command without the injected fault started at `resume=1`, ran only chunk 1, and
finished with `status=complete`, `retries=1`. The mock is not in the repo; it exercises
the manifest, verify, retry, and resume code, not the Vulkan kernels.

## 10. Limits and next edges

- The engine still runs **one real global layer (`blk.5`), attention sublayer only**.
  FFN/MoE, depth mix, loop control, output head, and sampling are not in this runner.
- Slot 1..N-1 are I/O replicas. A real multi-slot run needs the 4-global-layer chain
  (`blk.5/11/17/23`) and 48-visit slots.
- `prefill-chain --layers 24` allocates `max_keys` for every layer, so a 500K 24-slot
  run would need ~15.4 GB of KV plus activations, above the 10 GB card. The 24-slot
  path is a 16K/32K/64K checkpoint-I/O test until per-layer windowed allocation and
  expert streaming exist.
- At 500K the chunk loader materializes a 640 MB host K+V image (`max_keys=500000`)
  plus a 320 MB upload staging copy per chunk. Allow RAM/pagefile headroom. A 24-slot
  500K chain needs 15.4 GB of free disk; 4 slots need 2.57 GB.
- The llama-server path is deliberately not used for the resumable run: server
  `--ctx-checkpoints` is in-process, has no durable per-chunk KV export/import, and
  the 500K server run already failed at 50.4% by device hang. The engine path is the
  only one that can resume from the last completed chunk.
- No end-to-end 500K, no decode, and **no 40/50 tok/s claim**.

## 11. Reproduction

```powershell
cd C:\Users\kiash\inkling-500k\rust-engine
cargo build --release --bin prefill-chunk
cd ..
.\scripts\chunked-prefill.ps1 -DryRun
.\scripts\chunked-prefill.ps1 -Test32K -Slots 4
.\scripts\chunked-prefill.ps1 -Test64K -Slots 24
```

Raw scheduler output for this build: `results/raw/chunked-500k/` is created on the
first real run; `-DryRun` writes nothing. The engine delta format and CLI are in
`rust-engine/src/bin/prefill-chunk.rs` (`--help` prints the chunk-mode flags without
touching the GPU).
