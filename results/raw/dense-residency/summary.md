# Dense residency probe — raw artifacts

Question: are the 3-pass loop layers' dense weights re-uploaded from host on
every visit, or resident in VRAM?

Answer (measured): **resident; 0 B of `upload()` host->device traffic per decode
token**. The dense path touches 1695.88 MB/token, but that is a VRAM re-read,
not a host stream.

## Build

- repo base: `e88488d` (master at 08:39)
- probe commits: `c598d04` (counters + report), `306f9b7` (per-buffer memtype)
- binary: `rust-engine/target-serve/release/serve-500k.exe`, rebuilt at `306f9b7`
- all three token runs (5d650a7 build, c598d04, 306f9b7) measured 0 upload
  bytes in 0 calls and the same logits hashes

## Commands

Token probe (one claimed GPU window, `scripts/dense-residency-run.ps1`):

    serve-500k.exe models\Inkling-2-Mini-UD-IQ2_XXS.gguf \
      --ckpt-dir results\raw\prefill-chain --ckpt-tag srv30 --ctx 499995 \
      --plan fixtures\serve-500k-expert-plan.txt \
      --questions fixtures\serve-500k-questions-1.tsv --skip-fast-check \
      --decode 2 --temp 0.6 --top-p 1.0 --logits-hash --h2d-report

Allocation ledger (same binary, `INKLING_MAT_LOG=1`, `--dense-info`):

    $env:INKLING_MAT_LOG=1; serve-500k.exe ... --dense-info

## Files

| file | contents |
|---|---|
| `h2d-2tok.err` | full stderr: chain/checkpoint/total H2D, per-step deltas, cache counters, logits hashes |
| `h2d-2tok.out` | stdout (empty metrics) |
| `h2d-2tok.txt` | transcript of the 2 decoded tokens |
| `matlog.err` | one `mat` line per `MatGpu::new` (392 allocations, all `memtype 0 device_local true`) + dense total |
| `driver.log` | claim/wait/release timestamps (one co-tenant, waited for, not killed) |

## Measured

    chain weights: h2d 1008.57 MB in 1048 calls; device-local 3.69 GB; host-visible 0.27 GB
    dense alloc:   24 layer sets, h2d +0.00 MB in 0 calls
    checkpoint:    h2d +2619.19 MB in 320 calls
    residency:     h2d total 4569.32 MB in 1344 calls; device-local 8.85 GB; host-visible 4.27 GB
    h2d step 0:    upload +0 bytes in 0 calls; host-src cmd_copy +9216 B; host-dst +800252 B
    h2d step 24:   upload +0 bytes in 0 calls
    (all 25 steps: 0 upload bytes; every step with a next token: +9216 B host copy)

Dense ledger (from `matlog.err`, `scripts/dense-ledger-sum.py`):

    resident: attention+router 639.12 MB + loop ctrl 113.28 MB = 752.40 MB
              (loop block 6..17: 471.74 MB)
    touched:  1356.04 + 339.84 = 1695.88 MB/token (loop x3, 2.254x resident)
    head:     246.05 MB (VRAM, not in the MatGpu ledger)
    experts:  920.35 MB/token; pin 3.56 + tail 1.54 GB in VRAM;
              37.44 MB/token read from the host store (96.01% hit, answer path)

Prediction if the hypothesis were true: 471.74 MB x 3 = 1415.22 MB/token =
112 ms at the 12.6 GB/s upload rate, i.e. longer than the whole token.
Measured: 0 B.

Output check: probe vs pre-probe binary, same checkpoint:
step 0 `4cefdaa735d806d6` argmax 25; step 24 `f0d57b54b4086a42` argmax 171960.
Identical in both builds.

Memory-type control (added after the first commit): every one of the 392
MatGpu allocations prints `memtype 0 device_local true`. The ledger is not a
bucket inference; each dense matrix names its own heap.
