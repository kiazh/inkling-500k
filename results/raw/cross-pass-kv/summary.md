# Cross-pass KV raw summary

Date: 2026-11-28. Patch: patches/cross-pass-kv-b12810.patch. Tree:
build/llama-b12810-xkv (mode none reproduces stock PPL exactly).

## PPL, 4K context, q4 KV, all-GPU

| tokens | none | global | pass1 | swa | all |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 9.3410 | 9.9156 (+6.15%) | 9.8647 (+5.61%) | 11.3853 (+21.9%) | 14.4135 (+54.3%) |
| 16,384 | 8.3848 | 8.9100 (+6.27%) | 8.8676 (+5.76%) | 10.1929 (+21.6%) | 13.2119 (+57.6%) |
| 28,672 | 8.5989 | 9.1488 (+6.39%) | 9.0740 (+5.53%) | - | - |

## 32K server, 32,554 prompt, 128 generated

| mode | slots | global layers | global KV | SWA KV | total KV | prefill | decode | temp 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 48 | 8 | 324.00 MiB | 56.25 | 380.25 | 66.78 | 30.44 | 29.46 |
| global | 44 | 4 | 162.00 | 56.25 | 218.25 | 67.72 | 31.14 | 30.16 |

## 500K allocation, global mode, -c 500512

| ncmoe | KV MiB | compute dev/host | splits | adapter ded | adapter shared | avail RAM |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 2,256.75 | 1,195.71 / 739.89 | 14 | 9,757.5 | 1,851.7 | 2,308.9 |
| 8 | 2,256.75 | 1,362.77 / 739.89 | 26 | 9,509.4 | 1,851.0 | 2,463.6 |
| 10 | 2,256.75 | 2,081.64 / 739.89 | 38 | 6,214.5 | 5,078.7 | 1,144.0 |
| 12 | 2,256.75 | 2,729.64 / 739.89 | 50 | 9,717.3 | 1,575.9 | 4,215.0 |

## 500K cold run

Attempt 1: tag xkv-cold-500k-global-ncmoe8, ub256. Failed at 122,880/500,010
(24.6%) after 10,765 s at 11.41 tok/s cumulative, 7.47 tok/s on the last
2,048; `vk::Queue::submit: ErrorDeviceLost`. Dedicated 9,996.7 MB, shared
1,940.9 MB, free RAM 6,008 MB, page file 3,076 MiB (before 3,115). GPU-side
device loss, not host RAM. Shortfall 377,130 tokens (75.4%).

Attempt 2-4: ub128 (tags -ub128, -ub128b, -ub128c). Compute 944.70 MiB,
adapter dedicated 9,091.0 MiB (1,149 MiB headroom). All three launches were
killed at startup by concurrent 1-chunk `llama-perplexity` jobs from another
track; no clean ub128 result. Not counted as model failures.

Final: no 500K completion. The 32K quality/speed pair is the honest result.
