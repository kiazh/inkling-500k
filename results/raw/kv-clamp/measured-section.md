
### Measured 500K clamp pair (ADMISSIBLE, same window) [M]

`window-gate` state **FAST, ADMISSIBLE** (flush 271 GB/s); `srv30`, ctx 499995,
bank 3.0 / tail 8, decode 16, temp 0. Raw: `results/raw/kv-clamp/kvclamp-summary.json`,
`results/raw/window/kvclamp-verdict.json`.

| arm | p50 | tok/s | dispatch | barrier |
|---|---:|---:|---:|---:|
| control (clamp 1.0) | **176.4 ms** | 5.57 | 2,792 | 1,555 |
| clamp 0.41 | **157.4 ms** | 6.25 | 2,792 | 1,555 |

Ratio **0.892**, drop **10.8%**; the 30% gate **FAILS**. The implied clampable KV term is
**32.2 ms** (19.0 ms saved / 0.59), 18% of the token. The absolute p50 is higher than the
63-95 ms prior because this A/B used the 3.0 GB bank / tail 8 and a fresh checkpoint
session; the same-window ratio is the gate, not the absolute. Dispatch calls and barriers
are identical; the clamp changes the key loop, not the launch count (the four global
attention workgroup grids shrink 59%).
