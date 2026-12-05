
## 2026-12-04 - KV clamp 500K ADMISSIBLE: 176.4 -> 157.4 ms (0.892, 10.8%), 30% gate FAIL; KV is not the term [M]

- `window-gate` **FAST / ADMISSIBLE** (flush 271 GB/s), `srv30`, ctx 499995, bank 3.0/tail 8, decode 16. `INKLING_KV_CLAMP=0.41` clamps the global scores+vsum key bound only; SWA/append untouched.
- Control **176.4 ms / 5.57 tok/s**; clamp **157.4 ms / 6.25 tok/s**; ratio **0.892**, drop **10.8%**; the >=30% gate **FAILS**.
- Implied clampable KV term **32.2 ms** (19.0 ms saved / 0.59), 18% of this token. The 66 B container's 38% byte cut therefore projects ~12 ms, not the 30% needed.
- Dispatch **2,792** and barrier **1,555** in both arms; the clamp changes the key loop/workgroup grids (-59% for the 4 global attention kernels), not the launch count.
- Logical bytes: KV **5.126 -> 2.102 GB**, token **8.70 -> 5.68 GB**; 66 B container **7.94 -> 4.93 GB** [A]. Bytes fell 35% but time fell 10.8%: the token is not KV-byte-bound in this state.
- The absolute p50 is higher than the 63-95 ms prior (3.0 GB bank/tail 8 and a fresh checkpoint session); the same-window ratio is the gate.
- **Verdict: stop the 66 B KV container.** The measured KV share is 18-29%, not >=51%; the clamp gate fails by 3x. Next speed work returns to the weights/ffnctrl/lane map, not the KV codec.
