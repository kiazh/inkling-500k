
## 2026-12-04 - KV clamp control: `INKLING_KV_CLAMP=0.41` global loop bound; 500K gate queued, 17% pre-registered drop [M/A/P]

- Implemented `INKLING_KV_CLAMP=f` in `serve-500k.rs`: global visits only, scores and vsum bound = `floor(f*(q0+1))`; SWA and the KV append unchanged. Same kernels/blocks; answers wrong by design. Compiled.
- Logical KV at 500K: 8 x 0.641 = **5.126 GB** -> clamp 0.41 = **2.102 GB**; token 8.70 -> **5.68 GB**; 66 B container 7.94 -> **4.93 GB** [A].
- Dispatch calls unchanged (2,912); the 4 global-attention workgroup grids shrink 59%. The clamp does not change the number of launches.
- Pre-registered from the phase table: 500K control 56-57 ms / 17.0 tok/s, KV term 16.4 ms; 59% clamp saves ~9.7 ms -> **47.3 ms, ratio 0.83, drop 17%**, below the 30% gate. The gate needs a KV term >=29 ms (>=51% of the token); the table says 29%, so the pre-registered verdict is **KV is not the term; the 66 B container is not worth building** [P/A].
- 128K: global KV 1.343 GB; clamp saves ~2.5 ms of 59 (4%), not the product lever.
- The measured control+clamp pair is **queued**: `scripts/post-v40c-queue.ps1` waits for the v40c 500K capture, runs the pending ffnctrl 128K gate, then `scripts/kv-clamp-gate.ps1` under `window-gate` (ADMISSIBLE first). No p50 is claimed until it runs.
- If the measured drop is >=30%, the phase table is wrong and the container is worth building; if it is ~17%, stop the container. Raw target `results/raw/kv-clamp/kvclamp-summary.json`.
