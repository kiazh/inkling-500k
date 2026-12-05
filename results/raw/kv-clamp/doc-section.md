
## 2026-12-04 - KV clamp control: 41% global loop bound, 500K gate queued [M/A/P]

Cheap time control for the 66 B KV container. `INKLING_KV_CLAMP=f` truncates the **global**
attention key bound (scores and vsum) to `floor(f * (q0+1))`; SWA is untouched, same
kernels, same blocks, fewer iterations. Answers are wrong by design; this is a time
experiment. Implementation: `rust-engine/src/bin/serve-500k.rs` (`kv_clamp`, `attn_keys`);
driver `scripts/kv-clamp-gate.ps1`; one waiter `scripts/post-v40c-queue.ps1` runs it under
`window-gate` after the v40c 500K capture releases the lock.

**Logical bytes [A].** Global KV read at 500K is 8 bank reads x 0.641 GB = **5.126 GB**;
clamp 0.41 = **2.102 GB**. Token total 8.70 -> **5.68 GB** (2.811 weights + 2.102 KV +
~0.76 other); the 66 B container projection 7.94 -> **4.93 GB**. Dispatch **calls** are
unchanged (2,912; the clamp changes the key loop, not the number of dispatches); the four
global-attention workgroup grids shrink by 59%.

**Pre-registered gate arithmetic [P/A].** The measured 500K control is 56-57 ms / 17.0
tok/s, and the phase table's KV term is 16.4 ms (quality-500k 12.3). Clamping 59% of it
saves ~9.7 ms: 57 -> **47.3 ms**, ratio **0.83**, drop **17%**, below the 30% gate. The
gate requires a KV term >=29 ms of 57 (>=51% of the token); the table says 29%, so the
pre-registered verdict is **the KV read is not the term** and the 66 B container should
not be built on this evidence. The measured control+clamp pair is queued; if its drop is
>=30%, the table is wrong and the container is worth building.

At 128K the global KV is 1.343 GB; clamp 0.41 saves ~2.5 ms of a 59 ms token (4%), so the
128K product does not need the clamp. The 500K cell is the only one where the KV share is
large enough to test.
