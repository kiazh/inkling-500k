# GPU stability, prefill, and the VRAM budget at 250K

All numbers here are measured on this box. Raw artifacts are referenced per claim.

## What actually wedges

Two independent hangs while prefilling a long prompt on Vulkan:

| when | config | what happened |
|---|---|---|
| 11:39 | `llama-server`, `-c 262144 -b 2048 -ub 512`, 16K-token prompt | HTTP request died after 106 s; process left alive, GPU pinned at 80%, **7.7 s CPU over 16 min** |
| 12:00 | `llama-bench`, `-ub 2048 -b 2048`, prefill 2048/8192 | JSON output corrupted mid-write (`unexpected character 'g'`), then every later run failed instantly |

Evidence files: `results/raw/qwen/bench2-ctx-ladder.log`, `results/raw/qwen/pp-sweep.log`,
`results/raw/qwen/pp-gpu_ub512_fa_q8.txt`.

**No system-level fault was recorded for either event:**
- no TDR (`Event ID 4101`) in the System log over 12 h
- no WER report in `ReportArchive`/`ReportQueue`
- no bugcheck, no `Kernel-Power 41`, no reboot (box up since 03:09)

So Windows never saw a fault. The process was blocked inside a driver call with the
device wedged — a Vulkan device loss, not an OS reset.

The first hang is the more informative one: it happened with **`-c 262144`**, so it is not
a small-context fluke. Only the first config in the sweep crashed; everything after it
failed immediately because the device was already dead.

## It is not VRAM exhaustion

Measured from the server's own load report (`results/raw/qwen/vram.log.err`):

```
llama_kv_cache: Vulkan0 KV buffer size = 2720.00 MiB     <- attention cache, 10 full-attn layers
operator():     creating indexer KV cache, size = 262144 cells
llama_kv_cache: Vulkan0 KV buffer size =  680.00 MiB     <- QSA indexer cache
```

At `-c 262144` that is **3.32 GiB of cache**; plus ~2 GiB of non-expert weights = ~5.3 GiB
of 10 GB. The `-ub 2048` crash happened at `ctx 8192`, where the caches are ~1/32 of that.
Both hangs therefore occurred with ample free VRAM.

This also corrects an earlier assumption in `docs/qwen4-layout.md`: the indexer cache tracks
the attention cache **cell for cell** (`src/models/qwen4exp.cpp:475`,
`src/llama-kv-cache.cpp:83`), and it costs 2.72 KB/cell — i.e. 680 MiB at 250K, not the
"~21 MB" the first plan assumed. It is still not the dominant term.

## Prefill throughput

Vulkan, `-fa on`, `q8_0` KV, experts on CPU (`results/raw/qwen/pp-gpu_ub512_fa_q8.txt`):

| prompt | tok/s (row A) | tok/s (row B) |
|---|---:|---:|
| 2048 | 78.9 | 178.5 |
| 8192 | 73.8 | 152.2 |

llama-bench emitted **two rows per size with identical recorded settings** and rates that
differ by ~2.1–2.3×. The cause is not yet identified, so both are reported. Even the
generous figure decays with length, which is the wrong shape for a 250K prefill: at
152 tok/s minus decay, 250K is tens of minutes at best, and the 16K run above proved it can
wedge outright before finishing.

Decode at small context for reference: 13.0–13.7 tok/s (`results/raw/qwen/sweep.jsonl`).

## Driver timeline

| when | event |
|---|---|
| Dec 4 00:48 | the only bugcheck on record (`0xD1`) |
| Dec 6 14:06 | driver `32.0.21045.29003` (Nov 17 build) installed |
| Dec 7 01:24 / 01:26 | hard resets, `41/6008` events, **no bugcheck** |
| Dec 7 02:10–03:09 | boot loop |
| **Dec 7 03:00:55** | **`u0420529.inf` written to the driver store — the Nov 17 driver silently reinstalled, undoing the rollback to `16010`** |
| Dec 7 11:39 / 12:00 | the two Vulkan hangs above |

Current bound driver: `32.0.21045.29003`, `oem137.inf`, `DriverDate 2026-11-16`.
The Oct 16 build `32.0.21045.16010` is **still present** in the driver store as
`u0205305.inf_amd64_0a0a37c758a0b24b` and advertises this card's device id (1002:73DF),
so a rollback needs no download.

`HKLM\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate\ExcludeWUDriversInQualityUpdate`
is already `1`, which evidently did not prevent the 03:00 reinstall.

## Decision taken (operator: registry only, do not roll back)

`HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`:

```
TdrDelay    = 60   (was unset -> 2 s default)
TdrDdiDelay = 60   (was unset)
```

No power, voltage, or clock change; driver package untouched.
Applied by `tools/set-tdr.ps1` (log: `results/raw/gpu/tdr.log`).
**Read by the kernel at boot, so it takes effect after the next reboot.**

Rationale: a 2 s default delay makes the OS reset the GPU underneath an in-flight driver
call, which presents exactly like this failure — dead device, nothing in the event log.
60 s removes that class of failure without touching the driver.

What this does **not** do: prove the driver is innocent. The remaining candidates are
(i) this driver build under a large Vulkan dispatch, and (ii) a bug in the Qwen4 Vulkan
kernel path itself (QSA indexer / SSM layers). The test that separates them is the same
prefill on `-ngl 0` (pure CPU) — running now.

## Open items

1. `-ngl 0` prefill at `-ub 2048`, 8192 tokens — does the engine complete without a GPU?
2. Requantize the routed experts to `q2_K` (`tools/qwen-requant.ps1`) to get off the
   unrepacked IQ kernels: `q2_K` measures 160 GFLOPS vs `iq2_s` 102 at the same shape
   (`test-backend-ops perf`, CPU). 789 non-expert tensors are pinned to their current type
   so the output is bit-identical everywhere except the 123 expert stacks.
3. Re-measure decode and prefill at a real 250K window, with a watchdog that kills any run
   whose progress stalls, so a wedge costs 90 s instead of 16 min.

## Result: the TDR change did not fix it (2026-12-07, after reboot)

`TdrDelay`/`TdrDdiDelay` were verified active after the reboot (boot 18:56:13,
`TdrDelay=60` read from the registry), and the same workload was repeated:

```
START postboot-depth32k  p=0 n=32 d=32768 kv=q4_0/q4_0      19:00:18
WEDGE: frozen 75 s (cpu=211.6s out=0 B) - kill              19:18:50
RESULT postboot-depth32k WEDGE                               18.5 min
```

Again **no** Windows TDR (4101), WER report, LiveKernel dump, or bugcheck. The device hung
rather than being reset; killing the process does not recover it, but a fresh process after
the hang initialized Vulkan normally (48.52 tok/s in a 4-token bench), so the device recovers
without a reboot.

Conclusion: the 2-second OS reset was not the mechanism, and a 60-second window did not change
the outcome. Remaining candidates are (i) this driver build under sustained Vulkan load, and
(ii) power delivery, already the standing explanation for this box's hard resets under load
(no bugcheck, `41/6008` events).

Practical consequence: **a single long prefill dispatch is not safe on this box.** Filling the
KV in small chunks (`tools/qwen-chunked-prefill.ps1`) is the mitigation under test, and it is
the same shape as the Inkling prefill chain: build the state in pieces, reuse it.

Not affected: short-prompt serving at `-c 262144`, which has run repeatedly at 26.6 tok/s with
9/10 quality and no fault.
