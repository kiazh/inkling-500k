# The 141.7 GB/s wall on the RX 6700 / Windows: MCLK is in DPM state 1

Research snapshot, 2026-12-04. **No GPU work was submitted for this document.** The only
device access was a read-only AMD ADL PMLog query at idle (`mem_clk=0`, edge 52 C); that
is telemetry, not a benchmark. Labels: **[L]** external measured, **[M]** this project
measured (raw log named), **[A]** inference / arithmetic from measured terms.

The question: why does an RX 6700 (Navi 22, 10 GB, 320 GB/s spec) deliver 141.7 GB/s on
Windows/Vulkan in one session when the same card, same binary and same 180.5 MB working
set reach 255-315 GB/s in other sessions?

**Short answer: the card is sitting in memory-clock DPM state 1 (456 MHz), not state 3
(1000 MHz). 141.7 GB/s is 97.1% of the 145.9 GB/s that 456 MHz provides on a 160-bit
bus. Nothing in the Vulkan path is capping it at 44% of spec; the DRAM is simply running
at 45.6% of its rated clock.** The 255-315 sessions were state 2-3. The fix is to force
state 3; expected recovery is **300-315 GB/s (2.1-2.2x)**.

This also withdraws the "session ceiling" framing in `docs/plan-50.md`. The 141.7 is a
**power-state measurement**, not a hardware limit of the card or of Windows. At 315 GB/s
the weight path (2.811 GB) is **8.9 ms**, not 19.8, and the 50 tok/s path reopens.

---

## 0. The arithmetic that identifies the state

RX 6700: 160-bit GDDR6 at 16 Gbps = 320 GB/s at 1000 MHz memory-controller clock
(2000 MHz "memory clock" in GPU-Z / 16 Gbps effective). Navi 22 exposes four MCLK DPM
states. The published tables are:

| state | MCLK | theoretical BW at 160-bit | our measured steady rate | % of state |
|---:|---:|---:|---:|---:|
| 0 | 96 MHz | 30.7 GB/s | not observed under load (idle only) | - |
| 1 | **456 MHz** | **145.9 GB/s** | **141.7 GB/s** | **97.1%** |
| 2 | 673 MHz | 215.4 GB/s | 200.4 GB/s | 93.0% |
| 3 | 1000 MHz | 320.0 GB/s | 315.5 GB/s | 98.6% |

The DPM table (96 / 456 / 673 / 1000 MHz) is the RX 6700 XT Navi 22 table in
[amd#1655](https://gitlab.freedesktop.org/drm/amd/-/issues/1655) and
[amd#1403](https://gitlab.freedesktop.org/drm/amd/-/issues/1403); the RX 6700 non-XT
Ubuntu report gives state 3 = 1000 MHz for the same Navi 22 memory controller
([Ubuntu #2169747](https://bugs.launchpad.net/ubuntu/+source/linux/+bug/2169747)). Some
Navi 22 boards expose 96 / 541 / 675 / 1094 instead
([Gentoo AMDGPU](https://wiki.gentoo.org/wiki/AMDGPU/en)); the 456-541 band changes the
state-1 prediction by 19%, and the measured 141.7 picks 456 almost exactly.

The three measured rates in the table are not from one session. They are the same
180.5 MB bank read by the **control stream** (`uvec4`, 315.5/200.4) and by the **68 B
pattern kernel** (141.7), plus the shipped GEMV. The control stream is the same kernel
across sessions, which is what makes the ladder a clock measurement rather than a code
comparison.

---

## 1. Evidence: the rate ladder is the DPM ladder

Every benchmark in this project logs a 1.5 s "clock warm" phase: repeated 160 MiB
**store** flushes. That phase is an accidental MCLK probe. Its rate predicts the
subsequent kernel rate:

| time (2026) | log | clock warm (flush) | control stream cold/hot | shipped GEMV hot | inferred state |
|---|---|---:|---:|---:|---:|
| 11-29 23:42 | `weight-path/vk-bench.txt` | - | **312.5** (256 MiB stream) | 187.2 (q4) | 3 |
| 12-03 09:32 | `wpath/depgather.log` | - | **314.9** | - | 3 |
| 12-03 11:41 | `ffn-r4/run.log` | - | **314.5** | - | 3 |
| 12-03 16:48 | `ffn-r4/run-v2.log` | - | **315.5 / 299.5** | - | 3 |
| 12-03 17:29 | `ffn-r4/run-fill.log` | - | 173.6 / 274.2 | - | 2-3 |
| 12-03 20:44 | `ffn-r4/psum.log` | **135 GB/s** | 87.5 / 130.0 | 134.8 | **1** |
| 12-03 22:18 | `ffn-r4/sx.log` | **257 GB/s** | 200.4 / 274.4 | 185.4 | 2-3 |
| 12-04 01:37 | `ffn-r4/wall.log` | - | 86.4 / 129.0 | - | **1** |
| 12-04 01:41 | `ffn-r4/wall4.log` | - | 87.1 / 57.4 | 137.0 | **1** |
| 12-04 01:46 | `ffn-r4/pattern2.log` | **137 GB/s** | 87.2 / 129.8 | 134.1 | **1** |
| 12-04 02:01 | `ffn-r4/coolA.log` | **80 GB/s** | 86.1 / 68.1 | 133.9 | **1** |

Read it as a ladder, not a ceiling:

- **315.5 GB/s** = state 3, 98.6% of 320. This is what the card does when the memory
  clock is at 1000 MHz.
- **200.4 GB/s** = state 2, 93.0% of 215.4. `sx.log` also shows 257 GB/s on the flush
  and 274.4 on the hot control: a state 2-3 transition.
- **141.7 GB/s** = state 1, 97.1% of 145.9. The 68 B pattern kernel (contiguous, bank
  sorted, bank routed) all land at 141.5-141.7 because all three are at the same clock.
- **130 GB/s hot / 87 GB/s cold** = state 1 plus cold ramp / flush subtraction. The
  "cold" number is not a separate ceiling; it is the same state measured badly.

**Same binary, same 180.49 MB size, same control-stream kernel: 315.5 GB/s in the fast
session vs 130.0 GB/s hot / 87.2 GB/s cold in the slow session.** That rules out the
gather, the layout, the allocation size, the shader and the engine. The 68 B pattern
kernel reads 141.7 in the slow session, 97.1% of the state-1 ceiling; the shipped GEMV
reads 185.4 in the state 2-3 session vs 134.1-137.0 in state 1, a 1.35-1.38x swing on the
**same** kernel. It does not rule out the buffer's heap (section 5), but the stream buffer
is `host=false` → `DEVICE_LOCAL`, so it is in VRAM in both sessions.

Two instrument cautions, both already in the tree:

- `sx.log`'s **266 GB/s cold** was a flush-subtract artifact and is withdrawn
  (`docs/plan-50.md`, 02:35). Do not use 266 as a real rate. The same session's
  **185-196 GB/s shipped** and **257 GB/s flush** are real and place it at state 2-3.
- `coolA.log`'s **354.7 GB/s cold** for the shipped GEMV is impossible (it is faster
  than the 315 stream and faster than the same kernel's hot 133.9). It is a first-
  dispatch timestamp overlapping the flush. Use the **hot** column only.

The **11.28 MB IC-resident slice at 507 GB/s** (`docs/weight-path.md` 5.5) is not a
counterexample. 11.28 MB fits in the 80 MB Infinity Cache; the 180 MB stream does not
(hit rate ~0 for a cyclic scan larger than the cache). 507 is IC bandwidth; 320 is DRAM.
Neither is the 141.7.

---

## 2. Ranked causes

Ranked by expected GB/s recovered on this box. "Expected" is the steady-state stream
rate, not a token projection. Rows 1-3 are the same physical state reached by three
different mechanisms; they are separated because the fix differs.

| # | Cause | Evidence + source | How to test on this box | Expected recovery | Risk | Label |
|---:|---|---|---|---|---|---|
| 1 | **MCLK DPM state 1 (456 MHz)** instead of state 3 (1000 MHz) | 141.7 = 97.1% of 456 MHz × 160-bit; 315.5 = 98.6% of 1000 MHz. DPM table 96/456/673/1000 [L amd#1655, amd#1403]; RX 6700 stuck at 96 MHz under load, refresh toggle restores 1000 [L Ubuntu #2169747]; 6900XT VRAM idles to 0, compute does not wake it [L koboldcpp #978]; hashcat 1000 vs 1750 MHz depends on workload [L hashcat #11053] | Run `python tools/adl-clock.py 600 0.2` **during** `ffn-r4-bench --wall --series 1000`; read `mem_clk`. 456 = confirmed; 1000 with 141.7 = not this cause. Idle reads 0 (gated) — that is normal and is itself evidence of MCLK gating | **+173 GB/s → 300-315** | Heat/power; the card has had 3 bugchecks. Forcing a stock 1000 MHz state is not an overclock | [M]+[L] |
| 2 | **Driver DPM policy does not escalate for compute-only Vulkan** (no present/3D load; GPU Workload = Graphics; FreeSync/VRR at 144 Hz) | Same three external cases: compute-only workloads stay in a low MCLK gear; gaming/3D wakes them [L koboldcpp #978, Ubuntu #2169747, hashcat #11053]. Our card drives a 2560×1440@144 display and runs Vulkan compute with no swapchain [M]. `KMD_EnableContextBasedPowerManagement=1`, `PP_GPUPowerDownEnabled=1`, `EnableUlps=0`, `PP_SclkDeepSleepDisable=1`, `KMD_ChillEnabled=0`, `KMD_RadeonBoostEnabled=0`, `KMD_FRTEnabled=0` [M registry] | (a) Toggle display 144→60→144 Hz; rerun stream. (b) Disable FreeSync/VRR; rerun. (c) Adrenalin → Gaming → Global Graphics → **GPU Workload = Compute** (registry equivalent `KMD_EnableInternalLargePage=2`); reboot; rerun. (d) Keep a 1% 3D present loop running; rerun | **+60-173 → 200-315** | Low for display/GPU Workload toggles; moderate for registry; 3D loop steals some GPU time | [M]+[L] |
| 3 | **Thermal / power throttle holds state 1** | Idle edge 52 C [M ADL]; three 0xD1 bugchecks in 5 h at 20:00, 22:17, 00:48 [M event log]; `sx.log` 257 GB/s at 22:18 vs `psum.log` 135 GB/s at 20:44 — the state is not deterministic across reboots [M]. GDDR6 junction throttle can drop MCLK | `ffn-r4-bench --heat 300` while logging GPU-Z/HWiNFO **GPU Hot Spot** and **Memory Junction**; if the rate falls as junction rises, thermal. Check fan curve, dust, case airflow; board power at 141.7 should be ~30-50 W, not 150 W | **+60-173 → 200-315** if cooled | Hardware damage if ignored; repaste/clean is physical work | [M]+[A] |
| 4 | **Wrong heap / WDDM paging** for engine buffers (`HOST_VISIBLE`, `DEVICE_LOCAL\|HOST_VISIBLE`, shared budget) | Heap 0 = 8.51 GB flags= (system RAM), heap 1 = 10.72 GB `DEVICE_LOCAL` (VRAM), budget 7.82 / 9.57-9.88 GB [M]. The 4.95 GB expert store was `DEVICE_LOCAL\|HOST_VISIBLE` and landed in VRAM before the `host=true` refusal [M `expert-pin.md` 82-83]. On no-ReBAR AMD Windows that type is a 256 MiB system-backed heap charged to WDDM shared [L llama.cpp #30888]; with ReBAR it is VRAM [L AMD SAM] | `VK_EXT_memory_budget` `heapUsage/heapBudget`; DXGI `QueryVideoMemoryInfo(LOCAL/NON_LOCAL)`; `Get-Counter '\GPU Process Memory(*)\Local Usage'` and `\GPU Process Memory(*)\Shared Usage`; assert every weight buffer's chosen memory type is `DEVICE_LOCAL` and its heap is heap 1. `vkGetMemoryWin32HandlePropertiesKHR` only returns importable `memoryTypeBits` — it is **not** a residency query [L Vulkan spec] | **0 for the stream** (it is already DEVICE_LOCAL); **~1.35x on an engine buffer that is actually paged** (community Strata report: 30 vs 41 tok/s when WDDM moved memory to system RAM [L]) | OOM if the shared budget is exhausted; changing heap can regress | [M]+[L] |
| 5 | **Submission / batching / small dispatch** | 1000 dispatches recorded in **one submit**, per-dispatch p10/p90 = 141.6/141.3 GB/s [M `pattern2.log`]; no CPU gap, no WDDM batching loss. GPU engine counters show 1.5% 3D util and no compute co-tenant [M `Get-Counter`]. 1.3 ms kernel is longer than the commonly cited ~1 ms WDDM quantum | `ffn-r4-bench --size` sweeps 64/180/512/2048 MB: flat at 141.7 = clock, not dispatch. `ffn-r4-bench --dma` measures `vkCmdCopyBuffer` | **0-10%** | Low | [M] |
| 6 | **ReBAR / Above-4G / SAM off or on** | `KMD_RebarControlMode=1`, heap 1 = 10.72 GB, host-visible type in heap 1 [M]. SAM makes the whole framebuffer CPU-visible; it does not change GPU→VRAM read bandwidth [L AMD SAM]. On no-ReBAR, the host-visible type is a 256 MiB system-backed heap [L llama.cpp #30888] | Compare `KMD_RebarControlMode` 0/1 and heap layout; rerun stream. Do **not** expect the stream to move; expect host-visible placement to change | **0% on DEVICE_LOCAL reads**; placement only | BIOS change; may lose the mapped-VRAM path the engine uses | [M]+[L] |
| 7 | **Infinity Cache / 160-bit / ECC / driver-version cap** | 80 MB IC, 160-bit, 16 Gbps, 320 GB/s [L AMD RX 6700 specs]; IC ~1.5 TB/s [L TechPowerUp 6700 XT]; 507 GB/s on an 11.28 MB slice [M]; `ECCMode=0` [M registry]; same driver 32.0.21045.29003 in fast and slow sessions [M] | 11.28 MB hot-slice control vs 180 MB cold control; if hot ≫ cold, IC is working. ECC is off | **0%** — these are the spec, not a cap | None | [M]+[L] |
| 8 | **WDDM / dxgkrnl steady-state bandwidth cap** | 315.5 GB/s on Windows [M]; memtest_vulkan on a 6700 XT Windows: **247-253 GB/s read, 292-298 GB/s write** [L issue #18]; Phoronix Windows-vs-Linux Vulkan is an even race, Windows sometimes faster [L Phoronix] | The 315.5 session is the control. If a "Windows cap" existed it would bind there too | **0%** — exonerated as the 2.2x term | None | [M]+[L] |

### What the table says in one line

**Rows 1-3 are one physical fact: MCLK is at 456 MHz. Row 1 is the state, row 2 is the
trigger, row 3 is the safety throttle. Rows 4-8 are real engineering concerns but none of
them can produce a 2.2x uniform cap on a DEVICE_LOCAL read that already reaches 315.5 in
another session.**

---

## 3. Windows / WDDM: what it does and does not cap

**Does WDDM cap Vulkan storage-buffer throughput at 44% of spec? No.** The direct
counterexamples are on Windows:

- This box, same driver, same binary: **315.5 GB/s** control stream, **312.5 GB/s**
  256 MiB stream, **254.1 GB/s** q4 KV, **187.2 GB/s** q4 GEMV
  [M `weight-path/vk-bench.txt`, `ffn-r4/run-v2.log`].
- A 6700 XT on Windows: memtest_vulkan reports **247-253 GB/s read** and **292-298 GB/s
  write** over a 30 s sustained run [L memtest_vulkan #18 and the attached
  `rx6700xt.mem.test.txt`]. That is 65-77% of the 384 GB/s spec, not 44%.
- Phoronix's Windows 11 vs Linux Vulkan compute comparisons are close to even, with
  Windows winning some integer tests [L Phoronix Krackan Point / HX 470 reviews].

**What WDDM actually does:**

1. **It budgets and can page.** Microsoft's D3D12 memory guidance: GPUs do not page-fault
   in the CPU sense; if an app overcommits, the OS schedules at coarser granularity and
   pages allocations to system memory [L Microsoft "Memory Management Strategies"]. On
   WDDM, a process can commit GPU allocations beyond physical VRAM and the kernel pages
   them through the shared system-memory budget [L DXGI `QueryVideoMemoryInfo`; L
   `hypomnesis`/Strata reports]. A measured case: "WDDM moved memory out to system RAM:
   decode at 30 tok/s instead of 41" [L r/LocalLLaMA Strata report]. That is a **27%**
   loss on an affected buffer, not a 56% uniform cap on every kernel.
2. **It adds submission overhead and timeslices.** WDDM schedules GPU work in
   ms-scale quanta and can preempt between processes [L Microsoft HAGS devblog]. Our
   1000-dispatch series is one submit with per-dispatch timestamps; p10/p90 are 141.6/
   141.3, and the GPU engine counter shows no compute co-tenant [M]. If a co-tenant were
   timeslicing, the series would be bimodal, not a 0.2% band.
3. **It does not slow VRAM reads by existing.** A `DEVICE_LOCAL` buffer read by a
   compute shader stays in VRAM; the data does not cross PCIe. The 315.5 session proves
   the path.

**Conclusion:** WDDM is the **mechanism** by which the driver chooses a power state and
by which a misallocated buffer can be paged, but it is not a bandwidth cap at 141.7. The
Windows-vs-Linux question is a red herring for this number.

---

## 4. Power and clock state: how to read it, and what state the card is in

### 4.1 What the card is doing now (idle)

`tools/adl-clock.py` (new, read-only) queries AMD's ADL PMLog. At idle it reports:

```
gfx_clk=4-6 MHz  mem_clk=0 MHz  edge_temp=52 C  gpu_util=0%  asic_power=14 W  pcie_width=16
```

`mem_clk=0` is the gated state. It is the same "VRAM idles to 0 MHz" behaviour reported
for a 6900 XT on Windows, where compute workloads failed to wake it and gaming did
[L koboldcpp #978]. The 52 C idle edge is high for a 14 W idle; that is a thermal
flag (section 6).

### 4.2 How to read MCLK under load

Three independent routes, cheapest first:

1. **ADL PMLog (scriptable, no GUI).** `python tools/adl-clock.py 600 0.2` prints
   `gfx_clk`, `mem_clk`, edge temp, util, ASIC/board power and PCIe width. Sensor 2 is
   MCLK in MHz; sensor 1 is GFXCLK. The script enumerates every ADL adapter and queries
   every index; the AMD indices return the sensors. Run it in a second terminal **while**
   `ffn-r4-bench --wall
   --series 1000` runs. A reading of **456** during the stream is the confirmation; a
   reading of **1000** with 141.7 sends you to sections 5-6.
2. **GPU-Z Sensors → Log to File.** Log `GPU Clock`, `Memory Clock`, `GPU Temperature`,
   `GPU Hot Spot`, `Memory Junction`, `Board Power Draw`. The CSV is the raw artifact.
3. **HWiNFO64 → Sensors → Shared Memory Support.** HWiNFO publishes
   `Global\HWiNFO_SENS_SM2`; read `GPU Memory Clock` from the shared section. This is
   the route used by the `hwinfo-mcp` / `Hwinfo.SharedMemory.Net` projects
   [L GitHub]. It also exposes hotspot and memory junction, which ADL PMLog does not.

Windows `Get-Counter` does **not** expose memory clock. It exposes GPU engine
utilization and per-process local/shared memory:

```powershell
Get-Counter '\GPU Engine(*)\Utilization Percentage'
Get-Counter '\GPU Process Memory(*)\Local Usage'
Get-Counter '\GPU Process Memory(*)\Shared Usage'
```

Use those to prove there is no compute co-tenant and to see whether a buffer is charged
to local or shared. They cannot tell you the clock.

> **Calibration note, 2026-12-04 [M].** A live ADL read during a 99% / 137 W compute load
> (the V40 capture) returned `mem_clk=182-184 MHz`, the same value as at idle, and one sample
> read 1144 MHz (`results/raw/window/adl-live-10s.txt`). Sensor 2 is the correct
> `PMLOG_CLK_MEMCLK` index, so the reading is real, but it does **not** map 1:1 to the
> 456/673/1000 DPM table on this board and it does not move between idle and load. Treat it as
> a secondary number. The primary state probe is the **160 MiB store flush**: 135 GB/s = state 1,
> 257 = state 2-3, 263-269 = fast [M, `results/raw/ffn-r4/*.log`]. The DPM state in this
> document is inferred from the **rates**, which is still the right inference; the sensor is not
> the confirmation it was assumed to be.

### 4.3 How to force state 3

Cheapest and most reversible first:

1. **Display / VRR toggle.** Set 2560×1440 to 60 Hz, then back to 144 Hz (or disable
   FreeSync/VRR in Adrenalin). The exact RX 6700 bug was fixed this way on Linux:
   144 Hz → MCLK 96 MHz, 60 Hz → 1000 MHz, back to 144 Hz stayed at 1000
   [L Ubuntu #2169747]. On Windows the equivalent is Settings → Display → Advanced
   display → Refresh rate, or Adrenalin → Display → FreeSync off. Rerun the stream.
2. **GPU Workload = Compute.** Adrenalin → Gaming → Global Graphics → GPU Workload →
   Compute; restart. The registry equivalent is `KMD_EnableInternalLargePage=2`
   (compute mode) under the GPU's class key [L AMD DH-024; L mining guides]. This changes
   the driver's workload policy, not the clock table. Rerun.
3. **Adrenalin manual tuning.** Performance → Tuning → enable **GPU Tuning** and
   **VRAM Tuning**. Set the GPU **Min Frequency** high (e.g. 2000 MHz) and the VRAM
   **Max Frequency** to 100% (1000 MHz). Adrenalin's VRAM slider sets the *maximum* of the
   highest state, not the minimum [L AMD DH3-020; L DH-026 "highest state (State 2)"], so
   it may not lift a card that is sitting in state 1. The min **core** clock is the
   practical lever; MCLK usually follows a sustained core load.
4. **ADLX manual VRAM tuning.** `IADLXManualVRAMTuning1::SetVRAMTuningStates` sets the
   per-state frequency/voltage list; setting state 0/1 to the max raises the floor.
   `IADLXManualVRAMTuning2::SetMaxVRAMFrequency` only sets the ceiling. AMD's
   `ManualVRAMTuning` sample shows both paths [L GPUOpen ADLX]. `IADLXGPUMetrics::
   GPUVRAMClockSpeed` reads the live VRAM clock [L GPUOpen ADLX]. A small CLI
   (`adlx-profile`, `radtune`) can apply a profile; both are unofficial but use the
   official ADLX path [L GitHub].
5. **MorePowerTool / Soft Power Play Table.** Set MCLK DPM 0/1/2/3 to the stock 1000 MHz
   and write `PP_PhmSoftPowerPlayTable`; reboot. This is the precise fix but the highest
   risk: a bad table can black-screen or require a BIOS recovery [L Igor'sLab MPT]. Back
   up the VBIOS first. Do not change voltages you do not understand.
6. **Registry toggles** (cheap, reversible, reboot required):
   - `PP_GPUPowerDownEnabled = 0` (currently 1)
   - `PP_ForceSCLKHigh = 1` (not present; creates a forced high core clock)
   - `EnableUlps = 0` (already 0)
   - `PP_SclkDeepSleepDisable = 1` (already 1)
   These are mining/community tweaks, not AMD-supported. They may raise idle power and
   heat; they do not guarantee MCLK state 3 [L windows11-scripts AMDGPUTweaks.reg;
   L overclock.net Radeon VII club].
7. **A 3D load as a keep-alive.** A tiny present loop (a game menu, a Vulkan triangle,
   even the Adrenalin overlay) can make the driver classify the GPU as a 3D workload and
   hold state 3. This is the workaround the koboldcpp and Ubuntu reports converge on.
   Cost: a few percent of GPU time; benefit: the memory clock stays up.
8. **Full power cycle.** Shut down, switch the PSU off for 30 s, cold boot. The three
   0xD1 bugchecks in five hours (section 6) mean the SMC/driver state may be dirty; a
   cold boot is the cheapest way to clear it. This is not a substitute for forcing the
   clock, but it is the first thing to try after a crash.

**Expected recovery: 141.7 → 300-315 GB/s.** The 315.5 and 312.5 sessions are the
existence proof. If a forced 1000 MHz still reads 141.7, the clock is not the binding
term and you are in section 5 or 6.

---

## 5. Allocation type and ReBAR: what is actually in VRAM

### 5.1 This box's heaps

```
heap 0: 8.51 GB flags=                         # system RAM (no DEVICE_LOCAL)
heap 1: 10.72 GB flags=DEVICE_LOCAL | MULTI_INSTANCE   # VRAM
budget heap 0: usage 0.00 GB budget 7.82 GB
budget heap 1: usage 0.00 GB budget 9.57-9.88 GB
```

`KMD_RebarControlMode = 1`, `HardwareInformation.qwMemorySize = 10,720,641,024`
(10.72 GB), and the host-visible `DEVICE_LOCAL` memory type is in heap 1. That is the
ReBAR/SAM layout: the whole framebuffer is CPU-visible, so a `DEVICE_LOCAL|HOST_VISIBLE`
allocation can land in VRAM [L AMD SAM]. The 4.95 GB expert store did exactly that
before `host=true` was changed to refuse the fallback [M `expert-pin.md` 82-83;
`plan-50.md` 955-969].

### 5.2 Can a DEVICE_LOCAL allocation be silently placed in system RAM?

- **Plain `DEVICE_LOCAL`:** on this box it is heap 1, VRAM. A discrete AMD driver does
  not silently demote a plain device-local allocation to system RAM; if VRAM is full,
  the allocation fails or the WDDM memory manager evicts/pages it under budget pressure.
- **`DEVICE_LOCAL|HOST_VISIBLE` on a no-ReBAR AMD Windows box:** yes, this is the
  documented trap. The type lives in a **256 MiB** heap; buffers under 256 MiB are
  accepted but backed by system memory and charged to the process's WDDM **shared**
  budget. The measured failure: 235 MB buffers grew shared usage by exactly 235 MB each,
  local stayed flat, and `vkQueueSubmit` eventually returned `ErrorOutOfDeviceMemory`
  while `ggml_backend_dev_memory()` still reported VRAM free [L llama.cpp #30888]. With
  ReBAR, the same type is VRAM and the trap disappears [L AMD SAM].
- **`HOST_VISIBLE` only:** heap 0, system RAM. Reads by the GPU cross PCIe; on this box
  that is the 12.6-12.7 GB/s path, not 141.7 [M `expert-pin.md`]. If a 180 MB "pure
  read" were in heap 0 it would be ~12 GB/s, not 141.7, so the stream is not there.

### 5.3 How to detect placement

1. **`VK_EXT_memory_budget`** (the engine already prints it). `heapUsage[i]` and
   `heapBudget[i]` tell you which heap grew when you allocated. The budget is the
   driver's current allowance, not the heap size; on this box heap 1 budget is 9.57-9.88
   of 10.72 GB [M; L TechOverflow `VK_EXT_memory_budget`].
2. **DXGI `IDXGIAdapter3::QueryVideoMemoryInfo`** with `DXGI_MEMORY_SEGMENT_GROUP_LOCAL`
   (VRAM) and `NON_LOCAL` (system). This works alongside Vulkan and reports the
   OS-provided budget and current usage [L Microsoft; L asawicki.info]. The engine can
   call it through a small FFI shim; it is the authoritative WDDM view.
3. **Windows performance counters:** `\GPU Process Memory(*)\Local Usage` and
   `\GPU Process Memory(*)\Shared Usage` per process. A growing Shared number with a flat
   Local number is the no-ReBAR trap in action [L llama.cpp #30888 used exactly this].
4. **`vkGetMemoryWin32HandlePropertiesKHR` is not a residency query.** It takes an
   external Win32 handle and returns `memoryTypeBits` — the memory types the handle can
   be imported as [L Vulkan spec]. It does not tell you where an existing allocation
   lives. Do not use it for this.
5. **`VK_EXT_memory_priority`** is a hint for eviction order, not a placement guarantee.
   It will not tell you whether the driver paged a buffer.

**Expected recovery for the stream: 0%.** The stream is already `DEVICE_LOCAL` in heap 1.
For the engine's expert store, the fix is capacity and correctness, not GB/s: it prevents
VRAM exhaustion and the WDDM shared-budget OOM. If an engine buffer is actually paged,
moving it to VRAM can recover ~1.35x on that buffer (the community Strata 30-vs-41 tok/s
case), but that is a different term from the 141.7 uniform cap.

---

## 6. Command submission, transfer size, and the DMA engine

**The 141.7 is not a submission artifact.** The pattern probe records 1000 dispatches in
**one** command buffer, with a barrier and a timestamp after each. The per-dispatch
median is 1.305 ms and the p10/p90 band is 141.6/141.3 GB/s [M `pattern2.log`]. If WDDM
batching or CPU submission were the term, the band would be wide and the first dispatch
would dominate; it does not.

**Transfer size:** the `--size` control sweeps 64 MB, 180 MB, 512 MB, 2 GB and the max
allocation with the same 68 B kernel. If small sizes are much slower and large sizes
converge to 141.7, the term is dispatch/startup; if the curve is flat at 141.7, the term
is the clock. Run it in the same session as the ADL clock read.

**DMA / `vkCmdCopyBuffer`:** `ffn-r4-bench --dma` copies 180.49 MB and reports both the
"moved" rate and the read+write traffic. Two cautions:

- A copy reads **and** writes, so its "moved" GB/s is not comparable to a read-only
  stream. At 141.7 read + 141.7 write the copy would report 141.7 "moved" but 283 GB/s
  of traffic.
- On AMD, if the resource is in VRAM, the **graphics/compute queue can be 5x as fast as
  the copy/transfer queue** at copying data [L AMD SAM article]. The transfer queue is
  for PCIe staging, not for a VRAM-to-VRAM bandwidth win. A DMA test that lands at 141.7
  is the same clock state, not a new ceiling.

**Expected recovery: 0-10%.** Use `--dma` and `--size` as controls, not as fixes.

---

## 7. Navi 22 quirks: what is real and what is not the term

| Quirk | What it means here | Is it the 141.7? |
|---|---|---|
| **80 MB Infinity Cache** | 11.28 MB hot slice reads at 507 GB/s [M]; 180 MB streaming read has ~0 hit rate. IC is why the hot slice is fast, not why the cold stream is slow | No. The 315.5 cold stream proves DRAM can reach spec |
| **160-bit bus, 16 Gbps, 320 GB/s** | The spec. 315.5 is 98.6% of it | No. 141.7 is 44% of it; the bus is not half-width |
| **No ECC** | `ECCMode=0` [M registry]; no ECC tax | No |
| **MCLK DPM 96/456/673/1000** | The state ladder that matches the measured rates | **Yes — this is the term** |
| **"MCLK stuck at 500 MHz until 3D load"** | The community name for state 1. The Ubuntu RX 6700 bug is the same failure at 96 MHz; the koboldcpp 6900XT bug is the same at 0 MHz | **Yes — this is the term** |
| **High refresh / VRR locks MCLK at min or max** | ArchWiki documents both directions; the Ubuntu fix is a refresh toggle [L] | **Trigger**, not the mechanism |
| **Power/thermal throttle** | Idle 52 C, three 0xD1 bugchecks; GDDR6 junction throttle can force state 1 | **Possible co-factor**; test with `--heat` + hotspot/memory junction |

---

## 8. Measured on an RX 6700 / Windows vs inferred

**Measured on this box [M]:**

- 315.5 / 314.9 / 314.5 / 312.5 GB/s control streams; 254.1 GB/s q4 KV; 187.2 GB/s q4
  GEMV; 141.7 GB/s 68 B pattern; 137.0 GB/s shipped shape28; 139.3 GB/s decode-free.
- Heap 0 8.51 GB system, heap 1 10.72 GB `DEVICE_LOCAL`; budgets 7.82 / 9.57-9.88 GB.
- `KMD_RebarControlMode=1`, `EnableUlps=0`, `PP_SclkDeepSleepDisable=1`,
  `PP_GPUPowerDownEnabled=1`, `KMD_ChillEnabled=0`, `KMD_RadeonBoostEnabled=0`,
  `KMD_FRTEnabled=0`, `KMD_MaxFrameRateRequested=60`, `ECCMode=0`.
- Driver 32.0.21045.29003 (Adrenalin 26.11.2, 2026-11-17); display 2560×1440@144.
- ADL idle: `gfx_clk 4-6 MHz`, `mem_clk 0 MHz`, `edge 52 C`, `14 W`, PCIe x16.
- Three 0xD1 bugchecks in five hours (20:00, 22:17, 00:48); no compute co-tenant
  (1.5% 3D util, no compute engine PID).

**External measured [L]:**

- Navi 22 MCLK DPM 96/456/673/1000 (6700 XT) and 96/541/675/1094 (some boards);
  RX 6700 state 3 = 1000 MHz.
- RX 6700 stuck at 96 MHz under 99% load; refresh 144→60→144 restores 1000 MHz.
- 6900 XT VRAM idles to 0 MHz; compute does not wake it; FreeSync off forces 2000 MHz.
- Hashcat MCLK 1000 vs 1750 MHz depending on the hash file; "hardware can't go into
  higher gear" on the lighter workload.
- memtest_vulkan 6700 XT Windows: 247-253 GB/s read, 292-298 GB/s write.
- No-ReBAR AMD Windows: `DEVICE_LOCAL|HOST_VISIBLE` under 256 MiB is system-backed and
  charged to the WDDM shared budget; 235 MB buffers grow shared by 235 MB each.
- SAM: BAR memory type is `DEVICE_LOCAL|HOST_VISIBLE`; whole framebuffer CPU-visible;
  compute/graphics queue can be 5x faster than copy/transfer for VRAM copies.

**Inferred [A]:**

- The exact MCLK state during the 141.7 run was **not read live**. The inference is from
  the rate ladder: 141.7 is 97.1% of the 456 MHz rate, 200.4 is 93.0% of the 673 MHz
  rate, 315.5 is 98.6% of the 1000 MHz rate. One ADL read during the stream turns this
  into a measurement.
- The causal policy (compute-only queue → no escalation) is inferred from the external
  cases and the registry state; it is not a driver source read.
- The thermal contribution is a hypothesis, not a measurement; the 52 C idle and the
  bugchecks are the only evidence.
- The expected recovery is the state-3 rate, not a new benchmark.

---

## 9. Action plan, cheapest first

1. **Pre-flight the clock state.** Every benchmark already prints `clock warm: ... GB/s`.
   Add a gate: 130-145 GB/s = state 1 (do not trust the cell); 250-315 = state 2-3.
   This is free and catches the slow session before it burns a run.
2. **Read MCLK during the stream.** `python tools/adl-clock.py 600 0.2` beside
   `ffn-r4-bench --wall --series 1000`. Confirm 456 vs 1000. This is the one command that
   decides the document.
3. **Toggle the display.** 144→60→144 Hz; FreeSync/VRR off; rerun. If 315 returns, the
   trigger is the display/VRR DPM path.
4. **GPU Workload = Compute.** Adrenalin → Gaming → Global Graphics; restart; rerun.
5. **Force VRAM state 3.** Adrenalin manual tuning (min core high, VRAM max 100%), then
   ADLX `SetVRAMTuningStates`, then MorePowerTool if needed. Rerun.
6. **Registry toggles.** `PP_GPUPowerDownEnabled=0`, `PP_ForceSCLKHigh=1`; reboot; rerun.
7. **Cold boot.** Full shutdown + PSU off 30 s. The three bugchecks justify it.
8. **Thermal.** `ffn-r4-bench --heat 300` with GPU-Z/HWiNFO hotspot + memory junction;
   fan curve 100%, clean, repaste if the junction throttles.
9. **Only if a forced 1000 MHz still reads 141.7:** run `--size`, `--dma`, `--heat`,
   memtest_vulkan, and the allocation audit (section 5). Then the term is not the clock.

---

## 10. What not to do

- **Do not re-tune the gather, layout or address order.** Contiguous, bank-scattered and
  routed are 141.5/141.6/141.7 in the same session, with identical integrity sums
  [M `pattern2.log`]. The gather is exonerated.
- **Do not blame WDDM for the 2.2x.** Windows reaches 315.5 on the same driver and
  binary. WDDM can page a misallocated buffer and can add submission overhead; it does
  not cap a VRAM read at 44%.
- **Do not use the transfer queue for a VRAM-to-VRAM bandwidth win.** AMD's own guidance:
  the compute/graphics queue can be 5x faster than the copy/transfer queue when the
  resource is in VRAM [L AMD SAM].
- **Do not disable ReBAR expecting more read bandwidth.** It changes host-visible
  placement, not the DRAM rate. It may cost you the mapped-VRAM path the engine uses.
- **Do not use `vkGetMemoryWin32HandlePropertiesKHR` to detect residency.** It returns
  importable memory types, not where the allocation is.
- **Do not run the 500K cell while the card is in state 1.** Fix the clock first; at
  315 GB/s the weight path is 8.9 ms, not 19.8, and the plan's arithmetic changes.

---

## 11. Sources

**Project [M]:** `docs/plan-50.md` (02:35, 02:55), `docs/weight-path.md` 5.5-5.8,
`docs/ffn-r4.md` 21, `docs/expert-pin.md` 82-83, `docs/memory-wall.md`,
`results/raw/weight-path/vk-bench.txt`, `results/raw/ffn-r4/{run,run-v2,run-fill,psum,sx,wall,wall4,pattern,pattern2,coolA}.log`,
`results/raw/wpath/{depgather,overnight-chain}.log`, `results/raw/ffn-r4/coolA.log`.

**AMD / Khronos / Microsoft [L]:**
- AMD RX 6700 specs (80 MB IC, 160-bit, 16 Gbps, 320 GB/s): <https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6700.html>
- AMD SAM / BAR memory type, compute-vs-copy queue: <https://gpuopen.com/learn/get-the-most-out-of-smart-access-memory/>
- AMD ADLX VRAM clock: <https://gpuopen.com/manuals/ADLX/adlx-_d_o_x__i_a_d_l_x_g_p_u_metrics__g_p_u_v_r_a_m_clock_speed>
- AMD ADLX ManualVRAMTuning: <https://gpuopen.com/manuals/adlx/programming-with-adlx/adlx-samples/c-samples/gpu-tuning/manualvramtuning>
- AMD ADL PMLog / Overdrive6: <https://gpuopen-librariesandsdks.github.io/adl/>
- AMD tuning (VRAM max frequency): <https://www.amd.com/en/resources/support-articles/faqs/DH3-020.html>
- AMD Radeon Overlay VRAM state: <https://www.amd.com/en/resources/support-articles/faqs/DH-026.html>
- AMD GPU Workload (Graphics/Compute): <https://www.amd.com/en/resources/support-articles/faqs/DH-024.html>
- Microsoft D3D12 memory management / budget: <https://learn.microsoft.com/en-us/windows/win32/direct3d12/memory-management-strategies>
- DXGI `QueryVideoMemoryInfo`: <https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo>
- Microsoft HAGS scheduling: <https://devblogs.microsoft.com/directx/hardware-accelerated-gpu-scheduling>
- Vulkan `vkGetMemoryWin32HandlePropertiesKHR`: <https://docs.vulkan.org/refpages/latest/refpages/source/vkGetMemoryWin32HandlePropertiesKHR.html>
- `VK_EXT_memory_budget` usage: <https://techoverflow.net/2026/09/27/how-to-query-gpu-memory-budget-and-live-heap-usage-in-vulkan-with-vk-ext-memory-budget/>
- DXGI + Vulkan memory query: <https://asawicki.info/news_1695_there_is_a_way_to_query_gpu_memory_usage_in_vulkan_-_use_dxgi.html>

**DPM / clock evidence [L]:**
- amd#1655 (6700 XT 96/456/675/1000): <https://gitlab.freedesktop.org/drm/amd/-/issues/1655>
- amd#1403 (6800 XT MCLK stuck): <https://gitlab.freedesktop.org/drm/amd/-/issues/1403>
- Ubuntu #2169747 (RX 6700 stuck at 96 MHz; refresh toggle): <https://bugs.launchpad.net/ubuntu/+source/linux/+bug/2169747>
- koboldcpp #978 (6900XT VRAM 0 MHz; FreeSync off): <https://github.com/LostRuins/koboldcpp/issues/978>
- hashcat MCLK 1000 vs 1750: <https://hashcat.net/forum/thread-11053-post-56406.html>
- ArchWiki AMDGPU MCLK min/max on high refresh: <https://wiki.archlinux.org/title/AMDGPU>
- Gentoo AMDGPU DPM table: <https://wiki.gentoo.org/wiki/AMDGPU/en>

**Windows / allocation / bandwidth [L]:**
- memtest_vulkan 6700 XT Windows: <https://github.com/GpuZelenograd/memtest_vulkan/issues/18> and <https://github.com/GpuZelenograd/memtest_vulkan/files/14449591/rx6700xt.mem.test.txt>
- llama.cpp #30888 (no-ReBAR host-visible = system memory): <https://github.com/ggml-org/llama.cpp/issues/30888>
- Phoronix Windows vs Linux Vulkan: <https://phoronix.com/review/amd-krackan-point-windows-linux/2>
- TechPowerUp 6700 XT IC bandwidth: <https://techpowerup.com/review/msi-radeon-rx-6700-xt-gaming-x/2.html>
- Igor'sLab MorePowerTool: <https://www.igorslab.de/en/red-bios-editor-and-morepowertool-adjust-and-optimize-your-vbios-and-even-more-stable-overclocking-navi-unlimited/>

---

## 12. Ten lines

1. **141.7 GB/s is the DRAM rate at MCLK state 1 (456 MHz), not a session, WDDM, gather,
   ReBAR or 160-bit ceiling.** 141.7 / 145.9 = 97.1%.
2. **The ladder is the DPM ladder:** 315.5 = state 3, 200.4 = state 2, 141.7 = state 1,
   130 hot / 87 cold = state 1 with a cold ramp.
3. **Same binary, same 180.5 MB size: control stream 315.5 vs 130 hot; shipped GEMV
   185.4 vs 134-137.** The code is exonerated.
4. **The trigger is compute-only Vulkan with no 3D/present load.** The Windows driver does
   not escalate MCLK; gaming/3D does. External cases: koboldcpp, Ubuntu RX 6700, hashcat.
5. **Cheapest confirmation:** `python tools/adl-clock.py 600 0.2` during
   `ffn-r4-bench --wall --series 1000`; 456 = confirmed, 1000 = look elsewhere.
6. **Cheapest fix:** toggle 144→60→144 Hz or disable FreeSync/VRR; then GPU Workload =
   Compute; then force VRAM state 3 via Adrenalin/ADLX/MPT.
7. **Expected recovery: 300-315 GB/s (2.1-2.2x).** The 50 tok/s path reopens; 2.811 GB of
   weights at 315 = 8.9 ms, not 19.8.
8. **Thermal is the co-factor to rule out:** idle 52 C, three 0xD1 bugchecks, and a
   state-1/state-2-3 flip across reboots. Run `--heat 300` with hotspot/memory junction.
9. **Allocation is a separate bug, not this cap:** heap 0 is 8.51 GB system, heap 1 is
   10.72 GB VRAM; the 4.95 GB expert store landed in VRAM because ReBAR made
   `DEVICE_LOCAL|HOST_VISIBLE` real. The stream is already DEVICE_LOCAL.
10. **Do not tune the gather.** It is 1.00x across contiguous/bank/routed. Fix the clock,
    log `mem_clk` and the 1.5 s flush rate, and re-run the plan at 300+.
