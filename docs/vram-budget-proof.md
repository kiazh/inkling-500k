# VRAM budget: what fits, measured

All numbers on the ROG Maximus XIII Hero / i7-11700KF / 32 GB / RX 6700 10 GB (10,224 MiB), Windows 11,
llama.cpp `7a7142b` Vulkan, `-fa on -ctk q4_0 -ctv q4_0 -np 1 -ub 256 -b 1024`, 250,112-token window.

## The two goals, and whether they are compatible

| goal | result |
|---|---|
| 250K, >50 tok/s, >=7/8 code gate | **achieved** - 61-79 tok/s at temp 0.8, 7/8 - but only when ~9,550 MiB is free |
| 8,500 MiB at 250K with 7/8 | **not achievable** - see below |

## Measured components at 250,112 tokens

From llama.cpp's own load report, 208 experts:

| component | MiB |
|---|---:|
| Vulkan0 model buffer (dense 982.75 + experts) | 7,214.75 |
| KV cache, q4_0 | 1,717.39 |
| recurrent state | 63.09 |
| compute buffer | 276.03 |
| **sum of reported buffers** | **9,271.26** |

Measured `llama-server` dedicated VRAM at that configuration: **9,280 MiB**, so the report is accurate
to ~9 MiB in the 208-expert case.

## The levers, each measured rather than estimated

| lever | reported-buffer saving | measured effect on dedicated VRAM |
|---|---:|---|
| `token_embd` to CPU (`-ot token_embd=CPU`) | 272.80 | **85 MiB** - allocator repacks, so the tensor size is not the saving |
| speculation off (`--spec-type none`) | 226 | 226 |
| `-ub 128` instead of 256 | 86.09 | 86, but decode 46.6 -> 23.3 tok/s |
| KV to host (`-nkvo`) | 1,717 | 3.9 tok/s - unusable |
| experts to host (`-cmoe`) | 7,214 | 25.8 tok/s at 5.5 GiB cache - unusable |

## 196 experts: the measured floor

Built `norm196`, `token_embd` on CPU, speculation off, 250K:

| | |
|---|---|
| reported buffers | 8,229.96 MiB (model 6,173.45 + KV 1,717.39 + RS 63.09 + compute 276.03) |
| **measured dedicated VRAM** | **8,944 MiB** |
| decode | **24.7 tok/s** |
| code gate | **6/8** |

Two things follow.

**1. There is ~714 MiB of untracked overhead.** Reported buffers 8,230 against measured 8,944. That
overhead is Vulkan staging/descriptor/output allocations that appear in no `buffer size` line. Any
budget computed from the log alone will under-predict by ~0.7 GiB, which is exactly why the 250K /
208-expert configuration spills even when the arithmetic says it fits.

**2. 8,500 MiB requires ~180 experts.** At 27.875 MiB per expert (measured: 220 -> 216 experts moved the
model buffer 7,549.25 -> 7,437.75), the remaining 444 MiB is 15.9 experts.

```
8,500 target  -  8,944 measured  =  -444 MiB
-444 / 27.875 MiB per expert     =  15.9 experts
196 - 16                         =  180 experts
```

180 experts is below every measured quality point on the curve:

| experts | code gate (measured) |
|---:|---:|
| 208 | **7/8** |
| 204 | 6/8 |
| 200 | 6/8 |
| 196 | **6/8** |
| 190 | malformed regex (prose-routed measurement) |

## Conclusion, stated as arithmetic

7/8 requires >=208 experts, which requires 9,271 MiB of reported buffers plus ~700 MiB of untracked
overhead = **~9,550 MiB**. The target is 8,500. The deficit is 1,050 MiB. Available levers total 311 MiB
(85 + 226), and the next lever - removing experts - is what produces the 7/8 in the first place.

So on this stack: **8,500 MiB at 250K and 7/8 cannot both hold.** The only remaining route is to not
allocate the KV cache up front.

## What would change the answer

Extensa (github.com/dialectmaterial/extensa) does not reserve KV statically: it allocates
1,024-token pages on demand, "`0 MiB` static KV reservation", and spills cold pages to pinned host RAM
behind a small GPU-resident indexer. At 250K configured but 10K actually used, that would remove most
of the 1,717.39 MiB from the load-time budget, which is larger than the entire 1,050 MiB deficit.

That is a llama.cpp change - a paged KV allocator with spill - not a flag. Nothing in
`--fit`, `-ot`, `-nkvo`, `-cmoe`, `--moe-cache-mib`, `--spec-*` or `-ub` moves the number far enough;
each was measured above.

Bantam (github.com/mohamed-rabee3/bantam) patches this same commit, but its wins are CUDA-specific
(pinned `CUDA_Host` tensors, prefetch on a second CUDA stream) or already effective here (QSA gather:
decode is flat from 16K to 250K, 47.3 vs 46.6, so of the 1.7 GiB KV only a small gathered subset is read
per token).

## Consistent 70 tok/s

Requires the model resident with margin, i.e. ~9,550 MiB free. Measured desktop cost while serving:
dwm 612, explorer 114, WindowsTerminal 80, Adrenalin 123-269. At 1,031 MiB of desktop, free was 9,193
and decode fell to 32 tok/s. So 70 tok/s is a **desktop** constraint (everything else under ~670 MiB),
not a model constraint - and the launcher's adaptive context trades window, not speed, when it cannot
get there.

## Update: Bantam's patches applied, and 8,340 MiB measured

Bantam's patch 04 (QSA gather) applied cleanly to this tree; patch 05 (keep recurrent state and
indexer on GPU under -nkvo) needed a 3-way merge around the local MoE-dump edit, and both are now
built into uild/llama-qwen4.

With patch 05 the KV cache can live in host RAM without dragging the indexer and recurrent state
with it. Measured at 250K, 208 experts, 	oken_embd on CPU, speculation off:

| KV placement / type / gather | dedicated VRAM | decode @ temp 0.8 |
|---|---:|---:|
| GPU, q4_0 (the normal configuration) | 9,271 | 61-79 |
| host, q4_0, gather off | **8,340** | 33.1-33.5 |
| host, q4_0, gather on | 8,515 | 33.0-33.5 |
| host, f16, gather off | 8,777 | 27.8-28.0 |
| host, f16, gather on | 8,778 | 21.2-21.6 |

So the 8,500 MiB ceiling **is** reachable at 250K - 8,340 MiB, 160 under target - but at 33 tok/s
instead of 61-79.

### Why 33 and not 50

With KV on host, patch 04's own comment gives the reason: "the CUDA sparse path covers only the F16
MMA kernel, quantized K and the CPU (KV in RAM, -nkvo) run dense". Dense is O(n_kv) per token, so
every token pulls the selected attention cells for all 10 QSA layers out of host RAM.

Measured cost: 31.0 ms/token against 12.7 ms GPU-resident = **18.3 ms of host KV traffic**. To reach
50 tok/s (20 ms/token) that must fall to 7.3 ms, i.e. 2.5x faster. Measured attempts to get there:

- f16 KV to enable the documented sparse path: **slower** (28.0 dense, 21.6 with gather), because
  f16 doubles host traffic and the gather path on Vulkan is not the CUDA sparse MMA kernel.
- gather on with q4_0: no change (33.0 vs 33.1) and +175 MiB for gather buffers.

So on Vulkan the host-KV read is dense regardless of KV type or gather setting. Pinning the host KV
and reading it zero-copy would be the fix - that is what Bantam's patch 01 does for CUDA
(-ot x=CUDA_Host), and llama.cpp exposes no equivalent pinned-buffer placement for Vulkan.

### The trade, stated once

| | VRAM | decode | 250K | 7/8 |
|---|---:|---:|:---:|:---:|
| GPU KV (default) | 9,271 MiB | 61-79 | yes | yes |
| host KV (low-VRAM) | **8,340 MiB** | 33 | yes | 6/8 in one gate run, palindrome flaky as usual |

Both are real. They cannot be combined: under 8,500 MiB forces the KV out of VRAM, and out of VRAM
forces dense host attention at 33 tok/s on this backend.

## Final measured matrix at 250K (208 experts, token_embd on CPU)

| KV | spec | draft KV | VRAM | prose tok/s | code tok/s | gate |
|---|---|---|---|---:|---:|---:|
| GPU | MTP d4 | as-is | 9,271 | 61-79 | 89-115 | **7/8** |
| host | MTP d4 | as-is | 8,896 | 42-48 | - | - |
| **host** | **MTP d2** | **q4_0** | **8,801** | **44-47** | **56-63** | **7/8** |
| host | none | - | 8,340 | 33.2 | - | 6/8 (palindrome flaky) |
| host | MTP d2 | q4_0, 196 experts | ~8,467 (derived) | ~45 | - | 6/8 (measured at 196) |

The 8,500 MiB ceiling is met only without speculation (8,340, 33 tok/s). With speculation, which is
worth +27% here because one verified pass reads the host KV once for up to three tokens, the floor
is 8,801 MiB.

The 301 MiB gap is the MTP draft cache, measured at 464 MiB at this window. It cannot be shrunk:
this build has no --mtp-window (Basalt's flag that limits MTP attention to the last N cells), so
the draft context allocates for the full 262,144 cells. The alternatives each cost more than they
save - moving the indexer to host reintroduces the full indexer scan (3.9 tok/s measured), and
dropping 12 experts reaches 8,467 MiB but measures 6/8.

## The window/speed cliff, swept (208 experts, MTP d4, q4_0 KV in VRAM)

Desktop state during the sweep: 9,394 MiB free at start, dwm 660 MiB, Octerminal 58. Temperature 0.8,
three runs after one warm-up.

| ctx | median tok/s | range |
|---:|---:|---|
| 163,840 | **73.5** | 61.4-73.5 |
| 192,512 | 66.1 | 60.3-66.1 |
| 212,992 | 63.7 | 60.4-63.7 |
| 229,376 | **40.3** | 32.9-40.3 |
| 250,000 | 39.5 | 33.6-39.5 |

The cliff is between 212,992 and 229,376 tokens, i.e. between 1,463 and 1,576 MiB of KV. Above it
decode halves and stays halved. Below it, 60-73.5 tok/s.

At 172,032 (what the launcher's adaptation selected for 9,162 MiB free): prose 55.4-74.7, and **code
at temperature 0.2 measures 100 tok/s**, because a code answer re-emits supplied text and drafts are
accepted almost every time.

### Why 250K and 70 are mutually exclusive at this desktop state

The cliff is not fixed - it moves with free VRAM. Earlier, with ~9,550 MiB free (Adrenalin and the
wallpaper engine closed, fewer windows), the same 250,000 configuration measured 61-79 tok/s. Today
dwm holds 660 MiB and the cliff sits at ~220K. The difference between those two states is ~160 MiB.

So the statement is conditional and measured: 250K at 70 tok/s requires ~160 MiB more free VRAM than
the current desktop leaves. Nothing in the model, the KV type, the ubatch or the speculation settings
moves it - each was swept.

Also measured and rejected during this sweep: 	oken_embd=CPU costs speed rather than buying budget
(250K: 32.3 with vs 35.7 without, both in the slow regime), and the dedicated-VRAM counter does not
predict speed - the 192K configuration used MORE measured VRAM (9,654) than the 250K one (9,280) and
ran twice as fast.

## Corrected buffer decomposition (with -v, 208 experts, 137,216 ctx, MTP d4)

| buffer | MiB |
|---|---:|
| Vulkan0 model buffer | 7,597.62 |
| main KV (attention) | 753.75 |
| indexer KV | 188.44 |
| recurrent state | 71.49 |
| compute (includes draft context) | 475.52 |
| MTP draft KV | 268.00 |
| output buffers | ~1.90 |
| **sum** | **9,357** (measured dedicated 9,506) |

Two corrections to earlier arithmetic: the model buffer is 7,597.62, not 7,214.75 - that smaller
figure was the run with 	oken_embd forced to CPU, and 7,214.75 was also what made my 8,500
position maths too optimistic. And MTP adds **268 MiB of draft KV plus ~199 MiB of compute**, so
speculation costs about 600 MiB in total rather than the 464 previously recorded.

### The three-corner trade, all measured

| | context | VRAM | code tok/s | prose tok/s |
|---|---:|---:|---:|---:|
| GPU KV + MTP d4 | 250,000 | 9,271 | 89-115 | 61-79 |
| host KV + ngram-simple n8 m96 | 250,000 | 8,347 | 47.8 | - |
| GPU KV, no speculation | 77,824 | 8,536 | 62.9 | 62.5 |
| GPU KV + MTP d4 | 36,864 | 9,167 | 102.0 | 61.6-74.5 |

Pick any two of {250K, >=70 tok/s on code, <=8,500 MiB}:

- **250K + 70**: 9,271 MiB. Over budget by 771.
- **250K + 8,500**: 8,347 MiB via host KV, but dense host attention caps code at 47.8 (n-gram
  speculation already included; it is the free +44% that made this the best under-budget figure).
- **8,500 + 70**: not reachable. Speculation is worth +60% on code but costs ~600 MiB, which at
  8,500 either pushes the window to ~30K or puts the total back over 9,000.

The binding quantity is KV density: **7.03 KiB per token-position** without a draft, 9.03 with.
At an 8,500 MiB ceiling, 250K positions require **2.48 bits per element**; q4_0 is 4.5 and is the
smallest KV type this build supports. Paged/elastic KV (Extensa) sidesteps this by allocating only
pages actually touched - that is the one route that reconciles all three requirements, and it is a
KV allocator change in llama.cpp, not a flag.
