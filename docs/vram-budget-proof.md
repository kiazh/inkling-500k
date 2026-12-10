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
