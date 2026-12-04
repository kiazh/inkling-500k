# Methodology sweep 4: 729 new sources, the verify pass and the KV cell

Status: 2026-12-03. Raw harvest: `results/raw/research/sweep4.jsonl` - **714 new arXiv
records from 62 queries (0 rate-limited) + 15 non-arXiv** (7 HF models, 7 GitHub repos,
1 systems blog), deduped by arXiv base id against the 499 ids already in
`sweep3.jsonl` / `papers-deep.jsonl` / `fulltext-deep.jsonl` / `corpus.jsonl`.
`results/raw/research/sweep4.log` keeps the per-query new counts. Every record keeps its
query and abstract, so the ranking is auditable.

Labels: **[M]** measured (ours, or the source's own measurement, cited as such);
**[P]** projection onto our engine; **[A]** assumption or structural argument.

## Three findings that change this round

1. **Our exact model is in the literature twice.** `2611.29092` runs Inkling-2-Mini
   (26.4B looped MoE, 48 logical visits, 1M native context) at 13.81 tok/s at 512K on a
   150 GB/s Apple M6 with a **2.0625-bit KV cache**; `megakernel-zoo` runs the same
   checkpoint on one B200 with **exact speculative decoding on the checkpoint's own MTP
   head** at 1.26 ms/token. Both are measurements on the identical architecture, not
   analogues. I checked our GGUF metadata: `rope.dimension_count=0` (**NoPE**),
   `attention.sliding_window=1024`, `relative_length=16` / `relative_extent=1024`,
   24 layers with `loop.start=6 loop.end=18 loop.count=3` -> **48 visits**,
   8 KV heads x 128 dims, vocab 201024 [M, local GGUF]. The paper's structural premises
   are true of our model.
2. **The checkpoint ships an MTP draft head.** `thinkingmachines/Inkling-2-Mini` lists
   `mtp.safetensors` separately from the main safetensors [M, HF API 2026-12-03], and
   two independent packages ship it (`Lottolabs/...-P150`, `megakernel-zoo` track C).
   Acceptance no longer has to depend on the DFlash2 vendor number or on training: the
   native head exists and has been shown to give **greedy tokens bit-identical to
   one-token-per-step decoding** [M, megakernel-zoo README].
3. **The KV cell can be 70 B/key with no calibration.** SRFT (orthonormal, data-oblivious)
   + per-coordinate Lloyd-Max is 2.0625 bits/coordinate, which is 66 B codes + 4 B norms
   per key/head = **70 B vs our 160 B**. The paper's own packing (4.37 GiB at 1M, 8 visits
   x 8 heads) is 69.9 B/key/head - it matches the arithmetic [M, paper + arithmetic].
   Critically it needs **no per-slot query dump**, which is exactly what blocks V40 today
   ("only layer 5 has a query dump", `docs/plan-50.md`).

## Port order (what gets tested next)

### P1 - SRFT 2-bit KV (`2611.29092`) -> the 5.12 GB KV term

Mechanism: SRFT along the head dimension (orthonormal, so q.k is preserved exactly),
then per-coordinate Lloyd-Max at 2.000 bit V / 2.125 bit K, a 256-entry half4 LUT, block-8
lazy exp2 rescaling, and the far prefix `[0, N-1024)` merged with the exact local window +
learned sink through online log-sum-exp. Compress only the global visits; the SWA visits
stay exact.

Why it fits: the paper's three premises are our measured architecture (NoPE, 1024 banded
bias with a zero tail, unit-RMS V) [M, GGUF + paper]. Its reported quality on our model is
dPPL **+0.130** at 2.06 bits and **3/3 exact 7-digit passkey at 8K/16K/32K**, with
**3.06-bit lossless** [M, paper]. Our 2-bit and 3-bit scalar attempts failed at 23.6% /
12.2% output error, but those were block-scalar q2/q3 on the raw basis; this is a different
construction (orthonormal transform + Lloyd-Max + exact window merge), so it reopens only
through the dump gate below.

Arithmetic: 8 global visits x 8 KV heads x 500,000 keys x 70 B = **2.24 GB**, from 5.12 GB
[M bytes, P after pack]. Saving **2.88 GB = 18.8 ms at 153 GB/s**, taking the 8.70 GB token
to ~5.8 GB / **~38 ms / 26 tok/s** [P, other terms fixed]. In the k=4 pass the KV per token
goes 1.17 -> 0.51 GB [P].

Experiment, in order:
1. `scripts/kwriter_probe.py --arm srft` (new arm; the harness already scores identity,
   WHT, K-PCA, whitening, OSCAR, metric, GOR on `results/raw/kv16-16k/dump`, layer 5,
   16,160 keys x 8 heads). Add SRFT + per-coordinate Lloyd-Max at 2.125 bit K. **Gate:
   K-only mean/p99/worst no worse than the probe's own q4 blk32 control (4.338% mean,
   72 B), cos >= 0.999**, and the same arm must beat WHT on the decision margin (the WHT
   negative was margin, not MSE).
2. V side at 2.000 bit on the same dump (`--stage dec`), joint cell. **Gate: joint
   <= 12.46 p99 and <= 42.99 worst** (the standing 97 B cell gate).
3. New shader `attn_fast_srft.comp` (copy `attn_fast.comp`, add the 256-entry half4 LUT and
   block-8 lazy exp2; query-side SRFT folded into the q projection). **Gate: <= 70 B/key,
   cos >= 0.99999, 16K QA >= 9/10, then 500K 10Q >= 5/10** (q4 is 6/10; a 2-point drop is
   the stop rule).

### P2 - Native MTP head + exact verify (`megakernel-zoo` track C, `2611.37561` DMTP) -> the acceptance term

Mechanism: the checkpoint's own MTP head drafts the first token of each block; a parallel
block drafter fills the rest; the target verifies in one pass. megakernel-zoo runs the
draft **inside the same persistent kernel** as the verify, one sequence, 1.26 ms/token on
B200 (0.80 ms natural text), and its greedy tokens equal its own step-by-step tokens on
every test [M, README]. DMTP independently reports **+35.6% accepted length over DFlash2**
on long-context workloads by conditioning the block on the MTP first token [M, abstract].

Why it fits: our stub is 1.46 tokens/pass and the k=4 gate needs 2.59; DFlash2's 2.59 is a
vendor number we have never reproduced. The native head is a second, independent acceptance
source, and it is already exact.

Experiment, in order:
1. CPU/network only: fetch `mtp.safetensors` from `thinkingmachines/Inkling-2-Mini`
   (`hf download`), convert to the engine's tensor naming with `scripts/gguf_splice.py` /
   `scripts/gguf_inventory.py`, and check the tensor shapes against `config.json`.
2. `scripts/mtp_accept.py` (new): replay the captured hidden taps through the MTP head and
   score prefix acceptance at k=4 on 32 prompts against the true greedy continuation
   (`scripts/spec-accept.py` already has the oracle harness). **Gate: >= 2.59 tokens/pass
   and 0/256 argmax mismatches vs m=1.**
3. Only if (2) passes: put the draft inside the k=4 pass. **Gate: pass <= 52 ms.**

Note: this is the cheapest high-information experiment on the 50 path. It needs one GPU
forward for the taps, so it queues behind the card; steps 1 and the harness are CPU-only.

### P3 - CodeGEMM Psumbook (`2512.17970`) -> the 90.8 GB/s weight path

Mechanism: replace per-element dequantization with a **Psumbook** of precomputed inner
products between centroids and the activation block. The weight stream becomes pure code
indices; each code gathers a partial sum instead of reconstructing a float and issuing an
FMA. The x read is folded into the Psumbook build once per block, so the dependent
x-address chain that bounds our kernel disappears from the inner loop. Reported 1.83x (8B)
and 8.93x (70B) over codebook dequant at 2 bit at comparable accuracy [M, paper].

Why it fits: our real bank is **x-address-bound** - x-collapse 172.1 vs 21.9 GB/s, shared-x
190.2 vs our R1 90.8 [M, wake 7]. If the Psumbook removes the per-element x dependency the
same bytes should stream nearer the shared-x rate.

Arithmetic: weights 2.811 GB/token at 90.8 GB/s = 31.0 ms; at 140 = 20.1 ms; at 190 =
14.8 ms [P]. A 140 GB/s R1 saves **~11 ms/token**.

Experiment: new shader `rust-engine/shaders/gemv_psum.comp` (for the IQ2_XXS grid: build
Psum[grid][32] f16 in LDS per 32-lane block; 256x32x2 B = 16 KiB, inside the 64 KiB LDS
budget), wired as a new arm of `rust-engine/src/bin/wpath-probe.rs` on the **L68 real
bank, verified cold** (write flush, the method that exposed the 250 GB/s artifact).
**Gate: cold R1 >= 140 GB/s, cos >= 0.99999 vs the dequant path, and the 312/312 row
agreement used for P3.**

## The table (ranked; mechanism -> our term -> verdict)

| id | method | mechanism (as reported) | our term | verdict / gate |
|---|---|---|---|---|
| 2611.29092 | SRFT 2-bit KV for looped MoE | orthonormal SRFT + Lloyd-Max 2.000/2.125 bit, exact window+sink merge, LUT decode; 13.81 tok/s @512K on 150 GB/s | KV 5.12 GB | **P1 port**; dump gate then 16K QA |
| megakernel-zoo | track C: MTP draft inside one persistent kernel | exact greedy spec on Inkling-2-Mini, 1.26 ms/token B200 | acceptance 1.46 / pass 297.6 ms | **P2 port**; >=2.59 tok/pass, 0/256 |
| 2512.17970 | CodeGEMM Psumbook | gather centroid.activation sums, no per-element dequant | weight 90.8 GB/s | **P3 port**; cold R1 >= 140 |
| 2611.04137 | LoopKV | per-(loop,layer) cell 4/2-bit or reuse final loop; gated low-bit fetch | KV 5.12 GB, loop axis | probe: per-cell damage profile; our uniform sharing was +6.26% PPL |
| 2611.26857 | CarrierKV | subtract the RoPE-rotated positional carrier before low-bit quant | K 2-bit writer | probe: carrier removal on the K dump; Hadamard alone made 32K RULER worse (92.6->57.7) |
| 2611.39144 | ZenMargin | 4-bit retrieval fails at narrow score margins with correlated key-direction error; fixed in 4-bit | 500K flat softmax, 42% rows < 1 q4 error | probe: score-error correlation on the dump |
| 2611.03992 | FlagRot | rotate each 32-channel piece only if calibrated attention error falls | WHT negative | probe: per-piece decision, margin gate |
| 2611.10511 | CALFA-KV | joint key centre + radial norm + codebooks fit to projected attention output, Fisher anchors | K9 unweighted calibration (62% layer-5) | probe: replace K9C2 fit |
| 2605.02905 | eOptShrinkQ | optimal singular shrinkage for shared context + TurboQuant residual | K9 base/residual split | probe: shrinkage vs PCA truncation |
| 2612.02036 | SealKV | trellis-coded sealed blocks, subtractable per-channel offset, fused dequant-attention | K/V codec, 2-bit | catalogue: trellis encoder is CPU-heavy; revisit if SRFT fails |
| 2609.04244 | MonoMoE | weight-major persistent megakernel; token tile on N dim; CTAs over expert tiles | 2,504 dispatch / 107 ms serialization | mechanism for P2's pass; gate <=800 dispatch |
| 2609.35188 | MTP performance study | 1.91-2.19x, median accept 2.37-2.595, 56-78% fewer graph execs; MTP GEMM not faster than GEMV | our 6.7x pass | evidence: the pass is amortization, not a faster kernel |
| 2609.37532 | DScale | dynamic verify length + fixed-address workspace + captured-graph reuse | 107 ms serialization | port after P2; gate: one graph, variable prefix |
| 2611.04055 | HybridSpec | verify length from draft acceptance + measured latency; stop at first router | k=4 gate | port after P2; gate: k=2/3 vs k=4 tok/s |
| 2611.37561 | DMTP | native MTP first token + parallel block draft; +35.6% accepted length vs DFlash2 | acceptance | part of P2 |
| 2611.31638 | Wavefront | low-rank base + parallel Jacobi correction in the drafter; single CUDA graph | drafter selector readout | probe: factor the 2x201024x256 codebook |
| 2611.09825 | BitDecoding-FP4 | dual-residual query quant, underflow-aware prob scaling, transposed softmax | KV decode kernel | no FP4 on RDNA2; only transposed softmax + fused prob quant port |
| 2611.01022 | Jet-QSparse | 4-bit storage, dense scan, 128-token blocks, FP16 V aggregation | V precision | supports "V matters more than K"; catalogue |
| 2608.04074 | Spend Bits Where Queries Look | closed-form optimal non-orthogonal key transform for attention-product distortion | K writer | probe after SRFT: stronger than WHT but calibration-based |
| 2610.09827 | Dual-QK | paired non-orthogonal q/k transforms, key whitening + query-aligned basis | K 2-bit + channel pruning | catalogue: pruning axis we do not use |
| 2607.06523 | DepthWeave-KV | cross-layer low-rank bases + token residuals | KV bytes (new axis) | probe: cross-layer, we only tried cross-pass |
| 2610.03135 | Page-EntroKV | GQA-aware eviction; per-head union inflates by group ratio | selector at 3 Q heads/KV head | explains union inflation; catalogue |
| 2611.28522 | DisSparse | top-p per head/layer instead of fixed top-k | union fraction | catalogue: speed-negative until the read kernel closes |
| 2610.38981 | Spec decode on sparse MoE | routing overlap + L2 cuts unique experts; IPF predicts within 4% | expert union | evidence: sizes the union, does not beat it |
| 2607.07144 | Fractal KV archives | lossless symbol archive, O(1) random access; K 4x more damaging than V | KV storage | catalogue: key/value asymmetry supports V40 |
| 2611.08363 | StrataFlux | selective precision streaming from host/SSD, reused across steps | 2.811 GB weights | catalogue: our PCIe is 16 GB/s, not a precision source |
| 2611.11533 | Ostinato | static cross-layer GPU expert pool, 85% of routes resident | expert placement | catalogue: our experts are already pinned |
| 2605.11581 | Ada-MK | DAG-search megakernel; launch overhead 14.6% of e2e | 84.1 us/dispatch | evidence for P2; no port (CUDA-specific) |
| 2611.40469 | KVSeal | lossless compressed KV serving | KV bytes | catalogue (abstract only; access path next round) |
| 2610.38210 | GAAC | lossless BF16-exponent KV codec | KV bytes | closed for q4 codes: no exponent redundancy left |
| 2610.33719 | ZipFusion | fuse lossless KV decompression with attention | KV decode | catalogue |
| 2603.01399 | Quasar | quantize the verification pass to halve traffic | verify bytes | **closed**: weights already 2.06 bpw |
| 2607.21535 | Windowed-MTP | draft-only SWA+sink, training-free 1.28-1.44x | draft KV tax | **closed by design**: our draft is already SWA-2048 ring |
| 2611.39543 | SplitVerify | split verification attention CPU/GPU; CPU reads KV 6-12x faster than PCIe | 5.12 GB KV | **closed for now**: KV is device-resident; the host path is 16 GB/s |
| 2512.22219 | MPK | compile the model into one persistent megakernel | dispatch | already in sweep3; the repo is P2's implementation path |

## What is explicitly closed (do not re-run)

Attention Matching, Quest page selection, fixed WHT, P3 seq GEMV, the 32K head candidate
list, 2-bit and 3-bit block-scalar KV, KVQuant/KIVI per-channel, uniform cross-pass KV
sharing (+6.26% PPL), and the padded 80 B weight bank. Each has a measured negative in
`docs/plan-50.md` or the log. This sweep adds four more closures: SplitVerify (device
residency), Windowed-MTP (already our design), Quasar (no bits left to halve), and GAAC
(no exponent redundancy in q4 codes).

## What this sweep does not change

The 50 equation is still `tok/s = 320 * eff / bytes`. P1 moves the largest byte term
(5.12 -> 2.24 GB) and is the only port that changes the shipping token this week; P3 moves
the weight rate; P2 is the only port that changes the acceptance denominator. None of them
substitutes for the other two: at 2.24 GB KV + 2.81 GB weights the token is ~5.8 GB, i.e.
38 ms at 153 GB/s = 26 tok/s [P], and 50 still needs either the k=4 amortization (P2) or a
higher effective rate.

## Next round's queries

`all:"NoPE" AND all:"long context"`, `all:"Lloyd-Max" AND all:"KV cache"`,
`all:"SRFT" AND all:quantization`, `all:"trellis-coded quantization" AND all:"KV cache"`,
`all:"per-loop" AND all:inference`, `all:"loop transformer" AND all:cache`,
`all:"multi-token prediction" AND all:"draft head"`,
`all:"verify length" AND all:speculative`, `all:"codebook" AND all:GEMV`,
`all:"persistent kernel" AND all:"mixture of experts"`,
`all:"memory-level parallelism" AND all:GEMV`, `all:"positional carrier"`,
`all:"attention margin" AND all:quantization`, `all:"sealed block" AND all:quantization`.

Also to fetch: `2611.40469` full text (KVSeal), the SRFT paper's kernel section (LUT
layout), and `megakernel-zoo`'s `runs/s18-mini-b200-c4` engine source for the track-C
draft/verify contract.
