# Inkling 2 Mini at 500,000 tokens on one RX 6700 (10 GB VRAM / 16 GB RAM)

A from-scratch Rust + Vulkan inference engine for Thinking Machines' **Inkling 2 Mini**
(26B MoE, 128 experts, 24 blocks in a 3-pass loop), built to answer questions about a
half-million-token document on a single consumer GPU.

**Status 2026-12-03.** The 500K run works. Decode is **56-57 ms = 17.0 tok/s** at 500K
(pre-patch-B measurement), and **45 ms = 21.0 tok/s at 128K with 9/10 QA** - the best
measured quality/speed point, with `INKLING_SWA_LEGACY=1 INKLING_FAST_FFNCTRL=1 --fused`.
50 tok/s is not reached, but it now has a measured plan instead of a hope (below).

| | Measured |
|---|---|
| **500K decode** | **56-57 ms p50 = 17.0 tok/s**, 8.70 GB/token, 152 GB/s (pre-patch-B) |
| **128K decode** | **45 ms = 21.0 tok/s**, TTFT 1.8 s, **QA 9/10** (legacy SWA + fast ctrl + fused; the `attn_window` default is 112 ms) |
| 32K / 64K decode | 102 / 103 ms on the slow `attn_window` path; the same legacy flag applies (projected 46 / 48 ms [P]) |
| **500K prefill** | **9,103 s = 151.7 min, 54.9 tok/s**, 8.63 GB device |
| KV footprint / read per token | 2.62 GB (48 slots, pass-0 sharing) / **5.12 GB read** (8 global visits, 160 B/key) |
| 16K QA (current binaries) | 6-8/10 (the historical 10/10 was a binary that no longer builds) |
| 500K QA | 6/10; audit: 22/24 losses are model-wrong, 2 scorer, **0 truncation** (pre-V40 binary) |
| **Verify pass** | **221.5 ms p50**, 2,504 dispatches, 12.8 GB/pass (3.2 GB/token, already 2.7x shared) |
| **Draft acceptance** | **2.5435 tokens/pass**, k=4, 552 positions / 10 questions |
| Drafter cost | 20.83 ms/propose on GPU (the 0.95 ms byte-floor projection was 22x off) |
| Forward pass vs llama.cpp | 7 / 7 reference lengths match |

**The 50 equation.** `tok/s = A / (pass_ms + draft_ms)` and `pass_ms = pass_bytes / rate`.
Today the verify path is `2.5435 / (221.5 + 20.8) = 10.5 tok/s`. For 50 at 500K:

- **Config A (spends no quality):** q4 bytes **12.8 GB at the 152 GB/s the card already gives
  m=1** = 84 ms, acceptance **4.8**, draft 7 ms -> **52.7 tok/s [A]**.
- **Config B (measured cells):** K9 57 B K + V40 112 B V = **9.5 GB** at 150 GB/s = 63 ms,
  acceptance **4.0**, draft 7 ms -> **57.1 tok/s [A]**.

Four conditions, each with a measured anchor: bytes <=9.5 GB (B only), **rate 58 -> 150 GB/s**,
**acceptance 2.54 -> 4.2**, **draft 20.8 -> 7 ms**. None is claimed until end-to-end.

The engine is complete enough to be wrong in interesting ways, and the numbers below are
separated into what was run, what was projected, and what failed.

---

## What works

**Chunked prefill.** 31 x 16K chunks through a true 48-visit loop (6 prelude + 3x12 core +
6 postlude), SWA ring, global KV sharing (8 -> 4 slots), 48-slot checkpoints. 151.7 minutes
for 499,995 real tokens of War and Peace.

**Decode.** One command buffer per token, two-pass attention (scores -> block stats -> V sum),
graph48 warp GEMVs, a 4-5 GiB hot-expert bank with 97-98% hit rate, GPU-side top-8 routing.

**A persistent server.** Load the checkpoint once (2,621 MB), keep KV resident, answer
questions with **2.1-3.1 s TTFT** instead of re-prefilling for 152 minutes.

**Forward-pass parity with llama.cpp.** Same weights, same ids, same sampler, top-1 token
agrees at 512, 1,023, 1,024, 1,025, 1,088, 1,089 and **4,096** tokens.

**The fast FFN-control path.** `INKLING_FAST_FFNCTRL=1` replaces the 96 row-tiled 64-row
control GEMMs (8.56 ms/token at 6.6 GB/s) with `f32_gemv`: **66 -> 57 ms**, 14.8 -> 16.5
tok/s in the same window. It changes the accumulation order, so the 3-seed 16K QA is 22/30
vs dense 24/30 (-2): it stays opt-in, not the default.

## What does not work yet

**Generation loops after correct retrieval.** At 16K the model retrieves the right fact but
often repeats it for 300 tokens. The QA keyword gate still scores it; a human reading the
transcript does not. Retrieval is fixed; generation is not.

**50 tok/s.** The m=1 token is 56-57 ms and byte-bound at 47.7% of the card's bandwidth
(8.70 GB/token). At 100% of DRAM the current bytes are 27.2 ms = 36.8 tok/s, so m=1 cannot
reach 50 by tuning. The verify path can, and its four conditions are the plan above. The
KV cuts that would pay for it are all measured: SRFT 70 B, TCQ, BMS and 2-bit scalar fail the
output-error gate; block-mean V is 44-52%, sparse V needs 83% of the blocks; per-loop cells
give no discount. The measured survivor is the **V40 output-fitted cell** (6.402/21.02/39.86
at 112 B vs q4 8.143/27.22/41.81 at 144 B) - better on all three terms at 22% fewer bytes.

**The speculative path is not a speedup yet.** The 4-query pass is bit-identical on the
visits measured (layer-5 A/B 0.000e0, 64/64 tokens identical), acceptance is 2.5435
tokens/pass, and the pass is **221.5 ms** - which is 3.9x one m=1 token, because the 4 rows
were never amortized: the pass reads 12.8 GB (3.2 GB/token, 2.7x shared) but at only
**58 GB/s vs the 152 GB/s m=1 gets**, and the two attention kernels spend the fourth row on
serial depth and lost occupancy. At today's numbers it composes to 10.5 tok/s. The row-split
kernels that fix the rate are written and pass the exactness A/B; timing them is blocked on
a single 1.33 GB tail buffer that must be split into 8 x 4-slot slices.

---

## The one-line bug

For weeks every correctness check compared the engine **to itself**: cosine 1.000000000,
zero top-8 mismatches, all visit boundaries passing. All of it green, and the engine was
wrong - K and V were built from the Q-controlled state on **20 of the 48 visits**.

It survived because self-consistency is not correctness. The moment we ran llama.cpp on the
same weights and compared **tokens**, it took one afternoon and one line:

```rust
let js: &[usize] = &[0, 1, 2];   // was &[0] - dispatch all three controls, not just Q
```

The same class of bug appeared four times elsewhere: the prefill GEMM dispatched at **m=1**
on the decode path (q/k/v at 312 us, router at 404 us, ctrl projections at 50-70 us each,
and finally an **8.56 ms/token** ffn control). `docs/m1-audit.md` documents the sweep.

**Every external reference we consulted changed the outcome.** That is the operating rule in
`AGENTS.md`: harvest the method, not the product, and never trust a ceiling measured against
your own code.

---

## Where the time goes

Same-window dense token (66 ms):

| phase | ms |
|---|---:|
| attention (8 global + 40 SWA, score plane) | 24.8 |
| dense / loop (norms, q/k/v/rel/sink/gate, conv, append, O, post-conv, mix, hist) | 20.4 |
| FFN control j=3 (96 row-tiled GEMMs; 57 ms with `INKLING_FAST_FFNCTRL=1`) | 8.6 |
| experts (gate/up, SiTU, down, wsum) | 6.8 |
| router + lookup/gather | 5.1 |
| head | 2.0 |
| copies, fills, submit | 0.5 |

Byte traffic is **8.70 GB/token** (KV 5.12 + weights 2.81 + score plane 0.77) against
320 GB/s of DRAM. At the measured ~113 GB/s effective that is 77 ms in a sustained window;
the 66 ms pair is a cool-window number, which is why every decision uses a same-window pair.

The two honest ceilings: at 100% of DRAM the current bytes are **27.2 ms = 36.8 tok/s**;
with every quality-green cut measured so far (An -0.69 GB, 72 B cell -0.52 GB) it is
**23.4 ms = 42.7 tok/s**, and the score-plane removal is QA-blocked. 50 tok/s requires both
near-perfect bandwidth and a further KV/weight representation change; it is not a tuning gap.

---

## KV research (the part with published numbers)

All measured on the real 16K layer-5 dump (`results/raw/kv16-16k/dump`), error relative to
the engine's own q4 cache (the model's validated reference):

| Result | Value | Status |
|---|---|---|
| Per-head exact V top-25% + tail | **1.27% error @ 44.08% union** | measured; the open cut |
| V top-50% + exact row-sum tail (projected from the frontier) | 3.49 GB with the 72 B cell | **next experiment** |
| pq88w per-key selector | 4.56% @ 20.84%, **81 ms vs 77 ms dense** | rejected: QA 20/30 and slower |
| 3-bit KV (per-block, post-RoPE) | 12.2% end-to-end | rejected |
| 2-bit KV | 23.6% end-to-end | rejected |
| V-mixed 3-bit (K q4 + V 48 B, 120 B) | 7.753% mean, p99 25.6, worst 52.1 | mean wins, tail fails |
| hot/cold (q4 top 10%, 2-bit tail, 72 B) | 9.57% / p99 36.3 / worst 104.8 | fails |
| 2-bit scalar oracle | K 11.67 / V 10.60 / joint 15.8-17% | at the rate-distortion bound |
| KIVI/KVQuant per-channel K | q3 joint 15.9% vs q4 8.1%; q2 outliers joint 11.0% at 117 B | measured, insufficient |
| Quest page-level top-k | 40.8% @ 25% pages | measured, rejected |
| DuoAttention/Razor head split | 21/24 heads carry >=52% remote mass | no heads to split |
| WHT rotation | -33% storage error but QA 6/10 | rejected on QA |
| AM, cross-pass KV, trained VQ, pass elimination | +6.26% PPL / 4/10 / collapse | closed with logs |

The only exact KV cut left is the **72 B cell**: the q4 block stores 8 B/key of padding that
no reader touches. Packing the four f16 scales separately is bit-exact and saves 0.517 GB,
but it changes the append and five readers in one commit.

The 50 tok/s route, if it exists here, is a representation change: **KV-QAT** (train the
cache tolerance into the model; V-only writer map P 0.25-0.35, 3-bit writer P 0.25) or a
true **4-token kernel** for the speculative pass. The V-only top-union is a speed tie, the
2-bit scalar cache is at its rate-distortion bound, and every PTQ/selection cut tested fails
the q4 tail gate. It is not another compression flag.

---

## Research pipeline (papers, models, repos)

`scraper/` is a Scrapy 2.20 project with two spiders:

- `papers` - arXiv, Semantic Scholar, Hugging Face, GitHub; ranked against the binding terms.
- `fulltext` - full arXiv text (or abstract fallback) for a list of IDs.

Run locally (already tested):

```powershell
cd scraper
..\.venv-scraper\Scripts\scrapy.exe crawl papers `
  -a queries="KV cache compression;mixture of experts offloading" -a max_results=30 `
  -O ..\results\raw\research\papers.jsonl
```

The free **Scrapy Cloud** unit is project **887203 "Maki"** (Zyte account, one project).
The MCP can read jobs/items, but the current OAuth token is `zapi:read`, so deploy and
run are 403. The one-time setup is the Scrapy Cloud API key:

```powershell
# ~/.scrapinghub.yml
projects:
  default: 887203
apikey: <Scrapy Cloud API key from app.zyte.com/o/1066898/settings>

cd scraper
..\.venv-scraper\Scripts\shub.exe deploy 887203
```

Then `scrapy_cloud_run_spider(project_id=887203, spider="papers", job_args={...})` works
from the MCP, and job items can be read with `scrapy_cloud_get_job_items`. The Zyte API
fetch tools (`fetch_http`/`extract_*`) need `useZapi`, which this account does not have;
the free benefit is Scrapy Cloud, and the spiders use the public arXiv/S2/HF/GitHub APIs.

The first sweep: 200 metadata records + 13 full texts (KVQuant, KIVI, Quest, H2O, SnapKV,
PyramidKV, RetrievalAttention, DuoAttention, PQCache, CacheGen, ExpertFlow, LLM-in-a-flash,
TurboQuant) in `results/raw/research/`; the distilled verdict is
`docs/methodology-sweep.md`.

---

## Repository

```
rust-engine/src/bin/     prefill-chain, serve-500k, graph48, the analyzers
rust-engine/shaders/     attention, GEMV/GEMM, dequant, control, MoE
scraper/                 Scrapy project for the literature/model/repo sweep
docs/                    every measurement, including the failures
results/raw/             raw logs and CSV behind each number
fixtures/                real 500K prompt, ground-truth Q&A sets
scripts/                 runners, scorers, quantization and verification tooling
```

Start with `docs/MASTER-HANDOFF.md` for the architecture, then:

- `docs/autonomous-log.md` - the running record, including everything that failed
- `docs/plan-50.md` - the 50 tok/s equation, the levers, and the measured ceilings
- `docs/methodology-sweep.md` - what the literature's KV methods do on this model
- `docs/m1-audit.md` - the control/dispatch residue and the exact-fix analysis
- `docs/kv-sparse-engine.md`, `docs/refinekv-port.md` - the selector frontier and its QA
- `docs/weight-path.md`, `docs/flint-lexi-gap.md` - the bandwidth wall and the hardware gap
