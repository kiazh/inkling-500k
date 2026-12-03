# Methodology sweep: the KV methods are measured, and quality pins the cache

Status: 2026-12-04. Harvest: `results/raw/research/corpus.jsonl` (200 records) and
`fulltext.jsonl` (13 papers). Scraper: `scraper/` (Scrapy 2.20), free Scrapy Cloud
project 887203 "Maki". Analyzer: `rust-engine/src/bin/attn-ports.rs`, run on the real
16K layer-5 dump (`results/raw/kv16-16k/dump`).

## Verdict in one paragraph

The two published KV-compression mechanisms that our own analyzer had ported but not
run were run today: **KIVI/KVQuant per-channel Keys** and **Quest page-level top-k**.
Neither survives the quality budget. Per-channel Keys buys only **3-6% relative**
error at equal bits (q3 joint 15.8% vs q4 8.1%), and the KVQuant outlier variant at
q2 reaches **11.0%** joint error at 117 B/key (vs q4 8.1% at 144 B) - a 19% byte cut
for a 35% relative error increase, which is worse than the per-key selector (4.4%)
that already failed the 16K QA (20/30 vs 24/30). Quest's page min/max bound is **40.8%**
at a 25% page read - the 128-dim bound is too loose. The model's q4 cache is the
quality floor, not a starting point to compress further. What remains is the
**bit-exact 72 B cell** (remove 8 B/key of padding, no precision change) and the
efficiency/weight levers below.

## The measured table (16K layer-5 dump, 96 queries, q4 dense reference)

| cache | err mean | cos | bytes/key | vs q4 |
|---|---:|---:|---:|---|
| q4 K blk32 + V blk32 (engine) | **8.139%** | 0.99662 | 144 | - |
| q4 K chan32 + V blk32 | 7.881% | 0.99670 | 144 | -3.2% rel |
| q4 K chan32 + V tok | 7.832% | 0.99602 | 138 | -3.8% rel |
| q3 K blk32 + V blk32 | 16.860% | 0.98552 | 112 | +107% |
| q3 K chan32 + V blk32 | 15.911% | 0.98745 | 112 | +95% |
| q2 K chan32 + 2 outliers asym | **7.724%** (K only) | 0.99431 | 51.2 (K) | K better than q4 |
| q2 K chan32o2a + V tok q4 | **11.005%** | 0.99159 | 117.2 | +35% rel, -19% bytes |
| q2 both sides | 33.6-35.1% | ~0.94 | 74-80 | +313% |

Quest (page min/max, f16 metadata):

| page | frac | err mean | bytes/key |
|---|---:|---:|---:|
| 16 | 0.25 | 40.8% | 16 |
| 32 | 0.25 | 40.8% | 16 |
| 64 | 0.25 | 40.9% | 8 |

Reference: pq88w per-key selector = 4.82% at 23.05% union, and it still failed QA
20/30 vs 24/30. A cache change at 11% error is therefore not a candidate.

## Why the KV methods fail here

- The engine's reference is the **q4 cache**, not f16; the model was validated against
  it. The error metric above is relative to q4, so a new cache's 11% adds on top of
  q4's own 8% vs f16. The QA budget tolerates almost no extra perturbation.
- **Per-channel Keys** (KIVI/KVQuant's main trick) helps 3-6% because this model has
  no RoPE: the per-channel magnitude structure KVQuant exploits is already partly
  captured by the per-block scale. The KVQuant *outlier* trick recovers K-only q2 to
  q4 quality, but the V side must stay q4, so the joint saving is only 19% and the
  joint error is 11%.
- **Quest** selects whole pages by a per-channel min/max bound; with 128 dims the
  bound is too loose and the top pages are the wrong ones (40.8%).
- **DuoAttention/Razor** head split is closed by the repo's own measurement: 21/24
  heads carry >=52% remote mass (`docs/razor-prescreen.md:71-76`), so a window on the
  "streaming" heads would drop most of the attention.

## What is still open (ranked by expected ms)

1. **An weights** - IQ4_XS attention + F16 loop control: 2.81 -> 2.12 GB, 4K PPL
   +0.85% (green). Needs an IQ4_XS general mat + F16 mat in `load_quant_mat`/`MatGpu`
   and a fresh 500K prefill. Expected ~5 ms at the attention rate, plus the F16
   control may cut the 8.56 ms control term.
2. **The 72 B KV cell** - remove the 8 B/key of never-read padding: -0.517 GB,
   bit-exact by construction (`docs/attn-bytes-audit.md:367-376,454-462`). Needs the
   append + five readers changed together. ~2 ms.
3. **The fast FFN-control path** - 8.0 ms, but QA 8/10 on one seed. The 3-seed retest
   is running; if it is within 2 of dense, it lands.
4. **Fused one-pass attention** - 4.6 ms, QA 7/10 on one seed; same 3-seed retest.
5. **Visit-aware expert pinning** - pin the 3x-read core experts, stream only the 1x
   prelude/postlude: halves cold expert traffic (~1.6-2 ms) at the same bank
   (`docs/loop-reuse.md`).
6. **The m=4 pass** - 299 ms is 3.9x one m=1 token, i.e. the 4-row batching amortizes
   almost nothing (4x77 = 308). At 4 tokens/pass it is 13 tok/s, no better than m=1.
   It needs a true 4-token kernel (W4A8 dot / int8 dp4a) before speculation is a
   speed path. This is a kernel family, not a setting.

## The honest arithmetic after today

Quality-green levers: An (~5 ms), 72 B cell (~2), expert pinning (~2). If the two
single-seed QA retests pass: fast control (8) + fused (4.6). Sum ~21.6 ms, taking
77 -> ~55 ms = 18 tok/s. Half of 76 (38 ms) needs the dense/loop term (20.42 ms at
80 GB/s) to reach its 143 GB/s plateau as well (-9 ms) -> ~46 ms = 21.7 tok/s. The
KV is not available to close the rest; the 50 target needs a different model/cache
representation (KV-QAT, a per-query-conditioned fit, or a true 4-token kernel), not
another compression paper.

## Closed (do not re-run)

AM, cross-pass KV sharing, WHT, 2/3-bit RTN, KIVI per-channel, KVQuant q2 outliers,
Quest page-level, Razor/CISA head split, trained VQ, pass elimination (QA 4/10),
per-key pq88w selector (QA and speed).
