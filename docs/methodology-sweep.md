# Methodology sweep: what attacks the binding terms, and what to build next

Status: 2026-12-04. Source harvest: `results/raw/research/corpus.jsonl` (200 records,
arXiv/S2/HF/GitHub) and `results/raw/research/fulltext.jsonl` (13 full texts).
Scraper: `scraper/` (Scrapy 2.20), deployable to Scrapy Cloud project 887203 "Maki".

This report is deliberately ranked by **our** binding terms, not by each paper's
headline. The terms are the measured m=1 decomposition (`results/raw/m1-residue/`):

| term | ms | bytes | rate |
|---|---:|---:|---:|
| attention (8 global + 40 SWA, score plane) | 24.76 | 5.97 GB | 241 GB/s |
| dense / loop | 20.42 | 1.64 GB | 80 GB/s |
| FFN control j=3 (96 row-tiled GEMMs) | 8.56 | 0.057 GB | 6.6 GB/s |
| experts | 6.84 | 0.860 GB | 126 GB/s |
| router / lookup / gather | 5.12 | ~0.11 GB | PCIe-bound |
| head | 2.02 | 0.246 GB | 122 GB/s |
| total | ~68-77 | 8.70 GB | ~113 GB/s |

Half of 76 ms (38 ms) needs 229 GB/s at today's bytes or fewer bytes. The attention
term is already at 241 GB/s, so the only way down is **fewer KV bytes**; the other
large recoverable term is the 8.56 ms control group.

## Tier 1 - KV bytes (the only route to 38 ms / 50 tok/s)

### 1. KVQuant: per-channel Keys *before RoPE*, per-token Values, 3-bit
Source: arXiv 2401.18079 (NeurIPS 2024), full text in `fulltext.jsonl`.

The paper's central finding is exactly our failure mode: *"per-channel magnitudes
become less consistent after applying RoPE"*, so they **quantize Keys per-channel
before RoPE** and Values per-token, plus non-uniform (sensitivity-aware) quantization
and outlier isolation. Their 3-bit LLaMA-7B result is a 3.82 PPL improvement over
prior 3-bit methods on Wikitext-2.

Our 3-bit RTN (`docs/lit-kv-2026.md`) failed at 12.2% end-to-end error because the
engine quantizes the **post-RoPE** key block with one f16 scale per 32 values. That
is the representation KVQuant says cannot work at sub-4-bit. The missing method is
the pre-RoPE per-channel key quantization, not the bit width.

- Bytes: 3-bit KV = 3.84 GB (-1.28 GB), attention ~19 ms (-5.5 ms) at 241 GB/s.
- First experiment (cheapest, CPU): on the existing 16K q16d1 dump, compute the
  attention-output error of (a) our post-RoPE q4, (b) post-RoPE 3-bit RTN, (c)
  pre-RoPE per-channel 3-bit with per-token values. The analyzer and dumps exist
  (`attn-ports.rs`, `results/raw/kv16-16k/dump`). Kill if (c) is not clearly below
  (b) at equal bits.
- Engine change if it passes: quantize K before `head_k`'s rotation, store the
  per-channel scales, apply RoPE on read. This touches the append and the two
  attention readers, like the 72 B cell.

### 2. KIVI: asymmetric 2-bit, per-channel Keys / per-token Values
Source: arXiv 2402.02750, full text.

Same structural insight, simpler scheme, tuning-free: keys per-channel, values
per-token, 2-bit with a small residual window. Their claim is near-fp16 quality on
Llama/Falcon/Mistral at 2-bit for the cache.

- Bytes: 2-bit KV = 2.56 GB (-2.56 GB), attention ~12.7 ms (-12 ms).
- First experiment: same offline error harness as #1 at 2-bit. Only attempt after #1
  establishes that the pre-RoPE per-channel structure transfers to this model.
- Risk: this model's head dim is 128 and its relative-bias/rotation path is custom;
  the residual window and group size need a direct QA, not a paper transfer.

### 3. DuoAttention: retrieval heads full KV, streaming heads constant-window KV
Source: arXiv 2410.10819, full text.

Heads split into a minority of **retrieval heads** (need full context) and a majority
of **streaming heads** (attention sinks + recent window suffice). They report up to
2.55x KV memory reduction with minimal accuracy loss, and identify the heads with a
lightweight optimization on synthetic data.

- Bytes: if ~1/3 of the 24 heads are retrieval, the global KV read falls to ~2.5 GB
  (-2.6 GB), attention ~11 ms (-13 ms).
- First experiment (CPU): classify our 24 heads from the existing 16K query/key dump
  by long-range attention mass (the repo already computes per-head mass and margin in
  `attn-ports.rs` / `docs/kv-swa*`). Kill if the mass is spread evenly across heads.
- Engine change: per-head window in the attention kernel (the SWA path already has a
  window; this is a per-head mask, not a new cache format). This is the largest
  potential cut that does not change the stored bytes.

### 4. Quest: query-aware page-level top-k (16-token pages)
Source: arXiv 2406.10774, full text.

Quest keeps per-page min/max keys and estimates page criticality from the query; it
loads only the top-k pages. The key difference from our failed per-key selector is
**granularity**: 16-token pages give contiguous reads and a much cheaper scan, at
some quality cost.

- Bytes: at k pages the read is k/31250 of 5.12 GB; at 10% pages, 0.51 GB.
- First experiment: adapt the existing selector to page min/max scoring on the 16K
  QA; measure QA and attention ms at page fractions 0.10/0.20/0.30. Kill if QA is
  below dense by more than 2 at every fraction (our per-key selector already failed
  at 20/30 vs 24/30).
- Why it might work where per-key failed: the page bound is a *conservative* estimate
  (min/max over 16 keys), so it selects whole pages with any high-scoring key; the
  quality loss is different in kind from top-k per key. The speed is better because
  the reads are contiguous.

## Tier 2 - efficiency (no bytes, quality-neutral if exact)

### 5. ExpertFlow / LLM-in-a-flash: predictive expert prefetch
Sources: arXiv 2410.17954 (ExpertFlow), 2312.11514 (LLM in a flash), full texts.

ExpertFlow predicts the routing path of all MoE layers in one forward pass, schedules
tokens by predicted route, and loads only the required experts, correcting
mispredictions at runtime. LLM in a flash uses a flash-resident weight window with
speculative prefetch and reports 4-5x over naive loading on memory-constrained
devices.

- Our term: router/lookup/gather 5.12 ms and 41.9 MB/token cold expert traffic. The
  loop doc already proves the legal version: pin the 3x-read core experts and stream
  only the 1x prelude/postlude experts, halving cold traffic at the same bank.
- First experiment (no new model): simulate visit-aware pinning on the existing bank
  trace, count cold bytes; if it halves, implement the pin plan. This is the
  cheapest exact speed win left after the control group.

### 6. TurboQuant: random rotation + online scalar quantization
Source: arXiv 2504.19874, full text (the "5x at 3-bit" claims are from third-party
repos, not the paper; treat them as unverified).

Data-oblivious random rotation, near-optimal MSE/inner-product distortion. It is a
quantizer, not a cache policy. Our WHT rotation improved storage error but the 16K QA
fell 9/10 -> 6/10 (`docs/kv-wht.md`), so rotation-based KV changes have a quality
risk on this model. Low priority until #1/#2 establish a per-channel baseline.

## Closed (do not re-run)

- Attention Matching: 3-8x worse than pq88w at equal union (`docs/attn-matching.md`).
- Cross-pass KV sharing: +6.26% PPL vs +3% gate; bits cannot fix wrong content
  (`docs/kv-precision.md`).
- Our per-key pq88w selector: QA 20/30 vs 24/30 and 81 ms vs 77 ms at 500K
  (`results/raw/sel-qa-sweep`, `results/raw/sel-ab`).
- WHT rotation: QA 6/10 (`docs/kv-wht.md`).
- 2/3-bit RTN: 23.6%/12.2% end-to-end error (`docs/lit-kv-2026.md`).
- RazorAttention, CISA, trained VQ, pass elimination (QA 4/10).
- Fused one-pass attention and fast FFN-control are **not** closed: each is a
  single-seed QA rejection, and the 3-seed retest is running. They are efficiency
  wins only (4.6 and 8.0 ms), not byte cuts.

## The ranked next experiments

1. **Offline per-channel pre-RoPE 3-bit KV error** (CPU, no GPU, no engine change):
   proves or kills the KVQuant transfer in an hour.
2. **Head classification for DuoAttention** (CPU): if heads split, the largest
   no-format-change KV cut.
3. **Page-level Quest QA at 16K** (GPU, ~10 min/arm): the cheaper selector variant.
4. **Visit-aware expert pinning** (CPU simulation, then engine): 1-2 ms exact.
5. **3-seed fast-control / fused attention** (running): 8.0 + 4.6 ms if green.
