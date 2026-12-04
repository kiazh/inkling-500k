"""Sweep 4: harvest arXiv sources for the Dec-3 binding terms.

Binding terms this round (2026-12-03):
  verify pass 297.6 ms / 2,504 dispatch / 52 ms target / 107 ms serialization /
    m=4 attention 110.5 ms / 76 exactness mismatches
  drafter acceptance: stub 1.46 tok/pass, DFlash2 2.59, k=4 gate
  weight path: real bank R1 90.8 GB/s x-address-bound (shared-x 190.2); x-staging next
  KV read 5.12 GB at 500K; 97 B cell dump-exact; engine 7/10
  500K quality 6/10 (16K fixture) / 4/20 (20Q); flat softmax top-1 3.5%

Writes results/raw/research/sweep4.jsonl, deduped by arXiv base id against every
other jsonl in the folder.  Keeps query + abstract so the ranking is auditable.
Includes the six queries that were rate-limited in sweep 3.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "raw" / "research"
OUT = RES / "sweep4.jsonl"
NS = {"a": "http://www.w3.org/2005/Atom"}

# One query per mechanism we can actually port.  Each maps to a binding term.
QUERIES = [
    # --- verify pass: dispatch/serialization/persistent kernels -----------------
    'all:"persistent kernel" AND all:inference',
    'all:"cooperative groups" AND all:kernel',
    'all:"kernel fusion" AND all:"large language model"',
    'all:"CUDA graph" AND all:inference',
    'all:"megakernel"',
    'all:"single kernel" AND all:LLM',
    'all:"launch overhead" AND all:GPU',
    'all:"device-side" AND all:"dynamic parallelism"',
    # --- m=4 / multi-query attention kernels ------------------------------------
    'all:"multi-query" AND all:attention AND all:kernel',
    'all:"speculative decoding" AND all:attention',
    'all:"tree attention"',
    'all:"verification" AND all:"speculative" AND all:kernel',
    'all:"decode attention" AND all:GPU',
    'all:"flash decoding"',
    'all:"split-K" AND all:attention',
    'all:"batched GEMV"',
    'all:"skinny" AND all:GEMM',
    'all:"grouped GEMM" AND all:inference',
    # --- drafter / acceptance ----------------------------------------------------
    'all:"draft model" AND all:"acceptance rate"',
    'all:EAGLE AND all:speculative',
    'all:Medusa AND all:decoding',
    'all:"speculative sampling" AND all:"long context"',
    'all:"self-speculative"',
    'all:"lookahead decoding"',
    'all:"block verification" AND all:decoding',
    'all:"draft head" AND all:"hidden state"',
    'all:"speculative decoding" AND all:"mixture of experts"',
    'all:"adaptive" AND all:"draft length"',
    # --- KV calibration / low-bit writers ---------------------------------------
    'all:"KV cache" AND all:calibration',
    'all:RaBitQ',
    'all:"quantization error" AND all:"KV cache"',
    'all:"rotation" AND all:"KV cache"',
    'all:"2-bit" AND all:"KV cache"',
    'all:"vector quantization" AND all:"KV cache"',
    'all:"codebook" AND all:attention',
    'all:"outlier" AND all:"KV cache"',
    'all:"per-channel" AND all:quantization AND all:attention',
    'all:"query-aware" AND all:"KV cache"',
    # --- long-context retrieval / flat softmax ----------------------------------
    'all:"needle in a haystack" AND all:attention',
    'all:"attention sink" AND all:"long context"',
    'all:"retrieval head" AND all:"long context"',
    'all:"context length" AND all:extrapolation AND all:attention',
    'all:"entropy" AND all:attention AND all:long',
    'all:"massive activations"',
    # --- weight path: x-staging / MLP / bit-plane GEMV --------------------------
    'all:"memory-level parallelism" AND all:GPU',
    'all:"shared memory" AND all:GEMV',
    'all:"weight-only quantization" AND all:kernel',
    'all:"bit-plane" AND all:quantization',
    'all:"LUT" AND all:"quantized" AND all:kernel',
    'all:"mixed-precision" AND all:GEMV',
    'all:"dequantization" AND all:kernel AND all:GPU',
    'all:"memory bandwidth" AND all:"inference" AND all:"GPU"',
    # --- the six rate-limited sweep-3 queries ----------------------------------
    'all:"sparse attention" AND all:"long context"',
    'all:"quantized attention"',
    'all:"weight-only quantization"',
    'all:"CPU-GPU" AND all:inference',
    'all:"KV cache" AND all:eviction',
    'all:batch AND all:decode AND all:GPU',
    # --- freshness: recent submissions in the same areas -----------------------
    'all:"KV cache" AND all:compression',
    'all:"speculative decoding"',
    'all:"long context" AND all:inference',
    'all:"mixture of experts" AND all:offloading',
]

HITS = [
    ("kv cache", 3), ("quantiz", 2), ("2-bit", 3), ("3-bit", 2), ("low-bit", 3),
    ("speculative", 3), ("draft", 2), ("acceptance", 2), ("verify", 2), ("verification", 2),
    ("long context", 2), ("long-context", 2), ("500k", 4), ("million", 2),
    ("offload", 3), ("mixture of experts", 2), ("moe", 2), ("expert", 1),
    ("persistent", 3), ("memory-bound", 3), ("bandwidth", 3),
    ("attention", 1), ("kernel", 1), ("fuse", 1), ("fusion", 1), ("dispatch", 2),
    ("integrated gpu", 2), ("heterogeneous", 2), ("cpu-gpu", 2),
    ("eviction", 1), ("sink", 1), ("low-rank", 2), ("rotation", 2), ("hadamard", 2),
    ("paged", 1), ("ring", 1), ("dequant", 1), ("codebook", 2), ("vector quantiz", 2),
    ("prefill", 1), ("decode", 1), ("throughput", 1), ("latency", 1),
    ("calibration", 2), ("outlier", 2), ("retrieval", 1), ("entropy", 1),
    ("shared memory", 2), ("lut", 2), ("bit-plane", 3), ("gemv", 3), ("gemm", 2),
    ("serialization", 2), ("synchronization", 2), ("barrier", 1),
]


def clean(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = (s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
          .replace("&quot;", '"').replace("&#39;", "'").replace("&apos;", "'"))
    return re.sub(r"\s+", " ", s).strip()


def load_ids() -> set[str]:
    ids: set[str] = set()
    for p in RES.glob("*.jsonl"):
        if p.name == OUT.name:
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            rid = str(r.get("rid") or r.get("id") or "")
            m = re.search(r"(\d{4}\.\d{4,5})", rid)
            if m:
                ids.add(m.group(1))
    return ids


def fetch(q: str, retries: int = 3) -> list[dict]:
    url = ("http://export.arxiv.org/api/query?search_query="
           + urllib.parse.quote(q)
           + "&start=0&max_results=20&sortBy=submittedDate&sortOrder=descending")
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "inkling-research/1.0"})
            with urllib.request.urlopen(req, timeout=45) as r:
                root = ET.fromstring(r.read())
            out = []
            for e in root.findall("a:entry", NS):
                aid = e.findtext("a:id", "", NS)
                m = re.search(r"abs/([^/]+)$", aid)
                if not m:
                    continue
                rid = m.group(1)
                base = re.sub(r"v\d+$", "", rid)
                title = clean(e.findtext("a:title", "", NS))
                summ = clean(e.findtext("a:summary", "", NS))
                pub = e.findtext("a:published", "", NS)
                cats = [c.get("term") for c in e.findall("a:category", NS)]
                out.append({"rid": rid, "base": base, "title": title, "abstract": summ,
                            "year": pub[:4], "published": pub,
                            "cats": cats,
                            "url": f"https://arxiv.org/abs/{rid}", "query": q})
            return out
        except Exception as exc:
            last = exc
            time.sleep(4 + 4 * attempt)
    print(f"query failed: {q}: {last}")
    return []


def score(rec: dict) -> tuple[int, list[str]]:
    text = (rec["title"] + " " + rec["abstract"]).lower()
    s, hits = 0, []
    for term, w in HITS:
        if term in text:
            s += w
            hits.append(term)
    return s, hits


def main() -> None:
    seen = load_ids()
    print(f"dedup base against {len(seen)} ids")
    rows: dict[str, dict] = {}
    for q in QUERIES:
        got = fetch(q)
        new = 0
        for rec in got:
            if rec["base"] in seen or rec["base"] in rows:
                continue
            rows[rec["base"]] = rec
            new += 1
        print(f"{new:3d} new  {q}")
        time.sleep(3.2)  # arXiv asks for ~3 s between requests

    out = []
    for rec in rows.values():
        s, hits = score(rec)
        rec["score"] = s
        rec["hits"] = hits
        out.append(rec)
    out.sort(key=lambda r: (-r["score"], r["published"]))
    RES.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(out)} new records to {OUT}")
    print("top 40:")
    for rec in out[:40]:
        print(f"{rec['score']:3d}  {rec['rid']:14s} {rec['published'][:10]}  {rec['title'][:88]}")


if __name__ == "__main__":
    main()
