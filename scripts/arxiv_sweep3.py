"""Harvest new arXiv sources for methodology transfer, deduped against the crawl.

Writes results/raw/research/sweep3.jsonl (one record per new paper) and prints
the ranked shortlist.  Every record keeps its query so the harvest is auditable.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "raw" / "research"
OUT = RES / "sweep3.jsonl"
NS = {"a": "http://www.w3.org/2005/Atom"}

QUERIES = [
    'all:"KV cache" AND all:quantization',
    'all:"KV cache" AND all:compression',
    'all:"speculative decoding"',
    'all:"long context" AND all:inference',
    'all:"mixture of experts" AND all:offloading',
    'all:attention AND all:"memory-bound"',
    'all:"persistent kernel"',
    'all:"paged attention"',
    'all:"attention sink"',
    'all:"low-rank" AND all:"KV cache"',
    'all:"2-bit" AND all:quantization',
    'all:hadamard AND all:quantization',
    'all:"draft model"',
    'all:EAGLE AND all:speculative',
    'all:"expert parallelism" AND all:inference',
    'all:heterogeneous AND all:inference AND all:GPU',
    'all:"integrated GPU"',
    'all:bandwidth AND all:LLM AND all:inference',
    'all:"ring attention"',
    'all:"sparse attention" AND all:"long context"',
    'all:"quantized attention"',
    'all:"weight-only quantization"',
    'all:"CPU-GPU" AND all:inference',
    'all:"KV cache" AND all:eviction',
    'all:batch AND all:decode AND all:GPU',
]

HITS = [
    ("kv cache", 3), ("quantiz", 2), ("2-bit", 3), ("3-bit", 2), ("low-bit", 3),
    ("speculative", 3), ("draft", 2), ("acceptance", 2),
    ("long context", 2), ("long-context", 2),
    ("offload", 3), ("mixture of experts", 2), ("moe", 2), ("expert", 1),
    ("persistent", 3), ("memory-bound", 3), ("bandwidth", 3),
    ("attention", 1), ("kernel", 1), ("fuse", 1),
    ("integrated gpu", 2), ("heterogeneous", 2), ("cpu-gpu", 2),
    ("eviction", 1), ("sink", 1), ("low-rank", 2), ("rotation", 2), ("hadamard", 2),
    ("paged", 1), ("ring", 1), ("dequant", 1), ("codebook", 2), ("vector quantiz", 2),
    ("prefill", 1), ("decode", 1), ("throughput", 1), ("latency", 1),
]


def clean(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = (s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
          .replace("&quot;", '"').replace("&#39;", "'").replace("&apos;", "'"))
    return re.sub(r"\s+", " ", s).strip()


def load_ids() -> set[str]:
    ids: set[str] = set()
    for name in ("papers-deep.jsonl", "fulltext-deep.jsonl", "corpus.jsonl"):
        p = RES / name
        if not p.exists():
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


def fetch(q: str) -> list[dict]:
    url = ("http://export.arxiv.org/api/query?search_query="
           + urllib.parse.quote(q) + "&start=0&max_results=15&sortBy=relevance")
    req = urllib.request.Request(url, headers={"User-Agent": "inkling-research/1.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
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
        out.append({"rid": rid, "base": base, "title": title, "abstract": summ,
                    "year": pub[:4], "url": f"https://arxiv.org/abs/{rid}", "query": q})
    return out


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
    rows: dict[str, dict] = {}
    for q in QUERIES:
        try:
            got = fetch(q)
        except Exception as exc:  # keep going; record the failure
            print(f"query failed: {q}: {exc}")
            continue
        new = 0
        for rec in got:
            if rec["base"] in seen or rec["base"] in rows:
                continue
            rows[rec["base"]] = rec
            new += 1
        print(f"{new:3d} new  {q}")
    out = []
    for rec in rows.values():
        s, hits = score(rec)
        rec["score"] = s
        rec["hits"] = hits
        out.append(rec)
    out.sort(key=lambda r: (-r["score"], r["rid"]))
    RES.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(out)} new records to {OUT}")
    print("top 25:")
    for rec in out[:25]:
        print(f"{rec['score']:3d}  {rec['rid']:14s} {rec['title'][:95]}")


if __name__ == "__main__":
    main()
