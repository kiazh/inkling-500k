#!/usr/bin/env python3
"""Research harvester: arXiv + Semantic Scholar + Hugging Face + GitHub.

Collects papers, models and repos for the 500K-context inference topic, saves a
deduped JSONL corpus plus a markdown index ranked against this project's binding
terms (KV bytes, attention bandwidth, MoE offload, low-bit weights, speculation).

The Zyte backend is optional: set ZYTE_API_KEY and pass --zyte N to fetch the
full article text of the top N records through https://api.zyte.com/v1/extract.
Without the key the harvester uses only public APIs and plain HTTP.

Usage:
  python scripts/research-harvest.py                 # public APIs
  python scripts/research-harvest.py --zyte 20       # + Zyte article text for top 20
  python scripts/research-harvest.py --url https://arxiv.org/abs/2602.16284
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "raw" / "research"
UA = "inkling-research-harvest/1.0 (contact: local; non-commercial)"

TOPIC_QUERIES = [
    "KV cache compression large language models",
    "KV cache quantization long context",
    "KV cache eviction attention sparsity",
    "long context inference million tokens",
    "speculative decoding draft model",
    "mixture of experts inference offloading",
    "low-bit weight quantization large language models",
    "attention matching KV compaction",
    "looped transformer inference",
    "memory efficient LLM serving single GPU",
    "paged attention KV cache",
    "token pruning long context",
]

HF_QUERIES = ["long-context", "kv-cache", "1M context", "efficient attention"]
GH_QUERIES = [
    "kv cache compression",
    "moe offloading",
    "speculative decoding",
    "long context inference",
    "llm inference vulkan",
]

# Scoring against this project's binding terms.
TERMS = {
    "kv": 3, "cache": 2, "compression": 3, "quantization": 2, "quant": 2,
    "eviction": 3, "sparse": 2, "attention": 2, "token": 1, "pruning": 2,
    "long": 2, "context": 2, "million": 2, "500k": 4, "128k": 2, "1m": 2,
    "offload": 3, "expert": 2, "moe": 3, "mixture": 2, "speculative": 2,
    "draft": 2, "low-bit": 3, "2-bit": 3, "3-bit": 3, "memory": 2,
    "single gpu": 3, "serving": 2, "inference": 1, "latency": 2,
    "bandwidth": 3, "paged": 2, "loop": 2, "recurrent": 2,
}


def http(url: str, timeout: int = 45, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def score(text: str) -> int:
    t = (text or "").lower()
    s = 0
    for k, w in TERMS.items():
        if k in t:
            s += w
    return s


def add(corpus: dict, rec: dict) -> None:
    key = (rec.get("title") or rec.get("id") or "").strip().lower()
    key = re.sub(r"\s+", " ", key)[:160]
    if not key:
        return
    rec["score"] = score(rec.get("title", "") + " " + rec.get("abstract", "") + " " + rec.get("desc", ""))
    old = corpus.get(key)
    if old is None or rec["score"] > old.get("score", 0):
        corpus[key] = rec


def arxiv(corpus: dict, q: str, n: int) -> None:
    url = ("http://export.arxiv.org/api/query?search_query="
           + urllib.parse.quote(f'all:"{q}"') + f"&start=0&max_results={n}&sortBy=relevance")
    try:
        root = ET.fromstring(http(url))
    except Exception as e:
        print(f"  arxiv fail {q!r}: {e}", file=sys.stderr)
        return
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for e in root.findall("a:entry", ns):
        add(corpus, {
            "src": "arxiv",
            "id": (e.findtext("a:id", "", ns) or "").rsplit("/", 1)[-1],
            "title": " ".join((e.findtext("a:title", "", ns) or "").split()),
            "abstract": " ".join((e.findtext("a:summary", "", ns) or "").split()),
            "year": (e.findtext("a:published", "", ns) or "")[:4],
            "url": e.findtext("a:id", "", ns),
        })
    time.sleep(3.1)


def s2(corpus: dict, q: str, n: int) -> None:
    url = ("https://api.semanticscholar.org/graph/v1/paper/search?query="
           + urllib.parse.quote(q)
           + f"&limit={n}&fields=title,abstract,year,url,citationCount,externalIds")
    try:
        data = json.loads(http(url))
    except Exception as e:
        print(f"  s2 fail {q!r}: {e}", file=sys.stderr)
        return
    for p in data.get("data", []):
        add(corpus, {
            "src": "s2",
            "id": p.get("paperId", ""),
            "title": p.get("title", ""),
            "abstract": p.get("abstract", "") or "",
            "year": str(p.get("year", "")),
            "url": p.get("url", ""),
            "cites": p.get("citationCount", 0),
        })
    time.sleep(1.5)


def hf(corpus: dict, q: str, n: int) -> None:
    url = f"https://huggingface.co/api/models?search={urllib.parse.quote(q)}&limit={n}&sort=downloads&direction=-1"
    try:
        data = json.loads(http(url))
    except Exception as e:
        print(f"  hf fail {q!r}: {e}", file=sys.stderr)
        return
    for m in data:
        mid = m.get("modelId") or m.get("id", "")
        add(corpus, {
            "src": "hf",
            "id": mid,
            "title": mid,
            "abstract": " ".join(m.get("tags", []) or []),
            "desc": f"downloads {m.get('downloads', 0)} likes {m.get('likes', 0)}",
            "url": f"https://huggingface.co/{mid}",
        })
    time.sleep(0.5)


def gh(corpus: dict, q: str, n: int) -> None:
    url = ("https://api.github.com/search/repositories?q="
           + urllib.parse.quote(q) + f"&sort=stars&order=desc&per_page={n}")
    try:
        data = json.loads(http(url, headers={"Accept": "application/vnd.github+json"}))
    except Exception as e:
        print(f"  gh fail {q!r}: {e}", file=sys.stderr)
        return
    for r in data.get("items", []):
        add(corpus, {
            "src": "github",
            "id": r.get("full_name", ""),
            "title": r.get("full_name", ""),
            "abstract": r.get("description", "") or "",
            "desc": f"stars {r.get('stargazers_count', 0)} lang {r.get('language', '')}",
            "url": r.get("html_url", ""),
        })
    time.sleep(6.5)  # unauthenticated search: 10/min


def zyte_article(url: str, key: str) -> str | None:
    """Fetch article text through the Zyte API (HTTP Basic, key as username)."""
    body = json.dumps({"url": url, "article": True}).encode()
    auth = base64.b64encode(f"{key}:".encode()).decode()
    req = urllib.request.Request(
        "https://api.zyte.com/v1/extract", data=body,
        headers={"Authorization": f"Basic {auth}", "Content-Type": "application/json",
                 "Accept-Encoding": "gzip"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            raw = r.read()
            if r.headers.get("Content-Encoding") == "gzip":
                import gzip
                raw = gzip.decompress(raw)
            data = json.loads(raw)
            return (data.get("article") or {}).get("articleBody")
    except Exception as e:
        print(f"  zyte fail {url}: {e}", file=sys.stderr)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zyte", type=int, default=0, help="enrich top N records with Zyte article text")
    ap.add_argument("--url", action="append", default=[], help="single URL(s) to fetch via Zyte")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus: dict = {}

    key = os.environ.get("ZYTE_API_KEY", "")
    if args.url:
        if not key:
            print("ZYTE_API_KEY not set; cannot fetch --url through Zyte", file=sys.stderr)
            return 2
        for u in args.url:
            text = zyte_article(u, key)
            if text:
                add(corpus, {"src": "zyte", "id": u, "title": u, "abstract": text[:4000], "url": u})
    else:
        for q in TOPIC_QUERIES:
            print(f"arxiv: {q}", file=sys.stderr)
            arxiv(corpus, q, 25)
            print(f"s2:    {q}", file=sys.stderr)
            s2(corpus, q, 20)
        for q in HF_QUERIES:
            print(f"hf:    {q}", file=sys.stderr)
            hf(corpus, q, 25)
        for q in GH_QUERIES:
            print(f"gh:    {q}", file=sys.stderr)
            gh(corpus, q, 20)

    recs = sorted(corpus.values(), key=lambda r: r["score"], reverse=True)
    if args.zyte and key:
        for rec in recs[: args.zyte]:
            if rec["src"] in ("arxiv", "s2") and rec.get("url"):
                text = zyte_article(rec["url"], key)
                if text:
                    rec["fulltext"] = text
                time.sleep(1.0)

    jl = out / "corpus.jsonl"
    with jl.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = out / "index.md"
    with md.open("w", encoding="utf-8") as f:
        f.write(f"# Research corpus ({len(recs)} records)\n\n")
        f.write(f"Generated {time.strftime('%Y-%m-%d %H:%M')}; queries: {len(TOPIC_QUERIES)} arXiv/S2, "
                f"{len(HF_QUERIES)} HF, {len(GH_QUERIES)} GitHub.\n\n")
        for i, r in enumerate(recs[:120], 1):
            f.write(f"{i}. **[{r['src']}]** [{r['title']}]({r.get('url','')}) "
                    f"(score {r['score']}, {r.get('year','')})\n   {r.get('abstract','')[:300]}\n\n")
    print(f"wrote {jl} and {md}: {len(recs)} records", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
