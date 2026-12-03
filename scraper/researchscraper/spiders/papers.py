import json
import xml.etree.ElementTree as ET

import scrapy

from ..items import ResearchItem
from ..score import score

ARXIV = ("http://export.arxiv.org/api/query?search_query=all:%22{query}%22"
         "&start=0&max_results={n}&sortBy=relevance")
S2 = ("https://api.semanticscholar.org/graph/v1/paper/search?query={query}"
      "&limit={n}&fields=title,abstract,year,url,citationCount,externalIds")
HF = ("https://huggingface.co/api/models?search={query}&limit={n}"
      "&sort=downloads&direction=-1")
GH = ("https://api.github.com/search/repositories?q={query}"
      "&sort=stars&order=desc&per_page={n}")

ATOM = "{http://www.w3.org/2005/Atom}"


class PapersSpider(scrapy.Spider):
    """Harvest papers, models and repos on the 500K-inference topic.

    Arguments:
      queries      semicolon-separated search strings (default: built-in list)
      max_results  per source per query (default 25)
      sources      comma list of arxiv,s2,hf,github (default all)
    """

    name = "papers"
    custom_settings = {"ROBOTSTXT_OBEY": False}

    DEFAULT_QUERIES = [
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

    def __init__(self, queries="", max_results=25, sources="arxiv,s2,hf,github", *a, **kw):
        super().__init__(*a, **kw)
        self.queries = [q.strip() for q in (queries or "").split(";") if q.strip()] or self.DEFAULT_QUERIES
        self.max_results = int(max_results)
        self.sources = {s.strip() for s in sources.split(",") if s.strip()}

    def _api(self, url, callback, query, **kw):
        return scrapy.Request(url, callback=callback, cb_kwargs={"query": query},
                              meta={"dont_obey_robotstxt": True}, **kw)

    async def start(self):
        for req in self.start_requests():
            yield req

    def start_requests(self):
        n = self.max_results
        for q in self.queries:
            qq = q.replace(" ", "+")
            if "arxiv" in self.sources:
                yield self._api(ARXIV.format(query=qq, n=n), self.parse_arxiv, q,
                                headers={"Accept": "application/atom+xml"})
            if "s2" in self.sources:
                yield self._api(S2.format(query=qq, n=n), self.parse_s2, q)
            if "hf" in self.sources:
                yield self._api(HF.format(query=qq, n=n), self.parse_hf, q)
            if "github" in self.sources:
                yield self._api(GH.format(query=qq, n=n), self.parse_gh, q,
                                headers={"Accept": "application/vnd.github+json"})

    def parse_arxiv(self, response, query):
        try:
            root = ET.fromstring(response.body)
        except ET.ParseError as e:
            self.logger.warning("arxiv parse %s: %s", query, e)
            return
        for e in root.findall(ATOM + "entry"):
            title = " ".join((e.findtext(ATOM + "title") or "").split())
            abstract = " ".join((e.findtext(ATOM + "summary") or "").split())
            url = e.findtext(ATOM + "id") or ""
            yield ResearchItem(
                source="arxiv", kind="paper", rid=url.rsplit("/", 1)[-1],
                title=title, abstract=abstract,
                year=(e.findtext(ATOM + "published") or "")[:4],
                url=url, query=query, score=score(title, abstract))

    def parse_s2(self, response, query):
        try:
            data = json.loads(response.text)
        except json.JSONDecodeError:
            return
        for p in data.get("data", []):
            title = p.get("title") or ""
            abstract = p.get("abstract") or ""
            yield ResearchItem(
                source="s2", kind="paper", rid=p.get("paperId", ""),
                title=title, abstract=abstract, year=str(p.get("year", "")),
                url=p.get("url", ""), query=query, score=score(title, abstract))

    def parse_hf(self, response, query):
        try:
            data = json.loads(response.text)
        except json.JSONDecodeError:
            return
        for m in data:
            mid = m.get("modelId") or m.get("id", "")
            tags = " ".join(m.get("tags", []) or [])
            yield ResearchItem(
                source="hf", kind="model", rid=mid, title=mid, abstract=tags,
                url=f"https://huggingface.co/{mid}", query=query, score=score(mid, tags))

    def parse_gh(self, response, query):
        try:
            data = json.loads(response.text)
        except json.JSONDecodeError:
            return
        for r in data.get("items", []):
            title = r.get("full_name", "")
            desc = r.get("description") or ""
            yield ResearchItem(
                source="github", kind="repo", rid=title, title=title, abstract=desc,
                url=r.get("html_url", ""), query=query, score=score(title, desc))
