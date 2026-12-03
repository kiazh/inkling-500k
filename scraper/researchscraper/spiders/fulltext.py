"""Full-text spider for the methodology sections.

Arguments:
  ids     space/semicolon separated arXiv ids (e.g. 2401.18079 2410.17954)
  source  html (default, arxiv.org/html) or ar5iv
"""

import scrapy

from ..items import ResearchItem
from ..score import score


class FulltextSpider(scrapy.Spider):
    name = "fulltext"
    custom_settings = {"ROBOTSTXT_OBEY": True}

    def __init__(self, ids="", source="html", *a, **kw):
        super().__init__(*a, **kw)
        self.ids = [i.strip() for i in (ids or "").replace(";", " ").split() if i.strip()]
        self.source = source

    def start_requests(self):
        for aid in self.ids:
            if self.source == "ar5iv":
                url = f"https://ar5iv.labs.arxiv.org/html/{aid}"
            else:
                url = f"https://arxiv.org/html/{aid}"
            yield scrapy.Request(url, callback=self.parse, cb_kwargs={"aid": aid},
                                 errback=self.fallback, meta={"aid": aid})

    async def start(self):
        for req in self.start_requests():
            yield req

    def fallback(self, failure):
        aid = failure.request.meta.get("aid", "")
        yield scrapy.Request(f"https://arxiv.org/abs/{aid}", callback=self.parse_abs,
                             cb_kwargs={"aid": aid})

    def parse(self, response, aid):
        title = " ".join(response.css("h1.ltx_title::text, title::text").getall()).strip()
        paras = [" ".join(p.split()) for p in response.css("p::text").getall()]
        text = "\n".join(p for p in paras if len(p) > 80)
        if not text:
            yield response.follow(f"https://arxiv.org/abs/{aid}", callback=self.parse_abs,
                                  cb_kwargs={"aid": aid})
            return
        yield ResearchItem(source="fulltext", kind="fulltext", rid=aid, title=title,
                           abstract=text[:60000], url=response.url, query="", score=score(title, text[:4000]))

    def parse_abs(self, response, aid):
        title = " ".join(response.css("h1.title::text, title::text").getall()).strip()
        abstract = " ".join(response.css("blockquote.abstract::text").getall()).strip()
        yield ResearchItem(source="fulltext", kind="fulltext", rid=aid, title=title,
                           abstract=abstract, url=response.url, query="", score=score(title, abstract))
