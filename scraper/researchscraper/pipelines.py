import re

from scrapy.exceptions import DropItem


class DedupePipeline:
    """Drop duplicate titles inside one job (the same paper arrives from arXiv
    and Semantic Scholar, and HF/GitHub repeats across queries)."""

    def __init__(self):
        self.seen = set()

    def process_item(self, item, spider):
        key = re.sub(r"\s+", " ", (item.get("title") or "").strip().lower())[:160]
        if not key or key in self.seen:
            raise DropItem(f"duplicate: {key[:80]}")
        self.seen.add(key)
        return item
