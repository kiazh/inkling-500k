BOT_NAME = "researchscraper"

SPIDER_MODULES = ["researchscraper.spiders"]
NEWSPIDER_MODULE = "researchscraper.spiders"

# The targets are public APIs (arXiv, Semantic Scholar, HF, GitHub). Keep the
# crawl polite with delays and autothrottle rather than robots on API endpoints.
ROBOTSTXT_OBEY = False
CONCURRENT_REQUESTS = 2
DOWNLOAD_DELAY = 2.0
AUTOTHROTTLE_ENABLED = True
AUTOTHROTTLE_START_DELAY = 2.0
AUTOTHROTTLE_MAX_DELAY = 30.0
RETRY_ENABLED = True
RETRY_TIMES = 3
RETRY_HTTP_CODES = [429, 500, 502, 503, 504, 522, 524, 408]

USER_AGENT = "inkling-research/1.0 (local, non-commercial)"

ITEM_PIPELINES = {
    "researchscraper.pipelines.DedupePipeline": 300,
}

FEED_EXPORT_ENCODING = "utf-8"
REQUEST_FINGERPRINTER_IMPLEMENTATION = "2.7"
