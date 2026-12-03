import scrapy


class ResearchItem(scrapy.Item):
    source = scrapy.Field()      # arxiv | s2 | hf | github | fulltext
    rid = scrapy.Field()
    kind = scrapy.Field()        # paper | model | repo | fulltext
    title = scrapy.Field()
    abstract = scrapy.Field()
    year = scrapy.Field()
    url = scrapy.Field()
    query = scrapy.Field()
    score = scrapy.Field()
