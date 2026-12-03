# Research scraper (Scrapy Cloud project 887203 "Maki")

Scrapy Cloud is Zyte's hosted Scrapy runner: it runs these spiders on Zyte's machines,
keeps the items in the job store, and needs no local GPU/PC. This account's free unit is
project **887203 "Maki"** (one project, currently empty). The MCP token is `zapi:read`, so
`scrapy_cloud_run_spider` and `deploy` return 403 until a write credential exists.

Two spiders:

- `papers` - arXiv API, Semantic Scholar, Hugging Face models, GitHub repos. Ranked
  against the project's binding terms (`researchscraper/score.py`). Args:
  `queries` (semicolon-separated), `max_results` (per source), `sources`
  (`arxiv,s2,hf,github`).
- `fulltext` - full text (or abstract fallback) for arXiv IDs. Args: `ids`
  (space/semicolon separated), `source=html|ar5iv`.

## Local (already tested)

```powershell
cd scraper
..\.venv-scraper\Scripts\scrapy.exe crawl papers `
  -a queries="KV cache quantization;long context inference" -a max_results=25 `
  -O ..\results\raw\research\papers.jsonl

..\.venv-scraper\Scripts\scrapy.exe crawl fulltext `
  -a "ids=2401.18079 2402.02750 2406.10774" `
  -O ..\results\raw\research\fulltext.jsonl
```

## Deploy to the free Scrapy Cloud project

The MCP account has Scrapy Cloud but **not** Zyte API (`useZapi: false`), and the
MCP can run spiders but cannot upload code. One key is needed once:

1. Copy the API key from https://app.zyte.com/o/1066898/settings (Scrapy Cloud API key).
2. Either:

```powershell
# ~/.scrapinghub.yml
projects:
  default: 887203
apikey: <key>
```

then

```powershell
cd scraper
..\.venv-scraper\Scripts\shub.exe deploy 887203
```

or run `shub login` interactively and deploy.

3. After deploy, run and read items through the Zyte MCP:

- `scrapy_cloud_list_spiders({project_id: 887203})`
- `scrapy_cloud_run_spider({project_id: 887203, spider: "papers", ...})`
- `scrapy_cloud_get_job_items({project_id: 887203, job: ...})`

The free unit has limited job units; the `papers` job is ~50 requests and the
`fulltext` job is one request per paper, so both are small.
