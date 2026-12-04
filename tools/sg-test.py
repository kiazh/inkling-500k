import os, json
from scrapegraphai.graphs import SmartScraperGraph
cfg = {
  "llm": {"api_key": os.environ["DEEPSEEK_API_KEY"], "model": "openai/deepseek-chat",
          "base_url": "https://api.deepseek.com", "temperature": 0},
  "embeddings": {"api_key": os.environ["DEEPSEEK_API_KEY"], "model": "openai/deepseek-chat",
                 "base_url": "https://api.deepseek.com"},
  "verbose": False, "headless": True,
}
g = SmartScraperGraph(prompt="List the title and the three key contributions as JSON.",
                      source="https://arxiv.org/abs/2612.02036", config=cfg)
try:
    r = g.run()
    print(json.dumps(r, indent=1)[:1200])
except Exception as e:
    print("ERR", type(e).__name__, str(e)[:600])
