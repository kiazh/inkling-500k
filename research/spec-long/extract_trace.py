#!/usr/bin/env python3
"""Extract the exact prompt string and generated token ids from a server SSE trace."""
import json
import sys
from pathlib import Path

sse = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

final = None
gen = []
pieces = []
with sse.open("r", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if "\t" not in line:
            continue
        _, payload = line.split("\t", 1)
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        if "generation_settings" in obj:
            final = obj
        n = obj.get("tokens_predicted", 0)
        if n > 0 and obj.get("tokens"):
            gen.extend(obj["tokens"])
            if obj.get("content"):
                pieces.append(obj["content"])

assert final is not None, "no final object"
print("generated tokens:", len(gen))
print("tokens_evaluated:", final.get("tokens_evaluated"))
print("predicted_n:", final.get("timings", {}).get("predicted_n"))
(out_dir / "prompt.txt").write_text(final["prompt"], encoding="utf-8")
(out_dir / "generated_ids.json").write_text(json.dumps(gen), encoding="utf-8")
(out_dir / "generated_text.txt").write_text("".join(pieces), encoding="utf-8")
print("prompt chars:", len(final["prompt"]))
print("first gen ids:", gen[:12])
print("last gen ids:", gen[-12:])
