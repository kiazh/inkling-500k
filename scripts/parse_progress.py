"""Parse llama.cpp prompt/decode progress lines into depth-resolved samples."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

PROMPT_RE = re.compile(
    r"prompt processing,\s*n_tokens\s*=\s*(\d+).*?t\s*=\s*([0-9.]+)\s*s\s*/\s*([0-9.]+)\s*tokens per second"
)
GEN_RE = re.compile(r"n_gen\s*=\s*(\d+),\s*tg\s*=\s*([0-9.]+)")


def parse(path: Path) -> dict:
    prompt = []
    gen = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = PROMPT_RE.search(line)
        if match:
            prompt.append(
                {
                    "kind": "prompt",
                    "tokens": int(match.group(1)),
                    "elapsed_s": float(match.group(2)),
                    "reported_tok_s": float(match.group(3)),
                }
            )
            continue
        match = GEN_RE.search(line)
        if match:
            gen.append(
                {
                    "kind": "decode",
                    "tokens": int(match.group(1)),
                    "reported_tok_s": float(match.group(2)),
                }
            )

    for i, row in enumerate(prompt):
        prev_tokens = prompt[i - 1]["tokens"] if i else 0
        prev_elapsed = prompt[i - 1]["elapsed_s"] if i else 0.0
        dt = row["elapsed_s"] - prev_elapsed
        dn = row["tokens"] - prev_tokens
        row["delta_tokens"] = dn
        row["delta_s"] = round(dt, 3)
        row["instant_tok_s"] = round(dn / dt, 3) if dt > 0 else None

    return {"source": str(path), "prompt": prompt, "decode": gen}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = parse(args.log)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["tokens", "elapsed_s", "reported_tok_s", "delta_tokens", "delta_s", "instant_tok_s"],
            )
            writer.writeheader()
            for row in result["prompt"]:
                writer.writerow({key: row.get(key) for key in writer.fieldnames})
    print(json.dumps({"prompt_samples": len(result["prompt"]), "decode_samples": len(result["decode"]), "last": result["prompt"][-1] if result["prompt"] else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
