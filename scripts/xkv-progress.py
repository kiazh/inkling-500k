"""Parse a llama.cpp server log for prefill progress and final timings."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

PROGRESS = re.compile(
    r"prompt processing, n_tokens =\s*(\d+), progress =\s*([0-9.]+), "
    r"t =\s*([0-9.]+) s / ([0-9.]+) tokens per second"
)
PROMPT_EVAL = re.compile(
    r"prompt eval time =\s*([0-9.]+) ms /\s*(\d+) tokens.*?([0-9.]+) tokens per second"
)
EVAL = re.compile(
    r"(?<!prompt )eval time =\s*([0-9.]+) ms /\s*(\d+) runs.*?([0-9.]+) tokens per second"
)
TOTAL = re.compile(r"total time =\s*([0-9.]+) ms")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    text = args.log.read_text(errors="replace")
    rows = []
    for m in PROGRESS.finditer(text):
        rows.append({
            "tokens": int(m.group(1)),
            "progress": float(m.group(2)),
            "seconds": float(m.group(3)),
            "tok_s": float(m.group(4)),
        })

    out = {"log": str(args.log), "progress": rows}
    if (m := PROMPT_EVAL.search(text)):
        out["prompt_eval_ms"] = float(m.group(1))
        out["prompt_eval_tokens"] = int(m.group(2))
        out["prompt_eval_tok_s"] = float(m.group(3))
    if (m := EVAL.search(text)):
        out["eval_ms"] = float(m.group(1))
        out["eval_tokens"] = int(m.group(2))
        out["eval_tok_s"] = float(m.group(3))
    if (m := TOTAL.search(text)):
        out["total_ms"] = float(m.group(1))

    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["tokens", "progress", "seconds", "tok_s"])
            w.writeheader()
            w.writerows(rows)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "progress"}, indent=2))
    print(f"progress points: {len(rows)}")


if __name__ == "__main__":
    main()
