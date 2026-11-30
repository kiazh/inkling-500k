"""Emit fixtures/qa-500k-serve.tsv from fixtures/qa-groundtruth-500k.json.

serve-500k takes (id, question, ids) TSV rows; `0` in the ids column asks it to
rebuild the chat wrapper from the question text. The 500K fixture's ids are
n01..n20, the same ids qa-groundtruth.py scores, so the transcript maps back to
the fixture without a rename.

    python scripts/mk-qa-500k-serve.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "fixtures" / "qa-groundtruth-500k.json"
OUT = ROOT / "fixtures" / "qa-500k-serve.tsv"


def main() -> None:
    fx = json.loads(SRC.read_text(encoding="utf-8"))
    qs = fx["questions"]
    lines = ["# id\tquestion\tids (0 = rebuild from the chat wrapper)"]
    for q in qs:
        qid = q["id"]
        text = " ".join(q["question"].split())
        if "\t" in text:
            raise SystemExit(f"{qid}: tab in question text")
        lines.append(f"{qid}\t{text}\t0")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(qs)} questions)")
    ids = [q["id"] for q in qs]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate ids")


if __name__ == "__main__":
    main()
