#!/usr/bin/env python3
"""Answer position vs QA outcome for the 500K fixture (CPU only).

The fixture records a token_position and depth for every question. Plotting
pass/fail against it separates "the model cannot retrieve at 500K" from "the
questions are spread over 500K and retrieval degrades with distance".

Reads the fixed-seed score files, writes results/raw/quality-500k/fixture_positions.{json,txt}.
"""
import json
import os
import re

OUT = "results/raw/quality-500k"
SCORES = {
    "srv30": "results/raw/qa-500k/qa-500k-dense-srv30-s11400714819323198485.score.txt",
    "srv31": "results/raw/qa-500k/qa-500k-dense-srv31-s11400714819323198485.score.txt",
    "srv30_10q": "results/raw/qa-500k/qa-500k-dense-s11400714819323198485.score.txt",
}


def parse(path):
    d = {}
    if not os.path.exists(path):
        return d
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"^(\w+)\s+\S+\s+(PASS|FAIL)", line.strip())
        if m:
            d[m.group(1)] = m.group(2) == "PASS"
    return d


def main():
    fx = json.load(open("fixtures/qa-groundtruth-500k.json"))
    f16 = json.load(open("fixtures/qa-gt16k.json"))
    sc = {k: parse(v) for k, v in SCORES.items()}
    rows = []
    for q in fx["questions"]:
        rows.append({
            "id": q["id"], "category": q["category"],
            "token_position": q.get("token_position"),
            "depth": q.get("depth"),
            "answer": q.get("answer"),
            **{k: sc[k].get(q["id"]) for k in sc},
        })
    rep = {
        "fixture": "fixtures/qa-groundtruth-500k.json",
        "n_questions": len(rows),
        "doc_tokens": 499995,
        "scores": {k: {"pass": sum(1 for r in rows if r[k] is True),
                       "n": sum(1 for r in rows if r[k] is not None)} for k in sc},
        "positions": {"min": min(r["token_position"] for r in rows),
                      "max": max(r["token_position"] for r in rows)},
        "rows": rows,
        "gt16k": {
            "file": "fixtures/qa-gt16k.json",
            "n": len(f16["questions"]),
            "ids": [q["id"] for q in f16["questions"]],
            "max_token_position": max(q.get("token_position", -1) for q in f16["questions"]),
        },
    }
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(f"{OUT}/fixture_positions.json", "w"), indent=2)
    lines = ["500K fixture answers: position in the 499,995-token document vs outcome",
             f"{'id':5} {'category':14} {'tokpos':>8} {'depth':>6} "
             + " ".join(f"{k:>9}" for k in sc)]
    for r in rows:
        cells = []
        for k in sc:
            v = r[k]
            cells.append("PASS" if v is True else ("FAIL" if v is False else "-"))
        lines.append(f"{r['id']:5} {r['category']:14} {r['token_position']:>8} "
                     f"{r['depth']:>6.3f} " + " ".join(f"{c:>9}" for c in cells))
    lines.append("")
    for k, v in rep["scores"].items():
        lines.append(f"{k}: {v['pass']}/{v['n']}")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/fixture_positions.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
