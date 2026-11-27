"""Score the separate 32K retrieval run. No model or GPU required."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "raw" / "retrieval-32k"
QUESTIONS = ROOT / "fixtures" / "retrieval-questions.json"

RULES = {
    "needle-05": (["7391"], []),
    "needle-25": (["maksim", "orlov"], []),
    "needle-50": (["silver wolf"], []),
    "needle-75": (["old mill", "thursday"], []),
    "needle-95": (["4826"], []),
    "distractor-code": (["7391"], ["7392"]),
    "distractor-wolf": (["silver wolf"], ["bronze"]),
    "multihop-courier-letter": (["silver wolf"], []),
    "real-document": (["tolstoy"], []),
}


def main() -> int:
    rows = json.loads((RUN / "results.json").read_text(encoding="utf-8"))
    questions = {item["id"]: item for item in json.loads(QUESTIONS.read_text(encoding="utf-8"))}
    scored = []
    for row in rows:
        text = row["answer"].lower()
        required, forbidden = RULES[row["id"]]
        passed = all(needle in text for needle in required) and not any(
            needle in text for needle in forbidden
        )
        scored.append(
            {
                "id": row["id"],
                "category": questions[row["id"]]["category"],
                "passed": passed,
                "answer": row["answer"][:400],
                "prompt_n": row["prompt_n"],
                "cache_n": row["cache_n"],
                "predicted_n": row["predicted_n"],
                "prefill_s": row["prefill_s"],
                "decode_s": row["decode_s"],
            }
        )
    total = len(scored)
    passed = sum(item["passed"] for item in scored)
    result = {
        "suite": "retrieval-32k",
        "note": "Separate from the cold performance run. The first query is cold; later queries reuse the 32K prefix (cache_n > 0).",
        "passed": passed,
        "total": total,
        "score": passed / total if total else 0.0,
        "items": scored,
    }
    out = ROOT / "results" / "retrieval-summary.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{passed}/{total} passed")
    for item in scored:
        print(f"{'PASS' if item['passed'] else 'FAIL'} {item['id']} cache_n={item['cache_n']} answer={item['answer'][:80]!r}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
