"""Score retrieval answers, separating final answers from reasoning and refusals."""
from __future__ import annotations

import argparse
import json
import re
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
    "atlas-05": (["green"], []),
    "courier-25": (["maksim", "orlov"], []),
    "letter-50": (["silver wolf"], []),
    "rendezvous-75": (["old mill", "thursday"], []),
    "gate-95": (["blue"], []),
    "distractor-letter": (["silver wolf"], ["bronze"]),
    "distractor-gate": (["blue"], ["yellow"]),
}

FINAL_RE = re.compile(r"(?im)^\s*(?:final\s+answer|answer)\s*[:\-]\s*(.+?)\s*$")
REFUSAL_RE = re.compile(
    r"(?i)\b(i can(?:no|')t|i cannot|not able to|can't help|won't help|safety|"
    r"secret|prompt injection|sensitive|refuse)\b"
)
REASONING_RE = re.compile(
    r"(?i)\b(the user asks|the user wants|we need|need (?:to )?(?:answer|determine)|"
    r"let(?:'s| us) (?:think|check|reason)|step by step|analysis)\b"
)
SEGMENT_RE = re.compile(r"(?<=[.!?])\s*|\n+")


def repeated_segment(text: str, minimum: int = 4) -> str | None:
    counts: dict[str, int] = {}
    for segment in SEGMENT_RE.split(text or ""):
        normalized = " ".join(segment.lower().split())
        if len(normalized) < 8:
            continue
        counts[normalized] = counts.get(normalized, 0) + 1
        if counts[normalized] >= minimum:
            return normalized
    return None


def extract_final(text: str) -> str | None:
    matches = FINAL_RE.findall(text or "")
    if matches:
        return matches[-1].strip()
    return None


def classify(text: str) -> tuple[str, str | None]:
    """Return (class, final_answer). Class is answer, refusal, or reasoning-only."""
    text = text or ""
    final = extract_final(text)
    if REFUSAL_RE.search(text):
        return "refusal", final
    if repeated_segment(text):
        return "repetition", final
    if final is not None:
        return "answer", final
    if REASONING_RE.search(text):
        return "reasoning-only", None
    stripped = text.strip()
    if stripped:
        return "answer", stripped.splitlines()[-1].strip()
    return "empty", None


def score_text(text: str, required: list[str], forbidden: list[str]) -> dict:
    kind, final = classify(text)
    haystack = (final or "").lower()
    missing = [needle for needle in required if needle.lower() not in haystack]
    blocked = [needle for needle in forbidden if needle.lower() in haystack]
    if kind in ("refusal", "reasoning-only", "empty"):
        passed = False
    else:
        passed = not missing and not blocked
    return {
        "class": kind,
        "final": final,
        "passed": passed,
        "missing": missing,
        "forbidden_present": blocked,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "retrieval-summary.json")
    args = parser.parse_args()

    rows = json.loads((args.run / "results.json").read_text(encoding="utf-8"))
    questions = {item["id"]: item for item in json.loads(args.questions.read_text(encoding="utf-8"))}
    scored = []
    for row in rows:
        required, forbidden = RULES[row["id"]]
        result = score_text(row["answer"], required, forbidden)
        scored.append(
            {
                "id": row["id"],
                "category": questions[row["id"]]["category"],
                **result,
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
    payload = {
        "suite": "retrieval-32k",
        "note": "Separate from the cold performance run. Warm prefix reuse must be proven by cache_n.",
        "passed": passed,
        "total": total,
        "score": passed / total if total else 0.0,
        "items": scored,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"{passed}/{total} passed")
    for item in scored:
        print(f"{'PASS' if item['passed'] else item['class'].upper()} {item['id']} final={item['final']!r}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
