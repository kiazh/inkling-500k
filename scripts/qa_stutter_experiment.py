"""Experiment: does the obvious 'stutter fold' scorer fix work?  (CPU only)

The transcripts glue repeated fragments to names ("VerVera", "OtradOTradnoe",
"NesNesvitski", "HippolyHippolyte").  The tempting fix is to collapse an
immediately repeated 3+ char prefix in every word before matching.  This
script applies that fold to both the answer and the fixture phrases and
re-scores the same raw outputs, so the audit can show exactly what it buys
and what it breaks.

Usage: python scripts/qa_stutter_experiment.py
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "c30": ROOT / "results/raw/quality-500k/c30-500k.md",
    "srv30": ROOT / "results/raw/quality-500k/srv30-500k-16kfixture.md",
    "srv30_20q": ROOT / "results/raw/qa-500k/qa-500k-dense-srv30-s11400714819323198485.txt",
}


def load_scorer():
    path = ROOT / "scripts" / "qa-groundtruth.py"
    spec = importlib.util.spec_from_file_location("qa_gt", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qa_gt"] = mod
    spec.loader.exec_module(mod)
    return mod


def stutter_fold(text: str) -> str:
    # "ververa" -> "vera"; "otradotradnoe" -> "otradnoe"; "nesnesvitski" -> ...
    return re.sub(r"\b([a-z]{3,}?)\1([a-z]*)", r"\1\2", text)


def main() -> int:
    qa = load_scorer()
    orig = qa.normalize

    def folded(text: str) -> str:
        return stutter_fold(orig(text))

    qa.normalize = folded
    for name, path in RUNS.items():
        fixture = qa.load_fixture(ROOT / "fixtures" / (
            "qa-gt16k.json" if name != "srv30_20q" else "qa-groundtruth-500k.json"))
        summary = qa.score_transcript(fixture, qa.read_answers(path))
        flips = []
        for row in summary["rows"]:
            q = next(x for x in fixture["questions"] if x["id"] == row["id"])
            base = qa.score_answer(q, row["answer"]) if False else None
            # Re-score with the original normalizer for the baseline.
            qa.normalize = orig
            base = qa.score_answer(q, row["answer"])
            qa.normalize = folded
            if base["passed"] != row["passed"]:
                flips.append(f"{row['id']}:{base['passed']}->{row['passed']}")
        print(f"{name}: {summary['passed']}/{summary['total']}  flips {flips}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
