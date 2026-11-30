"""Split the 500K QA fixture into a matched fit half and a held-out gate half.

The first attempt fitted on k01-k10 (the 16K opening questions). That is a
regime shift, not a holdout: at the same union, ans-t1000 reads 9.43% against
6.42% with the n-question fit. Opening questions attend differently from
deep-document answer generation.

This split keeps the distribution:
  fit  = n11..n20   (dump the decode queries at 500K)
  gate = n01..n10   (disjoint questions, same document and category mix)

Outputs:
  fixtures/qa-500k-fit.tsv    (id, question, 0) for serve --questions
  fixtures/qa-500k-gate.tsv   gate questions
  fixtures/qa-500k-gate.json  gate fixture subset for qa-groundtruth.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "fixtures" / "qa-groundtruth-500k.json"
FIT_TSV = ROOT / "fixtures" / "qa-500k-fit.tsv"
GATE_TSV = ROOT / "fixtures" / "qa-500k-gate.tsv"
GATE_JSON = ROOT / "fixtures" / "qa-500k-gate.json"


def tsv(path: Path, qs: list[dict]) -> None:
    lines = ["# id\tquestion\tids (0 = rebuild from the chat wrapper)"]
    for q in qs:
        text = " ".join(q["question"].split())
        if "\t" in text:
            raise SystemExit(f"{q['id']}: tab in question text")
        lines.append(f"{q['id']}\t{text}\t0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    fx = json.loads(SRC.read_text(encoding="utf-8"))
    qs = fx["questions"]
    if len(qs) < 20:
        raise SystemExit(f"expected 20 questions, found {len(qs)}")
    # Stratified by category so both halves keep the mix. The fixture is
    # ordered n01-05, p01-05, num01-04, r01-03, s01-03.
    want_gate = ["n01", "n02", "n03", "p01", "p02", "p03", "num01", "num02", "r01", "s01"]
    want_fit = ["n04", "n05", "p04", "p05", "num03", "num04", "r02", "r03", "s02", "s03"]
    by_id = {q["id"]: q for q in qs}
    missing = [i for i in want_gate + want_fit if i not in by_id]
    if missing:
        raise SystemExit(f"missing ids: {missing}")

    gate = [by_id[i] for i in want_gate]
    fit = [by_id[i] for i in want_fit]
    tsv(GATE_TSV, gate)
    tsv(FIT_TSV, fit)
    gate_fx = dict(fx)
    gate_fx["name"] = fx.get("name", "war-and-peace-500k") + "-gate-n01-n10"
    gate_fx["questions"] = gate
    GATE_JSON.write_text(json.dumps(gate_fx, indent=2) + "\n", encoding="utf-8")
    print(f"gate {len(gate)} -> {GATE_TSV.name}, {GATE_JSON.name}")
    print(f"fit  {len(fit)} -> {FIT_TSV.name}")


if __name__ == "__main__":
    main()
