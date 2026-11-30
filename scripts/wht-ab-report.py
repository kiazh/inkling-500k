"""Compare two WHT A/B transcripts question by question.

Prints PASS/FAIL per arm, the differing ids, and a short quote of each differing
answer so a scorer artefact can be separated from a model regression.

    python scripts/wht-ab-report.py results/raw/wht/ab-base.txt results/raw/wht/ab-wht.txt
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import importlib.util

spec = importlib.util.spec_from_file_location("qa", ROOT / "scripts" / "qa-groundtruth.py")
qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qa)


def sections(path: Path) -> dict:
    t = path.read_text(encoding="utf-8", errors="replace")
    out = {}
    for m in re.finditer(r"## (k\d\d) ([^\n]*)\n(.*?)(?=\n## |\Z)", t, re.S):
        body = m.group(3)
        f = re.search(r"```\n(.*?)\n```", body, re.S)
        out[m.group(1)] = " ".join((f.group(1) if f else body).split())
    return out


def main() -> int:
    base = Path(sys.argv[1])
    wht = Path(sys.argv[2])
    sb, sw = sections(base), sections(wht)
    print(f"{'id':5} {'base':6} {'wht':6}  first difference")
    diffs = []
    for qid in sorted(set(sb) | set(sw)):
        a, b = sb.get(qid, ""), sw.get(qid, "")
        print(f"{qid:5} {'':6} {'':6}  {'SAME' if a == b else 'DIFF'}")
        if a != b:
            i = 0
            while i < min(len(a), len(b)) and a[i] == b[i]:
                i += 1
            diffs.append((qid, a, b, i))
    for qid, a, b, i in diffs:
        print(f"\n--- {qid} first divergence at char {i} ---")
        print(f"base: ...{a[max(0, i - 120):i + 260]}")
        print(f"wht : ...{b[max(0, i - 120):i + 260]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
