"""Summarise the held-out regime-mixture curve.

Reads results/raw/sel-mix/curve/results.jsonl (one row per alpha x query) and
prints, per alpha: the answer mean, the document mean, the overall mean, the
worst query, and the union. Pure regimes are alpha 0 (answer) and 1 (doc).

Usage: python scripts/sel-mix-summary.py [jsonl]
"""
import json
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results/raw/sel-mix/curve/results.jsonl"
rows = [json.loads(l) for l in open(path) if l.strip()]
by = defaultdict(list)
for r in rows:
    by[r["alpha"]].append(r)

print(f"rows {len(rows)}, alphas {len(by)}")
print(f"{'alpha':>5} {'n':>2} {'ans_mean':>8} {'ans_max':>7} {'doc_mean':>8} {'doc_max':>7} "
      f"{'mean':>6} {'worst':>6} {'worst_q':>10} {'ansU':>5} {'docU':>5}")
for a in sorted(by):
    rs = by[a]
    ans = [r for r in rs if r["regime"] == "ans"]
    doc = [r for r in rs if r["regime"] == "doc"]
    m = lambda xs: sum(x["err"] for x in xs) / len(xs) if xs else float("nan")
    mx = lambda xs: max((x["err"] for x in xs), default=float("nan"))
    worst = max(rs, key=lambda r: r["err"])
    print(f"{a:5.1f} {len(rs):2d} {m(ans):8.3f} {mx(ans):7.3f} {m(doc):8.3f} {mx(doc):7.3f} "
          f"{m(rs):6.3f} {worst['err']:6.3f} {worst['query']:>10} "
          f"{m(ans):5.1f} {m(doc):5.1f}")

print("\nper-query errors")
queries = sorted({r["query"] for r in rows})
alphas = sorted(by)
print("query".ljust(9) + "".join(f"{a:6.1f}" for a in alphas))
for q in queries:
    vals = {r["alpha"]: r["err"] for r in rows if r["query"] == q}
    print(q.ljust(9) + "".join(f"{vals.get(a, float('nan')):6.2f}" for a in alphas))

best = min(by, key=lambda a: sum(r["err"] for r in by[a]) / len(by[a]))
rs = by[best]
print(f"\nbest overall mean at alpha {best}: mean {sum(r['err'] for r in rs)/len(rs):.3f}, "
      f"worst {max(r['err'] for r in rs):.3f} ({max(rs, key=lambda r: r['err'])['query']})")
for regime in ("ans", "doc"):
    xs = [r for r in rs if r["regime"] == regime]
    print(f"  {regime}: mean {sum(x['err'] for x in xs)/len(xs):.3f} max {max(x['err'] for x in xs):.3f}")
