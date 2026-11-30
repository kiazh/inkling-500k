"""Summarise the as-before held-out mixture sweep.

Reads results/raw/sel-fit/mixture/sweep.csv (alpha,query,union_pool,union_all,
err_pct,cos,p_tail,margin_ratio,log) and prints per alpha: answer mean/max,
doc mean/max, overall mean, worst query. The audited queries are excluded from
the fit (disjoint), which is the "as before" holdout; the fit still contains the
question-prefill tokens (see docs, section 10).
"""
import csv
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results/raw/sel-fit/mixture/sweep.csv"
rows = []
for r in csv.DictReader(open(path)):
    try:
        rows.append({"alpha": float(r["alpha"]), "query": r["query"],
                     "union": float(r["union_pool"]), "err": float(r["err_pct"]),
                     "cos": float(r["cos"])})
    except (ValueError, KeyError):
        pass
by = defaultdict(list)
for r in rows:
    by[r["alpha"]].append(r)

print(f"rows {len(rows)}, alphas {len(by)}")
print(f"{'alpha':>5} {'n':>2} {'ans_mean':>8} {'ans_max':>7} {'doc_mean':>8} {'doc_max':>7} "
      f"{'mean':>6} {'worst':>6} {'worst_q':>9} {'U':>5}")
for a in sorted(by):
    rs = by[a]
    ans = [r for r in rs if r["query"].startswith("ans")]
    doc = [r for r in rs if r["query"].startswith("doc")]
    m = lambda xs: sum(x["err"] for x in xs) / len(xs) if xs else float("nan")
    mx = lambda xs: max((x["err"] for x in xs), default=float("nan"))
    w = max(rs, key=lambda r: r["err"])
    print(f"{a:5.2f} {len(rs):2d} {m(ans):8.3f} {mx(ans):7.3f} {m(doc):8.3f} {mx(doc):7.3f} "
          f"{m(rs):6.3f} {w['err']:6.3f} {w['query']:>9} {m(rs):5.1f}")

print("\nper-query")
qs = sorted({r["query"] for r in rows})
alphas = sorted(by)
print("query".ljust(10) + "".join(f"{a:7.2f}" for a in alphas))
for q in qs:
    vals = {r["alpha"]: r["err"] for r in rows if r["query"] == q}
    print(q.ljust(10) + "".join(f"{vals.get(a, float('nan')):7.2f}" for a in alphas))

best = min(by, key=lambda a: sum(r["err"] for r in by[a]) / len(by[a]))
rs = by[best]
print(f"\nbest mean at alpha {best}: {sum(r['err'] for r in rs)/len(rs):.3f}, "
      f"worst {max(r['err'] for r in rs):.3f} ({max(rs, key=lambda r: r['err'])['query']})")
