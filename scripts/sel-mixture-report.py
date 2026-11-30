"""Render the measured Sigma_mix curve from sweep.csv.

Prints a Markdown table plus the gate arithmetic.  It does not invent a point:
every cell is a measured `out err` from an audit log.
"""
import csv
import statistics
import sys

PATH = "results/raw/sel-fit/mixture/sweep.csv"
QUERIES = ["doc-t0", "ans-t1500", "ans-t3000", "ans-t4000"]
LABEL = {"doc-t0": "doc t0", "ans-t1500": "ans t1500", "ans-t3000": "ans t3000",
         "ans-t4000": "ans t4000"}


def load(path=PATH):
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows[(float(r["alpha"]), r["query"])] = float(r["err_pct"])
    return rows


def main():
    rows = load()
    alphas = sorted({a for a, _ in rows})
    have = [a for a in alphas if all((a, q) in rows for q in QUERIES)]
    print("| alpha | " + " | ".join(LABEL[q] for q in QUERIES) + " | mean | worst |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for a in have:
        v = [rows[(a, q)] for q in QUERIES]
        print(f"| {a:.1f} | " + " | ".join(f"{x:.2f}" for x in v) +
              f" | **{statistics.mean(v):.2f}** | {max(v):.2f} |")
    best = min(have, key=lambda a: statistics.mean(rows[(a, q)] for q in QUERIES))
    print(f"\nbest global alpha {best:.1f}: mean "
          f"{statistics.mean(rows[(best, q)] for q in QUERIES):.2f}, "
          f"worst {max(rows[(best, q)] for q in QUERIES):.2f}")

    # per-visit: doc positions use the alpha with the lowest doc error,
    # generated positions use pure answer (alpha=0).
    doc_best = min(have, key=lambda a: rows[(a, "doc-t0")])
    pv = [rows[(doc_best, "doc-t0")]] + [rows[(0.0, q)] for q in QUERIES[1:]]
    print(f"per-visit choice: doc alpha {doc_best:.1f} ({pv[0]:.2f}%) + answer alpha 0.0 "
          f"({pv[1]:.2f}, {pv[2]:.2f}, {pv[3]:.2f})")
    print(f"  mean {statistics.mean(pv):.2f}, worst {max(pv):.2f}")

    # leave-one-query-out alpha selection over the global mixture
    loo = []
    for i, q in enumerate(QUERIES):
        others = [x for x in QUERIES if x != q]
        a = min(have, key=lambda a: statistics.mean(rows[(a, x)] for x in others))
        loo.append(rows[(a, q)])
        print(f"  LOO {q}: alpha* {a:.1f}, held error {rows[(a,q)]:.2f}")
    print(f"LOO global-mixture mean {statistics.mean(loo):.2f}, worst {max(loo):.2f}")


if __name__ == "__main__":
    main()
