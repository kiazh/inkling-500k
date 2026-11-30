#!/usr/bin/env python3
"""Derive ports-sel-fixed.csv from ports-sel.csv.

The first build of `run_select` accumulated the per-head sums (3 heads) without
dividing by 3, so the `recall` and `mass` columns in ports-sel.csv are 3x too
large. `out_err` and `union` are per-pair means and are unaffected. This script
does not touch the raw file; it writes the corrected view and says so in the
first line.
"""
import csv, io, os

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(D, "results", "raw", "ports")
src = os.path.join(RAW, "ports-sel.csv")
dst = os.path.join(RAW, "ports-sel-fixed.csv")
rows = list(csv.DictReader(io.open(src, encoding="utf-8", newline="")))
with io.open(dst, "w", encoding="utf-8", newline="") as f:
    f.write("# derived from ports-sel.csv: recall and mass divided by 3 (three-head sum); "
            "err and union unchanged\n")
    w = csv.writer(f)
    w.writerow(["selector", "mm_bytes_key", "f", "recall", "mass", "key_union",
                "page_union", "out_err", "p90", "p99", "worst", "worst_t", "worst_h"])
    for r in rows:
        w.writerow([
            r["selector"], r["mm_bytes_key"], r["f"],
            f'{float(r["recall"]) / 3.0:.4f}', f'{float(r["mass"]) / 3.0:.4f}',
            r["key_union"], r["page_union"], r["out_err"], r["p90"], r["p99"],
            r["worst"], r["worst_t"], r["worst_h"],
        ])
print("wrote", dst)
