#!/usr/bin/env python3
"""RefineKV tail-centroid tables from results/raw/refine/refine-c*.csv.

Pure stdlib. Emits markdown to stdout:
  1. the 10/15/20% union rows (exact union) with bytes and time
  2. the gate frontier: minimum total B/key (as an effective union) for <=4.56%
  3. centroid vs byte-matched plain selection
  4. sink + recent
"""
import csv
import glob
import os
import sys

GATE = 4.56
B_KEY = 160.0
KEYS = 500_000.0
HVIS = 64.0
BW = 233.0
SCAN = 2.02
NONKV = 39.6
ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "raw", "refine")


def load():
    ser = {}
    for p in glob.glob(os.path.join(ROOT, "refine-c*.csv")):
        if "gain" in os.path.basename(p) or "lam" in os.path.basename(p) or "fit" in os.path.basename(p):
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                k = (r["arm"], r["tail"], int(r["chunk"]))
                ser.setdefault(k, []).append(
                    dict(
                        eff=float(r["eff_union"]),
                        union=float(r["union"]),
                        err=float(r["out_err"]),
                        cos=float(r["cos"]),
                        gb=float(r["gb_token"]),
                        attn=float(r["attn_ms"]),
                        tok=float(r["token_ms"]),
                        toks=float(r["toks"]),
                        mass=float(r["mass"]),
                        tcap=float(r["tail_mass_captured"]),
                        f=float(r["f"]),
                        cent=float(r["cent_Bkey"]),
                    )
                )
    for v in ser.values():
        v.sort(key=lambda x: x["eff"])
    return ser


def interp_at(rows, key, target):
    """linear interpolation of err at a given effective union"""
    if target <= rows[0][key]:
        return rows[0]["err"]
    if target >= rows[-1][key]:
        return rows[-1]["err"]
    for a, b in zip(rows, rows[1:]):
        if a[key] <= target <= b[key]:
            if b[key] == a[key]:
                return a["err"]
            t = (target - a[key]) / (b[key] - a[key])
            return a["err"] + t * (b["err"] - a["err"])
    return rows[-1]["err"]


def crossing(rows, gate=GATE):
    """smallest effective union whose error is <= gate (linear interpolation)"""
    for a, b in zip(rows, rows[1:]):
        if a["err"] <= gate:
            return a["eff"], a
        if b["err"] <= gate:
            t = (a["err"] - gate) / (a["err"] - b["err"])
            return a["eff"] + t * (b["eff"] - a["eff"]), b
    if rows and rows[-1]["err"] <= gate:
        return rows[-1]["eff"], rows[-1]
    return None, None


def fmt_pct(x):
    return f"{100 * x:.2f}%"


def main():
    ser = load()
    if not ser:
        print("no rows", file=sys.stderr)
        return 1
    chunks = sorted({k[2] for k in ser})

    print("## 1. Union targets (exact-key union; centroid bytes included in the total)\n")
    print("| chunk | arm | tail | f | exact union | B/key exact | B/key centroid | eff union | GB/tok | attn ms | tok ms | tok/s | err | cos |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in chunks:
        for arm in ("pq88w", "exact"):
            tails = [k[1] for k in ser if k[0] == arm and k[2] == c]
            for tail in ("none", "chunk-100"):
                k = (arm, tail, c)
                if k not in ser:
                    continue
                rows = ser[k]
                for target in (0.10, 0.15, 0.20):
                    # find the measured row with union closest to target
                    best = min(rows, key=lambda r: abs(r["union"] - target))
                    if abs(best["union"] - target) > 0.012:
                        continue
                    print(
                        f"| {c} | {arm} | {tail} | {best['f']:.3f} | {fmt_pct(best['union'])} | "
                        f"{best['eff'] * B_KEY - best['cent']:.1f} | {best['cent']:.2f} | {fmt_pct(best['eff'])} | "
                        f"{best['gb']:.3f} | {best['attn']:.2f} | {best['tok']:.2f} | {best['toks']:.2f} | "
                        f"{best['err']:.3f}% | {best['cos']:.5f} |"
                    )

    print("\n## 2. Gate frontier: minimum total bytes for <= 4.56% error\n")
    print("| chunk | tail | min eff union | B/key total | GB/tok | attn ms | tok ms | tok/s | err there |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in chunks:
        for tail in ("none", "chunk-100", "chunk-75", "chunk-50", "chunk-25", "chunk-10"):
            k = ("pq88w", tail, c)
            if k not in ser:
                continue
            e, row = crossing(ser[k])
            if e is None:
                print(f"| {c} | {tail} | >{max(r['eff'] for r in ser[k]):.2%} | - | - | - | - | - | never |")
                continue
            b = e * B_KEY
            gb = b * KEYS * HVIS / 1e9
            attn = gb * 1000 / BW + SCAN
            tok = attn + NONKV
            print(f"| {c} | {tail} | {fmt_pct(e)} | {b:.1f} | {gb:.3f} | {attn:.2f} | {tok:.2f} | {1000 / tok:.2f} | {GATE:.2f}% |")

    print("\n## 3. Centroid vs byte-matched plain selection\n")
    print("At identical total B/key, does the centroid beat another f exact keys?\n")
    print("| chunk | tail | eff union | err centroid | err plain @ same bytes | delta |")
    print("|---:|---|---:|---:|---:|---:|")
    for c in chunks:
        plain = ser.get(("pq88w", "none", c))
        if not plain:
            continue
        for tail in ("chunk-100", "chunk-50"):
            k = ("pq88w", tail, c)
            if k not in ser:
                continue
            for target in (0.15, 0.20, 0.25, 0.30):
                a = interp_at(ser[k], "eff", target)
                b = interp_at(plain, "eff", target)
                print(f"| {c} | {tail} | {fmt_pct(target)} | {a:.3f}% | {b:.3f}% | {a - b:+.3f} |")

    print("\n## 4. Sink (first 4) + recent (last 1024) forced exact\n")
    print("| chunk | arm | tail | union | eff union | err | vs same-f plain |")
    print("|---:|---|---|---:|---:|---:|---:|")
    for c in chunks:
        for arm in ("pq88w", "pq88w+sink"):
            for tail in ("none",):
                k = (arm, tail, c)
                if k not in ser:
                    continue
                for target in (0.10, 0.15, 0.20):
                    best = min(ser[k], key=lambda r: abs(r["union"] - target))
                    if abs(best["union"] - target) > 0.012:
                        continue
                    base = interp_at(ser[("pq88w", "none", c)], "eff", best["eff"])
                    print(
                        f"| {c} | {arm} | {tail} | {fmt_pct(best['union'])} | {fmt_pct(best['eff'])} | "
                        f"{best['err']:.3f}% | {best['err'] - base:+.3f} |"
                    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

