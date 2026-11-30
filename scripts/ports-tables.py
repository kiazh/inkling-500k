#!/usr/bin/env python3
"""Turn the attn-ports CSVs into markdown tables for docs/ports-kv.md.

All numbers are measured on results/raw/sparse-128k-final/dump (layer il=5,
128 queries x 24 heads, 129,152 keys) by rust-engine/src/bin/attn-ports.rs.
Nothing here is a projection except the 500K column, which is bytes x 32e6
(500K keys x 8 KV heads x 8 visits).
"""
import csv, glob, os, sys

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(D)
RAW = os.path.join(ROOT, "results", "raw", "ports")


def rows(name):
    p = os.path.join(RAW, name)
    if not os.path.exists(p):
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if not r["config"].startswith("#")]


def gb(bkey):
    return bkey * 32.0e6 / 1.0e9


def table_kv():
    print("### K isolated (V exact)\n")
    print("| K scheme | K B/key | err | cos | 500K K GB |")
    print("|---|---:|---:|---:|---:|")
    for r in rows("ports-k.csv"):
        print(f"| {r['config']} | {float(r['k_bytes']):.0f} | {float(r['mean_err'])*100:.2f}% | "
              f"{float(r['cos']):.6f} | {gb(float(r['k_bytes'])):.2f} |")
    print("\n### V isolated (K exact)\n")
    print("| V scheme | V B/key | err | cos | 500K V GB |")
    print("|---|---:|---:|---:|---:|")
    for r in rows("ports-v.csv"):
        print(f"| {r['config']} | {float(r['v_bytes']):.0f} | {float(r['mean_err'])*100:.2f}% | "
              f"{float(r['cos']):.6f} | {gb(float(r['v_bytes'])):.2f} |")
    print("\n### Joint\n")
    print("| KV scheme | K+V B/key | err | cos | 500K read GB |")
    print("|---|---:|---:|---:|---:|")
    for r in rows("ports-j.csv"):
        tot = float(r["total_bytes"])
        print(f"| {r['config']} | {tot:.0f} | {float(r['mean_err'])*100:.2f}% | "
              f"{float(r['cos']):.6f} | {gb(tot):.2f} |")


KVBYTES = {
    "q4blk32blk32": (72, 72),
    "q4blk32": (72, 66),
    "q4chan32": (72, 66),
    "q3chan32": (56, 50),
    "q3blk32": (56, 50),
    "q2chan32": (40, 34),
    "q2chan32a": (48, 34),
    "q2chan32o2": (44, 34),
    "q2blk32": (40, 34),
    "k4blk32_v3tok": (72, 50),
    "k4blk32_v2tok": (72, 34),
    "k4chan32_v2tok": (72, 34),
    "k3chan32_v2tok": (56, 34),
    "k3tile8_v2tok": (47.5, 34),
}


def table_tile():
    print("### K 2-D scale family (tiles) and asymmetric per-block, V exact\n")
    print("| K scheme | K B/key | err | cos | 500K K GB |")
    print("|---|---:|---:|---:|---:|")
    for r in rows("ports-t.csv"):
        print(f"| {r['config']} | {float(r['k_bytes']):.2f} | {float(r['mean_err'])*100:.2f}% | "
              f"{float(r['cos']):.6f} | {gb(float(r['k_bytes'])):.2f} |")


def table_sel():
    print("### Selectors at exact q4 KV\n")
    print("| selector | mm B/key | f | recall | mass | key union | page union | err | p90 | p99 | worst (t,h) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows("ports-sel.csv"):
        print(f"| {r['selector']} | {float(r['mm_bytes_key']):.1f} | {float(r['f']):.2f} | "
              f"{float(r['recall']):.3f} | {float(r['mass']):.3f} | {float(r['key_union']):.3f} | "
              f"{float(r['page_union']):.3f} | {float(r['out_err']):.2f}% | {float(r['p90']):.2f} | "
              f"{float(r['p99']):.2f} | {float(r['worst']):.2f}% ({r['worst_t']},{r['worst_h']}) |")


def table_comb():
    print("### Selector x KV read (error includes quantisation)\n")
    print("| KV read | sel | mm+f B/key | f | union | err | KV GB/token |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for p in sorted(glob.glob(os.path.join(RAW, "ports-comb-*.csv"))):
        name = os.path.basename(p)[len("ports-comb-"):-len(".csv")]
        kb, vb = KVBYTES.get(name, (None, None))
        if kb is None:
            continue
        for r in rows(os.path.basename(p)):
            if float(r["f"]) not in (0.10, 0.25):
                continue
            un = float(r["page_union"])
            tot = float(r["mm_bytes_key"]) + un * (kb + vb)
            print(f"| {name} ({kb}+{vb}) | {r['selector']} | {tot:.1f} | {float(r['f']):.2f} | "
                  f"{un:.3f} | {float(r['out_err']):.2f}% | {gb(un*(kb+vb)):.2f} |")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "kv"):
        table_kv()
    if which in ("all", "sel"):
        table_sel()
    if which in ("all", "comb"):
        table_comb()
    if which in ("all", "tile"):
        table_tile()
