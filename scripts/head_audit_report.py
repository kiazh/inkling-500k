#!/usr/bin/env python3
"""head_audit_report: join the byte census, the 16K phase benches and the QA.

Reads results/raw/head-audit/{bench-all,bench-head,bench-head2}.err and
qa-*.score.txt plus the output of scripts/head_dense_census.py. Emits Markdown
tables for docs/head-dense-audit.md. CPU only.
"""
import re
import subprocess
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "results" / "raw" / "head-audit"
CENSUS = Path(__file__).resolve().parent / "head_dense_census.py"


def read(name):
    p = RAW / name
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def census():
    out = subprocess.run([sys.executable, str(CENSUS),
                          r"models\Inkling-2-Mini-UD-IQ2_XXS.gguf", "--ctx", "16384"],
                         capture_output=True, text=True, check=True).stdout
    rows = {}
    for line in out.splitlines():
        m = re.match(r"^(\w+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%", line)
        if m and m.group(1) != "term":
            rows[m.group(1)] = dict(bytes=int(m.group(2)), mb=float(m.group(3)),
                                    gb=float(m.group(4)), share=float(m.group(5)))
    total = None
    for line in out.splitlines():
        m = re.match(r"^TOTAL\s+(\d+)\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            total = dict(bytes=int(m.group(1)), mb=float(m.group(2)), gb=float(m.group(3)))
    return rows, total


def parse_bench_all():
    t = read("bench-all.err")
    visit = {}
    m = re.search(r"visit-bench baseline\s+([\d.]+) ms/token", t)
    base = float(m.group(1)) if m else None
    for name, ms in re.findall(r"visit-bench (\w+)\s+([\d.]+) ms/token", t):
        visit[name] = float(ms)
    rpt = {}
    for name, occ, n1, n5, slope, us in re.findall(
            r"rpt (\w+)\s+occ\s+(\d+) n1\s+([\d.]+) n5\s+([\d.]+) slope\s+([-\d.]+) ms/tok\s+([-\d.]+) us/occ", t):
        rpt[name] = dict(occ=int(occ), slope=float(slope), us=float(us))
    cum = []
    for name, p50, drop in re.findall(r"cum (-\w+)\s+p50\s+([\d.]+) ms\s+drop\s+([\d.]+) ms", t):
        cum.append((name, float(p50), float(drop)))
    m = re.search(r"cum residual ([\d.]+) ms", t)
    resid = float(m.group(1)) if m else None
    m = re.search(r"rpt baseline\s+([\d.]+) ms/token", t)
    rpt_base = float(m.group(1)) if m else None
    m = re.search(r"rpt sum of slopes ([\d.]+) ms.*?=\s*([\d.]+) ms/token", t)
    rpt_sum = float(m.group(2)) if m else None
    counts = {}
    m = re.search(r"visit-bench baseline.*?dispatch\s+([\d.]+)/tok.*?barrier\s+([\d.]+)/tok.*?copy\s+([\d.]+)/tok", t)
    if m:
        counts = dict(dispatch=float(m.group(1)), barrier=float(m.group(2)), copy=float(m.group(3)))
    return dict(base=base, visit=visit, rpt=rpt, cum=cum, resid=resid,
                rpt_base=rpt_base, rpt_sum=rpt_sum, counts=counts)


def parse_head():
    t = read("bench-head.err")
    out = {}
    m = re.search(r"head-check hot\s+([\d.]+) ms\s+([\d.]+) GB/s", t)
    if m:
        out["hot_ms"], out["hot_gbs"] = float(m.group(1)), float(m.group(2))
    m = re.search(r"head-check cold\s+total\s+([\d.]+) ms fill\s+([\d.]+) ms -> net ([\d.]+) ms\s+([\d.]+) GB/s", t)
    if m:
        out["cold_total"], out["fill"], out["cold_ms"], out["cold_gbs"] = map(float, m.groups())
    m = re.search(r"head-check tail\s+mix\+norm\+soft\+argmax ([\d.]+) ms/token", t)
    if m:
        out["tail_ms"] = float(m.group(1))
    return out


def parse_head2():
    t = read("bench-head2.err")
    out = {}
    for label, hot, hg, cold, cg in re.findall(
            r"head2 (\w+): hot\s+([\d.]+) ms \(([\d.]+) GB/s\)\s+cold net ([\d.]+) ms \(([\d.]+) GB/s\)", t):
        out[label] = dict(hot=float(hot), hot_gbs=float(hg), cold=float(cold), cold_gbs=float(cg))
    return out


def parse_qa():
    out = {}
    for name in ("qa-base", "qa-fix", "qa-f16ctl"):
        t = read(f"{name}.score.txt")
        m = re.search(r"score:\s*(\d+)/(\d+)", t)
        if m:
            out[name] = (int(m.group(1)), int(m.group(2)))
        fails = re.findall(r"^(k\d+)\s+\S+\s+FAIL", t, re.M)
        out[name + "-fails"] = fails
    return out


def main():
    c, total = census()
    b = parse_bench_all()
    h = parse_head()
    h2 = parse_head2()
    qa = parse_qa()

    print("## Census at 16K (bytes/token)\n")
    print("| term | MB | GB | share |")
    print("|---|---:|---:|---:|")
    for k in ("experts", "attn_pre", "attn_post", "head", "control", "attn_kv", "router", "activations", "embed"):
        if k in c:
            print(f"| {k} | {c[k]['mb']:.2f} | {c[k]['gb']:.4f} | {c[k]['share']:.1f}% |")
    if total:
        print(f"| **total** | **{total['mb']:.1f}** | **{total['gb']:.3f}** | |")

    print("\n## Phase table (16K token)\n")
    if b["base"]:
        print(f"visit baseline {b['base']:.2f} ms/token; rpt baseline "
              f"{b['rpt_base']:.2f} ms; counts {b['counts']}\n")
    print("| phase | rpt ms | rpt us/occ | visit delta ms |")
    print("|---|---:|---:|---:|")
    order = sorted(b["rpt"].items(), key=lambda kv: -kv[1]["slope"])
    base = b["base"] or 0.0
    for name, v in order:
        vd = f"{base - b['visit'][name]:.2f}" if name in b["visit"] else ""
        print(f"| {name} | {v['slope']:.2f} | {v['us']:.1f} | {vd} |")

    print("\n## Cumulative ablation\n")
    print("| removed | p50 ms | drop ms |")
    print("|---|---:|---:|")
    for name, p50, drop in b["cum"]:
        print(f"| {name} | {p50:.2f} | {drop:.2f} |")
    if b["resid"] is not None:
        print(f"| residual | | {b['resid']:.2f} |")

    print("\n## Head\n")
    print(f"head bench: {h}")
    print(f"head2 kernels: {h2}")

    print("\n## QA (16K, fixed seed, q16d3)\n")
    for name in ("qa-base", "qa-fix", "qa-f16ctl"):
        if name in qa:
            n, d = qa[name]
            print(f"- {name}: **{n}/{d}** fails={qa.get(name + '-fails')}")


if __name__ == "__main__":
    main()
