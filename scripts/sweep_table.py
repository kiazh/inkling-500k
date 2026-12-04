"""Parse the ctx sweep and fit the measured context slope.

Reads results/raw/quality-500k/sweep/{16k,32k,64k,128k,500k}*.{md,log}. One
question (k01), decode 128, temp 0, identical flags. Prints p50/p95/tok/s/TTFT/
cold and the least-squares ms per 100K tokens. CPU only.
"""
import glob
import os
import re
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW = os.path.join(ROOT, "results", "raw", "quality-500k", "sweep")
CELLS = [("16K", 16384, "16k-q16d3"), ("32K", 32768, "32k-c7"), ("64K", 65536, "64k-c7"),
         ("128K", 131072, "128k-c7"), ("500K", 499995, "500k-srv30")]


def cell(name):
    log = os.path.join(RAW, name + ".log")
    if not os.path.exists(log):
        return None
    t = open(log, encoding="utf-8", errors="replace").read()
    md = os.path.join(RAW, name + ".md")
    if os.path.exists(md):
        t += open(md, encoding="utf-8", errors="replace").read()
    p50 = [int(x) for x in re.findall(r"p50 (\d+) ms", t)]
    p95 = [int(x) for x in re.findall(r"p95 (\d+) ms", t)]
    tok = [float(x) for x in re.findall(r"= ([\d.]+) tok/s", t)]
    ttft = [int(x) for x in re.findall(r"TTFT (\d+) ms", t)]
    cold = [float(x) for x in re.findall(r"cold [\d.]+ MB \(([\d.]+) MB/tok\)", t)]
    first = [int(x) for x in re.findall(r"first answer tok (\d+)", t)]
    stride = re.findall(r"source stride (\d+), target stride (\d+), n_keys (\d+)", t)
    return dict(p50=p50[0] if p50 else None, p95=p95[0] if p95 else None,
                tok=tok[0] if tok else None, ttft=ttft[0] if ttft else None,
                cold=cold[-1] if cold else None, first=first[0] if first else None,
                stride=stride[0] if stride else None)


rows = []
for label, ctx, name in CELLS:
    r = cell(name)
    rows.append((label, ctx, name, r))

print("| ctx | p50 ms | p95 ms | tok/s | TTFT ms | cold MB/tok | first tok | stride |")
print("|---|---:|---:|---:|---:|---:|---:|---|")
for label, ctx, name, r in rows:
    if not r:
        print(f"| {label} | - | - | - | - | - | - | - |")
        continue
    stg = f"{r['stride'][0]}->{r['stride'][1]}" if r["stride"] else "-"
    print(f"| {label} | {r['p50']} | {r['p95']} | {r['tok']:.2f} | {r['ttft']} | "
          f"{r['cold']:.1f} | {r['first']} | {stg} |")

pts = [(ctx, r["p50"]) for _, ctx, _, r in rows if r and r["p50"]]
if len(pts) >= 2:
    xs = [c / 100000.0 for c, _ in pts]
    ys = [p for _, p in pts]
    xm, ym = st.mean(xs), st.mean(ys)
    b = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sum((x - xm) ** 2 for x in xs)
    a = ym - b * xm
    print(f"\nfit all {len(pts)}: p50 = {a:.1f} + {b:.2f} ms per 100K tokens")
    if len(pts) >= 3:
        xs2, ys2 = xs[:-1], ys[:-1]
        if len(xs2) >= 2:
            xm2, ym2 = st.mean(xs2), st.mean(ys2)
            b2 = sum((x - xm2) * (y - ym2) for x, y in zip(xs2, ys2)) / sum((x - xm2) ** 2 for x in xs2)
            print(f"fit 16K-128K: {b2:.2f} ms per 100K (model 3.20)")
    if pts[0][0] and pts[3][0]:
        print(f"16K->128K delta {pts[3][1] - pts[0][1]:.0f} ms = "
              f"{(pts[3][1] - pts[0][1]) / 1.12:.2f} ms per 100K (model 3.74 for 1.12 x 100K)")
