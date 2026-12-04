"""Build the m=1 coding-context table from the serve logs.

Reads results/raw/quality-500k/ctx{16,32,64,128}k-*.log and .score.txt.
Reports median p50, median TTFT, mean tok/s over the decoded answers, the QA
score, and the model/loader lines. CPU only.
"""
import glob
import os
import re
import statistics as st

RAW = os.path.join(os.path.dirname(__file__), "..", "results", "raw", "quality-500k")


def parse(name):
    log = os.path.join(RAW, name + ".log")
    if not os.path.exists(log):
        return None
    txt = open(log, encoding="utf-8", errors="replace").read()
    p50 = [int(m) for m in re.findall(r"p50 (\d+) ms", txt)]
    ttft = [int(m) for m in re.findall(r"TTFT (\d+) ms", txt)]
    toks = [float(m) for m in re.findall(r"= ([\d.]+) tok/s", txt)]
    alloc = re.findall(r"total setup [\d.]+ s, allocated ([\d.]+) GB", txt)
    dev = re.findall(r"device-local ([\d.]+) GB", txt)
    stride = re.findall(r"source stride (\d+), target stride (\d+), n_keys (\d+)", txt)
    score = None
    sc = os.path.join(RAW, name + ".score.txt")
    if os.path.exists(sc):
        m = re.search(r"score:\s*(\d+)/(\d+)", open(sc, encoding="utf-8", errors="replace").read())
        if m:
            score = f"{m.group(1)}/{m.group(2)}"
    return dict(name=name, p50=p50, ttft=ttft, toks=toks, alloc=alloc, dev=dev,
                stride=stride, score=score)


rows = []
for name in ("ctx16k-q16d3", "ctx32k-c7", "ctx64k-c7", "ctx128k-c7"):
    r = parse(name)
    if not r:
        rows.append((name, None))
        continue
    rows.append((name, r))

print("| arm | p50 median | TTFT median | mean tok/s | QA | allocated | device-local | stride |")
print("|---|---:|---:|---:|---:|---:|---:|---|")
for name, r in rows:
    if not r:
        print(f"| {name} | - | - | - | - | - | - | - |")
        continue
    p50 = st.median(r["p50"]) if r["p50"] else float("nan")
    ttft = st.median(r["ttft"]) if r["ttft"] else float("nan")
    tok = st.mean(r["toks"]) if r["toks"] else float("nan")
    stride = r["stride"][0] if r["stride"] else ("-", "-", "-")
    print(f"| {name} | {p50:.0f} ms | {ttft:.0f} ms | {tok:.2f} | {r['score'] or '-'} | "
          f"{r['alloc'][0] if r['alloc'] else '-'} GB | {r['dev'][0] if r['dev'] else '-'} GB | "
          f"{stride[0]} -> {stride[1]} ({stride[2]}) |")
    print(f"  n_answers={len(r['p50'])} n_ttft={len(r['ttft'])} p50_all={r['p50']}")
