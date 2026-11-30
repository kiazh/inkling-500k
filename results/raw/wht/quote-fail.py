import re, sys

def sec(path, qid, n=460):
    t = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"## " + qid + r" .*?\n(.*?)(?=\n## |\Z)", t, re.S)
    if not m:
        return "(missing)"
    body = m.group(1)
    f = re.search(r"```\n(.*?)\n```", body, re.S)
    s = f.group(1) if f else body
    return " ".join(s.split())[:n]

for p in ["results/raw/wht/qa16k-wht-b32.txt", "results/raw/wht/seed-b32-base.txt"]:
    print("=====", p)
    for q in ["k06", "k10"]:
        print(q, ":", sec(p, q))
        print()
