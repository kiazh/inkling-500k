import re, sys
from collections import Counter

def parse(path):
    blocks = []
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if line == "----------------":
            if cur and cur["ops"]:
                blocks.append(cur)
            cur = {"ops": [], "total": None}
            continue
        if cur is None:
            continue
        if line.startswith("Vulkan Timings") or not line:
            continue
        m = re.match(r"^(.*): (\d+) x ([\d.]+) us = ([\d.]+) us", line)
        if m:
            cur["ops"].append((m.group(1), int(m.group(2)), float(m.group(4))))
            continue
        m = re.match(r"^Total time: ([\d.]+) us", line)
        if m:
            cur["total"] = float(m.group(1))
    if cur and cur["ops"]:
        blocks.append(cur)
    return [b for b in blocks if b["total"]]

bs = parse(sys.argv[1])
print("blocks", len(bs))
for b in bs:
    names = " | ".join(n for n, _, _ in b["ops"])
    sig = []
    if "m=201024" in names:
        sig.append("thead")
    if "k=256" in names and "m=200058" in names:
        sig.append("fold")
    if re.search(r"n=1[ ,]", names):
        sig.append("n1")
    if "FLASH_ATTN" in names:
        sig.append("fa")
    print("%8.2f ms nodes=%4d %s" % (b["total"] / 1000.0, sum(c for _, c, _ in b["ops"]), ",".join(sig)))
