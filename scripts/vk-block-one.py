import re, sys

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
want = int(sys.argv[2]) if len(sys.argv) > 2 else None
for i, b in enumerate(bs):
    nodes = sum(c for _, c, _ in b["ops"])
    if want is not None and i != want:
        continue
    print("block %d total %.2f ms nodes %d" % (i, b["total"] / 1000.0, nodes))
    if want is not None:
        for n, c, us in sorted(b["ops"], key=lambda x: -x[2]):
            print("  %8.2f ms %3dx %s" % (us / 1000.0, c, n))
