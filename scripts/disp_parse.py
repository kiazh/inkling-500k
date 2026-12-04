import collections
import re
import sys

p = sys.argv[1] if len(sys.argv) > 1 else "results/raw/disp/m1-all.log"
c = collections.Counter()
kinds = collections.Counter()
for line in open(p, encoding="utf-8", errors="ignore"):
    m = re.search(r"m1-audit (gemv|gemm) (\S+)\s+grid", line)
    if m:
        kinds[m.group(1)] += 1
        c[(m.group(1), m.group(2))] += 1
print("total", sum(c.values()), dict(kinds))
for k, v in c.most_common(30):
    print(v, k[0], k[1])
