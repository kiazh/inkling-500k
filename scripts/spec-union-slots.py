"""Per-visit union size for k-token verify (slot-pressure check).

The serve-500k expert bank holds 26 tail slots per layer (TAIL_SLOTS_DEFAULT).
A verify pass over k consecutive positions routes up to k*8 experts per visit;
if the union fits in the tail, the pass needs no new cold traffic.
"""
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else \
    "results/raw/expert-pin/baseline-sampled.trace"
tok_visits = defaultdict(dict)
with open(path) as f:
    for ln in f:
        if ln.startswith("#"):
            continue
        p = ln.split()
        if len(p) != 12:
            continue
        t, v = int(p[0]), int(p[1])
        tok_visits[t][v] = frozenset(map(int, p[4:]))
tokens = sorted(tok_visits)
n_vis = len(tok_visits[tokens[0]])

for k in (1, 2, 3, 4, 6, 8):
    sizes = []
    for i in range(0, len(tokens) - k + 1, k):
        ts = tokens[i:i + k]
        for v in range(n_vis):
            u = set()
            for t in ts:
                u |= tok_visits[t][v]
            sizes.append(len(u))
    sizes.sort()
    n = len(sizes)
    over26 = sum(1 for s in sizes if s > 26) / n
    over32 = sum(1 for s in sizes if s > 32) / n
    print(f"k={k}: union/visit mean {sum(sizes)/n:.2f} p50 {sizes[n//2]} "
          f"p95 {sizes[int(n*.95)]} max {sizes[-1]}  >26 slots {over26*100:.1f}%  >32 {over32*100:.1f}%")
