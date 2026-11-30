"""Expert-union multiplier for a k-token speculative verify pass.

CPU only. Reads the measured serve-500k route trace (top-8 per visit per token)
and reports, for k = 1..8 consecutive token positions, the size of the routed
expert union per visit relative to k*8 (= what k independent m=1 passes read).

The expert weight bytes of a pass scale with the union, not with k*8, because a
verify pass runs each distinct expert once per visit for up to k query rows.
"""
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else \
    "results/raw/expert-pin/baseline-sampled.trace"

# token -> visit -> frozenset(expert ids)
tok_visits = defaultdict(dict)
visit_layer = {}
with open(path) as f:
    for ln in f:
        if ln.startswith("#"):
            continue
        p = ln.split()
        if len(p) != 12:
            continue
        t, v, layer, pas = map(int, p[:4])
        ex = frozenset(map(int, p[4:]))
        tok_visits[t][v] = ex
        visit_layer[v] = (layer, pas)

tokens = sorted(tok_visits)
n_vis = len(visit_layer)
print(f"trace: {len(tokens)} tokens, {n_vis} visits")

# Sanity: every token should have all visits.
missing = [t for t in tokens if len(tok_visits[t]) != n_vis]
print(f"tokens missing visits: {len(missing)}")

for k in range(1, 9):
    ratios = []
    unions = []
    for i in range(0, len(tokens) - k + 1, k):
        ts = tokens[i:i + k]
        tot_u = 0
        tot_full = 0
        for v in visit_layer:
            u = set()
            for t in ts:
                u |= tok_visits[t].get(v, frozenset())
            tot_u += len(u)
            tot_full += 8 * len(ts)
        ratios.append(tot_u / tot_full)
        unions.append(tot_u / len(ts))
    ratios.sort()
    n = len(ratios)
    mean = sum(ratios) / n
    print(f"k={k}: union/(k*8) mean {mean:.3f} p50 {ratios[n//2]:.3f} "
          f"p95 {ratios[int(n*0.95)]:.3f}  | experts/visit/token {sum(unions)/len(unions):.2f}")
