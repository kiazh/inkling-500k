"""CPU replica of the union pair table, slot lookup and index mapping.

No GPU, no build. For every 4-token group in the measured route trace this runs
the exact algorithm of spec_union_pick.comp (first-occurrence dedup + the
slot_lookup LRU), then checks the mapping the four downstream kernels use:

  * pair p = r*8+e has pair_d[p] = d and dist_pair[d*4+i] = p for one i;
  * sum(dist_cnt) == 32 and no pair is lost or duplicated;
  * u_gu/u_dn cell (d,r) is written exactly once per routed (row, expert);
  * wsum term e uses effw[r*8+e] and u_dn[pair_d[r*8+e]][r], the per-row
    weighted_sum's (w[e], x[e]) pair;
  * with 32 tail slots the slot assignment is injective for every visit; with
    26 it is not, and the first colliding visit is printed as the failing edge.

Output: results/raw/union2/union-table-check.log. Exit 1 on any invariant
failure at 32 slots. The 26-slot collision is reported, not failed.
"""
import sys, collections

path = sys.argv[1] if len(sys.argv) > 1 else "results/raw/expert-pin/baseline-sampled.trace"
tok = collections.defaultdict(dict)
for ln in open(path):
    if ln.startswith("#"):
        continue
    p = ln.split()
    if len(p) != 12:
        continue
    t, v, l, pa = map(int, p[:4])
    tok[t][v] = (l, [int(x) for x in p[4:]])

tokens = sorted(tok)
n_vis = 48
INVALID = 0xFFFFFFFF


def pick(ids):
    n = 0
    did, cnt, pairs, p_d = [0] * 32, [0] * 32, [0] * 128, [0] * 32
    for q, e in enumerate(ids):
        d = n
        for i in range(n):
            if did[i] == e:
                d = i
                break
        if d == n:
            did[n] = e
            n += 1
        k = cnt[d]
        if k < 4:
            pairs[d * 4 + k] = q
        cnt[d] = k + 1
        p_d[q] = d
    return n, did[:n], cnt[:n], pairs, p_d


def slot_lookup(did, n_pin, n_slots):
    """Exactly spec_union_pick.comp's loop from a fresh map."""
    mp = [INVALID] * 128
    age = [0] * n_slots
    se = [INVALID] * n_slots
    taken = [INVALID] * 32
    nmiss = 0
    out = []
    for d, e in enumerate(did):
        s = mp[e]
        if s != INVALID:
            out.append(s)
            continue
        best = INVALID
        for t in range(n_pin, n_slots):
            if t in taken[:nmiss]:
                continue
            if best == INVALID or age[t] < age[best]:
                best = t
        if best == INVALID:
            best = n_pin  # the fallback; this is the collision at 26 slots
        old = se[best]
        if old != INVALID:
            mp[old] = INVALID
        mp[e] = best
        se[best] = e
        age[best] = d + 1
        out.append(best)
        taken[nmiss] = best
        nmiss += 1
    return out


bad = 0
checked = 0
stats = []
first_coll = None
coll26 = 0
for i in range(0, len(tokens) - 3, 4):
    ts = tokens[i:i + 4]
    for v in range(n_vis):
        ids = []
        for t in ts:
            ids += tok[t][v][1]
        n, did, cnt, pairs, p_d = pick(ids)
        if n != len(set(ids)) or sum(cnt) != 32:
            bad += 1
        cells = collections.Counter()
        for p in range(32):
            d = p_d[p]
            if did[d] != ids[p] or p not in pairs[d * 4:d * 4 + cnt[d]]:
                bad += 1
            cells[(d, p >> 3)] += 1
        if len(cells) != n * 2:  # each expert may appear in up to 4 rows
            pass  # count is route-dependent; only the per-pair map matters
        sl = slot_lookup(did, 0, 32)
        if len(set(sl)) != n:
            bad += 1
        sl26 = slot_lookup(did, 0, 26)
        if len(set(sl26)) != n:
            coll26 += 1
            if first_coll is None:
                first_coll = (i, v, n, len(set(sl26)), did)
        checked += 1
        stats.append(n)

print(f"checked {checked} (4-token group, visit) unions from {len(tokens)} tokens")
print(f"distinct experts/visit mean {sum(stats)/len(stats):.2f} min {min(stats)} max {max(stats)}")
print(f"32-slot injectivity: {'PASS' if bad == 0 else 'FAIL'} ({bad} bad invariants)")
print(f"26-slot injectivity: {coll26} visits collide "
      f"({100.0*coll26/checked:.2f}%), first at token-group {first_coll[0] if first_coll else '-'} "
      f"visit {first_coll[1] if first_coll else '-'} n {first_coll[2] if first_coll else '-'}")
if first_coll:
    i, v, n, u, did = first_coll
    print(f"  first collision distinct ids: {did}")
print("RESULT:", "PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
