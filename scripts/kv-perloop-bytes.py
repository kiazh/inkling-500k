"""Per-loop KV cell byte model: read traffic vs cache, at 500K.

Conventions, per key per KV head.
  payload: K q4_0 72 B, V q4_0 72 B (144 B cell); q3 56 B; q2 40 B;
           K9 57.194 B; V40 40.003 B; K9+V40 97.197 B.
  read: the engine q4 row is 80 B/tensor (padded) and the project's measured
        500K KV read is 5.1275 GB/token at 8 global visits; a smaller cell scales
        that read by payload/144 (the project's convention in plan-50).
  cache: 500,736 keys x 8 heads x stored payload, per physical layer.
Visits: layers 5 and 23 once, layers 11 and 17 three times (the loop).
Read counts every visit; cache counts one stored copy per visit only when the
visit stores its own cell.
"""
import json

KEYS_500 = 500736
HEADS = 8
READ_Q4 = 5.1275   # GB/token, measured (8 visits, 160 B stride)
CACHE_Q4_SHARED = 2.306  # GB, 4 layers x 144 B payload x keys x heads
SPEED = 153.0
LAYERS = {5: 1, 11: 3, 17: 3, 23: 1}


def _b(x):
    return (x[0] + x[1]) if isinstance(x, tuple) else float(x)


def model(read_cell, store_cell):
    """read_cell/store_cell: layer -> (B per visit) or list per visit."""
    read_b = 0.0
    cache_b = 0.0
    for l, n in LAYERS.items():
        rc = read_cell[l]
        sc = store_cell[l]
        if not isinstance(rc, list):
            rc = [rc] * n
        if not isinstance(sc, list):
            sc = [sc] * n
        read_b += sum(_b(x) for x in rc)
        cache_b += sum(_b(x) for x in sc)
    return read_b, cache_b


def main():
    Q4, Q3, Q2 = (72, 72), (56, 56), (40, 40)
    K9V40 = (57.194, 40.003)
    K9 = 57.194
    V40 = 40.003
    rows = []

    def add(tag, read_cell, store_cell, note=""):
        rb, cb = model(read_cell, store_cell)
        r = READ_Q4 * rb / (8 * 144)
        c = CACHE_Q4_SHARED * cb / (4 * 144)
        rows.append(dict(tag=tag, read=r, cache=c, read_b=rb, cache_b=cb,
                         d_read=r - READ_Q4, ms=(READ_Q4 - r) / SPEED * 1e3, note=note))

    same = lambda cell: ({l: [cell] * LAYERS[l] for l in LAYERS},
                         {l: [cell] * LAYERS[l] for l in LAYERS})
    shared = lambda cell: ({l: [cell] * LAYERS[l] for l in LAYERS},
                           {l: [cell] for l in LAYERS})

    add("q4 shared (today)", *shared(Q4), "one cell per physical layer")
    add("q4 unshared", *same(Q4), "per-visit q4")
    loop3 = lambda c0, c12: ({l: [c0, c12, c12] if LAYERS[l] == 3 else [c0] for l in LAYERS},
                             {l: [c0, c12, c12] if LAYERS[l] == 3 else [c0] for l in LAYERS})
    add("q4 / q3 / q3", *loop3(Q4, Q3))
    add("q4 / q2 / q2", *loop3(Q4, Q2))
    add("q2 / q2 / q2", *same(Q2))
    add("K9V40 shared", *shared(K9V40), "one K9+V40 cell per layer")
    add("K9V40 per-visit", *same(K9V40), "per-visit K9+V40")
    # shared K: every visit reads K, only the first stores it
    rk = {l: [K9] * LAYERS[l] for l in LAYERS}
    sk = {l: [K9] + [0.0] * (LAYERS[l] - 1) for l in LAYERS}
    rv = {l: [V40] * LAYERS[l] for l in LAYERS}
    sv = {l: [V40] * LAYERS[l] for l in LAYERS}
    add("K9 shared + V40 per-visit",
        {l: [rk[l][i] + rv[l][i] for i in range(LAYERS[l])] for l in LAYERS},
        {l: [sk[l][i] + sv[l][i] for i in range(LAYERS[l])] for l in LAYERS},
        "K9/V40 on all four layers, V per visit")
    # same design but layers 5/23 stay q4 (only the loop layers pay the cell)
    add("K9/V40 loop-only + V40 per-visit",
        {l: [Q4[0] + Q4[1]] if LAYERS[l] == 1 else [K9 + V40] * 3 for l in LAYERS},
        {l: [Q4[0] + Q4[1]] if LAYERS[l] == 1 else [K9 + V40 * 3] for l in LAYERS},
        "q4 on 5/23; K9 shared + 3 V40 on 11/17")
    add("q4 K shared + V40 per-visit",
        {l: [Q4[0] + V40] * LAYERS[l] for l in LAYERS},
        {l: [Q4[0] + V40 * LAYERS[l]] for l in LAYERS})
    add("q4 K shared + q2 V per-visit",
        {l: [Q4[0] + Q2[0]] * LAYERS[l] for l in LAYERS},
        {l: [Q4[0] + Q2[0] * LAYERS[l]] for l in LAYERS})

    print(f"q4 shared baseline: read {READ_Q4:.3f} GB, cache {CACHE_Q4_SHARED:.3f} GB\n")
    print(f"{'arm':<32}{'read GB':>9}{'dread':>8}{'ms':>6}{'cache GB':>10}")
    for r in rows:
        print(f"{r['tag']:<32}{r['read']:>9.3f}{r['d_read']:>8.3f}{r['ms']:>6.1f}{r['cache']:>10.3f}")
    json.dump(rows, open("results/raw/kv-perloop/bytes.json", "w"), indent=1)


if __name__ == "__main__":
    main()
