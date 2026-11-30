"""Sum the engine's own MatGpu ledger (INKLING_MAT_LOG) into residency/touch totals.

Chain::new emits one segment per physical layer: q,k,v,o,gate,rel,sink
(,dynk,dynv) router, then -- for a loop layer -- 16 ctrl_* mats.  Segments are
split on the `q` line.  The output head is not a MatGpu (HeadGpu uploads it),
so it is not in this ledger and is reported from the chain h2d total instead.
"""
import re
import sys

line = re.compile(r"^mat (\S+)\s+(\d+)x(\d+)\s+([0-9.]+) MB")
LOOP = range(6, 18)


def main():
    path = sys.argv[1]
    rows = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = line.match(ln.strip())
        if m:
            rows.append((m.group(1), float(m.group(4))))

    segs = []
    cur = None
    for name, mb in rows:
        if name == "q":
            cur = {"attn": [], "ctrl": []}
            segs.append(cur)
        if name.startswith("ctrl_"):
            cur["ctrl"].append(mb)
        else:
            cur["attn"].append(mb)

    if len(segs) != 24:
        raise SystemExit(f"expected 24 layer segments, got {len(segs)}")

    attn_res = sum(sum(s["attn"]) for s in segs)
    ctrl_res = sum(sum(s["ctrl"]) for s in segs)
    loop_res = sum(sum(segs[il]["attn"]) for il in LOOP)
    loop_ctrl = sum(sum(segs[il]["ctrl"]) for il in LOOP)

    def touch(idx):
        return sum(sum(segs[il][idx]) * (3 if il in LOOP else 1) for il in range(24))

    print(f"ledger: {len(rows)} MatGpu allocations, {len(segs)} layer segments")
    print()
    print("resident (one buffer per physical layer, uploaded once):")
    print(f"  attention+router, all 24 layers       {attn_res:9.2f} MB")
    print(f"  loop ctrl, 12 loop layers             {ctrl_res:9.2f} MB")
    print(f"  dense resident                        {attn_res+ctrl_res:9.2f} MB")
    print(f"    of which loop block {LOOP.start}..{LOOP.stop-1}       {loop_res+loop_ctrl:9.2f} MB")
    print()
    print("touched per token (loop block x3):")
    print(f"  attention+router                      {touch('attn'):9.2f} MB")
    print(f"  loop ctrl                             {touch('ctrl'):9.2f} MB")
    print(f"  dense touched                         {touch('attn')+touch('ctrl'):9.2f} MB")
    print(f"  read multiplier over resident         {(touch('attn')+touch('ctrl'))/(attn_res+ctrl_res):.3f}x")
    print()
    print("per-layer resident (attention+router / ctrl), MB:")
    for il, s in enumerate(segs):
        mark = " loop" if il in LOOP else ""
        print(f"  L{il:<2} {sum(s['attn']):7.2f} / {sum(s['ctrl']):6.2f}{mark}")
    print()
    print("per-category resident, loop block vs rest (MB):")
    by_name = {}
    for il, s in enumerate(segs):
        # names are not kept per row here; re-split from the source rows
        pass
    rows2 = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = line.match(ln.strip())
        if m:
            rows2.append((m.group(1), float(m.group(4))))
    segs2, cur = [], None
    for name, mb in rows2:
        if name == "q":
            cur = []
            segs2.append(cur)
        if not name.startswith("ctrl_"):
            cur.append((name, mb))
    cats = ["q", "k", "v", "o", "gate", "rel", "sink", "router", "dynk", "dynv"]
    for cat in cats:
        loop_mb = sum(mb for il in LOOP for n, mb in segs2[il] if n == cat)
        rest_mb = sum(mb for il in range(24) if il not in LOOP for n, mb in segs2[il] if n == cat)
        if loop_mb or rest_mb:
            print(f"  {cat:<7} loop {loop_mb:7.2f}  rest {rest_mb:7.2f}")
    qkvog = sum(mb for il in LOOP for n, mb in segs2[il] if n in ("q", "k", "v", "o", "gate"))
    print(f"  q,k,v,o,gate loop block only: {qkvog:.2f} MB (resident) / {qkvog*3:.2f} MB (touched)")


if __name__ == "__main__":
    main()
