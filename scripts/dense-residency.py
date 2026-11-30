"""Dense-tensor inventory for the decode path, from GGUF offsets.

Answers two different questions with two different sums:

  * resident  - bytes the engine allocates once (build_dense over physical
                layers).  The GGUF holds one copy per physical layer.
  * touched   - bytes the decode path *reads* per token, with the loop layers
                (loop.start..loop.end) multiplied by loop.count.

Those two numbers are not the same and the docs have been using the second
while describing the first.
"""
import os
import struct
import sys

TYPES = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
         7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def parse(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    struct.unpack("<I", f.read(4))[0]
    n_tensors = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]

    def rd_str():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rd_val(t):
        if t == 8:
            return rd_str()
        if t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            return [rd_val(et) for _ in range(n)]
        fmt = TYPES[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    meta = {}
    for _ in range(n_kv):
        k = rd_str()
        t = struct.unpack("<I", f.read(4))[0]
        meta[k] = rd_val(t)

    tens = []
    for _ in range(n_tensors):
        name = rd_str()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        t = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        tens.append((name, dims, t, off))
    pos = f.tell()
    pos = (pos + 31) // 32 * 32
    fsize = os.path.getsize(path)
    tens.sort(key=lambda x: x[3])
    sizes = {}
    for i, (name, dims, t, off) in enumerate(tens):
        nxt = tens[i + 1][3] if i + 1 < len(tens) else None
        sizes[name] = (nxt - off) if nxt is not None else (fsize - pos - off)
    return meta, tens, sizes


# Tensors that are NOT dense projections: expert stacks and their scales.
def is_expert(rest):
    return "exps" in rest or rest.startswith("exp_probs")


# Loop control and the shared message query: allocated once per physical
# layer, read on every loop visit.
def is_loop(rest):
    return rest.startswith("loop_")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else r"models\Inkling-2-Mini-UD-IQ2_XXS.gguf"
    meta, tens, sizes = parse(path)
    start = meta["inkling2_loop.loop.start"]
    end = meta["inkling2_loop.loop.end"]
    count = meta["inkling2_loop.loop.count"]
    nlayer = meta["inkling2_loop.block_count"]

    visits = [1 if (il < start or il >= end) else count for il in range(nlayer)]

    per_layer = {}
    names = {}
    for name, dims, t, off in tens:
        if not name.startswith("blk."):
            continue
        il = int(name.split(".")[1])
        rest = name.split(".", 2)[2]
        if is_expert(rest):
            continue
        cat = "loop_ctrl" if is_loop(rest) else "dense"
        per_layer.setdefault(il, {}).setdefault(cat, 0)
        per_layer[il][cat] += sizes[name]
        names.setdefault(il, []).append((rest, sizes[name], t))

    print(f"file: {path}  loop {start}..{end} count {count} layers {nlayer}")
    print()
    print("Tensors the decode path reads per visit (layer 6 = loop, layer 0 = non-loop):")
    for il in (0, 6, 18):
        print(f"  blk.{il}:")
        for rest, sz, t in sorted(names[il], key=lambda x: -x[1]):
            print(f"    {rest:<32} {sz/1e6:8.3f} MB  type {t}")
        print()

    def total(sel):
        return sum(per_layer[il].get(sel, 0) for il in range(nlayer))

    dense_res = total("dense")
    loop_res = total("loop_ctrl")
    dense_loop12_res = sum(per_layer[il].get("dense", 0) for il in range(start, end))
    loop12_res = sum(per_layer[il].get("loop_ctrl", 0) for il in range(start, end))
    dense_touched = sum(per_layer[il].get("dense", 0) * visits[il] for il in range(nlayer))
    loop_touched = sum(per_layer[il].get("loop_ctrl", 0) * visits[il] for il in range(nlayer))

    print("Resident (build_dense allocates once per physical layer):")
    print(f"  all 24 layers, dense projections+norms   {dense_res/1e6:9.2f} MB")
    print(f"  all 24 layers, loop control + msg_query  {loop_res/1e6:9.2f} MB")
    print(f"  dense resident total                     {(dense_res+loop_res)/1e6:9.2f} MB")
    print(f"  of which loop block 6..17                {(dense_loop12_res+loop12_res)/1e6:9.2f} MB")
    print()
    print("Touched per token (visits applied; loop block x{count}):")
    print(f"  dense projections+norms                  {dense_touched/1e6:9.2f} MB")
    print(f"  loop control + msg_query                 {loop_touched/1e6:9.2f} MB")
    print(f"  dense touched total                      {(dense_touched+loop_touched)/1e6:9.2f} MB")
    print()
    print("Per-token read multiplier over resident bytes:")
    print(f"  {(dense_touched+loop_touched)/max(1, dense_res+loop_res):.3f}x")


if __name__ == "__main__":
    main()
