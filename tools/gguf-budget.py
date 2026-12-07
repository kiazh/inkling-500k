"""Exact per-tensor byte sizes from GGUF offsets (no type-table guessing).

Aggregates by category so we can decide the GPU/CPU split for a 10 GB card:
  attn      - attention projections + norms (want on GPU)
  shexp     - shared-expert FFN (always active, want on GPU)
  exps      - routed expert stacks (256 experts, only 8 used -> CPU-friendly)
  ple       - per-layer embedding / token mixer tables (BF16, large, sequential)
  embd      - token embedding + output
  indexer   - QSA indexer keys (per-token hot, small)
  other     - everything else
"""
import struct, sys, os, glob, collections

def read_gguf(path):
    f = open(path, "rb")
    def rd(n):
        b = f.read(n)
        if len(b) != n:
            raise EOFError
        return b
    def u32(): return struct.unpack("<I", rd(4))[0]
    def u64(): return struct.unpack("<Q", rd(8))[0]
    def s():
        n = u64(); return rd(n).decode("utf-8", "replace")
    def val(t):
        if t == 0: return rd(1)[0]
        if t == 1: return struct.unpack("<b", rd(1))[0]
        if t == 2: return struct.unpack("<H", rd(2))[0]
        if t == 3: return struct.unpack("<h", rd(2))[0]
        if t == 4: return u32()
        if t == 5: return struct.unpack("<i", rd(4))[0]
        if t == 6: return struct.unpack("<f", rd(4))[0]
        if t == 7: return rd(1)[0] != 0
        if t == 8: return s()
        if t == 9:
            at = u32(); n = u64(); return [val(at) for _ in range(n)]
        if t == 10: return u64()
        if t == 11: return struct.unpack("<q", rd(8))[0]
        if t == 12: return struct.unpack("<d", rd(8))[0]
        raise ValueError(t)
    magic = rd(4)
    if magic != b"GGUF":
        raise ValueError("not gguf")
    u32(); nt = u64(); nkv = u64()
    meta = {}
    for _ in range(nkv):
        k = s(); t = u32(); meta[k] = val(t)
    ts = []
    for _ in range(nt):
        name = s(); nd = u32()
        dims = [u64() for _ in range(nd)]
        typ = u32(); off = u64()
        ts.append({"name": name, "dims": dims, "type": typ, "off": off})
    align = meta.get("general.alignment", 32)
    data_start = f.tell()
    data_start = (data_start + align - 1) // align * align
    for t in ts:
        t["abs"] = data_start + t["off"]
    ts.sort(key=lambda x: x["abs"])
    size = os.path.getsize(path)
    for i, t in enumerate(ts):
        end = ts[i + 1]["abs"] if i + 1 < len(ts) else size
        t["bytes"] = end - t["abs"]
    f.close()
    return meta, ts

def category(name):
    if ".ple_" in name or name.startswith("blk.0.ple"):
        return "ple"
    if "shexp" in name:
        return "shexp"
    if "exps" in name:
        return "exps"
    if "indexer" in name or "inde" in name and "index" in name:
        return "indexer"
    if name.startswith("blk.") and any(k in name for k in (
        "attn_", "hc_attn", "q_norm", "k_norm", "qkv_gate")):
        return "attn"
    if name.startswith("blk.") and ("hc_ffn" in name or "ffn_norm" in name):
        return "other"
    if "token_embd" in name or "output" in name:
        return "embd"
    return "other"

def main():
    files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "models", "qwen4", "*.gguf")))
    if not files:
        print("no gguf")
        return
    cat = collections.Counter()
    per_layer = collections.defaultdict(collections.Counter)
    total = 0
    for path in files:
        meta, ts = read_gguf(path)
        print(f"# {os.path.basename(path)}  tensors={len(ts)}  {os.path.getsize(path)/2**30:.2f} GiB")
        for t in ts:
            c = category(t["name"])
            cat[c] += t["bytes"]
            total += t["bytes"]
            if t["name"].startswith("blk."):
                layer = t["name"].split(".")[1]
                per_layer[int(layer)][c] += t["bytes"]
    print("\n== budget by category (GiB) ==")
    for c, b in cat.most_common():
        print(f"{c:9s} {b/2**30:7.2f}  {100*b/max(total,1):5.1f}%")
    print(f"{'TOTAL':9s} {total/2**30:7.2f}")

    print("\n== per-layer (MiB) ==")
    print(f"{'layer':>5s} " + " ".join(f"{c:>8s}" for c in ("attn", "shexp", "exps", "ple", "other")))
    for l in sorted(per_layer):
        r = per_layer[l]
        print(f"{l:5d} " + " ".join(f"{r[c]/2**20:8.1f}" for c in ("attn", "shexp", "exps", "ple", "other")))

    # what fits: greedy fill in priority order
    print("\n== split candidates ==")
    vram = 10 * 2**30 * 0.90  # keep 10% headroom
    for label, cats in (
        ("attn+shexp+ple+embd+other+indexer on GPU, exps on CPU", ("attn", "shexp", "ple", "embd", "other", "indexer")),
        ("attn+shexp+embd+other+indexer on GPU, ple+exps on CPU", ("attn", "shexp", "embd", "other", "indexer")),
        ("attn+shexp+embd on GPU", ("attn", "shexp", "embd")),
    ):
        g = sum(cat[c] for c in cats)
        print(f"{label:58s} gpu={g/2**30:6.2f} GiB  fits={g < vram}")

    # expert bytes per layer, to find how many expert layers can ride on GPU
    print("\n== expert stack per layer (MiB) ==")
    ex = [per_layer[l]["exps"] / 2**20 for l in sorted(per_layer)]
    print(f"layers={len(ex)} mean={sum(ex)/len(ex):.1f} MiB min={min(ex):.1f} max={max(ex):.1f}")

if __name__ == "__main__":
    main()
