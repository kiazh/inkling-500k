import struct, sys, collections

path = sys.argv[1]
f = open(path, "rb")
assert f.read(4) == b"GGUF"
ver = struct.unpack("<I", f.read(4))[0]
n_tensors = struct.unpack("<Q", f.read(8))[0]
n_kv = struct.unpack("<Q", f.read(8))[0]

types = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
         7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

def rd_str():
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")

def rd_val(t):
    if t == 8: return rd_str()
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        return [rd_val(et) for _ in range(n)]
    fmt = types[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

for _ in range(n_kv):
    rd_str(); rd_val(struct.unpack("<I", f.read(4))[0])

tens = []
for _ in range(n_tensors):
    name = rd_str()
    nd = struct.unpack("<I", f.read(4))[0]
    dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
    t = struct.unpack("<I", f.read(4))[0]
    off = struct.unpack("<Q", f.read(8))[0]
    tens.append((name, dims, t, off))

# data section starts after tensor infos; align to 32
pos = f.tell()
pos = (pos + 31) // 32 * 32
tens.sort(key=lambda x: x[3])
sizes = {}
for i, (name, dims, t, off) in enumerate(tens):
    if i + 1 < len(tens):
        nxt = tens[i + 1][3]
    else:
        nxt = None
    sizes[name] = (nxt - off) if nxt is not None else None

# last tensor: file size - data_start - off
import os
fsize = os.path.getsize(path)
last = tens[-1]
sizes[last[0]] = fsize - pos - last[3]

cat = collections.Counter()
layer_cat = collections.defaultdict(collections.Counter)
layer_tot = collections.Counter()
for name, dims, t, off in tens:
    sz = sizes[name]
    if name.startswith("blk."):
        il = int(name.split(".")[1])
        rest = name.split(".", 2)[2]
        if "exps" in rest:
            c = "exps"
        elif rest.startswith("ffn_gate_inp") or rest.startswith("exp_probs") or rest.startswith("ffn_norm"):
            c = "ffn_dense"
        elif rest.startswith("loop_"):
            c = "loop_ctrl"
        else:
            c = "attn"
        layer_cat[il][c] += sz
        layer_tot[il] += sz
    else:
        cat["global"] += sz

print("data start", pos, "file", fsize)
print("tensor types present", sorted(set(t for _,_,t,_ in tens)))
print("\nper-layer bytes (MiB): il total attn exps ffn_dense loop_ctrl")
for il in range(24):
    lc = layer_cat[il]
    print(f"{il:2d} {layer_tot[il]/2**20:9.3f} {lc['attn']/2**20:8.3f} {lc['exps']/2**20:9.3f} {lc['ffn_dense']/2**20:8.3f} {lc['loop_ctrl']/2**20:7.3f}")

core = [il for il in range(6,18)]
pre  = [il for il in range(0,6)]
post = [il for il in range(18,24)]
print("\nsum prelude 0-5  MiB", sum(layer_tot[i] for i in pre)/2**20)
print("sum core 6-17    MiB", sum(layer_tot[i] for i in core)/2**20)
print("sum postlude 18-23 MiB", sum(layer_tot[i] for i in post)/2**20)
print("global tensors   MiB", cat['global']/2**20)
print("total            MiB", (sum(layer_tot.values())+cat['global'])/2**20)
print("per-pass core active MiB", sum(layer_cat[i]['exps']*8/128 + layer_cat[i]['attn'] + layer_cat[i]['ffn_dense'] + layer_cat[i]['loop_ctrl'] for i in core)/2**20)
print("core active bytes breakdown:")
for k in ("attn","exps","ffn_dense","loop_ctrl"):
    tot = sum(layer_cat[i][k] for i in core)/2**20
    print(f"  {k:9s} all={tot:9.3f} MiB active={tot*(8/128 if k=='exps' else 1):9.3f} MiB")
print("\nper-type totals:")
byt = collections.Counter()
for name,dims,t,off in tens:
    byt[t] += sizes[name]
for t,v in sorted(byt.items()):
    print(f"  type {t:3d}: {v/2**20:9.3f} MiB")
