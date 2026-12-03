import struct, collections
p = r"C:\Users\kiash\inkling-500k\models\Inkling-2-Mini-UD-IQ2_XXS.gguf"
f = open(p,"rb")
def rd(n): return f.read(n)
def u32(): return struct.unpack("<I", rd(4))[0]
def u64(): return struct.unpack("<Q", rd(8))[0]
def s():
    n = u64(); return rd(n).decode("utf-8", "replace")
magic = rd(4); assert magic == b"GGUF", magic
ver = u32(); nt = u64(); nkv = u64()
print("ver",ver,"tensors",nt,"kv",nkv)
def skip_val(t):
    if t in (0,1): rd(1)
    elif t in (2,3): rd(2)
    elif t in (4,5,6): rd(4)
    elif t==7: rd(1)
    elif t in (10,11,12): rd(8)
    elif t==8: s()
    elif t==9:
        et = u32(); n = u64()
        for _ in range(n): skip_val(et)
    else: raise ValueError(t)
for i in range(nkv):
    k = s(); t = u32(); skip_val(t)
tensors = []
for i in range(nt):
    name = s(); nd = u32(); dims = [u64() for _ in range(nd)]; tt = u32(); off = u64()
    tensors.append((name, dims, tt))
print("parsed", len(tensors))
by = collections.defaultdict(dict)
for name,dims,tt in tensors:
    if "ffn_gate_up_exps" in name or "ffn_down_exps" in name:
        blk = int(name.split(".")[1])
        by[blk]["gu" if "gate_up" in name else "dn"] = (tt, dims)
for blk in sorted(by):
    print(blk, by[blk])
