import struct
p = r"models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
f = open(p, "rb")
def rd(n):
    b = f.read(n)
    if len(b) != n: raise EOFError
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
rd(4); u32(); nt = u64(); nkv = u64()
for _ in range(nkv):
    s(); t = u32(); val(t)
ts = []
for _ in range(nt):
    name = s(); nd = u32(); dims = [u64() for _ in range(nd)]; typ = u32(); off = u64()
    n = 1
    for d in dims: n *= d
    ts.append((n, typ, name, dims))
# type sizes (approx bytes/element for ggml types)
bps = {0:4, 1:2, 2:18/32, 3:20/32, 6:22/32, 7:24/32, 8:34/32, 9:36/32, 10:42/32, 11:44/32, 12:50/32, 13:54/32, 14:8/32, 15:9/32, 16:10/32, 17:12/32, 18:14/32, 19:16/32, 20:18/32, 21:4.25, 22:5.0, 23:5.5, 24:6.0, 25:6.5, 26:7.0, 27:8.0}
ts.sort(key=lambda x: -x[0]*bps.get(x[1],2))
tot = sum(n*bps.get(t,2) for n,t,_,_ in ts)
print("tensors", len(ts), "total GB", round(tot/1e9,2))
for n,t,name,dims in ts[:12]:
    print(f"{name[:60]:60s} dims={dims} type={t} ~{n*bps.get(t,2)/1e9:.2f} GB")
