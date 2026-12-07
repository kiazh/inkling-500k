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
    if t==0: return rd(1)[0]
    if t==1: return struct.unpack("<b",rd(1))[0]
    if t==2: return struct.unpack("<H",rd(2))[0]
    if t==3: return struct.unpack("<h",rd(2))[0]
    if t==4: return u32()
    if t==5: return struct.unpack("<i",rd(4))[0]
    if t==6: return struct.unpack("<f",rd(4))[0]
    if t==7: return rd(1)[0]!=0
    if t==8: return s()
    if t==9:
        at=u32(); n=u64(); return [val(at) for _ in range(n)]
    if t==10: return u64()
    if t==11: return struct.unpack("<q",rd(8))[0]
    if t==12: return struct.unpack("<d",rd(8))[0]
    raise ValueError(t)
rd(4); u32(); nt=u64(); nkv=u64()
for _ in range(nkv): s(); t=u32(); val(t)
names=[]
for _ in range(nt):
    name=s(); nd=u32(); dims=[u64() for _ in range(nd)]; typ=u32(); off=u64()
    names.append((name, dims, typ))
import re
for name,dims,typ in names:
    if re.search(r"embd|ple|per_layer|token", name, re.I):
        n=1
        for d in dims: n*=d
        print(f"{name:55s} dims={dims} type={typ} elems={n}")
print("--- distinct prefixes ---")
pref = sorted(set(re.sub(r"\d+", "N", n) for n,_,_ in names))
for p in pref[:25]: print(p)
