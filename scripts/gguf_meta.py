import struct, sys

path = sys.argv[1]
f = open(path, "rb")
magic = f.read(4)
assert magic == b"GGUF", magic
ver = struct.unpack("<I", f.read(4))[0]
n_tensors = struct.unpack("<Q", f.read(8))[0]
n_kv = struct.unpack("<Q", f.read(8))[0]

types = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
         7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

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
    fmt = types[t]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

for _ in range(n_kv):
    k = rd_str()
    t = struct.unpack("<I", f.read(4))[0]
    v = rd_val(t)
    if any(s in k for s in ("loop", "expert", "block_count", "attn_res", "shortconv")):
        print(k, "=", v)
