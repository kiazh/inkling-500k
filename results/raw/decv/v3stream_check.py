import struct, sys, numpy as np
R = r"C:\Users\kiash\inkling-500k\results\raw\prefill-chain"
TAG = "v3s32"

def q4_dec(row):
    out = np.empty(128, np.float32)
    for blk in range(4):
        d = np.frombuffer(row[blk*20:blk*20+2], dtype="<f2")[0].astype(np.float32)
        q = np.frombuffer(row[blk*20+2:blk*20+18], dtype=np.uint8)
        out[blk*32:blk*32+16] = d * ((q & 15).astype(np.float32) - 8)
        out[blk*32+16:blk*32+32] = d * ((q >> 4).astype(np.float32) - 8)
    return out

cap = open(f"{R}\\v3-{TAG}-s05.f32", "rb").read()
magic = cap[:8]
ver, nkv, nk, maxk, *_ = struct.unpack_from("<8I", cap, 8)
print("capture", magic, "nkv", nkv, "nk", nk, "maxk", maxk, "bytes", len(cap))
body = np.frombuffer(cap, np.float32, count=nkv*nk*128, offset=40).reshape(nkv, nk, 128)

ck = open(f"{R}\\kv48-{TAG}-s05.bin", "rb").read()
assert ck[:6] == b"INKP48"
payload = ck[32:]
hist = 12288+12288+27648+27648
assert (len(payload)-hist) % (2*8*80) == 0
payload = payload[:len(payload)-hist]
kv = len(payload)//2
maxk2 = kv//(8*80)
print("checkpoint maxk", maxk2, "kv bytes", kv)
V = payload[kv:]

for h in range(3):
    rows = np.stack([q4_dec(V[(h*maxk2+t)*80:(h*maxk2+t+1)*80]) for t in range(nk)])
    d = np.linalg.norm(rows - body[h], axis=1) / np.linalg.norm(rows, axis=1)
    cos = (rows*body[h]).sum(1) / (np.linalg.norm(rows, axis=1)*np.linalg.norm(body[h], axis=1))
    # chunk boundary: rows 16380..16388 must not jump
    print(f"  h{h}: q4(f32capture) rel {100*d.mean():5.2f}%  cos {cos.mean():.6f}  "
          f"boundary rel 16380:16380+8 = {np.round(100*d[16380:16388],2)}")
    # order check: capture row 16384 vs q4 rows 0 and 16384
    c0 = float(np.dot(rows[0], body[h][16384])/(np.linalg.norm(rows[0])*np.linalg.norm(body[h][16384])))
    c1 = float(np.dot(rows[16384], body[h][16384])/(np.linalg.norm(rows[16384])*np.linalg.norm(body[h][16384])))
    print(f"       row16384: cos to q4 row0 {c0:.3f}, to q4 row16384 {c1:.3f}")
