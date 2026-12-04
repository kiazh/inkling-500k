import numpy as np, sys, struct
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
import decv_probe as dv
HD = 128; NKV = 8
b = open(dv.K9, "rb").read()
n = struct.unpack_from("<I", b, 8)[0]
off = 20
geom = np.frombuffer(b, dtype=np.uint32, count=NKV * HD, offset=off).copy(); off += NKV * HD * 4
P = np.frombuffer(b, dtype=np.float16, count=NKV * HD * HD, offset=off).astype(np.float32).reshape(NKV, HD, HD); off += NKV * HD * HD * 2
for h in range(NKV):
    Q = P[h] @ P[h].T
    print(f"h{h} P orth err {np.abs(Q-np.eye(HD)).max():.3e}  |P| {np.abs(P[h]).mean():.4f}")
lens = []
for h in range(NKV):
    ln = struct.unpack_from("<I", b, off)[0]; off += 4
    lens.append(ln); off += ln * 2
print("level lens", lens)
codes = np.frombuffer(b, dtype=np.uint8, count=n * 384, offset=off).copy(); off += n * 384
signs = np.frombuffer(b, dtype=np.uint8, count=n * 64, offset=off).copy(); off += n * 64
norms = np.frombuffer(b, dtype=np.uint8, count=n * 8, offset=off).copy(); off += n * 8
nscale = np.frombuffer(b, dtype=np.float32, count=NKV, offset=off).copy(); off += NKV * 4
for h in range(NKV):
    g = geom[h * HD:(h + 1) * HD]
    bo = (g & 0xFFF); bb = ((g >> 12) & 7); lv = (g >> 17)
    print(f"h{h} bb hist {np.bincount(bb, minlength=8)} bo [{bo.min()},{bo.max()}] lv [{lv.min()},{lv.max()}]")
print("nscale", nscale)
print("norms h* mean", [round(float(norms.reshape(n,8)[:,h].mean()),1) for h in range(NKV)])
# U orthogonality / S
for h in range(NKV):
    nt = struct.unpack_from("<I", b, off)[0]; off += 4
    U = np.frombuffer(b, dtype=np.float16, count=HD * nt, offset=off).astype(np.float32).reshape(HD, nt); off += HD * nt * 2
    S = np.frombuffer(b, dtype=np.float16, count=1024, offset=off).astype(np.float32).reshape(32, 32); off += 1024 * 2
    SQ = np.frombuffer(b, dtype=np.float16, count=128, offset=off).astype(np.float32).reshape(32, 4); off += 128 * 2
    if h < 3:
        print(f"h{h} U^T U diag mean {np.diag(U.T@U).mean():.4f}  S orth {np.abs(S@S.T-np.eye(32)).max():.2e}  SQ range [{SQ.min():.3f},{SQ.max():.3f}]")
