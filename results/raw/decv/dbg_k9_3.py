import numpy as np, sys, struct
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
import decv_probe as dv

HD = 128; NKV = 8
Kb, Vb, maxk = dv.load_ckpt(dv.CKPT)
rawK = np.stack([dv.q4_dec(Kb[t * 80:(t + 1) * 80]) for t in range(16384)])
rawV = np.stack([dv.q4_dec(Vb[t * 80:(t + 1) * 80]) for t in range(16384)])
b = open(dv.K9, "rb").read()
n = struct.unpack_from("<I", b, 8)[0]
off = 20
geom = np.frombuffer(b, dtype=np.uint32, count=NKV * HD, offset=off).copy(); off += NKV * HD * 4
P = np.frombuffer(b, dtype=np.float16, count=NKV * HD * HD, offset=off).astype(np.float32).reshape(NKV, HD, HD); off += NKV * HD * HD * 2
levels = []
for h in range(NKV):
    ln = struct.unpack_from("<I", b, off)[0]; off += 4
    levels.append(np.frombuffer(b, dtype=np.float16, count=ln, offset=off).astype(np.float32)); off += ln * 2
codes = np.frombuffer(b, dtype=np.uint8, count=n * 384, offset=off).copy(); off += n * 384
signs = np.frombuffer(b, dtype=np.uint8, count=n * 64, offset=off).copy(); off += n * 64
norms = np.frombuffer(b, dtype=np.uint8, count=n * 8, offset=off).copy(); off += n * 8
nscale = np.frombuffer(b, dtype=np.float32, count=NKV, offset=off).copy(); off += NKV * 4
U, S, SQ = [], [], []
for h in range(NKV):
    nt = struct.unpack_from("<I", b, off)[0]; off += 4
    U.append(np.frombuffer(b, dtype=np.float16, count=HD * nt, offset=off).astype(np.float32).reshape(HD, nt)); off += HD * nt * 2
    S.append(np.frombuffer(b, dtype=np.float16, count=1024, offset=off).astype(np.float32).reshape(32, 32)); off += 1024 * 2
    SQ.append(np.frombuffer(b, dtype=np.float16, count=128, offset=off).astype(np.float32).reshape(32, 4)); off += 128 * 2
vlev, vdec, vbias = [], [], []
for h in range(NKV):
    vlev.append(np.frombuffer(b, dtype=np.float16, count=HD * 8, offset=off).astype(np.float32).reshape(HD, 8)); off += HD * 8 * 2
    vdec.append(np.frombuffer(b, dtype=np.float16, count=HD * HD, offset=off).astype(np.float32).reshape(HD, HD)); off += HD * HD * 2
    vbias.append(np.frombuffer(b, dtype=np.float32, count=HD, offset=off).copy()); off += HD * 4
vcodes = np.frombuffer(b, dtype=np.uint8, count=n * 320, offset=off).copy()
print("parsed to", off, "of", len(b), " vcodes", vcodes.shape)

m = 16384
bitK = np.unpackbits(codes.reshape(n, 384), axis=1, bitorder="little")[:m]
bitV = np.unpackbits(vcodes.reshape(n, 320), axis=1, bitorder="little")[:m]
VOFF = [0]
for bb in dv.VBITS[:-1]:
    VOFF.append(VOFF[-1] + bb * 16)
for h in range(2):
    g = geom[h * HD:(h + 1) * HD]
    bo = (g & 0xFFF).astype(np.int64); bb = ((g >> 12) & 7).astype(np.int64); lv = (g >> 17).astype(np.int64)
    kh = np.empty((m, HD), np.float32)
    for c in range(HD):
        if bb[c] == 0:
            kh[:, c] = levels[h][lv[c]]
        else:
            v = np.zeros(m, np.int32)
            for j in range(int(bb[c])):
                v |= bitK[:, bo[c] + j].astype(np.int32) << j
            kh[:, c] = levels[h][lv[c] + v]
    Kbase = kh @ P[h]
    e = np.linalg.norm(Kbase - rawK, axis=1) / np.linalg.norm(rawK, axis=1)
    print(f"h{h} Kbase vs q4 K: mean {100*e.mean():5.2f}%  median {100*np.median(e):5.2f}%  "
          f"abs {np.abs(Kbase-rawK).mean():.4f}  (per-component |K| {np.abs(rawK).mean():.3f})")
    sb = signs.reshape(n, 8, 8)[:m, h]
    y2 = np.empty((m, 32), np.float32)
    for k in range(32):
        y2[:, k] = SQ[h][k][(sb[:, k // 4] >> (2 * (k % 4))) & 3]
    nd = norms.reshape(n, 8)[:m, h].astype(np.float32) / 255.0 * nscale[h]
    yv = (y2 @ S[h]) * nd[:, None]
    for nm, d in (("base+sketch", yv @ U[h].T), ("base-sketch", -yv @ U[h].T)):
        Keff = Kbase + d
        e2 = np.linalg.norm(Keff - rawK, axis=1) / np.linalg.norm(rawK, axis=1)
        print(f"    {nm}: mean {100*e2.mean():5.2f}%  median {100*np.median(e2):5.2f}%  abs {np.abs(Keff-rawK).mean():.4f}")
    # V
    u = np.empty((m, HD), np.float32)
    for d in range(HD):
        base = VOFF[h] * 8 + d * dv.VBITS[h]
        v = np.zeros(m, np.int32)
        for j in range(dv.VBITS[h]):
            v |= bitV[:, base + j].astype(np.int32) << j
        u[:, d] = vlev[h][d][v]
    for nm, Vh in (("u@vdec.T", u @ vdec[h].T + vbias[h]), ("u@vdec", u @ vdec[h] + vbias[h])):
        e3 = np.linalg.norm(Vh - rawV, axis=1) / np.linalg.norm(rawV, axis=1)
        print(f"    V {nm}: mean {100*e3.mean():5.2f}%  median {100*np.median(e3):5.2f}%  abs {np.abs(Vh-rawV).mean():.4f}")
    print(f"    |V| per comp {np.abs(rawV).mean():.3f}  |u| {np.abs(u).mean():.3f}  "
          f"|vbias| {np.abs(vbias[h]).mean():.3f}")
