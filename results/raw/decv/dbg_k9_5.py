import numpy as np, sys, struct
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
import decv_probe as dv
HD = 128; NKV = 8
Kb, Vb, maxk = dv.load_ckpt(dv.CKPT)
rawK = [np.stack([dv.q4_dec(Kb[(h * maxk + t) * 80:(h * maxk + t + 1) * 80]) for t in range(2000)]) for h in range(2)]
b = open(dv.K9, "rb").read()
n = struct.unpack_from("<I", b, 8)[0]
off = 20
geom = np.frombuffer(b, dtype=np.uint32, count=NKV * HD, offset=off).copy(); off += NKV * HD * 4
P = np.frombuffer(b, dtype=np.float16, count=NKV * HD * HD, offset=off).astype(np.float32).reshape(NKV, HD, HD); off += NKV * HD * HD * 2
levels = []
for h in range(NKV):
    ln = struct.unpack_from("<I", b, off)[0]; off += 4
    levels.append(np.frombuffer(b, dtype=np.float16, count=ln, offset=off).astype(np.float32)); off += ln * 2
codes = np.frombuffer(b, dtype=np.uint8, count=n * 384, offset=off).copy()
bitK = np.unpackbits(codes.reshape(n, 384), axis=1, bitorder="little")
for h in (0, 1):
    g = geom[h * HD:(h + 1) * HD]
    bo = (g & 0xFFF).astype(np.int64); bb = ((g >> 12) & 7).astype(np.int64); lv = (g >> 17).astype(np.int64)
    kh = np.empty((2000, HD), np.float32)
    for c in range(HD):
        v = np.zeros(2000, np.int32)
        for j in range(int(bb[c])):
            v |= bitK[:2000, bo[c] + j].astype(np.int32) << j
        kh[:, c] = levels[h][lv[c] + v]
    Kb2 = kh @ P[h]
    ref = rawK[h]
    cos = np.sum(Kb2 * ref, 1) / (np.linalg.norm(Kb2, axis=1) * np.linalg.norm(ref, axis=1))
    print(f"h{h} row0..: cos mean {cos.mean():.4f}  first5 {np.round(cos[:5],3)}  "
          f"|Kb2| {np.linalg.norm(Kb2[0]):.2f} |ref| {np.linalg.norm(ref[0]):.2f}")
    # best matching ref row for Kb2 row 0 among first 2000
    c2 = (Kb2[0] @ ref.T) / (np.linalg.norm(Kb2[0]) * np.linalg.norm(ref, axis=1))
    print(f"   row0 best ref idx {int(c2.argmax())} cos {float(c2.max()):.4f}")
    # check the P-basis Y stats vs levels stats
    Y = ref @ P[h].T
    print(f"   Y[0,0:6] {np.round(Y[0,:6],3)}  levels quantiles "
          f"{np.round(np.quantile(levels[h], [0.0,0.25,0.5,0.75,1.0]),3)}  Y quantiles "
          f"{np.round(np.quantile(Y[:,:8], [0.0,0.25,0.5,0.75,1.0]),3)}")
    print(f"   Kb2[0,0:6] {np.round(Kb2[0,:6],3)}  ref[0,0:6] {np.round(ref[0,:6],3)}")
