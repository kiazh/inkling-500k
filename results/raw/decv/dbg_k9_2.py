import numpy as np, sys, struct
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
import decv_probe as dv
from kwriter_probe import Probe, NKV
HD = 128
pr = Probe(r"C:\Users\kiash\inkling-500k\results\raw\kv16-16k\dump")
Kb, Vb, maxk = dv.load_ckpt(dv.CKPT)
rawK = np.stack([dv.q4_dec(Kb[t * 80:(t + 1) * 80]) for t in range(16384)])
b = open(dv.K9, "rb").read()
n = struct.unpack_from("<I", b, 8)[0]
print("n", n, "tail bytes after header?", len(b) - (20 + NKV*HD*4 + NKV*HD*HD*2))
off = 20
geom = np.frombuffer(b, dtype=np.uint32, count=NKV * HD, offset=off).copy(); off += NKV * HD * 4
P = np.frombuffer(b, dtype=np.float16, count=NKV * HD * HD, offset=off).astype(np.float32).reshape(NKV, HD, HD); off += NKV * HD * HD * 2
levels = []
for h in range(NKV):
    ln = struct.unpack_from("<I", b, off)[0]; off += 4
    levels.append(np.frombuffer(b, dtype=np.float16, count=ln, offset=off).astype(np.float32)); off += ln * 2
print("levels lens", [len(x) for x in levels])
codes = np.frombuffer(b, dtype=np.uint8, count=n * 384, offset=off).copy(); off += n * 384
signs = np.frombuffer(b, dtype=np.uint8, count=n * 64, offset=off).copy(); off += n * 64
norms = np.frombuffer(b, dtype=np.uint8, count=n * 8, offset=off).copy(); off += n * 8
nscale = np.frombuffer(b, dtype=np.float32, count=NKV, offset=off).copy(); off += NKV * 4
print("nscale", nscale)
U, S, SQ = [], [], []
for h in range(NKV):
    nt = struct.unpack_from("<I", b, off)[0]; off += 4
    U.append(np.frombuffer(b, dtype=np.float16, count=HD * nt, offset=off).astype(np.float32).reshape(HD, nt)); off += HD * nt * 2
    S.append(np.frombuffer(b, dtype=np.float16, count=1024, offset=off).astype(np.float32).reshape(32, 32)); off += 1024 * 2
    SQ.append(np.frombuffer(b, dtype=np.float16, count=128, offset=off).astype(np.float32).reshape(32, 4)); off += 128 * 2
print("U[0] shape", U[0].shape, "off after U", off)
m = 16384
bitK = np.unpackbits(codes.reshape(n, 384), axis=1, bitorder="little")[:m]
h = 0
g = geom[h*HD:(h+1)*HD]; bo = (g & 0xFFF).astype(np.int64); bb = ((g >> 12) & 7).astype(np.int64); lv = (g >> 17).astype(np.int64)
print("bb hist", np.bincount(bb, minlength=8), "lv range", lv.min(), lv.max(), "bo range", bo.min(), bo.max())
kh = np.empty((m, HD), np.float32)
for c in range(HD):
    v = np.zeros(m, np.int32)
    for j in range(int(bb[c])):
        v |= bitK[:, bo[c] + j].astype(np.int32) << j
    kh[:, c] = levels[h][lv[c] + v]
Kbase = kh @ P[h]
e = np.linalg.norm(Kbase[:16000] - rawK[:16000], axis=1) / np.linalg.norm(rawK[:16000], axis=1)
print(f"base only vs q4 K: mean {100*e.mean():.2f}%  median {100*np.median(e):.2f}%   abs mean {np.abs(Kbase[:16000]-rawK[:16000]).mean():.4f}")

sb = signs.reshape(n, 8, 8)[:m, h]
y2 = np.empty((m, 32), np.float32)
for k in range(32):
    y2[:, k] = SQ[h][k][(sb[:, k // 4] >> (2 * (k % 4))) & 3]
nd = norms.reshape(n, 8)[:m, h].astype(np.float32) / 255.0 * nscale[h]
yv = (y2 @ S[h]) * nd[:, None]
print("|delta| mean", np.linalg.norm(yv, axis=1).mean(), " |base|", np.linalg.norm(Kbase, axis=1).mean())
Keff = Kbase + yv @ U[h].T
e2 = np.linalg.norm(Keff[:16000] - rawK[:16000], axis=1) / np.linalg.norm(rawK[:16000], axis=1)
print(f"base+sketch vs q4 K: mean {100*e2.mean():.2f}%  median {100*np.median(e2):.2f}%")
# centroid check: is the reconstruction even in the right basis?
print("cos(Keff, q4 K) mean", np.mean(np.sum(Keff[:100] * rawK[:100], 1) /
      (np.linalg.norm(Keff[:100], axis=1) * np.linalg.norm(rawK[:100], axis=1))))
