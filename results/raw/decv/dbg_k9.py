import numpy as np, sys, os
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
import decv_probe as dv
from kwriter_probe import Probe, NKV
HD = 128

pr = Probe(r"C:\Users\kiash\inkling-500k\results\raw\kv16-16k\dump")
Kb, Vb, maxk = dv.load_ckpt(dv.CKPT)
shift, frac = dv.find_shift(pr, Kb, maxk)
print("shift", shift)
rawV = np.stack([dv.q4_dec(Vb[(0 * maxk + t) * 80:(0 * maxk + t + 1) * 80]) for t in range(16384)])
Va0 = dv.align_from_raw(pr, rawV, 0, shift, pr.V[0])
rawK = np.stack([dv.q4_dec(Kb[(0 * maxk + t) * 80:(0 * maxk + t + 1) * 80]) for t in range(16384)])
Ka0 = dv.align_from_raw(pr, rawK, 0, shift, pr.K[0])

# re-decode K9 head 0 by hand, testing orientations
import struct
b = open(dv.K9, "rb").read()
n = struct.unpack_from("<I", b, 8)[0]
print("k9 n", n, "file", len(b))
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

h = 0; m = 16384
bitV = np.unpackbits(vcodes.reshape(n, 320), axis=1, bitorder="little")[:m]
VOFF = 0
u = np.empty((m, HD), np.float32)
for d in range(HD):
    base = VOFF * 8 + d * dv.VBITS[h]
    v = np.zeros(m, np.int32)
    for j in range(dv.VBITS[h]):
        v |= bitV[:, base + j].astype(np.int32) << j
    u[:, d] = vlev[h][d][v]
A1 = u @ vdec[h].T + vbias[h]
A2 = u @ vdec[h] + vbias[h]
# per-key relative error against the q4 V (raw rows, no shift): V row t <-> rawV[t]
for name, Vh in (("u@vdec.T", A1), ("u@vdec", A2)):
    e = np.linalg.norm(Vh[:16000] - rawV[:16000], axis=1) / np.linalg.norm(rawV[:16000], axis=1)
    print(f"  {name}: per-key rel err mean {100*e.mean():.2f}%  median {100*np.median(e):.2f}%")

# K check: K9 K vs raw q4 K (same rows)
bitK = np.unpackbits(codes.reshape(n, 384), axis=1, bitorder="little")[:m]
g = geom[0:HD]; bo = (g & 0xFFF).astype(np.int64); bb = ((g >> 12) & 7).astype(np.int64); lv = (g >> 17).astype(np.int64)
kh = np.empty((m, HD), np.float32)
for c in range(HD):
    v = np.zeros(m, np.int32)
    for j in range(int(bb[c])):
        v |= bitK[:, bo[c] + j].astype(np.int32) << j
    kh[:, c] = levels[0][lv[c] + v]
sb = signs.reshape(n, 8, 8)[:m, 0]
y2 = np.empty((m, 32), np.float32)
for k in range(32):
    y2[:, k] = SQ[0][k][(sb[:, k // 4] >> (2 * (k % 4))) & 3]
nd = norms.reshape(n, 8)[:m, 0].astype(np.float32) / 255.0 * nscale[0]
kh += ((y2 @ S[0]) * nd[:, None]) @ U[0].T
K9 = kh @ P[0]
e = np.linalg.norm(K9[:16000] - rawK[:16000], axis=1) / np.linalg.norm(rawK[:16000], axis=1)
print(f"  K9 K vs q4 K: per-key rel err mean {100*e.mean():.2f}%  median {100*np.median(e):.2f}%")
print("  |q4 K| mean", np.linalg.norm(rawK[:16000], axis=1).mean(), "|K9|", np.linalg.norm(K9[:16000], axis=1).mean())
