import numpy as np, sys
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
from kwriter_probe import Probe, NKV

pr = Probe(r"C:\Users\kiash\inkling-500k\results\raw\kv16-16k\dump")
K = np.stack(pr.K)

def q4_dec(row):
    out = np.empty(128, np.float32)
    for blk in range(4):
        d = np.frombuffer(row[blk*20:blk*20+2], dtype="<f2")[0].astype(np.float32)
        q = np.frombuffer(row[blk*20+2:blk*20+18], dtype=np.uint8)
        out[blk*32:blk*32+16] = d * ((q & 15).astype(np.float32) - 8)
        out[blk*32+16:blk*32+32] = d * ((q >> 4).astype(np.float32) - 8)
    return out

raw = open(r"C:\Users\kiash\inkling-500k\results\raw\prefill-chain\kv48-q16d3-s05.bin", "rb").read()
payload = raw[32:]
hist = 12288 + 12288 + 27648 + 27648
kv = (len(payload) - hist)//2
maxk = kv//(NKV*80)
Kb = payload[:kv]
rows = [q4_dec(Kb[(0*maxk+t)*80:(0*maxk+t+1)*80]) for t in range(80)]
rows = np.stack(rows)
Rn = rows/np.linalg.norm(rows, axis=1, keepdims=True)
Kn = K[0]/np.linalg.norm(K[0], axis=1, keepdims=True)
C = Rn @ Kn.T
best = C.argmax(1); bc = C.max(1)
print("file row t -> dump idx / cos:")
for t in range(0, 40):
    print(f"  {t:3d} -> {best[t]:5d}  {bc[t]:.4f}")
print("diffs (t>=5):", (best[5:] - np.arange(5, 80)).tolist())
