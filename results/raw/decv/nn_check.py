import numpy as np, sys, struct
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
from kwriter_probe import Probe, NKV, NQ

pr = Probe(r"C:\Users\kiash\inkling-500k\results\raw\kv16-16k\dump")
K = np.stack(pr.K)  # (8, nmax, 128)
V = np.stack(pr.V)
print("K", K.shape)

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
print("maxk", maxk)
Kb = payload[:kv]; Vb = payload[kv:kv*2]

def nn(x, bank):
    x = x / np.linalg.norm(x)
    bb = bank / np.linalg.norm(bank, axis=1, keepdims=True)
    c = bb @ x
    i = int(np.argmax(c))
    return i, float(c[i])

for sec, name, ref in ((Kb, "K", K), (Vb, "V", V)):
    print("==", name)
    for h in range(3):
        for t in (0, 1, 100, 16000):
            row = q4_dec(sec[(h*maxk+t)*80:(h*maxk+t+1)*80])
            i, c = nn(row, ref[h])
            print(f"  h{h} t{t}: best dump idx {i} cos {c:.4f}  (|row| {np.linalg.norm(row):.3f} |dump| {np.linalg.norm(ref[h][t]):.3f})")
