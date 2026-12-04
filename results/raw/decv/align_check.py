import numpy as np, os, sys
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
from kwriter_probe import Probe, NKV, NQ

pr = Probe(r"C:\Users\kiash\inkling-500k\results\raw\kv16-16k\dump")
print("nmax", pr.nmax, "nt", pr.nt)
HD = 128

def q4_dec(row, nblk=4):
    out = np.empty(128, np.float32)
    for blk in range(nblk):
        d = np.frombuffer(row[blk*20:blk*20+2], dtype="<f2")[0].astype(np.float32)
        q = np.frombuffer(row[blk*20+2:blk*20+18], dtype=np.uint8)
        out[blk*32:blk*32+16] = d * ((q & 15).astype(np.float32) - 8)
        out[blk*32+16:blk*32+32] = d * ((q >> 4).astype(np.float32) - 8)
    return out

q4 = open(r"C:\Users\kiash\inkling-500k\results\raw\prefill-chain\kv48-q16d3-s05.bin", "rb").read()
payload = q4[32:]
hist = 12288 + 12288 + 27648 + 27648
print("len", len(q4), "payload-hist", len(payload)-hist, "div1280", (len(payload)-hist) % 1280)
kv = (len(payload) - hist)//2
maxk = kv//(NKV*80)
print("kv bytes", kv, "maxk", maxk)

# dump K vs q4 K for head 0, offset 0: relative error per row
for off in (0, 16160-16160, 16384-16160):
    rows = np.stack([q4_dec(payload[(0*maxk+off+t)*80:(0*maxk+off+t+1)*80]) for t in range(0, 200)])
    ref = pr.K[0][:200]
    d = np.linalg.norm(rows-ref, axis=1)/np.linalg.norm(ref, axis=1)
    print(f"off {off}: rel err mean {d.mean()*100:.2f}%  first {d[0]*100:.2f}  d0 norm ratio {np.linalg.norm(rows[0])/np.linalg.norm(ref[0]):.3f}")

# is the file head-major or key-major? test head 1 with both layouts
ref = pr.K[1][:200]
for name, fn in (("headmajor", lambda t: (1*maxk+t)*80), ("keymajor", lambda t: (t*NKV+1)*80)):
    rows = np.stack([q4_dec(payload[fn(t):fn(t)+80]) for t in range(0, 200)])
    d = np.linalg.norm(rows-ref, axis=1)/np.linalg.norm(ref, axis=1)
    print(f"{name}: rel err mean {d.mean()*100:.2f}%  d0 {d[0]*100:.2f}")

# maybe K section starts at 0 but is V, and V section is K?
rows = np.stack([q4_dec(payload[(kv) + (0*maxk+t)*80:(kv) + (0*maxk+t)*80+80]) for t in range(0, 200)])
d = np.linalg.norm(rows-ref, axis=1)/np.linalg.norm(ref, axis=1)
print("second section vs K1: rel err mean", d.mean()*100)
dv = np.linalg.norm(rows-pr.V[1][:200], axis=1)/np.linalg.norm(pr.V[1][:200], axis=1)
print("second section vs V1: rel err mean", dv.mean()*100)
