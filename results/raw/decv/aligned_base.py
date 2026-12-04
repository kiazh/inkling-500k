import numpy as np, sys, time
sys.path.insert(0, r"C:\Users\kiash\inkling-500k\scripts")
from kwriter_probe import Probe, NKV, NQ, pct, q_blk32

t0 = time.time()
pr = Probe(r"C:\Users\kiash\inkling-500k\results\raw\kv16-16k\dump")
nmax = pr.nmax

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
Kb = payload[:kv]; Vb = payload[kv:kv*2]

KqA, VqA, KqU, VqU = [], [], [], []
even = (np.arange(pr.nt) % 2) == 0
odd = ~even
for h in range(NKV):
    K = np.empty((nmax, 128), np.float32); V = np.empty((nmax, 128), np.float32)
    KU = np.empty((nmax, 128), np.float32); VU = np.empty((nmax, 128), np.float32)
    for j in range(nmax):
        KU[j] = q4_dec(Kb[(h*maxk+j)*80:(h*maxk+j+1)*80])
        VU[j] = q4_dec(Vb[(h*maxk+j)*80:(h*maxk+j+1)*80])
        if j == 0 or j < 15:
            K[j] = q_blk32(pr.K[h][j:j+1].astype(np.float64), 4)[0].astype(np.float32)
            V[j] = q_blk32(pr.V[h][j:j+1].astype(np.float64), 4)[0].astype(np.float32)
        else:
            K[j] = KU[j-14]
            V[j] = VU[j-14]
    KqA.append(K); VqA.append(V); KqU.append(KU); VqU.append(VU)
print(f"rows built [{time.time()-t0:.0f}s]", flush=True)

def show(tag, Kl, Vl):
    e, c = pr.err(Kl, Vl)
    s = pct(e[odd].ravel()); a = pct(e.ravel())
    print(f"  {tag:<34} odd {s['mean']:7.3f}%  p90 {s['p90']:6.2f} p99 {s['p99']:6.2f} "
          f"worst {s['worst']:6.2f}  cos {np.mean(c[odd]):.6f} | all {a['mean']:6.3f}", flush=True)
    return s

print("\n== unaligned (reproduce probe_eval) ==")
show("Kq4 only (file rows 0..16159)", KqU, None)
show("Kq4 + Vq4", KqU, VqU)
print("\n== aligned by nearest neighbour (file t = dump t+14) ==")
show("Kq4 only", KqA, None)
show("Kq4 + Vq4", KqA, VqA)
show("Kq4 + V f16 exact", KqA, None)
show("K f16 + Vq4", pr.K, VqA)

np.savez(r"C:\Users\kiash\inkling-500k\results\raw\decv\engine_aligned.npz",
         K=np.stack([k.astype(np.float16) for k in KqA]),
         V=np.stack([v.astype(np.float16) for v in VqA]),
         KU=np.stack([k.astype(np.float16) for k in KqU]),
         VU=np.stack([v.astype(np.float16) for v in VqU]))
print(f"saved [{time.time()-t0:.0f}s]")
