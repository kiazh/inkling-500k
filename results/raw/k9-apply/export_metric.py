import os, sys, struct, numpy as np

ROOT = r"C:\Users\kiash\inkling-500k"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from kwriter_probe import Probe, NKV, NQ  # noqa

DUMP = os.path.join(ROOT, r"results\raw\kv16-16k\dump")
QD = os.path.join(ROOT, r"results\raw\sel-fit\qdump-16k-q16d1.bin")
CKPT = os.path.join(ROOT, r"results\raw\prefill-chain")
OUT = os.path.join(ROOT, r"results\raw\k9-apply")
LAYERS = [5, 11, 17, 23]
NTOP = 32
SCALE = 1.0 / np.sqrt(128.0)

def q4_dec(row):
    out = np.empty(128, np.float32)
    for b in range(4):
        d = np.frombuffer(row[b*20:b*20+2], dtype="<f2")[0].astype(np.float32)
        q = np.frombuffer(row[b*20+2:b*20+18], dtype=np.uint8)
        out[b*32:b*32+16] = d * ((q & 15).astype(np.float32) - 8)
        out[b*32+16:b*32+32] = d * ((q >> 4).astype(np.float32) - 8)
    return out

def load_q4(slot):
    b = open(os.path.join(CKPT, f"kv48-q16d3-s{slot:02}.bin"), "rb").read()
    payload = b[32:]
    hist = 12288 + 12288 + 27648 + 27648
    if (len(payload) - hist) % (2 * NKV * 80) == 0:
        kv = (len(payload) - hist) // 2
    else:
        kv = len(payload) // 2
    maxk = kv // (NKV * 80)
    K = np.empty((NKV, maxk, 128), np.float32)
    V = np.empty((NKV, maxk, 128), np.float32)
    for h in range(NKV):
        for t in range(maxk):
            K[h, t] = q4_dec(payload[(h*maxk+t)*80:(h*maxk+t+1)*80])
            V[h, t] = q4_dec(payload[kv+(h*maxk+t)*80:kv+(h*maxk+t+1)*80])
    return K, V

# exact layer-5 M from the probe dump (even fit tokens, bias/mask/V-distance)
pr = Probe(DUMP)
nt = pr.nt
even = (np.arange(nt) % 2) == 0
W5 = pr.weights_h(0)  # not used; per-head below
M = {}
for h in range(NKV):
    M[(5, h)] = pr.metric(h, pr.weights_h(h), tok=even)
print("layer 5 exact M from dump: nt", nt, "nmax", pr.nmax, flush=True)

# qdump proxy M for layers 11/17/23: softmax^2 with the q4 K/V, no bias/mask
qd = open(QD, "rb").read()
ns, nh, hd, nqt = struct.unpack_from("<IIII", qd, 8)
layers = struct.unpack_from("<%dI" % ns, qd, 24)
doff = 24 + ns * 4
Q = np.frombuffer(qd, dtype="<f4", count=nqt*ns*nh*hd, offset=doff).reshape(nqt, ns, nh, hd)
print("qdump", ns, layers, nqt, flush=True)
rng = np.random.default_rng(1234)
sample_t = rng.choice(nqt, size=min(128, nqt), replace=False)
for layer in [11, 17, 23]:
    K, V = load_q4(layer)
    nmax = K.shape[1]
    slots = [i for i, l in enumerate(layers) if l == layer]
    # cap keys for speed; 8192 evenly spaced keeps the softmax shape
    keys = np.linspace(0, min(nmax, 16384) - 1, min(8192, 16384)).astype(np.int64)
    Ks = K[:, keys, :].astype(np.float64)
    Vs = V[:, keys, :].astype(np.float64)
    Mh = [np.zeros((128, 128), np.float64) for _ in range(NKV)]
    for ti in sample_t:
        for kv in range(NKV):
            for j3 in range(3):
                h = kv * 3 + j3
                q = Q[ti, slots[0], h].astype(np.float64)
                s = SCALE * (Ks[kv] @ q)
                s -= s.max(); w = np.exp(s); w /= w.sum()
                o = w @ Vs[kv]
                d2 = ((Vs[kv] - o) ** 2).sum(1)
                alpha = float((w * w * d2 / max(o @ o, 1e-30)).sum())
                Mh[kv] += alpha * np.outer(q, q)
    for h in range(NKV):
        M[(layer, h)] = Mh[h] / np.trace(Mh[h])
    print("layer", layer, "proxy M done; slots", slots, flush=True)

# U32 = top-32 eigenvectors of M per layer/head
U32 = {}
for (layer, h), m in M.items():
    lam, U = np.linalg.eigh(0.5 * (m + m.T))
    U32[(layer, h)] = U[:, -NTOP:].astype(np.float32)

# Write K9M1: magic, n_layers, NKV, HD, NTOP, then per layer: u32 layer, M, U32
path = os.path.join(OUT, "k9_metric.bin")
with open(path, "wb") as f:
    f.write(b"K9M1")
    f.write(struct.pack("<IIII", len(LAYERS), NKV, 128, NTOP))
    for layer in LAYERS:
        f.write(struct.pack("<I", layer))
        for h in range(NKV):
            f.write(np.asarray(M[(layer, h)], dtype="<f4").tobytes())
        for h in range(NKV):
            f.write(np.asarray(U32[(layer, h)], dtype="<f4").tobytes())
print("wrote", path, os.path.getsize(path), "bytes")
np.savez(os.path.join(OUT, "k9_metric.npz"),
         **{f"M_{l}": np.stack([M[(l, h)] for h in range(NKV)]) for l in LAYERS},
         **{f"U_{l}": np.stack([U32[(l, h)] for h in range(NKV)]) for l in LAYERS})
