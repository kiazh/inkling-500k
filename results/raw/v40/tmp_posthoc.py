"""Post-hoc arm: fit the V40 container to the dump's q4-dequantised V.

This is the arm a 500K checkpoint can be converted to without a f32 capture
(srv30 stores only q4 V).  It measures the double quantisation: q4 -> 2.5 bit.
"""
import sys, time
import numpy as np

sys.path.insert(0, "scripts")
import v40_pack as v
from oscar_probe import q_blk32
from kwriter_probe import Probe, fit_lev, code_of, u_of, pct
from vwriter_probe import fit_dec_key, vhat_of, encode_cd

pr = Probe("results/raw/kv16-16k/dump")
t0 = time.time()
Vq4 = [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(8)]
V40q4 = []
for h in range(8):
    V = Vq4[h].astype(np.float64)
    bits = v.VBITS[h]
    R = v.wht_R(h + 1)
    Y = V @ R.T
    L = fit_lev(Y.astype(np.float32), 1 << bits, iters=10)
    Ln = L / np.maximum(np.abs(L).max(1, keepdims=True), 1e-30)
    c = code_of(Y.astype(np.float32), L)
    cn = c.copy()
    s = np.ones(Y.shape[0])
    ths = []
    for _ in range(3):
        U = u_of(c, Ln)
        tk = fit_dec_key(U, V, s)
        ths.append(tk.copy())
        c = encode_cd(V, tk, c, Ln, 4)
    U = u_of(c, Ln)
    th = fit_dec_key(U, V, s)
    rep = cn.copy()
    for t in ths:
        rep = encode_cd(V, t, rep, Ln, 4)
    assert np.array_equal(rep, c)
    V40q4.append(vhat_of(th, U).astype(np.float32))
    print(f"kv{h} {bits}bit done [{time.time()-t0:.0f}s]", flush=True)

Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(8)]
for tag, K, Vh in (("V-only (K exact)", pr.K, V40q4), ("joint (K q4)", Kq4, V40q4)):
    e, cc = pr.err(K, Vh)
    s = pct(e.ravel())
    print("%-18s mean %.4f  p90 %.3f  p99 %.3f  worst %.3f  cos %.6f"
          % (tag, s["mean"], s["p90"], s["p99"], s["worst"], float(np.mean(cc))))
print("elapsed %ds" % (time.time() - t0))
