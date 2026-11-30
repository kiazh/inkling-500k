"""Probe: data stats, exact-union anchor, and the first scalar frontier."""
import os, time
import numpy as np
from common import Dump, relerr, report, fmt, OUT, NQ, NKV, NH, D, HEADS

os.makedirs(OUT, exist_ok=True)


def wht(n=128):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return (H / np.sqrt(n)).astype(np.float32)


def quant_blockwise(X, bits, rot=None, block=32):
    """Symmetric per-block absmax scalar quant. X [n,128] -> dequant [n,128], bytes."""
    n = X.shape[0]
    Y = X @ rot.T if rot is not None else X
    qmax = 2 ** (bits - 1) - 1
    Z = Y.reshape(n, 128 // block, block)
    s = np.abs(Z).max(axis=2, keepdims=True) / max(qmax, 1)
    s = np.where(s == 0, 1.0, s)
    Q = np.clip(np.rint(Z / s), -qmax - 1, qmax)
    Dq = (Q * s).reshape(n, 128)
    return Dq @ rot if rot is not None else Dq, 16 * bits + 8


def eval_codec(d, out_ref, Khat, Vhat, tag, bytes_key, tlist=None):
    t0 = time.time()
    e = d.eval_with(out_ref, Khat, Vhat, tlist)
    r = report(e, tag)
    r["B"] = bytes_key
    r["sec"] = time.time() - t0
    print(fmt(r) + f"  B/key {bytes_key:.1f}  ({r['sec']:.1f}s)")
    return r


def main():
    t0 = time.time()
    d = Dump()
    print(f"dump {d.path}")
    print(f"ntok {d.ntok}  valid min/med/max {d.valid.min()}/{int(np.median(d.valid))}/{d.valid.max()}")
    print(f"load+dequant {time.time()-t0:.1f}s")

    npz = os.path.join(OUT, "refs.npz")
    if os.path.exists(npz):
        z = np.load(npz)
        outs = z["out"]; part = z["part"]; vmean = z["vmean"]
        print("loaded refs.npz")
    else:
        outs = np.empty((NQ, NKV, 3, D), np.float32)
        part = np.zeros((NQ, NKV, 3), np.float32)
        for t in range(NQ):
            S, W, out, n = d.refs(t)
            outs[t] = out
            part[t] = 1.0 / (W ** 2).sum(axis=2)
        vmean = d.V[:, :d.valid[-1]].mean(1)
        np.savez(npz, out=outs, part=part, vmean=vmean)
        print(f"refs {time.time()-t0:.1f}s")

    pairs = outs.reshape(-1, D)
    print("\n-- attention shape --")
    print(f"participation ratio (n_eff): median {np.median(part):.1f}  p10 {np.percentile(part,10):.1f}  p90 {np.percentile(part,90):.1f}")
    vrms = np.sqrt((d.V ** 2).mean())
    print(f"output rms {np.sqrt((pairs**2).mean()):.4f}; V rms {vrms:.4f}; "
          f"||mean_V||/rms_V {np.linalg.norm(vmean)/vrms:.3f}")

    # ---- exact union anchor: f=0.25, top-k per head, union softmax ----
    f = 0.25
    errs = []
    for t in range(NQ):
        n = int(d.valid[t]); k = max(1, int(np.ceil(f * n)))
        S, W, out, _ = d.refs(t)
        for kv in range(NKV):
            U = np.zeros(n, bool)
            for j3 in range(3):
                U[np.argpartition(-S[kv, j3], k - 1)[:k]] = True
            outh = np.zeros((3, D), np.float32); sth = np.zeros(3)
            for j3 in range(3):
                w = W[kv, j3][U]; sth[j3] = w.sum()
                outh[j3] = w @ d.V[kv, :n][U]
            errs.append(relerr(outh / sth[:, None], out[kv]).ravel())
    e = np.concatenate(errs)
    print(f"anchor exact top-{f:.2f}: mean {e.mean()*100:.3f}%  p90 {np.percentile(e,90)*100:.2f}%  "
          f"p99 {np.percentile(e,99)*100:.2f}%")

    # ---- spectra ----
    print("\n-- eigenspectra (per kv head, mean over heads) --")
    for name, X in (("K", d.K), ("V", d.V)):
        evs = []
        for h in range(NKV):
            Xh = X[h] - X[h].mean(0, keepdims=True)
            C = (Xh.T @ Xh) / Xh.shape[0]
            ev = np.linalg.eigvalsh(C)[::-1]
            evs.append(ev / ev.sum())
        ev = np.mean(evs, 0)
        cap = np.cumsum(ev)
        print(f"{name}: r16 {cap[15]*100:.1f}%  r32 {cap[31]*100:.1f}%  r64 {cap[63]*100:.1f}%  "
              f"r96 {cap[95]*100:.1f}%  top1 {ev[0]*100:.1f}%")
        print(f"   first 8 {np.round(ev[:8]*100,2)}")

    R = wht()
    print("\n-- raw reconstruction error (storage), all keys, head 0 --")
    for bits in (4, 3, 2, 1):
        for name, X in (("K", d.K), ("V", d.V)):
            er = []; ew = []
            for h in range(NKV):
                Xq, _ = quant_blockwise(X[h], bits)
                er.append(np.linalg.norm(X[h] - Xq) / np.linalg.norm(X[h]))
                Xq, _ = quant_blockwise(X[h], bits, R)
                ew.append(np.linalg.norm(X[h] - Xq) / np.linalg.norm(X[h]))
            print(f"{name} {bits}b: direct {np.mean(er)*100:6.2f}%  WHT {np.mean(ew)*100:6.2f}%")

    print("\n-- output error, scalar K+V --")
    rows = []
    for bits in (4, 3, 2, 1):
        for rot, rname in ((None, "direct"), (R, "wht")):
            Khat = np.empty_like(d.K); Vhat = np.empty_like(d.V)
            for h in range(NKV):
                Khat[h], _ = quant_blockwise(d.K[h], bits, rot)
                Vhat[h], _ = quant_blockwise(d.V[h], bits, rot)
            b = (16 * bits + 8) * 2
            rows.append(eval_codec(d, outs, Khat, Vhat, f"scalar{bits}b {rname}", b))
    print(f"total {time.time()-t0:.1f}s")
    np.savez(os.path.join(OUT, "probe.npz"), out=outs, part=part, vmean=vmean)


if __name__ == "__main__":
    main()
