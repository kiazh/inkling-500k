"""Training-free weight-SVD basis test, with the plan-50 decision-margin gate.

Commands:
  gguf_svd.py types                 type histogram + write-basis spectra (all layers)
  gguf_svd.py proj <K|V> <r>        model-basis rank-r projection at layer 5
  gguf_svd.py pca  <K|V> <r>        PCA rank-r projection at layer 5

The K/V vectors live in the 128-dim *output* space of W_k/W_v. For a weight
matrix W (1024 x 2304 = 8 heads x 128 rows, 2304 cols), the model's write basis
in K space is the row space, i.e. the LEFT singular vectors. The right singular
vectors are 2304-dim input directions and cannot compress a 128-dim K vector.
"""
import os, struct, sys, time
import numpy as np
from common import Dump, OUT, report, fmt, NQ, NKV, D
import dequant as dq

GGUF = os.path.join(os.path.dirname(__file__), "..", "..", "models",
                    "Inkling-2-Mini-UD-IQ2_XXS.gguf")


def read_gguf(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    n_t = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]
    types = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
             7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

    def rs():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rv(t):
        if t == 8:
            return rs()
        if t == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            return [rv(et) for _ in range(n)]
        fmt = types[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    for _ in range(n_kv):
        rs(); rv(struct.unpack("<I", f.read(4))[0])
    tens = {}
    for _ in range(n_t):
        name = rs()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        t = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        tens[name] = (dims, t, off)
    pos = f.tell()
    pos = (pos + 31) // 32 * 32
    return f, pos, tens


def load_tensor(f, base, tens, name, gate=True):
    dims, typ, off = tens[name]
    nblk = dims[0] * dims[1] // dq.BLOCK_VALS[typ]
    f.seek(base + off)
    raw = f.read(nblk * dq.BLOCK_BYTES[typ])
    return dq.dequant(raw, dims, typ, name, gate=gate), typ


def margin_stats(p):
    """p [n,3] normalized attention. Returns H, top10, maxp, top1-top2."""
    n = p.shape[0]
    H = -(p * np.log(np.maximum(p, 1e-30))).sum(0)
    k10 = min(10, n)
    top10 = np.partition(p, n - k10, axis=0)[-k10:].sum(0)
    mx = p.max(0)
    top2 = np.partition(p, n - 2, axis=0)[-2:]
    margin = top2[1] - top2[0]
    return H, top10, mx, margin


def eval_proj(d, outs, kv, Kh, Vh):
    """Error + margin for one KV head. p = exact K, q = Kh."""
    errs = []; sp = []; sq = []
    for t in range(NQ):
        n = int(d.valid[t])
        q = d.q[t].reshape(NKV, 3, D)[kv]
        bias = d.bias[t][kv * 3:kv * 3 + 3][:, d.idx[t, :n]].T
        se = (np.asarray(d.K[kv, :n]) @ q.T) * d.scale + bias
        sa = (Kh[:n] @ q.T) * d.scale + bias
        pe = np.exp(se - se.max(0)); pe /= pe.sum(0)
        pa = np.exp(sa - sa.max(0)); pa /= pa.sum(0)
        oe = outs[t, kv]
        oa = pa.T @ (Vh[:n] if Vh is not None else np.asarray(d.V[kv, :n]))
        errs.append(np.linalg.norm(oa - oe, axis=1) / np.linalg.norm(oe, axis=1))
        a, b = margin_stats(pe), margin_stats(pa)
        sp.append(np.stack(a)); sq.append(np.stack(b))
    return np.concatenate(errs), np.concatenate(sp, 1), np.concatenate(sq, 1)


def summarize(errs, sp, sq, tag, coefB):
    r = report(errs, tag)
    ep = sp.mean(1); eq = sq.mean(1)
    # ep/eq rows: H, top10, maxp, margin
    dH = (eq[0] - ep[0]) / ep[0] * 100
    dT = (eq[1] - ep[1]) / ep[1] * 100
    dM = (eq[2] - ep[2]) / ep[2] * 100
    loss = (ep[3] - eq[3]) / ep[3] * 100
    print(fmt(r) + f"  coef {coefB:.0f} B")
    print(f"    margin gate: entropy {ep[0]:.3f}->{eq[0]:.3f} ({dH:+.2f}%)  "
          f"top10 {ep[1]:.4f}->{eq[1]:.4f} ({dT:+.2f}%)  "
          f"maxp {ep[2]:.5f}->{eq[2]:.5f} ({dM:+.2f}%)  "
          f"top1-top2 {ep[3]:.5f}->{eq[3]:.5f}  MARGIN LOSS {loss:+.2f}%")
    return r


def cmd_types():
    t0 = time.time()
    f, base, tens = read_gguf(GGUF)
    print(f"gguf parsed {time.time()-t0:.2f}s; data base {base}")
    print("\n== ggml type histogram, all 24 layers ==")
    for side in ("attn_k", "attn_v", "attn_q"):
        hist = {}
        rows = []
        for il in range(24):
            name = f"blk.{il}.{side}.weight"
            if name not in tens:
                continue
            dims, typ, off = tens[name]
            hist[typ] = hist.get(typ, 0) + 1
            rows.append((il, typ, dims))
        s = "  ".join(f"{dq.TYPE_NAME.get(t, t)}:{n}" for t, n in sorted(hist.items()))
        print(f"{side:<8s} {s}")
        print("   " + " ".join(f"{il}:{dq.TYPE_NAME.get(t, t)}" for il, t, _ in rows))

    print("\n== dequant gate (finite + rms), layer 5 ==")
    for side in ("attn_k", "attn_v"):
        W, typ = load_tensor(f, base, tens, f"blk.5.{side}.weight")
        print(f"  {side} type {dq.TYPE_NAME[typ]} fp32 sum {W.sum():.3f}")

    print("\n== model write-basis spectra (LEFT singular vectors = K/V output space) ==")
    for side in ("attn_k", "attn_v"):
        caps = []; skipped = []
        by_type = {}
        for il in range(24):
            name = f"blk.{il}.{side}.weight"
            dims, typ, off = tens[name]
            if typ not in dq.BLOCK_BYTES:
                skipped.append((il, typ))
                continue
            W, _ = load_tensor(f, base, tens, name, gate=True)
            ev = []
            for h in range(NKV):
                s = np.linalg.svd(W[h * 128:(h + 1) * 128], compute_uv=False)
                e = s ** 2
                ev.append(e / e.sum())
            c = np.mean(ev, 0)
            caps.append(c)
            by_type.setdefault(typ, []).append(c)
        cap = np.mean(caps, 0)
        cs = np.cumsum(cap)
        print(f"{side}: " + "  ".join(f"r{r} {cs[r-1]*100:5.1f}%" for r in (4, 8, 16, 32, 64, 96, 128)))
        print(f"  first 8 {np.round(cap[:8]*100,2)}  layers {len(caps)}  skipped {skipped}")
        print(f"  per-layer r32 spread "
              f"{np.min([np.cumsum(c)[31] for c in caps])*100:.1f}-{np.max([np.cumsum(c)[31] for c in caps])*100:.1f}%")
        for typ, cl in sorted(by_type.items()):
            cc = np.mean(cl, 0)
            print(f"  {dq.TYPE_NAME[typ]:>5s} n={len(cl):2d}  r16 {np.cumsum(cc)[15]*100:5.1f}%  "
                  f"r32 {np.cumsum(cc)[31]*100:5.1f}%  r64 {np.cumsum(cc)[63]*100:5.1f}%")
    print(f"done {time.time()-t0:.1f}s")


def cmd_proj(side, r, mode):
    t0 = time.time()
    f, base, tens = read_gguf(GGUF)
    d = Dump(); outs = np.load(os.path.join(OUT, "refs.npz"))["out"]
    name = f"blk.5.attn_{side.lower()}.weight"
    W, typ = load_tensor(f, base, tens, name)
    X = d.K if side == "K" else d.V
    errs = []; sp = []; sq = []
    for h in range(NKV):
        if mode == "model":
            U, s, Vt = np.linalg.svd(W[h * 128:(h + 1) * 128], full_matrices=False)
            B = U[:, :r]
        else:
            mu0 = np.asarray(X[h]).mean(0)
            Xc0 = np.asarray(X[h]) - mu0
            C = (Xc0.T @ Xc0) / Xc0.shape[0]
            ev, V = np.linalg.eigh(C)
            B = V[:, ::-1][:, :r]
        mu = np.asarray(X[h]).mean(0)
        Xp = ((np.asarray(X[h]) - mu) @ B) @ B.T + mu
        Kh = Xp if side == "K" else None
        Vh = Xp if side == "V" else None
        e, a, b = eval_proj(d, outs, h, Kh if Kh is not None else np.asarray(d.K[h]),
                            Vh)
        errs.append(e); sp.append(a); sq.append(b)
        del Xp
    summarize(np.concatenate(errs), np.concatenate(sp, 1), np.concatenate(sq, 1),
              f"{mode}-{side} r{r} type {dq.TYPE_NAME[typ]}", r / 2)
    print(f"done {time.time()-t0:.1f}s")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "types":
        cmd_types()
    else:
        cmd_proj(sys.argv[2], int(sys.argv[3]), cmd)
