"""Training-free weight-SVD basis test.

The K/V vectors live in the 128-dim *output* space of W_k/W_v. For a weight
matrix W (1024 x 2304 = 8 heads x 128 rows, 2304 cols), the model's write basis
in K space is the row space, i.e. the LEFT singular vectors. The right singular
vectors are 2304-dim input directions and cannot compress a 128-dim K vector.
Both spectra are reported; the left basis is the one evaluated.

GGUF stores Q8_0 for attn_k/attn_v (type 8): 34 B per 32 values.
"""
import os, struct, time
import numpy as np
from common import Dump, OUT, report, fmt, NQ, NKV, D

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


def load_q8(f, base, dims):
    ne0, ne1 = dims[0], dims[1]
    nblk = ne0 // 32
    f.seek(base)
    buf = f.read(ne1 * nblk * 34)
    arr = np.frombuffer(buf, np.uint8).reshape(ne1, nblk, 34)
    d = arr[:, :, 0:2].copy().view(np.float16).astype(np.float32)
    q = arr[:, :, 2:34].copy().view(np.int8).astype(np.float32)
    return (q * d).reshape(ne1, ne0)


def eval_side(d, outs, side, Xproj):
    """Xproj: list of per-head [ntok,128] arrays. Other side stays exact."""
    errs = []
    for h in range(NKV):
        Kh = Xproj[h] if side == "K" else d.K[h]
        Vh = Xproj[h] if side == "V" else d.V[h]
        errs.append(d.eval_head(outs, h, Kh, Vh))
    return np.concatenate(errs)


def main():
    t0 = time.time()
    f, base, tens = read_gguf(GGUF)
    print(f"gguf parsed {time.time()-t0:.2f}s; data base {base}")
    d = Dump(); outs = np.load(os.path.join(OUT, "refs.npz"))["out"]
    print(f"dump loaded {time.time()-t0:.2f}s")

    # Layer 5 is the dump layer. Spectra for all layers, basis test on layer 5.
    print("\n== model write-basis spectra (left singular vectors = K/V output space) ==")
    layers = list(range(24))
    for side in ("attn_k", "attn_v"):
        caps = []; skipped = []
        for il in layers:
            name = f"blk.{il}.{side}.weight"
            dims, typ, off = tens[name]
            if typ != 8:
                skipped.append((il, typ))
                continue
            W = load_q8(f, base + off, dims)
            ev = []
            for h in range(NKV):
                s = np.linalg.svd(W[h * 128:(h + 1) * 128], compute_uv=False)
                e = s ** 2
                ev.append(e / e.sum())
            caps.append(np.mean(ev, 0))
        cap = np.mean(caps, 0)
        cs = np.cumsum(cap)
        print(f"{side}: " + "  ".join(f"r{r} {cs[r-1]*100:5.1f}%" for r in (4, 8, 16, 32, 64, 96, 128)))
        print(f"  first 8 {np.round(cap[:8]*100,2)}  layers {len(caps)}  skipped(non-Q8) {skipped}")
        print(f"  per-layer r32 spread "
              f"{np.min([np.cumsum(c)[31] for c in caps])*100:.1f}-{np.max([np.cumsum(c)[31] for c in caps])*100:.1f}%")

    print("\n== layer 5 basis projection, exact coefficients ==")
    for side in ("K", "V"):
        name = f"blk.5.attn_{side.lower()}.weight"
        dims, typ, off = tens[name]
        W = load_q8(f, base + off, dims)
        X = d.K if side == "K" else d.V
        for r in (16, 32, 64, 96):
            Xp = []
            for h in range(NKV):
                U, s, Vt = np.linalg.svd(W[h * 128:(h + 1) * 128], full_matrices=False)
                B = U[:, :r]
                mu = X[h].mean(0)
                Xp.append(((np.asarray(X[h]) - mu) @ B) @ B.T + mu)
            e = eval_side(d, outs, side, Xp)
            rp = report(e, f"model-{side} r{r} exact")
            print(fmt(rp) + f"  coef {r/2:.0f} B")
            del Xp

    print("\n== PCA projection, same ranks, exact coefficients ==")
    for side in ("K", "V"):
        X = d.K if side == "K" else d.V
        for r in (16, 32, 64, 96):
            Xp = []
            for h in range(NKV):
                mu = X[h].mean(0)
                Xc = np.asarray(X[h]) - mu
                C = (Xc.T @ Xc) / Xc.shape[0]
                ev, V = np.linalg.eigh(C)
                B = V[:, ::-1][:, :r]
                Xp.append((Xc @ B) @ B.T + mu)
            e = eval_side(d, outs, side, Xp)
            rp = report(e, f"pca-{side} r{r} exact")
            print(fmt(rp) + f"  coef {r/2:.0f} B")
            del Xp
    print(f"total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
