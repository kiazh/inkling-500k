"""Loop-sparse attention probe (FlashLoop U1) on the 500K qdump.

Reconstruct the pass-r attention output as

    o_r ~= o_{r-1} + sum_{j in S} (w_r[j] - w_{r-1}[j]) V[j]

with S the top-k key columns (k = 5/10/20/30 % of the document), chosen per
(token, KV head) by the summed |dw| of the 3 query heads. Two mass variants:

  freeze : o_hat = o_prev + sum_S dw V                  (the formula above)
  mass   : the unselected part of o_prev is rescaled so the total mass is 1,
           i.e. the selected columns keep their global softmax mass
  topk_w : sum_{S(w_r)} w_r V / sum_{S(w_r)} w_r        (standard sparse attention)
  prev   : S from w_{r-1} (no current-pass scan), freeze update

Reference: the full pass-r output with the same q4 K/V (what the engine computes
today). Error is the relative L2 per (token, query head), pre-W_O; the q4 V cell
gate (6.15 %) is the same pre-W_O metric from the 16K layer-5 probe.

CPU only, one KV head at a time. 16K screen and 500K path share the code.

Usage:
  python scripts/kv-loopsparse-probe.py --screen
  python scripts/kv-loopsparse-probe.py --qdump results/raw/sel-fit/qdump-500k-fit.bin \
      --tag srv30 --keys 499995 --tokens 16 --budgets 0.05,0.10,0.20,0.30
"""
import argparse
import json
import os
import struct
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("OMP_NUM_THREADS", "6")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "results/raw/prefill-chain")
OUT = os.path.join(ROOT, "results/raw/kv-loopsparse")
NKV, NH, HD = 8, 24, 128
SCALE = np.float32(1.0 / np.sqrt(128.0))
LAYER_SLOTS = {11: [1, 3, 5], 17: [2, 4, 6]}


def load_qdump(path):
    b = open(path, "rb").read(24 + 4 * 8)
    assert b[:8] == b"QDMP1\0\0\0", "not a QDMP1 dump"
    ns, nh, hd, ntok = struct.unpack_from("<4I", b, 8)
    layers = list(struct.unpack_from(f"<{ns}I", b, 24))
    off = 24 + 4 * ns
    n = ntok * ns * nh * hd
    Q = np.memmap(path, dtype="<f4", mode="r", offset=off, shape=(ntok, ns, nh, hd))
    return Q, layers, ntok


def read_head(path, maxk, h, nkeys, which):
    """which 'k' or 'v'; returns (nkeys,128) f32 from the 80 B q4 rows."""
    kv = maxk * 80 * NKV
    base = 32 + (h * maxk) * 80 + (0 if which == "k" else kv)
    raw = np.fromfile(path, dtype=np.uint8, count=nkeys * 80, offset=base)
    rb = raw.reshape(nkeys, 80)
    out = np.empty((nkeys, HD), np.float32)
    for blk in range(4):
        d = rb[:, blk * 20:blk * 20 + 2].copy().view("<f2").ravel().astype(np.float32)
        nb = rb[:, blk * 20 + 2:blk * 20 + 18]
        out[:, blk * 32:blk * 32 + 16] = d[:, None] * ((nb & 15).astype(np.float32) - 8.0)
        out[:, blk * 32 + 16:blk * 32 + 32] = d[:, None] * ((nb >> 4).astype(np.float32) - 8.0)
    return out


def weights(Qh, K):
    """Qh (T*3,128), K (n,128) -> w (T*3,n) f32, o (T*3,128) f32."""
    s = SCALE * (Qh @ K.T)
    s -= s.max(1, keepdims=True)
    np.exp(s, out=s)
    s /= s.sum(1, keepdims=True)
    return s


def pct(e):
    s = np.sort(np.asarray(e, np.float64).ravel())
    n = len(s)
    return dict(mean=100.0 * float(s.mean()),
                p90=100.0 * float(s[int(round((n - 1) * 0.90))]),
                p99=100.0 * float(s[int(round((n - 1) * 0.99))]),
                worst=100.0 * float(s[-1]))


def err(o, ref):
    d = o - ref
    e = np.sqrt((d * d).sum(-1) / np.maximum((ref * ref).sum(-1), 1e-300))
    c = (o * ref).sum(-1) / np.maximum(
        np.linalg.norm(o, axis=-1) * np.linalg.norm(ref, axis=-1), 1e-300)
    return e, c


def masks(score, T, k):
    m = np.zeros(score.shape, bool)
    for t in range(T):
        idx = np.argpartition(score[t], score.shape[1] - k)[score.shape[1] - k:]
        m[t, idx] = True
    return m


def run(args):
    qpath = args.qdump
    Q, layers, ntok = load_qdump(qpath)
    print(f"qdump {qpath}: {ntok} tokens, layers {layers}", flush=True)
    if args.tokens >= ntok:
        tok = np.arange(ntok)
    else:
        rng = np.random.default_rng(20261204)
        tok = np.sort(rng.choice(ntok, size=args.tokens, replace=False))
    budgets = [float(x) for x in args.budgets.split(",")]
    tag = args.tag
    res = {"dump": qpath, "tag": tag, "keys": args.keys, "tokens": len(tok),
           "budgets": budgets, "visits": {}}
    t0 = time.time()
    for layer, slots in LAYER_SLOTS.items():
        if args.layer and layer != args.layer:
            continue
        path = os.path.join(CKPT, f"kv48-{tag}-s{layer:02}.bin")
        ln = struct.unpack_from("<Q", open(path, "rb").read(32), 8)[0]
        hist = 12288 + 12288 + 27648 + 27648 if layer == 5 else 0
        kv = (ln - hist) // 2
        maxk = kv // (NKV * 80)
        nkeys = min(args.keys, maxk)
        print(f"L{layer}: {path} maxk {maxk}, nkeys {nkeys}, tokens {len(tok)}", flush=True)
        # Q for the three visits, (T, 3, 128) per kv head
        qs = [np.asarray(Q[tok, sl], np.float32) for sl in slots]
        arms = {}
        per_head = {}
        for vi in (1, 2):
            prev = vi - 1
            for b in budgets:
                for variant in ("mass", "freeze", "prev", "topk_w"):
                    arms.setdefault((vi, b, variant), {"e": [], "c": [], "eh": [],
                                                       "cap": [], "drop": []})
        for kvh in range(NKV):
            K = read_head(path, maxk, kvh, nkeys, "k")
            V = read_head(path, maxk, kvh, nkeys, "v")
            W = []
            O = []
            for vi in range(3):
                Qh = qs[vi][:, kvh * 3:kvh * 3 + 3, :].reshape(-1, HD)
                w = weights(Qh, K)
                o = w @ V
                W.append(w)
                O.append(o)
            T = len(tok)
            for vi in (1, 2):
                dw = W[vi] - W[vi - 1]
                score = np.abs(dw).reshape(T, 3, nkeys).sum(1)
                pscore = W[vi - 1].reshape(T, 3, nkeys).sum(1)
                wscore = W[vi].reshape(T, 3, nkeys).sum(1)
                for b in budgets:
                    k = max(1, int(round(b * nkeys)))
                    for variant in ("mass", "freeze", "prev", "topk_w"):
                        if variant == "prev":
                            m = masks(pscore, T, k)
                        elif variant == "topk_w":
                            m = masks(wscore, T, k)
                        else:
                            m = masks(score, T, k)
                        m3 = np.repeat(m, 3, axis=0)
                        key = (vi, b, variant)
                        a = arms[key]
                        if variant == "freeze":
                            ohat = O[vi - 1] + (dw * m3) @ V
                        elif variant == "prev":
                            ohat = O[vi - 1] + (dw * m3) @ V
                        elif variant == "topk_w":
                            num = (W[vi] * m3) @ V
                            ohat = num / np.maximum((W[vi] * m3).sum(1), 1e-30)[:, None]
                        else:
                            sp = (W[vi - 1] * m3).sum(1)
                            sc = (W[vi] * m3).sum(1)
                            unsel = O[vi - 1] - (W[vi - 1] * m3) @ V
                            scale = (1.0 - sc) / np.maximum(1.0 - sp, 1e-9)
                            scale = np.where(1.0 - sp < 1e-9, 0.0, scale)
                            ohat = unsel * scale[:, None] + (W[vi] * m3) @ V
                        e, c = err(ohat, O[vi])
                        a["e"].append(e)
                        a["c"].append(c)
                        a["eh"].append(e.reshape(T, 3).mean(0))
                        a["cap"].append(float(np.abs(dw * m3).sum() / np.maximum(np.abs(dw).sum(), 1e-30)))
                        a["drop"].append(float(-(dw * (~m3)).sum() / 3.0))
                        del m, m3
                del score, pscore, wscore
            print(f"  L{layer} kv{kvh} done [{time.time()-t0:.0f}s]", flush=True)
            del K, V, W, O
        # aggregate
        for (vi, b, variant), a in arms.items():
            e = np.concatenate(a["e"])
            c = np.concatenate(a["c"])
            eh = np.concatenate(a["eh"])
            d = dict(err=pct(e), cos=float(c.mean()),
                     worst_head=float(100.0 * np.max(eh)),
                     cap=float(np.mean(a["cap"])), drop=float(np.mean(a["drop"])),
                     k=b, variant=variant, pass_=vi)
            res["visits"].setdefault(f"L{layer}", []).append(d)
            print(f"  L{layer} p{vi} {variant:<7} k={b:.2f} mean {d['err']['mean']:6.2f} "
                  f"p99 {d['err']['p99']:7.2f} worst-head {d['worst_head']:6.2f} "
                  f"cap {d['cap']:.3f} drop {d['drop']:+.4f}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, args.name)
    json.dump(res, open(path, "w"), indent=1)
    print(f"wrote {path}  total {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--qdump", default="")
    ap.add_argument("--tag", default="srv30")
    ap.add_argument("--keys", type=int, default=499995)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--budgets", default="0.05,0.10,0.20,0.30")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--name", default="loopsparse.json")
    a = ap.parse_args()
    if a.screen:
        a.qdump = os.path.join(ROOT, "results/raw/sel-fit/qdump-16k-q16d1.bin")
        a.tag = "q16d3"
        a.keys = 16384
        a.tokens = 64
        a.name = "screen-16k.json"
    run(a)
