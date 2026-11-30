"""fit-sigma-mix: offline, CPU-only evaluation of the regime-mixture Sigma_q.

The engine's sparse-KV selector scores keys with a pq88w sketch under a whitening
metric Sigma.  This script rebuilds the exact engine pipeline on the host from

  * the reference-query dumps  results/raw/sel-fit/qdump-*.bin  (QDMP1),
  * the q4 K/V checkpoint     results/raw/prefill-chain/kv48-c30-s05.bin,
  * the engine's bias table   results/raw/sel-fit/mix-q/*/bias.bin,

and measures the SAME quantity the engine's `--bench-sel` audit prints:

    out err = || out_sparse - out_dense || / || out_dense ||

pooled over all 24 query heads x 128 dims of one query visit, where out_dense is
the exact softmax over all 499,995 q4 keys (plus the learned sink) and out_sparse
is the selector's top-f union + forced sink/recent window + the lambda=1.4 tail
summary.  The reproduction is calibrated against the in-engine smoke numbers
(see docs/sigma-mix.md): it lands within 0.1-1.1 points of the engine on the
same query, which is enough to rank arms but is stated as a caveat for absolutes.

Holds:

  six    the engine's smoke protocol: answer tokens {1000,1500,2000,3000,4000,
         5000} and doc token 0 are held out of the fit.  Matches the cached
         engine fits in results/raw/sel-fit/mixture/cache-a*.
  wide   six + the position-table tokens, so a per-position sweep never
         evaluates a token that trained the metric.
  doc    Sigma_doc fit on tokens 0..63, evaluated on 64..124 (every 4th); the
         document-regime hold (--docfit split).

Modes:
  curve     Sigma-only proxies (no K/V read): spectrum and HS overlap.
  eval      full out-err for a query list x alpha grid (the main mode).
  positions the per-position sweep t = 0,1,2,4,...,5000 (implies wide hold).
  stability split-half HS of the doc metric (64/64) and answer metric (even/odd).
  summary   print means/worst/oracle from the three eval JSONs.

Examples (CPU only; use a numpy/BLAS interpreter, e.g. the machina venv):
  python scripts/fit-sigma-mix.py curve
  python scripts/fit-sigma-mix.py eval --queries four,extra \
      --alphas 0,0.1,0.2,0.5,1.0 --out results/raw/sel-fit/mix2/cpu-six.json
  python scripts/fit-sigma-mix.py positions \
      --alphas 0,0.1,0.2,0.5,1.0 --out results/raw/sel-fit/mix2/cpu-pos.json
  python scripts/fit-sigma-mix.py eval --queries docsplit --docfit split \
      --alphas 0,0.1,0.5,1.0 --out results/raw/sel-fit/mix2/cpu-doc.json
"""
import argparse
import json
import os
import struct
import time

import numpy as np

NKV, NH, HD = 8, 24, 128
NSPLIT, KSUB, SDIM = 8, 256, 16
S0, RECENT = 4, 1024
FRAC, LAM = 0.055, 1.4
SCALE = 1.0 / np.sqrt(HD)
EXTENT = 1025
N_KEYS = 499_995
TAU = 1.0 + 0.1 * np.log(N_KEYS / 8192.0)   # tau_of(q0=N_KEYS-1, 0.1)
FIT_KEYS, FIT_WIN = 3072, 768

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QD_ANS = os.path.join(ROOT, r"results\raw\sel-fit\qdump-500k-c30.bin")
QD_DOC = os.path.join(ROOT, r"results\raw\sel-fit\qdump-128k-l5.bin")
KV_L5 = os.path.join(ROOT, r"results\raw\prefill-chain\kv48-c30-s05.bin")
BIAS = os.path.join(ROOT, r"results\raw\sel-fit\mix-q\ans-t1500\bias.bin")

SIX = {1000, 1500, 2000, 3000, 4000, 5000}
POS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 1500, 2000, 3000, 4000, 5000]


# ------------------------------------------------------------------ dumps and sigma
def load_qdump(path, layer):
    b = open(path, "rb").read()
    assert b[:8] == b"QDMP1\0\0\0", path
    n_slots, nh, hd, n_tok = struct.unpack_from("<4I", b, 8)
    layers = list(struct.unpack_from(f"<{n_slots}I", b, 24))
    off = 24 + 4 * n_slots
    arr = np.frombuffer(b, dtype="<f4", offset=off,
                        count=n_tok * n_slots * nh * hd).reshape(n_tok, n_slots, nh, hd)
    slots = [i for i, l in enumerate(layers) if l == layer]
    if not slots:
        raise SystemExit(f"{path}: layer {layer} absent")
    return arr, slots, layers


def sigma(dump, layer, skip):
    """Sigma_q[kv] = (1/nq) sum over the 3 query heads of kv and every visit of
    `layer` of q q^T, uncentred, exactly serve-500k's q_sigma()."""
    arr, slots, _ = dump
    S = np.zeros((NKV, HD, HD), np.float64)
    ntok = 0
    for t in range(arr.shape[0]):
        if t in skip:
            continue
        x = arr[t, slots].astype(np.float64)          # (ns,24,128)
        for kv in range(NKV):
            q = x[:, kv*3:(kv+1)*3, :].reshape(-1, HD)
            S[kv] += q.T @ q
        ntok += 1
    nq = ntok * len(slots) * 3
    return S / nq, nq


def clip_eig(S):
    """Engine's 1e-4*lmax clip and the Sigma^+-1/2 pair.  Both sides commute, so
    q_w . k_w = q . k exactly and only the quantiser residual metric changes."""
    w, V = np.linalg.eigh(S)
    w = np.maximum(w, 1e-4 * max(w[-1], 1e-30))
    return (V * (1.0 / np.sqrt(w))) @ V.T, (V * np.sqrt(w)) @ V.T


def hs_overlap(A, B):
    a, b = A / np.trace(A), B / np.trace(B)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


# ------------------------------------------------------------------ q4 kv + codec
def deq_rows(rows):
    """80 B -> 128 f32, the attn_fused4 layout (4 blocks x 32 dims, f16 scale,
    16 packed nibble bytes at o+2..o+17)."""
    n = rows.shape[0]
    out = np.empty((n, HD), np.float32)
    for b in range(4):
        o = b * 20
        sc = np.ascontiguousarray(rows[:, o:o+2]).view("<f2").astype(np.float32).reshape(n)
        by = rows[:, o+2:o+18]
        lo = (by & 15).astype(np.float32) - 8.0
        hi = (by >> 4).astype(np.float32) - 8.0
        out[:, b*32:b*32+16] = lo * sc[:, None]
        out[:, b*32+16:b*32+32] = hi * sc[:, None]
    return out


class KV:
    def __init__(self, path):
        self.b = np.memmap(path, dtype=np.uint8, mode="r")
        self.stride = (len(self.b) - 32 - 79872) // (2 * NKV * 80)
        self.kbase = 32
        self.vbase = 32 + NKV * self.stride * 80

    def band(self, which, kv, off, n):
        base = ((self.kbase if which == "k" else self.vbase) +
                kv * self.stride * 80 + off * 80)
        return np.asarray(self.b[base:base + n*80]).reshape(n, 80)


def train_pq(pts, iters=6):
    """The engine's deterministic k-means (attn-refine train_pq): init centroid c
    = pts[(c*7919+13) % n], 6 Lloyd iterations, independently per 16-dim split."""
    n = len(pts)
    out = np.empty((NSPLIT, KSUB, SDIM), np.float32)
    for s in range(NSPLIT):
        x = pts[:, s*SDIM:(s+1)*SDIM]
        cb = np.array([x[(c*7919+13) % n] for c in range(KSUB)], np.float32)
        for _ in range(iters):
            d2 = (x*x).sum(1)[:, None] - 2.0 * (x @ cb.T) + (cb*cb).sum(1)[None, :]
            a = d2.argmin(1)
            for c in range(KSUB):
                m = a == c
                if m.any():
                    cb[c] = x[m].mean(0)
        out[s] = cb
    return out


def fit_head(src, sig):
    """serve-500k sel_fit_head, CPU: mu_k over the 3072-key sample, Sigma^+-1/2,
    whitened sample, deterministic k-means.  mu = wk@mu_k."""
    mu_k32 = src.mean(0).astype(np.float32)
    wq, wk = clip_eig(sig)
    mu_w = (wk @ mu_k32.astype(np.float64)).astype(np.float32)
    pts = ((src.astype(np.float64) - mu_k32) @ wk.T).astype(np.float32)
    cent = train_pq(pts)
    return dict(wq=wq.astype(np.float32), wkey=wk.astype(np.float32),
                cent=cent, mu=mu_w)


def sample_rows(kvsrc, kv, n):
    """The engine's 3072-row fit sample: 4 windows of 768 at evenly spaced offsets."""
    per = min(FIT_WIN, n)
    wins = max(1, FIT_KEYS // per)
    return np.concatenate([deq_rows(kvsrc.band("k", kv,
                              (w * (n - per)) // (wins - 1) if wins > 1 else 0, per))
                           for w in range(wins)], 0)


def encode(kf, wkey, cent, mu, chunk=65536):
    """pq_encode.comp: kw = wkey@k - mu, code = nearest centroid per split."""
    n = kf.shape[0]
    codes = np.empty((n, NSPLIT), np.uint8)
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        kw = kf[i:j] @ wkey.T - mu
        for s in range(NSPLIT):
            x = kw[:, s*SDIM:(s+1)*SDIM]
            cb = cent[s]
            d2 = (x*x).sum(1)[:, None] - 2.0*(x @ cb.T) + (cb*cb).sum(1)[None, :]
            codes[i:j, s] = d2.argmin(1)
    return codes


def lut_for(q24, fit, kv):
    """pq_lut.comp: the 2048 code scores and the uncoded mean term for 3 heads."""
    q3 = q24[kv*3:(kv+1)*3].astype(np.float32)
    qw = q3 @ fit["wq"].T                           # (3,128)
    cent = fit["cent"]
    lut = np.empty((3, NSPLIT, KSUB), np.float32)
    for s in range(NSPLIT):
        lut[:, s, :] = (qw[:, s*SDIM:(s+1)*SDIM] @ cent[s].T) * SCALE
    mdot = (qw @ fit["mu"]) * SCALE
    return lut, mdot


def pq_scores(codes, lut, mdot):
    n = codes.shape[0]
    sc = np.empty((3, n), np.float32)
    for h in range(3):
        v = np.full(n, mdot[h], np.float32)
        for s in range(NSPLIT):
            v += lut[h, s, codes[:, s]]
        sc[h] = v
    return sc


def select(sc, n_keys):
    """pq_thresh_eng + pq_scan: a strided sample per head sets the threshold
    (26 bisections); the scan takes score > thr over the whole pool."""
    r0 = n_keys - RECENT
    pool = r0 - S0
    stride = max(64, (pool + 4095)//4096)
    ns = min(4096, (pool + stride - 1)//stride)
    idx = S0 + np.arange(ns, dtype=np.int64)*stride
    sample = sc[:, idx]
    want = min(max(int(np.ceil(ns*FRAC)), 1), ns)
    sel = np.zeros_like(sc, dtype=bool)
    thrs = np.empty(3, np.float32)
    for h in range(3):
        a = float(sample[h].min()); b = float(sample[h].max())
        for _ in range(26):
            mid = 0.5*(a+b)
            if int((sample[h] > mid).sum()) >= want:
                a = mid
            else:
                b = mid
        thrs[h] = b
        sel[h] = sc[h] > b
    return sel, thrs


def bias_table():
    return np.fromfile(BIAS, dtype="<f4").reshape(-1, NH, EXTENT)[0]   # (24,1025)


def exact_scores(kf, q24, kv, bias, qpos):
    q3 = q24[kv*3:(kv+1)*3].astype(np.float32)
    ex = (kf @ q3.T).astype(np.float64) * SCALE
    dd = np.minimum(EXTENT-1, qpos - np.arange(kf.shape[0]))
    ex += bias[kv*3:(kv+1)*3].T[dd]
    ex *= TAU
    return ex


def head_eval(kf, vf, codes, fits, q24, kv, bias, qpos, ktot, vtot):
    """Per-alpha (err_num, err_den, union fraction, captured mass) for one head."""
    n = kf.shape[0]
    pool = n - RECENT - S0
    ex = exact_scores(kf, q24, kv, bias, qpos)
    m = ex.max(0)
    w = np.exp(ex - m)
    wsum = w.sum(0) + np.exp(-m)
    dense = (vf.T @ w) / wsum
    res = []
    for a in sorted(codes):
        lut, mdot = lut_for(q24, fits[a][kv], kv)
        psc = pq_scores(codes[a], lut, mdot)
        sel, thrs = select(psc, n)
        u = np.flatnonzero(sel.any(0))
        ukeys = np.union1d(u, np.r_[0:S0, n-RECENT:n])
        es = ex[ukeys]
        ws = np.exp(es - m)
        wsum_s = ws.sum(0) + np.exp(-m)
        vs = vf[ukeys].T @ ws
        nsel = len(ukeys)
        r = max(1, n - nsel)
        kres = (ktot - kf[ukeys].sum(0)) / r
        s_tail = ((q24[kv*3:(kv+1)*3].astype(np.float32) @ kres) * SCALE +
                  bias[kv*3:(kv+1)*3, EXTENT-1]) * TAU
        tw = LAM * r * np.exp(s_tail - m)
        ta = LAM * (vtot - vf[ukeys].sum(0))
        vs = vs + ta[:, None] * np.exp(s_tail - m)
        wsum_s = wsum_s + tw
        sout = vs / wsum_s
        res.append((a, float(((sout-dense)**2).sum()), float((dense*dense).sum()),
                    len(u)/pool, float((ws.sum(0)/wsum).mean())))
    return res


def run_eval(queries, alphas, Sd, Sa, kvpath=KV_L5, n=N_KEYS):
    t0 = time.time()
    kvsrc = KV(kvpath)
    bias = bias_table()
    fits = {}
    for a in alphas:
        fits[a] = [fit_head(sample_rows(kvsrc, kv, n), a*Sd[kv] + (1-a)*Sa[kv])
                   for kv in range(NKV)]
    print(f"fits built in {time.time()-t0:.1f}s", flush=True)
    acc = {(q[0], a): [0.0, 0.0] for q in queries for a in alphas}
    uf = {(q[0], a): 0.0 for q in queries for a in alphas}
    cap = {(q[0], a): 0.0 for q in queries for a in alphas}
    for kv in range(NKV):
        th = time.time()
        kf = deq_rows(kvsrc.band("k", kv, 0, n))
        vf = deq_rows(kvsrc.band("v", kv, 0, n))
        codes = {a: encode(kf, fits[a][kv]["wkey"], fits[a][kv]["cent"],
                           fits[a][kv]["mu"]) for a in alphas}
        ktot, vtot = kf.sum(0), vf.sum(0)
        print(f"  kv{kv} decoded+encoded in {time.time()-th:.1f}s", flush=True)
        for name, dump, tok in queries:
            q24 = dump[0][tok, dump[1][0]].copy()
            for a, num, den, union, c in head_eval(kf, vf, codes, fits, q24, kv,
                                                   bias, n-1, ktot, vtot):
                acc[(name, a)][0] += num
                acc[(name, a)][1] += den
                uf[(name, a)] += union/NKV
                cap[(name, a)] += c/NKV
        del kf, vf, codes
    out = {}
    for (name, a), (num, den) in acc.items():
        out.setdefault(name, {})[f"{a:.3f}"] = {
            "err_pct": 100.0*np.sqrt(num/den),
            "union_pct": 100.0*uf[(name, a)],
            "mass_captured": cap[(name, a)]}
    print(f"eval {len(queries)} queries x {len(alphas)} alphas in {time.time()-t0:.1f}s", flush=True)
    return out


# ------------------------------------------------------------------ modes
def mode_curve(args):
    ans = load_qdump(QD_ANS, args.layer)
    doc = load_qdump(QD_DOC, args.layer)
    Sa, na = sigma(ans, args.layer, set(SIX))
    Sd, nd = sigma(doc, args.layer, {0})
    res = {"doc_rows": nd, "ans_rows": na,
           "hs": {str(k): hs_overlap(Sd[k], Sa[k]) for k in range(NKV)},
           "curve": []}
    for a in [float(x) for x in args.alphas.split(",")]:
        S = a*Sd + (1-a)*Sa
        row = {"alpha": a, "per_kv": []}
        for k in range(NKV):
            ev = np.linalg.eigvalsh(S[k])
            row["per_kv"].append({"trace": float(np.trace(S[k])),
                                  "lmax": float(ev[-1]), "lmin_eff": float(ev[0]),
                                  "cond": float(ev[-1]/ev[0]),
                                  "top10": float(np.sort(ev)[-10:].sum()/ev.sum())})
        res["curve"].append(row)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)
    print("HS overlap doc-vs-answer per kv:", [round(res["hs"][str(k)], 3) for k in range(NKV)])
    print(f"{'alpha':>6} {'trace':>9} {'lmax':>9} {'cond':>8} {'top10':>7}")
    for r in res["curve"]:
        p = r["per_kv"][0]
        print(f"{r['alpha']:6.2f} {p['trace']:9.2f} {p['lmax']:9.2f} {p['cond']:8.0f} {100*p['top10']:6.1f}%")


def pick_queries(spec, ans, doc):
    if spec == "four":
        return [("doc-t0", doc, 0), ("ans-t1500", ans, 1500),
                ("ans-t3000", ans, 3000), ("ans-t4000", ans, 4000)]
    if spec == "extra":
        return [("ans-t1000", ans, 1000), ("ans-t2000", ans, 2000),
                ("ans-t5000", ans, 5000)]
    if spec == "six":
        return [("ans-t%d" % t, ans, t) for t in sorted(SIX)]
    if spec == "positions":
        return [("ans-t%d" % t, ans, t) for t in POS]
    if spec == "docsplit":
        return [("doc-t%d" % t, doc, t) for t in range(64, 128, 4)]
    raise SystemExit(spec)


def mode_eval(args):
    alphas = [float(x) for x in args.alphas.split(",")]
    skip_a = set(SIX)
    if args.holdout == "wide":
        skip_a |= set(POS)
    ans = load_qdump(QD_ANS, args.layer)
    doc = load_qdump(QD_DOC, args.layer)
    Sa, na = sigma(ans, args.layer, skip_a)
    skip_d = {0} if args.docfit == "hold0" else set(range(64, 128))
    Sd, nd = sigma(doc, args.layer, skip_d)
    print(f"fit rows/kv: answer {na} (skip {len(skip_a)} tokens), doc {nd}", flush=True)
    queries = []
    for spec in args.queries.split(","):
        queries += pick_queries(spec, ans, doc)
    res = run_eval(queries, alphas, Sd, Sa, n=args.nkeys)
    out = {"layer": args.layer, "holdout": args.holdout,
           "answer_skip": sorted(skip_a), "doc_skip": sorted(skip_d),
           "fit_rows": {"answer": na, "doc": nd},
           "queries": res, "alphas": alphas}
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)
    print(f"{'query':>12} " + " ".join(f"{a:7.2f}" for a in alphas))
    for q in queries:
        print(f"{q[0]:>12} " + " ".join(
            f"{res[q[0]][f'{a:.3f}']['err_pct']:7.2f}" for a in alphas))
    print(f"wrote {args.out}")


def mode_stability(args):
    """Split-half stability of the two metrics: doc 64/64, answer even/odd."""
    doc = load_qdump(QD_DOC, args.layer)
    ans = load_qdump(QD_ANS, args.layer)
    nt = ans[0].shape[0]
    Sd1, _ = sigma(doc, args.layer, set(range(64, 128)))
    Sd2, _ = sigma(doc, args.layer, set(range(0, 64)))
    Sa1, _ = sigma(ans, args.layer, set(t for t in range(nt) if t % 2 == 1))
    Sa2, _ = sigma(ans, args.layer, set(t for t in range(nt) if t % 2 == 0))
    out = {"doc_half_hs": [hs_overlap(Sd1[k], Sd2[k]) for k in range(NKV)],
           "ans_even_odd_hs": [hs_overlap(Sa1[k], Sa2[k]) for k in range(NKV)],
           "cross_hs": [hs_overlap(Sd1[k] + Sd2[k], Sa1[k] + Sa2[k]) for k in range(NKV)]}
    for k in ("doc_half_hs", "ans_even_odd_hs", "cross_hs"):
        v = out[k]
        print(f"{k:16s} min {min(v):.4f} mean {np.mean(v):.4f} max {max(v):.4f}")
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(out, open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")


def mode_summary(args):
    """Print means, worst and per-query oracle from the three eval JSONs."""
    files = [("six+doc", "cpu-six.json"), ("positions", "cpu-pos.json"),
             ("doc16", "cpu-doc.json")]
    for label, fn in files:
        p = os.path.join(args.outdir, fn)
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        alphas = list(d["queries"][next(iter(d["queries"]))].keys())
        print(f"\n== {label}: {p} ({len(d['queries'])} queries, {len(alphas)} arms)")
        for a in alphas:
            vals = [v[a]["err_pct"] for v in d["queries"].values()]
            print(f"  a={a:>5}: mean {np.mean(vals):6.2f}  worst {max(vals):6.2f}")
        orc = [min(v.values(), key=lambda x: x["err_pct"])["err_pct"]
               for v in d["queries"].values()]
        print(f"  oracle : mean {np.mean(orc):6.2f}  worst {max(orc):6.2f}")
        for q, v in d["queries"].items():
            b = min(v, key=lambda a: v[a]["err_pct"])
            print(f"    {q:>12} best a={b:>5}  {v[b]['err_pct']:6.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["curve", "eval", "positions", "stability", "summary"])
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--alphas", default="0,0.1,0.2,0.5,1.0")
    ap.add_argument("--queries", default="four")
    ap.add_argument("--holdout", choices=["six", "wide"], default="six")
    ap.add_argument("--docfit", choices=["hold0", "split"], default="hold0")
    ap.add_argument("--nkeys", type=int, default=N_KEYS)
    ap.add_argument("--out", default="")
    ap.add_argument("--outdir", default=os.path.join(ROOT, r"results\raw\sel-fit\mix2"))
    args = ap.parse_args()
    if args.mode == "curve":
        mode_curve(args)
    elif args.mode == "stability":
        mode_stability(args)
    elif args.mode == "eval":
        mode_eval(args)
    elif args.mode == "positions":
        args.queries = "positions"
        args.holdout = "wide"
        mode_eval(args)
    else:
        mode_summary(args)


if __name__ == "__main__":
    main()
