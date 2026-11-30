"""CPU-only design check for the regime-mixture Sigma_q.

The engine fits a metric per KV head and uses it for the PQ whitening.  The
whitening is only as good as its calibration regime: a metric fitted on
document-reading queries and a metric fitted on answer-generation queries are
near-orthogonal.  This script builds both metrics from the QDMP1 dumps with a
strict token holdout, then evaluates

    Sigma_mix(alpha) = alpha * Sigma_doc + (1-alpha) * Sigma_ans

on held-out queries with three independent checks that need no GPU:

  1. the trace-normalised Hilbert-Schmidt overlap of the two regime metrics
     (the measured 0.03-0.16 claim),
  2. the whitening mismatch tr(Sigma_fit^-1 E[q q^T]) / 128.  It is 1.0 when
     the fit is matched and grows when the query regime lives in directions
     the metric underestimates; it is the quantity that makes the PQ residual
     expensive, so it is a leading indicator for the audit's out-err,
  3. the clipped spectrum of the mixture (condition number, top-10 share).

This is a design check, not the gate.  The gate is the engine's measured
out-err on held-out queries, which is run separately.

Usage:
  python scripts/sel-mixture-fit.py \
    --doc  results/raw/sel-fit/qdump-128k-l5.bin \
    --ans  results/raw/sel-fit/qdump-500k-c30.bin \
    --layer 5 --skip-ans 1500,3000,4000 --skip-doc 0 \
    --out results/raw/sel-fit/mixture/cpu-mix.json
"""
import argparse
import json
import struct

import numpy as np

NKV = 8
HD = 128
CLIP = 1e-4


def load(path):
    b = open(path, "rb").read()
    assert b[:8] == b"QDMP1\0\0\0", f"{path}: not a QDMP1 dump"
    n_slots, nh, hd, n_tok = struct.unpack_from("<4I", b, 8)
    layers = list(struct.unpack_from(f"<{n_slots}I", b, 24))
    off = 24 + 4 * n_slots
    arr = np.frombuffer(b, dtype="<f4", offset=off,
                        count=n_tok * n_slots * nh * hd).reshape(n_tok, n_slots, nh, hd)
    return {"path": path, "arr": arr, "layers": layers, "nh": nh, "hd": hd,
            "n_slots": n_slots, "n_tok": n_tok}


def sigma(dump, layer, skip):
    slots = [i for i, l in enumerate(dump["layers"]) if l == layer]
    if not slots:
        raise SystemExit(f"{dump['path']}: no layer {layer}")
    keep = np.array([t for t in range(dump["n_tok"]) if t not in skip], dtype=np.int64)
    x = dump["arr"][np.ix_(keep, slots)]           # (nt, ns, nh, hd)
    S = np.empty((NKV, HD, HD), dtype=np.float64)
    rows = 0
    for kv in range(NKV):
        q = x[:, :, kv * 3:(kv + 1) * 3, :].reshape(-1, HD).astype(np.float64)
        S[kv] = (q.T @ q) / len(q)
        rows += len(q)
    return S, rows


def held_out_queries(dump, layer, tokens):
    slots = [i for i, l in enumerate(dump["layers"]) if l == layer]
    out = {}
    for t in tokens:
        x = dump["arr"][t, slots]                  # (ns, nh, hd)
        q = x[:, :, :].reshape(-1, dump["hd"])     # (ns*24, hd)
        out[t] = np.stack([q[kv * 3:(kv + 1) * 3] for kv in range(NKV)])  # (8,3,128)
    return out


def clip_metric(S):
    w, V = np.linalg.eigh(S)
    lmax = max(float(w[-1]), 1e-30)
    w = np.maximum(w, CLIP * lmax)
    return (V * w) @ V.T, w


def hs_overlap(A, B):
    a = A / np.trace(A)
    b = B / np.trace(B)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def mismatch(Sfit, Q):
    """q^T Sigma_fit^-1 q for each row of Q, with the engine's 1e-4 clip."""
    Si, _ = clip_metric(Sfit)
    X = np.linalg.solve(Si, Q.T)
    return np.einsum("ij,ji->i", Q, X)


def stats(v):
    v = np.asarray(v, dtype=np.float64)
    return {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)),
            "max": float(v.max()), "n": int(v.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", required=True)
    ap.add_argument("--ans", required=True)
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--skip-ans", default="")
    ap.add_argument("--skip-doc", default="")
    ap.add_argument("--alphas", default="0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,"
                                      "0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,1.0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sa = {int(x) for x in args.skip_ans.split(",") if x.strip()}
    sd = {int(x) for x in args.skip_doc.split(",") if x.strip()}
    doc = load(args.doc)
    ans = load(args.ans)
    Sd, nd = sigma(doc, args.layer, sd)
    Sa, na = sigma(ans, args.layer, sa)

    # Held-out queries are exactly the skipped tokens.
    qd = held_out_queries(doc, args.layer, sorted(sd))
    qa = held_out_queries(ans, args.layer, sorted(sa))

    overlaps = [hs_overlap(Sd[kv], Sa[kv]) for kv in range(NKV)]
    result = {
        "doc": args.doc, "ans": args.ans, "layer": args.layer,
        "fit_doc_tokens": doc["n_tok"] - len(sd), "fit_ans_tokens": ans["n_tok"] - len(sa),
        "fit_doc_rows": nd, "fit_ans_rows": na,
        "holdout_doc": sorted(sd), "holdout_ans": sorted(sa),
        "hs_overlap": {"per_kv": overlaps,
                       "mean": float(np.mean(overlaps)),
                       "min": float(np.min(overlaps)),
                       "max": float(np.max(overlaps))},
        "doc_trace": [float(np.trace(Sd[kv])) for kv in range(NKV)],
        "ans_trace": [float(np.trace(Sa[kv])) for kv in range(NKV)],
        "curve": [],
    }

    for a in [float(x) for x in args.alphas.split(",") if x.strip()]:
        Sm = a * Sd + (1.0 - a) * Sa
        row = {"alpha": a, "regimes": {}}
        for name, qs in (("doc", qd), ("ans", qa)):
            per_head = []
            for kv in range(NKV):
                Q = np.concatenate([qs[t][kv] for t in sorted(qs)], axis=0)  # (3*nt,128)
                per_head.append(mismatch(Sm[kv], Q))
            allv = np.concatenate(per_head)
            row["regimes"][name] = {
                "proxy": stats(allv),
                "per_kv_mean": [float(x.mean()) for x in per_head],
            }
        spec = []
        for kv in range(NKV):
            _, w = clip_metric(Sm[kv])
            tr = float(np.sum(w))
            s = np.sort(w)[::-1]
            spec.append({"trace": tr, "cond": float(s[0] / max(s[-1], 1e-30)),
                         "top10": float(np.sum(s[:10]) / tr),
                         "top1": float(s[0] / tr)})
        row["spectrum"] = spec
        result["curve"].append(row)

    # A trace-weighted view of alpha: the raw mixture is dominated by whichever
    # regime has the larger trace.  This is informational only; the engine uses
    # the raw alpha.
    trd = float(np.mean([np.trace(Sd[kv]) for kv in range(NKV)]))
    tra = float(np.mean([np.trace(Sa[kv]) for kv in range(NKV)]))
    result["trace_weight"] = [{"alpha": r["alpha"],
                               "doc_share": r["alpha"] * trd / (r["alpha"] * trd + (1 - r["alpha"]) * tra + 1e-30)}
                              for r in result["curve"]]

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"{args.doc} L{args.layer}: {result['fit_doc_tokens']} doc tokens / {nd} rows")
    print(f"{args.ans} L{args.layer}: {result['fit_ans_tokens']} answer tokens / {na} rows")
    print(f"HS overlap doc-vs-answer: mean {result['hs_overlap']['mean']:.3f} "
          f"range {result['hs_overlap']['min']:.3f}-{result['hs_overlap']['max']:.3f}")
    print(f"{'alpha':>6} {'doc_share':>9} {'doc_proxy':>10} {'ans_proxy':>10} {'cond':>7} {'top10':>6}")
    for r, tw in zip(result["curve"], result["trace_weight"]):
        spec = r["spectrum"]
        print(f"{r['alpha']:6.2f} {tw['doc_share']:9.3f} "
              f"{r['regimes']['doc']['proxy']['mean']:10.2f} "
              f"{r['regimes']['ans']['proxy']['mean']:10.2f} "
              f"{np.mean([s['cond'] for s in spec]):7.0f} "
              f"{100 * np.mean([s['top10'] for s in spec]):5.1f}%")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
