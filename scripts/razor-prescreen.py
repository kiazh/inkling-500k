#!/usr/bin/env python3
"""RazorAttention CPU pre-screen on the real 128K dump.

Step 1: per-query-head remote attention mass outside a 1,028-key recent window
        (and outside the 4-key sink), sorted. This is the bimodality test.
Step 2 (only if the split is real): budget-matched arms.

Arm A  Razor split: top-R heads full KV, local heads recent 1,028 + one
       compensation token, total budget 12.5% of dense bytes. The boundary head
       gets a partial PQ cache so the total is exactly 12.5%.
Arm B  uniform PQ selector, 12.5% keys on every head.
Arm C  uniform exact top-k oracle, 12.5% keys on every head (the strongest
       uniform control; as written "full KV for all heads at 12.5% keys with
       PQ" is identical to Arm B, so the exact-key version is used instead).

Tail: the same one-global-tail term (lambda=1.4) for every arm.
Dense: exact softmax over q4_0 K/V with the dump bias table.

CPU only. Usage:
  python scripts/razor-prescreen.py --mass-only
  python scripts/razor-prescreen.py --heads 8 --eval-every 2
"""
import argparse
import importlib.util
import json
import os
import struct
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("cp", os.path.join(ROOT, "scripts", "cisa-prescreen.py"))
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)

NKV, NH, HD = cp.NKV, cp.NH, cp.HD
RECENT = cp.RECENT
SINK = 4
LAM = cp.LAM
SCALE = cp.SCALE
EPS = cp.EPS


def load(dump):
    d = cp.load_dump(dump)
    kvsrc = cp.KV(dump, d["n_keys"])
    return d, kvsrc


def mass_table(d, kvsrc, heads=NKV):
    """Return (nq,24) remote, sink, recent fractions."""
    nq = d["nq"]
    remote = np.full((nq, NH), np.nan, np.float32)
    sink = np.full((nq, NH), np.nan, np.float32)
    recent = np.full((nq, NH), np.nan, np.float32)
    q, bias, idx, valid = d["q"], d["bias"], d["idx"], d["valid"]
    for kv in range(heads):
        K = kvsrc.head("k", kv)
        V = kvsrc.head("v", kv)
        hh = np.arange(kv * 3, kv * 3 + 3)
        for t in range(nq):
            n = int(valid[t])
            q3 = q[t, kv * 3:(kv + 1) * 3].astype(np.float32)
            s = cp.exact_scores(K, q3, bias[t], idx[t, :n], hh)
            m = s.max(0)
            w = np.exp(s - m)
            tot = w.sum(0).astype(np.float64)
            r0 = max(0, n - RECENT)
            for j in range(3):
                h = kv * 3 + j
                remote[t, h] = w[:r0, j].sum() / max(tot[j], EPS)
                sink[t, h] = w[:min(SINK, n), j].sum() / max(tot[j], EPS)
                recent[t, h] = w[r0:n, j].sum() / max(tot[j], EPS)
    return remote, sink, recent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=os.path.join(ROOT, "results", "raw", "sparse-128k-final", "dump"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "raw", "razor-prescreen"))
    ap.add_argument("--mass-only", action="store_true")
    ap.add_argument("--heads", type=int, default=NKV)
    ap.add_argument("--eval-every", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    d, kvsrc = load(args.dump)
    print(f"dump {args.dump}: nq={d['nq']} n_keys={d['n_keys']} "
          f"valid={d['valid'].min()}..{d['valid'].max()}", flush=True)
    remote, sink, recent = mass_table(d, kvsrc, args.heads)
    # use only fully measured heads; if debug heads<8, keep the rest NaN
    rmean = np.nanmean(remote, axis=0)
    rp10 = np.nanpercentile(remote, 10, axis=0)
    rp90 = np.nanpercentile(remote, 90, axis=0)
    order = np.argsort(-rmean)
    rows = []
    for h in order:
        rows.append(dict(head=int(h), kv=int(h // 3), j=int(h % 3),
                         remote_mean=float(rmean[h]), remote_p10=float(rp10[h]),
                         remote_p90=float(rp90[h]),
                         sink_mean=float(np.nanmean(sink[:, h])),
                         recent_mean=float(np.nanmean(recent[:, h]))))
    print("\nper-head remote mass outside recent 1,028 (sorted):")
    print("head kv j  remote  p10    p90    sink   recent")
    for r in rows:
        print(f"{r['head']:4d} {r['kv']:2d} {r['j']:2d}  {r['remote_mean']:6.3f} "
              f"{r['remote_p10']:6.3f} {r['remote_p90']:6.3f} "
              f"{r['sink_mean']:6.3f} {r['recent_mean']:6.3f}")
    print("\nsorted remote means: " + " ".join(f"{x:.3f}" for x in np.sort(rmean)[::-1]))
    print("count remote<0.05:", int((rmean < 0.05).sum()),
          " <0.10:", int((rmean < 0.10).sum()),
          " <0.20:", int((rmean < 0.20).sum()),
          " >=0.50:", int((rmean >= 0.50).sum()))
    json.dump(dict(dump=args.dump, nq=d["nq"], recent=RECENT, sink=SINK,
                   heads=rows), open(os.path.join(args.out, "razor-mass.json"), "w"), indent=1)
    if args.mass_only:
        return


if __name__ == "__main__":
    main()
