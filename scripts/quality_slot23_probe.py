#!/usr/bin/env python3
"""Probe one slot of a 500K checkpoint when it disagrees with the reference.

Motivation: srv30-s23 vs c30-s23 reads K cos 0.96 / rel 28% while s05, s00 and
the 16K arms are byte-identical. This script tests the three explanations that
have different consequences:

  shift     - srv30 key i is token i+d (lag sweep on dequantised K)
  reorder   - a block of keys is permuted (per-key cos vs key index)
  content   - the two runs really computed different hidden states at this
              layer (cos low everywhere, no lag peak, norm profiles differ)

It also checks the fresh run's own append: c7-s23[0:131072] must equal
c30-s23[0:131072] and c15/c23 likewise (the same-run prefix test that passed
for s05).

    .\\.venv-scraper\\Scripts\\python.exe scripts/quality_slot23_probe.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality_kv_diff import (DIR, OUT, cos_rel, deq_q4, load,  # noqa: E402
                             read_slot, zero_scan)


def norm_seq(tag, slot, stride=64):
    s = load(tag, slot)
    idx = np.arange(0, s["n_keys"], stride)
    k = deq_q4(s["k"].rows(idx))
    return np.linalg.norm(k, axis=-1).mean(axis=0), idx * stride  # [n] mean over 8 heads


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {}
    a = load("srv30", 23)
    b = load("c30", 23)
    a5 = load("srv30", 5)
    b5 = load("c30", 5)
    n = min(a["n_keys"], b["n_keys"])

    # ---- norm-sequence alignment (a per-token scalar profile should align at 0)
    idx = np.arange(0, n, 8)
    na, _ = norm_seq("srv30", 23)
    nb, _ = norm_seq("c30", 23)
    m = min(na.size, nb.size)
    prof = {"srv30_s23_vs_c30_s23_lag0": corr(na[:m], nb[:m])}
    for lag in (1, 2, 8, 64, 512, 1024, -1, -512):
        if lag > 0:
            prof[f"lag+{lag}"] = corr(na[lag:m], nb[:m - lag])
        else:
            prof[f"lag{lag}"] = corr(na[:m + lag], nb[-lag:m])
    rep["norm_profile_corr"] = prof

    # ---- per-key cos vs key index, 200k..205k (a permutation shows as a dip)
    ki = np.arange(199_000, 206_000)
    c, r, _ = cos_rel(deq_q4(a["k"].rows(ki)), deq_q4(b["k"].rows(ki)))
    c = c.reshape(8, -1)
    rep["per_key_cos_window"] = {
        "keys": [int(ki[0]), int(ki[-1])],
        "mean_by_head": [float(x.mean()) for x in c],
        "frac_below_0.9": float((c < 0.9).mean()),
        "frac_below_0.5": float((c < 0.5).mean()),
    }
    # ---- lag sweep on raw dequantised K, one head, disjoint windows
    base = np.arange(10_000, 100_000, 7)
    sweep = {}
    for lag in (0, 1, 2, 4, 8, 64, 256, 512, 1024, 2048, -512, -1024, 16384):
        cc, rr, _ = cos_rel(deq_q4(a["k"].rows(base, 0)),
                            deq_q4(b["k"].rows(base + lag, 0)))
        sweep[str(lag)] = {"cos": float(cc.mean()), "rel_pct": float(100 * rr.mean())}
    rep["lag_sweep_head0"] = sweep

    # ---- same-run prefix: fresh checkpoint slots must be append-only
    for tag in ("c7", "c15", "c23"):
        s = load(tag, 23)
        npref = int(zero_scan(s["k"])["first_zero"])
        pref = {"valid_prefix": npref}
        try:
            pref["k_bytes_ident_frac"] = float(
                (s["k"].rows(np.arange(0, npref, 97)) ==
                 b["k"].rows(np.arange(0, npref, 97))).all(axis=(-1, -2)).mean())
        except Exception as e:  # noqa: BLE001
            pref["error"] = str(e)
        rep[f"c30_vs_{tag}_s23_prefix"] = pref

    # ---- norm level and clipped fraction (is one arm unclipped / rescaled?)
    for tag, s in (("srv30", a), ("c30", b)):
        idx2 = np.arange(0, n, 251)
        k = deq_q4(s["k"].rows(idx2))
        nk = np.linalg.norm(k, axis=-1)
        rep[f"{tag}_s23_norm"] = {
            "median": float(np.median(nk)), "p99": float(np.percentile(nk, 99)),
            "max": float(nk.max()), "at_cap_0.99": float((nk >= 0.99 * 22.6274).mean())}

    with open(f"{OUT}/slot23_probe.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    sys.exit(main())
