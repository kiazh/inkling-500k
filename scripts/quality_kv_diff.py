#!/usr/bin/env python3
"""Compare the KV in the 500K prefill checkpoints, slot by slot, on CPU only.

This answers "is the fresh v2 prefill's KV different from the old prefill's in a
way that would hurt retrieval?" without trusting a tag name:

  A. inventory: n_keys from the payload, wht flag, and the valid-K row mask.
     A global-slot file is a full-size buffer; a chunk-0 save therefore writes
     n_keys=max_keys rows with only the first `chunk` valid and the rest zero.
     (save_parts in prefill-chain.rs writes the whole cache, not compact_kv.)
  B. provenance: is kv48-srv31 a prefix of kv48-c7 (same run) or a different
     prefill? Byte compare over the non-zero prefix.
  C. order/lag: dequantised K/V cosine at aligned key indices and at +-1,
     +-2 and +-16384 lags. A chunk-order or layer-mapping error shows as a
     spike off lag 0.
  D. scale: per-key norm ratio and best-fit scale.

Outputs results/raw/quality-500k/kv_diff.{json,txt}. Read-only on the slots.

    .\\.venv-scraper\\Scripts\\python.exe scripts/quality_kv_diff.py
"""
import json
import os
import struct
import sys

import numpy as np

DIR = "results/raw/prefill-chain"
OUT = "results/raw/quality-500k"
HD = 128
NKV = 8
HIST = 3 * 1024 * 4 * 2 + 3 * 2304 * 4 * 2  # 79,872 bytes, non-shared slots


def read_slot(path, hist=None):
    with open(path, "rb") as f:
        hdr = f.read(32)
    assert hdr[0:8] == b"INKP48\x00\x00", (path, hdr[0:8])
    wht = struct.unpack_from("<I", hdr, 24)[0]
    total = struct.unpack_from("<Q", hdr, 8)[0]
    fsz = os.path.getsize(path)
    assert fsz == 32 + total, (path, fsz, total)
    cands = (HIST, 0) if hist is None else (hist,)
    for h in cands:
        if (total - h) % (2 * NKV * 80) == 0:
            n_keys = (total - h) // (2 * NKV * 80)
            if 32 + 2 * NKV * n_keys * 80 + h == fsz:
                return wht, n_keys, fsz, h
    raise AssertionError((path, total, "no stride fits"))


class Plane:
    """memmap view [kv][n_keys][4][20] of one K or V plane."""

    def __init__(self, path, n_keys, which):
        self.path = path
        self.n_keys = n_keys
        off = 32 + (0 if which == "k" else NKV * n_keys * 80)
        self.a = np.memmap(path, dtype=np.uint8, mode="r",
                           offset=off, shape=(NKV, n_keys, 4, 20))

    def rows(self, idx, head=None):
        idx = np.asarray(idx, dtype=np.int64)
        if head is None:
            return np.array(self.a[:, idx, :, :])  # copy of selected rows
        return np.array(self.a[head][idx, :, :])


def deq_q4(rows):
    """[..., 4, 20] uint8 -> [..., 128] f32 (ggml q4_0: d f16, 16 qs, 2 pad)."""
    d = rows[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
    qs = rows[..., 2:18]
    out = np.empty(rows.shape[:-2] + (4, 32), dtype=np.float32)
    out[..., 0:16] = (qs & 0x0F).astype(np.float32)
    out[..., 16:32] = (qs >> 4).astype(np.float32)
    out = (out - 8.0) * d[..., None]
    return out.reshape(rows.shape[:-2] + (HD,))


def raw_nonzero(rows):
    """A q4 row is all-zero iff its scale halfword is zero (q4_0 with d=0)."""
    return rows[..., 0:2].copy().view(np.uint16)[..., 0] != 0


def zero_scan(plane, head=0, stride=1024):
    """Coarse zero-row scan on one head, then bisect the first/last valid row."""
    n = plane.n_keys
    idx = np.arange(0, n, stride)
    valid = raw_nonzero(plane.rows(idx, head)).all(axis=-1)  # [n_sample]
    frac = float(valid.mean())
    if valid.all() or not valid.any():
        return dict(valid_frac_sampled=frac,
                    first_zero=0 if not valid.all() else n,
                    last_zero=n if valid.all() else 0,
                    zero_frac=1.0 - frac)

    def ok(i):
        return bool(raw_nonzero(plane.rows(np.array([i]), head)).all())

    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            lo = mid + 1
        else:
            hi = mid
    first_zero = lo
    lo, hi = first_zero, n - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            hi = mid - 1
        else:
            lo = mid
    last_zero = lo
    return dict(valid_frac_sampled=frac, first_zero=int(first_zero),
                last_zero=int(last_zero),
                zero_frac=(last_zero - first_zero + 1) / n)


def cos_rel(a, b):
    """a,b [kv,n,128] -> per-row cosine and relative L2, zero rows masked."""
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    keep = (na > 1e-6) & (nb > 1e-6)
    dot = (a * b).sum(-1)
    cos = dot / np.maximum(na * nb, 1e-12)
    rel = np.linalg.norm(a - b, axis=-1) / np.maximum(nb, 1e-12)
    return cos[keep], rel[keep], keep


def byte_identical(pa, pb, lo, hi, head=0):
    a = pa.rows(np.arange(lo, hi), head)
    b = pb.rows(np.arange(lo, hi), head)
    return float((a == b).all(axis=(-1, -2)).mean())


def load(tag, layer):
    p = f"{DIR}/kv48-{tag}-s{layer:02}.bin"
    wht, n, fsz, hist = read_slot(p)
    return dict(tag=tag, layer=layer, path=p, wht=wht, n_keys=n, fsz=fsz,
                hist=hist, k=Plane(p, n, "k"), v=Plane(p, n, "v"))


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"tags": {}, "checks": {}}

    # ---------------- A. inventory, every global slot + the SWA ring + two 16K arms
    inv = [("srv30", s) for s in (0, 5, 11, 17, 23)] + \
          [("srv31", s) for s in (0, 5, 11, 17, 23)] + \
          [("c7", 5), ("c15", 5), ("c23", 5), ("c30", 5)] + \
          [("c30", s) for s in (0, 11, 17, 23)] + \
          [("q16d1", 5), ("c0oldb", 5), ("c0v2b", 5)]
    for tag, layer in inv:
        key = f"{tag}-s{layer:02}"
        try:
            s = load(tag, layer)
        except Exception as e:  # noqa: BLE001 - report, do not crash the sweep
            rep["tags"][key] = {"error": str(e)}
            continue
        z = zero_scan(s["k"])
        rep["tags"][key] = {"layer": layer, "n_keys": s["n_keys"], "wht": s["wht"],
                            "bytes": s["fsz"], **z}
        print(f"{key:<10} n_keys={s['n_keys']:>7} wht={s['wht']} "
              f"valid_prefix={z['first_zero']:>7} zero_frac={z['zero_frac']:.4f}")

    # ---------------- B. provenance: is srv31 a chunk-0 image of the same run?
    srv31 = load("srv31", 5)
    c7 = load("c7", 5)
    c30 = load("c30", 5)
    srv30 = load("srv30", 5)
    n31 = int(rep["tags"]["srv31-s05"]["first_zero"])
    n7 = int(rep["tags"]["c7-s05"]["first_zero"])
    rep["checks"]["srv31_vs_c7_prefix"] = {
        "keys": n31, "byte_ident_frac": byte_identical(srv31["k"], c7["k"], 0, n31)}
    rep["checks"]["c7_vs_c30_prefix"] = {
        "keys": n7, "byte_ident_frac": byte_identical(c7["k"], c30["k"], 0, n7),
        "k_bytes_ident_frac": byte_identical(c7["k"], c30["k"], 0, n7)}
    print("provenance:", json.dumps(rep["checks"], default=str))

    # ---------------- C/D. complete-vs-complete: srv30 (old) vs c30 (fresh, v2)
    stride = 251
    idx = np.arange(0, min(srv30["n_keys"], c30["n_keys"]), stride)
    a_k = deq_q4(srv30["k"].rows(idx))   # [kv, n, 128]
    b_k = deq_q4(c30["k"].rows(idx))
    a_v = deq_q4(srv30["v"].rows(idx))
    b_v = deq_q4(c30["v"].rows(idx))
    ck, rk, _ = cos_rel(a_k, b_k)
    cv, rv, _ = cos_rel(a_v, b_v)
    na = np.linalg.norm(a_k, axis=-1)
    nb = np.linalg.norm(b_k, axis=-1)
    nva = np.linalg.norm(a_v, axis=-1)
    nvb = np.linalg.norm(b_v, axis=-1)
    scale = (a_k * b_k).sum(-1) / np.maximum((b_k * b_k).sum(-1), 1e-12)

    # lag test on one head, keys far enough from either end
    lag_max = 16384
    base = idx[(idx > lag_max) & (idx < min(srv30["n_keys"], c30["n_keys"]) - lag_max)]
    lags = {}
    for lag in (0, 1, 2, -1, -2, 16384, -16384):
        ka = deq_q4(srv30["k"].rows(base, 0))
        kb = deq_q4(c30["k"].rows(base + lag, 0))
        cc, _, _ = cos_rel(ka, kb)
        lags[str(lag)] = float(cc.mean())

    rep["checks"]["srv30_vs_c30"] = {
        "keys": int(idx.size), "stride": stride,
        "k_bytes_ident_frac": byte_identical(srv30["k"], c30["k"], 0,
                                             int(min(srv30["n_keys"], c30["n_keys"]))),
        "k_cos": {"mean": float(ck.mean()), "p01": float(np.percentile(ck, 1)),
                  "p50": float(np.median(ck)), "min": float(ck.min())},
        "k_rel": {"mean_pct": float(100 * rk.mean()),
                  "p50_pct": float(100 * np.median(rk)),
                  "p99_pct": float(100 * np.percentile(rk, 99))},
        "v_cos": {"mean": float(cv.mean()), "p01": float(np.percentile(cv, 1)),
                  "p50": float(np.median(cv))},
        "v_rel": {"mean_pct": float(100 * rv.mean()),
                  "p99_pct": float(100 * np.percentile(rv, 99))},
        "k_norm_ratio_srv30_over_c30": {
            "median": float(np.median(na / np.maximum(nb, 1e-12))),
            "p01": float(np.percentile(na / np.maximum(nb, 1e-12), 1)),
            "p99": float(np.percentile(na / np.maximum(nb, 1e-12), 99))},
        "v_norm_ratio": {"median": float(np.median(nva / np.maximum(nvb, 1e-12)))},
        "k_best_fit_scale_median": float(np.median(scale)),
        "lag_cos_head0": lags,
    }
    # the same comparison on the other global slots and the SWA ring
    slot_checks = {}
    for s in (0, 11, 17, 23):
        try:
            a = load("srv30", s)
            b = load("c30", s)
            n = min(a["n_keys"], b["n_keys"])
            ii = np.arange(0, n, max(1, n // 2048))
            c, r, _ = cos_rel(deq_q4(a["k"].rows(ii)), deq_q4(b["k"].rows(ii)))
            slot_checks[f"s{s:02}"] = {
                "n_a": a["n_keys"], "n_b": b["n_keys"],
                "k_cos_mean": float(c.mean()), "k_cos_min": float(c.min()),
                "k_rel_mean_pct": float(100 * r.mean()),
                "k_bytes_ident_frac": byte_identical(a["k"], b["k"], 0, n)}
        except Exception as e:  # noqa: BLE001
            slot_checks[f"s{s:02}"] = {"error": str(e)}
    rep["checks"]["srv30_vs_c30_slots"] = slot_checks

    # ---------------- 16K control: old kernel vs v2 kernel, same prompt
    try:
        o = load("c0oldb", 5)
        v2 = load("c0v2b", 5)
        n = min(o["n_keys"], v2["n_keys"])
        idx16 = np.arange(0, n, 7)
        c1, r1, keep = cos_rel(deq_q4(o["k"].rows(idx16)), deq_q4(v2["k"].rows(idx16)))
        c2, r2, _ = cos_rel(deq_q4(o["v"].rows(idx16)), deq_q4(v2["v"].rows(idx16)))
        rep["checks"]["c0old_vs_c0v2_16k"] = {
            "keys": int(idx16.size), "nonzero_rows": int(keep.sum()),
            "k_cos_mean": float(c1.mean()), "k_cos_min": float(c1.min()),
            "k_rel_mean_pct": float(100 * r1.mean()),
            "v_cos_mean": float(c2.mean()), "v_rel_mean_pct": float(100 * r2.mean()),
            "byte_ident_k": byte_identical(o["k"], v2["k"], 0, n)}
    except Exception as e:  # noqa: BLE001
        rep["checks"]["c0old_vs_c0v2_16k"] = {"error": str(e)}

    with open(f"{OUT}/kv_diff.json", "w") as f:
        json.dump(rep, f, indent=2)

    lines = ["KV inventory (n_keys from the payload; zeros from the K plane)", ""]
    for tag, r in rep["tags"].items():
        if "error" in r:
            lines.append(f"{tag:<10} ERROR {r['error']}")
            continue
        lines.append(f"{tag:<10} n_keys {r['n_keys']:>7} wht {r['wht']} "
                     f"valid_prefix {r['first_zero']:>7} first_zero {r['first_zero']:>7} "
                     f"last_zero {r['last_zero']:>7} zero_frac {r['zero_frac']:.4f}")
    lines += ["", "checks"]
    for k, v in rep["checks"].items():
        lines.append(f"{k}: {json.dumps(v, default=str)}")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/kv_diff.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
