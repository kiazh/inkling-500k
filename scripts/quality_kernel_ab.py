#!/usr/bin/env python3
"""q16d2 (v2 prefill) vs q16d3 (old kernel) at 16K, slot by slot, CPU only.

Both checkpoints are the same engine binary, same prompt (149,995-id prefix,
chunk 0), same seed; the only difference is INKLING_ATTN_V2. This isolates the
v2 kernel's effect on the stored state.

For each slot it reports:
  * K/V byte identity and dequantised cos/rel on sampled keys;
  * the four f32 history buffers (hist_k, hist_v, hist_post, hist_ffn), which
    carry the last 3 tokens of the loop state across the chunk boundary -
    the closest thing the checkpoint has to "the hidden state the decode sees";
  * the same for q16d1 (old prefill, 2026-11-29) vs q16d3, the
    same-kernel/across-build control.

Slots 11/17 have no histories (shared KV, saved as K+V only). Slots 24..47 are
the pass-1/2 SWA rings (1,088 keys) + histories.

    .\\.venv-scraper\\Scripts\\python.exe scripts/quality_kernel_ab.py
"""
import json
import os
import struct
import sys

import numpy as np

DIR = "results/raw/prefill-chain"
OUT = "results/raw/quality-500k"
NKV = 8
HD = 128
HIST_K = 3 * NKV * HD * 4          # 12,288
HIST_P = 3 * 2304 * 4              # 27,648
HIST_ALL = 2 * HIST_K + 2 * HIST_P  # 79,872


def read_slot(path):
    with open(path, "rb") as f:
        h = f.read(32)
    assert h[0:8] == b"INKP48\x00\x00", path
    total = int.from_bytes(h[8:16], "little")
    wht = int.from_bytes(h[24:28], "little")
    for hist in (HIST_ALL, 0):
        if (total - hist) % (2 * NKV * 80) == 0:
            n = (total - hist) // (2 * NKV * 80)
            if 32 + 2 * NKV * n * 80 + hist == os.path.getsize(path):
                return wht, n, hist
    raise AssertionError(path)


class Slot:
    def __init__(self, tag, s):
        self.tag, self.s = tag, s
        self.path = f"{DIR}/kv48-{tag}-s{s:02d}.bin"
        self.wht, self.n, self.hist = read_slot(self.path)
        self.b = open(self.path, "rb")

    def plane(self, which):
        off = 32 + (0 if which == "k" else NKV * self.n * 80)
        return np.memmap(self.path, dtype=np.uint8, mode="r", offset=off,
                         shape=(NKV, self.n, 4, 20))

    def hist_vec(self, name):
        if not self.hist:
            return None
        base = 32 + 2 * NKV * self.n * 80
        off = {"hk": 0, "hv": HIST_K, "hp": HIST_K + HIST_K,
               "hf": HIST_K * 2 + HIST_P}[name]
        ln = HIST_K if name in ("hk", "hv") else HIST_P
        self.b.seek(base + off)
        return np.frombuffer(self.b.read(ln), dtype=np.float32)


def deq(rows):
    d = rows[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
    qs = rows[..., 2:18]
    out = np.empty(rows.shape[:-2] + (4, 32), dtype=np.float32)
    out[..., 0:16] = (qs & 0x0F).astype(np.float32)
    out[..., 16:32] = (qs >> 4).astype(np.float32)
    return ((out - 8.0) * d[..., None]).reshape(rows.shape[:-2] + (HD,))


def cmp_plane(a, b, stride):
    idx = np.arange(0, min(a.n, b.n), stride)
    x = deq(np.array(a.plane("k")[:, idx]))
    y = deq(np.array(b.plane("k")[:, idx]))
    nx = np.linalg.norm(x, axis=-1)
    ny = np.linalg.norm(y, axis=-1)
    keep = (nx > 1e-6) & (ny > 1e-6)
    cos = (x * y).sum(-1) / np.maximum(nx * ny, 1e-12)
    rel = np.linalg.norm(x - y, axis=-1) / np.maximum(ny, 1e-12)
    vx = deq(np.array(a.plane("v")[:, idx]))
    vy = deq(np.array(b.plane("v")[:, idx]))
    vnx = np.linalg.norm(vx, axis=-1)
    vny = np.linalg.norm(vy, axis=-1)
    vcos = (vx * vy).sum(-1) / np.maximum(vnx * vny, 1e-12)
    vrel = np.linalg.norm(vx - vy, axis=-1) / np.maximum(vny, 1e-12)
    # raw byte identity on the same sample
    ra = np.array(a.plane("k")[:, idx])
    rb = np.array(b.plane("k")[:, idx])
    byte = float((ra == rb).all(axis=(-1, -2)).mean())
    return {
        "keys": int(idx.size), "rows": int(keep.sum()),
        "k_byte_ident": byte,
        "k_cos_mean": float(cos[keep].mean()), "k_cos_min": float(cos[keep].min()),
        "k_rel_mean_pct": float(100 * rel[keep].mean()),
        "k_rel_p99_pct": float(100 * np.percentile(rel[keep], 99)),
        "v_cos_mean": float(vcos[keep].mean()),
        "v_rel_mean_pct": float(100 * vrel[keep].mean()),
    }


def cmp_hist(a, b, name):
    x, y = a.hist_vec(name), b.hist_vec(name)
    if x is None or y is None:
        return None
    nx = float(np.linalg.norm(x))
    ny = float(np.linalg.norm(y))
    rel = float(np.linalg.norm(x - y) / max(ny, 1e-12))
    cos = float((x * y).sum() / max(nx * ny, 1e-12))
    return {"rel_pct": 100 * rel, "cos": cos,
            "max_abs": float(np.abs(x - y).max()),
            "scale": ny}


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"pairs": {}}
    for a_tag, b_tag in (("q16d2", "q16d3"), ("q16d1", "q16d3")):
        pair = {}
        for s in list(range(24)) + list(range(24, 48)):
            try:
                a, b = Slot(a_tag, s), Slot(b_tag, s)
            except FileNotFoundError:
                continue
            r = {"tag_a": a_tag, "tag_b": b_tag, "slot": s,
                 "n_a": a.n, "n_b": b.n, "wht": a.wht}
            stride = max(1, a.n // 1024)
            r.update(cmp_plane(a, b, stride))
            for h in ("hk", "hv", "hp", "hf"):
                c = cmp_hist(a, b, h)
                if c:
                    r[h] = c
            pair[f"s{s:02d}"] = r
        rep["pairs"][f"{a_tag}_vs_{b_tag}"] = pair
        print(f"{a_tag} vs {b_tag}: {len(pair)} slots")

    json.dump(rep, open(f"{OUT}/kernel_ab_16k.json", "w"), indent=2)

    for pair_name, pair in rep["pairs"].items():
        print(f"\n=== {pair_name} ===")
        print(f"{'slot':>5} {'n':>6} {'kbyte':>6} {'kcos':>7} {'krel%':>7} "
              f"{'vcos':>7} {'vrel%':>7} {'hp_rel%':>8} {'hf_rel%':>8} {'hf_cos':>8}")
        for k, r in pair.items():
            hp = r.get("hp", {}).get("rel_pct", float("nan"))
            hf = r.get("hf", {}).get("rel_pct", float("nan"))
            hfc = r.get("hf", {}).get("cos", float("nan"))
            print(f"{r['slot']:>5} {r['n_a']:>6} {r['k_byte_ident']:>6.3f} "
                  f"{r['k_cos_mean']:>7.5f} {r['k_rel_mean_pct']:>7.3f} "
                  f"{r['v_cos_mean']:>7.5f} {r['v_rel_mean_pct']:>7.3f} "
                  f"{hp:>8.3f} {hf:>8.3f} {hfc:>8.5f}")


if __name__ == "__main__":
    sys.exit(main())
