#!/usr/bin/env python3
"""SealKV sink/recent-window probe.

1. 16K layer-5 f16 dump (real bias, real f16 K/V): attention mass on the first
   P keys and the last W keys, and the share of the q4 output error that the
   first P keys contribute (replace only those P keys with q4).
2. 500K layer-23 q4 dump: mass on the first P keys over the far 498,971 keys
   (bias exactly 0 there), top-1 position, and the same at layer 5.

CPU only, read-only.  Outputs results/raw/quality-500k/sink_mass.{json,txt}.
"""
import json
import os
import struct
import sys

import numpy as np

OUT = "results/raw/quality-500k"
DUMP16 = "results/raw/kv16-16k/dump"
QDUMP = "results/raw/sel-fit/qdump-500k-k.bin"
KDIR = "results/raw/prefill-chain"
HD = 128
NKV = 8
PS = [16, 128]
WS = [1024]
NQ = 32
CHUNK = 1 << 16
TAU = 1.0 + 0.1 * np.log(500_000 / 8192.0)
SCALE = np.float32(1.0 / np.sqrt(HD)) * np.float32(TAU)


def q4_0(x):
    sh = x.shape
    xb = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 4, 32)
    mx = np.take_along_axis(xb, np.abs(xb).argmax(-1, keepdims=True), -1)
    d = (mx / -8.0).astype(np.float16).astype(np.float32)
    id_ = np.where(d != 0.0, 1.0 / d, 0.0)
    q = np.clip(np.trunc(xb * id_ + 8.5), 0, 15)
    return ((q - 8.0) * d).reshape(sh)


class Plane:
    def __init__(self, path, which="k"):
        b = open(path, "rb").read(32)
        total = struct.unpack_from("<Q", b, 8)[0]
        for hist in (79872, 0):
            if (total - hist) % (2 * NKV * 80) == 0:
                n = (total - hist) // (2 * NKV * 80)
                if 32 + 2 * NKV * n * 80 + hist == os.path.getsize(path):
                    break
        self.n = n
        off = 32 + (0 if which == "k" else NKV * n * 80)
        self.a = np.memmap(path, dtype=np.uint8, mode="r", offset=off,
                           shape=(NKV, n, 4, 20))

    def deq(self, head, lo, hi):
        rows = np.array(self.a[head, lo:hi])
        d = rows[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
        qs = rows[..., 2:18]
        out = np.empty((hi - lo, 4, 32), dtype=np.float32)
        out[..., 0:16] = (qs & 0x0F).astype(np.float32)
        out[..., 16:32] = (qs >> 4).astype(np.float32)
        return ((out - 8.0) * d[..., None]).reshape(hi - lo, HD)


def part16():
    k = np.fromfile(f"{DUMP16}/l5_k.bin", dtype=np.float16).reshape(-1, NKV, HD).astype(np.float32)
    v = np.fromfile(f"{DUMP16}/l5_v.bin", dtype=np.float16).reshape(-1, NKV, HD).astype(np.float32)
    q = np.fromfile(f"{DUMP16}/l5_q.bin", dtype=np.float32).reshape(96, 24, HD)
    bias = np.fromfile(f"{DUMP16}/l5_bias.bin", dtype=np.float32).reshape(96, 24, 1025)
    mask = np.fromfile(f"{DUMP16}/l5_mask.bin", dtype=np.float16).reshape(96, -1)
    qpos = np.array([int(np.nonzero(mask[t].astype(np.float32) == 0.0)[0].max())
                     for t in range(96)])
    n = int(qpos.max()) + 1
    qi = np.linspace(0, 95, NQ).astype(np.int64)
    res = {"n": n, "queries": NQ, "ps": PS, "ws": WS}

    def attn(kk, vv, t):
        p = qpos[t]
        dd = p - np.arange(p + 1)
        brow = np.minimum(dd, 1024)
        s = np.empty((24, p + 1), np.float32)
        for kv in range(NKV):
            s[kv * 3:kv * 3 + 3] = (q[t, kv * 3:kv * 3 + 3] @ kk[:p + 1, kv].T) * np.float32(1 / np.sqrt(HD))
            s[kv * 3:kv * 3 + 3] += bias[t, kv * 3:kv * 3 + 3][:, brow]
        mx = s.max(1, keepdims=True)
        w = np.exp(s - mx)
        p_ = w / w.sum(1, keepdims=True)
        o = np.zeros((24, HD), np.float32)
        for kv in range(NKV):
            o[kv * 3:kv * 3 + 3] = p_[kv * 3:kv * 3 + 3] @ vv[:p + 1, kv]
        return s, p_, o

    kq, vq = q4_0(k), q4_0(v)
    ref_s, ref_p, ref_o = [], [], []
    for t in qi:
        s, p_, o = attn(k, v, t)
        ref_s.append(s); ref_p.append(p_); ref_o.append(o)
    ref_o = np.array(ref_o)
    # full q4 error
    q4_o = np.array([attn(kq, vq, t)[2] for t in qi])
    full_err = np.linalg.norm(q4_o - ref_o, axis=-1)

    rep = {}
    for P in PS:
        # first P keys q4 only
        kk = k.copy(); vv = v.copy()
        kk[:P] = kq[:P]; vv[:P] = vq[:P]
        o = np.array([attn(kk, vv, t)[2] for t in qi])
        err = np.linalg.norm(o - ref_o, axis=-1)
        mass = np.array([ref_p[r][:, :P].sum(1) for r in range(NQ)])       # [nq,24]
        rep[f"first{P}"] = {
            "mass_mean": float(mass.mean()), "mass_median": float(np.median(mass)),
            "mass_p90": float(np.percentile(mass, 90)), "mass_max": float(mass.max()),
            "err_share_mean": float((err / np.maximum(full_err, 1e-12)).mean()),
            "err_share_median": float(np.median(err / np.maximum(full_err, 1e-12))),
            "top1_in_first_frac": float((np.array([s.argmax(1) for s in ref_s]) < P).mean()),
        }
    for W in WS:
        mass = np.array([ref_p[r][:, n - W:].sum(1) for r in range(NQ)])
        # only valid keys: the last W of the valid range (keys n-W..n-1 all valid)
        rep[f"last{W}"] = {
            "mass_mean": float(mass.mean()), "mass_median": float(np.median(mass)),
            "mass_p90": float(np.percentile(mass, 90)),
        }
    rep["full_q4_out_rel_pct"] = float(100 * (full_err /
        np.maximum(np.linalg.norm(ref_o, axis=-1), 1e-12)).mean())
    # top-1 position histogram (first 16 / 128 / last 1024 / middle)
    tops = np.concatenate([s.argmax(1) for s in ref_s])
    rep["top1_pos"] = {
        "first16": float((tops < 16).mean()),
        "first128": float((tops < 128).mean()),
        "last1024": float((tops >= n - 1024).mean()),
        "middle": float(((tops >= 128) & (tops < n - 1024)).mean()),
    }
    res["layer5_f16"] = rep
    return res


def part500():
    b = open(QDUMP, "rb").read()
    g = lambda i: int.from_bytes(b[8 + i * 4:12 + i * 4], "little")
    ns, nh, hd, nt = g(0), g(1), g(2), g(3)
    ho = 24 + ns * 4
    qd = np.frombuffer(b[ho:], dtype=np.float32).reshape(nt, ns, nh, hd)
    qi = np.linspace(0, nt - 1, NQ).astype(np.int64)
    res = {"queries": NQ, "ps": PS}
    for slot, layer in ((7, 23), (0, 5)):
        q = qd[qi, slot].astype(np.float64)
        kp = Plane(f"{KDIR}/kv48-c30-s{layer:02d}.bin", "k")
        far = kp.n - 1024
        # online softmax over far keys; track mass of first P exactly
        m = np.full((NQ, 24), -np.inf)
        Z = np.zeros((NQ, 24))
        Zp = {P: np.zeros((NQ, 24)) for P in PS}
        top = np.full((NQ, 24), -np.inf)
        topi = np.zeros((NQ, 24), np.int64)
        for lo in range(0, far, CHUNK):
            hi = min(lo + CHUNK, far)
            for kv in range(NKV):
                kb = kp.deq(kv, lo, hi)
                s = (q[:, kv * 3:kv * 3 + 3] @ kb.T) * SCALE
                for j in range(3):
                    h = kv * 3 + j
                    sj = s[:, j]
                    cm = sj.max(1)
                    nm = np.maximum(m[:, h], cm)
                    corr = np.exp(m[:, h] - nm)
                    w = np.exp(sj - nm[:, None])
                    Z[:, h] = Z[:, h] * corr + w.sum(1)
                    for P in PS:
                        if lo < P:
                            Zp[P][:, h] = Zp[P][:, h] * corr + w[:, :min(P, hi) - lo].sum(1)
                        else:
                            Zp[P][:, h] *= corr
                    # top-1 merge
                    cmi = sj.argmax(1)
                    cval = np.take_along_axis(sj, cmi[:, None], 1)[:, 0]
                    upd = cval > top[:, h]
                    top[upd, h] = cval[upd]
                    topi[upd, h] = cmi[upd] + lo
                    m[:, h] = nm
        rep = {"far": int(far)}
        for P in PS:
            mass = Zp[P] / Z
            rep[f"first{P}"] = {
                "mass_mean": float(mass.mean()), "mass_median": float(np.median(mass)),
                "mass_p90": float(np.percentile(mass, 90)), "mass_max": float(mass.max()),
            }
        tops = topi.ravel()
        rep["top1_pos"] = {
            "first16": float((tops < 16).mean()), "first128": float((tops < 128).mean()),
            "last1024": float((tops >= far - 1024).mean()),
            "middle": float(((tops >= 128) & (tops < far - 1024)).mean()),
        }
        rep["top1_score_mean"] = float(top.mean())
        res[f"layer{layer}"] = rep
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"note": "16K layer-5 f16 truth; 500K c30 layer-23/5 q4 far keys, bias 0",
           "tau500k": float(TAU)}
    rep["f16_16k"] = part16()
    print("16K done", flush=True)
    rep["q4_500k"] = part500()
    print("500K done", flush=True)
    json.dump(rep, open(f"{OUT}/sink_mass.json", "w"), indent=2)
    lines = ["SealKV sink probe", ""]
    r = rep["f16_16k"]
    lines.append(f"16K layer-5 f16 truth, n={r['n']}, {r['queries']} queries")
    for key in [f"first{p}" for p in PS] + [f"last{w}" for w in WS]:
        x = r[key]
        line = f"  {key:<8} mass mean {x['mass_mean']:.4f} med {x['mass_median']:.4f}"
        if "err_share_mean" in x:
            line += f"  q4-err share {x['err_share_mean']:.3f} (med {x['err_share_median']:.3f})"
            line += f"  top1-in {x['top1_in_first_frac']:.3f}"
        lines.append(line)
    lines.append(f"  full q4 out rel {r['full_q4_out_rel_pct']:.3f}%  top1 pos "
                 f"first16 {r['top1_pos']['first16']:.3f} first128 {r['top1_pos']['first128']:.3f} "
                 f"last1024 {r['top1_pos']['last1024']:.3f}")
    for layer in (23, 5):
        r = rep["q4_500k"][f"layer{layer}"]
        lines.append(f"500K layer {layer} q4, far {r['far']}")
        for P in PS:
            x = r[f"first{P}"]
            lines.append(f"  first{P:<3} mass mean {x['mass_mean']:.5f} med {x['mass_median']:.5f} "
                         f"p90 {x['mass_p90']:.5f} max {x['mass_max']:.5f}")
        lines.append(f"  top1 pos first16 {r['top1_pos']['first16']:.3f} "
                     f"first128 {r['top1_pos']['first128']:.3f} "
                     f"last1024 {r['top1_pos']['last1024']:.3f}")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/sink_mass.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
