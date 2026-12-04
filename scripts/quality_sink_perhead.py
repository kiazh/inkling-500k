#!/usr/bin/env python3
"""SealKV sink mass, per head, from data that already exists.

16K: results/raw/kv16-16k/dump (layer 5, f16 K/V, real bias, 96 queries).
     Reports, per query head: mass on keys [0,16), [0,128), [n-1024,n); the
     share of the q4 output error contributed by the first P keys (replace only
     those P keys with q4 K/V); and the top-1-in-first-P rate.
500K: qdump-500k-k (c30) and qdump-500k-fit (srv30) x the matching q4 K plane,
     layer 5 (slot 0) and layer 23 (slot 7).  Far bias is exactly 0, so the
     first-P mass and top-1 position are exact; the last-1024 mass is the
     far-tail proxy (the true recent window is the near pass, whose bias table
     is not in the Q dump).

CPU only, read-only.  Outputs results/raw/quality-sink/sink_perhead.{json,txt}.
"""
import json
import os
import struct
import sys

import numpy as np

OUT = "results/raw/quality-sink"
DUMP16 = "results/raw/kv16-16k/dump"
KDIR = "results/raw/prefill-chain"
QDUMPS = [("c30", "results/raw/sel-fit/qdump-500k-k.bin"),
          ("srv30", "results/raw/sel-fit/qdump-500k-fit.bin")]
HD = 128
NKV = 8
PS = [16, 128]
NQ16 = 48
NQ500 = 24
CHUNK = 1 << 16
TAU = 1.0 + 0.1 * np.log(500_000 / 8192.0)
SCALE = np.float32(1.0 / np.sqrt(HD)) * np.float32(TAU)
SLOT_LAYER = {0: 5, 7: 23}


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
        out = np.empty((hi - lo, 4, 32), np.float32)
        out[..., 0:16] = (qs & 0x0F)
        out[..., 16:32] = (qs >> 4)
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
    qi = np.linspace(0, 95, NQ16).astype(np.int64)
    kq, vq = q4_0(k), q4_0(v)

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
        return p_, o, s

    mass = {P: [] for P in PS}
    mass_win = []
    share = {P: [] for P in PS}
    top1 = {P: [] for P in PS}
    for t in qi:
        p_ref, o_ref, s_ref = attn(k, v, t)
        p_q4, o_q4, s_q4 = attn(kq, vq, t)
        e_full = np.linalg.norm(o_q4 - o_ref, axis=-1)
        p = qpos[t]
        dd = p - np.arange(0, p + 1)
        brow = np.minimum(dd, 1024)
        for P in PS:
            mass[P].append(p_ref[:, :P].sum(1))
            # f16 scores and V for the first P keys, q4 for the rest.
            s_sink = s_q4.copy()
            o_sink = o_q4.copy()
            for kv in range(NKV):
                h0 = kv * 3
                s16 = (q[t, h0:h0 + 3] @ k[:P, kv].T) * np.float32(1 / np.sqrt(HD))
                s16 += bias[t, h0:h0 + 3][:, brow[:P]]
                s_sink[h0:h0 + 3, :P] = s16
            mxs = s_sink.max(1, keepdims=True)
            ps = np.exp(s_sink - mxs)
            ps /= ps.sum(1, keepdims=True)
            for kv in range(NKV):
                h0 = kv * 3
                o_sink[h0:h0 + 3] = (ps[h0:h0 + 3, :P] @ v[:P, kv] +
                                     ps[h0:h0 + 3, P:p + 1] @ vq[P:p + 1, kv])
            e_s = np.linalg.norm(o_sink - o_ref, axis=-1)
            share[P].append(e_s / np.maximum(e_full, 1e-12))
            top1[P].append(s_ref.argmax(1) < P)
        mass_win.append(p_ref[:, n - 1024:].sum(1))
    out = {"n": n, "queries": NQ16, "tau": 1.0}
    for P in PS:
        m = np.array(mass[P]); sh = np.array(share[P])
        out[f"first{P}"] = {
            "mass_by_head_mean": [float(x) for x in m.mean(0)],
            "mass_mean": float(m.mean()), "mass_median": float(np.median(m)),
            "mass_p90": float(np.percentile(m, 90)), "mass_max": float(m.max()),
            "uniform_share": P / n,
            "err_share_by_head_mean": [float(x) for x in sh.mean(0)],
            "err_share_mean": float(sh.mean()), "err_share_median": float(np.median(sh)),
            "top1_in_first_by_head": [float(x) for x in np.array(top1[P]).mean(0)],
            "top1_in_first": float(np.array(top1[P]).mean()),
        }
    mw = np.array(mass_win)
    out["last1024"] = {
        "mass_by_head_mean": [float(x) for x in mw.mean(0)],
        "mass_mean": float(mw.mean()), "mass_median": float(np.median(mw)),
        "uniform_share": 1024 / n,
    }
    return out


def part500():
    res = {}
    for tag, qpath in QDUMPS:
        b = open(qpath, "rb").read()
        g = lambda i: int.from_bytes(b[8 + i * 4:12 + i * 4], "little")
        ns, nh, hd, nt = g(0), g(1), g(2), g(3)
        ho = 24 + ns * 4
        qd = np.frombuffer(b[ho:], dtype=np.float32).reshape(nt, ns, nh, hd)
        qi = np.linspace(0, nt - 1, NQ500).astype(np.int64)
        for slot, layer in SLOT_LAYER.items():
            q = qd[qi, slot].astype(np.float64)
            kp = Plane(f"{KDIR}/kv48-{tag}-s{layer:02d}.bin", "k")
            far = kp.n - 1024
            m = np.full((NQ500, 24), -np.inf)
            Z = np.zeros((NQ500, 24))
            Zp = {P: np.zeros((NQ500, 24)) for P in PS}
            Zw = np.zeros((NQ500, 24))
            top = np.full((NQ500, 24), -np.inf)
            topi = np.zeros((NQ500, 24), np.int64)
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
                        if hi > far - 1024:
                            lo_w = max(lo, far - 1024)
                            Zw[:, h] = Zw[:, h] * corr + w[:, lo_w - lo:].sum(1)
                        else:
                            Zw[:, h] *= corr
                        cmi = sj.argmax(1)
                        cval = np.take_along_axis(sj, cmi[:, None], 1)[:, 0]
                        upd = cval > top[:, h]
                        top[upd, h] = cval[upd]
                        topi[upd, h] = cmi[upd] + lo
                        m[:, h] = nm
            o = {"far": int(far), "queries": NQ500}
            for P in PS:
                mm = Zp[P] / Z
                o[f"first{P}"] = {
                    "mass_by_head_mean": [float(x) for x in mm.mean(0)],
                    "mass_mean": float(mm.mean()), "mass_median": float(np.median(mm)),
                    "mass_p90": float(np.percentile(mm, 90)), "mass_max": float(mm.max()),
                    "uniform_share": P / far,
                    "top1_in_first_by_head": [float(x) for x in (topi < P).mean(0)],
                    "top1_in_first": float((topi < P).mean()),
                }
            mw = Zw / Z
            o["far_tail1024"] = {
                "mass_by_head_mean": [float(x) for x in mw.mean(0)],
                "mass_mean": float(mw.mean()), "mass_median": float(np.median(mw)),
                "uniform_share": 1024 / far,
            }
            res[f"{tag}_layer{layer}"] = o
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    rep = {"ps": PS, "note": "500K window is the far-tail proxy; 16K window is exact"}
    rep["f16_16k"] = part16()
    print("16K done", flush=True)
    rep["q4_500k"] = part500()
    print("500K done", flush=True)
    json.dump(rep, open(f"{OUT}/sink_perhead.json", "w"), indent=2)

    lines = ["SealKV sink mass per head", ""]
    r = rep["f16_16k"]
    lines.append(f"16K layer-5 f16 truth, n={r['n']}, {r['queries']} queries")
    lines.append("head  m16%   m128%  mwin%   err16% err128%  t1_16  t1_128")
    for h in range(24):
        lines.append(f"{h:>4} {100*r['first16']['mass_by_head_mean'][h]:>6.2f} "
                     f"{100*r['first128']['mass_by_head_mean'][h]:>6.2f} "
                     f"{100*r['last1024']['mass_by_head_mean'][h]:>6.2f} "
                     f"{100*r['first16']['err_share_by_head_mean'][h]:>7.2f} "
                     f"{100*r['first128']['err_share_by_head_mean'][h]:>7.2f} "
                     f"{100*r['first16']['top1_in_first_by_head'][h]:>6.2f} "
                     f"{100*r['first128']['top1_in_first_by_head'][h]:>6.2f}")
    lines.append(f"mean {100*r['first16']['mass_mean']:>6.2f} "
                 f"{100*r['first128']['mass_mean']:>6.2f} "
                 f"{100*r['last1024']['mass_mean']:>6.2f} "
                 f"{100*r['first16']['err_share_mean']:>7.2f} "
                 f"{100*r['first128']['err_share_mean']:>7.2f} "
                 f"{100*r['first16']['top1_in_first']:>6.2f} "
                 f"{100*r['first128']['top1_in_first']:>6.2f}")
    lines.append(f"uniform share: first16 {100*16/r['n']:.3f}% first128 {100*128/r['n']:.3f}% "
                 f"last1024 {100*1024/r['n']:.2f}%")
    for key, r in rep["q4_500k"].items():
        lines += ["", f"500K {key}, far {r['far']}, {r['queries']} queries"]
        lines.append("head  m16%   m128%  mtail%  t1_16  t1_128")
        for h in range(24):
            lines.append(f"{h:>4} {100*r['first16']['mass_by_head_mean'][h]:>6.3f} "
                         f"{100*r['first128']['mass_by_head_mean'][h]:>6.3f} "
                         f"{100*r['far_tail1024']['mass_by_head_mean'][h]:>6.3f} "
                         f"{100*r['first16']['top1_in_first_by_head'][h]:>6.2f} "
                         f"{100*r['first128']['top1_in_first_by_head'][h]:>6.2f}")
        lines.append(f"mean {100*r['first16']['mass_mean']:>6.3f} "
                     f"{100*r['first128']['mass_mean']:>6.3f} "
                     f"{100*r['far_tail1024']['mass_mean']:>6.3f} "
                     f"{100*r['first16']['top1_in_first']:>6.2f} "
                     f"{100*r['first128']['top1_in_first']:>6.2f}")
        lines.append(f"uniform share: first16 {100*16/r['far']:.4f}% first128 {100*128/r['far']:.4f}%")
    txt = "\n".join(lines) + "\n"
    open(f"{OUT}/sink_perhead.txt", "w").write(txt)
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
