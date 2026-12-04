"""Terminal KV sharing probe, CPU only.

Mechanism under test (arXiv:2610.06833): at decode every pass of a looped layer
reads the *terminal* (last) pass's K/V bank, so 8 global visits collapse to 4
banks (0.64 GB at 500K) and one sweep can serve all passes. It needs the loop's
recurrent state to reach a fixed point: K/V_r ~ K/V_T.

What is on disk:
  - per-visit K/V for the 10 SWA loop layers (slots 6..16, 24..28/30..34,
    36..40/42..46): the only real cross-pass K/V content.
  - global layers 11/17: pass-0 only (the engine's shared path never wrote
    pass 1/2). The terminal K/V is therefore NOT on disk.
  - per-visit queries for the global layers (qdump-16k) and the f16 layer-5
    dense dump with real bias/mask (the absolute reference).

Probe:
  1. measured SWA pass-to-pass K/V change (relative L2, cos, SVD spectrum);
  2. layer-5 f16 sensitivity: a rank-r K/V perturbation of relative size eps
     -> attention-output error with the real 96 queries/bias/mask;
  3. global proxy: apply a perturbation of the measured eps to the q4 pass-0
     K/V and measure the pass-r output error with the real qdump queries.
     The radius N = passes served by the terminal bank (N=1 terminal only,
     N=2 passes 1-2, N=3 all three).
"""
import json
import os
import struct
import importlib.util

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/raw/kv-terminal")
CKPT = os.path.join(ROOT, "results/raw/prefill-chain")
TAG = "q16d3"
LAYS = [6, 7, 8, 9, 10, 12, 13, 14, 15, 16]
HIST = 12288 + 12288 + 27648 + 27648
NKV, HD = 8, 128
EPS = [0.05, 0.10, 0.20, 0.46, 0.70]
LAYER_SLOTS = {11: [1, 3, 5], 17: [2, 4, 6]}

spec = importlib.util.spec_from_file_location("p", os.path.join(ROOT, "scripts/kv-perloop-probe.py"))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def load_swa(slot):
    b = open(os.path.join(CKPT, f"kv48-{TAG}-s{slot:02}.bin"), "rb").read()
    pay = np.frombuffer(b, np.uint8, offset=32)
    kv = (len(pay) - HIST) // 2
    n = kv // (NKV * 80)
    K = np.empty((NKV, n, HD), np.float32)
    V = np.empty((NKV, n, HD), np.float32)
    for h in range(NKV):
        K[h] = _deq(pay[h * n * 80:(h + 1) * n * 80], n)
        V[h] = _deq(pay[kv + h * n * 80:kv + (h + 1) * n * 80], n)
    return K, V


def _deq(raw, n):
    rb = raw.reshape(n, 80)
    out = np.empty((n, HD), np.float32)
    for blk in range(4):
        d = rb[:, blk * 20:blk * 20 + 2].copy().view("<f2").ravel().astype(np.float32)
        nb = rb[:, blk * 20 + 2:blk * 20 + 18]
        out[:, blk * 32:blk * 32 + 16] = d[:, None] * ((nb & 15).astype(np.float32) - 8.0)
        out[:, blk * 32 + 16:blk * 32 + 32] = d[:, None] * ((nb >> 4).astype(np.float32) - 8.0)
    return out


def rel(a, b):
    d = a - b
    e = np.sqrt((d * d).sum(-1) / np.maximum((b * b).sum(-1), 1e-300))
    c = (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-30)
    return 100.0 * float(e.mean()), float(c.mean())


def spectrum(D):
    """D (keys,128): singular values -> energy captured by top-r."""
    s = np.linalg.svd(D, compute_uv=False)
    e = np.cumsum(s ** 2) / max((s ** 2).sum(), 1e-300)
    return e


def perturb(X, rng, r, eps):
    """Random rank-r delta, per-key relative L2 = eps."""
    n, d = X.shape
    Q = np.linalg.qr(rng.standard_normal((d, r)))[0].T  # (r,d)
    C = rng.standard_normal((n, r)).astype(np.float32)
    D = C @ Q
    nr = np.linalg.norm(X, axis=1, keepdims=True)
    Dn = np.linalg.norm(D, axis=1, keepdims=True)
    return (D / np.maximum(Dn, 1e-30) * eps * nr).astype(np.float32)


def l5_sensitivity():
    q, bias, idx, neg, K, V = p.load_l5()
    ref = p.l5_attn(q, bias, idx, neg, K, V)
    rng = np.random.default_rng(20261204)
    out = {}
    print("\nL5 f16 sensitivity (real 96 queries, bias/mask): mean output error %", flush=True)
    print("| eps | r=8 | r=32 | r=64 |", flush=True)
    print("|---:|---:|---:|---:|", flush=True)
    for eps in EPS:
        row = []
        for r in (8, 32, 64):
            Kp = np.stack([K[h] + perturb(K[h], rng, r, eps) for h in range(NKV)])
            Vp = np.stack([V[h] + perturb(V[h], rng, r, eps) for h in range(NKV)])
            o = p.l5_attn(q, bias, idx, neg, Kp, Vp)
            e, c = p.errstats(o, ref)
            m = p.pct(e[1::2])
            row.append(m)
            out[f"eps{eps}_r{r}"] = dict(err=m, cos=float(c.mean()))
            del Kp, Vp, o
        print(f"| {eps:.0%} | " + " | ".join(f"{x['mean']:.2f}" for x in row) + " |", flush=True)
    return out


def loop_proxy():
    Q, layers = p.load_qdump()
    rng = np.random.default_rng(20261204)
    nqt = Q.shape[0]
    tok = np.sort(rng.choice(nqt, size=32, replace=False))
    out = {}
    print("\nGlobal proxy: pass-r output error under a rank-64 K/V delta of the SWA-measured eps",
          flush=True)
    print("| layer | pass | epsK | epsV | mean % | p99 % | worst-head % |", flush=True)
    print("|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for layer, slots in LAYER_SLOTS.items():
        K, V = p.load_q4(layer)
        K = K[:, :16384].copy()
        V = V[:, :16384].copy()
        o0 = {}
        for vi, sl in enumerate(slots):
            O = np.empty((len(tok), 24, 128), np.float32)
            for kv in range(NKV):
                o, _ = p.loop_attn(Q[tok, sl, kv * 3:kv * 3 + 3, :], K[kv], V[kv])
                O[:, kv * 3:kv * 3 + 3, :] = o
            o0[vi] = O
        for vi in (0, 1):
            # terminal-minus-pass eps: pass1->2 = 46/52, pass0->2 = 76/71 (SWA means)
            epsK = 0.46 if vi == 1 else 0.76
            epsV = 0.52 if vi == 1 else 0.71
            Kp = np.stack([K[h] + perturb(K[h], rng, 64, epsK) for h in range(NKV)])
            Vp = np.stack([V[h] + perturb(V[h], rng, 64, epsV) for h in range(NKV)])
            O = np.empty((len(tok), 24, 128), np.float32)
            for kv in range(NKV):
                o, _ = p.loop_attn(Q[tok, slots[vi], kv * 3:kv * 3 + 3, :], Kp[kv], Vp[kv])
                O[:, kv * 3:kv * 3 + 3, :] = o
            e, c = p.errstats(O, o0[vi])
            m = p.pct(e)
            eh = e.reshape(len(tok), 24).mean(0) * 100
            out[f"L{layer}_p{vi}"] = dict(epsK=epsK, epsV=epsV, err=m, cos=float(c.mean()),
                                          head=[float(x) for x in eh])
            print(f"| {layer} | {vi} | {epsK:.0%} | {epsV:.0%} | {m['mean']:.2f} | {m['p99']:.2f} | "
                  f"{100*eh.max():.2f} |", flush=True)
            del Kp, Vp, O
        del K, V, o0
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    # 1. SWA convergence + spectrum
    conv = {}
    print("SWA per-visit K/V convergence and delta spectrum", flush=True)
    print("| layer | K 1->2 % | V 1->2 % | K 0->2 % | V 0->2 % | r90 K | r90 V |", flush=True)
    print("|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for il in LAYS:
        K0, V0 = load_swa(il)
        K1, V1 = load_swa(24 + (il - 6))
        K2, V2 = load_swa(36 + (il - 6))
        k12 = rel(K2, K1); v12 = rel(V2, V1)
        k02 = rel(K2, K0); v02 = rel(V2, V0)
        rk = spectrum((K2 - K1).reshape(-1, HD))
        rv = spectrum((V2 - V1).reshape(-1, HD))
        r90k = int(np.searchsorted(rk, 0.90) + 1)
        r90v = int(np.searchsorted(rv, 0.90) + 1)
        conv[il] = dict(k12=k12, v12=v12, k02=k02, v02=v02, r90k=r90k, r90v=r90v)
        print(f"| {il} | {k12[0]:.2f} | {v12[0]:.2f} | {k02[0]:.2f} | {v02[0]:.2f} | {r90k} | {r90v} |",
              flush=True)
        del K0, V0, K1, V1, K2, V2
    s = l5_sensitivity()
    g = loop_proxy()
    json.dump(dict(swa=conv, l5=s, global_proxy=g), open(os.path.join(OUT, "terminal.json"), "w"),
              indent=1)
    print("\nwrote", os.path.join(OUT, "terminal.json"), flush=True)
