#!/usr/bin/env python
"""Dense 40.063 B/key V container (per-head 2/3-bit `33233222`): round-trip verifier.

This is the CPU pack/unpack gate for the *dense* V container that docs/kwriter.md
section 5 specifies and that the engine does not have (the engine has q4 V = 80 B
and the sparse v3 48 B container).

Container, per (layer, KV head):

    Y_j      = V_j R^T                      R = D H D / sqrt(128), seed h+1  (wht_R)
    L[d,k]   = per-channel Lloyd-Max level, k = 0..2^bits-1, in the WHT basis
    scale[d]= max_k |L[d,k]|
    Ln[d,k]  = L[d,k] / scale[d]            stored as f16, per channel
    c_jd     = code of key j, dim d         bits: 3 3 2 3 3 2 2 2
    Vhat_j   = b + A u(c_j),  u_d = Ln[d, c_jd]          (b 128 f16, A 128x128 f16)

A's column d carries scale[d], so the container stores no per-block scale vector.
b and A are per (layer, head), i.e. weights folded into W_o at load (o = b + A z
with z = sum_j w_j u(c_j)); they are not per-key bytes.  The per-key bytes are the
codes, 128*bits/8 (48 B at 3 bit, 32 B at 2 bit, 40.000 B average) plus the f16
level table amortised over the cache.

Code packing is **bit-plane**: for a head with b bits, plane k is 4 u32 (16 B) and
bit d of that plane is bit k of dim d's code.  Row = b*16 B, every row 16-B
aligned; no code straddles a word on decode (lane l reads dims 2l,2l+1, both bits
of the same word) and the append is one ballot per plane per warp.

Everything is fitted on the 48 EVEN query tokens and tested on the 48 held-out ODD
tokens, exactly like scripts/kwriter_probe.py --stage cell (this script imports
that probe's fit functions so the fit arithmetic is identical).  Then the codes
and tables are serialised to bytes and decoded back **from the bytes**, so the
numbers include the f16 table rounding the engine would have.

Usage:
  python scripts/v40_pack.py [--dump results/raw/kv16-16k/dump]
                             [--out results/raw/v40] [--quick]
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oscar_probe import NQ, NH, NKV, q_blk32, wht_R            # noqa: E402
from kwriter_probe import Probe, fit_lev, code_of, u_of, pct   # noqa: E402
from vwriter_probe import (rows_of, key_weights, fit_dec_key,  # noqa: E402
                           fit_dec_anchor, vhat_of, encode_cd)

ALLOC = "33233222"
VBITS = [int(c) for c in ALLOC]
assert len(VBITS) == NKV and VBITS == [3, 3, 2, 3, 3, 2, 2, 2]
MU = 0.1          # fit_dec_anchor mu, the vwriter CV choice for the WHT basis
ROUNDS = 2        # encode_cd rounds (kwriter V25 recipe)
SWEEPS = 3        # coordinate-descent sweeps per round
MAGIC = b"V40C0001"
HDR = 64
NPRE = 3          # stored replay decoders per head (rounds); fixed by the shader


# ------------------------------------------------------------------ bit planes
def pack_planes(codes, bits):
    """(n,128) uint8 codes -> (n, bits*16) uint8, bit-plane k = 4 u32."""
    n = codes.shape[0]
    out = np.zeros((n, bits * 16), np.uint8)
    sh = np.arange(32, dtype=np.uint64)
    for k in range(bits):
        b = ((codes >> k) & 1).astype(np.uint64).reshape(n, 4, 32)
        words = (b << sh[None, None, :]).sum(2).astype("<u4")     # (n,4)
        out[:, k * 16:(k + 1) * 16] = words.view(np.uint8).reshape(n, 16)
    return out


def unpack_planes(rows, bits):
    """(n, bits*16) uint8 -> (n,128) uint8 codes.  Inverse of pack_planes."""
    n = rows.shape[0]
    codes = np.zeros((n, NQ), np.uint8)
    sh = np.arange(32, dtype=np.uint32)
    for k in range(bits):
        words = np.ascontiguousarray(rows[:, k * 16:(k + 1) * 16]).view("<u4")
        for w in range(4):
            bits_w = ((words[:, w][:, None] >> sh[None, :]) & 1).astype(np.uint8)
            codes[:, w * 32:(w + 1) * 32] |= bits_w << k
    return codes


# ------------------------------------------------------------------- container
def build_container(tables, codes_by_head, n_keys):
    """tables[h] = dict(b=(128,)f16, A=(128,128)f16, lv=(128,nlev)f16)."""
    head_blobs, offs = [], []
    off = HDR
    for h in range(NKV):
        t = tables[h]
        bits = VBITS[h]
        side = (t["b"].tobytes() + t["A"].tobytes() + t["lv"].tobytes()
                + b"".join(p[0].tobytes() + p[1].tobytes() for p in t["pre"]))
        row_bytes = bits * 16
        rows = pack_planes(codes_by_head[h], bits)
        assert rows.shape == (n_keys, row_bytes)
        rec = struct.pack("<IIII", bits, n_keys, row_bytes, len(side)) + side + rows.tobytes()
        offs.append(off)
        head_blobs.append(rec)
        off += len(rec)
    offs.append(off)
    hdr = struct.pack("<8sIIII", MAGIC, 1, n_keys, NKV, 0)
    hdr += struct.pack("<9I", *offs) + struct.pack("<I", 0)
    assert len(hdr) == HDR, len(hdr)
    return hdr + b"".join(head_blobs), offs


def decode_container(blob):
    """Parse the bytes only.  Returns (Vhat[8] (n,128) f32, info list)."""
    magic, ver, n_keys, nheads, _ = struct.unpack_from("<8sIIII", blob, 0)
    assert magic == MAGIC and ver == 1 and nheads == NKV
    offs = struct.unpack_from("<9I", blob, 24)
    Vs, info = [], []
    for h in range(NKV):
        o = offs[h]
        bits, n, row_bytes, side_b = struct.unpack_from("<IIII", blob, o)
        o += 16
        assert bits == VBITS[h] and n == n_keys
        assert row_bytes == bits * 16 and side_b == (256 + 128 * 128 * 2
                                                     + NQ * (1 << bits) * 2
                                                     + NPRE * (256 + 128 * 128 * 2))
        b = np.frombuffer(blob, "<f2", 128, o).astype(np.float32)
        A = np.frombuffer(blob, "<f2", 128 * 128, o + 256).astype(np.float32).reshape(128, 128)
        lv = np.frombuffer(blob, "<f2", NQ * (1 << bits), o + 256 + 32768)
        lv = lv.astype(np.float32).reshape(NQ, 1 << bits)
        o += side_b
        rows = np.frombuffer(blob, np.uint8, n * row_bytes, o).reshape(n, row_bytes)
        codes = unpack_planes(rows, bits)
        U = lv[np.arange(NQ)[None, :], codes]          # (n,128) LUT lookup
        Vs.append(b[None, :] + U @ A.T)                # A is [out i, channel d]
        info.append(dict(bits=bits, row_bytes=row_bytes, side_bytes=side_b,
                         codes_bytes=n * row_bytes, codes=codes))
    return Vs, info


# ------------------------------------------------------------- slot converter
def convert_slots(args):
    """Fit + encode the global slots of a checkpoint from its f32 V capture.

    Capture `v3-<cap_tag>-sNN.f32`: 40 B header ("V3F32001", u32 nk at 16, u32
    maxk at 20), then 8 * nk * 128 f32 head-major (h, key, dim).  Verified
    against the q4 checkpoint row by row: the engine's q4_0 formula reproduces
    it to f16 rounding (cos 1.000000), so it is the pre-quantisation V.

    Writes `kv48-<tag>-sNN.v40` (the V40C0001 container) for the slots named.
    The slot with a query dump (--qslot, default 5) is fitted with the measured
    w1 + output-anchored decoder; the others have no query dump and use the
    per-key least-squares decoder (uniform weights), the only available
    calibration there.  Both run the same 3-round CD and the same replay encoder
    the append kernel runs.
    """
    import gc
    from kwriter_probe import Probe
    pr = Probe(args.dump)
    even = (np.arange(pr.nt) % 2) == 0
    rm_even = rows_of(even)
    os.makedirs(args.out_dir, exist_ok=True)
    for slot in [int(s) for s in args.slots.split(",")]:
        cap_path = os.path.join(args.cap_dir, f"v3-{args.cap_tag}-s{slot:02}.f32")
        raw = open(cap_path, "rb").read()
        assert raw[:8] == b"V3F32001", raw[:8]
        nk, maxk = struct.unpack_from("<II", raw, 16)
        cap = np.frombuffer(raw, "<f4", NKV * nk * NQ, 40).reshape(NKV, nk, NQ)
        anchor = slot == args.qslot
        print(f"\nslot {slot:02}: {cap_path} nk {nk} maxk {maxk} "
              f"anchor {'w1+mu %.2f' % MU if anchor else 'per-key LS'}", flush=True)
        tables, codes = {}, {}
        for h in range(NKV):
            V = cap[h].astype(np.float64)
            nfit = min(nk, pr.nmax) if anchor else nk
            Vfit = V[:nfit]
            R = wht_R(h + 1)
            Y = V @ R.T
            bits = VBITS[h]
            L = fit_lev(Y.astype(np.float32), 1 << bits, iters=10)
            Ln = L / np.maximum(np.abs(L).max(1, keepdims=True), 1e-30)
            c = code_of(Y.astype(np.float32), L)[:nfit]
            if anchor:
                Wq = pr.weights_h(h).transpose(1, 0, 2).reshape(3 * pr.nt, pr.nmax)
                O = Wq @ Vfit
                nrm = np.linalg.norm(O, axis=1)
                s = key_weights(dict(Wq=Wq, nrm=nrm, V=Vfit), rm_even, "w1")
            else:
                s = np.ones(nfit)
            ths = []
            for _ in range(args.rounds):
                U = u_of(c, Ln)
                tk = fit_dec_key(U, Vfit, s)
                th = (fit_dec_anchor(U, Vfit, Wq[rm_even], O[rm_even], nrm[rm_even], MU, tk)
                      if anchor else tk)
                ths.append(th.copy())
                c = encode_cd(Vfit, th, c, Ln, args.sweeps)
            U = u_of(c, Ln)
            tk = fit_dec_key(U, Vfit, s)
            th = (fit_dec_anchor(U, Vfit, Wq[rm_even], O[rm_even], nrm[rm_even], MU, tk)
                  if anchor else tk)
            # the append kernel's encoder, replayed over the whole capture
            ch = code_of(Y.astype(np.float32), L)
            for tr in ths:
                ch = encode_cd(V, tr, ch, Ln, args.sweeps)
            assert np.array_equal(ch[:nfit], c), f"slot {slot} kv{h}: replay != fit"
            tables[h] = dict(b=th[0].astype(np.float16),
                             A=np.ascontiguousarray(th[1:].T).astype(np.float16),
                             lv=Ln.astype(np.float16),
                             pre=[(t[0].astype(np.float16),
                                   np.ascontiguousarray(t[1:].T).astype(np.float16))
                                  for t in ths])
            codes[h] = ch
            Vh = vhat_of(th, u_of(ch, Ln))
            e = np.linalg.norm(Vh - V, axis=1) / np.sqrt(NQ)
            print(f"  kv{h} {bits}bit  recon {100*e.mean():6.3f}%  "
                  f"cond(A) {np.linalg.cond(th[1:]):5.2f}", flush=True)
            del V, Vfit, Y, L, Ln, c, ch, U, th, tk, ths
            gc.collect()
        blob, _ = build_container(tables, codes, nk)
        out = os.path.join(args.out_dir, f"kv48-{args.tag}-s{slot:02}.v40")
        with open(out, "wb") as fh:
            fh.write(blob)
        print(f"  wrote {out}  {len(blob)} B = {nk} rows x 320 B + "
              f"{NKV * 16 + 64} hdr + tables {NKV * (256 + 32768 + 2048 + 3 * 33024)} B "
              f"({len(blob) / 1e6:.2f} MB)", flush=True)
        del cap, tables, codes
        gc.collect()
    return 0


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/raw/kv16-16k/dump")
    ap.add_argument("--out", default="results/raw/v40")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--sweeps", type=int, default=4)
    ap.add_argument("--tag", default="v40")
    ap.add_argument("--quick", action="store_true", help="skip the nearest-code arm")
    ap.add_argument("--convert", action="store_true", help="fit+encode slots from f32 captures")
    ap.add_argument("--cap-dir", default="results/raw/prefill-chain")
    ap.add_argument("--cap-tag", default="v3-16k")
    ap.add_argument("--slots", default="5,11,17,23")
    ap.add_argument("--qslot", type=int, default=5, help="slot with a query dump")
    ap.add_argument("--out-dir", default="results/raw/v40/ckpt16k")
    args = ap.parse_args()
    if args.convert:
        return convert_slots(args)
    assert args.rounds == NPRE, f"the side layout stores {NPRE} replay decoders"
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    pr = Probe(args.dump)
    even = (np.arange(pr.nt) % 2) == 0
    odd = ~even
    rm_even = rows_of(even)
    print(f"dump il=5 nt={pr.nt} keys={pr.nmax} scale={float(pr.scale):.10f} "
          f"rms|out| {np.sqrt((pr.dense ** 2).mean()):.4f}  [{time.time()-t0:.1f}s]",
          flush=True)
    print(f"alloc string {ALLOC} -> per-head bits {VBITS}; "
          f"codes {sum(VBITS)*NQ/8/NKV:.3f} B/key/head; "
          f"rows {[VBITS[h]*16 for h in range(NKV)]} B", flush=True)

    # ---- fit: even tokens only, the kwriter V25 recipe, head by head
    tables, codes_cd, codes_near, th_final, ln_final = {}, {}, {}, {}, {}
    th_rounds = {}
    for h in range(NKV):
        V = pr.V[h].astype(np.float64)
        Wq = pr.weights_h(h).transpose(1, 0, 2).reshape(3 * pr.nt, pr.nmax)
        O = Wq @ V
        nrm = np.linalg.norm(O, axis=1)
        R = wht_R(h + 1)
        Y = V @ R.T
        L = fit_lev(Y.astype(np.float32), 1 << VBITS[h], iters=10)
        Ln = L / np.maximum(np.abs(L).max(1, keepdims=True), 1e-30)
        c = code_of(Y.astype(np.float32), L)
        cn = c.copy()                     # append-path arm: nearest level, no CD
        s = key_weights(dict(Wq=Wq, nrm=nrm, V=V), rm_even, "w1")
        ths = []
        for _ in range(args.rounds):
            U = u_of(c, Ln)
            tk = fit_dec_key(U, V, s)
            th = fit_dec_anchor(U, V, Wq[rm_even], O[rm_even], nrm[rm_even], MU, tk)
            ths.append(th.copy())
            c = encode_cd(V, th, c, Ln, args.sweeps)
        U = u_of(c, Ln)
        tk = fit_dec_key(U, V, s)
        th = fit_dec_anchor(U, V, Wq[rm_even], O[rm_even], nrm[rm_even], MU, tk)
        # The append kernel replays the fit's own decoder sequence from the nearest
        # init: c = nearest -> cd(th_1) -> ... -> cd(th_rounds).  encode_cd is
        # row-separable and the final fit does not move c, so a served key gets the
        # same codes as a prefill key.  Asserted per head.
        rep = cn.copy()
        for tr in ths:
            rep = encode_cd(V, tr, rep, Ln, args.sweeps)
        assert np.array_equal(rep, c), f"kv{h}: replay != offline codes"
        tables[h] = dict(b=th[0].astype(np.float16),
                         A=np.ascontiguousarray(th[1:].T).astype(np.float16),
                         lv=Ln.astype(np.float16),
                         pre=[(t[0].astype(np.float16),
                               np.ascontiguousarray(t[1:].T).astype(np.float16))
                              for t in ths])
        codes_cd[h] = c.astype(np.uint8)
        codes_near[h] = cn.astype(np.uint8)
        th_final[h] = th.copy()
        ln_final[h] = Ln.copy()
        e = np.linalg.norm(vhat_of(th, U) - V, axis=1) / np.sqrt(NQ)
        print(f"  kv{h} {VBITS[h]}bit  recon {100*e.mean():.3f}%  "
              f"cond(A) {np.linalg.cond(th[1:]):6.2f}  "
              f"|A-I|/|A| {np.linalg.norm(th[1:]-np.eye(NQ))/np.linalg.norm(th[1:]):.3f}  "
              f"[{time.time()-t0:.0f}s]", flush=True)
        del V, Wq, O, nrm, Y, L, Ln, c, cn, U, th, tk, s
        import gc
        gc.collect()

    # ---- serialise, then decode only from the bytes
    blob, offs = build_container(tables, codes_cd, pr.nmax)
    path = os.path.join(args.out, f"{args.tag}-16k-l5.bin")
    with open(path, "wb") as fh:
        fh.write(blob)
    Vs, info = decode_container(blob)
    codes_bytes = sum(i["codes_bytes"] for i in info)
    side_bytes = sum(i["side_bytes"] for i in info)
    # A (128x128 f16) + b (128 f16) per head: the final pair is read by the reduce
    # once per layer per token, the NPRE replay pairs by the append.  Both are
    # layer weights, not per-key bytes; only the level table is per-key.
    dec_bytes = NKV * (256 + 128 * 128 * 2)
    pre_bytes = NKV * NPRE * (256 + 128 * 128 * 2)
    lvl_bytes = side_bytes - dec_bytes - pre_bytes
    nk = pr.nmax
    print(f"\ncontainer {path}  {len(blob)} B = {codes_bytes} codes + {lvl_bytes} level "
          f"tables + {dec_bytes} decode (A,b) + {pre_bytes} replay decoders + "
          f"{NKV*16} record headers + {HDR} file header  [{time.time()-t0:.0f}s]", flush=True)
    print(f"  KV bytes: codes {codes_bytes/(nk*NKV):.6f} + levels {lvl_bytes/(nk*NKV):.6f} "
          f"= {(codes_bytes+lvl_bytes)/(nk*NKV):.6f} B/key/head at {nk} keys; "
          f"at 500,114 keys {codes_bytes/(nk*NKV) + lvl_bytes/(500114*NKV):.6f} B/key/head",
          flush=True)
    print(f"  decode side {dec_bytes/NKV/1024:.1f} KiB/head read by the reduce"
          f" = {dec_bytes*72/1e6:.2f} MB/token; replay {pre_bytes/NKV/1024:.1f} KiB/head"
          f" read by the append = {pre_bytes*72/1e6:.2f} MB/token", flush=True)
    print(f"  whole blob {len(blob)/(nk*NKV):.6f} B/key/head at {nk} keys"
          f" (all tables included, for reference only)", flush=True)

    # round-trip gate on the codes themselves
    bad = 0
    for h in range(NKV):
        if not np.array_equal(info[h]["codes"], codes_cd[h]):
            bad += 1
    print(f"  code round-trip: {NKV-bad}/8 heads bit-exact", flush=True)
    assert bad == 0

    # ---- metrics: V-only (K exact) and joint (K q4 blk32), even/odd/all
    Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
    rows = []

    def run(tag, Vs, kb, vb, note=""):
        for arm, K in (("V-only", pr.K), ("joint", Kq4)):
            e, cc = pr.err(K, Vs)
            o = {}
            for nm, mask in (("all", np.ones(pr.nt, bool)), ("even", even), ("odd", odd)):
                o[nm] = pct(e[mask].ravel())
            s = o["odd"]
            print(f"  {tag:<22} {arm:<6} odd {s['mean']:7.3f}%  cos {np.mean(cc[odd]):.6f}  "
                  f"p90 {s['p90']:6.2f}  p99 {s['p99']:6.2f}  worst {s['worst']:6.2f}  "
                  f"| all {o['all']['mean']:6.3f}  even {o['even']['mean']:6.3f}",
                  flush=True)
            rows.append(dict(tag=tag, arm=arm, kb=kb, vb=vb,
                             odd=s, all=o["all"], even=o["even"],
                             cos=float(np.mean(cc[odd])), note=note))
            print()

    print("\n== V-only and joint, fit on 48 even, test on 48 odd (1152 rows) ==")
    run("V40 round-trip", Vs, 72.0, (codes_bytes + lvl_bytes) / (nk * NKV),
        "decoded from the .bin; K q4 = 72 B; V bytes = codes + level table")
    if not args.quick:
        VsN, _ = decode_container(build_container(tables, codes_near, pr.nmax)[0])
        run("V40 nearest (append)", VsN, 72.0, (codes_bytes + lvl_bytes) / (nk * NKV),
            "same tables, nearest-level codes = what the append kernel writes")
        # Append path: per-row CD from the nearest init against the final tables.
        # encode_cd is row-separable, so this is exactly what v40_append.comp
        # does for a new key (1 and 6 sweeps = the kernel's sweep count).
        for ns, tag in ((6, "cd6"),):
            c1 = {h: encode_cd(pr.V[h].astype(np.float64), th_final[h], codes_near[h],
                               ln_final[h], ns).astype(np.uint8) for h in range(NKV)}
            Vs1, _ = decode_container(build_container(tables, c1, pr.nmax)[0])
            run(f"V40 {tag} (append)", Vs1, 72.0, (codes_bytes + lvl_bytes) / (nk * NKV),
                f"nearest init + {ns} CD sweeps, final tables")

    # ---- gates (odd split, the brief's terms)
    kv_b16 = codes_bytes / (nk * NKV) + lvl_bytes / (nk * NKV)
    kv_b500 = codes_bytes / (nk * NKV) + lvl_bytes / (500114 * NKV)
    g = {"V-only <= 3.4 (all-96)": (rows[0]["all"]["mean"], 3.4),
         "joint mean <= 6.2": (rows[1]["odd"]["mean"], 6.2),
         "joint p99 <= 21.2": (rows[1]["odd"]["p99"], 21.2),
         "joint worst <= 41.8": (rows[1]["odd"]["worst"], 41.8),
         "bytes <= 40.063 @500K": (kv_b500, 40.063)}
    print("== gates (odd split; V-only on all 96 as the brief quotes it) ==")
    ok = True
    for k, (v, lim) in g.items():
        p = v <= lim
        ok &= p
        print(f"  {k:<28} {v:8.4f}  {'PASS' if p else 'FAIL'}  (margin {lim-v:+.4f})")
    print(f"  bytes @16K (info) {kv_b16:8.4f}  vs 40.063 (table amortised over 32x fewer keys)")
    print(f"  ALL {'PASS' if ok else 'FAIL'}")

    # ---- csv + json
    csv = os.path.join(args.out, f"{args.tag}_pack.csv")
    with open(csv, "w") as fh:
        fh.write("tag,arm,k_bytes,v_bytes,split,mean,cos,p90,p99,worst,note\n")
        for r in rows:
            for nm in ("odd", "even", "all"):
                s = r[nm]
                fh.write("{},{},{:.3f},{:.4f},{},{:.5f},{:.7f},{:.5f},{:.5f},{:.5f},{}\n".format(
                    r["tag"], r["arm"], r["kb"], r["vb"], nm, s["mean"], r["cos"],
                    s["p90"], s["p99"], s["worst"], r["note"]))
    with open(os.path.join(args.out, f"{args.tag}_pack.json"), "w") as fh:
        json.dump(dict(alloc=ALLOC, bits=VBITS, n_keys=pr.nmax, nt=pr.nt,
                       rounds=args.rounds, sweeps=args.sweeps,
                       bytes_total=len(blob), codes_bytes=codes_bytes,
                       level_bytes=lvl_bytes, decode_bytes=dec_bytes,
                       kv_bytes_per_key_head_16k=kv_b16,
                       kv_bytes_per_key_head_500k=kv_b500,
                       rows=rows, gates={k: [v, lim, bool(v <= lim)] for k, (v, lim) in g.items()}),
                      fh, indent=1)
    print(f"\nwrote {csv}  total {time.time()-t0:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
