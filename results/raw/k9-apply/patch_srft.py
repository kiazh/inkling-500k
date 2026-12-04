import sys
p = r"C:\Users\kiash\inkling-500k\scripts\kwriter_probe.py"
s = open(p, encoding="utf-8").read()
orig = s

srft = r'''
# ---------------------------------------------------------------- SRFT arm
def srft_R(seed, n=NQ):
    """Real orthonormal SRFT: D1 * H[perm] * D2 (signed/permuted Hadamard)."""
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    H = (H / np.sqrt(n)).astype(np.float32)
    rng = np.random.default_rng(seed)
    d1 = rng.choice(np.array([-1.0, 1.0], np.float32), n)
    d2 = rng.choice(np.array([-1.0, 1.0], np.float32), n)
    perm = rng.permutation(n)
    return (d1[:, None] * H[perm, :] * d2[None, :]).astype(np.float32)


def srft_levels(nbits):
    """Fixed unit-variance Gaussian Lloyd-Max codebook (calibration-free)."""
    rng = np.random.default_rng(4242 + nbits)
    x = rng.standard_normal((200000, 1)).astype(np.float32)
    return fit_lev(x, 1 << nbits, iters=25).ravel().astype(np.float32)


def srft_quant(Y, R, bits, levels):
    """Y = P K; per-key RMS norm; fixed per-coordinate levels; back to K."""
    n = np.sqrt((Y.astype(np.float64) ** 2).mean(1))
    nf = n.astype(np.float16).astype(np.float32)
    U = Y / np.maximum(nf, 1e-30)[:, None]
    Uh = np.empty_like(U)
    for d, b in enumerate(bits):
        L = levels[int(b)]
        idx = np.abs(U[:, d, None] - L[None, :]).argmin(1)
        Uh[:, d] = L[idx]
    Yh = Uh * nf[:, None]
    return (Yh @ R).astype(np.float32), nf


def srft_report(tag, out, kb, even, odd, t0):
    e, c = out
    so = pct(e[odd].ravel())
    se = pct(e[even].ravel())
    print(f"  {tag:<36} odd {so['mean']:7.3f}%  p99 {so['p99']:6.2f}  worst {so['worst']:6.2f}  "
          f"even {se['mean']:6.3f}%  cos {np.mean(c[odd]):.6f}  {kb:6.2f} B  [{time.time()-t0:.0f}s]",
          flush=True)
    return so

'''
s = s.replace("# ------------------------------------------------------------------------ arms",
              srft + "\n# ------------------------------------------------------------------------ arms", 1)

s = s.replace('    ap.add_argument("--stage", default="arms")',
              '    ap.add_argument("--stage", default="arms")\n    ap.add_argument("--arm", default="")', 1)

early = r'''
    if args.arm == "srft":
        even = (np.arange(pr.nt) % 2) == 0
        odd = ~even
        lv2 = srft_levels(2)
        lv3 = srft_levels(3)
        levels = {2: lv2, 3: lv3}
        bitsK = np.array([3 if (d % 8) == 0 else 2 for d in range(NQ)], np.int8)
        bitsV = np.full(NQ, 2, np.int8)
        Rk = [srft_R(1000 + h) for h in range(NKV)]
        Rv = [srft_R(2000 + h) for h in range(NKV)]
        print("\n== SRFT arm (calibration-free fixed Gaussian Lloyd) ==", flush=True)
        print("  K bits 2.125 (16x3 + 112x2 = 34 B) + 2 B norm; V 2.000 (32 B) + 2 B norm; joint 70 B",
              flush=True)
        print("  levels 2-bit", np.round(lv2, 4).tolist(), " 3-bit", np.round(lv3, 4).tolist(), flush=True)

        Kq4 = [q_blk32(pr.K[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Kq4e = pr.err(Kq4)
        srft_report("q4 blk32 K control (72 B)", Kq4e, 72.0, even, odd, t0)

        Ks = []
        for h in range(NKV):
            Y = pr.K[h] @ Rk[h].T
            Khat, _ = srft_quant(Y, Rk[h], bitsK, levels)
            Ks.append(Khat)
            del Y
        Ks_e = pr.err(Ks)
        so = srft_report("SRFT K-only (34+2 B)", Ks_e, 36.0, even, odd, t0)

        Vs = []
        for h in range(NKV):
            Y = pr.V[h] @ Rv[h].T
            Vhat, _ = srft_quant(Y, Rv[h], bitsV, levels)
            Vs.append(Vhat)
            del Y
        Vs_e = pr.err(Ks, Vs)
        sj = srft_report("SRFT K + SRFT V (70 B)", Vs_e, 70.0, even, odd, t0)

        Vq4 = [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Vq4_e = pr.err(Ks, Vq4)
        srft_report("SRFT K + q4 V (108 B)", Vq4_e, 108.0, even, odd, t0)

        v40_path = os.path.join(args.out, "v25_33233222.npz")
        if os.path.exists(v40_path):
            V40 = np.load(v40_path)["V"].astype(np.float32)
            if V40.shape[0] != NKV:
                V40 = V40.reshape(NKV, -1, NQ)
            V40l = [V40[h] for h in range(NKV)]
            V40_e = pr.err(Ks, V40l)
            srft_report("SRFT K + V40 33233222 (76 B)", V40_e, 36.0 + 40.063, even, odd, t0)
        else:
            print("  V40 file missing:", v40_path, flush=True)

        # reproduce the standing 112 B control: K q4 + V40
        if os.path.exists(v40_path):
            ctrl_e = pr.err(Kq4, V40l)
            srft_report("K q4 + V40 control (112 B)", ctrl_e, 112.063, even, odd, t0)

        print("\n  gate K-only: mean<=4.338 p99<=12.46 worst<=42.99 -> "
              f"{'PASS' if (so['mean']<=4.338 and so['p99']<=12.46 and so['worst']<=42.99) else 'FAIL'}",
              flush=True)
        print("  gate joint: mean<=6.179 p99<=21.20 worst<=41.74 -> "
              f"{'PASS' if (sj['mean']<=6.179 and sj['p99']<=21.20 and sj['worst']<=41.74) else 'FAIL'}",
              flush=True)
        return 0

'''
s = s.replace('''    if args.stage == "diag":''', early + '''    if args.stage == "diag":''', 1)

open(p, "w", encoding="utf-8", newline="").write(s)
print("patched", len(orig), "->", len(s))
