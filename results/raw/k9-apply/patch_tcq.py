import sys
p = r"C:\Users\kiash\inkling-500k\scripts\kwriter_probe.py"
s = open(p, encoding="utf-8").read()
orig = s

tcq = r'''
def viterbi_tcq(x, L):
    """4-state rate-1/2 TCQ, 16 interleaved levels; x (N,T), L (T,16)."""
    N, T = x.shape
    dp = np.full((N, 4), np.inf, np.float32)
    dp[:, 0] = 0.0
    choice = np.zeros((T, N, 4, 2), np.int8)
    for ti in range(T):
        Lg = L[ti].reshape(4, 4).T          # group s = levels s, s+4, s+8, s+12
        cost = (x[:, None, None] - Lg[None, :, :]) ** 2
        cand = dp[:, :, None] + cost
        ndp = np.full((N, 4), np.inf, np.float32)
        for s in range(4):
            for c in range(4):
                ns = (s + c) & 3
                v = cand[:, s, c]
                m = v < ndp[:, ns]
                ndp[m, ns] = v[m]
                choice[ti, m, ns, 0] = s
                choice[ti, m, ns, 1] = c
        dp = ndp
    s = np.argmin(dp, axis=1)
    codes = np.zeros((N, T), np.int8)
    for ti in range(T - 1, -1, -1):
        s0 = choice[ti, np.arange(N), s, 0]
        c = choice[ti, np.arange(N), s, 1]
        codes[:, ti] = c
        s = s0
    st = np.zeros(N, np.int8)
    xh = np.empty_like(x)
    for ti in range(T):
        Lg = L[ti].reshape(4, 4).T
        c = codes[:, ti].astype(np.int64)
        xh[:, ti] = Lg[st.astype(np.int64), c]
        st = ((st + c) & 3).astype(np.int8)
    return xh, codes


def tcq_quant(Y, R, bits, even):
    """TCQ on the 2-bit coords, scalar 8-level on the 3-bit coords."""
    N = Y.shape[0]
    n = np.sqrt((Y.astype(np.float64) ** 2).mean(1))
    nf = n.astype(np.float16).astype(np.float32)
    U = Y / np.maximum(nf, 1e-30)[:, None]
    d2 = [d for d, b in enumerate(bits) if b == 2]
    d3 = [d for d, b in enumerate(bits) if b == 3]
    Uhat = np.empty_like(U)
    if d2:
        L2 = np.stack([fit_lev(U[even, d, None], 16, iters=20).ravel()
                       for d in d2]).astype(np.float32)
        xh, _ = viterbi_tcq(U[:, d2], L2)
        Uhat[:, d2] = xh
    for d in d3:
        L8 = fit_lev(U[even, d, None], 8, iters=20).ravel().astype(np.float32)
        idx = np.abs(U[:, d, None] - L8[None, :]).argmin(1)
        Uhat[:, d] = L8[idx]
    Yh = Uhat * nf[:, None]
    return (Yh @ R).astype(np.float32), nf

'''
s = s.replace("# ------------------------------------------------------------------------ arms",
              tcq + "\n# ------------------------------------------------------------------------ arms", 1)

block = r'''
        # ---- TCQ: 4-state rate-1/2, 16 interleaved levels, per-channel even-fit
        v40_path = os.path.join(args.out, "v25_33233222.npz")
        V40l = None
        if os.path.exists(v40_path):
            _v40 = np.load(v40_path)["V"].astype(np.float32)
            if _v40.shape[0] != NKV:
                _v40 = _v40.reshape(NKV, -1, NQ)
            V40l = [_v40[h] for h in range(NKV)]
        Kt = []
        for h in range(NKV):
            Y = pr.K[h] @ Rk[h].T
            Khat, _ = tcq_quant(Y, Rk[h], bitsK, even)
            Kt.append(Khat)
            del Y
        Kt_e = pr.err(Kt)
        sto = srft_report("TCQ K-only (34+2 B)", Kt_e, 36.0, even, odd, t0)

        Vt = []
        for h in range(NKV):
            Y = pr.V[h] @ Rv[h].T
            Vhat, _ = tcq_quant(Y, Rv[h], bitsV, even)
            Vt.append(Vhat)
            del Y
        Vt_e = pr.err(Kt, Vt)
        stj = srft_report("TCQ K + TCQ V (70 B)", Vt_e, 70.0, even, odd, t0)

        if os.path.exists(v40_path):
            V40_e = pr.err(Kt, V40l)
            srft_report("TCQ K + V40 (76 B)", V40_e, 36.0 + 40.063, even, odd, t0)

        print("\n  TCQ gate K-only: mean<=4.338 p99<=12.46 worst<=42.99 -> "
              f"{'PASS' if (sto['mean']<=4.338 and sto['p99']<=12.46 and sto['worst']<=42.99) else 'FAIL'}",
              flush=True)
        print("  TCQ gate joint 70 B: mean<=6.179 p99<=21.20 worst<=41.74 -> "
              f"{'PASS' if (stj['mean']<=6.179 and stj['p99']<=21.20 and stj['worst']<=41.74) else 'FAIL'}",
              flush=True)
        print("  57 B K9 reference: K-only 3.484/17.00/27.40; 97 B joint 5.501/20.36/27.34 [M, k9_pack]",
              flush=True)

'''
s = s.replace('''        Vq4 = [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Vq4_e = pr.err(Ks, Vq4)''',
              block + '''        Vq4 = [q_blk32(pr.V[h].astype(np.float64), 4).astype(np.float32) for h in range(NKV)]
        Vq4_e = pr.err(Ks, Vq4)''', 1)

open(p, "w", encoding="utf-8", newline="").write(s)
print("patched", len(orig), "->", len(s))
