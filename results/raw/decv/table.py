import numpy as np, os, sys

PART = r"C:\Users\kiash\inkling-500k\results\raw\decv\decv_partial.npz"
z = np.load(PART)
h = int(z["h"])
nt = z["denseW.1_f16__vonly"].shape[0]
even = (np.arange(nt) % 2) == 0
odd = ~even

def pct(e):
    s = np.sort(np.asarray(e).ravel()); n = len(s)
    return (100*s.mean(), 100*s[int(round((n-1)*.90))],
            100*s[int(round((n-1)*.99))], 100*s[-1])

names = sorted({k.rsplit("__", 1)[0] for k in z.files if "__" in k})
keys = ("vonly", "k72", "k80")
print(f"heads done: {h}  rows/head: {nt*3}  odd rows: {int(odd.sum())*3*h}")
print(f"{'arm':<18} {'eval':<6} {'mean':>7} {'p90':>7} {'p99':>7} {'worst':>7}")
for nm in names:
    for k in keys:
        e = z[nm + "__" + k]
        m, p90, p99, w = pct(e[odd])
        print(f"{nm:<18} {k:<6} {m:7.3f} {p90:7.2f} {p99:7.2f} {w:7.2f}")
    print()
# per-head V-only for the two best arms
for nm in ("denseW.1_f16", "q72W.03_f16", "q72W.1_f16", "perkey_f16"):
    if nm + "__vonly" not in z:
        continue
    e = z[nm + "__vonly"]
    print(nm, "per-head V-only:", " ".join(f"{100*e[:,3*j:3*j+3].mean():.2f}" for j in range(8)))
