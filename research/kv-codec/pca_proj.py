"""PCA rank-r projection, one side/rank per process (memory ceiling)."""
import os, sys
import numpy as np
from common import Dump, OUT, report, fmt, NKV

side = sys.argv[1]; r = int(sys.argv[2])
d = Dump(); outs = np.load(os.path.join(OUT, "refs.npz"))["out"]
X = d.K if side == "K" else d.V
errs = []
for h in range(NKV):
    mu = X[h].mean(0)
    Xc = np.asarray(X[h]) - mu
    C = (Xc.T @ Xc) / Xc.shape[0]
    ev, V = np.linalg.eigh(C)
    B = V[:, ::-1][:, :r]
    Xp = (Xc @ B) @ B.T + mu
    Kh = Xp if side == "K" else d.K[h]
    Vh = Xp if side == "V" else d.V[h]
    errs.append(d.eval_head(outs, h, Kh, Vh))
    del Xc, Xp
e = np.concatenate(errs)
rp = report(e, f"pca-{side} r{r}")
print(fmt(rp) + f"  coef {r/2:.0f} B")
