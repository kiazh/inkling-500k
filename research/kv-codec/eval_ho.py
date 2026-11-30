import os, numpy as np
from common import Dump, OUT, NQ, NKV
from selector import PqSketch, eval_pipeline, make_pq_scorer
CACHE=os.path.join(OUT,"sketch")
d=Dump(); outs=np.load(os.path.join(OUT,"refs.npz"))["out"]
z=np.load(os.path.join(CACHE,"whiten-even.npz")); W,Wi=z["W"],z["Wi"]
sks=[]; codes={}; mu=[]; R={}
for kv in range(NKV):
    q=np.load(os.path.join(CACHE,f"ho-opq-8x8-kv{kv}.npz"))
    s=PqSketch(8,8); s.cent=q["cent"]; sks.append(s); codes[kv]=q["codes"]; mu.append(q["mu"]); R[kv]=q["R"]
mu=np.stack(mu)
fn=make_pq_scorer(d,W,Wi,mu,sks,codes,rots=R)
print("held-out whitening (fit even), eval odd queries")
eval_pipeline(d,outs,fn,"ho-opq8x8",fs=(0.04,0.05),tail=False,tlist=list(range(1,NQ,2)))
eval_pipeline(d,outs,fn,"ho-opq8x8+tail",fs=(0.04,0.05),tail=True,tlist=list(range(1,NQ,2)))
