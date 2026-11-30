import sys, numpy as np, os
from common import Dump, OUT, NQ, NKV
from selector import eval_pipeline, make_pq_scorer
from eval_sketch import build, CACHE
spec=sys.argv[1]; fs=[float(x) for x in sys.argv[2:]]
kind,rspec=spec.split("-"); ns,bits=(int(x) for x in rspec.split("x"))
d=Dump(); outs=np.load(os.path.join(OUT,"refs.npz"))["out"]
alloc={kv:(ns,bits) for kv in range(NKV)}
W,Wi,sks,codes,R=build(d,alloc,kind)
mu=np.stack([np.load(os.path.join(CACHE,f"{kind}-{ns}x{bits}-kv{kv}.npz"))["mu"] for kv in range(NKV)])
fn=make_pq_scorer(d,W,Wi,mu,sks,codes,rots=R)
eval_pipeline(d,outs,fn,f"{spec}",fs=tuple(fs),tail=True,tlist=list(range(1,NQ,2)))
