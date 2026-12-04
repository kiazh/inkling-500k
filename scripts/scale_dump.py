import sys, os, struct, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from gguf_splice import read_gguf

p = 'models/Inkling-2-Mini-UD-IQ2_XXS.gguf'
info = read_gguf(p)
f = open(p, 'rb')
allv = []
for e in info['infos']:
    if e['name'].endswith('exps.scale'):
        f.seek(info['data_offset'] + e['off'])
        v = np.frombuffer(f.read(128 * 4), dtype='<f4')
        allv.append((e['name'], v))
        print(f"{e['name']:40s} min={v.min():.6f} max={v.max():.6f} mean={v.mean():.6f} std={v.std():.6f}")
f.close()
a = np.concatenate([v for _, v in allv])
print(f"\nALL n={a.size} min={a.min():.6f} max={a.max():.6f} mean={a.mean():.6f} std={a.std():.6f}")
print("quantiles", np.quantile(a, [0, .01, .1, .25, .5, .75, .9, .99, 1]))
print("n != 1.0:", int((a != 1.0).sum()), " n<=0:", int((a <= 0).sum()))
