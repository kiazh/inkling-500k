import collections
rows=[]
for line in open("results/raw/expert-pin/smoke.trace"):
    if line.startswith("#") or not line.strip(): continue
    p=line.split(); t,vi,l,ps=map(int,p[:4]); ids=list(map(int,p[4:12]))
    rows.append((t,l,ids))
# decode forwards only: token >=27-5? np=23, decode tokens step>=22
# just use all for shape
per=collections.defaultdict(collections.Counter)
for t,l,ids in rows:
    for e in ids: per[l][e]+=1
print("layer visits distinct top8 top16 top32 top64")
for l in range(24):
    c=per[l]; tot=sum(c.values()); v=sorted(c.values(),reverse=True)
    def cov(k): return sum(v[:k])/tot
    print(f"{l:2d} {tot//8:5d} {len(c):3d} {cov(8):.3f} {cov(16):.3f} {cov(32):.3f} {cov(64):.3f}")
