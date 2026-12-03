import collections
trace = "results/raw/expert-pin/baseline-sampled.trace"
eb = [1907712,1907712,1907712,1907712,1907712,2903040,1907712,2239488,2903040,3068928,2405376,3068928,2239488,2239488,2239488,2405376,2571264,3068928,2903040,3234816,2571264,2571264,2405376,2571264]
tok = collections.defaultdict(dict)
for ln in open(trace):
    if ln.startswith("#"): continue
    p = ln.split()
    if len(p) != 12: continue
    t,v,l,pa = map(int,p[:4])
    tok[t][v] = (l, frozenset(map(int,p[4:])))
tokens = sorted(tok)
n_vis = 48
def group_bytes(ts):
    cur = uni = 0
    per_visit = []
    for v in range(n_vis):
        u = set()
        for t in ts: u |= tok[t][v][1]
        l = tok[ts[0]][v][0]
        cur += 4*8*eb[l]
        uni += len(u)*eb[l]
        per_visit.append((l, len(u)))
    return cur, uni, per_visit
# first 4-token group
c,u,pv = group_bytes(tokens[:4])
print("first group: current %.3f GB, union %.3f GB, per-visit dist %s" % (c/1e9,u/1e9,[n for _,n in pv]))
# mean over all non-overlapping groups of 4
cs=[]; us=[]; ds=[]
for i in range(0, len(tokens)-3, 4):
    c,u,pv = group_bytes(tokens[i:i+4])
    cs.append(c); us.append(u); ds += [n for _,n in pv]
n=len(cs)
print("mean over %d groups: current %.3f GB, union %.3f GB, ratio %.3f, dist mean %.2f" % (n, sum(cs)/n/1e9, sum(us)/n/1e9, sum(us)/sum(cs), sum(ds)/len(ds)))
print("per-visit dispatch: current 28, union 6")
print("pass dispatch today 3560 (M exact4b.log:358); union saves %d -> %d" % (48*22, 3560-48*22))
