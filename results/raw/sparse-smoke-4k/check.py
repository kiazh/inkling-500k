import struct, math, sys, collections

d = 'results/raw/sparse-smoke-4k/dump/'
q = struct.unpack('<%df' % (128*24*3), open(d+'q.bin','rb').read())
kb = open(d+'k.bin','rb').read()
bias = struct.unpack('<%df' % (1025*24*3), open(d+'bias.bin','rb').read())
idx = struct.unpack('<%di' % (4096*3), open(d+'index.bin','rb').read())
mask = struct.unpack('<%de' % (4096*3), open(d+'mask.bin','rb').read())
NT = 3
NQ = 4096
t = 2
valid = [j for j in range(NQ) if math.isfinite(mask[j + NQ*t])]
print('valid', len(valid), 'first', valid[0], 'last', valid[-1])
print('idx range last q', min(idx[j+NQ*t] for j in valid), max(idx[j+NQ*t] for j in valid))
print('mask sample', mask[valid[-1]+NQ*t], mask[valid[-1]+1+NQ*t])

def half(off):
    return struct.unpack_from('<e', kb, off)[0]

def kdot(h, key, qh):
    base = (h*NQ + key)*72
    s = 0.0
    for b in range(4):
        off = base + b*18
        dd = half(off)
        for j in range(16):
            byte = kb[off+2+j]
            v0 = ((byte & 0xF) - 8) * dd
            v1 = ((byte >> 4) - 8) * dd
            s += v0*qh[b*32 + 2*j] + v1*qh[b*32 + 2*j+1]
    return s

scale = 0.0883883461
for head in [0,1,2,3,12,23]:
    kv = head//3
    qh = q[128*head + 128*24*t : 128*head+128 + 128*24*t]
    scores = []
    for j in valid:
        s = scale*kdot(kv, j, qh) + bias[idx[j+NQ*t] + 1025*(head + 24*t)]
        scores.append((s,j))
    scores.sort(reverse=True)
    m = scores[0][0]
    w = [math.exp(s-m) for s,_ in scores]
    tot = sum(w)
    acc = 0
    out = {}
    for frac in [0.01,0.05,0.1,0.25,0.5]:
        kk = int(len(scores)*frac)
        out[frac] = sum(w[:kk])/tot
    # page oracle mass, page 64, last partial
    pages = collections.defaultdict(float)
    for (s,j),ww in zip(scores,w):
        pages[j//64] += ww
    top = sorted(pages.items(), key=lambda x:-x[1])
    npg = len(pages)
    pg = {}
    for frac in [0.25,0.5]:
        np_ = max(1,int(npg*frac))
        pg[frac] = sum(v for _,v in top[:np_])/tot
    print('head',head,'topmass', {k:round(v,4) for k,v in out.items()}, 'pagems', {k:round(v,4) for k,v in pg.items()}, 'top score', round(scores[0][0],2), 'range', round(scores[0][0]-scores[-1][0],2))
