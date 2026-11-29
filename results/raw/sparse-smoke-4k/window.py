import struct, math

d = 'results/raw/sparse-smoke-4k/dump/'
q = struct.unpack('<%df' % (128*24*3), open(d+'q.bin','rb').read())
kb = open(d+'k.bin','rb').read()
bias = struct.unpack('<%df' % (1025*24*3), open(d+'bias.bin','rb').read())
idx = struct.unpack('<%di' % (4096*3), open(d+'index.bin','rb').read())
mask = struct.unpack('<%de' % (4096*3), open(d+'mask.bin','rb').read())
NQ=4096; nt=3

def half(off): return struct.unpack_from('<e', kb, off)[0]
def kdot(h,key,qh):
    base=(h*NQ+key)*72; s=0.0
    for b in range(4):
        off=base+b*18; dd=half(off)
        for j in range(16):
            byte=kb[off+2+j]
            s += (((byte&0xF)-8)*dd)*qh[b*32+2*j] + (((byte>>4)-8)*dd)*qh[b*32+2*j+1]
    return s
scale=0.0883883461
for t in range(nt):
    valid=[j for j in range(NQ) if math.isfinite(mask[j+NQ*t])]
    n=len(valid)
    print('query',t,'n',n)
    for head in range(0,24,3):
        kv=head//3
        qh=q[128*head+128*24*t:128*head+128+128*24*t]
        ss=[]
        for j in valid:
            ss.append(scale*kdot(kv,j,qh)+bias[idx[j+NQ*t]+1025*(head+24*t)])
        m=max(ss); w=[math.exp(x-m) for x in ss]; tot=sum(w)
        out=[]
        for W in [256,1024,4096]:
            lo=max(0,n-W)
            out.append(round(sum(w[lo:])/tot,3))
        # head of mass distribution: top 10 keys
        sw=sorted(w,reverse=True)
        out.append(round(sum(sw[:10])/tot,3))
        print(' head %2d win256/1024/4096/top10'%head, out)
