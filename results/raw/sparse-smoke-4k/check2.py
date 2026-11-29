import struct, math

d = 'results/raw/sparse-smoke-4k/dump/'
q = struct.unpack('<%df' % (128*24*3), open(d+'q.bin','rb').read())
kb = open(d+'k.bin','rb').read()
bias = struct.unpack('<%df' % (1025*24*3), open(d+'bias.bin','rb').read())
idx = struct.unpack('<%di' % (4096*3), open(d+'index.bin','rb').read())
mask = struct.unpack('<%de' % (4096*3), open(d+'mask.bin','rb').read())
NQ=4096; t=2
valid=[j for j in range(NQ) if math.isfinite(mask[j+NQ*t])]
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
for head in [0,12]:
    kv=head//3
    qh=q[128*head+128*24*t:128*head+128+128*24*t]
    qk=[]; biasv=[]
    for j in valid:
        qk.append(scale*kdot(kv,j,qh))
        biasv.append(bias[idx[j+NQ*t]+1025*(head+24*t)])
    print('head',head,'qk min/max',round(min(qk),2),round(max(qk),2),'bias min/max',round(min(biasv),2),round(max(biasv),2))
    for label,ss in [('qk only',qk),('qk+bias',[a+b for a,b in zip(qk,biasv)])]:
        m=max(ss); w=[math.exp(x-m) for x in ss]; tot=sum(w)
        srt=sorted(w,reverse=True)
        need={}
        acc=0
        for i,x in enumerate(srt):
            acc+=x
            for f in [0.5,0.9,0.95]:
                if f not in need and acc/tot>=f: need[f]=i+1
        print(' ',label,'top1%%=%.4f'%(sum(srt[:max(1,len(srt)//100)])/tot),'keys for 90/95%%',need.get(0.9),need.get(0.95))
