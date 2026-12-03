import os, sys, struct, numpy as np
ROOT = r"C:\Users\kiash\inkling-500k"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from kwriter_probe import Probe, pct, NKV, NQ  # noqa

DUMP = os.path.join(ROOT, r"results\raw\kv16-16k\dump")
K9 = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, r"..\inkling-500k-wt\k9\results\raw\k9-ckpt-u32-all\k9-q16d3-k9-s05.k9")
Q4 = os.path.join(ROOT, r"results\raw\prefill-chain\kv48-q16d3-s05.bin")
HD = 128
VB = [3,3,2,3,3,2,2,2]
VOFF = [0]
for b in VB[:-1]: VOFF.append(VOFF[-1] + b*16)

pr = Probe(DUMP)
nmax = pr.nmax
print("probe dump nmax", nmax, "nt", pr.nt, flush=True)

def q4_dec(row):
    out = np.empty(HD, np.float32)
    for b in range(4):
        d = np.frombuffer(row[b*20:b*20+2], dtype="<f2")[0].astype(np.float32)
        q = np.frombuffer(row[b*20+2:b*20+18], dtype=np.uint8)
        out[b*32:b*32+16] = d * ((q & 15).astype(np.float32) - 8)
        out[b*32+16:b*32+32] = d * ((q >> 4).astype(np.float32) - 8)
    return out

q4 = open(Q4, "rb").read(); payload = q4[32:]
hist = 12288 + 12288 + 27648 + 27648
if (len(payload) - hist) % (2*NKV*80) == 0:
    kv = (len(payload) - hist)//2
else:
    kv = len(payload)//2
maxk = kv//(NKV*80)
Kq = np.empty((NKV, nmax, HD), np.float32); Vq = np.empty((NKV, nmax, HD), np.float32)
for h in range(NKV):
    for t in range(nmax):
        Kq[h,t] = q4_dec(payload[(h*maxk+t)*80:(h*maxk+t+1)*80])
        Vq[h,t] = q4_dec(payload[kv+(h*maxk+t)*80:kv+(h*maxk+t+1)*80])

b = open(K9, "rb").read()
assert b[:4] in (b"K9C1", b"K9C2"), b[:4]
n = struct.unpack_from("<I", b, 8)[0]; off = 20
geom = np.frombuffer(b, dtype=np.uint32, count=NKV*HD, offset=off).copy(); off += NKV*HD*4
P = np.frombuffer(b, dtype=np.float16, count=NKV*HD*HD, offset=off).astype(np.float32).reshape(NKV,HD,HD); off += NKV*HD*HD*2
levels=[]; lvoff=[]; acc=0
for h in range(NKV):
    ln=struct.unpack_from("<I",b,off)[0]; off+=4
    levels.append(np.frombuffer(b,dtype=np.float16,count=ln,offset=off).astype(np.float32)); off+=ln*2
    lvoff.append(acc); acc+=ln
codes=np.frombuffer(b,dtype=np.uint8,count=n*384,offset=off).copy(); off+=n*384
signs=np.frombuffer(b,dtype=np.uint8,count=n*64,offset=off).copy(); off+=n*64
norms=np.frombuffer(b,dtype=np.uint8,count=n*8,offset=off).copy(); off+=n*8
nscale=np.frombuffer(b,dtype=np.float32,count=NKV,offset=off).copy(); off+=NKV*4
U=[]; S=[]; SQ=[]; top=[]
if b[:4]==b"K9C2":
    for h in range(NKV):
        nt=struct.unpack_from("<I",b,off)[0]; off+=4
        U.append(np.frombuffer(b,dtype=np.float16,count=HD*nt,offset=off).astype(np.float32).reshape(HD,nt)); off+=HD*nt*2
        S.append(np.frombuffer(b,dtype=np.float16,count=1024,offset=off).astype(np.float32).reshape(32,32)); off+=1024*2
        SQ.append(np.frombuffer(b,dtype=np.float16,count=128,offset=off).astype(np.float32).reshape(32,4)); off+=128*2
else:
    for h in range(NKV):
        ln=struct.unpack_from("<I",b,off)[0]; off+=4
        top.append(np.frombuffer(b,dtype=np.uint32,count=ln,offset=off).astype(np.int64)); off+=ln*4
        S.append(np.frombuffer(b,dtype=np.float16,count=1024,offset=off).astype(np.float32).reshape(32,32)); off+=1024*2
        SQ.append(np.frombuffer(b,dtype=np.float16,count=128,offset=off).astype(np.float32).reshape(32,4)); off+=128*2
vlev=[]; vdec=[]; vbias=[]
for h in range(NKV):
    vlev.append(np.frombuffer(b,dtype=np.float16,count=HD*8,offset=off).astype(np.float32).reshape(HD,8)); off+=HD*8*2
    vdec.append(np.frombuffer(b,dtype=np.float16,count=HD*HD,offset=off).astype(np.float32).reshape(HD,HD)); off+=HD*HD*2
    vbias.append(np.frombuffer(b,dtype=np.float32,count=HD,offset=off).copy()); off+=HD*4
vcodes=np.frombuffer(b,dtype=np.uint8,count=n*320,offset=off).copy()

K9a=[]; V9a=[]
for h in range(NKV):
    kh=np.empty((nmax,HD),np.float32)
    g=geom[h*HD:(h+1)*HD]; bo=(g&0xFFF).astype(np.int64); bb=((g>>12)&7).astype(np.int64); lv=(g>>17).astype(np.int64)
    bits=np.unpackbits(codes.reshape(n,384),axis=1,bitorder="little")[:nmax]
    for c in range(HD):
        if bb[c]==0:
            kh[:,c]=levels[h][lv[c]]
        else:
            v=np.zeros(nmax,np.int32)
            for j in range(int(bb[c])):
                v |= bits[:,bo[c]+j].astype(np.int32) << j
            kh[:,c]=levels[h][lv[c]+v]
    sb=signs.reshape(n,8,8)[:nmax,h]
    y2=np.empty((nmax,32),np.float32)
    for k in range(32):
        y2[:,k]=SQ[h][k][(sb[:,k//4]>>(2*(k%4)))&3]
    nd=norms.reshape(n,8)[:nmax,h].astype(np.float32)/255.0*nscale[h]
    yv=(y2 @ S[h]) * nd[:,None]
    if b[:4]==b"K9C2":
        kh += yv @ U[h].T
    else:
        for k in range(32): kh[:,top[h][k]] += yv[:,k]
    K9a.append(kh @ P[h])
    u=np.empty((nmax,HD),np.float32)
    vbits=np.unpackbits(vcodes.reshape(n,320),axis=1,bitorder="little")[:nmax]
    for d in range(HD):
        base=VOFF[h]*8 + d*VB[h]
        v=np.zeros(nmax,np.int32)
        for j in range(VB[h]):
            v |= vbits[:,base+j].astype(np.int32) << j
        u[:,d]=vlev[h][d][v]
    V9a.append(u @ vdec[h].T + vbias[h])

even=(np.arange(pr.nt)%2)==0; odd=~even
def show(tag, Kl, Vl):
    e,c = pr.err(Kl, Vl)
    out=pct(e[odd].ravel())
    print(f"{tag:<28} odd mean {out['mean']:7.3f}% p90 {out['p90']:7.3f} p99 {out['p99']:7.3f} worst {out['worst']:7.3f} cos {np.mean(c[odd]):.6f}")
show("K only q4 source", Kq, None)
show("K only K9 pack", K9a, None)
show("q4 source (vs f16 dense)", Kq, Vq)
show(("K9C2 U32" if b[:4]==b"K9C2" else "K9C1") + " (vs f16 dense)", K9a, V9a)
