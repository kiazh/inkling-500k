import struct, math, numpy as np, sys

K9 = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\kiash\inkling-500k-wt\k9\results\raw\k9-ckpt-q16d3\k9-q16d3-k9-s05.k9"
Q4 = r"C:\Users\kiash\inkling-500k\results\raw\prefill-chain\kv48-q16d3-s05.bin"
QD = r"C:\Users\kiash\inkling-500k\results\raw\sel-fit\qdump-16k-q16d1.bin"
NKV, HD = 8, 128
VOFF = [0]
VB = [3,3,2,3,3,2,2,2]
for b in VB[:-1]: VOFF.append(VOFF[-1] + b*16)

def f16(x):
    return np.frombuffer(np.uint16(x).tobytes(), dtype=np.float16).astype(np.float32)

b = open(K9,'rb').read()
if b[:4] != b"K9C2":
    raise SystemExit("attn_err expects K9C2 (U sketch); got " + repr(b[:4]))
n = struct.unpack_from('<I', b, 8)[0]
off = 20
geom = np.frombuffer(b, dtype=np.uint32, count=NKV*HD, offset=off).copy(); off += NKV*HD*4
P = np.frombuffer(b, dtype=np.float16, count=NKV*HD*HD, offset=off).astype(np.float32).reshape(NKV,HD,HD); off += NKV*HD*HD*2
levels=[]; lvoff=[]; acc=0
for h in range(NKV):
    ln = struct.unpack_from('<I',b,off)[0]; off+=4
    levels.append(np.frombuffer(b,dtype=np.float16,count=ln,offset=off).astype(np.float32)); off+=ln*2
    lvoff.append(acc); acc+=ln
codes = np.frombuffer(b,dtype=np.uint8,count=n*384,offset=off).copy(); off+=n*384
signs = np.frombuffer(b,dtype=np.uint8,count=n*64,offset=off).copy(); off+=n*64
norms = np.frombuffer(b,dtype=np.uint8,count=n*8,offset=off).copy(); off+=n*8
nscale = np.frombuffer(b,dtype=np.float32,count=NKV,offset=off).copy(); off+=NKV*4
U=[]; S=[]; SQ=[]
for h in range(NKV):
    nt = struct.unpack_from('<I',b,off)[0]; off+=4
    U.append(np.frombuffer(b,dtype=np.float16,count=HD*nt,offset=off).astype(np.float32).reshape(HD,nt)); off+=HD*nt*2
    S.append(np.frombuffer(b,dtype=np.float16,count=1024,offset=off).astype(np.float32).reshape(32,32)); off+=1024*2
    SQ.append(np.frombuffer(b,dtype=np.float16,count=128,offset=off).astype(np.float32).reshape(32,4)); off+=128*2
vlev=[]; vdec=[]; vbias=[]
for h in range(NKV):
    vlev.append(np.frombuffer(b,dtype=np.float16,count=HD*8,offset=off).astype(np.float32).reshape(HD,8)); off+=HD*8*2
    vdec.append(np.frombuffer(b,dtype=np.float16,count=HD*HD,offset=off).astype(np.float32).reshape(HD,HD)); off+=HD*HD*2
    vbias.append(np.frombuffer(b,dtype=np.float32,count=HD,offset=off).copy()); off+=HD*4
vcodes = np.frombuffer(b,dtype=np.uint8,count=n*320,offset=off).copy()

# q4 rows
q4 = open(Q4,'rb').read()
hdr = 32
maxk = (len(q4)-hdr-79872)//(2*NKV*80)
kbytes = q4[hdr:hdr+NKV*maxk*80]
vbytes = q4[hdr+NKV*maxk*80:hdr+2*NKV*maxk*80]

def q4_dec(row):
    out=np.empty(128,np.float32)
    for blk in range(4):
        d=float(f16(np.frombuffer(row[blk*20:blk*20+2],dtype=np.uint16)[0])[0])
        q=np.frombuffer(row[blk*20+2:blk*20+18],dtype=np.uint8)
        out[blk*32:blk*32+16]=d*((q&15).astype(np.float32)-8)
        out[blk*32+16:blk*32+32]=d*((q>>4).astype(np.float32)-8)
    return out

# exact K/V for all keys, per kv head
Kq=[]; Vq=[]
for h in range(NKV):
    Kq.append(np.stack([q4_dec(kbytes[(h*maxk+t)*80:(h*maxk+t+1)*80]) for t in range(16384)]))
    Vq.append(np.stack([q4_dec(vbytes[(h*maxk+t)*80:(h*maxk+t+1)*80]) for t in range(16384)]))

# K9 decode all 16384 keys per kv head
K9d=[]; V9d=[]
for h in range(NKV):
    kh=np.empty((16384,HD),np.float32); vh=np.empty((16384,HD),np.float32)
    g=geom[h*HD:(h+1)*HD]; bo=(g&0xFFF).astype(np.int64); bb=((g>>12)&7).astype(np.int64); lv=(g>>17).astype(np.int64)
    bits=np.unpackbits(codes.reshape(n,384),axis=1,bitorder='little')[:16384]
    for c in range(HD):
        if bb[c]==0:
            kh[:,c]=levels[h][lv[c]]
        else:
            v=np.zeros(16384,np.int32)
            for j in range(int(bb[c])):
                v |= bits[:,bo[c]+j].astype(np.int32) << j
            kh[:,c]=levels[h][lv[c]+v]
    # sketch
    sb=signs.reshape(n,8,8)[:16384,h]
    y2=np.empty((16384,32),np.float32)
    for k in range(32):
        y2[:,k]=SQ[h][k][(sb[:,k//4]>>(2*(k%4)))&3]
    nd=norms.reshape(n,8)[:16384,h].astype(np.float32)/255.0*nscale[h]
    yv=(y2 @ S[h]) * nd[:,None]   # [t,k] = sum_c S[c,k] y2[c] * nd
    kh += yv @ U[h].T             # delta[d] = sum_k yv[k] U[d,k]
    # back to original basis: k = P^T y (P rows are PCA channels)
    K9d.append(kh @ P[h])  # (t,c) @ P[c,d]
    # V codes
    u=np.empty((16384,HD),np.float32)
    vbits=np.unpackbits(vcodes.reshape(n,320),axis=1,bitorder='little')[:16384]
    for d in range(HD):
        base=VOFF[h]*8 + d*VB[h]
        v=np.zeros(16384,np.int32)
        for j in range(VB[h]):
            v |= vbits[:,base+j].astype(np.int32) << j
        u[:,d]=vlev[h][d][v]
    V9d.append(u @ vdec[h].T + vbias[h])  # vdec[c,d] * u[c]

# queries
qd=open(QD,'rb').read()
ns,nh,hd,nt=struct.unpack_from('<IIII',qd,8)
layers=struct.unpack_from('<%dI'%ns,qd,24)
doff=24+ns*4
Q=np.frombuffer(qd,dtype=np.float32,count=nt*ns*nh*hd,offset=doff).reshape(nt,ns,nh,hd)
slot=0  # layer 5
print('layers',layers,'nt',nt,'slot',slot,'layer',layers[slot])

idxs=np.linspace(0,nt-1,32).astype(int)
errs=[]; coss=[]
for ti in idxs:
    for h in range(NH:=24):
        kv=h//3
        q=Q[ti,slot,h]
        se=Kq[kv] @ q
        sk=K9d[kv] @ q
        se-=se.max(); we=np.exp(se); we/=we.sum()
        sk-=sk.max(); wk=np.exp(sk); wk/=wk.sum()
        oe=we @ Vq[kv]; ok=wk @ V9d[kv]
        err=np.linalg.norm(ok-oe)/max(np.linalg.norm(oe),1e-30)
        cos=np.dot(ok,oe)/max(np.linalg.norm(ok)*np.linalg.norm(oe),1e-30)
        errs.append(err*100); coss.append(cos)
errs=np.array(errs)
print('queries %d  err mean %.3f%%  p90 %.3f  p99 %.3f  worst %.3f  cos %.6f'%(
    len(errs),errs.mean(),np.percentile(errs,90),np.percentile(errs,99),errs.max(),np.mean(coss)))
np.save(r"C:\Users\kiash\inkling-500k\results\raw\k9-apply\attn_err_layer5.npy", errs)
