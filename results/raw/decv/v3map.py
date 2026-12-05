import struct, numpy as np
R = r"C:\Users\kiash\inkling-500k\results\raw\prefill-chain"; TAG="v3s32"
def q4_dec(row):
    out=np.empty(128,np.float32)
    for blk in range(4):
        d=np.frombuffer(row[blk*20:blk*20+2],dtype="<f2")[0].astype(np.float32)
        q=np.frombuffer(row[blk*20+2:blk*20+18],dtype=np.uint8)
        out[blk*32:blk*32+16]=d*((q&15).astype(np.float32)-8)
        out[blk*32+16:blk*32+32]=d*((q>>4).astype(np.float32)-8)
    return out
cap=open(f"{R}\\v3-{TAG}-s05.f32","rb").read()
nkv,nk,maxk=[struct.unpack_from("<I",cap,o)[0] for o in (12,16,20)]
body=np.frombuffer(cap,np.float32,count=nkv*nk*128,offset=40).reshape(nkv,nk,128)
ck=open(f"{R}\\kv48-{TAG}-s05.bin","rb").read(); p=ck[32:]; p=p[:len(p)-79872]; kv=len(p)//2; V=p[kv:]
maxk2=kv//640
rows=[0,1,100,16383,16384,20000]
q={j:q4_dec(V[(0*maxk2+j)*80:(0*maxk2+j+1)*80]) for j in rows}
print("maxk2",maxk2)
print("cap_row \\ q4_row", rows)
for i in rows:
    line=[]
    for j in rows:
        c=float(np.dot(body[0,i],q[j])/(np.linalg.norm(body[0,i])*np.linalg.norm(q[j])+1e-9))
        line.append(f"{c:6.3f}")
    print(f"{i:6d}  " + " ".join(line))
# direct rel err cap[i] vs q4[i]
for i in rows:
    d=np.linalg.norm(body[0,i]-q[i])/np.linalg.norm(q[i])
    print(f"  row {i}: |cap-q4|/|q4| {100*d:.1f}%  |cap| {np.linalg.norm(body[0,i]):.2f} |q4| {np.linalg.norm(q[i]):.2f}")
