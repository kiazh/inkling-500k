import struct, math, sys
def load(p):
    b=open(p,'rb').read(); return list(struct.unpack('<%df'%(len(b)//4), b))
ref=load(r'results\raw\m11\final_norm_ref.bin')
for tag in ['baseline','fused1','fused2']:
    try: got=load(rf'results\raw\m14\{tag}\final_norm.bin')
    except FileNotFoundError: print(tag,'missing'); continue
    d=[a-b for a,b in zip(got,ref)]
    ma=max(abs(x) for x in d)
    dot=sum(a*b for a,b in zip(got,ref)); na=math.sqrt(sum(a*a for a in got)); nb=math.sqrt(sum(b*b for b in ref))
    cos=dot/(na*nb)
    rel=math.sqrt(sum(x*x for x in d)/sum(b*b for b in ref))
    print(f'{tag}: max_abs={ma:.4e} rel={rel:.4e} cos={cos:.9f}')
# layer23
ref23=load(r'results\raw\m11\layer23.bin')
for tag in ['baseline','fused2']:
    try: got=load(rf'results\raw\m14\{tag}\layer23.bin')
    except FileNotFoundError: continue
    d=[a-b for a,b in zip(got,ref23)]
    print(f'{tag} layer23: max_abs={max(abs(x) for x in d):.4e}')
