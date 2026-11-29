import struct, math
def load(p):
    b=open(p,'rb').read(); return list(struct.unpack('<%df'%(len(b)//4), b))
ref=load(r'results\raw\m11\final_norm_ref.bin')
got=load(r'results\raw\m17\m17-dump\final_norm.bin')
d=[a-b for a,b in zip(got,ref)]
dot=sum(a*b for a,b in zip(got,ref)); na=math.sqrt(sum(a*a for a in got)); nb=math.sqrt(sum(b*b for b in ref))
print('m17 final_norm: max_abs=%.4e rel=%.4e cos=%.9f' % (max(abs(x) for x in d), math.sqrt(sum(x*x for x in d)/sum(b*b for b in ref)), dot/(na*nb)))
