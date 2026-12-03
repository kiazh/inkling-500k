import re, sys
def strip_diag(s):
    out=[]; skip=0
    for ln in s.splitlines():
        t=ln.strip()
        if t.startswith("#ifdef DIAG_"): skip+=1; continue
        if skip:
            if t.startswith("#ifdef"): skip+=1
            elif t.startswith("#endif"): skip-=1
            continue
        out.append(ln)
    return "\n".join(out)
def grab(txt,name):
    m=re.search(r"(?:float|uint|int|void)\s+"+name+r"\s*\([^)]*\)\s*\{",txt)
    if not m: return None
    i=m.end()-1; d=0
    for j in range(i,len(txt)):
        if txt[j]=="{": d+=1
        elif txt[j]=="}":
            d-=1
            if d==0: return re.sub(r"\s+"," ",strip_diag(txt[m.start():j+1])).strip()
    return None
r4=open("rust-engine/shaders/spec_gu_r4.comp").read()
i16=r4.index("#if GU_T == 16"); i17=r4.index("#elif GU_T == 17"); i19=r4.index("#else // GU_T == 19")
seg16=r4[i16:i17]; seg17=r4[i17:i19]
j22=seg17.index("#else\nvoid group2"); s17=seg17[:j22]; s22=seg17[j22:]
ref16=open("rust-engine/shaders/iq2xxs_gemv_shape.comp").read()
ref17=open("rust-engine/shaders/iq2xs_gemv_dyn_fast.comp").read()
ref22=open("rust-engine/shaders/iq2s_gemv_dyn_fast.comp").read()
ref19=open("rust-engine/shaders/iq1s_gemv_dyn_fast.comp").read()
ref40=open("rust-engine/shaders/nvfp4_gemv_dyn_fast2.comp").read()
checks=[
 ("gu16 madd8",grab(seg16,"madd8"),grab(ref16,"madd8")),
 ("gu16 group2",grab(seg16,"group2"),grab(ref16,"group2")),
 ("gu17 madd8",grab(seg17,"madd8"),grab(ref17,"madd8")),
 ("gu17 group2",grab(s17,"group2"),grab(ref17,"group2")),
 ("gu22 madd8",grab(seg17,"madd8"),grab(ref22,"madd8")),
 ("gu22 group2",grab(s22,"group2"),grab(ref22,"group2")),
 ("gu19 dot8",grab(r4[i19:],"dot8"),grab(ref19,"dot8")),
 ("gu19 sum8",grab(r4[i19:],"sum8"),grab(ref19,"sum8")),
 ("dn40 ue4m3",grab(open("rust-engine/shaders/spec_dn_r4.comp").read(),"ue4m3"),grab(ref40,"ue4m3")),
 ("dn40 byte_at",grab(open("rust-engine/shaders/spec_dn_r4.comp").read(),"byte_at"),grab(ref40,"byte_at")),
 ("dn40 kv",grab(open("rust-engine/shaders/spec_dn_r4.comp").read(),"kv"),grab(ref40,"kv")),
]
bad=0
for tag,a,b in checks:
    ok=a is not None and a==b
    print(f"{tag}: {'IDENTICAL (DIAG_* probes excluded)' if ok else 'DIFFERS'}")
    bad += 0 if ok else 1
print("RESULT:", "PASS" if bad==0 else "FAIL")
sys.exit(0 if bad==0 else 1)
