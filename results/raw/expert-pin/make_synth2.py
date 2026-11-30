import random
random.seed(2)
lines=["# serve-500k route trace: token visit layer pass expert0..expert7","# checkpoint test ctx 16 sampler temp 0.6 top_p 1 decode 8"]
T=24
for t in range(T):
    q=t//12
    lines.append(f"# t {t} q {q} step {t%12} pos {t} np 1")
    for vi in range(48):
        layer=vi%24
        hot=random.sample(range(64),8)
        ids=sorted(hot if random.random()<0.8 else random.sample(range(128),8))
        lines.append(f"{t} {vi} {layer} 0 "+" ".join(map(str,ids)))
open("results/raw/expert-pin/synthetic2.trace","w",newline="\n").write("\n".join(lines)+"\n")
