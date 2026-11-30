import random
random.seed(1)
lines=["# serve-500k route trace: token visit layer pass expert0..expert7","# checkpoint test ctx 16 sampler temp 0.6 top_p 1 decode 8"]
T=8
for t in range(T):
    lines.append(f"# t {t} q 0 step {t+3} pos {t+3} np 3")
    for vi in range(48):
        layer=vi%24
        ids=sorted(random.sample(range(128),8))
        lines.append(f"{t} {vi} {layer} 0 "+" ".join(map(str,ids)))
open("results/raw/expert-pin/synthetic.trace","w",newline="\n").write("\n".join(lines)+"\n")
