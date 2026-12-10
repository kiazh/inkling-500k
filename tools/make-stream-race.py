#!/usr/bin/env python3
"""Streaming-terminals showcase GIF (Pillow only), midnight theme, card style.

    python tools/make-stream-race.py --data showcase.json --gif docs/img/showcase.gif --png docs/img/showcase.png
"""
import argparse
import json
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="showcase.json")
ap.add_argument("--gif", default="docs/img/showcase.gif")
ap.add_argument("--png", default="")
a = ap.parse_args()

D = json.load(open(a.data, encoding="utf-8"))
bad = [k for k, v in D.items() if isinstance(v, str) and "<<" in v]
if bad:
    sys.exit("Unfilled placeholders: " + ", ".join(bad))

BG, PANE, INK, MUT = (8, 11, 20), (13, 18, 31), (226, 232, 246), (104, 117, 145)
LINE, ACC, NUM = (30, 38, 58), (110, 190, 255), (160, 150, 255)
S, W, H, X, FPS = 2, 1280, 720, 64, 20


def F(names, sz):
    for p in names:
        try:
            return ImageFont.truetype(p, int(sz * S))
        except Exception:
            pass
    return ImageFont.load_default()


LT = ["C:/Windows/Fonts/segoeuisl.ttf", "C:/Windows/Fonts/segoeuil.ttf", "DejaVuSans.ttf"]
RG = ["C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf"]
SB = ["C:/Windows/Fonts/segoeuisb.ttf", "C:/Windows/Fonts/segoeuib.ttf", "DejaVuSans-Bold.ttf"]
MO = ["C:/Windows/Fonts/consola.ttf", "DejaVuSansMono.ttf"]
comma = lambda x: f"{int(x):,}"
f1 = lambda x: f"{float(x):.1f}"

b, af = float(D["before_tps"]), float(D["after_tps"])
mult = af / b
vt, vu = int(D["vram_total"]), int(D["vram_used"])

SNIP = D.get("snippet") or """def moving_average(xs, k):
    out = []
    acc = sum(xs[:k])
    out.append(acc / k)
    for i in range(k, len(xs)):
        acc += xs[i] - xs[i - k]
        out.append(acc / k)
    return out
"""
toks = re.findall(r"\n|[ ]{4}|[ ]|\w+|[^\w\s]", SNIP)
NT = len(toks)
KW = {"def", "return", "for", "in", "if", "else", "while", "import", "from", "class"}


def tcol(t):
    if t in KW:
        return ACC
    if t.isdigit():
        return NUM
    if re.match(r"\W", t):
        return MUT
    return INK


mf, hf, lf, nf = F(MO, 16), F(LT, 64), F(SB, 13), F(RG, 18)
cwid = ImageDraw.Draw(Image.new("RGB", (4, 4))).textlength("M", font=mf) / S
panes = [
    dict(x=X, tps=b, tag="BEFORE", note=D["before_label"], big=MUT),
    dict(x=W // 2 + 16, tps=af, tag="AFTER", note=D["after_label"], big=INK),
]
PW, PY, PH = W // 2 - X - 16, 250, 330
t_end = max(NT / p["tps"] for p in panes)
HOLD = 1.6

bg = Image.new("RGB", (W * S, H * S), BG)
d = ImageDraw.Draw(bg)


def Tx(dr, x, y, s_, f, col, an="ls"):
    dr.text((x * S, y * S), s_, font=f, fill=col, anchor=an)


Tx(d, X, 60, D["name"], F(SB, 17), INK)
Tx(d, W - X, 60, D["endpoint"], F(RG, 16), MUT, "rs")
for p in panes:
    x = p["x"]
    Tx(d, x, 128, p["tag"], lf, ACC if p["tag"] == "AFTER" else MUT)
    v = f1(p["tps"])
    Tx(d, x - 2, 196, v, hf, p["big"])
    w = d.textlength(v, font=hf) / S
    Tx(d, x + w + 10, 196, "tok/s", nf, MUT)
    Tx(d, x + PW, 196, p["note"], F(RG, 15), MUT, "rs")
    d.rounded_rectangle([x * S, PY * S, (x + PW) * S, (PY + PH) * S], 8 * S, fill=PANE, outline=LINE, width=S)

Tx(d, X, 662, f"{mult:.2f}\u00d7", F(SB, 40), ACC)
mw = d.textlength(f"{mult:.2f}\u00d7", font=F(SB, 40)) / S
Tx(d, X + mw + 14, 662, "faster, same machine, same output", F(RG, 20), MUT)
Tx(d, W - X, 662, f"{comma(D['ctx'])} tokens of context  \u00b7  {comma(vu)} / {comma(vt)} MiB VRAM", F(RG, 15), MUT, "rs")


def frame(t):
    im = bg.copy()
    dr = ImageDraw.Draw(im)
    for p in panes:
        n = min(NT, int(t * p["tps"]))
        x0, y0, col, row = p["x"] + 20, PY + 40, 0, 0
        for i in range(n):
            tk = toks[i]
            if tk == "\n":
                row += 1
                col = 0
                continue
            Tx(dr, x0 + col * cwid, y0 + row * 26, tk, mf, tcol(tk))
            col += len(tk)
        if n < NT and int(t * 4) % 2 == 0:
            dr.rectangle([(x0 + col * cwid) * S, (y0 + row * 26 - 14) * S,
                          (x0 + col * cwid + cwid * .6) * S, (y0 + row * 26 + 3) * S], fill=MUT)
        done = n >= NT
        el = min(t, NT / p["tps"])
        Tx(dr, x0, PY + PH - 20, f"{n} tokens  \u00b7  {el:.2f} s", F(MO, 14), ACC if done else MUT)
        if done:
            Tx(dr, p["x"] + PW - 20, PY + PH - 20, "done", F(SB, 13), ACC, "rs")
    return im.resize((W, H), Image.LANCZOS)


fr = [frame(i / FPS) for i in range(int(t_end * FPS) + 2)]
if a.png:
    fr[-1].save(a.png)
q = [f.quantize(40, dither=Image.Dither.NONE) for f in fr]
du = [int(1000 / FPS)] * len(q)
du[-1] = int(HOLD * 1000)
os.makedirs(os.path.dirname(a.gif) or ".", exist_ok=True)
q[0].save(a.gif, save_all=True, append_images=q[1:], duration=du, loop=0, disposal=1)
print("wrote", a.gif)
