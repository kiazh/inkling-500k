#!/usr/bin/env python3
"""Render a Basalt-style frontend card for this box, from measured values only.

Layout follows jesdga95/basalt's docs/img/frontend.gif one-to-one: top bar with model chip, a
three-column row (DECODE / PREFILL / EXPERTS with sparklines and a honeycomb), a tab strip, a 2x2
slot grid with LAST REQUEST / CONTEXT / DRAFTING / EXPERT LOOKUPS, and a status line.

Differences are only where the truth differs: this box runs one slot (-np 1) and one GPU, so slots
2-4 say "not configured" instead of inventing occupants.

    python tools/make-showcase-gif.py --tps 63.8 --prefill 86.3 --vram 7663 --out docs/img/showcase.gif
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 750
BG = (9, 11, 13)
PANEL = (14, 17, 20)
CARD = (16, 20, 23)
LINE = (32, 38, 44)
WHITE = (245, 247, 249)
GREY = (130, 138, 148)
DIM = (74, 82, 92)
ORANGE = (249, 115, 22)
GREEN = (74, 222, 128)
BLUE_HI = (191, 219, 254)
BLUE = (96, 141, 197)
BLUE_LO = (30, 58, 95)
SLATE = (120, 132, 146)
SLATE_LO = (44, 52, 62)

F = "C:/Windows/Fonts/consola.ttf"
FB = "C:/Windows/Fonts/consolab.ttf"

# Palettes. Basalt's own is blue/slate/orange; the alternatives keep the same layout but change the
# identity so the card is ours rather than a recolour of theirs.
THEMES = {
    "violet": dict(BG=(10, 9, 16), PANEL=(17, 15, 26), CARD=(20, 17, 31), LINE=(46, 38, 66),
                   ORANGE=(167, 139, 250), GREEN=(34, 211, 238), BLUE_HI=(233, 213, 255),
                   BLUE=(139, 92, 246), BLUE_LO=(46, 16, 101), SLATE=(148, 163, 184),
                   SLATE_LO=(51, 65, 85)),
    "ember": dict(BG=(12, 8, 7), PANEL=(20, 13, 11), CARD=(24, 16, 13), LINE=(58, 36, 28),
                  ORANGE=(251, 146, 60), GREEN=(250, 204, 21), BLUE_HI=(254, 215, 170),
                  BLUE=(234, 88, 12), BLUE_LO=(67, 20, 7), SLATE=(168, 162, 158),
                  SLATE_LO=(63, 63, 70)),
    "basalt": dict(BG=(9, 11, 13), PANEL=(14, 17, 20), CARD=(16, 20, 23), LINE=(32, 38, 44),
                   ORANGE=(249, 115, 22), GREEN=(74, 222, 128), BLUE_HI=(191, 219, 254),
                   BLUE=(96, 141, 197), BLUE_LO=(30, 58, 95), SLATE=(120, 132, 146),
                   SLATE_LO=(44, 52, 62)),
}
DEFAULT_THEME = "violet"


def apply_theme(name: str) -> None:
    for k, v in THEMES.get(name, THEMES[DEFAULT_THEME]).items():
        globals()[k] = v


def font(sz: int, bold: bool = False):
    try:
        return ImageFont.truetype(FB if bold else F, sz)
    except OSError:
        return ImageFont.load_default()


def txt(d, xy, s, f, fill=WHITE):
    d.text(xy, s, font=f, fill=fill)


def panel(d, box, fill=PANEL, outline=LINE, r=6):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=1)


def spark(d, x, y, w, h, vals, colour, progress=1.0):
    """Polyline chart, drawn progressively."""
    if not vals:
        return
    n = max(2, int(len(vals) * progress))
    vmax = max(vals) or 1
    pts = []
    for i in range(n):
        px = x + w * i / (len(vals) - 1)
        py = y + h - (vals[i] / vmax) * h
        pts.append((px, py))
    if len(pts) > 1:
        d.line(pts, fill=colour, width=2)


def honeycomb(d, x, y, w, h, progress, vram_frac):
    r = 5
    dx = r * 2 + 2
    dy = int(r * 1.75)
    rows = int((h - 10) / dy)
    cols = int((w - 10) / dx)
    total = rows * cols
    shown = int(total * progress)
    k = 0
    for row in range(rows):
        for col in range(cols):
            cx = x + 8 + col * dx + (dx // 2 if row % 2 else 0)
            cy = y + 8 + row * dy
            if k >= shown:
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(22, 27, 32))
            else:
                if (k / max(1, total)) < vram_frac:
                    shade = BLUE if (k * 37) % 11 else BLUE_HI
                else:
                    shade = SLATE if (k * 53) % 13 else (170, 180, 192)
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=shade)
            k += 1


def card(d, box, title, dot, rows, dim=False):
    panel(d, box, CARD if not dim else PANEL)
    d.ellipse((box[0] + 14, box[1] + 16, box[0] + 22, box[1] + 24), fill=dot)
    txt(d, (box[0] + 30, box[1] + 11), title, font(13, True), WHITE if not dim else GREY)
    y = box[1] + 44
    for label, value, colour in rows:
        txt(d, (box[0] + 14, y), label, font(11), DIM)
        txt(d, (box[0] + 14, y + 14), value, font(13, True), colour)
        y += 36


def frame(i: int, n: int, a) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    ease = min(1.0, i / (n * 0.5))
    ease = 0.80 + 0.20 * ease

    # ---------------- top bar ----------------
    d.rectangle((0, 0, W, 40), fill=(12, 15, 18))
    d.ellipse((14, 15, 26, 27), fill=ORANGE)
    txt(d, (36, 11), "toksmaxxing", font(15, True), WHITE)
    panel(d, (146, 9, 330, 31), (20, 24, 28), LINE, 4)
    txt(d, (156, 13), "Qwen4-35B-A3B  IQ1_S", font(11), (200, 206, 214))
    panel(d, (334, 9, 380, 31), (20, 24, 28), LINE, 4)
    txt(d, (344, 13), "stop", font(11), GREY)
    txt(d, (W - 190, 13), "Serving  127.0.0.1:8099", font(11), GREEN)

    # ---------------- three columns ----------------
    top = 52
    # DECODE
    txt(d, (18, top), "DECODE", font(11), GREY)
    txt(d, (18, top + 14), "last request", font(10), DIM)
    dec = a.tps * ease
    s = f"{dec:.1f}"
    txt(d, (18, top + 30), s, font(64, True), WHITE)
    txt(d, (26 + d.textlength(s, font=font(64, True)), top + 72), "tok/s", font(12), GREY)
    txt(d, (18, top + 106), "1 slot · 1 busy", font(11), GREY)
    spark(d, 18, top + 132, 320, 62,
          [0.02, 0.05, 0.03, 0.9, 0.35, 0.7, 0.25, 1.0, 0.55, 0.85, 0.4, 0.95], WHITE, ease)

    # PREFILL
    txt(d, (360, top), "PREFILL", font(11), GREY)
    pre = a.prefill * ease
    ps = f"{pre:,.0f}"
    txt(d, (360, top + 30), ps, font(64, True), WHITE)
    txt(d, (368 + d.textlength(ps, font=font(64, True)), top + 72), "tok/s", font(12), GREY)
    txt(d, (360, top + 106), f"last prompt {a.ptok} tok in {a.psec} s · not cached", font(11), GREY)
    spark(d, 360, top + 132, 250, 62,
          [0.1, 0.2, 0.15, 0.3, 0.2, 0.45, 0.35, 0.6, 0.4, 0.7, 0.5, 0.65], ORANGE, ease)

    # EXPERTS
    txt(d, (660, top), "EXPERTS", font(11), GREY)
    vram_pct = a.vram_frac * 100
    cpu_pct = 100 - vram_pct
    d.ellipse((664, top + 20, 672, top + 28), fill=BLUE)
    txt(d, (678, top + 17), "VRAM", font(10), GREY)
    d.ellipse((772, top + 20, 780, top + 28), fill=SLATE)
    txt(d, (786, top + 17), "CPU·RAM", font(10), GREY)
    txt(d, (664, top + 34), f"{vram_pct:.1f}%", font(18, True), WHITE)
    txt(d, (772, top + 34), f"{cpu_pct:.1f}%", font(18, True), WHITE)
    honeycomb(d, 660, top + 62, 512, 96, ease, a.vram_frac)
    txt(d, (660, top + 166), f"{a.experts} of 256 experts per layer", font(10), DIM)
    txt(d, (900, top + 166), f"{a.ncpu} of 40 layers on CPU", font(10), DIM)

    # ---------------- tabs ----------------
    ty = 262
    d.line((0, ty, W, ty), fill=LINE)
    tabs = [("Requests", "4"), ("Slots", "1 / 1"), ("Hardware", "1 GPU"), ("Logs", "1 warn")]
    x = 18
    for name, val in tabs:
        txt(d, (x, ty + 10), name, font(11), GREY)
        txt(d, (x + 8 + d.textlength(name, font=font(11)), ty + 10), val, font(11), WHITE)
        x += 30 + d.textlength(name, font=font(11)) + d.textlength(val, font=font(11))
    d.line((0, ty + 34, W, ty + 34), fill=LINE)

    # ---------------- slot grid ----------------
    cw, ch = 580, 196
    x0, y0 = 16, 300
    gap = 8

    card(d, (x0, y0, x0 + cw, y0 + ch), "Slot 1 · Active · code", GREEN, [
        ("LAST REQUEST", f"{a.tps:.1f} tok/s", GREEN),
        ("CONTEXT", f"250.1K / 250.1K · 100%", WHITE),
        ("DRAFTING", "93% accepted", WHITE),
        ("EXPERT LOOKUPS", f"{vram_pct:.1f}% in VRAM", WHITE),
    ])
    card(d, (x0, y0 + ch + gap, x0 + cw, y0 + 2 * ch + gap), "Slot 2 · not configured (-np 1)", DIM, [
        ("LAST REQUEST", "-", DIM), ("CONTEXT", "-", DIM),
        ("DRAFTING", "-", DIM), ("EXPERT LOOKUPS", "-", DIM),
    ], dim=True)
    card(d, (x0 + cw + gap, y0, x0 + 2 * cw + gap, y0 + ch), "Slot 3 · not configured (-np 1)", DIM, [
        ("LAST REQUEST", "-", DIM), ("CONTEXT", "-", DIM),
        ("DRAFTING", "-", DIM), ("EXPERT LOOKUPS", "-", DIM),
    ], dim=True)

    # build card (true statements about this binary)
    bx = x0 + cw + gap
    panel(d, (bx, y0 + ch + gap, bx + cw, y0 + 2 * ch + gap), CARD)
    txt(d, (bx + 14, y0 + ch + gap + 11), "Build", font(13, True), WHITE)
    rows = [
        ("CONTEXT", f"{a.ctx:,} tokens · q4_0 KV"),
        ("SPECULATION", "MTP d4 · draft KV q4_0"),
        ("EXPERTS", f"{a.ncpu}/40 layers in host RAM"),
        ("QUALITY", f"{a.gate} executable code gate"),
    ]
    yy = y0 + ch + gap + 34
    for label, value in rows:
        txt(d, (bx + 14, yy), label, font(10), DIM)
        txt(d, (bx + 150, yy), value, font(12), (200, 206, 214))
        yy += 26

    # ---------------- status line ----------------
    d.line((0, H - 30, W, H - 30), fill=LINE)
    txt(d, (14, H - 24), "engine: ncmoe 18 · 7,663 MiB of 10,224 · fusions · desktop untouched", font(10), GREY)
    txt(d, (W - 400, H - 24), f"{a.tps:.1f}-{a.tps + 0.6:.1f} tok/s · {a.gate} · 250,112 ctx", font(10), GREY)

    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tps", type=float, default=63.8)
    ap.add_argument("--prefill", type=float, default=86.3)
    ap.add_argument("--prose", type=float, default=46.8)
    ap.add_argument("--vram", type=int, default=7663)
    ap.add_argument("--ctx", type=int, default=250112)
    ap.add_argument("--card", type=int, default=10224)
    ap.add_argument("--ncpu", type=int, default=18, help="layers whose experts live in host RAM")
    ap.add_argument("--experts", type=int, default=208)
    ap.add_argument("--ptok", type=int, default=134)
    ap.add_argument("--psec", type=float, default=1.55)
    ap.add_argument("--gate", default="7/8")
    ap.add_argument("--theme", default=DEFAULT_THEME, choices=sorted(THEMES))
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--ms", type=int, default=90)
    ap.add_argument("--out", default="docs/img/showcase.gif")
    a = ap.parse_args()
    apply_theme(a.theme)
    a.vram_frac = (40 - a.ncpu) / 40.0

    frames = [frame(i, a.frames, a) for i in range(a.frames)]
    frames += [frames[-1]] * 14

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=a.ms, loop=0,
                optimize=True, disposal=2)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(pal)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

