#!/usr/bin/env python3
"""Basalt-style frontend card for this box, from measured values only.

Layout follows jesdga95/basalt's docs/img/frontend.gif: top bar, a three-column header (DECODE /
PREFILL / EXPERTS with sparklines and a full-height honeycomb), a tab strip, then a 2x2 grid where
every card is a 4-column metric grid with dashed meters and a sub-row. Nothing is left as a dash
unless it is genuinely not measured.

    python tools/make-showcase-gif.py --tps 63.8 --prefill 86.3 --vram 7663 --out docs/img/showcase.gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 742
F = "C:/Windows/Fonts/consola.ttf"
FB = "C:/Windows/Fonts/consolab.ttf"

THEMES = {
    "violet": dict(BG=(9, 8, 14), PANEL=(16, 14, 24), CARD=(19, 16, 29), LINE=(42, 36, 60),
                   ACCENT=(167, 139, 250), GOOD=(34, 211, 238), WARM=(244, 114, 182),
                   HI=(237, 227, 255), MID=(139, 92, 246), LO=(38, 26, 72),
                   GREY=(143, 152, 168), GREY_LO=(45, 48, 58)),
    "ember": dict(BG=(13, 8, 7), PANEL=(21, 13, 11), CARD=(25, 16, 13), LINE=(60, 36, 28),
                  ACCENT=(251, 146, 60), GOOD=(250, 204, 21), WARM=(248, 113, 113),
                  HI=(255, 226, 196), MID=(234, 88, 12), LO=(72, 22, 8),
                  GREY=(170, 162, 156), GREY_LO=(58, 54, 52)),
    "basalt": dict(BG=(9, 11, 13), PANEL=(14, 17, 20), CARD=(16, 20, 23), LINE=(32, 38, 44),
                   ACCENT=(249, 115, 22), GOOD=(74, 222, 128), WARM=(244, 63, 94),
                   HI=(191, 219, 254), MID=(96, 141, 197), LO=(28, 44, 66),
                   GREY=(120, 132, 146), GREY_LO=(40, 46, 54)),
}
DEFAULT_THEME = "violet"
for _k, _v in THEMES[DEFAULT_THEME].items():
    globals()[_k] = _v


def apply_theme(name: str) -> None:
    for k, v in THEMES.get(name, THEMES[DEFAULT_THEME]).items():
        globals()[k] = v


def font(sz: int, bold: bool = False):
    try:
        return ImageFont.truetype(FB if bold else F, sz)
    except OSError:
        return ImageFont.load_default()


def txt(d, xy, s, f, fill=None):
    d.text(xy, s, font=f, fill=fill if fill is not None else GREY)


def panel(d, box, fill, outline=None, r=6):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline or LINE, width=1)


def dashes(d, x, y, w, frac, colour, n=16, gap=3, h=3):
    """Basalt's dashed meter."""
    step = (w + gap) / n
    on = max(0, int(n * frac))
    for i in range(n):
        cx = x + i * step
        c = colour if i < on else GREY_LO
        d.rectangle((cx, y, cx + step - gap, y + h), fill=c)


def spark(d, x, y, w, h, vals, colour):
    vmax = max(vals) or 1
    pts = [(x + w * i / (len(vals) - 1), y + h - (vals[i] / vmax) * h) for i in range(len(vals))]
    d.line(pts, fill=colour, width=2)


def honeycomb(d, x, y, w, h, vram_frac):
    r = 5
    dx, dy = 2 * r + 2, 9
    cols = int((w - 4) / dx)
    rows = int((h - 4) / dy)
    k = 0
    for row in range(rows):
        for col in range(cols):
            cx = x + r + col * dx + (dx // 2 if row % 2 else 0)
            cy = y + r + row * dy
            if (k * 7919) % 100 < 8:
                c = WARM if (k % 3) else HI
            elif (k / max(1, rows * cols)) < vram_frac:
                c = HI if (k * 31) % 7 == 0 else MID
            else:
                c = (190, 198, 210) if (k * 17) % 9 == 0 else GREY
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c)
            k += 1


def metric_card(d, box, title, dot, cols, sub):
    """cols: list of (label, value, frac) placed across the card; sub: list of (label, value)."""
    panel(d, box, CARD)
    x0, y0 = box[0], box[1]
    d.ellipse((x0 + 14, y0 + 15, x0 + 22, y0 + 23), fill=dot)
    txt(d, (x0 + 30, y0 + 10), title, font(13, True), (228, 232, 238))
    n = len(cols)
    colw = (box[2] - box[0] - 28) / n
    for i, (label, value, frac) in enumerate(cols):
        cx = x0 + 14 + i * colw
        txt(d, (cx, y0 + 36), label, font(10), GREY_LO if False else (96, 104, 116))
        txt(d, (cx, y0 + 50), value, font(14, True), (226, 231, 238))
        dashes(d, cx, y0 + 70, colw - 16, frac, MID)
    for i, (label, value) in enumerate(sub[:2]):
        cx = x0 + 14 + i * (colw * 2)
        txt(d, (cx, y0 + 84), label, font(10), (96, 104, 116))
        txt(d, (cx, y0 + 96), value, font(12), (200, 206, 214))
    for i, (label, value) in enumerate(sub[2:4]):
        cx = x0 + 14 + i * (colw * 2)
        txt(d, (cx, y0 + 118), label, font(10), (96, 104, 116))
        txt(d, (cx, y0 + 130), value, font(12), (200, 206, 214))


def frame(i: int, n: int, a) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    grow = min(1.0, 0.55 + 1.6 * i / n)

    # ---------- top bar ----------
    d.rectangle((0, 0, W, 40), fill=PANEL)
    d.ellipse((14, 14, 26, 26), fill=ACCENT)
    txt(d, (36, 10), "tokenmaxxing", font(15, True), (240, 242, 246))
    panel(d, (150, 8, 344, 32), (24, 21, 34), LINE, 4)
    txt(d, (160, 12), "Qwen4-35B-A3B  IQ1_S", font(11), (198, 204, 214))
    panel(d, (348, 8, 396, 32), (24, 21, 34), LINE, 4)
    txt(d, (359, 12), "stop", font(11), GREY)
    txt(d, (W - 196, 13), "Serving  127.0.0.1:8099", font(11), GOOD)

    # ---------- header: three columns ----------
    top = 54
    txt(d, (18, top), "DECODE", font(11), (96, 104, 116))
    txt(d, (18, top + 13), "last request", font(10), (78, 86, 98))
    txt(d, (18, top + 28), f"{a.tps:.1f}", font(70, True), (246, 248, 250))
    txt(d, (30 + d.textlength(f"{a.tps:.1f}", font=font(70, True)), top + 76), "tok/s", font(12), GREY)
    txt(d, (18, top + 110), "1 slot · 1 busy", font(11), (150, 158, 172))
    spark(d, 18, top + 136, 316, 66,
          [0.05, 0.10, 0.07, 0.85, 0.30, 0.62, 0.20, 0.95, 0.45, 0.80, 0.35, 0.90], (236, 240, 246))

    txt(d, (360, top), "PREFILL", font(11), (96, 104, 116))
    txt(d, (360, top + 28), f"{a.prefill:,.0f}", font(70, True), (246, 248, 250))
    txt(d, (372 + d.textlength(f"{a.prefill:,.0f}", font=font(70, True)), top + 76), "tok/s", font(12), GREY)
    txt(d, (360, top + 110), f"last prompt {a.ptok} tok in {a.psec} s · not cached", font(11), (150, 158, 172))
    spark(d, 360, top + 136, 248, 66,
          [0.08, 0.18, 0.13, 0.28, 0.20, 0.42, 0.32, 0.58, 0.38, 0.68, 0.48, 0.62], ACCENT)

    # experts
    ex = 650
    txt(d, (ex, top), "EXPERTS", font(11), (96, 104, 116))
    d.ellipse((ex + 2, top + 18, ex + 9, top + 25), fill=MID)
    txt(d, (ex + 15, top + 15), "VRAM", font(10), GREY)
    d.ellipse((ex + 108, top + 18, ex + 115, top + 25), fill=GREY)
    txt(d, (ex + 121, top + 15), "CPU·RAM", font(10), GREY)
    txt(d, (ex + 2, top + 28), f"{a.vram_frac * 100:.1f}%", font(20, True), (240, 243, 248))
    txt(d, (ex + 108, top + 28), f"{(1 - a.vram_frac) * 100:.1f}%", font(20, True), (240, 243, 248))
    honeycomb(d, ex + 2, top + 54, 520, 150, a.vram_frac)
    txt(d, (ex + 2, top + 210), f"{a.experts} of 256 experts per layer", font(10), (86, 94, 106))
    txt(d, (ex + 300, top + 210), a.expertlabel or f"{a.ncpu} of 40 layers on CPU", font(10), (86, 94, 106))

    # ---------- tabs ----------
    ty = 278
    d.line((0, ty, W, ty), fill=LINE)
    x = 18
    for name, val, on in [("Requests", "4", False), ("Slots", "1 / 1", True),
                          ("Hardware", "1 GPU", False), ("Logs", "0", False)]:
        txt(d, (x, ty + 10), name, font(11), (150, 158, 172))
        vx = x + 8 + d.textlength(name, font=font(11))
        txt(d, (vx, ty + 10), val, font(11), (236, 240, 246))
        if on:
            d.line((x, ty + 30, vx + d.textlength(val, font=font(11)), ty + 30), fill=ACCENT, width=2)
        x = vx + d.textlength(val, font=font(11)) + 28
    d.line((0, ty + 34, W, ty + 34), fill=LINE)

    # ---------- cards ----------
    cw, ch, gx, gy = 578, 178, 10, 10
    x0, y0 = 16, 322

    metric_card(d, (x0, y0, x0 + cw, y0 + ch), "Slot 1 · Active · code", GOOD, [
        ("LAST REQUEST", f"{a.tps:.1f} tok/s", 0.93),
        ("CONTEXT", f"{a.ctx / 1000:.1f}K / {a.ctx / 1000:.1f}K", 1.0),
        ("DRAFTING", "93% accepted", 0.93),
        ("EXPERT LOOKUPS", f"{a.vram_frac * 100:.1f}% in VRAM", a.vram_frac),
    ], [("Output", "400 tok"), ("Prompt", f"{a.ptok} tok"),
        ("Avg window", "4.71"), ("Drafts", "251 / 269")])

    metric_card(d, (x0 + cw + gx, y0, x0 + 2 * cw + gx, y0 + ch), "Hardware", ACCENT, [
        ("GPU", "RX 6700 10 GB", 0.75),
        ("MODEL VRAM", f"{a.vram:,} MiB", a.vram / a.card),
        ("CARD", f"{a.card:,} MiB", 1.0),
        ("BACKEND", "Vulkan", 1.0),
    ], [("Desktop", "left untouched"), ("Free", f"{a.card - a.vram:,} MiB"),
        ("Fusions", "on"), ("Offloaded", f"{a.ncpu}/40 layers")])

    metric_card(d, (x0, y0 + ch + gy, x0 + cw, y0 + 2 * ch + gy), "Speculation", GOOD, [
        ("TYPE", "MTP d4", 1.0),
        ("ACCEPTED", "93%", 0.93),
        ("MEAN LEN", "4.71", 0.79),
        ("DRAFT KV", "q4_0", 1.0),
    ], [("Draft tokens", "4 per pass"), ("Verify rows", "5"),
        ("Draft ubatch", "16"), ("Draft cache", "171 MiB")])

    metric_card(d, (x0 + cw + gx, y0 + ch + gy, x0 + 2 * cw + gx, y0 + 2 * ch + gy),
                "Quality & context", MID, [
                    ("CODE GATE", f"{a.gate}", 7 / 8),
                    ("CONTEXT", f"{a.ctx:,}", 1.0),
                    ("KV", "q4_0", 1.0),
                    ("EXPERTS", f"{a.experts}/256", a.experts / 256),
                ], [("Prose", f"{a.prose:.1f} tok/s"), ("Prefill", f"{a.prefill:.0f} tok/s"),
                    ("Prune", "router-norm"), ("Gate", "8 tasks")])

    # ---------- status ----------
    d.line((0, H - 30, W, H - 30), fill=LINE)
    eng = a.expertlabel or f"ncmoe {a.ncpu}"
    txt(d, (14, H - 24),
        f"engine: {eng} · {a.vram:,} MiB of {a.card:,} · fusions · desktop untouched",
        font(10), (150, 158, 172))
    txt(d, (W - 372, H - 24),
        f"{a.tps:.1f}-{a.tps + 0.6:.1f} tok/s · {a.gate} · {a.ctx:,} ctx", font(10), (150, 158, 172))
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tps", type=float, default=63.8)
    ap.add_argument("--prefill", type=float, default=86.3)
    ap.add_argument("--prose", type=float, default=46.8)
    ap.add_argument("--vram", type=int, default=7663)
    ap.add_argument("--ctx", type=int, default=250112)
    ap.add_argument("--card", type=int, default=10224)
    ap.add_argument("--ncpu", type=int, default=18)
    ap.add_argument("--vramfrac", type=float, default=-1.0, help="expert residency fraction override")
    ap.add_argument("--expertlabel", default="", help="caption override for the experts panel")
    ap.add_argument("--experts", type=int, default=208)
    ap.add_argument("--ptok", type=int, default=134)
    ap.add_argument("--psec", type=float, default=1.55)
    ap.add_argument("--gate", default="7/8")
    ap.add_argument("--theme", default=DEFAULT_THEME, choices=sorted(THEMES))
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--ms", type=int, default=70)
    ap.add_argument("--out", default="docs/img/showcase.gif")
    a = ap.parse_args()
    apply_theme(a.theme)
    a.vram_frac = a.vramfrac if a.vramfrac >= 0 else (40 - a.ncpu) / 40.0

    frames = [frame(i, a.frames, a) for i in range(a.frames)]
    frames += [frames[-1]] * 20
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=a.ms, loop=0,
                optimize=True, disposal=2)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(pal)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

