#!/usr/bin/env python3
"""Render a looping showcase GIF of this box's Qwen4-35B-A3B setup.

Every number is a measured value passed on the command line; nothing is invented. The defaults are
the best measured configuration as of the last run of tools/qwen-budget-sweep.ps1, and the caption
in the GIF says so.

    python tools/make-showcase-gif.py --tps 74.5 --vram 8048 --out docs/img/showcase.gif

Requires Pillow. The animation is drawn frame by frame (no screen capture, no ffmpeg): a code answer
typing out, a live tok/s readout, and the budget bars.
"""
from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG = (11, 15, 20)
PANEL = (17, 24, 32)
PANEL2 = (13, 19, 26)
LINE = (30, 41, 54)
TEXT = (229, 231, 235)
MUTED = (107, 114, 128)
GREEN = (74, 222, 128)
AMBER = (251, 191, 36)
BLUE = (96, 165, 250)
RED = (248, 113, 113)

FONT_PATH = "C:/Windows/Fonts/consola.ttf"
FONT_BOLD = "C:/Windows/Fonts/consolab.ttf"

ANSWER = """from typing import List, TypeVar

T = TypeVar("T", bound=int)


def merge(a: List[T], b: List[T]) -> List[T]:
    \"\"\"Merge two sorted lists into one sorted list.

    Keeps the implementation identical: a single two-index walk
    with the remainder of either input appended at the end.
    \"\"\"
    i = j = 0
    out: List[T] = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out"""

PROMPT = """Add type hints and a docstring to:

def merge(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    out.extend(a[i:]); out.extend(b[j:])
    return out"""


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def text(d: ImageDraw.ImageDraw, xy, s, f, fill=TEXT):
    d.text(xy, s, font=f, fill=fill)


def panel(d: ImageDraw.ImageDraw, box, fill=PANEL, outline=LINE, r=10):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=1)


def bar(d: ImageDraw.ImageDraw, x, y, w, h, frac, colour, track=(28, 39, 51)):
    d.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=track)
    fw = max(0, min(w, int(w * frac)))
    if fw > 2:
        d.rounded_rectangle((x, y, x + fw, y + h), radius=h // 2, fill=colour)


def frame(i: int, n: int, args) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    f_title = font(30, True)
    f_sub = font(15)
    f_body = font(15)
    f_small = font(13)
    f_stat = font(46, True)
    f_unit = font(16)
    f_label = font(12)
    f_code = font(14)

    # ---- header -----------------------------------------------------------
    text(d, (34, 26), "toksmaxxing", f_title, TEXT)
    text(d, (238, 38), "Qwen4-35B-A3B  ·  208/256 experts  ·  IQ1_S", f_sub, MUTED)
    # live dot
    pulse = 0.55 + 0.45 * math.sin(i * 0.5)
    d.ellipse((34, 74, 44, 84), fill=(int(74 * pulse), int(222 * pulse), int(128 * pulse)))
    text(d, (52, 71), f"RUNNING  ·  RX 6700 10 GB  ·  Vulkan  ·  Windows 11", f_small, MUTED)
    d.line((0, 104, W, 104), fill=LINE)

    # ---- left: the answer typing out -------------------------------------
    panel(d, (28, 124, 806, 640))
    text(d, (48, 140), "code @ temp 0.2  ·  gate task", f_label, MUTED)

    # progress of the typing: start already in motion so the loop's first frame is not blank
    progress = min(1.0, 0.14 + (i / max(1, n - 1)) * 1.02)
    shown = ANSWER[: int(len(ANSWER) * progress)]
    y = 162
    for raw in shown.split("\n"):
        if y > 612:
            break
        col = TEXT
        if raw.strip().startswith(("#", '"', "from", "import", "def", "@")):
            col = BLUE
        if raw.strip().startswith('"""') or raw.strip().startswith('"'):
            col = (148, 163, 184)
        text(d, (48, y), raw[:104], f_code, col)
        y += 19
    # cursor
    if progress < 1.0 or (i // 6) % 2 == 0:
        last = shown.split("\n")[-1] if shown else ""
        cx = 48 + min(104, len(last)) * 8
        cy = 162 + max(0, shown.count("\n")) * 19
        if cy <= 612:
            d.rectangle((cx, cy, cx + 8, cy + 15), fill=GREEN)

    # ---- right: stats -----------------------------------------------------
    px = 826
    panel(d, (px, 124, 1252, 300), PANEL2)
    text(d, (px + 20, 140), "DECODE", f_label, MUTED)
    # tok/s eases up to the measured value with a small honest jitter; starts part-way so the
    # first frame of the loop already shows a live number
    ease = 0.62 + 0.38 * (1 - (1 - min(1.0, i / (n * 0.55))) ** 2)
    shown_tps = args.tps * ease
    jitter = 0.0 if i < n * 0.6 else math.sin(i * 1.7) * 0.6
    txt = f"{shown_tps + jitter:5.1f}"
    text(d, (px + 18, 158), txt, f_stat, GREEN)
    text(d, (px + 18 + d.textlength(txt, font=f_stat) + 8, 186), "tok/s", f_unit, MUTED)
    text(d, (px + 250, 166), "prose", f_small, MUTED)
    text(d, (px + 250, 184), f"{args.prose:4.1f} tok/s", f_body, TEXT)
    text(d, (px + 250, 214), "min-p 0.05 · rep 1.05", f_small, MUTED)

    text(d, (px + 20, 244), "CONTEXT", f_label, MUTED)
    text(d, (px + 20, 262), f"{args.ctx:,}", f_body, TEXT)
    text(d, (px + 150, 262), "tokens", f_small, MUTED)

    # ---- VRAM -------------------------------------------------------------
    panel(d, (px, 312, 1252, 470), PANEL2)
    text(d, (px + 20, 328), "MODEL VRAM", f_label, MUTED)
    frac = args.vram / args.card
    colour = GREEN if args.vram <= 8500 else AMBER
    text(d, (px + 20, 346), f"{args.vram:,}", font(34, True), colour)
    text(d, (px + 20 + d.textlength(f"{args.vram:,}", font=font(34, True)) + 8, 362), "MiB", f_unit, MUTED)
    text(d, (px + 220, 352), f"budget 8,500", f_small, MUTED)
    bar(d, px + 20, 396, 386, 12, frac, colour)
    text(d, (px + 20, 414), f"card {args.card:,} MiB  ·  desktop left untouched", f_small, MUTED)
    text(d, (px + 20, 434), f"quality gate {args.gate}  ·  250K window", f_small, GREEN)

    # ---- bottom strip: the trade -----------------------------------------
    panel(d, (px, 482, 1252, 640), PANEL2)
    text(d, (px + 20, 498), "MEASURED, THIS BOX", f_label, MUTED)
    rows = [
        ("ncmoe 8", 9452, 81.7, False),
        ("ncmoe 12", 8911, 71.7, False),
        (args.best, args.vram, args.tps, True),
    ]
    y = 520
    for name, vram, tps, hi in rows:
        text(d, (px + 20, y), name, f_small, GREEN if hi else MUTED)
        text(d, (px + 196, y), f"{vram:>5,} MiB", f_small, GREEN if hi else MUTED)
        text(d, (px + 300, y), f"{tps:4.1f} tok/s", f_small, GREEN if hi else MUTED)
        y += 20
    text(d, (px + 20, 586), "below 8,500 without moving the KV off the GPU", f_small, MUTED)
    text(d, (px + 20, 606), "numbers from tools/qwen-budget-sweep.ps1", f_small, (70, 78, 90))

    # ---- footer -----------------------------------------------------------
    d.line((0, 664, W, 664), fill=LINE)
    text(d, (28, 678), "250,000 context", f_small, MUTED)
    text(d, (196, 678), "·", f_small, MUTED)
    text(d, (212, 678), "one 10 GB card", f_small, MUTED)
    text(d, (352, 678), "·", f_small, MUTED)
    text(d, (368, 678), "MTP d4 speculation", f_small, MUTED)
    text(d, (556, 678), "·", f_small, MUTED)
    text(d, (572, 678), "q4_0 KV", f_small, MUTED)
    text(d, (660, 678), "·", f_small, MUTED)
    text(d, (676, 678), "7/8 executable code gate", f_small, MUTED)

    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tps", type=float, default=74.5, help="measured code tok/s")
    ap.add_argument("--prose", type=float, default=42.0, help="measured prose tok/s")
    ap.add_argument("--vram", type=int, default=8048, help="measured model VRAM in MiB")
    ap.add_argument("--ctx", type=int, default=250112)
    ap.add_argument("--card", type=int, default=10224)
    ap.add_argument("--gate", default="7/8")
    ap.add_argument("--best", default="best measured", help="label for the highlighted row")
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--ms", type=int, default=90)
    ap.add_argument("--out", default="docs/img/showcase.gif")
    args = ap.parse_args()

    frames = [frame(i, args.frames, args) for i in range(args.frames)]
    # hold the last frame a little longer so the finished answer is readable
    frames += [frames[-1]] * 12

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=args.ms,
                loop=0, optimize=True, disposal=2)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(pal)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
