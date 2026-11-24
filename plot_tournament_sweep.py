"""Single-line figure: layer inflation weakens the matched mean score.

Reads ``watermarked_texts/layer_inflation/tournament/sweep_scores.csv`` and
plots the watermark signal (mean g-value above the unwatermarked 0.5),
normalised so the 30-layer value is 100%.  The line shows how much of the
signal survives as the tournament depth grows.

Pillow only.  Usage:  python plot_tournament_sweep.py
"""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SOURCE = Path("watermarked_texts") / "layer_inflation" / "tournament" / "sweep_scores.csv"
OUT = Path("final") / "figures" / "layer_inflation_tournament.png"

SS = 2
W, H = 1200, 600
LEFT, RIGHT, TOP, BOTTOM = 150, 60, 130, 70

INK = (33, 37, 41)
MUTED = (110, 118, 126)
GRID = (233, 236, 239)
TEAL = (0, 121, 107)

FONT_DIR = Path("C:/Windows/Fonts")
REGULAR = FONT_DIR / "segoeui.ttf"
BOLD = FONT_DIR / "segoeuib.ttf"
SEMIBOLD = FONT_DIR / "seguisb.ttf"


def font(path, size):
    return ImageFont.truetype(str(path if path.exists() else REGULAR), int(size * SS))


def rotated_text(text, fnt, fill):
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.textbbox((0, 0), text, font=fnt)
    tile = Image.new("RGBA", (box[2] - box[0] + 8, box[3] - box[1] + 8), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((4 - box[0], 4 - box[1]), text, font=fnt, fill=fill)
    return tile.rotate(90, expand=True)


def main():
    grouped = defaultdict(list)
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[int(row["generation_depth"])].append(float(row["mean_g_matched"]))

    depths = sorted(grouped)
    means = {d: statistics.fmean(grouped[d]) for d in depths}
    baseline = means[30] - 0.5
    signal = {d: (means[d] - 0.5) / baseline * 100.0 for d in depths}

    y_min, y_max = 0.0, 105.0

    def x_of(depth):
        return LEFT + (depth - depths[0]) / (depths[-1] - depths[0]) * (W - LEFT - RIGHT)

    def y_of(value):
        return TOP + (1 - value / y_max) * (H - TOP - BOTTOM)

    image = Image.new("RGBA", (W * SS, H * SS), "white")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    x_left, x_right = x_of(depths[0]) * SS, x_of(depths[-1]) * SS
    y_bottom = y_of(0) * SS

    for tick in (0, 25, 50, 75, 100):
        y = y_of(tick) * SS
        draw.line([(x_left, y), (x_right, y)], fill=GRID, width=int(1.2 * SS))
    for depth in depths:
        x = x_of(depth) * SS
        draw.line([(x, y_of(y_max) * SS), (x, y_bottom)], fill=GRID, width=int(1.2 * SS))

    points = [(x_of(d) * SS, y_of(signal[d]) * SS) for d in depths]
    draw.line(points, fill=TEAL, width=int(3.2 * SS), joint="curve")
    for index, (x, y) in enumerate(points):
        r = (6.0 if index == 0 else 5.0) * SS
        draw.ellipse([x - r, y - r, x + r, y + r], fill="white", outline=TEAL, width=int(2.4 * SS))

    axis = (165, 172, 179)
    draw.line([(x_left, y_bottom), (x_right, y_bottom)], fill=axis, width=int(1.4 * SS))
    tick_font = font(REGULAR, 19)
    small_font = font(REGULAR, 16)
    for depth in depths:
        x = x_of(depth) * SS
        draw.line([(x, y_bottom), (x, y_bottom + 6 * SS)], fill=axis, width=int(1.4 * SS))
        draw.text((x, y_bottom + 12 * SS), str(depth), font=tick_font, fill=MUTED, anchor="ma")
    for tick in (0, 25, 50, 75, 100):
        draw.text((x_left - 14 * SS, y_of(tick) * SS), f"{tick}%", font=tick_font, fill=MUTED, anchor="rm")

    title_font = font(BOLD, 31)
    sub_font = font(REGULAR, 17)
    label_bold = font(SEMIBOLD, 18)
    label_font = font(REGULAR, 17)
    axis_font = font(REGULAR, 19)

    draw.text((LEFT * SS, 28 * SS), "Layer inflation dilutes the mean-score signal",
              font=title_font, fill=INK, anchor="la")
    draw.text((LEFT * SS, 74 * SS),
              "Non-distortionary SynthID-Text tournament on Qwen3-4B \u00b7 each text scored with its own m layers",
              font=sub_font, fill=MUTED, anchor="la")
    draw.text((LEFT * SS + (W - LEFT - RIGHT) * SS / 2, (H - 30) * SS),
              "Tournament depth (layers)", font=axis_font, fill=INK, anchor="ma")

    draw.text((points[0][0] + 16 * SS, points[0][1] - 6 * SS), "clean text = 100%",
              font=label_bold, fill=TEAL, anchor="ls")
    draw.text((points[-1][0], points[-1][1] + 22 * SS), f"{signal[depths[-1]]:.0f}% at 180 layers",
              font=label_bold, fill=TEAL, anchor="ra")

    y_title = rotated_text("Watermark signal (% of 30-layer)", font(REGULAR, 18), INK)
    layer.alpha_composite(y_title, (16 * SS, int((y_of(y_max) + 8) * SS)))

    image = Image.alpha_composite(image, layer).convert("RGB")
    image = image.resize((W, H), Image.LANCZOS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, dpi=(200, 200))
    print(f"wrote {OUT}")
    for d in depths:
        print(f"  depth {d:3d}: mean_g={means[d]:.6f}  signal={signal[d]:.1f}%")


if __name__ == "__main__":
    main()
