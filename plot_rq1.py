"""TPR at 1% FPR as a function of visible token count (RQ1).

Reads ``watermarked_texts/calibration/rq1_stats.csv`` and renders
``final/figures/rq1_tpr.png``.  Each point is the same 20 long watermarked
texts truncated to N tokens; the threshold at each N is the calibrated 99th
percentile of the unwatermarked scores at that length.

Usage:  python plot_rq1.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA = Path("watermarked_texts") / "main400" / "rq1.csv"
OUT = Path("final") / "figures" / "rq1_tpr.png"

SS = 2
W, H = 1240, 640
LEFT, RIGHT, TOP, BOTTOM = 150, 70, 130, 105

INK = (33, 37, 41)
MUTED = (110, 118, 126)
GRID = (233, 236, 239)
AXIS = (165, 172, 179)
TEAL = (0, 121, 107)
RED = (180, 76, 64)

FONT_DIR = Path("C:/Windows/Fonts")
REGULAR = FONT_DIR / "segoeui.ttf"
BOLD = FONT_DIR / "segoeuib.ttf"
SEMIBOLD = FONT_DIR / "seguisb.ttf"


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path if path.exists() else REGULAR), int(size * SS))


def rotated_text(text: str, fnt: ImageFont.FreeTypeFont, fill) -> Image.Image:
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.textbbox((0, 0), text, font=fnt)
    tile = Image.new("RGBA", (box[2] - box[0] + 8, box[3] - box[1] + 8), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((4 - box[0], 4 - box[1]), text, font=fnt, fill=fill)
    return tile.rotate(90, expand=True)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def main() -> None:
    with DATA.open(newline="", encoding="utf-8") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["length"]))
    xs = [int(row["length"]) for row in rows]
    tprs = [100.0 * float(row["tpr_published"]) for row in rows]
    ns = [int(row["n_texts"]) for row in rows]
    successes = [round(float(row["tpr_published"]) * n) for row, n in zip(rows, ns)]

    x_min, x_max = 0, max(xs) + 25
    y_min, y_max = 0, 100

    def x_of(value: float) -> float:
        return LEFT + (value - x_min) / (x_max - x_min) * (W - LEFT - RIGHT)

    def y_of(value: float) -> float:
        return TOP + (1 - (value - y_min) / (y_max - y_min)) * (H - TOP - BOTTOM)

    image = Image.new("RGBA", (W * SS, H * SS), "white")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    xticks = [50, 100, 200, 300, 400]
    yticks = list(range(0, 101, 20))
    for tick in yticks:
        y = y_of(tick) * SS
        draw.line([(LEFT * SS, y), ((W - RIGHT) * SS, y)], fill=GRID, width=int(1.2 * SS))
    for tick in xticks:
        x = x_of(tick) * SS
        draw.line([(x, TOP * SS), (x, (H - BOTTOM) * SS)], fill=GRID, width=int(1.2 * SS))

    # 90% target
    y90 = y_of(90) * SS
    dash, gap, cursor = 12 * SS, 7 * SS, LEFT * SS
    while cursor < (W - RIGHT) * SS:
        draw.line([(cursor, y90), (min(cursor + dash, (W - RIGHT) * SS), y90)],
                  fill=RED, width=int(1.4 * SS))
        cursor += dash + gap

    coords = [(x_of(x) * SS, y_of(y) * SS) for x, y in zip(xs, tprs)]
    draw.line(coords, fill=TEAL, width=int(2.8 * SS), joint="curve")
    for (x, y), n, k in zip(coords, ns, successes):
        low, high = wilson(k, n)
        draw.line([(x, y_of(100 * low) * SS), (x, y_of(100 * high) * SS)],
                  fill=TEAL, width=int(1.4 * SS))
        draw.ellipse([x - 5 * SS, y - 5 * SS, x + 5 * SS, y + 5 * SS],
                     fill="white", outline=TEAL, width=int(2.2 * SS))

    draw.line([(LEFT * SS, (H - BOTTOM) * SS), ((W - RIGHT) * SS, (H - BOTTOM) * SS)],
              fill=AXIS, width=int(1.4 * SS))
    for tick in xticks:
        x = x_of(tick) * SS
        draw.line([(x, (H - BOTTOM) * SS), (x, (H - BOTTOM) * SS + 6 * SS)],
                  fill=AXIS, width=int(1.4 * SS))
        draw.text((x, (H - BOTTOM) * SS + 16 * SS), str(tick), font=font(REGULAR, 18),
                  fill=MUTED, anchor="ma")
    for tick in yticks:
        draw.text((LEFT * SS - 14 * SS, y_of(tick) * SS), f"{tick}%",
                  font=font(REGULAR, 18), fill=MUTED, anchor="rm")

    draw.text((LEFT * SS, 28 * SS), "TPR versus visible token count",
              font=font(BOLD, 27), fill=INK, anchor="la")
    draw.text((LEFT * SS, 72 * SS),
              "Same 20 watermarked 400-token texts truncated to N tokens \u00b7 "
              "published/local thresholds \u00b7 Wilson 95% CIs",
              font=font(REGULAR, 14), fill=MUTED, anchor="la")
    draw.text((LEFT * SS + (W - LEFT - RIGHT) * SS / 2, (H - BOTTOM) * SS + 46 * SS),
              "Visible tokens N", font=font(REGULAR, 19), fill=INK, anchor="ma")
    draw.text((LEFT * SS, (H - BOTTOM) * SS + 76 * SS),
              "Dashed red line: 90% target. Points are one text per prompt (n=20), not independent lengths.",
              font=font(REGULAR, 13), fill=MUTED, anchor="la")

    y_title = rotated_text("TPR at 1% FPR", font(REGULAR, 17), INK)
    layer.alpha_composite(y_title, (18 * SS, int((TOP + 20) * SS)))

    # Annotate the last point.
    if coords:
        x, y = coords[-1]
        draw.text((x - 8 * SS, y - 12 * SS), f"{tprs[-1]:.0f}%", font=font(SEMIBOLD, 15),
                  fill=TEAL, anchor="rs")

    image = Image.alpha_composite(image, layer).convert("RGB")
    image = image.resize((W, H), Image.LANCZOS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, dpi=(200, 200))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
