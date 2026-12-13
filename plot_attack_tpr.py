"""Bar chart of TPR at 1% FPR before and after each attack at 50% disruption.

Uses the calibrated thresholds from ``watermarked_texts/calibration`` (300
unwatermarked texts), not the old 20-null maximum.

Reads ``watermarked_texts/calibration/attack_stats.csv`` and
``clean_stats.csv``, writes ``final/figures/attack_tpr.png``.

Usage:  python plot_attack_tpr.py
"""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA = Path("watermarked_texts") / "main400" / "stats.csv"
CLEAN = Path("watermarked_texts") / "main400" / "clean_stats.csv"
OUT = Path("final") / "figures" / "attack_tpr.png"

SS = 2
W, H = 1200, 600
LEFT, RIGHT, TOP, BOTTOM = 150, 60, 130, 80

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

LABELS = {
    "none": "Clean",
    "paraphrase": "Paraphrase",
    "back_translation": "Back-translation",
    "dilution": "Dilution",
    "word_substitution": "Word substitution",
}
ORDER = list(LABELS)


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path if path.exists() else REGULAR), int(size * SS))


def rotated_text(text: str, fnt: ImageFont.FreeTypeFont, fill) -> Image.Image:
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.textbbox((0, 0), text, font=fnt)
    tile = Image.new("RGBA", (box[2] - box[0] + 8, box[3] - box[1] + 8), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((4 - box[0], 4 - box[1]), text, font=fnt, fill=fill)
    return tile.rotate(90, expand=True)


def main() -> None:
    with DATA.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["requested_pct"]) == 50]
    by_attack = {row["attack"]: row for row in rows}
    with CLEAN.open(newline="", encoding="utf-8") as stream:
        clean = 100.0 * float(next(csv.DictReader(stream))["tpr_1pct_fpr"])

    names = [name for name in ORDER if name != "none"]
    labels = ["Clean"] + [LABELS[name] for name in names]
    values = [clean] + [100.0 * float(by_attack[name]["tpr_published"]) for name in names]

    def y_of(value: float) -> float:
        return TOP + (1 - value / 100.0) * (H - TOP - BOTTOM)

    image = Image.new("RGBA", (W * SS, H * SS), "white")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    x_left, x_right = LEFT * SS, (W - RIGHT) * SS
    y_bottom = y_of(0) * SS

    for tick in (0, 25, 50, 75, 100):
        y = y_of(tick) * SS
        draw.line([(x_left, y), (x_right, y)], fill=GRID, width=int(1.2 * SS))

    count = len(labels)
    slot = (W - LEFT - RIGHT) / count
    centres = [LEFT + slot * (i + 0.5) for i in range(count)]
    bar_width = min(112.0, slot * 0.58)

    for index, (cx, value) in enumerate(zip(centres, values)):
        colour = TEAL if index == 0 else RED
        x0 = (cx - bar_width / 2) * SS
        x1 = (cx + bar_width / 2) * SS
        y0 = y_of(value) * SS
        draw.rounded_rectangle([x0, y0, x1, y_bottom], radius=int(3 * SS), fill=colour)

    # clean reference line
    y_clean = y_of(clean) * SS
    dash, gap, cursor = 12 * SS, 7 * SS, x_left
    while cursor < x_right:
        draw.line([(cursor, y_clean), (min(cursor + dash, x_right), y_clean)],
                  fill=MUTED, width=int(1.6 * SS))
        cursor += dash + gap

    # axis + ticks
    draw.line([(x_left, y_bottom), (x_right, y_bottom)], fill=AXIS, width=int(1.4 * SS))
    tick_font = font(REGULAR, 19)
    for tick in (0, 25, 50, 75, 100):
        draw.text((x_left - 14 * SS, y_of(tick) * SS), f"{tick}%", font=tick_font,
                  fill=MUTED, anchor="rm")

    # text
    title_font = font(BOLD, 31)
    sub_font = font(REGULAR, 17)
    value_font = font(SEMIBOLD, 20)
    change_font = font(SEMIBOLD, 17)
    label_font = font(REGULAR, 17)
    axis_font = font(REGULAR, 19)

    draw.text((LEFT * SS, 28 * SS), "Detection after the watermark is attacked",
              font=title_font, fill=INK, anchor="la")
    draw.text((LEFT * SS, 74 * SS),
              "TPR at 1% FPR \u00b7 400-token corpus \u00b7 published threshold 0.8836 "
              "\u00b7 50% requested disruption \u00b7 20 texts per condition",
              font=sub_font, fill=MUTED, anchor="la")

    for index, (cx, value) in enumerate(zip(centres, values)):
        label = f"{value:.0f}%"
        bbox = draw.textbbox((cx * SS, y_of(value) * SS - 12 * SS), label, font=value_font, anchor="ms")
        draw.rounded_rectangle([bbox[0] - 5 * SS, bbox[1] - 2 * SS, bbox[2] + 5 * SS, bbox[3] + 2 * SS],
                               radius=int(4 * SS), fill="white")
        draw.text((cx * SS, y_of(value) * SS - 12 * SS), label,
                  font=value_font, fill=INK, anchor="ms")
        if index > 0 and value > 0:
            change = value - clean
            draw.text((cx * SS, y_of(value) * SS + 24 * SS), f"{change:+.0f} pp",
                      font=change_font, fill="white", anchor="ms")

    draw.text((centres[0] * SS, y_bottom + 14 * SS), "clean", font=label_font,
              fill=MUTED, anchor="ma")
    for cx, label in zip(centres[1:], labels[1:]):
        draw.text((cx * SS, y_bottom + 14 * SS), label, font=label_font, fill=MUTED, anchor="ma")

    draw.text((x_right - 4 * SS, y_clean - 9 * SS), f"clean text ({clean:.0f}%)",
              font=font(REGULAR, 16), fill=MUTED, anchor="rs")
    draw.text((LEFT * SS + (W - LEFT - RIGHT) * SS / 2, (H - 28) * SS),
              "Attack", font=axis_font, fill=INK, anchor="ma")

    y_title = rotated_text("TPR at 1% FPR (%)", font(REGULAR, 18), INK)
    layer.alpha_composite(y_title, (18 * SS, int((TOP + 30) * SS)))

    image = Image.alpha_composite(image, layer).convert("RGB")
    image = image.resize((W, H), Image.LANCZOS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, dpi=(200, 200))
    print(f"wrote {OUT}")
    print(f"  clean={clean:.0f}%  " + "  ".join(f"{LABELS[n]}={v:.0f}%" for n, v in zip(names, values[1:])))


if __name__ == "__main__":
    main()
