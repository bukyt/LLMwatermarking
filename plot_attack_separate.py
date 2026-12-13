"""One plot per attack: paired detector-score change vs measured disruption.

Splits the combined ``attack_delta.png`` into four standalone figures, one per
attack, so each attack's curve can be read on its own axis. This matters
because the x-axis is *not* the same quantity across attacks: for the
word-level attacks it is the fraction of original words that were actually
changed, while for dilution it is the share of the final document that is
inserted human text (the watermarked passage itself is untouched).

Reads ``watermarked_texts/detection_delta_summary.csv`` and writes, in the
same Pillow style as ``plot_attack_delta.py``:

    final/figures/attack_paraphrase.png
    final/figures/attack_word_substitution.png
    final/figures/attack_dilution.png
    final/figures/attack_back_translation.png

Usage:  python plot_attack_separate.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SUMMARY = Path("watermarked_texts") / "detection_delta_summary.csv"
OUT_DIR = Path("final") / "figures"

SS = 2
W, H = 1240, 640
LEFT, RIGHT, TOP, BOTTOM = 150, 60, 130, 100

INK = (33, 37, 41)
MUTED = (110, 118, 126)
GRID = (233, 236, 239)
AXIS = (165, 172, 179)

FONT_DIR = Path("C:/Windows/Fonts")
REGULAR = FONT_DIR / "segoeui.ttf"
BOLD = FONT_DIR / "segoeuib.ttf"
SEMIBOLD = FONT_DIR / "seguisb.ttf"

# Order and style mirror plot_attack_delta.py so each attack keeps its colour.
ATTACKS = {
    "paraphrase": {
        "label": "Paraphrasing",
        "colour": (0, 121, 107),
        "title": "Paraphrasing lowers detector confidence as more words change",
        "subtitle": "Paired change in detector posterior vs measured changed words \u00b7 95% bootstrap CI \u00b7 20 texts",
        "xlabel": "Measured changed words (%)",
        "filename": "attack_paraphrase.png",
    },
    "word_substitution": {
        "label": "Word substitution",
        "colour": (176, 69, 60),
        "title": "Word substitution removes the most confidence per word changed",
        "subtitle": "Paired change in detector posterior vs measured replaced words \u00b7 95% bootstrap CI \u00b7 20 texts",
        "xlabel": "Measured replaced words (%)",
        "filename": "attack_word_substitution.png",
    },
    "dilution": {
        "label": "Dilution",
        "colour": (224, 158, 62),
        "title": "Dilution lowers the aggregate score as more human text is mixed in",
        "subtitle": "Paired change in detector posterior vs inserted human-text share \u00b7 95% bootstrap CI \u00b7 20 texts",
        "xlabel": "Share of document that is inserted human text (%)",
        "filename": "attack_dilution.png",
    },
    "back_translation": {
        "label": "Back-translation",
        "colour": (76, 120, 168),
        "title": "Back-translation barely moves the detector",
        "subtitle": "Paired change in detector posterior vs measured changed words \u00b7 95% bootstrap CI \u00b7 20 texts",
        "xlabel": "Measured changed words (%)",
        "filename": "attack_back_translation.png",
    },
}


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path if path.exists() else REGULAR), int(size * SS))


def rotated_text(text: str, fnt: ImageFont.FreeTypeFont, fill) -> Image.Image:
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.textbbox((0, 0), text, font=fnt)
    tile = Image.new("RGBA", (box[2] - box[0] + 8, box[3] - box[1] + 8), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((4 - box[0], 4 - box[1]), text, font=fnt, fill=fill)
    return tile.rotate(90, expand=True)


def load_rows() -> list[dict]:
    with SUMMARY.open(newline="", encoding="utf-8-sig") as stream:
        return [row for row in csv.DictReader(stream)]


def float_list(rows: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def render(attack: str, points: list[dict]) -> None:
    style = ATTACKS[attack]
    colour = style["colour"]

    xs = [float(r["mean_actual_changed_word_pct"]) for r in points]
    lows = [float(r["delta_ci95_lower"]) for r in points]
    highs = [float(r["delta_ci95_upper"]) for r in points]

    x_max = max(xs) + 5
    y_min = min(lows) - 0.10
    y_max = max(highs) + 0.10
    if y_min > -0.06:
        y_min = -0.06
    if y_max < 0.08:
        y_max = 0.08

    def x_of(value: float) -> float:
        return LEFT + value / x_max * (W - LEFT - RIGHT)

    def y_of(value: float) -> float:
        return TOP + (1 - (value - y_min) / (y_max - y_min)) * (H - TOP - BOTTOM)

    image = Image.new("RGBA", (W * SS, H * SS), "white")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    xticks = list(range(0, int(x_max) + 1, 10))
    step = 0.1
    yticks = []
    t = math.ceil(y_min / step) * step
    while t <= y_max:
        yticks.append(round(t, 2))
        t += step

    for tick in yticks:
        y = y_of(tick) * SS
        draw.line([(LEFT * SS, y), ((W - RIGHT) * SS, y)], fill=GRID, width=int(1.2 * SS))
    for tick in xticks:
        x = x_of(tick) * SS
        draw.line([(x, TOP * SS), (x, (H - BOTTOM) * SS)], fill=GRID, width=int(1.2 * SS))

    # zero reference line (clean baseline = no change)
    y_zero = y_of(0) * SS
    dash, gap, cursor = 12 * SS, 7 * SS, LEFT * SS
    while cursor < (W - RIGHT) * SS:
        draw.line([(cursor, y_zero), (min(cursor + dash, (W - RIGHT) * SS), y_zero)],
                  fill=MUTED, width=int(1.6 * SS))
        cursor += dash + gap

    title_font = font(BOLD, 29)
    sub_font = font(REGULAR, 16)
    tick_font = font(REGULAR, 18)
    label_font = font(SEMIBOLD, 15)
    axis_font = font(REGULAR, 19)
    note_font = font(REGULAR, 15)

    # error bars
    for r in points:
        x = x_of(float(r["mean_actual_changed_word_pct"])) * SS
        draw.line([(x, y_of(float(r["delta_ci95_lower"])) * SS),
                   (x, y_of(float(r["delta_ci95_upper"])) * SS)],
                  fill=colour, width=int(1.8 * SS))
        for bound in (float(r["delta_ci95_lower"]), float(r["delta_ci95_upper"])):
            yb = y_of(bound) * SS
            draw.line([(x - 5 * SS, yb), (x + 5 * SS, yb)], fill=colour, width=int(1.8 * SS))

    # connecting line
    pts = [(x_of(float(r["mean_actual_changed_word_pct"])) * SS, y_of(float(r["mean_delta"])) * SS)
           for r in points]
    draw.line(pts, fill=colour, width=int(2.6 * SS), joint="curve")
    for x, y in pts:
        draw.ellipse([x - 5 * SS, y - 5 * SS, x + 5 * SS, y + 5 * SS],
                     fill="white", outline=colour, width=int(2.2 * SS))

    # requested-% labels
    for r in points:
        draw.text((x_of(float(r["mean_actual_changed_word_pct"])) * SS + 9 * SS,
                   y_of(float(r["mean_delta"])) * SS - 3 * SS),
                  f"{r['requested_pct']}%", font=label_font, fill=colour, anchor="ls")

    # axes
    draw.line([(LEFT * SS, (H - BOTTOM) * SS), ((W - RIGHT) * SS, (H - BOTTOM) * SS)],
              fill=AXIS, width=int(1.4 * SS))
    for tick in xticks:
        x = x_of(tick) * SS
        draw.line([(x, (H - BOTTOM) * SS), (x, (H - BOTTOM) * SS + 6 * SS)], fill=AXIS, width=int(1.4 * SS))
        draw.text((x, (H - BOTTOM) * SS + 16 * SS), str(tick), font=tick_font, fill=MUTED, anchor="ma")
    for tick in yticks:
        draw.text((LEFT * SS - 14 * SS, y_of(tick) * SS), f"{(0.0 if tick == 0 else tick):.1f}",
                  font=tick_font, fill=MUTED, anchor="rm")

    # titles / labels
    draw.text((LEFT * SS, 28 * SS), style["title"], font=title_font, fill=INK, anchor="la")
    draw.text((LEFT * SS, 74 * SS), style["subtitle"], font=sub_font, fill=MUTED, anchor="la")
    draw.text((LEFT * SS, (H - BOTTOM) * SS + 44 * SS),
              "Each point is one requested budget (1\u201375%). Dashed line = clean baseline (no change).",
              font=note_font, fill=MUTED, anchor="la")
    draw.text((LEFT * SS + (W - LEFT - RIGHT) * SS / 2, (H - BOTTOM) * SS + 72 * SS),
              style["xlabel"], font=axis_font, fill=INK, anchor="ma")

    y_title = rotated_text("Paired change in detector posterior", font(REGULAR, 17), INK)
    layer.alpha_composite(y_title, (18 * SS, int((y_of(y_max) + 10) * SS)))

    image = Image.alpha_composite(image, layer).convert("RGB")
    image = image.resize((W, H), Image.LANCZOS)
    out = OUT_DIR / style["filename"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    image.save(out, dpi=(200, 200))
    print(f"wrote {out}")


def main() -> None:
    rows = load_rows()
    for attack in ATTACKS:
        points = sorted([r for r in rows if r["attack"] == attack],
                        key=lambda r: float(r["mean_actual_changed_word_pct"]))
        if not points:
            raise ValueError(f"No summary rows for attack: {attack}")
        render(attack, points)


if __name__ == "__main__":
    main()
