"""Single-line layer-inflation figures: how far the detection score falls.

Two experiments, one line each, both normalised so the clean 30-layer text is
100%:

``attack`` (default)
    The layer inflation attack as it is actually mounted: texts are
    *regenerated* with 30 + N tournament layers while the detector keeps the 30
    keys it was registered with.  Input: ``attack_fixed_detector.csv``.

``rescored``
    The control experiment: the same 30-layer texts, re-scored with an
    increasing number of keys.  Input: ``controlled_layers.csv``.

Outputs:
    final/figures/layer_inflation_attack_drop.png
    final/figures/layer_inflation_rescore_drop.png

Pillow only, no matplotlib:

    python plot_detection_drop.py [attack|rescored]
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("watermarked_texts") / "layer_inflation"
FIGURES = Path("final") / "figures"

NULL = 0.5  # mean g-value of an unwatermarked text
BASELINE = 30

SS = 2  # supersampling factor
W, H = 1200, 600
LEFT, RIGHT, TOP, BOTTOM = 150, 60, 150, 70

INK = (33, 37, 41)
MUTED = (110, 118, 126)
GRID = (233, 236, 239)
TEAL = (0, 121, 107)
BAND = (198, 40, 40, 14)

FONT_DIR = Path("C:/Windows/Fonts")
REGULAR = FONT_DIR / "segoeui.ttf"
BOLD = FONT_DIR / "segoeuib.ttf"
SEMIBOLD = FONT_DIR / "seguisb.ttf"

SPECS = {
    "attack": {
        "source": ROOT / "attack_fixed_detector.csv",
        "x_col": "generation_depth",
        "y_col": "mean_g_value",
        "filter": None,
        "out": FIGURES / "layer_inflation_attack_drop.png",
        "title": "Layer inflation removes most of the watermark signal",
        "subtitle": "Texts regenerated with 30 + N tournament layers, always scored by the "
                    "original 30-layer detector \u00b7 detection score as % of the clean text",
        "ticks": [99.7, 99.9],
        "x_label": "Tournament depth at generation (layers)",
    },
    "rescored": {
        "source": ROOT / "controlled_layers.csv",
        "x_col": "depth",
        "y_col": "mean_g_value",
        "filter": ("text_set", "watermarked"),
        "out": FIGURES / "layer_inflation_rescore_drop.png",
        "title": "Re-scoring the same text with more layers also dilutes the score",
        "subtitle": "Control experiment: the same 20 clean texts, re-scored with 30\u2013300 "
                    "tournament layers \u00b7 detection score as % of the 30-layer score",
        "ticks": [99.4, 99.7, 100.0],
        "x_label": "Tournament depth used for scoring (layers)",
    },
}


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path if path.exists() else REGULAR), int(size * SS))


def rotated_text(text: str, fnt: ImageFont.FreeTypeFont, fill) -> Image.Image:
    """Render text rotated 90 degrees counter-clockwise (reads bottom-to-top)."""
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.textbbox((0, 0), text, font=fnt)
    tile = Image.new("RGBA", (box[2] - box[0] + 8, box[3] - box[1] + 8), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((4 - box[0], 4 - box[1]), text, font=fnt, fill=fill)
    return tile.rotate(90, expand=True)


def load(spec: dict) -> dict[int, float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    wanted = spec["filter"]
    with spec["source"].open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if wanted and row[wanted[0]] != wanted[1]:
                continue
            depth = int(row[spec["x_col"]])
            if depth > spec.get("max_depth", 10**9):
                continue
            grouped[depth].append(float(row[spec["y_col"]]))
    return {depth: statistics.fmean(values) for depth, values in grouped.items()}


def draw(spec: dict) -> None:
    series = load(spec)
    depths = sorted(series)
    scale = 100.0 / series[BASELINE]
    score = {depth: series[depth] * scale for depth in depths}
    null_pct = NULL * scale

    values = list(score.values()) + [null_pct]
    y_min = min(values) - 0.09
    y_max = max(values) + 0.10

    def x_of(depth: float) -> float:
        return LEFT + (depth - depths[0]) / (depths[-1] - depths[0]) * (W - LEFT - RIGHT)

    def y_of(value: float) -> float:
        return BOTTOM + (1 - (value - y_min) / (y_max - y_min)) * (H - TOP - BOTTOM)

    image = Image.new("RGBA", (W * SS, H * SS), "white")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    canvas = ImageDraw.Draw(layer)

    x_left, x_right = x_of(depths[0]) * SS, x_of(depths[-1]) * SS
    y_bottom, y_top = y_of(y_min) * SS, y_of(y_max) * SS

    # shaded "no watermark detectable" band under the null line
    canvas.rectangle([x_left, y_of(null_pct) * SS, x_right, y_bottom], fill=BAND)

    for tick in spec["ticks"]:
        y = y_of(tick) * SS
        canvas.line([(x_left, y), (x_right, y)], fill=GRID, width=int(1.2 * SS))
    for depth in depths:
        x = x_of(depth) * SS
        canvas.line([(x, y_top), (x, y_bottom)], fill=GRID, width=int(1.2 * SS))

    # null reference line
    y_null = y_of(null_pct) * SS
    dash, gap, cursor = 13 * SS, 8 * SS, x_left
    while cursor < x_right:
        canvas.line([(cursor, y_null), (min(cursor + dash, x_right), y_null)], fill=MUTED, width=int(1.6 * SS))
        cursor += dash + gap

    # the score line
    points = [(x_of(depth) * SS, y_of(score[depth]) * SS) for depth in depths]
    canvas.line(points, fill=TEAL, width=int(3.2 * SS), joint="curve")
    for index, (x, y) in enumerate(points):
        radius = (6.0 if index == 0 else 5.0) * SS
        canvas.ellipse([x - radius, y - radius, x + radius, y + radius],
                       fill="white", outline=TEAL, width=int(2.4 * SS))

    axis_colour = (165, 172, 179)
    canvas.line([(x_left, y_bottom), (x_right, y_bottom)], fill=axis_colour, width=int(1.4 * SS))

    tick_font = font(REGULAR, 19)
    small_font = font(REGULAR, 16)
    for depth in depths:
        x = x_of(depth) * SS
        canvas.line([(x, y_bottom), (x, y_bottom + 6 * SS)], fill=axis_colour, width=int(1.4 * SS))
        canvas.text((x, y_bottom + 12 * SS), str(depth), font=tick_font, fill=MUTED, anchor="ma")
    for tick in spec["ticks"]:
        canvas.text((x_left - 14 * SS, y_of(tick) * SS), f"{tick:.1f}%", font=tick_font,
                    fill=MUTED, anchor="rm")

    title_font = font(BOLD, 31)
    sub_font = font(REGULAR, 17)
    label_font = font(REGULAR, 17)
    label_bold = font(SEMIBOLD, 18)
    axis_font = font(REGULAR, 19)

    canvas.text((LEFT * SS, 28 * SS), spec["title"], font=title_font, fill=INK, anchor="la")
    canvas.text((LEFT * SS, 74 * SS), spec["subtitle"], font=sub_font, fill=MUTED, anchor="la")
    canvas.text((LEFT * SS + (W - LEFT - RIGHT) * SS / 2, (H - 30) * SS),
                spec["x_label"], font=axis_font, fill=INK, anchor="ma")

    canvas.text((points[0][0] + 16 * SS, points[0][1] - 6 * SS), "clean text = 100%",
                font=label_bold, fill=TEAL, anchor="ls")
    canvas.text((x_right - 4 * SS, y_null - 9 * SS), "unwatermarked text (0.500)",
                font=small_font, fill=MUTED, anchor="rs")

    # value of the last point
    canvas.text((points[-1][0], points[-1][1] - 16 * SS), f"{score[depths[-1]]:.2f}%",
                font=label_bold, fill=TEAL, anchor="ms")

    canvas.text((x_left + 12 * SS, y_bottom - 12 * SS),
                "below the dashed line: indistinguishable from unwatermarked text",
                font=small_font, fill=(150, 74, 74), anchor="ls")

    y_title = rotated_text("Detection score (% of clean)", font(REGULAR, 18), INK)
    layer.alpha_composite(y_title, (16 * SS, int((y_of(y_max) + 10) * SS)))

    image = Image.alpha_composite(image, layer).convert("RGB")
    image = image.resize((W, H), Image.LANCZOS)
    spec["out"].parent.mkdir(parents=True, exist_ok=True)
    image.save(spec["out"], dpi=(200, 200))

    print(f"wrote {spec['out']}")
    print(f"{'depth':>6}{'added':>7}{'mean g':>10}{'score %':>10}")
    for depth in depths:
        print(f"{depth:>6}{depth - BASELINE:>7}{series[depth]:>10.5f}{score[depth]:>10.2f}")
    print(f"null level {null_pct:.2f}%  final {score[depths[-1]]:.2f}%  "
          f"margin {score[depths[-1]] - null_pct:+.2f} pp")


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "attack"
    for name in ([which] if which in SPECS else list(SPECS)):
        draw(SPECS[name])


if __name__ == "__main__":
    main()
