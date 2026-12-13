"""Plot how much text the layer-inflation attack preserves.

Reads ``watermarked_texts/layer_quality_summary.csv`` and renders
``final/figures/layer_preservation.png`` in the same Pillow style as the other
robustness figures.  The reference is the clean 30-layer text for the same
prompt; the curve shows semantic similarity, ROUGE-L and word 5-gram retention
for a text generated at depth m.

Usage:  python plot_layer_preservation.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SUMMARY = Path("watermarked_texts") / "layer_quality_summary.csv"
OUT = Path("final") / "figures" / "layer_preservation.png"

SS = 2
W, H = 1240, 660
LEFT, RIGHT, TOP, BOTTOM = 150, 250, 130, 105

INK = (33, 37, 41)
MUTED = (110, 118, 126)
GRID = (233, 236, 239)
AXIS = (165, 172, 179)

FONT_DIR = Path("C:/Windows/Fonts")
REGULAR = FONT_DIR / "segoeui.ttf"
BOLD = FONT_DIR / "segoeuib.ttf"
SEMIBOLD = FONT_DIR / "seguisb.ttf"

METRICS = {
    "semantic_similarity_to_depth30": {
        "label": "Semantic similarity",
        "colour": (0, 121, 107),
    },
    "rouge_l_to_depth30": {"label": "ROUGE-L", "colour": (76, 120, 168)},
    "context5_retention_to_depth30": {
        "label": "5-gram retention",
        "colour": (224, 158, 62),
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
        rows = [
            row
            for row in csv.DictReader(stream)
            if row["depth"] != "0"
            and row["mean_semantic_similarity_to_depth30"]
        ]
    return sorted(rows, key=lambda row: int(row["depth"]))


def render(rows: list[dict]) -> None:
    depths = [int(row["depth"]) for row in rows]
    values = {
        metric: [float(row[f"mean_{metric}"]) for row in rows]
        for metric in METRICS
    }

    x_min, x_max = 25, 185
    y_min, y_max = 0.55, 1.02

    def x_of(depth: float) -> float:
        return LEFT + (depth - x_min) / (x_max - x_min) * (W - LEFT - RIGHT)

    def y_of(value: float) -> float:
        return TOP + (1 - (value - y_min) / (y_max - y_min)) * (H - TOP - BOTTOM)

    image = Image.new("RGBA", (W * SS, H * SS), "white")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    xticks = [30, 60, 90, 120, 150, 180]
    yticks = [value / 100 for value in range(55, 101, 5)]

    for tick in yticks:
        y = y_of(tick) * SS
        draw.line([(LEFT * SS, y), ((W - RIGHT) * SS, y)], fill=GRID, width=int(1.2 * SS))
    for tick in xticks:
        x = x_of(tick) * SS
        draw.line([(x, TOP * SS), (x, (H - BOTTOM) * SS)], fill=GRID, width=int(1.2 * SS))

    title_font = font(BOLD, 28)
    sub_font = font(REGULAR, 15)
    tick_font = font(REGULAR, 18)
    label_font = font(SEMIBOLD, 13)
    axis_font = font(REGULAR, 19)
    note_font = font(REGULAR, 14)

    # Mark the near-deterministic region with a dashed boundary so the grid
    # stays visible across the whole plot.
    x90 = x_of(90) * SS
    cursor = TOP * SS
    while cursor < (H - BOTTOM) * SS:
        draw.line(
            [(x90, cursor), (x90, min(cursor + 10 * SS, (H - BOTTOM) * SS))],
            fill=AXIS,
            width=int(1.2 * SS),
        )
        cursor += 18 * SS
    draw.text(
        (x90 + 10 * SS, TOP * SS + 10 * SS),
        "90\u2013180: repeated texts",
        font=font(REGULAR, 14),
        fill=MUTED,
        anchor="la",
    )

    for metric, style in METRICS.items():
        colour = style["colour"]
        coords = [(x_of(depth) * SS, y_of(value) * SS) for depth, value in zip(depths, values[metric])]
        draw.line(coords, fill=colour, width=int(2.8 * SS), joint="curve")
        for (x, y), value in zip(coords, values[metric]):
            draw.ellipse(
                [x - 5 * SS, y - 5 * SS, x + 5 * SS, y + 5 * SS],
                fill="white",
                outline=colour,
                width=int(2.2 * SS),
            )
        # Label the 60 and 180 ends to keep the plot readable.
        for index in (1, len(coords) - 1):
            x, y = coords[index]
            draw.text(
                (x + 8 * SS, y - 7 * SS),
                f"{values[metric][index]:.2f}",
                font=label_font,
                fill=colour,
                anchor="ls",
            )

    draw.line([(LEFT * SS, (H - BOTTOM) * SS), ((W - RIGHT) * SS, (H - BOTTOM) * SS)],
              fill=AXIS, width=int(1.4 * SS))
    for tick in xticks:
        x = x_of(tick) * SS
        draw.line([(x, (H - BOTTOM) * SS), (x, (H - BOTTOM) * SS + 6 * SS)],
                  fill=AXIS, width=int(1.4 * SS))
        draw.text((x, (H - BOTTOM) * SS + 16 * SS), str(tick), font=tick_font,
                  fill=MUTED, anchor="ma")
    for tick in yticks:
        draw.text((LEFT * SS - 14 * SS, y_of(tick) * SS), f"{tick:.2f}",
                  font=tick_font, fill=MUTED, anchor="rm")

    draw.text((LEFT * SS, 30 * SS),
              "Layer inflation preserves most of the original text",
              font=title_font, fill=INK, anchor="la")
    draw.text((LEFT * SS, 76 * SS),
              "Similarity of the depth-m generation to the depth-30 text "
              "\u00b7 20 texts",
              font=sub_font, fill=MUTED, anchor="la")
    draw.text((LEFT * SS + (W - LEFT - RIGHT) * SS / 2, (H - BOTTOM) * SS + 44 * SS),
              "Tournament depth m (layers)", font=axis_font, fill=INK, anchor="ma")
    draw.text((LEFT * SS, (H - BOTTOM) * SS + 74 * SS),
              "Right of the dashed line (90\u2013180) the same texts mostly repeat: the sampler is "
              "effectively deterministic there. Word count and distinct-2 stay flat.",
              font=note_font, fill=MUTED, anchor="la")

    y_title = rotated_text("Similarity to the depth-30 text", font(REGULAR, 17), INK)
    layer.alpha_composite(y_title, (18 * SS, int((y_of(y_max) + 8) * SS)))

    legend_x = W - RIGHT + 22
    legend_y = H - BOTTOM - 3 * 30 - 4
    for index, (metric, style) in enumerate(METRICS.items()):
        y = (legend_y + index * 30) * SS
        colour = style["colour"]
        draw.line([(legend_x * SS, y), ((legend_x + 26) * SS, y)],
                  fill=colour, width=int(3 * SS))
        draw.ellipse([(legend_x + 10) * SS, y - 4 * SS, (legend_x + 18) * SS, y + 4 * SS],
                     fill="white", outline=colour, width=int(2 * SS))
        draw.text(((legend_x + 36) * SS, y), style["label"],
                  font=font(REGULAR, 15), fill=INK, anchor="lm")

    image = Image.alpha_composite(image, layer).convert("RGB")
    image = image.resize((W, H), Image.LANCZOS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, dpi=(200, 200))
    print(f"wrote {OUT}")


def main() -> None:
    render(load_rows())


if __name__ == "__main__":
    main()
