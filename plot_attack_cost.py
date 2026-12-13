"""Compare how much detector evidence each attack removes per unit of text change.

Reads the attack summaries, the raw detector scores and the layer-inflation
summary, and renders ``final/figures/attack_cost.png`` with all five attacks on
one scale:

* x: semantic distance from the clean text, ``100 * (1 - cosine similarity)``;
* y: fraction of the clean detector evidence removed.  For the four text edits
  this is ``100 * (1 - mean posterior / clean mean posterior)``; for layer
  inflation it is ``100 * (1 - matched signal_m / matched signal_30)``, because
  the Bayesian detector is only defined for 30 layers.

A point in the upper left is a better attack: more evidence removed for less
meaning changed.  Layer inflation uses the matched mean $g$-value only; the
fixed 30-layer detector is not weakened, which the annotation and caption state.

Usage:  python plot_attack_cost.py
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("watermarked_texts")
ATTACK_SUMMARY = ROOT / "main400" / "closeness_summary.csv"
ATTACK_STATS = ROOT / "main400" / "stats.csv"
SCORES = ROOT / "main400" / "scores.csv"
LAYER_SUMMARY = ROOT / "layer_quality_summary.csv"
LAYER_SCORES = ROOT / "layer_inflation" / "tournament" / "sweep_scores.csv"
OUT = Path("final") / "figures" / "attack_cost.png"

SS = 2
W, H = 1240, 760
LEFT, RIGHT, TOP, BOTTOM = 150, 255, 135, 130

INK = (33, 37, 41)
MUTED = (110, 118, 126)
GRID = (233, 236, 239)
AXIS = (165, 172, 179)

FONT_DIR = Path("C:/Windows/Fonts")
REGULAR = FONT_DIR / "segoeui.ttf"
BOLD = FONT_DIR / "segoeuib.ttf"
SEMIBOLD = FONT_DIR / "seguisb.ttf"

ATTACKS = {
    "paraphrase": {"label": "Paraphrasing", "colour": (0, 121, 107)},
    "word_substitution": {"label": "Word substitution", "colour": (176, 69, 60)},
    "dilution": {"label": "Dilution", "colour": (224, 158, 62)},
    "back_translation": {"label": "Back-translation", "colour": (76, 120, 168)},
    "layer_inflation": {"label": "Layer inflation", "colour": (123, 92, 168)},
}
ORDER = ["paraphrase", "word_substitution", "dilution", "back_translation", "layer_inflation"]


def font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(path if path.exists() else REGULAR), int(size * SS))


def rotated_text(text: str, fnt: ImageFont.FreeTypeFont, fill) -> Image.Image:
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.textbbox((0, 0), text, font=fnt)
    tile = Image.new("RGBA", (box[2] - box[0] + 8, box[3] - box[1] + 8), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((4 - box[0], 4 - box[1]), text, font=fnt, fill=fill)
    return tile.rotate(90, expand=True)


def dashed_line(draw, start, end, fill, width, dash=12, gap=8):
    x1, y1 = start
    x2, y2 = end
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    cursor = 0.0
    while cursor < length:
        stop = min(cursor + dash, length)
        draw.line(
            [(x1 + ux * cursor, y1 + uy * cursor), (x1 + ux * stop, y1 + uy * stop)],
            fill=fill,
            width=width,
        )
        cursor += dash + gap


def load_data():
    clean_scores = []
    with SCORES.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["attack"] == "none":
                clean_scores.append(float(row["watermarked_posterior_probability"]))
    clean_mean = sum(clean_scores) / len(clean_scores)

    attack_points: dict[str, list[dict]] = defaultdict(list)
    posterior_by_condition = {
        (row["attack"], int(row["requested_pct"])): clean_mean + float(row["mean_delta"])
        for row in csv.DictReader(
            ATTACK_STATS.open(newline="", encoding="utf-8-sig")
        )
    }
    with ATTACK_SUMMARY.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = (row["attack"], int(row["requested_pct"]))
            if key not in posterior_by_condition:
                continue
            posterior = posterior_by_condition[key]
            attack_points[row["attack"]].append(
                {
                    "x": 100.0 * float(row["mean_semantic_distance"]),
                    "y": 100.0 * (1.0 - posterior / clean_mean),
                    "budget": int(row["requested_pct"]),
                }
            )

    layer_summary = {
        int(row["depth"]): row
        for row in csv.DictReader(
            LAYER_SUMMARY.open(newline="", encoding="utf-8-sig")
        )
        if row["depth"] != "0" and row["mean_semantic_similarity_to_depth30"]
    }
    g_by_depth: dict[int, list[float]] = defaultdict(list)
    with LAYER_SCORES.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            g_by_depth[int(row["generation_depth"])].append(float(row["mean_g_matched"]))
    g_mean = {depth: sum(values) / len(values) for depth, values in g_by_depth.items()}
    signal_30 = g_mean[30] - 0.5
    layer_points = []
    for depth in sorted(layer_summary):
        row = layer_summary[depth]
        signal = g_mean[depth] - 0.5
        layer_points.append(
            {
                "x": 100.0 * (1.0 - float(row["mean_semantic_similarity_to_depth30"])),
                "y": 100.0 * (1.0 - signal / signal_30),
                "depth": depth,
            }
        )
    return attack_points, layer_points


def render(attack_points: dict[str, list[dict]], layer_points: list[dict]) -> None:
    x_max = 55
    y_min, y_max = -5, 100

    def x_of(value: float) -> float:
        return LEFT + value / x_max * (W - LEFT - RIGHT)

    def y_of(value: float) -> float:
        return TOP + (1 - (value - y_min) / (y_max - y_min)) * (H - TOP - BOTTOM)

    image = Image.new("RGBA", (W * SS, H * SS), "white")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    xticks = list(range(0, x_max + 1, 10))
    yticks = list(range(0, 101, 10))

    for tick in yticks:
        y = y_of(tick) * SS
        draw.line([(LEFT * SS, y), ((W - RIGHT) * SS, y)], fill=GRID, width=int(1.2 * SS))
    for tick in xticks:
        x = x_of(tick) * SS
        draw.line([(x, TOP * SS), (x, (H - BOTTOM) * SS)], fill=GRID, width=int(1.2 * SS))

    y_zero = y_of(0) * SS
    dashed_line(draw, (LEFT * SS, y_zero), ((W - RIGHT) * SS, y_zero), MUTED, int(1.5 * SS))

    title_font = font(BOLD, 27)
    sub_font = font(REGULAR, 14)
    tick_font = font(REGULAR, 18)
    label_font = font(SEMIBOLD, 12)
    axis_font = font(REGULAR, 19)
    note_font = font(REGULAR, 13)

    # Lines and markers.
    for attack in ORDER[:4]:
        colour = ATTACKS[attack]["colour"]
        series = sorted(attack_points[attack], key=lambda point: point["budget"])
        coords = [(x_of(point["x"]) * SS, y_of(point["y"]) * SS) for point in series]
        draw.line(coords, fill=colour, width=int(2.6 * SS), joint="curve")
        for (x, y), point in zip(coords, series):
            draw.ellipse(
                [x - 5 * SS, y - 5 * SS, x + 5 * SS, y + 5 * SS],
                fill="white",
                outline=colour,
                width=int(2.1 * SS),
            )
            if point["budget"] == 75 or (
                point["budget"] == 50 and attack in ("dilution", "word_substitution")
            ):
                draw.text(
                    (x + 8 * SS, y - 7 * SS),
                    f"{point['budget']}%",
                    font=label_font,
                    fill=colour,
                    anchor="ls",
                )

    # Layer inflation: dashed line and diamond markers.
    colour = ATTACKS["layer_inflation"]["colour"]
    coords = [(x_of(point["x"]) * SS, y_of(point["y"]) * SS) for point in layer_points]
    for first, second in zip(coords, coords[1:]):
        dashed_line(draw, first, second, colour, int(2.8 * SS), dash=10 * SS, gap=7 * SS)
    for (x, y), point in zip(coords, layer_points):
        radius = 6 * SS
        draw.polygon(
            [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)],
            fill="white",
            outline=colour,
        )
        if point["depth"] in (60, 120, 180):
            draw.text(
                (x - 10 * SS, y),
                f"m={point['depth']}",
                font=label_font,
                fill=colour,
                anchor="rm",
            )

    # Axes and ticks.
    draw.line([(LEFT * SS, (H - BOTTOM) * SS), ((W - RIGHT) * SS, (H - BOTTOM) * SS)],
              fill=AXIS, width=int(1.4 * SS))
    for tick in xticks:
        x = x_of(tick) * SS
        draw.line([(x, (H - BOTTOM) * SS), (x, (H - BOTTOM) * SS + 6 * SS)],
                  fill=AXIS, width=int(1.4 * SS))
        draw.text((x, (H - BOTTOM) * SS + 16 * SS), str(tick), font=tick_font,
                  fill=MUTED, anchor="ma")
    for tick in yticks:
        draw.text((LEFT * SS - 14 * SS, y_of(tick) * SS), str(tick),
                  font=tick_font, fill=MUTED, anchor="rm")

    draw.text((LEFT * SS, 28 * SS),
              "Layer inflation removes the most evidence for the least text change",
              font=title_font, fill=INK, anchor="la")
    draw.text((LEFT * SS, 72 * SS),
              "Evidence removed vs semantic distance \u00b7 edits: posterior; "
              "layer: matched signal \u00b7 points at 10/25/50/75%",
              font=sub_font, fill=MUTED, anchor="la")
    draw.text((LEFT * SS + (W - LEFT - RIGHT) * SS / 2, (H - BOTTOM) * SS + 44 * SS),
              "Semantic distance from clean text (%, 1 \u2212 cosine similarity)",
              font=axis_font, fill=INK, anchor="ma")
    draw.text((LEFT * SS, (H - BOTTOM) * SS + 76 * SS),
              "Up and to the left is a better attack. Layer inflation (dashed) weakens only the "
              "matched mean-g score; the fixed 30-layer detector is unaffected.",
              font=note_font, fill=MUTED, anchor="la")

    y_title = rotated_text("Detector evidence removed (%)", font(REGULAR, 17), INK)
    layer.alpha_composite(y_title, (18 * SS, int((y_of(y_max) + 8) * SS)))

    # Legend, lower right.
    legend_x = W - RIGHT + 18
    legend_y = H - BOTTOM - 5 * 27 + 6
    for index, attack in enumerate(ORDER):
        y = (legend_y + index * 27) * SS
        colour = ATTACKS[attack]["colour"]
        if attack == "layer_inflation":
            dashed_line(draw, (legend_x * SS, y), ((legend_x + 26) * SS, y),
                        colour, int(3 * SS), dash=7 * SS, gap=5 * SS)
            radius = 4 * SS
            draw.polygon(
                [(legend_x * SS + 13 * SS, y - radius),
                 (legend_x * SS + 13 * SS + radius, y),
                 (legend_x * SS + 13 * SS, y + radius),
                 (legend_x * SS + 13 * SS - radius, y)],
                fill="white", outline=colour,
            )
        else:
            draw.line([(legend_x * SS, y), ((legend_x + 26) * SS, y)],
                      fill=colour, width=int(3 * SS))
            draw.ellipse([(legend_x + 10) * SS, y - 4 * SS, (legend_x + 18) * SS, y + 4 * SS],
                         fill="white", outline=colour, width=int(2 * SS))
        draw.text(((legend_x + 36) * SS, y), ATTACKS[attack]["label"],
                  font=font(REGULAR, 15), fill=INK, anchor="lm")

    # Mark the layer-only caveat near its vertical stack.
    draw.text((x_of(8) * SS, y_of(96) * SS),
              "matched score only", font=note_font,
              fill=ATTACKS["layer_inflation"]["colour"], anchor="la")

    image = Image.alpha_composite(image, layer).convert("RGB")
    image = image.resize((W, H), Image.LANCZOS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, dpi=(200, 200))
    print(f"wrote {OUT}")


def main() -> None:
    attack_points, layer_points = load_data()
    render(attack_points, layer_points)


if __name__ == "__main__":
    main()
