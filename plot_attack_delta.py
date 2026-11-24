"""Paired detector-score change by attack disruption, in the shared figure style.

Reads ``watermarked_texts/scores.csv``, computes the paired change
``q(attacked) - q(clean)`` per text and the 95% bootstrap CI of the mean per
(attack, requested disruption), writes
``watermarked_texts/detection_delta_summary.csv`` and renders
``final/figures/attack_delta.png`` with Pillow (same style as
``plot_attack_tpr.py`` and ``plot_tournament_sweep.py``).

Usage:  python plot_attack_delta.py
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA = Path("watermarked_texts") / "scores.csv"
SUMMARY = Path("watermarked_texts") / "detection_delta_summary.csv"
OUT = Path("final") / "figures" / "attack_delta.png"

BOOTSTRAP_ITERATIONS = 5000
SEED = 2026

SS = 2
W, H = 1240, 640
LEFT, RIGHT, TOP, BOTTOM = 150, 210, 130, 85

INK = (33, 37, 41)
MUTED = (110, 118, 126)
GRID = (233, 236, 239)
AXIS = (165, 172, 179)

FONT_DIR = Path("C:/Windows/Fonts")
REGULAR = FONT_DIR / "segoeui.ttf"
BOLD = FONT_DIR / "segoeuib.ttf"
SEMIBOLD = FONT_DIR / "seguisb.ttf"

LABELS = {
    "back_translation": "Back-translation",
    "dilution": "Dilution",
    "paraphrase": "Paraphrase",
    "word_substitution": "Word substitution",
}
COLOURS = {
    "back_translation": (76, 120, 168),
    "dilution": (224, 158, 62),
    "paraphrase": (0, 121, 107),
    "word_substitution": (176, 69, 60),
}
ORDER = ["paraphrase", "word_substitution", "dilution", "back_translation"]


def font(path, size):
    return ImageFont.truetype(str(path if path.exists() else REGULAR), int(size * SS))


def rotated_text(text, fnt, fill):
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.textbbox((0, 0), text, font=fnt)
    tile = Image.new("RGBA", (box[2] - box[0] + 8, box[3] - box[1] + 8), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((4 - box[0], 4 - box[1]), text, font=fnt, fill=fill)
    return tile.rotate(90, expand=True)


def bootstrap_ci(values, seed):
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values)))
                   for _ in range(BOOTSTRAP_ITERATIONS))
    return means[int(0.025 * (BOOTSTRAP_ITERATIONS - 1))], means[int(0.975 * (BOOTSTRAP_ITERATIONS - 1))]


def compute():
    baselines, attacks = {}, []
    with DATA.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            score = float(row["watermarked_posterior_probability"])
            if row["attack"] == "none":
                baselines[row["text_id"]] = score
            else:
                attacks.append(row)

    grouped = defaultdict(list)
    for row in attacks:
        key = (row["attack"], int(row["requested_pct"]))
        grouped[key].append({
            "actual": float(row["actual_changed_word_pct"]),
            "delta": float(row["watermarked_posterior_probability"]) - baselines[row["text_id"]],
        })

    rows = []
    for index, ((attack, pct), samples) in enumerate(
            sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1]))):
        deltas = [s["delta"] for s in samples]
        low, high = bootstrap_ci(deltas, SEED + index)
        rows.append({
            "attack": attack,
            "requested_pct": pct,
            "n_texts": len(samples),
            "mean_actual_changed_word_pct": statistics.fmean(s["actual"] for s in samples),
            "mean_delta": statistics.fmean(deltas),
            "delta_ci95_lower": low,
            "delta_ci95_upper": high,
        })
    return rows


def main():
    rows = compute()
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    fields = ["attack", "requested_pct", "n_texts", "mean_actual_changed_word_pct",
              "mean_delta", "delta_ci95_lower", "delta_ci95_upper"]
    with SUMMARY.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})

    xs = [r["mean_actual_changed_word_pct"] for r in rows]
    lows = [r["delta_ci95_lower"] for r in rows]
    highs = [r["delta_ci95_upper"] for r in rows]
    x_max = max(xs) + 5
    y_min = min(lows + [-0.05]) - 0.03
    y_max = max(highs + [0.05]) + 0.03

    def x_of(value):
        return LEFT + value / x_max * (W - LEFT - RIGHT)

    def y_of(value):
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

    # zero line
    y_zero = y_of(0) * SS
    dash, gap, cursor = 12 * SS, 7 * SS, LEFT * SS
    while cursor < (W - RIGHT) * SS:
        draw.line([(cursor, y_zero), (min(cursor + dash, (W - RIGHT) * SS), y_zero)],
                  fill=MUTED, width=int(1.6 * SS))
        cursor += dash + gap

    title_font = font(BOLD, 30)
    sub_font = font(REGULAR, 17)
    tick_font = font(REGULAR, 18)
    leg_font = font(REGULAR, 18)
    label_font = font(SEMIBOLD, 15)
    axis_font = font(REGULAR, 19)

    for attack in ORDER:
        points = sorted([r for r in rows if r["attack"] == attack],
                        key=lambda r: r["mean_actual_changed_word_pct"])
        colour = COLOURS[attack]
        # error bars
        for r in points:
            x = x_of(r["mean_actual_changed_word_pct"]) * SS
            draw.line([(x, y_of(r["delta_ci95_lower"]) * SS), (x, y_of(r["delta_ci95_upper"]) * SS)],
                      fill=colour, width=int(1.8 * SS))
            for bound in (r["delta_ci95_lower"], r["delta_ci95_upper"]):
                yb = y_of(bound) * SS
                draw.line([(x - 5 * SS, yb), (x + 5 * SS, yb)], fill=colour, width=int(1.8 * SS))
        # line
        pts = [(x_of(r["mean_actual_changed_word_pct"]) * SS, y_of(r["mean_delta"]) * SS) for r in points]
        draw.line(pts, fill=colour, width=int(2.6 * SS), joint="curve")
        for x, y in pts:
            draw.ellipse([x - 5 * SS, y - 5 * SS, x + 5 * SS, y + 5 * SS], fill="white", outline=colour,
                         width=int(2.2 * SS))
        # pct label on the last point
        last = points[-1]
        draw.text((x_of(last["mean_actual_changed_word_pct"]) * SS + 10 * SS,
                   y_of(last["mean_delta"]) * SS - 3 * SS),
                  f"{last['requested_pct']}%", font=label_font, fill=colour, anchor="ls")

    # axes
    draw.line([(LEFT * SS, (H - BOTTOM) * SS), ((W - RIGHT) * SS, (H - BOTTOM) * SS)],
              fill=AXIS, width=int(1.4 * SS))
    for tick in xticks:
        x = x_of(tick) * SS
        draw.line([(x, (H - BOTTOM) * SS), (x, (H - BOTTOM) * SS + 6 * SS)], fill=AXIS, width=int(1.4 * SS))
        draw.text((x, (H - BOTTOM) * SS + 12 * SS), str(tick), font=tick_font, fill=MUTED, anchor="ma")
    for tick in yticks:
        draw.text((LEFT * SS - 14 * SS, y_of(tick) * SS), f"{(0.0 if tick == 0 else tick):.1f}",
                  font=tick_font, fill=MUTED, anchor="rm")

    draw.text((LEFT * SS, 28 * SS), "Every attack reduces detector confidence as disruption grows",
              font=title_font, fill=INK, anchor="la")
    draw.text((LEFT * SS, 74 * SS),
              "Paired change in detector posterior vs measured disruption \u00b7 95% bootstrap CI \u00b7 20 texts",
              font=sub_font, fill=MUTED, anchor="la")
    draw.text((LEFT * SS + (W - LEFT - RIGHT) * SS / 2, (H - 26) * SS),
              "Mean measured disruption (%)", font=axis_font, fill=INK, anchor="ma")

    # legend (right)
    legend_x = (W - RIGHT + 24) * SS
    legend_y = (TOP + 10) * SS
    draw.text((legend_x, legend_y - 26 * SS), "Attack", font=font(SEMIBOLD, 17), fill=INK, anchor="ls")
    for index, attack in enumerate(ORDER):
        y = legend_y + index * 34 * SS
        draw.line([(legend_x, y), (legend_x + 26 * SS, y)], fill=COLOURS[attack], width=int(2.6 * SS))
        draw.ellipse([legend_x + 9 * SS, y - 4 * SS, legend_x + 17 * SS, y + 4 * SS],
                     fill="white", outline=COLOURS[attack], width=int(2 * SS))
        draw.text((legend_x + 34 * SS, y), LABELS[attack], font=leg_font, fill=INK, anchor="lm")

    y_title = rotated_text("Paired change in detector posterior", font(REGULAR, 17), INK)
    layer.alpha_composite(y_title, (18 * SS, int((y_of(y_max) + 10) * SS)))

    image = Image.alpha_composite(image, layer).convert("RGB")
    image = image.resize((W, H), Image.LANCZOS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT, dpi=(200, 200))
    print(f"wrote {OUT}")
    print(f"wrote {SUMMARY}")
    for attack in ORDER:
        for r in sorted([r for r in rows if r["attack"] == attack], key=lambda r: r["requested_pct"]):
            print(f"  {attack:18s} {r['requested_pct']:3d}%  changed={r['mean_actual_changed_word_pct']:5.1f}  "
                  f"delta={r['mean_delta']:+.3f} [{r['delta_ci95_lower']:+.3f},{r['delta_ci95_upper']:+.3f}]")


if __name__ == "__main__":
    main()
