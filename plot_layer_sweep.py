"""Plot the layer-inflation sweep (30..300 layers).

Series:
  * generated watermarked texts, 30..180 layers (fresh sample at each depth);
  * fixed watermarked texts, rescored at 30..300 layers (controlled);
  * fixed unwatermarked texts, rescored at 30..300 layers (control).

Reads ``layer_inflation/sweep_scores.csv`` and
``layer_inflation/controlled_layers.csv``.  The style follows
``plot_robustness.py``.

Requirements: matplotlib, numpy.

Usage:
    python plot_layer_sweep.py
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("watermarked_texts") / "layer_inflation"
GENERATED = ROOT / "sweep_scores.csv"
CONTROLLED = ROOT / "controlled_layers.csv"
OUT = Path("final") / "figures" / "layer_inflation_sweep.png"

T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056,
    27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def summarise(values: list[float]) -> tuple[float, float, float, float]:
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    half = (T95.get(n - 1, 1.96) * sd / math.sqrt(n)) if n > 1 else 0.0
    return mean, sd, mean - half, mean + half


def load_series(path: Path, text_set: str | None = None) -> dict[int, tuple[float, float, float, float]]:
    grouped: dict[int, list[float]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if text_set is not None and row.get("text_set") != text_set:
                continue
            grouped[int(row["depth"])].append(float(row["mean_g_value"]))
    return {depth: summarise(values) for depth, values in grouped.items()}


def main() -> None:
    generated = load_series(GENERATED)
    controlled_wm = load_series(CONTROLLED, "watermarked")
    controlled_un = load_series(CONTROLLED, "unwatermarked")

    fig, axis = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    y_min, y_max = 0.4975, 0.5060
    axis.set_ylim(y_min, y_max)
    axis.set_xlim(20, 310)

    axis.axhspan(0.5, y_max, color="#2ca02c", alpha=0.07, zorder=0)
    axis.axhspan(y_min, 0.5, color="#d62728", alpha=0.05, zorder=0)
    axis.axhline(0.5, color="black", linewidth=1, linestyle="--", zorder=1)

    def plot_series(series, colour, marker, linestyle, label, filled):
        depths = sorted(series)
        means = [series[d][0] for d in depths]
        lower = [series[d][0] - series[d][2] for d in depths]
        upper = [series[d][3] - series[d][0] for d in depths]
        axis.errorbar(
            depths,
            means,
            yerr=[lower, upper],
            fmt=marker + linestyle,
            color=colour,
            markerfacecolor=colour if filled else "white",
            markeredgecolor=colour,
            markersize=6,
            capsize=3,
            linewidth=1.7,
            label=label,
            zorder=3,
        )

    plot_series(controlled_un, "0.45", "s", ":", "unwatermarked control (fixed texts)", False)
    plot_series(controlled_wm, "#00838f", "s", "--", "watermarked fixed texts (rescored)", False)
    plot_series(generated, "#1f77b4", "o", "-", "watermarked generated texts", True)

    axis.text(
        0.5,
        0.975,
        "↑ higher g = more detectable",
        transform=axis.transAxes,
        ha="center",
        va="top",
        color="#2e7d32",
        fontsize=10.5,
        fontweight="bold",
    )
    axis.text(
        0.5,
        0.025,
        "↓ lower g = less detectable",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        color="#c62828",
        fontsize=9.5,
    )

    # The watermark advantage is the watermarked-unwatermarked gap.
    gap_30 = controlled_wm[30][0] - controlled_un[30][0]
    axis.annotate(
        f"watermark advantage\n≈ {gap_30:+.4f} at 30 layers",
        xy=(30, (controlled_wm[30][0] + controlled_un[30][0]) / 2),
        xytext=(55, 0.5043),
        ha="left",
        va="bottom",
        fontsize=9,
        color="#00695c",
        arrowprops=dict(arrowstyle="-", color="#00695c", linewidth=1.2),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#b2dfdb", alpha=0.95),
        zorder=5,
    )

    axis.set_xticks(list(range(30, 301, 30)))
    axis.set_xlabel("Tournament depth (layers)")
    axis.set_ylabel("Mean g-value")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Layer inflation dilutes the mean g-value toward the unwatermarked control", fontsize=13.5, fontweight="bold")
    axis.set_title(
        "Qwen3-4B-Instruct-2507 · SynthID-Text · 20 texts per depth · "
        "generated 30–180, fixed-text rescoring 30–300",
        fontsize=9,
        color="dimgray",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    print(f"wrote {OUT}")
    for name, series in (("generated", generated), ("fixed-wm", controlled_wm), ("fixed-un", controlled_un)):
        print(name, {d: round(series[d][0], 5) for d in sorted(series)})


if __name__ == "__main__":
    main()
