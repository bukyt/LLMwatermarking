"""Bar chart of TPR at 1% FPR before and after each attack at 50% disruption."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

DATA = Path("watermarked_texts") / "tpr_by_attack.csv"
OUT = Path("final") / "figures" / "attack_tpr.png"

LABELS = {
    "none": "Clean",
    "paraphrase": "Paraphrase",
    "back_translation": "Back-translation",
    "dilution": "Dilution",
    "word_substitution": "Word substitution",
}
ORDER = list(LABELS)


def main() -> None:
    with DATA.open(newline="", encoding="utf-8") as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if int(row["requested_pct"]) in (0, 50)
        ]
    by_attack = {row["attack"]: row for row in rows}
    clean = float(by_attack["none"]["tpr_pct"])

    attacks = [name for name in ORDER if name != "none"]
    labels = [LABELS[name] for name in attacks]
    values = [float(by_attack[name]["tpr_pct"]) for name in attacks]
    changes = [value - clean for value in values]
    colours = ["#d9534f", "#e07b39", "#c95a2a", "#b22222"]

    fig, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    bars = axis.bar(labels, values, color=colours, width=0.62, zorder=2)
    axis.axhline(clean, color="#4c72b0", linestyle="--", linewidth=1.4, zorder=1,
                 label=f"clean text ({clean:.0f}%)")
    axis.axhline(0, color="black", linewidth=0.8)

    for bar, value, change in zip(bars, values, changes):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2,
            f"{value:.0f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#333333",
        )
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value / 2,
            f"{change:+.0f} pp",
            ha="center",
            va="center",
            fontsize=10,
            color="white",
            fontweight="bold",
        )

    axis.set_ylim(0, 100)
    axis.set_ylabel("TPR @ 1% FPR (%)")
    axis.set_title(
        "Detection rate at 1% FPR before and after each attack\n"
        "(50% requested disruption; clean = 60%)",
        fontsize=12.5,
        fontweight="bold",
    )
    axis.grid(axis="y", alpha=0.25, zorder=0)
    axis.legend(loc="upper right", fontsize=9, frameon=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
