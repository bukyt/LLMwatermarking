"""Plot paired SynthID detection-score changes against measured attack disruption.

Run from the project directory:
    python plot_robustness.py

Outputs:
    watermarked_texts/detection_delta_by_disruption.png
    watermarked_texts/detection_delta_summary.csv
"""

import argparse
import csv
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

DEFAULT_SCORE_FILE = Path("watermarked_texts") / "scores.csv"
DEFAULT_PLOT_FILE = Path("watermarked_texts") / "detection_delta_by_disruption.png"
DEFAULT_SUMMARY_FILE = Path("watermarked_texts") / "detection_delta_summary.csv"
BOOTSTRAP_ITERATIONS = 5000
SEED = 2026


def load_scores(path: Path) -> tuple[dict[str, float], list[dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Score CSV not found: {path}")

    required = {
        "text_id",
        "attack",
        "requested_pct",
        "actual_changed_word_pct",
        "watermarked_posterior_probability",
    }
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    baselines: dict[str, float] = {}
    attacks: list[dict[str, str]] = []
    for row in rows:
        try:
            score = float(row["watermarked_posterior_probability"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid detector score for {row['text_id']}: {row}") from exc
        if not math.isfinite(score):
            raise ValueError(f"Non-finite detector score for {row['text_id']}: {score}")
        if not 0 <= score <= 1:
            raise ValueError(f"Detector posterior outside [0, 1]: {row['text_id']}={score}")

        if row["attack"] == "none":
            if row["text_id"] in baselines:
                raise ValueError(f"Duplicate baseline row for {row['text_id']}.")
            baselines[row["text_id"]] = score
        else:
            attacks.append(row)

    if not baselines:
        raise ValueError(f"No clean baseline rows found in {path}.")
    if not attacks:
        raise ValueError(f"No attack rows found in {path}.")
    return baselines, attacks


def bootstrap_mean_ci(values: list[float], seed: int) -> tuple[float, float]:
    if not values:
        raise ValueError("Cannot calculate a confidence interval for an empty sample.")
    if len(values) == 1:
        return values[0], values[0]

    rng = random.Random(seed)
    sample_count = len(values)
    means = sorted(
        statistics.fmean(rng.choices(values, k=sample_count))
        for _ in range(BOOTSTRAP_ITERATIONS)
    )
    lower = means[int(0.025 * (BOOTSTRAP_ITERATIONS - 1))]
    upper = means[int(0.975 * (BOOTSTRAP_ITERATIONS - 1))]
    return lower, upper


def summarize(
    baselines: dict[str, float],
    attacks: list[dict[str, str]],
) -> list[dict[str, float | int | str]]:
    grouped: dict[tuple[str, int], list[dict[str, float]]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()

    for row in attacks:
        text_id = row["text_id"]
        if text_id not in baselines:
            raise ValueError(f"Attack result has no matching clean baseline: {text_id}.")
        try:
            requested_pct = int(row["requested_pct"])
            actual_pct = float(row["actual_changed_word_pct"])
            score = float(row["watermarked_posterior_probability"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid attack measurement for {text_id}: {row}") from exc
        if not math.isfinite(actual_pct) or actual_pct < 0:
            raise ValueError(f"Invalid measured disruption for {text_id}: {actual_pct}")
        key = (text_id, row["attack"], requested_pct)
        if key in seen:
            raise ValueError(f"Duplicate attack result: {key}")
        seen.add(key)
        grouped[(row["attack"], requested_pct)].append(
            {
                "actual_pct": actual_pct,
                "baseline": baselines[text_id],
                "score": score,
                "delta": score - baselines[text_id],
            }
        )

    summaries: list[dict[str, float | int | str]] = []
    for group_index, ((attack, requested_pct), samples) in enumerate(
        sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1]))
    ):
        deltas = [sample["delta"] for sample in samples]
        lower, upper = bootstrap_mean_ci(deltas, SEED + group_index)
        summaries.append(
            {
                "attack": attack,
                "requested_pct": requested_pct,
                "n_texts": len(samples),
                "mean_actual_changed_word_pct": statistics.fmean(
                    sample["actual_pct"] for sample in samples
                ),
                "mean_baseline_posterior": statistics.fmean(
                    sample["baseline"] for sample in samples
                ),
                "mean_attacked_posterior": statistics.fmean(
                    sample["score"] for sample in samples
                ),
                "mean_delta": statistics.fmean(deltas),
                "delta_ci95_lower": lower,
                "delta_ci95_upper": upper,
            }
        )
    return summaries


def save_summary(path: Path, summaries: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "attack",
        "requested_pct",
        "n_texts",
        "mean_actual_changed_word_pct",
        "mean_baseline_posterior",
        "mean_attacked_posterior",
        "mean_delta",
        "delta_ci95_lower",
        "delta_ci95_upper",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow(
                {
                    key: round(value, 6) if isinstance(value, float) else value
                    for key, value in row.items()
                }
            )


def create_plot(
    path: Path,
    summaries: list[dict[str, float | int | str]],
    baseline_count: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    attacks = sorted({str(row["attack"]) for row in summaries})
    colors = plt.get_cmap("tab10")
    fig, axis = plt.subplots(figsize=(11, 6.5), constrained_layout=True)

    for index, attack in enumerate(attacks):
        points = sorted(
            (row for row in summaries if row["attack"] == attack),
            key=lambda row: float(row["mean_actual_changed_word_pct"]),
        )
        x_values = [float(row["mean_actual_changed_word_pct"]) for row in points]
        y_values = [float(row["mean_delta"]) for row in points]
        lower_errors = [
            max(0.0, y - float(row["delta_ci95_lower"]))
            for row, y in zip(points, y_values)
        ]
        upper_errors = [
            max(0.0, float(row["delta_ci95_upper"]) - y)
            for row, y in zip(points, y_values)
        ]
        axis.errorbar(
            x_values,
            y_values,
            yerr=[lower_errors, upper_errors],
            color=colors(index),
            marker="o",
            linewidth=1.8,
            markersize=5,
            capsize=3,
            label=attack.replace("_", " "),
        )
        for row, x, y in zip(points, x_values, y_values):
            axis.annotate(
                f"{int(row['requested_pct'])}%",
                (x, y),
                xytext=(3, 5),
                textcoords="offset points",
                fontsize=7,
                color=colors(index),
            )

    axis.axhline(0, color="black", linewidth=1, linestyle="--")
    axis.set_xlabel("Mean measured changed words (%)")
    axis.set_ylabel("Paired change in detector posterior\n(attacked − same text's clean baseline)")
    axis.set_title(
        "SynthID detection-score change by attack disruption\n"
        f"Mean across texts; 95% bootstrap CI (n={baseline_count} clean texts)"
    )
    axis.grid(True, alpha=0.25)
    axis.legend(title="Attack", loc="best")
    axis.text(
        0.01,
        0.02,
        "Negative values indicate reduced detector confidence. "
        "Intervals are bootstrap confidence intervals for the mean paired change.",
        transform=axis.transAxes,
        fontsize=8,
        color="dimgray",
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORE_FILE)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PLOT_FILE)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY_FILE)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        baselines, attack_rows = load_scores(args.scores)
        summaries = summarize(baselines, attack_rows)
        save_summary(args.summary, summaries)
        create_plot(args.plot, summaries, len(baselines))
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Plot saved: {args.plot}")
    print(f"Summary saved: {args.summary}")
    print(f"Clean texts: {len(baselines)}; attack results: {len(attack_rows)}")


if __name__ == "__main__":
    main()
