"""Analyze the 400-token corpus: 1% FPR TPR, AUC, deltas and RQ1 prefixes."""

from __future__ import annotations

import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from scipy import stats

ROOT = Path("watermarked_texts") / "main400"
# Published same-model-matched/key-a thresholds at 1% FPR.
PUBLISHED = {50: 0.8250, 100: 0.8836, 200: 0.9108, 400: 0.8836}
BOOTSTRAP = 5000
SEED = 2026


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values: list[float], seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP))
    return means[int(0.025 * (BOOTSTRAP - 1))], means[int(0.975 * (BOOTSTRAP - 1))]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def auc(positives: list[float], negatives: list[float]) -> float:
    combined = [(value, 1) for value in positives] + [(value, 0) for value in negatives]
    combined.sort()
    ranks = {}
    index = 0
    while index < len(combined):
        stop = index
        while stop + 1 < len(combined) and combined[stop + 1][0] == combined[index][0]:
            stop += 1
        ranks[combined[index][0]] = (index + 1 + stop + 1) / 2
        index = stop + 1
    rank_sum = sum(ranks[value] for value, label in combined if label == 1)
    return (rank_sum - len(positives) * (len(positives) + 1) / 2) / (len(positives) * len(negatives))


def main() -> None:
    rows = read_csv(ROOT / "scores.csv")
    clean = {row["text_id"]: float(row["posterior"]) for row in rows if row["attack"] == "none"}
    null = [float(row["posterior"]) for row in rows if row["attack"] == "null"]
    dilution_null: dict[int, list[float]] = defaultdict(list)
    for row in read_csv(ROOT / "dilution_null_scores.csv"):
        dilution_null[int(row["requested_pct"])].append(float(row["posterior"]))
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["attack"] not in ("none", "null"):
            grouped[(row["attack"], int(row["requested_pct"]))].append(row)

    threshold_published = PUBLISHED[400]
    ordered_null = sorted(null, reverse=True)
    threshold_local = ordered_null[max(0, int(0.01 * len(ordered_null)))]
    print(f"null n={len(null)} published={threshold_published:.4f} local={threshold_local:.4f}")

    clean_pass = {text_id: score > threshold_published for text_id, score in clean.items()}
    print(f"clean TPR published {sum(clean_pass.values())}/{len(clean_pass)}")

    stats_rows = []
    for index, ((attack, pct), group) in enumerate(sorted(grouped.items())):
        group = [row for row in group if row["text_id"] in clean]
        scores = [float(row["posterior"]) for row in group]
        deltas = [float(row["posterior"]) - clean[row["text_id"]] for row in group]
        if attack == "dilution":
            negatives = dilution_null[pct]
            ordered = sorted(negatives, reverse=True)
            threshold = ordered[max(0, int(0.01 * len(ordered)))]
            null_source = "dilution-mixture"
        else:
            negatives = null
            threshold = threshold_published
            null_source = "qwen-400"
        detected = [score > threshold for score in scores]
        low, high = bootstrap_ci(deltas, SEED + index)
        p_value = stats.ttest_1samp(deltas, 0).pvalue
        stats_rows.append(
            {
                "attack": attack,
                "requested_pct": pct,
                "n_texts": len(group),
                "threshold": threshold,
                "null_source": null_source,
                "tpr_published": sum(detected) / len(detected),
                "tpr_ci_lower": wilson(sum(detected), len(detected))[0],
                "tpr_ci_upper": wilson(sum(detected), len(detected))[1],
                "mean_delta": statistics.fmean(deltas),
                "delta_ci_lower": low,
                "delta_ci_upper": high,
                "delta_p": p_value,
                "auc": auc(scores, negatives),
            }
        )
    write_csv(ROOT / "stats.csv", stats_rows)

    # RQ1 prefix curve.
    prefix_rows = read_csv(ROOT / "prefix_scores.csv")
    by_kind: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in prefix_rows:
        by_kind[(row["kind"], int(row["length"]))].append(float(row["posterior"]))
    rq1_rows = []
    for length in (50, 100, 200, 300, 400):
        base_scores = by_kind[("base", length)]
        null_scores = by_kind[("null", length)]
        if not base_scores or not null_scores:
            continue
        local = sorted(null_scores, reverse=True)[max(0, int(0.01 * len(null_scores)))]
        published = PUBLISHED.get(length, local)
        detected = [score > published for score in base_scores]
        rq1_rows.append(
            {
                "length": length,
                "n_texts": len(base_scores),
                "n_null": len(null_scores),
                "threshold_published": published,
                "threshold_local": local,
                "tpr_published": sum(detected) / len(detected),
                "tpr_ci_lower": wilson(sum(detected), len(detected))[0],
                "tpr_ci_upper": wilson(sum(detected), len(detected))[1],
                "auc": auc(base_scores, null_scores),
            }
        )
    write_csv(ROOT / "rq1.csv", rq1_rows)

    # Pairwise 50% tests.
    pairs = [
        ("word_substitution", "paraphrase"),
        ("word_substitution", "back_translation"),
        ("paraphrase", "back_translation"),
    ]
    pair_rows = []
    for index, (first, second) in enumerate(pairs):
        first_scores = {row["text_id"]: float(row["posterior"]) for row in grouped.get((first, 50), [])}
        second_scores = {row["text_id"]: float(row["posterior"]) for row in grouped.get((second, 50), [])}
        common = sorted(set(first_scores) & set(second_scores))
        if not common:
            continue
        first_delta = [first_scores[text] - clean[text] for text in common]
        second_delta = [second_scores[text] - clean[text] for text in common]
        difference = [a - b for a, b in zip(first_delta, second_delta)]
        low, high = bootstrap_ci(difference, SEED + 700 + index)
        pair_rows.append(
            {
                "first": first,
                "second": second,
                "n_texts": len(common),
                "delta_difference": statistics.fmean(difference),
                "diff_ci_lower": low,
                "diff_ci_upper": high,
                "paired_t_p": stats.ttest_rel(first_delta, second_delta).pvalue,
            }
        )
    write_csv(ROOT / "pairwise.csv", pair_rows)

    print("\nAttack stats")
    for row in stats_rows:
        print(row)
    print("\nRQ1")
    for row in rq1_rows:
        print(row)


if __name__ == "__main__":
    main()
