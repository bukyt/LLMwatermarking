"""Statistical analysis for the watermark robustness paper.

Reads the calibration outputs (once ``calibration_experiments.py`` has run) and
the existing layer sweep, then writes:

    watermarked_texts/calibration/thresholds.csv
    watermarked_texts/calibration/attack_stats.csv
    watermarked_texts/calibration/rq1_stats.csv
    watermarked_texts/calibration/pairwise_tests.csv
    watermarked_texts/calibration/clean_stats.csv
    watermarked_texts/calibration/layer_stats.csv
    watermarked_texts/calibration/layer_paired.csv

The 1% FPR threshold is the k-th largest null score with
``k = floor(0.01 * n_null)``, so at most 1% of the null scores exceed it.  TPR
is the share of attacked texts above the threshold for their token-length bin.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import stats

ROOT = Path("watermarked_texts")
CAL = ROOT / "calibration"
ATTACK_BINS = (96, 128, 160, 192, 224)
LONG_PREFIXES = (50, 100, 150, 200, 300)
BOOTSTRAP = 5000
SEED = 2026


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def nearest_bin(token_count: int) -> int:
    return min(ATTACK_BINS, key=lambda value: abs(value - token_count))


def threshold_at_fpr(values: Sequence[float], fpr: float) -> tuple[float, int]:
    """k-th largest null score with k = floor(fpr * n), plus k."""
    ordered = sorted(values, reverse=True)
    n = len(ordered)
    k = max(0, int(math.floor(fpr * n)))
    if k >= n:
        k = n - 1
    return ordered[k], k


def threshold_at_1pct(values: Sequence[float]) -> tuple[float, int]:
    return threshold_at_fpr(values, 0.01)


def bootstrap_mean_ci(values: Sequence[float], seed: int) -> tuple[float, float]:
    if len(values) <= 1:
        return (values[0], values[0]) if values else (math.nan, math.nan)
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP)
    )
    return means[int(0.025 * (BOOTSTRAP - 1))], means[int(0.975 * (BOOTSTRAP - 1))]


def bootstrap_diff_ci(
    first: Sequence[float], second: Sequence[float], seed: int
) -> tuple[float, float]:
    if len(first) != len(second) or not first:
        return math.nan, math.nan
    rng = random.Random(seed)
    differences = [a - b for a, b in zip(first, second)]
    means = sorted(
        statistics.fmean(rng.choices(differences, k=len(differences)))
        for _ in range(BOOTSTRAP)
    )
    return means[int(0.025 * (BOOTSTRAP - 1))], means[int(0.975 * (BOOTSTRAP - 1))]


def auc_score(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """Rank-based AUC, P(positive > negative), ties count 0.5."""
    if not positives or not negatives:
        return math.nan
    combined = [(value, 1) for value in positives] + [(value, 0) for value in negatives]
    combined.sort(key=lambda item: item[0])
    ranks: dict[float, float] = {}
    index = 0
    while index < len(combined):
        stop = index
        while stop + 1 < len(combined) and combined[stop + 1][0] == combined[index][0]:
            stop += 1
        average_rank = (index + 1 + stop + 1) / 2.0
        ranks[combined[index][0]] = average_rank
        index = stop + 1
    rank_sum = sum(ranks[value] for value, label in combined if label == 1)
    n_pos = len(positives)
    n_neg = len(negatives)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def paired_tests(first: Sequence[float], second: Sequence[float]) -> tuple[float, float]:
    if len(first) != len(second) or len(first) < 2:
        return math.nan, math.nan
    result = stats.ttest_rel(first, second)
    return float(result.statistic), float(result.pvalue)


def bootstrap_auc_ci(
    rows: Sequence[dict[str, str]],
    null_by_length: dict[int, list[float]],
    seed: int,
    iterations: int = 2000,
) -> tuple[float, float]:
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(iterations):
        sampled = [rng.choice(rows) for _ in rows]
        weighted = []
        for bin_length in ATTACK_BINS:
            positives = [
                float(row["posterior"])
                for row in sampled
                if nearest_bin(int(row["token_count"])) == bin_length
            ]
            if not positives:
                continue
            negatives = rng.choices(null_by_length[bin_length], k=len(null_by_length[bin_length]))
            weighted.append((len(positives), auc_score(positives, negatives)))
        total = sum(weight for weight, _ in weighted)
        if total:
            values.append(sum(weight * value for weight, value in weighted) / total)
    if not values:
        return math.nan, math.nan
    values.sort()
    return values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar(detect_a: Sequence[bool], detect_b: Sequence[bool]) -> float:
    b = sum(1 for a, d in zip(detect_a, detect_b) if a and not d)
    c = sum(1 for a, d in zip(detect_a, detect_b) if d and not a)
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(b, b + c, 0.5).pvalue)


def main() -> None:
    null_rows = read_csv(CAL / "null_scores.csv")
    if not null_rows:
        raise FileNotFoundError(
            "No null scores yet; run calibration_experiments.py first."
        )
    null_by_length: dict[int, list[float]] = defaultdict(list)
    for row in null_rows:
        null_by_length[int(row["length"])].append(float(row["posterior"]))

    threshold_rows: list[dict[str, Any]] = []
    thresholds: dict[int, float] = {}
    thresholds5: dict[int, float] = {}
    for length, values in sorted(null_by_length.items()):
        threshold, k = threshold_at_1pct(values)
        threshold5, k5 = threshold_at_fpr(values, 0.05)
        thresholds[length] = threshold
        thresholds5[length] = threshold5
        threshold_rows.append(
            {
                "length": length,
                "n_null": len(values),
                "threshold_1pct": threshold,
                "allowed_exceedances_1pct": k,
                "empirical_fpr_1pct": sum(value > threshold for value in values) / len(values),
                "threshold_5pct": threshold5,
                "allowed_exceedances_5pct": k5,
                "empirical_fpr_5pct": sum(value > threshold5 for value in values) / len(values),
            }
        )
    write_csv(CAL / "thresholds.csv", threshold_rows)

    clean_rows = read_csv(CAL / "base_scores.csv")
    clean_scores = {row["text_id"]: float(row["posterior"]) for row in clean_rows}
    clean_bins = {row["text_id"]: nearest_bin(int(row["token_count"])) for row in clean_rows}
    token_count_by_id = {row["text_id"]: int(row["token_count"]) for row in clean_rows}
    clean_detected: dict[str, bool] = {}
    clean_detected5: dict[str, bool] = {}
    clean_auc_terms: list[tuple[float, int]] = []
    for text_id, score in clean_scores.items():
        bin_length = clean_bins[text_id]
        clean_detected[text_id] = score > thresholds[bin_length]
        clean_detected5[text_id] = score > thresholds5[bin_length]
        clean_auc_terms.append((score, bin_length))
    clean_auc = statistics.fmean(
        auc_score(
            [score for score, bin_length in clean_auc_terms if bin_length == bin],
            null_by_length[bin],
        )
        for bin in ATTACK_BINS
        if any(bin_length == bin for _, bin_length in clean_auc_terms)
    )
    write_csv(
        CAL / "clean_stats.csv",
        [
            {
                "n_texts": len(clean_scores),
                "mean_posterior": statistics.fmean(clean_scores.values()),
                "tpr_1pct_fpr": sum(clean_detected.values()) / len(clean_detected),
                "tpr_ci_lower": wilson_ci(sum(clean_detected.values()), len(clean_detected))[0],
                "tpr_ci_upper": wilson_ci(sum(clean_detected.values()), len(clean_detected))[1],
                "tpr_5pct_fpr": sum(clean_detected5.values()) / len(clean_detected5),
                "auc_vs_null": clean_auc,
            }
        ],
    )

    attack_rows = read_csv(CAL / "attack_scores.csv")
    for row in attack_rows:
        token_count_by_id[row["text_id"]] = int(row["token_count"])
    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in attack_rows:
        grouped[(row["attack"], int(row["requested_pct"]))].append(row)

    attack_stats: list[dict[str, Any]] = []
    stored_detection: dict[tuple[str, int], list[bool]] = {}
    for index, ((attack, pct), rows) in enumerate(sorted(grouped.items())):
        rows = [row for row in rows if row["text_id"] in clean_scores]
        scores = [float(row["posterior"]) for row in rows]
        deltas = [float(row["posterior"]) - clean_scores[row["text_id"]] for row in rows]
        detected = [
            float(row["posterior"]) > thresholds[nearest_bin(int(row["token_count"]))]
            for row in rows
        ]
        detected5 = [
            float(row["posterior"]) > thresholds5[nearest_bin(int(row["token_count"]))]
            for row in rows
        ]
        stored_detection[(attack, pct)] = detected
        low, high = bootstrap_mean_ci(deltas, SEED + index)
        paired = stats.ttest_1samp(deltas, 0.0)
        wilcoxon = stats.wilcoxon(deltas) if any(delta != 0 for delta in deltas) else None
        # AUC: compare each attack score with null scores from its own bin.
        aucs = []
        for bin_length in ATTACK_BINS:
            positives = [
                float(row["posterior"])
                for row in rows
                if nearest_bin(int(row["token_count"])) == bin_length
            ]
            if positives:
                aucs.append(
                    (len(positives), auc_score(positives, null_by_length[bin_length]))
                )
        total = sum(weight for weight, _ in aucs)
        auc = sum(weight * value for weight, value in aucs) / total if total else math.nan
        auc_low, auc_high = bootstrap_auc_ci(rows, null_by_length, SEED + 9000 + index)
        attack_stats.append(
            {
                "attack": attack,
                "requested_pct": pct,
                "n_texts": len(rows),
                "mean_actual_changed_word_pct": statistics.fmean(
                    _changed_pct(row["text_id"], attack, pct) for row in rows
                ),
                "tpr_1pct_fpr": sum(detected) / len(detected),
                "tpr_ci_lower": wilson_ci(sum(detected), len(detected))[0],
                "tpr_ci_upper": wilson_ci(sum(detected), len(detected))[1],
                "tpr_5pct_fpr": sum(detected5) / len(detected5),
                "mean_posterior": statistics.fmean(scores),
                "mean_delta": statistics.fmean(deltas),
                "delta_ci95_lower": low,
                "delta_ci95_upper": high,
                "delta_t_p": float(paired.pvalue),
                "delta_wilcoxon_p": float(wilcoxon.pvalue) if wilcoxon else math.nan,
                "auc_vs_null": auc,
                "auc_ci95_lower": auc_low,
                "auc_ci95_upper": auc_high,
            }
        )
    write_csv(CAL / "attack_stats.csv", attack_stats)

    # RQ1: long watermarked texts at each prefix length.
    long_rows = read_csv(CAL / "long_scores.csv")
    rq1: list[dict[str, Any]] = []
    for length in LONG_PREFIXES:
        rows = [row for row in long_rows if int(row["length"]) == length]
        if not rows or length not in null_by_length:
            continue
        scores = [float(row["posterior"]) for row in rows]
        threshold = thresholds[length]
        detected = [score > threshold for score in scores]
        rq1.append(
            {
                "length": length,
                "n_texts": len(rows),
                "n_null": len(null_by_length[length]),
                "threshold": threshold,
                "tpr_1pct_fpr": sum(detected) / len(detected),
                "tpr_ci_lower": wilson_ci(sum(detected), len(detected))[0],
                "tpr_ci_upper": wilson_ci(sum(detected), len(detected))[1],
                "mean_posterior": statistics.fmean(scores),
                "auc_vs_null": auc_score(scores, null_by_length[length]),
            }
        )
    write_csv(CAL / "rq1_stats.csv", rq1)

    # Pairwise ordering tests at 50% requested disruption.
    pairs = [
        ("word_substitution", "paraphrase"),
        ("dilution", "back_translation"),
        ("word_substitution", "dilution"),
        ("paraphrase", "dilution"),
    ]
    pair_rows: list[dict[str, Any]] = []
    for index, (first, second) in enumerate(pairs):
        first_rows = {
            row["text_id"]: float(row["posterior"])
            for row in grouped.get((first, 50), [])
        }
        second_rows = {
            row["text_id"]: float(row["posterior"])
            for row in grouped.get((second, 50), [])
        }
        common = sorted(set(first_rows) & set(second_rows))
        if not common:
            continue
        first_delta = [first_rows[text] - clean_scores[text] for text in common]
        second_delta = [second_rows[text] - clean_scores[text] for text in common]
        low, high = bootstrap_diff_ci(first_delta, second_delta, SEED + 500 + index)
        t_stat, t_p = paired_tests(first_delta, second_delta)
        first_detect = [
            first_rows[text] > thresholds[nearest_bin(token_count_by_id[text])]
            for text in common
        ]
        second_detect = [
            second_rows[text] > thresholds[nearest_bin(token_count_by_id[text])]
            for text in common
        ]
        pair_rows.append(
            {
                "first": first,
                "second": second,
                "n_texts": len(common),
                "mean_delta_first": statistics.fmean(first_delta),
                "mean_delta_second": statistics.fmean(second_delta),
                "delta_difference": statistics.fmean(
                    a - b for a, b in zip(first_delta, second_delta)
                ),
                "diff_ci95_lower": low,
                "diff_ci95_upper": high,
                "paired_t_p": t_p,
                "mcnemar_p": mcnemar(first_detect, second_detect),
            }
        )
    write_csv(CAL / "pairwise_tests.csv", pair_rows)

    # Layer inflation: confidence intervals, z-tests, paired depth differences.
    layer_rows = read_csv(ROOT / "layer_inflation" / "tournament" / "sweep_scores.csv")
    by_depth: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in layer_rows:
        by_depth[int(row["generation_depth"])].append(row)
    layer_stats: list[dict[str, Any]] = []
    signal_by_depth: dict[int, float] = {}
    for depth, rows in sorted(by_depth.items()):
        matched = [float(row["mean_g_matched"]) for row in rows]
        fixed = [float(row["mean_g_30key"]) for row in rows]
        mean = statistics.fmean(matched)
        sd = statistics.stdev(matched)
        se = sd / math.sqrt(len(matched))
        low, high = bootstrap_mean_ci(matched, SEED + depth)
        z = (mean - 0.5) / se if se else math.nan
        p = 0.5 * math.erfc(z / math.sqrt(2))
        signal_by_depth[depth] = mean - 0.5
        layer_stats.append(
            {
                "depth": depth,
                "n_texts": len(rows),
                "mean_g": mean,
                "sd_g": sd,
                "se_g": se,
                "mean_g_ci95_lower": low,
                "mean_g_ci95_upper": high,
                "signal": mean - 0.5,
                "signal_ci_lower": mean - 0.5 - 1.96 * se,
                "signal_ci_upper": mean - 0.5 + 1.96 * se,
                "z_vs_0.5": z,
                "p_one_sided": p,
                "signal_pct_of_30": (
                    100.0 * (mean - 0.5) / signal_by_depth.get(30, math.nan)
                ),
                "mean_g_fixed30": statistics.fmean(fixed),
                "fixed30_ci95_lower": bootstrap_mean_ci(fixed, SEED + 1000 + depth)[0],
                "fixed30_ci95_upper": bootstrap_mean_ci(fixed, SEED + 1000 + depth)[1],
            }
        )
    write_csv(CAL / "layer_stats.csv", layer_stats)

    paired_rows: list[dict[str, Any]] = []
    for first, second in ((60, 30), (90, 60), (180, 30), (180, 90)):
        first_by_id = {
            row["text_id"]: float(row["mean_g_matched"]) for row in by_depth[first]
        }
        second_by_id = {
            row["text_id"]: float(row["mean_g_matched"]) for row in by_depth[second]
        }
        common = sorted(set(first_by_id) & set(second_by_id))
        differences = [first_by_id[text] - second_by_id[text] for text in common]
        low, high = bootstrap_mean_ci(differences, SEED + 2000 + first + second)
        t_stat, t_p = paired_tests(
            [first_by_id[text] for text in common],
            [second_by_id[text] for text in common],
        )
        paired_rows.append(
            {
                "first_depth": first,
                "second_depth": second,
                "n_texts": len(common),
                "mean_difference": statistics.fmean(differences),
                "ci95_lower": low,
                "ci95_upper": high,
                "paired_t_p": t_p,
            }
        )
    write_csv(CAL / "layer_paired.csv", paired_rows)

    print("Thresholds:")
    for row in threshold_rows:
        print(
            f"  N={row['length']:3d} n={row['n_null']:3d} "
            f"thr1={row['threshold_1pct']:.4f} FPR1={row['empirical_fpr_1pct']:.3f} "
            f"thr5={row['threshold_5pct']:.4f} FPR5={row['empirical_fpr_5pct']:.3f}"
        )
    print("\nRQ1:")
    for row in rq1:
        print(
            f"  N={row['length']:3d} TPR={row['tpr_1pct_fpr']:.2f} "
            f"AUC={row['auc_vs_null']:.3f}"
        )
    print("\nLayer:")
    for row in layer_stats:
        print(
            f"  m={row['depth']:3d} signal={row['signal']:.5f} "
            f"CI=[{row['signal_ci_lower']:.5f},{row['signal_ci_upper']:.5f}] "
            f"p={row['p_one_sided']:.4g} "
            f"fixed30={row['mean_g_fixed30']:.5f}"
        )


_CHANGED_PCT_CACHE: dict[tuple[str, str, int], float] = {}


def _changed_pct(text_id: str, attack: str, pct: int) -> float:
    key = (text_id, attack, pct)
    if key in _CHANGED_PCT_CACHE:
        return _CHANGED_PCT_CACHE[key]
    path = ROOT / "attacks" / attack / f"{pct:02d}" / f"{text_id}.txt"
    original = (ROOT / "base" / f"{text_id}.txt").read_text(encoding="utf-8")
    changed = path.read_text(encoding="utf-8")
    import difflib
    import re

    word_re = re.compile(r"\b[\w'-]+\b", re.UNICODE)
    original_words = [word.lower() for word in word_re.findall(original)]
    changed_words = [word.lower() for word in word_re.findall(changed)]
    matcher = difflib.SequenceMatcher(a=original_words, b=changed_words, autojunk=False)
    unchanged = sum(block.size for block in matcher.get_matching_blocks())
    value = 100.0 * (len(original_words) - unchanged) / max(1, len(original_words))
    _CHANGED_PCT_CACHE[key] = value
    return value


_TOKEN_CACHE: dict[str, int] = {}


if __name__ == "__main__":
    main()
