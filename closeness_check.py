"""Measure how much text each attack preserved, for every attacked text.

The robustness benchmark reports how much detector evidence an attack removes
(``scores.csv``) but not what the attack costs in text fidelity.  This script
adds that missing axis.  For every clean/attacked text pair it computes

* ``semantic_similarity`` -- cosine similarity between sentence embeddings of
  the clean and attacked text (the ``d_sem = 1 - cos`` metric discussed in the
  threat model), using the cached multilingual DistilUSE sentence encoder;
* ``rouge_l_f1`` and ``unigram_f1`` -- lexical overlap, sensitive to wording;
* ``context5_retention`` -- the fraction of the clean text's word 5-grams that
  still occur verbatim in the attacked text.  A SynthID token contributes
  evidence only when it and its four preceding tokens are unchanged, so this
  is a direct proxy for how many token--context pairs survive;
* ``length_ratio`` -- attacked words divided by clean words, which separates
  insertion (dilution) from replacement (substitution/paraphrase).

It also profiles the layer-inflation corpus: word count and distinct-1/2
capture any shortening or repetition that a deeper tournament might cause, and
the same closeness metrics are computed for each depth's text against the clean
depth-30 text for the same prompt.

Outputs (under ``--root`` by default):

    closeness.csv              one row per clean/attacked pair
    closeness_summary.csv      mean and 95% bootstrap CI per attack/budget,
                               joined with the detector posterior from scores.csv
    layer_quality.csv          one row per layer-depth text
    layer_quality_summary.csv  mean and 95% bootstrap CI per depth

Usage:
    python closeness_check.py

The encoder is loaded from the local Hugging Face cache; no network access is
needed.  Set ``--encoder`` to use a different cached sentence model.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import math
import os
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

# Keep the run offline and reproducible: the models used here are already in
# the local Hugging Face cache and should not be re-downloaded.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_ROOT = Path("watermarked_texts")
DEFAULT_ENCODER = "sentence-transformers/distiluse-base-multilingual-cased-v2"
DEFAULT_OUTPUT = Path("watermarked_texts")
ATTACKS = ("paraphrase", "word_substitution", "dilution", "back_translation")
BOOTSTRAP_ITERATIONS = 5000
SEED = 2026
WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
NGRAM_N = 5


# ---------------------------------------------------------------------------
# Text metrics
# ---------------------------------------------------------------------------


def words(text: str) -> list[str]:
    return [word.lower() for word in WORD_RE.findall(text)]


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence of two token sequences."""
    if not a or not b:
        return 0
    # Keep only two rows; the texts are short enough that clarity wins over
    # allocating the full matrix.
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0] * (len(b) + 1)
        for index_b, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current[index_b] = previous[index_b - 1] + 1
            else:
                current[index_b] = max(previous[index_b], current[index_b - 1])
        previous = current
    return previous[-1]


def rouge_l_f1(reference: str, candidate: str) -> float:
    ref = words(reference)
    cand = words(candidate)
    if not ref or not cand:
        return 0.0
    lcs = lcs_length(ref, cand)
    precision = lcs / len(cand)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def unigram_f1(reference: str, candidate: str) -> float:
    ref = words(reference)
    cand = words(candidate)
    if not ref or not cand:
        return 0.0
    ref_counts: dict[str, int] = defaultdict(int)
    cand_counts: dict[str, int] = defaultdict(int)
    for token in ref:
        ref_counts[token] += 1
    for token in cand:
        cand_counts[token] += 1
    overlap = sum(min(count, cand_counts[token]) for token, count in ref_counts.items())
    precision = overlap / len(cand)
    recall = overlap / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def ngram_retention(reference: str, candidate: str, n: int = NGRAM_N) -> float:
    """Fraction of reference word n-grams that occur verbatim in the candidate."""
    ref = words(reference)
    cand = words(candidate)
    if len(ref) < n:
        return 1.0 if ref == cand else 0.0
    ref_ngrams = [tuple(ref[index : index + n]) for index in range(len(ref) - n + 1)]
    cand_ngrams = {
        tuple(cand[index : index + n]) for index in range(len(cand) - n + 1)
    }
    return sum(ngram in cand_ngrams for ngram in ref_ngrams) / len(ref_ngrams)


def changed_word_percentage(original: str, changed: str) -> float:
    original_words = words(original)
    changed_words = words(changed)
    if not original_words:
        return 0.0
    matcher = difflib.SequenceMatcher(
        a=original_words, b=changed_words, autojunk=False
    )
    unchanged = sum(block.size for block in matcher.get_matching_blocks())
    return 100.0 * (len(original_words) - unchanged) / len(original_words)


def distinct_n(text: str, n: int) -> float:
    tokens = words(text)
    if len(tokens) < n:
        return 1.0
    total = len(tokens) - n + 1
    unique = len({tuple(tokens[index : index + n]) for index in range(total)})
    return unique / total


# ---------------------------------------------------------------------------
# Sentence embeddings
# ---------------------------------------------------------------------------


def _dense_weights(encoder: str) -> Path | None:
    """Locate the optional SentenceTransformers Dense head in the HF cache."""
    hub = Path(
        os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
    ) / "hub"
    model_dir = hub / f"models--{encoder.replace('/', '--')}"
    if not model_dir.exists():
        return None
    snapshots = sorted((model_dir / "snapshots").glob("*"), reverse=True)
    for snapshot in snapshots:
        candidate = snapshot / "2_Dense" / "model.safetensors"
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


class SentenceEncoder:
    """Mean-pooled transformer encoder with the optional DistilUSE Dense head."""

    def __init__(self, name: str, device: torch.device) -> None:
        self.name = name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self.model = AutoModel.from_pretrained(name, local_files_only=True).to(device)
        self.model.eval()
        self.dense: torch.nn.Linear | None = None
        weights = _dense_weights(name)
        if weights is not None:
            import safetensors.torch

            state = safetensors.torch.load_file(str(weights))
            # SentenceTransformers stores the linear layer as ``linear.weight``;
            # accept both spellings so the script also works with plain models.
            weight = state.get("linear.weight", state.get("weight"))
            bias = state.get("linear.bias", state.get("bias"))
            if weight is not None and bias is not None:
                dense = torch.nn.Linear(weight.shape[1], weight.shape[0])
                dense.load_state_dict({"weight": weight, "bias": bias})
                self.dense = dense.to(device).eval()

    @torch.inference_mode()
    def encode(self, texts: Sequence[str], batch_size: int = 16) -> torch.Tensor:
        """Return L2-normalised sentence embeddings, one row per input text."""
        if not texts:
            return torch.empty(0, device=self.device)
        # Sorting by length keeps padding (and therefore compute) low without
        # changing the returned order.
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        vectors: list[torch.Tensor | None] = [None] * len(texts)
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch = [texts[index] for index in indices]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            if self.dense is not None:
                pooled = torch.tanh(self.dense(pooled))
            pooled = F.normalize(pooled, dim=-1)
            for row, index in enumerate(indices):
                vectors[index] = pooled[row].cpu()
        return torch.stack(vectors)  # type: ignore[arg-type]


def cosine(first: torch.Tensor, second: torch.Tensor) -> float:
    return float(torch.dot(first, second).clamp(-1.0, 1.0))


# ---------------------------------------------------------------------------
# Bootstrap summary
# ---------------------------------------------------------------------------


def bootstrap_ci(values: Sequence[float], seed: int) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choices(values, k=len(values)))
        for _ in range(BOOTSTRAP_ITERATIONS)
    )
    return (
        means[int(0.025 * (BOOTSTRAP_ITERATIONS - 1))],
        means[int(0.975 * (BOOTSTRAP_ITERATIONS - 1))],
    )


def summarize(
    rows: Iterable[dict[str, Any]],
    group_keys: Sequence[str],
    metric_keys: Sequence[str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)
    output: list[dict[str, Any]] = []
    for index, (key, samples) in enumerate(sorted(grouped.items(), key=lambda item: item[0])):
        record: dict[str, Any] = dict(zip(group_keys, key))
        record["n_texts"] = len(samples)
        for metric in metric_keys:
            values = [float(sample[metric]) for sample in samples]
            low, high = bootstrap_ci(values, SEED + index)
            record[f"mean_{metric}"] = statistics.fmean(values)
            record[f"{metric}_ci95_lower"] = low
            record[f"{metric}_ci95_upper"] = high
        output.append(record)
    return output


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_scores(root: Path) -> tuple[dict[str, float], dict[tuple[str, str, int], float]]:
    baselines: dict[str, float] = {}
    attacked: dict[tuple[str, str, int], float] = {}
    path = root / "scores.csv"
    if not path.exists():
        return baselines, attacked
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            score = float(row["watermarked_posterior_probability"])
            if row["attack"] == "none":
                baselines[row["text_id"]] = score
            else:
                attacked[
                    (row["attack"], row["text_id"], int(row["requested_pct"]))
                ] = score
    return baselines, attacked


def attack_pairs(root: Path) -> list[dict[str, Any]]:
    """Enumerate every existing clean/attacked pair on disk."""
    base_dir = root / "base"
    pairs: list[dict[str, Any]] = []
    for base_path in sorted(base_dir.glob("*.txt")):
        text_id = base_path.stem
        original = base_path.read_text(encoding="utf-8").strip()
        for attack_dir in sorted((root / "attacks").glob("*")):
            if not attack_dir.is_dir() or attack_dir.name not in ATTACKS:
                continue
            for budget_dir in sorted(attack_dir.iterdir()):
                if not budget_dir.is_dir() or not budget_dir.name.isdigit():
                    continue
                attacked_path = budget_dir / f"{text_id}.txt"
                if not attacked_path.exists():
                    continue
                pairs.append(
                    {
                        "text_id": text_id,
                        "attack": attack_dir.name,
                        "requested_pct": int(budget_dir.name),
                        "original": original,
                        "attacked": attacked_path.read_text(encoding="utf-8").strip(),
                    }
                )
    return pairs


def measure_pair(original: str, attacked: str) -> dict[str, float]:
    return {
        "semantic_similarity": math.nan,  # filled in after embedding
        "semantic_distance": math.nan,
        "rouge_l_f1": rouge_l_f1(original, attacked),
        "unigram_f1": unigram_f1(original, attacked),
        "context5_retention": ngram_retention(original, attacked),
        "length_ratio": len(words(attacked)) / max(1, len(words(original))),
        "actual_changed_word_pct": changed_word_percentage(original, attacked),
        "clean_word_count": len(words(original)),
        "attacked_word_count": len(words(attacked)),
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    root = Path(args.root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Loading sentence encoder {args.encoder} on {device} ...")
    encoder = SentenceEncoder(args.encoder, device)

    pairs = attack_pairs(root)
    if not pairs:
        raise FileNotFoundError(f"No clean/attacked pairs found under {root}.")
    print(f"Measuring {len(pairs)} clean/attacked pairs ...")

    # Encode the unique texts once, then look the vectors up by content.
    unique: dict[str, int] = {}
    texts: list[str] = []
    for pair in pairs:
        for key in ("original", "attacked"):
            text = pair[key]
            if text not in unique:
                unique[text] = len(texts)
                texts.append(text)
    embeddings = encoder.encode(texts, batch_size=args.batch_size)

    baselines, attacked_scores = load_scores(root)
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        metrics = measure_pair(pair["original"], pair["attacked"])
        metrics["semantic_similarity"] = cosine(
            embeddings[unique[pair["original"]]], embeddings[unique[pair["attacked"]]]
        )
        metrics["semantic_distance"] = 1.0 - metrics["semantic_similarity"]
        score = attacked_scores.get(
            (pair["attack"], pair["text_id"], pair["requested_pct"])
        )
        baseline = baselines.get(pair["text_id"])
        metrics.update(
            {
                "text_id": pair["text_id"],
                "attack": pair["attack"],
                "requested_pct": pair["requested_pct"],
                "posterior": score,
                "delta_posterior": (
                    score - baseline if score is not None and baseline is not None else None
                ),
            }
        )
        rows.append(metrics)

    fields = [
        "text_id",
        "attack",
        "requested_pct",
        "actual_changed_word_pct",
        "semantic_similarity",
        "semantic_distance",
        "rouge_l_f1",
        "unigram_f1",
        "context5_retention",
        "length_ratio",
        "clean_word_count",
        "attacked_word_count",
        "posterior",
        "delta_posterior",
    ]
    with (output / "closeness.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})

    metric_keys = [
        "actual_changed_word_pct",
        "semantic_similarity",
        "semantic_distance",
        "rouge_l_f1",
        "unigram_f1",
        "context5_retention",
        "length_ratio",
        "posterior",
        "delta_posterior",
    ]
    summary = summarize(rows, ("attack", "requested_pct"), metric_keys)
    summary_fields = ["attack", "requested_pct", "n_texts"]
    for metric in metric_keys:
        summary_fields.extend(
            [f"mean_{metric}", f"{metric}_ci95_lower", f"{metric}_ci95_upper"]
        )
    with (output / "closeness_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        for row in summary:
            writer.writerow(row)

    print("\nCloseness at the 50% requested budget (mean over 20 texts):")
    print(
        f"{'attack':18s} {'changed%':>9s} {'sem':>7s} {'ROUGE-L':>8s} "
        f"{'ctx5':>7s} {'len':>6s} {'post':>7s} {'delta':>7s}"
    )
    for row in summary:
        if row["requested_pct"] != 50:
            continue
        print(
            f"{row['attack']:18s} {row['mean_actual_changed_word_pct']:9.1f} "
            f"{row['mean_semantic_similarity']:7.3f} "
            f"{row['mean_rouge_l_f1']:8.3f} "
            f"{row['mean_context5_retention']:7.3f} "
            f"{row['mean_length_ratio']:6.2f} "
            f"{row['mean_posterior']:7.3f} "
            f"{row['mean_delta_posterior']:7.3f}"
        )

    # ------------------------------------------------------------------
    # Layer-inflation quality
    # ------------------------------------------------------------------
    if not args.skip_layer:
        layer_root = root / "layer_inflation" / "tournament"
        depth_dirs = sorted(
            (path for path in layer_root.glob("depth_*") if path.is_dir()),
            key=lambda path: int(path.name.split("_")[1]),
        )
        if not depth_dirs:
            print("\nNo layer-inflation corpus found; skipping layer quality.")
            return

        depth_texts: dict[int, dict[str, str]] = {}
        for depth_dir in depth_dirs:
            depth = int(depth_dir.name.split("_")[1])
            depth_texts[depth] = {
                path.stem: path.read_text(encoding="utf-8").strip()
                for path in sorted(depth_dir.glob("*.txt"))
            }
        reference_depth = min(depth_texts)
        reference = depth_texts[reference_depth]

        # The unwatermarked corpus is a separate generation, but its length and
        # diversity are the natural no-watermark reference for this prompt set.
        unwatermarked_dir = root / "layer_inflation" / "unwatermarked"
        unwatermarked = (
            {
                path.stem: path.read_text(encoding="utf-8").strip()
                for path in sorted(unwatermarked_dir.glob("*.txt"))
            }
            if unwatermarked_dir.exists()
            else {}
        )

        layer_rows: list[dict[str, Any]] = []
        for depth, texts_by_id in sorted(depth_texts.items()):
            for text_id, text in texts_by_id.items():
                base_text = reference.get(text_id)
                if base_text is None:
                    continue
                layer_rows.append(
                    {
                        "text_id": text_id,
                        "depth": depth,
                        "word_count": len(words(text)),
                        "distinct_1": distinct_n(text, 1),
                        "distinct_2": distinct_n(text, 2),
                        "distinct_3": distinct_n(text, 3),
                        "semantic_similarity_to_depth30": None,
                        "rouge_l_to_depth30": rouge_l_f1(base_text, text),
                        "context5_retention_to_depth30": ngram_retention(base_text, text),
                        "length_ratio_to_depth30": len(words(text))
                        / max(1, len(words(base_text))),
                    }
                )

        # Embed layer texts plus the unwatermarked reference in one batch.
        layer_unique: dict[str, int] = {}
        layer_texts: list[str] = []
        for row in layer_rows:
            text = depth_texts[row["depth"]][row["text_id"]]
            if text not in layer_unique:
                layer_unique[text] = len(layer_texts)
                layer_texts.append(text)
        for text in unwatermarked.values():
            if text not in layer_unique:
                layer_unique[text] = len(layer_texts)
                layer_texts.append(text)
        layer_embeddings = encoder.encode(layer_texts, batch_size=args.batch_size)
        for row in layer_rows:
            text = depth_texts[row["depth"]][row["text_id"]]
            base_text = reference[row["text_id"]]
            row["semantic_similarity_to_depth30"] = cosine(
                layer_embeddings[layer_unique[base_text]],
                layer_embeddings[layer_unique[text]],
            )

        layer_fields = [
            "text_id",
            "depth",
            "word_count",
            "distinct_1",
            "distinct_2",
            "distinct_3",
            "semantic_similarity_to_depth30",
            "rouge_l_to_depth30",
            "context5_retention_to_depth30",
            "length_ratio_to_depth30",
        ]
        with (output / "layer_quality.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=layer_fields)
            writer.writeheader()
            for row in layer_rows:
                writer.writerow(row)

        layer_summary = summarize(
            layer_rows,
            ("depth",),
            [
                "word_count",
                "distinct_1",
                "distinct_2",
                "distinct_3",
                "semantic_similarity_to_depth30",
                "rouge_l_to_depth30",
                "context5_retention_to_depth30",
                "length_ratio_to_depth30",
            ],
        )
        # Add the unwatermarked reference as a pseudo-depth of 0.
        if unwatermarked:
            reference_rows = [
                {
                    "text_id": text_id,
                    "depth": 0,
                    "word_count": len(words(text)),
                    "distinct_1": distinct_n(text, 1),
                    "distinct_2": distinct_n(text, 2),
                    "distinct_3": distinct_n(text, 3),
                    "semantic_similarity_to_depth30": None,
                    "rouge_l_to_depth30": None,
                    "context5_retention_to_depth30": None,
                    "length_ratio_to_depth30": None,
                }
                for text_id, text in unwatermarked.items()
                if text_id in reference
            ]
            if reference_rows:
                extra = summarize(
                    reference_rows,
                    ("depth",),
                    ["word_count", "distinct_1", "distinct_2", "distinct_3"],
                )
                layer_summary.extend(extra)

        layer_fields_out = ["depth", "n_texts"]
        for metric in [
            "word_count",
            "distinct_1",
            "distinct_2",
            "distinct_3",
            "semantic_similarity_to_depth30",
            "rouge_l_to_depth30",
            "context5_retention_to_depth30",
            "length_ratio_to_depth30",
        ]:
            layer_fields_out.extend(
                [f"mean_{metric}", f"{metric}_ci95_lower", f"{metric}_ci95_upper"]
            )
        with (output / "layer_quality_summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=layer_fields_out)
            writer.writeheader()
            for row in sorted(layer_summary, key=lambda item: item["depth"]):
                writer.writerow({field: row.get(field) for field in layer_fields_out})

        print("\nLayer-inflation quality (mean over texts; depth 0 is unwatermarked):")
        print(
            f"{'depth':>6s} {'words':>7s} {'dist-1':>7s} {'dist-2':>7s} "
            f"{'sem30':>7s} {'ROUGE':>7s} {'ctx5':>7s}"
        )
        for row in sorted(layer_summary, key=lambda item: item["depth"]):
            print(
                f"{row['depth']:6d} {row['mean_word_count']:7.1f} "
                f"{row['mean_distinct_1']:7.3f} {row['mean_distinct_2']:7.3f} "
                f"{(row.get('mean_semantic_similarity_to_depth30') or float('nan')):7.3f} "
                f"{(row.get('mean_rouge_l_to_depth30') or float('nan')):7.3f} "
                f"{(row.get('mean_context5_retention_to_depth30') or float('nan')):7.3f}"
            )

    print(f"\nWrote {output / 'closeness.csv'}")
    print(f"Wrote {output / 'closeness_summary.csv'}")
    if not args.skip_layer:
        print(f"Wrote {output / 'layer_quality.csv'}")
        print(f"Wrote {output / 'layer_quality_summary.csv'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--encoder", default=DEFAULT_ENCODER)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--skip-layer",
        action="store_true",
        help="Only measure the four word-level attacks, not layer inflation.",
    )
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
