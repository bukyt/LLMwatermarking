"""Score unwatermarked texts with the Bayesian detector and compute TPR@1% FPR.

The 1% FPR threshold is the empirical 99th percentile of the unwatermarked
posterior scores (with 20 null texts this is the maximum).  The same threshold
is then applied to the clean watermarked texts and to each attack condition in
``watermarked_texts/scores.csv``.

Outputs:
    watermarked_texts/tpr_by_attack.csv
"""

import csv
import os
import statistics
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import (
    AutoTokenizer,
    BayesianDetectorModel,
    SynthIDTextWatermarkDetector,
    SynthIDTextWatermarkLogitsProcessor,
)

from detection import (
    DEFAULT_DETECTOR_MODEL,
    DEFAULT_DETECTOR_SUBFOLDER,
    DEFAULT_MODEL,
    SYNTHID_CONTEXT_HISTORY_SIZE,
    SYNTHID_KEY_A,
    SYNTHID_NGRAM_LEN,
    SYNTHID_SAMPLING_TABLE_SEED,
    SYNTHID_SAMPLING_TABLE_SIZE,
)

ROOT = Path("watermarked_texts")
NULL_DIR = ROOT / "layer_inflation" / "unwatermarked"
SCORES = ROOT / "scores.csv"
OUT = ROOT / "tpr_by_attack.csv"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}")
    detector_model = BayesianDetectorModel.from_pretrained(
        DEFAULT_DETECTOR_MODEL,
        subfolder=DEFAULT_DETECTOR_SUBFOLDER,
    ).to(device)
    detector_model.eval()
    logits_processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=SYNTHID_NGRAM_LEN,
        keys=SYNTHID_KEY_A,
        sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
        sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
        context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
        device=device,
    )
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    detector = SynthIDTextWatermarkDetector(detector_model, logits_processor, tokenizer)

    null_scores = []
    for path in sorted(NULL_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        with torch.inference_mode():
            score = detector(input_ids)[0].detach().cpu().item()
        null_scores.append(score)
    null_scores.sort()
    threshold = null_scores[-1]  # empirical 99th percentile for n = 20
    print(f"null n={len(null_scores)} min={null_scores[0]:.4f} max={null_scores[-1]:.4f} "
          f"mean={statistics.fmean(null_scores):.4f}; threshold={threshold:.4f}")

    rows = list(csv.DictReader(SCORES.open(newline="", encoding="utf-8")))
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(row["attack"], int(row["requested_pct"]))].append(
            float(row["watermarked_posterior_probability"])
        )

    out_rows = []
    for (attack, pct), scores in sorted(grouped.items()):
        tpr = sum(1 for value in scores if value >= threshold) / len(scores) * 100
        out_rows.append(
            {
                "attack": attack,
                "requested_pct": pct,
                "n_texts": len(scores),
                "threshold": f"{threshold:.6f}",
                "tpr_pct": f"{tpr:.2f}",
                "mean_posterior": f"{statistics.fmean(scores):.6f}",
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("attack", "requested_pct", "n_texts", "threshold", "tpr_pct", "mean_posterior"),
        )
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {OUT}")

    for row in out_rows:
        if row["requested_pct"] in (0, 50):
            print(row)


if __name__ == "__main__":
    main()
