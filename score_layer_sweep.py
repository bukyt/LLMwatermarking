"""Score the generated layer sweep (30..300 layers) with the raw mean g-value.

Uses the same expanded keys as generation.  Depth 30 comes from the base
corpus (``watermarked_texts/base``); depths 60..300 come from the
``layer_inflation/depth_<m>`` directories.

Outputs:
    watermarked_texts/layer_inflation/sweep_scores.csv
"""

import csv
import os
import statistics
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoTokenizer

from score_controlled_layers import make_processor, mean_g

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEPTHS = (30, 60, 90, 120, 150, 180)
ROOT = Path("watermarked_texts") / "layer_inflation"
BASE = Path("watermarked_texts") / "base"
OUT = ROOT / "sweep_scores.csv"


def text_dir(depth: int) -> Path:
    return BASE if depth == 30 else ROOT / f"depth_{depth}"


def main() -> None:
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = []
    for depth in DEPTHS:
        directory = text_dir(depth)
        paths = sorted(directory.glob("*.txt"))
        if not paths:
            print(f"warning: no texts for depth {depth} in {directory}")
            continue
        processor = make_processor(depth, device)
        values = []
        for path in paths:
            text = path.read_text(encoding="utf-8")
            input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
            value = mean_g(processor, input_ids, tokenizer)
            values.append(value)
            rows.append(
                {
                    "text_id": path.stem,
                    "depth": depth,
                    "token_count": int(input_ids.shape[-1]),
                    "mean_g_value": value,
                }
            )
        print(
            f"depth {depth:3d}: n={len(values)} mean={statistics.fmean(values):.6f} "
            f"sd={statistics.stdev(values):.6f}"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("text_id", "depth", "token_count", "mean_g_value"),
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
