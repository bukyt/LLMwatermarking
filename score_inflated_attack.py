"""Score deeper-tournament texts with the FIXED 30-layer detector.

This is the layer-inflation attack as it is actually mounted: the text is
*regenerated* with 30 + N tournament layers, while the detector keeps the 30
keys it was registered with.  Nothing about the scoring changes; only the
generation depth does.

Contrast with ``score_controlled_layers.py``, which does the opposite: it holds
the text fixed and grows the key set.  That measures the statistic, not the
attack.

Inputs:
    watermarked_texts/base/*.txt                 (generated at 30 layers)
    watermarked_texts/layer_inflation/depth_<m>  (generated at m layers)

Outputs:
    watermarked_texts/layer_inflation/attack_fixed_detector.csv

Usage:
    python score_inflated_attack.py
"""

from __future__ import annotations

import csv
import os
import statistics
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoTokenizer, SynthIDTextWatermarkLogitsProcessor

from detection import (
    SYNTHID_CONTEXT_HISTORY_SIZE,
    SYNTHID_KEY_A,
    SYNTHID_NGRAM_LEN,
    SYNTHID_SAMPLING_TABLE_SEED,
    SYNTHID_SAMPLING_TABLE_SIZE,
)

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEPTHS = (30, 60, 90, 120, 150, 180)
ROOT = Path("watermarked_texts") / "layer_inflation"
BASE = Path("watermarked_texts") / "base"
OUT = ROOT / "attack_fixed_detector.csv"


def text_dir(depth: int) -> Path:
    return BASE if depth == 30 else ROOT / f"depth_{depth}"


def mean_g(processor, input_ids, tokenizer) -> float:
    """Mean g-value over tokens x 30 detection layers (the deployed detector)."""
    with torch.inference_mode():
        g_values = processor.compute_g_values(input_ids).float()
        valid = processor.compute_context_repetition_mask(input_ids).float()
        eos = processor.compute_eos_token_mask(input_ids, tokenizer.eos_token_id)[
            :, processor.ngram_len - 1 :
        ].float()
        mask = valid * eos
        expanded = mask.unsqueeze(-1).expand_as(g_values)
        denominator = expanded.sum().item()
        return (g_values * expanded).sum().item() / denominator if denominator else float("nan")


def main() -> None:
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    # The detector never changes: the 30 registered keys.
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=SYNTHID_NGRAM_LEN,
        keys=SYNTHID_KEY_A,
        sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
        sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
        context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
        device=device,
    )

    rows = []
    for depth in DEPTHS:
        directory = text_dir(depth)
        paths = sorted(directory.glob("*.txt"))
        if not paths:
            print(f"warning: no texts for generation depth {depth} in {directory}")
            continue
        values = []
        for path in paths:
            text = path.read_text(encoding="utf-8")
            input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
            value = mean_g(processor, input_ids, tokenizer)
            values.append(value)
            rows.append(
                {
                    "text_id": path.stem,
                    "generation_depth": depth,
                    "added_layers": depth - 30,
                    "token_count": int(input_ids.shape[-1]),
                    "mean_g_value": value,
                }
            )
        print(
            f"generated at {depth:3d} layers (+{depth - 30:2d}): n={len(values)} "
            f"mean={statistics.fmean(values):.6f} sd={statistics.stdev(values):.6f}"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("text_id", "generation_depth", "added_layers", "token_count", "mean_g_value"),
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
