"""Rescore fixed texts at 30/60/90 tournament layers.

The layer-inflation corpus regenerates text at each depth, so a 30-layer text
and a 60-layer text are different samples.  This script instead takes each
saved text once and recomputes its mean g-value with 30, 60 and 90 keys, which
isolates the effect of adding layers.

Writes watermarked_texts/layer_inflation/controlled_layers.csv.
"""

import csv
import os
import random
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
SEED = 2026
DEPTHS = tuple(range(30, 301, 30))
OUT = Path("watermarked_texts") / "layer_inflation" / "controlled_layers.csv"
TEXTS = {
    "watermarked": Path("watermarked_texts") / "base",
    "unwatermarked": Path("watermarked_texts") / "layer_inflation" / "unwatermarked",
}


def expanded_keys(depth: int) -> list[int]:
    if depth < len(SYNTHID_KEY_A):
        return SYNTHID_KEY_A[:depth]
    rng = random.Random(SEED)
    keys = list(SYNTHID_KEY_A)
    while len(keys) < depth:
        candidate = rng.randrange(1, 2**31 - 1)
        if candidate not in keys:
            keys.append(candidate)
    return keys[:depth]


def make_processor(depth: int, device: torch.device):
    return SynthIDTextWatermarkLogitsProcessor(
        ngram_len=SYNTHID_NGRAM_LEN,
        keys=expanded_keys(depth),
        sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
        sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
        context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
        device=device,
    )


def mean_g(processor, input_ids, tokenizer) -> float:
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
    processors = {depth: make_processor(depth, device) for depth in DEPTHS}

    rows = []
    for text_set, directory in TEXTS.items():
        for path in sorted(directory.glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
            for depth in DEPTHS:
                rows.append(
                    {
                        "text_id": path.stem,
                        "text_set": text_set,
                        "depth": depth,
                        "token_count": int(input_ids.shape[-1]),
                        "mean_g_value": mean_g(processors[depth], input_ids, tokenizer),
                    }
                )
        print(f"scored {text_set}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("text_id", "text_set", "depth", "token_count", "mean_g_value"),
        )
        writer.writeheader()
        writer.writerows(rows)

    for text_set in TEXTS:
        print(f"\n{text_set}:")
        for depth in DEPTHS:
            values = [
                row["mean_g_value"]
                for row in rows
                if row["text_set"] == text_set and row["depth"] == depth
            ]
            print(
                f"  {depth:3d} layers: mean={statistics.fmean(values):.6f} "
                f"sd={statistics.stdev(values):.6f} n={len(values)}"
            )
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
