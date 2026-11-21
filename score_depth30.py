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
OUT = Path("watermarked_texts") / "layer_inflation" / "depth30_scores.csv"
BASE = Path("watermarked_texts") / "base"

device = torch.device("cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
processor = SynthIDTextWatermarkLogitsProcessor(
    ngram_len=SYNTHID_NGRAM_LEN,
    keys=SYNTHID_KEY_A,
    sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
    sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
    context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
    device=device,
)

rows = []
for path in sorted(BASE.glob("*.txt")):
    text = path.read_text(encoding="utf-8")
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
    with torch.inference_mode():
        g_values = processor.compute_g_values(input_ids).float()
        valid = processor.compute_context_repetition_mask(input_ids).float()
        eos = processor.compute_eos_token_mask(input_ids, tokenizer.eos_token_id)[
            :, processor.ngram_len - 1 :
        ].float()
        mask = valid * eos
        expanded = mask.unsqueeze(-1).expand_as(g_values)
        denominator = expanded.sum().item()
        mean = (g_values * expanded).sum().item() / denominator if denominator else float("nan")
    rows.append(
        {
            "text_id": path.stem,
            "condition": "depth_30",
            "watermark_depth": 30,
            "token_count": int(input_ids.shape[-1]),
            "mean_g_value": mean,
        }
    )
    print(f"{path.stem}: {mean:.6f}")

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=("text_id", "condition", "watermark_depth", "token_count", "mean_g_value"),
    )
    writer.writeheader()
    writer.writerows(rows)

values = [row["mean_g_value"] for row in rows]
print(
    f"\ndepth 30: n={len(values)} mean={statistics.fmean(values):.6f} "
    f"sd={statistics.stdev(values):.6f}"
)
print(f"wrote {OUT}")
