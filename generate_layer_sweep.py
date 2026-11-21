"""Generate the layer-inflation sweep at depths 120..180.

Depths 0/30/60/90 already exist; this script adds 120, 150 and 180.  Depths
210+ were not generated because the tournament cost grows sharply (about 90 s
per text at 210 layers); the fixed-text rescoring in
``score_controlled_layers.py`` covers 30..300 without regenerating text.

Outputs:
    watermarked_texts/layer_inflation/depth_<m>/<text_id>.txt
    watermarked_texts/layer_inflation/sweep_manifest.jsonl
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, SynthIDTextWatermarkingConfig

from detection import (
    SYNTHID_CONTEXT_HISTORY_SIZE,
    SYNTHID_NGRAM_LEN,
    SYNTHID_SAMPLING_TABLE_SEED,
    SYNTHID_SAMPLING_TABLE_SIZE,
)
from robustness_experiments import SEED, expanded_keys, prompt_records

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEPTHS = (120, 150, 180)
ROOT = Path("watermarked_texts") / "layer_inflation"
MANIFEST = ROOT / "sweep_manifest.jsonl"


def main() -> None:
    device = torch.device("cuda")
    print("loading tokenizer + model (fp16)...")
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        torch_dtype=torch.float16,
        device_map="cuda",
        local_files_only=True,
    )
    model.eval()
    print(f"loaded in {time.time() - start:.1f}s; GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB")

    records = prompt_records()
    rows = []
    total_start = time.time()
    for depth in DEPTHS:
        keys = expanded_keys(depth)
        for record in records:
            output_path = ROOT / f"depth_{depth}" / f"{record['text_id']}.txt"
            if output_path.exists():
                print(f"skip {output_path}")
                continue
            seed = SEED + int(record["text_id"][:3])
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": record["prompt"]}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)
            start = time.time()
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=0.7,
                    top_k=100,
                    top_p=1.0,
                    max_new_tokens=record["max_new_tokens"],
                    watermarking_config=SynthIDTextWatermarkingConfig(
                        keys=keys,
                        ngram_len=SYNTHID_NGRAM_LEN,
                        sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
                        sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
                        context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
                    ),
                )
            elapsed = time.time() - start
            text = tokenizer.decode(
                output[0, inputs["input_ids"].shape[-1] :],
                skip_special_tokens=True,
            ).strip()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text + "\n", encoding="utf-8")
            rows.append(
                {
                    "text_id": record["text_id"],
                    "depth": depth,
                    "path": str(output_path),
                    "generated_token_count": int(output.shape[-1] - inputs["input_ids"].shape[-1]),
                    "seed": seed,
                    "model": MODEL,
                }
            )
            print(f"depth {depth:3d} {record['text_id']} {elapsed:4.1f}s", flush=True)

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} texts in {time.time() - total_start:.0f}s; manifest {MANIFEST}")


if __name__ == "__main__":
    main()
