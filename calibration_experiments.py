"""Generate calibration and long-text corpora for the watermark evaluation.

Commands
--------
generate-null   Generate unwatermarked texts used to calibrate the detector at
                a nominal 1% false-positive rate.
generate-long   Generate watermarked texts long enough to score prefixes at
                N = 50, 100, 150, 200 and 300 tokens (RQ1).
score           Score the null prefixes, long prefixes, clean base texts and
                all existing attack texts with the public Bayesian detector.

Outputs live under ``watermarked_texts/calibration``.  The script is resumable:
existing per-text files are skipped.

Usage:
    python calibration_experiments.py generate-null --n 300
    python calibration_experiments.py generate-long
    python calibration_experiments.py score
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BayesianDetectorModel,
    PreTrainedTokenizerBase,
    SynthIDTextWatermarkDetector,
    SynthIDTextWatermarkLogitsProcessor,
    SynthIDTextWatermarkingConfig,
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

DEFAULT_ROOT = Path("watermarked_texts")
DEFAULT_CALIBRATION = DEFAULT_ROOT / "calibration"
SEED = 2026
PROMPTS = (
    ("climate", "Explain how urban trees can reduce the effects of heat waves."),
    ("astronomy", "Describe how astronomers detect planets orbiting distant stars."),
    ("history", "Explain why the printing press changed access to information."),
    ("biology", "Describe how pollinators support the health of ecosystems."),
    ("computing", "Explain how a compiler turns source code into a program."),
    ("health", "Describe why sleep is important for memory and learning."),
    ("economics", "Explain how inflation affects household purchasing power."),
    ("ocean", "Describe how ocean currents influence regional climates."),
    ("music", "Explain how rhythm and harmony contribute to a musical piece."),
    ("agriculture", "Describe methods farmers use to conserve soil."),
    ("energy", "Explain how a solar panel converts sunlight into electricity."),
    ("language", "Describe how languages change when communities interact."),
    ("architecture", "Explain how building design can improve energy efficiency."),
    ("food", "Describe the steps involved in making sourdough bread."),
    ("geology", "Explain how tectonic plates create mountain ranges."),
    ("education", "Describe ways a teacher can encourage student curiosity."),
    ("transport", "Explain how public transit can shape a growing city."),
    ("mathematics", "Describe why probability is useful in everyday decisions."),
    ("materials", "Explain how recycling aluminum differs from recycling paper."),
    ("privacy", "Describe practical ways people can protect personal data online."),
)
# Prefixes used for the RQ1 curve and the attack threshold bins.
LONG_PREFIXES = (50, 100, 150, 200, 300)
ATTACK_BINS = (96, 128, 160, 192, 224)


def patch_tokenizer_loader() -> None:
    """Transformers 4.57 queries the Hub for Mistral tokenizers; stay offline."""
    PreTrainedTokenizerBase._patch_mistral_regex = classmethod(
        lambda cls, tokenizer, *args, **kwargs: tokenizer
    )


def load_generator(model_name: str, device: torch.device):
    patch_tokenizer_loader()
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16,
        device_map=device,
        local_files_only=True,
    )
    model.eval()
    return tokenizer, model


def generate(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    seed: int,
    watermarked: bool,
) -> tuple[str, list[int]]:
    return generate_batch(
        model,
        tokenizer,
        [prompt],
        device,
        max_new_tokens,
        [seed],
        watermarked,
    )[0]


def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int,
    seeds: list[int],
    watermarked: bool,
) -> list[tuple[str, list[int]]]:
    """Generate a batch of completions, left-padded for one forward pass."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch.manual_seed(seeds[0])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seeds[0])
    chat_texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    inputs = tokenizer(chat_texts, padding=True, return_tensors="pt").to(device)
    options: dict[str, Any] = {
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 100,
        "top_p": 1.0,
        "max_new_tokens": max_new_tokens,
    }
    if watermarked:
        options["watermarking_config"] = SynthIDTextWatermarkingConfig(
            keys=SYNTHID_KEY_A,
            ngram_len=SYNTHID_NGRAM_LEN,
            sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
            sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
            context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
        )
    with torch.inference_mode():
        output = model.generate(**inputs, **options)
    input_length = inputs["input_ids"].shape[-1]
    results: list[tuple[str, list[int]]] = []
    for index in range(len(prompts)):
        completion_ids = output[index, input_length:].tolist()
        while completion_ids and completion_ids[-1] in (
            tokenizer.eos_token_id,
            tokenizer.pad_token_id,
        ):
            completion_ids.pop()
        text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        results.append((text, completion_ids))
    del output, inputs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def command_generate_null(args: argparse.Namespace) -> None:
    root = Path(args.output_dir)
    text_dir = root / "null"
    text_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "null_manifest.jsonl"
    manifest = {record["text_id"]: record for record in read_jsonl(manifest_path)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_generator(args.model, device)
    total = args.n
    for start in range(0, total, args.batch_size):
        indices = []
        for index in range(start, min(start + args.batch_size, total)):
            text_id = f"null_{index:04d}"
            if (text_dir / f"{text_id}.txt").exists() and text_id in manifest:
                continue
            indices.append(index)
        if not indices:
            continue
        batch_prompts = [PROMPTS[index % len(PROMPTS)][1] for index in indices]
        batch_seeds = [SEED + 10_000 + index for index in indices]
        results = generate_batch(
            model,
            tokenizer,
            batch_prompts,
            device,
            args.max_new_tokens,
            batch_seeds,
            watermarked=False,
        )
        for index, (text, token_ids) in zip(indices, results):
            seed = SEED + 10_000 + index
            text_id = f"null_{index:04d}"
            topic = PROMPTS[index % len(PROMPTS)][0]
            prompt = PROMPTS[index % len(PROMPTS)][1]
            output_path = text_dir / f"{text_id}.txt"
            output_path.write_text(text + "\n", encoding="utf-8")
            manifest[text_id] = {
                "text_id": text_id,
                "topic": topic,
                "prompt": prompt,
                "seed": seed,
                "max_new_tokens": args.max_new_tokens,
                "word_count": len(re.findall(r"\b[\w'-]+\b", text, re.UNICODE)),
                "token_ids": token_ids,
                "path": str(output_path),
            }
            print(f"null {index + 1}/{total}: {len(token_ids)} tokens", flush=True)
        write_jsonl(manifest_path, list(manifest.values()))
    write_jsonl(manifest_path, list(manifest.values()))
    print(f"wrote {len(manifest)} null texts")


def command_generate_long_null(args: argparse.Namespace) -> None:
    """Null texts long enough for the N=300 prefix in the RQ1 curve."""
    root = Path(args.output_dir)
    text_dir = root / "null"
    text_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "null_manifest.jsonl"
    manifest = {record["text_id"]: record for record in read_jsonl(manifest_path)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_generator(args.model, device)
    for start in range(0, args.n, args.batch_size):
        indices = []
        for index in range(start, min(start + args.batch_size, args.n)):
            text_id = f"null_long_{index:04d}"
            if (text_dir / f"{text_id}.txt").exists() and text_id in manifest:
                continue
            indices.append(index)
        if not indices:
            continue
        batch_prompts = [PROMPTS[index % len(PROMPTS)][1] for index in indices]
        batch_seeds = [SEED + 30_000 + index for index in indices]
        results = generate_batch(
            model,
            tokenizer,
            batch_prompts,
            device,
            args.max_new_tokens,
            batch_seeds,
            watermarked=False,
        )
        for index, (text, token_ids) in zip(indices, results):
            seed = SEED + 30_000 + index
            text_id = f"null_long_{index:04d}"
            topic = PROMPTS[index % len(PROMPTS)][0]
            prompt = PROMPTS[index % len(PROMPTS)][1]
            output_path = text_dir / f"{text_id}.txt"
            output_path.write_text(text + "\n", encoding="utf-8")
            manifest[text_id] = {
                "text_id": text_id,
                "topic": topic,
                "prompt": prompt,
                "seed": seed,
                "max_new_tokens": args.max_new_tokens,
                "word_count": len(re.findall(r"\b[\w'-]+\b", text, re.UNICODE)),
                "token_ids": token_ids,
                "path": str(output_path),
            }
            print(f"null-long {index + 1}/{args.n}: {len(token_ids)} tokens", flush=True)
        write_jsonl(manifest_path, list(manifest.values()))
    write_jsonl(manifest_path, list(manifest.values()))
    print(f"wrote {len(manifest)} total null texts")


def command_generate_long(args: argparse.Namespace) -> None:
    root = Path(args.output_dir)
    text_dir = root / "long"
    text_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "long_manifest.jsonl"
    manifest = {record["text_id"]: record for record in read_jsonl(manifest_path)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_generator(args.model, device)
    entries = [(f"long_{index:03d}_{topic}", topic, prompt, index) for index, (topic, prompt) in enumerate(PROMPTS)]
    for start in range(0, len(entries), args.batch_size):
        chunk = entries[start : start + args.batch_size]
        batch_prompts = [prompt for _, _, prompt, _ in chunk]
        batch_seeds = [SEED + 20_000 + index for _, _, _, index in chunk]
        results = generate_batch(
            model,
            tokenizer,
            batch_prompts,
            device,
            args.max_new_tokens,
            batch_seeds,
            watermarked=True,
        )
        for (text_id, topic, prompt, index), (text, token_ids) in zip(chunk, results):
            if (text_dir / f"{text_id}.txt").exists() and text_id in manifest:
                continue
            seed = SEED + 20_000 + index
            output_path = text_dir / f"{text_id}.txt"
            output_path.write_text(text + "\n", encoding="utf-8")
            manifest[text_id] = {
                "text_id": text_id,
                "topic": topic,
                "prompt": prompt,
                "seed": seed,
                "max_new_tokens": args.max_new_tokens,
                "word_count": len(re.findall(r"\b[\w'-]+\b", text, re.UNICODE)),
                "token_ids": token_ids,
                "path": str(output_path),
            }
            print(f"long {index + 1}/{len(entries)}: {len(token_ids)} tokens", flush=True)
        write_jsonl(manifest_path, list(manifest.values()))
    write_jsonl(manifest_path, list(manifest.values()))
    print(f"wrote {len(manifest)} long texts")


def make_detector(model_name: str, subfolder: str, device: torch.device):
    patch_tokenizer_loader()
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    detector_model = BayesianDetectorModel.from_pretrained(
        DEFAULT_DETECTOR_MODEL,
        subfolder=subfolder,
        local_files_only=True,
    ).to(device)
    detector_model.eval()
    processor = SynthIDTextWatermarkLogitsProcessor(
        ngram_len=SYNTHID_NGRAM_LEN,
        keys=SYNTHID_KEY_A,
        sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
        sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
        context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
        device=device,
    )
    return SynthIDTextWatermarkDetector(detector_model, processor, tokenizer), tokenizer


def score_ids(detector, ids: list[int], device: torch.device) -> float:
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        return float(detector(input_ids)[0].detach().cpu().item())


def command_score(args: argparse.Namespace) -> None:
    root = Path(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector, tokenizer = make_detector(args.model, args.detector_subfolder, device)

    # 1) Null texts: full length and prefix bins.
    null_rows: list[dict[str, Any]] = []
    for record in read_jsonl(root / "null_manifest.jsonl"):
        ids = record["token_ids"]
        for length in (*ATTACK_BINS, *LONG_PREFIXES):
            if len(ids) < length:
                continue
            null_rows.append(
                {
                    "text_id": record["text_id"],
                    "length": length,
                    "posterior": score_ids(detector, ids[:length], device),
                }
            )
        print(f"null scored {record['text_id']}", flush=True)
    _write_csv(root / "null_scores.csv", null_rows)

    # 2) Long watermarked texts at the RQ1 prefixes.
    long_rows: list[dict[str, Any]] = []
    for record in read_jsonl(root / "long_manifest.jsonl"):
        ids = record["token_ids"]
        for length in LONG_PREFIXES:
            if len(ids) < length:
                continue
            long_rows.append(
                {
                    "text_id": record["text_id"],
                    "length": length,
                    "posterior": score_ids(detector, ids[:length], device),
                }
            )
        print(f"long scored {record['text_id']}", flush=True)
    _write_csv(root / "long_scores.csv", long_rows)

    # 3) Clean base texts and all existing attack texts, re-scored with the same
    # detector so every comparison uses one implementation.
    clean_rows: list[dict[str, Any]] = []
    for path in sorted((DEFAULT_ROOT / "base").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        ids = tokenizer(text, return_tensors="pt").input_ids[0].tolist()
        clean_rows.append(
            {
                "text_id": path.stem,
                "attack": "none",
                "requested_pct": 0,
                "token_count": len(ids),
                "posterior": score_ids(detector, ids, device),
            }
        )
    _write_csv(root / "base_scores.csv", clean_rows)

    attack_rows: list[dict[str, Any]] = []
    attacks_root = DEFAULT_ROOT / "attacks"
    for attack_dir in sorted(path for path in attacks_root.glob("*") if path.is_dir()):
        for budget_dir in sorted(
            path for path in attack_dir.glob("*") if path.is_dir() and path.name.isdigit()
        ):
            for path in sorted(budget_dir.glob("*.txt")):
                text = path.read_text(encoding="utf-8")
                ids = tokenizer(text, return_tensors="pt").input_ids[0].tolist()
                attack_rows.append(
                    {
                        "text_id": path.stem,
                        "attack": attack_dir.name,
                        "requested_pct": int(budget_dir.name),
                        "token_count": len(ids),
                        "posterior": score_ids(detector, ids, device),
                    }
                )
            print(f"attack scored {attack_dir.name}/{budget_dir.name}", flush=True)
    _write_csv(root / "attack_scores.csv", attack_rows)
    print(
        f"wrote {len(null_rows)} null, {len(long_rows)} long, "
        f"{len(clean_rows)} base and {len(attack_rows)} attack scores"
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_CALIBRATION))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    subparsers = parser.add_subparsers(dest="command", required=True)

    null = subparsers.add_parser("generate-null")
    null.add_argument("--n", type=int, default=200)
    null.add_argument("--max-new-tokens", type=int, default=224)
    null.add_argument("--batch-size", type=int, default=8)
    null.set_defaults(func=command_generate_null)

    long_null = subparsers.add_parser("generate-long-null")
    long_null.add_argument("--n", type=int, default=100)
    long_null.add_argument("--max-new-tokens", type=int, default=320)
    long_null.add_argument("--batch-size", type=int, default=8)
    long_null.set_defaults(func=command_generate_long_null)

    long = subparsers.add_parser("generate-long")
    long.add_argument("--max-new-tokens", type=int, default=320)
    long.add_argument("--batch-size", type=int, default=4)
    long.set_defaults(func=command_generate_long)

    score = subparsers.add_parser("score")
    score.add_argument("--detector-subfolder", default=DEFAULT_DETECTOR_SUBFOLDER)
    score.set_defaults(func=command_score)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
