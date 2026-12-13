"""Build the 400-token main corpus and the 50%/75% attack variants.

Commands:
    generate-base      20 watermarked 400-token texts, one per prompt
    generate-null      100 unwatermarked 400-token texts for a local FPR check
    attack-dilution    copy-paste dilution at 50/75%
    attack-wordnet     WordNet word substitution at 50/75%
    attack-paraphrase  Qwen3-1.7B paraphrasing at 50/75%
    attack-backtrans   EN-FR-EN back-translation at 50/75%
    score              score base, attacks and null texts

Outputs live under ``watermarked_texts/main400`` and mirror the layout of the
main corpus (``base/`` and ``attacks/<attack>/<pct>/``).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault(
    "NLTK_DATA",
    r"C:\Users\joona\MachineLearning\text-generation-webui\extensions\superboogav2\nltk_data",
)
sys.path.insert(0, str(Path(".tmp") / "nltk_pkg"))
sys.path.insert(0, str(Path(".tmp") / "sp_pkg"))

import torch
from transformers import PreTrainedTokenizerBase

PreTrainedTokenizerBase._patch_mistral_regex = classmethod(
    lambda cls, tokenizer, *args, **kwargs: tokenizer
)

from calibration_experiments import (
    PROMPTS,
    SEED,
    generate_batch,
    load_generator,
    make_detector,
    score_ids,
)
from robustness_experiments import (
    WORD_RE,
    dilution_attack,
    load_paraphraser,
    load_translator,
    selected_word_span,
    strip_thinking,
    translate,
    wordnet_substitute,
)

ROOT = Path("watermarked_texts") / "main400"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAGNITUDES = (10, 25, 50, 75)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def command_generate_base(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    tokenizer, model = load_generator(MODEL, device)
    manifest = read_jsonl(ROOT / "base_manifest.jsonl")
    known = {row["text_id"] for row in manifest}
    count = min(args.n, len(PROMPTS))
    for start in range(0, count, 2):
        chunk = list(enumerate(PROMPTS))[start : start + 2]
        batch_prompts = [prompt for _, (_, prompt) in chunk]
        batch_seeds = [SEED + 40_000 + index for index, _ in chunk]
        results = generate_batch(
            model, tokenizer, batch_prompts, device, args.max_new_tokens, batch_seeds, watermarked=True
        )
        for (index, (topic, prompt)), (text, token_ids) in zip(chunk, results):
            text_id = f"400_{index:03d}_{topic}"
            if text_id in known:
                continue
            path = ROOT / "base" / f"{text_id}.txt"
            write_text(path, text)
            manifest.append(
                {
                    "text_id": text_id,
                    "topic": topic,
                    "prompt": prompt,
                    "seed": SEED + 40_000 + index,
                    "word_count": len(WORD_RE.findall(text)),
                    "token_ids": token_ids,
                    "path": str(path),
                }
            )
            print(f"base {index + 1}/20: {len(token_ids)} tokens", flush=True)
        write_jsonl(ROOT / "base_manifest.jsonl", manifest)
    write_jsonl(ROOT / "base_manifest.jsonl", manifest)


def command_generate_null(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    tokenizer, model = load_generator(MODEL, device)
    manifest = read_jsonl(ROOT / "null_manifest.jsonl")
    known = {row["text_id"] for row in manifest}
    for start in range(0, args.n, 2):
        indices = [
            index
            for index in range(start, min(start + 2, args.n))
            if f"400null_{index:04d}" not in known
        ]
        if not indices:
            continue
        prompts = [PROMPTS[index % len(PROMPTS)][1] for index in indices]
        seeds = [SEED + 50_000 + index for index in indices]
        results = generate_batch(
            model, tokenizer, prompts, device, args.max_new_tokens, seeds, watermarked=False
        )
        for index, (text, token_ids) in zip(indices, results):
            text_id = f"400null_{index:04d}"
            path = ROOT / "null" / f"{text_id}.txt"
            write_text(path, text)
            manifest.append(
                {
                    "text_id": text_id,
                    "seed": SEED + 50_000 + index,
                    "word_count": len(WORD_RE.findall(text)),
                    "token_ids": token_ids,
                    "path": str(path),
                }
            )
            print(f"null {index + 1}/{args.n}: {len(token_ids)} tokens", flush=True)
        write_jsonl(ROOT / "null_manifest.jsonl", manifest)
    write_jsonl(ROOT / "null_manifest.jsonl", manifest)


def base_records() -> list[dict[str, Any]]:
    return read_jsonl(ROOT / "base_manifest.jsonl")


def write_attack(attack: str, pct: int, text_id: str, original: str, changed: str) -> None:
    write_text(ROOT / "attacks" / attack / f"{pct:02d}" / f"{text_id}.txt", changed)


def command_attack_dilution(args: argparse.Namespace) -> None:
    passages = json.loads(Path("watermarked_texts/corpora/wikitext_passages.json").read_text(encoding="utf-8"))
    for row in base_records():
        original = Path(row["path"]).read_text(encoding="utf-8").strip()
        for pct in MAGNITUDES:
            path = ROOT / "attacks" / "dilution" / f"{pct:02d}" / f"{row['text_id']}.txt"
            if path.exists():
                continue
            seed = SEED + int(row["text_id"][:3]) + pct
            changed, _, _ = dilution_attack(original, passages, pct, seed)
            write_attack("dilution", pct, row["text_id"], original, changed)
        print(f"dilution done {row['text_id']}", flush=True)


def command_attack_wordnet(args: argparse.Namespace) -> None:
    for row in base_records():
        original = Path(row["path"]).read_text(encoding="utf-8").strip()
        for pct in MAGNITUDES:
            path = ROOT / "attacks" / "word_substitution" / f"{pct:02d}" / f"{row['text_id']}.txt"
            if path.exists():
                continue
            seed = SEED + int(row["text_id"][:3]) + pct
            changed, _ = wordnet_substitute(original, pct, seed)
            write_attack("word_substitution", pct, row["text_id"], original, changed)
        print(f"wordnet done {row['text_id']}", flush=True)


def paraphrase_text(text: str, tokenizer, model, device: torch.device) -> str:
    prompt = (
        "Rewrite the passage in different wording while preserving its meaning and "
        "language. Return only the rewritten passage, without an introduction.\n\n"
        f"Passage:\n{text}"
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    inputs = tokenizer(rendered, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max(48, len(WORD_RE.findall(text)) * 3),
        )
    decoded = tokenizer.decode(
        output[0, inputs["input_ids"].shape[-1] :], skip_special_tokens=True
    )
    return strip_thinking(decoded)


def command_attack_paraphrase(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    tokenizer, model = load_paraphraser(args.paraphrase_model, device)
    for row in base_records()[: args.n]:
        original = Path(row["path"]).read_text(encoding="utf-8").strip()
        for pct in MAGNITUDES:
            path = ROOT / "attacks" / "paraphrase" / f"{pct:02d}" / f"{row['text_id']}.txt"
            if path.exists():
                continue
            seed = SEED + int(row["text_id"][:3]) + pct
            start, end, _ = selected_word_span(original, pct, seed)
            replacement = paraphrase_text(original[start:end], tokenizer, model, device)
            changed = original[:start] + replacement + original[end:]
            write_attack("paraphrase", pct, row["text_id"], original, changed)
            print(f"paraphrase done {row['text_id']} {pct}%", flush=True)


def command_attack_backtranslation(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    en_fr = load_translator(args.en_to_fr_model, device)
    fr_en = load_translator(args.fr_to_en_model, device)
    for row in base_records()[: args.n]:
        original = Path(row["path"]).read_text(encoding="utf-8").strip()
        for pct in MAGNITUDES:
            path = ROOT / "attacks" / "back_translation" / f"{pct:02d}" / f"{row['text_id']}.txt"
            if path.exists():
                continue
            seed = SEED + int(row["text_id"][:3]) + pct
            start, end, _ = selected_word_span(original, pct, seed)
            french = translate(original[start:end], en_fr[0], en_fr[1], device)
            back = translate(french, fr_en[0], fr_en[1], device)
            changed = original[:start] + back + original[end:]
            write_attack("back_translation", pct, row["text_id"], original, changed)
            print(f"backtranslation done {row['text_id']} {pct}%", flush=True)


def command_score(args: argparse.Namespace) -> None:
    import csv

    device = torch.device("cuda")
    detector, tokenizer = make_detector(MODEL, args.detector_subfolder, device)
    rows: list[dict[str, Any]] = []

    def add(text_id: str, attack: str, pct: int, text: str) -> None:
        ids = tokenizer(text, return_tensors="pt").input_ids[0].tolist()
        posterior = score_ids(detector, ids, device)
        rows.append(
            {
                "text_id": text_id,
                "attack": attack,
                "requested_pct": pct,
                "token_count": len(ids),
                "posterior": posterior,
                "watermarked_posterior_probability": posterior,
            }
        )

    for row in base_records():
        add(row["text_id"], "none", 0, Path(row["path"]).read_text(encoding="utf-8"))
        print(f"scored base {row['text_id']}", flush=True)
    for attack in ("paraphrase", "word_substitution", "dilution", "back_translation"):
        for pct in MAGNITUDES:
            for row in base_records():
                path = ROOT / "attacks" / attack / f"{pct:02d}" / f"{row['text_id']}.txt"
                if path.exists():
                    add(row["text_id"], attack, pct, path.read_text(encoding="utf-8"))
            print(f"scored {attack} {pct}", flush=True)
    for row in read_jsonl(ROOT / "null_manifest.jsonl"):
        add(row["text_id"], "null", 0, Path(row["path"]).read_text(encoding="utf-8"))
    print(f"scored {len(rows)} texts", flush=True)

    with (ROOT / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    prefix_rows: list[dict[str, Any]] = []
    for kind, manifest_name in (("base", "base_manifest.jsonl"), ("null", "null_manifest.jsonl")):
        for row in read_jsonl(ROOT / manifest_name):
            ids = row["token_ids"]
            for length in (50, 100, 200, 300, 400):
                if len(ids) < length:
                    continue
                prefix_rows.append(
                    {
                        "text_id": row["text_id"],
                        "kind": kind,
                        "length": length,
                        "posterior": score_ids(detector, ids[:length], device),
                    }
                )
            print(f"scored prefixes {kind} {row['text_id']}", flush=True)
    with (ROOT / "prefix_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(prefix_rows[0].keys()))
        writer.writeheader()
        writer.writerows(prefix_rows)
    print(f"scored {len(prefix_rows)} prefixes", flush=True)


def command_score_dilution_null(args: argparse.Namespace) -> None:
    """Score unwatermarked Qwen+WikiText mixtures at the dilution lengths."""
    import csv

    device = torch.device("cuda")
    detector, tokenizer = make_detector(MODEL, args.detector_subfolder, device)
    passages = json.loads(
        Path("watermarked_texts/corpora/wikitext_passages.json").read_text(encoding="utf-8")
    )
    rows = []
    for pct in (10, 25, 50, 75):
        for row in read_jsonl(ROOT / "null_manifest.jsonl"):
            original = Path(row["path"]).read_text(encoding="utf-8").strip()
            seed = SEED + int(row["text_id"].split("_")[-1]) + pct
            changed, _, _ = dilution_attack(original, passages, pct, seed)
            ids = tokenizer(changed, return_tensors="pt").input_ids[0].tolist()
            rows.append(
                {
                    "text_id": row["text_id"],
                    "requested_pct": pct,
                    "token_count": len(ids),
                    "posterior": score_ids(detector, ids, device),
                }
            )
        print(f"dilution null {pct} done", flush=True)
    with (ROOT / "dilution_null_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} dilution null scores", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    base = sub.add_parser("generate-base")
    base.add_argument("--max-new-tokens", type=int, default=400)
    base.add_argument("--n", type=int, default=20)
    base.set_defaults(func=command_generate_base)

    null = sub.add_parser("generate-null")
    null.add_argument("--n", type=int, default=100)
    null.add_argument("--max-new-tokens", type=int, default=400)
    null.set_defaults(func=command_generate_null)

    for name, func in (
        ("attack-dilution", command_attack_dilution),
        ("attack-wordnet", command_attack_wordnet),
    ):
        sub.add_parser(name).set_defaults(func=func)

    paraphrase = sub.add_parser("attack-paraphrase")
    paraphrase.add_argument("--paraphrase-model", default="Qwen/Qwen3-1.7B")
    paraphrase.add_argument("--n", type=int, default=20)
    paraphrase.set_defaults(func=command_attack_paraphrase)

    back = sub.add_parser("attack-backtrans")
    back.add_argument("--en-to-fr-model", default="Helsinki-NLP/opus-mt-en-fr")
    back.add_argument("--fr-to-en-model", default="Helsinki-NLP/opus-mt-fr-en")
    back.add_argument("--n", type=int, default=20)
    back.set_defaults(func=command_attack_backtranslation)

    score = sub.add_parser("score")
    score.add_argument("--detector-subfolder", default="same-model-matched/key-a/model")
    score.set_defaults(func=command_score)

    dil_null = sub.add_parser("score-dilution-null")
    dil_null.add_argument("--detector-subfolder", default="same-model-matched/key-a/model")
    dil_null.set_defaults(func=command_score_dilution_null)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
