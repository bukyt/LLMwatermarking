"""Generate a SynthID robustness corpus, apply edits, and score the results.

Typical workflow:
    python robustness_experiments.py generate
    python robustness_experiments.py attack
    python robustness_experiments.py score
    python robustness_experiments.py layers
    python robustness_experiments.py score-layers
    python closeness_check.py            # semantic/lexical text preservation per attack

The local paraphraser and translation models are downloaded from Hugging Face on
first use. Wikipedia dilution passages are also downloaded and cached locally. The
published SynthID experiment key is public and intended for research reproduction,
not production provenance. Layer-depth results are exploratory g-value averages;
the published Bayesian detector is trained for depth 30 only.
"""

import argparse
import difflib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BayesianDetectorModel,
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
    resolve_device,
)

DEFAULT_ROOT = Path("watermarked_texts")
PARAPHRASE_MODEL = "Qwen/Qwen3-1.7B"
EN_TO_FR_MODEL = "Helsinki-NLP/opus-mt-en-fr"
FR_TO_EN_MODEL = "Helsinki-NLP/opus-mt-fr-en"
MAGNITUDES = (1, 5, 10, 25, 50, 75)
LAYER_DEPTHS = (30, 60, 90)
TARGET_LENGTHS = (96, 128, 160, 192, 224)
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

WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def prompt_records() -> list[dict[str, Any]]:
    return [
        {
            "text_id": f"{index:03d}_{topic}",
            "topic": topic,
            "prompt": prompt,
            "max_new_tokens": TARGET_LENGTHS[(index - 1) // 4],
        }
        for index, (topic, prompt) in enumerate(PROMPTS, start=1)
    ]


def load_watermark_model(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model


def generate_completion(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    watermark_keys: list[int] | None,
    seed: int,
) -> str:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)
    options: dict[str, Any] = {
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 100,
        "top_p": 1.0,
        "max_new_tokens": max_new_tokens,
    }
    if watermark_keys is not None:
        options["watermarking_config"] = SynthIDTextWatermarkingConfig(
            keys=watermark_keys,
            ngram_len=SYNTHID_NGRAM_LEN,
            sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
            sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
            context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
        )
    with torch.inference_mode():
        output = model.generate(**inputs, **options)
    return tokenizer.decode(
        output[0, inputs["input_ids"].shape[-1] :],
        skip_special_tokens=True,
    ).strip()


def command_generate(args: argparse.Namespace) -> None:
    root = Path(args.output_dir)
    base_dir = root / "base"
    manifest_path = root / "manifest.jsonl"
    device = resolve_device(args.device)
    tokenizer, model = load_watermark_model(args.model, device)
    records = prompt_records()
    manifest: list[dict[str, Any]] = []

    for record in records:
        output_path = base_dir / f"{record['text_id']}.txt"
        text = generate_completion(
            model,
            tokenizer,
            record["prompt"],
            device,
            record["max_new_tokens"],
            SYNTHID_KEY_A,
            SEED + int(record["text_id"][:3]),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
        manifest.append(
            {
                **record,
                "path": str(output_path),
                "watermarked": True,
                "model": args.model,
                "watermark_depth": len(SYNTHID_KEY_A),
                "word_count": len(WORD_RE.findall(text)),
                "generated_token_count": len(tokenizer.encode(text)),
                "seed": SEED + int(record["text_id"][:3]),
            }
        )
        print(f"Generated {record['text_id']} ({manifest[-1]['word_count']} words)")

    write_jsonl(manifest_path, manifest)
    print(f"Saved 20 watermarked texts and manifest under {root}")


def changed_word_percentage(original: str, changed: str) -> float:
    original_words = [word.lower() for word in WORD_RE.findall(original)]
    changed_words = [word.lower() for word in WORD_RE.findall(changed)]
    if not original_words:
        return 0.0
    matcher = difflib.SequenceMatcher(a=original_words, b=changed_words, autojunk=False)
    unchanged = sum(block.size for block in matcher.get_matching_blocks())
    return 100.0 * (len(original_words) - unchanged) / len(original_words)


def selected_word_span(text: str, percentage: int, seed: int) -> tuple[int, int, int]:
    spans = list(WORD_RE.finditer(text))
    if not spans:
        raise ValueError("Text contains no words to transform.")
    count = max(1, round(len(spans) * percentage / 100))
    count = min(count, len(spans))
    start_index = random.Random(seed).randint(0, len(spans) - count)
    return spans[start_index].start(), spans[start_index + count - 1].end(), count


def output_attack(
    root: Path,
    text_id: str,
    attack: str,
    percentage: int,
    original: str,
    changed: str,
    target_words: int,
    actual_changed_pct: float | None = None,
) -> dict[str, Any]:
    output_path = root / "attacks" / attack / f"{percentage:02d}" / f"{text_id}.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(changed.rstrip() + "\n", encoding="utf-8")
    if actual_changed_pct is None:
        actual_changed_pct = changed_word_percentage(original, changed)
    return {
        "text_id": text_id,
        "attack": attack,
        "requested_pct": percentage,
        "target_words": target_words,
        "actual_changed_word_pct": round(actual_changed_pct, 2),
        "dilution_source": (
            "Salesforce/wikitext:wikitext-2-raw-v1/train" if attack == "dilution" else None
        ),
        "path": str(output_path),
    }


def get_wikitext_passages(cache_path: Path, limit: int = 200) -> list[str]:
    if cache_path.exists():
        passages = json.loads(cache_path.read_text(encoding="utf-8"))
        if passages:
            return passages

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the datasets package to fetch the WikiText corpus.") from exc

    print("Downloading human-written WikiText-2 passages; they will be cached locally.")
    dataset = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="train",
        streaming=True,
    ).shuffle(seed=SEED, buffer_size=10_000)
    passages = []
    for row in dataset:
        text = row.get("text", "")
        if (
            isinstance(text, str)
            and len(text.split()) > 20
            and not text.strip().startswith("=")
        ):
            passages.append(text.strip())
        if len(passages) >= limit:
            break
    if not passages:
        raise RuntimeError("The WikiText stream returned no usable article passages.")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(passages[:limit], ensure_ascii=False), encoding="utf-8")
    (cache_path.parent / "corpus_metadata.json").write_text(
        json.dumps(
            {
                "dataset": "Salesforce/wikitext",
                "configuration": "wikitext-2-raw-v1",
                "split": "train",
                "description": "Human-written Wikipedia passages used for dilution.",
                "license": "CC-BY-SA-3.0 and GFDL; see the dataset card for terms.",
                "dataset_card": "https://huggingface.co/datasets/Salesforce/wikitext",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return passages[:limit]


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")


def _clean_human(text: str) -> str:
    """Detokenise WikiText markup so inserted text reads like normal prose."""
    text = re.sub(r"\s*@([-.,])@\s*", r"\1", text)
    text = text.replace("@@@", " ").replace("@@", " ").replace("\ufffd", "-")
    text = re.sub(r"\s+'s\b", "'s", text)
    text = re.sub(r"\s+([,.;:!?%])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _human_sentences(passage: str) -> list[str]:
    """Split a human passage into whole, detokenised sentences."""
    lines = [line for line in passage.splitlines() if len(WORD_RE.findall(line)) >= 3]
    cleaned = _clean_human(" ".join(lines))
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned)]
    return [
        part for part in parts
        if len(WORD_RE.findall(part)) >= 5 and "==" not in part and "|" not in part
    ]


def _topic_overlap(content_words: set[str], passage: str) -> float:
    words = {word.lower() for word in WORD_RE.findall(passage)} - _FUNCTION_WORDS
    if not words:
        return 0.0
    return len(words & content_words) / len(words)


def dilution_attack(
    original: str,
    human_passages: list[str],
    percentage: int,
    seed: int,
) -> tuple[str, int, float]:
    """Insert human-written passages into the watermarked text (copy-paste dilution).

    ``percentage`` is the target human share of the final document: 50 means
    that half of the words in the result are human-written.  The watermarked
    text is left intact; whole human sentences, taken from the passages whose
    vocabulary overlaps the original most, are interleaved at paragraph
    boundaries, so the detector's aggregate score is diluted by null material
    rather than its watermarked tokens being replaced.
    """
    if not 0 < percentage < 100:
        raise ValueError("Dilution percentage must be between 1 and 99.")
    if not human_passages:
        raise ValueError("No human-text passages available for dilution.")
    rng = random.Random(seed)
    original_words = len(WORD_RE.findall(original))
    insert_target = max(1, round(percentage / (100 - percentage) * original_words))

    content_words = {word.lower() for word in WORD_RE.findall(original)} - _FUNCTION_WORDS
    ranked = sorted(
        range(len(human_passages)),
        key=lambda index: -_topic_overlap(content_words, human_passages[index]),
    )
    pool = [human_passages[index] for index in ranked[: max(1, len(human_passages) // 4)]]
    rng.shuffle(pool)

    sentences: list[str] = []
    inserted_words = 0
    for passage in pool:
        for sentence in _human_sentences(passage):
            sentences.append(sentence)
            inserted_words += len(WORD_RE.findall(sentence))
            if inserted_words >= insert_target:
                break
        if inserted_words >= insert_target:
            break
    if not sentences:
        raise ValueError("No usable human sentences for dilution.")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", original.strip()) if p.strip()]
    if not paragraphs:
        paragraphs = [original.strip()]
    block_count = max(1, min(3, len(sentences), len(paragraphs)))
    base, extra = divmod(len(sentences), block_count)
    blocks: list[str] = []
    cursor = 0
    for index in range(block_count):
        size = base + (1 if index < extra else 0)
        blocks.append(" ".join(sentences[cursor : cursor + size]))
        cursor += size

    positions = [
        min(len(paragraphs) - 1, int(index * len(paragraphs) / block_count))
        for index in range(block_count)
    ]
    pieces: list[str] = []
    block_index = 0
    for index, paragraph in enumerate(paragraphs):
        pieces.append(paragraph)
        if block_index < block_count and positions[block_index] == index:
            pieces.append(blocks[block_index])
            block_index += 1
    while block_index < block_count:
        pieces.append(blocks[block_index])
        block_index += 1

    text = "\n\n".join(pieces)
    total = len(WORD_RE.findall(text))
    human_fraction = 100.0 * inserted_words / total if total else 0.0
    return text, inserted_words, human_fraction


def load_wordnet():
    try:
        from nltk.corpus import wordnet

        try:
            wordnet.ensure_loaded()
        except LookupError:
            import nltk

            if not nltk.download("wordnet"):
                raise RuntimeError("Could not download the WordNet synonym database.")
            wordnet.ensure_loaded()
    except (ImportError, LookupError) as exc:
        raise RuntimeError(
            "WordNet data is missing. Install NLTK and run "
            "`python -c \"import nltk; nltk.download('wordnet')\"`."
        ) from exc
    return wordnet


# Function words are not meaning-bearing, and WordNet's rare senses for them
# (e.g. "through" -> "done") produce nonsense substitutions, so they are skipped.
_FUNCTION_WORDS = {
    "about", "above", "across", "after", "again", "against", "along", "also",
    "although", "among", "and", "another", "any", "around", "because", "before",
    "behind", "below", "beneath", "beside", "between", "both", "but", "by",
    "during", "each", "either", "else", "even", "ever", "every", "for", "from",
    "further", "here", "hers", "herself", "himself", "however", "into", "its",
    "itself", "just", "like", "many", "may", "might", "more", "most", "much",
    "must", "near", "neither", "never", "not", "now", "off", "once", "only",
    "onto", "other", "otherwise", "our", "ours", "ourselves", "out", "over",
    "own", "per", "perhaps", "quite", "rather", "same", "shall", "should",
    "since", "some", "still", "such", "than", "that", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those",
    "though", "through", "thus", "till", "too", "toward", "towards", "under",
    "until", "upon", "very", "via", "was", "were", "what", "when", "where",
    "whether", "which", "while", "who", "whom", "whose", "why", "will", "with",
    "within", "without", "would", "yet", "you", "your", "yours", "yourself",
}


def _dominant_pos(wordnet, word: str) -> str | None:
    synsets = wordnet.synsets(word)
    if not synsets:
        return None
    counts: dict[str, int] = {}
    for synset in synsets:
        counts[synset.pos()] = counts.get(synset.pos(), 0) + 1
    return max(counts, key=counts.get)


def _candidate_lemmas(wordnet, base: str, pos: str) -> list[str]:
    lemmas: set[str] = set()
    for synset in wordnet.synsets(base, pos=pos):
        for lemma in synset.lemmas():
            name = lemma.name().replace("_", " ")
            if " " in name or not name.isalpha() or len(name) < 3:
                continue
            if name.lower() != base.lower():
                lemmas.add(name.lower())
    return sorted(lemmas)


def _suffix_of(surface: str, base: str) -> str | None:
    """Which inflection ``surface`` carries relative to its lemma ``base``."""
    if surface == base:
        return ""
    if surface == base + "es" or surface == base + "s":
        return "s"
    if base.endswith("y") and surface == base[:-1] + "ies":
        return "s"
    if surface == base + "ing" or (base.endswith("e") and surface == base[:-1] + "ing"):
        return "ing"
    if surface == base + base[-1] + "ing":
        return "ing"
    if surface == base + "ed" or surface == base + "d":
        return "ed"
    if surface == base + base[-1] + "ed":
        return "ed"
    return None


def _needs_doubling(word: str) -> bool:
    if len(word) < 3:
        return False
    first, middle, last = word[-3], word[-2], word[-1]
    return last not in "aeiouwxy" and middle in "aeiou" and first not in "aeiou"


def _inflect(lemma: str, suffix: str) -> str:
    if suffix == "":
        return lemma
    if suffix == "ing":
        if lemma.endswith("e"):
            return lemma[:-1] + "ing"
        if _needs_doubling(lemma):
            return lemma + lemma[-1] + "ing"
        return lemma + "ing"
    if suffix == "ed":
        if lemma.endswith("e"):
            return lemma + "d"
        if _needs_doubling(lemma):
            return lemma + lemma[-1] + "ed"
        return lemma + "ed"
    if suffix == "s":
        if lemma.endswith(("s", "x", "z", "ch", "sh")):
            return lemma + "es"
        if lemma.endswith("y") and len(lemma) > 1 and lemma[-2] not in "aeiou":
            return lemma[:-1] + "ies"
        return lemma + "s"
    return lemma


def wordnet_substitute(original: str, percentage: int, seed: int) -> tuple[str, int]:
    wordnet = load_wordnet()

    spans = list(WORD_RE.finditer(original))
    eligible: list[tuple[int, str, str, str, str]] = []
    for index, match in enumerate(spans):
        source = match.group()
        if not source.isalpha() or len(source) < 4:
            continue
        if source.lower() in _FUNCTION_WORDS:
            continue
        pos = _dominant_pos(wordnet, source.lower())
        if pos is None:
            continue
        base = wordnet.morphy(source.lower(), pos=pos) or source.lower()
        suffix = _suffix_of(source.lower(), base)
        if suffix is None:
            continue
        if not _candidate_lemmas(wordnet, base, pos):
            continue
        eligible.append((index, source, base, pos, suffix))

    if not eligible:
        raise RuntimeError("No words in this text have usable WordNet synonyms.")
    target = max(1, round(len(spans) * percentage / 100))
    selected = random.Random(seed).sample(eligible, min(target, len(eligible)))

    replacements: dict[int, str] = {}
    for index, source, base, pos, suffix in selected:
        candidates = _candidate_lemmas(wordnet, base, pos)
        if not candidates:
            continue
        replacement = _inflect(random.Random(seed + index).choice(candidates), suffix)
        if replacement.lower() == source.lower():
            continue
        if source[0].isupper():
            replacement = replacement.capitalize()
        replacements[index] = replacement

    pieces: list[str] = []
    cursor = 0
    for index, span in enumerate(spans):
        pieces.append(original[cursor : span.start()])
        pieces.append(replacements.get(index, span.group()))
        cursor = span.end()
    pieces.append(original[cursor:])
    return "".join(pieces), target


def load_paraphraser(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()
    return tokenizer, model


_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove Qwen3 thinking traces (and any stray tags) from a generation."""
    text = _THINK_BLOCK_RE.sub("", text)
    text = _THINK_TAG_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def paraphrase_span(text: str, tokenizer, model, device: torch.device) -> str:
    prompt = (
        "Rewrite the passage in different wording while preserving its meaning and "
        "language. Return only the rewritten passage, without an introduction.\n\n"
        f"Passage:\n{text}"
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(device)
    except TypeError:
        # older chat templates do not accept the flag; strip the trace afterwards
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(device)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max(48, len(WORD_RE.findall(text)) * 3),
        )
    decoded = tokenizer.decode(
        output[0, inputs["input_ids"].shape[-1] :],
        skip_special_tokens=True,
    )
    return strip_thinking(decoded)


def load_translator(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.eval()
    return tokenizer, model


def translate(text: str, tokenizer, model, device: torch.device) -> str:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max(48, len(WORD_RE.findall(text)) * 3))
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


def command_attack(args: argparse.Namespace) -> None:
    root = Path(args.output_dir)
    manifest = load_jsonl(root / "manifest.jsonl")
    if not manifest:
        raise FileNotFoundError(f"No base manifest found under {root}; run the generate command first.")

    attacks = args.attacks
    magnitudes = args.magnitudes
    device = resolve_device(args.device)
    if "word_substitution" in attacks:
        load_wordnet()
    human_passages = (
        get_wikitext_passages(root / "corpora" / "wikitext_passages.json")
        if "dilution" in attacks
        else []
    )
    paraphraser = None
    translator_en_fr = None
    translator_fr_en = None
    if "paraphrase" in attacks:
        paraphraser = load_paraphraser(args.paraphrase_model, device)
    if "back_translation" in attacks:
        translator_en_fr = load_translator(args.en_to_fr_model, device)
        translator_fr_en = load_translator(args.fr_to_en_model, device)

    attack_records: list[dict[str, Any]] = []
    for record in manifest:
        original = Path(record["path"]).read_text(encoding="utf-8").strip()
        text_id = record["text_id"]
        for percentage in magnitudes:
            seed = SEED + int(text_id[:3]) * 100 + percentage
            if "dilution" in attacks:
                changed, inserted_words, human_fraction = dilution_attack(
                    original, human_passages, percentage, seed
                )
                attack_records.append(
                    output_attack(
                        root,
                        text_id,
                        "dilution",
                        percentage,
                        original,
                        changed,
                        inserted_words,
                        actual_changed_pct=human_fraction,
                    )
                )
            if "word_substitution" in attacks:
                changed, target = wordnet_substitute(original, percentage, seed)
                attack_records.append(
                    output_attack(
                        root,
                        text_id,
                        "word_substitution",
                        percentage,
                        original,
                        changed,
                        target,
                    )
                )
            if "paraphrase" in attacks:
                start, end, target = selected_word_span(original, percentage, seed)
                replacement = paraphrase_span(
                    original[start:end],
                    paraphraser[0],
                    paraphraser[1],
                    device,
                )
                changed = original[:start] + replacement + original[end:]
                attack_records.append(
                    output_attack(root, text_id, "paraphrase", percentage, original, changed, target)
                )
            if "back_translation" in attacks:
                start, end, target = selected_word_span(original, percentage, seed)
                translated = translate(
                    original[start:end],
                    translator_en_fr[0],
                    translator_en_fr[1],
                    device,
                )
                translated_back = translate(
                    translated,
                    translator_fr_en[0],
                    translator_fr_en[1],
                    device,
                )
                changed = original[:start] + translated_back + original[end:]
                attack_records.append(
                    output_attack(
                        root,
                        text_id,
                        "back_translation",
                        percentage,
                        original,
                        changed,
                        target,
                    )
                )
        print(f"Created requested variants for {text_id}")

    write_jsonl(root / "attacks_manifest.jsonl", attack_records)
    print(f"Saved {len(attack_records)} attack variants under {root / 'attacks'}")


def make_detector(args: argparse.Namespace, device: torch.device):
    detector_model = BayesianDetectorModel.from_pretrained(
        args.detector_model,
        subfolder=args.detector_subfolder,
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
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    return SynthIDTextWatermarkDetector(detector_model, processor, tokenizer), tokenizer


def command_score(args: argparse.Namespace) -> None:
    root = Path(args.output_dir)
    device = resolve_device(args.device)
    detector, tokenizer = make_detector(args, device)
    paths = sorted((root / "base").glob("*.txt"))
    paths.extend(sorted((root / "attacks").rglob("*.txt")))
    if not paths:
        raise FileNotFoundError(f"No base or attack texts found under {root}.")

    attack_records = {
        (record["text_id"], record["attack"], record["requested_pct"]): record
        for record in load_jsonl(root / "attacks_manifest.jsonl")
    }
    base_texts = {
        path.stem: path.read_text(encoding="utf-8").strip()
        for path in (root / "base").glob("*.txt")
    }
    output_path = root / "scores.csv"
    import csv

    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "text_id",
                "attack",
                "requested_pct",
                "actual_changed_word_pct",
                "dilution_source",
                "input_token_count",
                "watermarked_posterior_probability",
            ),
        )
        writer.writeheader()
        for path in paths:
            text = path.read_text(encoding="utf-8")
            input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
            with torch.inference_mode():
                score = detector(input_ids)[0].detach().cpu().item()
            relative = path.relative_to(root)
            parts = relative.parts
            if parts[0] == "base":
                text_id, attack, requested_pct = path.stem, "none", 0
                actual_changed_pct = 0.0
            else:
                attack, requested_pct, text_id = parts[1], int(parts[2]), path.stem
                attack_record = attack_records.get((text_id, attack, requested_pct))
                actual_changed_pct = (
                    attack_record["actual_changed_word_pct"]
                    if attack_record
                    else round(changed_word_percentage(base_texts[text_id], text), 2)
                )
            writer.writerow(
                {
                    "text_id": text_id,
                    "attack": attack,
                    "requested_pct": requested_pct,
                    "actual_changed_word_pct": actual_changed_pct,
                    "dilution_source": (
                        attack_records.get((text_id, attack, requested_pct), {}).get("dilution_source")
                        if attack == "dilution"
                        else ""
                    ),
                    "input_token_count": input_ids.shape[-1],
                    "watermarked_posterior_probability": score,
                }
            )
            print(f"Scored {relative}: {score:.4f}")
    print(f"Scores saved to {output_path}")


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


def command_layers(args: argparse.Namespace) -> None:
    root = Path(args.output_dir) / "layer_inflation"
    device = resolve_device(args.device)
    tokenizer, model = load_watermark_model(args.model, device)
    records: list[dict[str, Any]] = []

    for prompt_record in prompt_records():
        for depth in (0, *args.depths):
            condition = "unwatermarked" if depth == 0 else f"depth_{depth}"
            output_path = root / condition / f"{prompt_record['text_id']}.txt"
            keys = None if depth == 0 else expanded_keys(depth)
            text = generate_completion(
                model,
                tokenizer,
                prompt_record["prompt"],
                device,
                prompt_record["max_new_tokens"],
                keys,
                SEED + int(prompt_record["text_id"][:3]),
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(text + "\n", encoding="utf-8")
            records.append(
                {
                    **prompt_record,
                    "condition": condition,
                    "watermark_depth": depth,
                    "path": str(output_path),
                    "word_count": len(WORD_RE.findall(text)),
                    "generated_token_count": len(tokenizer.encode(text)),
                    "seed": SEED + int(prompt_record["text_id"][:3]),
                }
            )
            print(f"Generated {condition}/{prompt_record['text_id']}")

    write_jsonl(root / "manifest.jsonl", records)
    print(f"Saved layer-depth corpus under {root}")


def command_score_layers(args: argparse.Namespace) -> None:
    root = Path(args.output_dir) / "layer_inflation"
    manifest = load_jsonl(root / "manifest.jsonl")
    if not manifest:
        raise FileNotFoundError(f"No layer manifest found under {root}; run the layers command first.")

    import csv

    device = resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    output_path = root / "mean_g_scores.csv"
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("text_id", "condition", "watermark_depth", "token_count", "mean_g_value"),
        )
        writer.writeheader()
        for record in manifest:
            keys = expanded_keys(record["watermark_depth"]) if record["watermark_depth"] else SYNTHID_KEY_A
            processor = SynthIDTextWatermarkLogitsProcessor(
                ngram_len=SYNTHID_NGRAM_LEN,
                keys=keys,
                sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
                sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
                context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
                device=device,
            )
            text = Path(record["path"]).read_text(encoding="utf-8")
            input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
            g_values = processor.compute_g_values(input_ids).float()
            valid_mask = processor.compute_context_repetition_mask(input_ids).float()
            eos_mask = processor.compute_eos_token_mask(
                input_ids,
                tokenizer.eos_token_id,
            )[:, processor.ngram_len - 1 :].float()
            mask = valid_mask * eos_mask
            expanded_mask = mask.unsqueeze(-1).expand_as(g_values)
            denominator = expanded_mask.sum().item()
            mean_score = (
                (g_values * expanded_mask).sum().item() / denominator
                if denominator
                else float("nan")
            )
            writer.writerow(
                {
                    "text_id": record["text_id"],
                    "condition": record["condition"],
                    "watermark_depth": record["watermark_depth"],
                    "token_count": input_ids.shape[-1],
                    "mean_g_value": mean_score,
                }
            )
            print(f"Scored {record['condition']}/{record['text_id']}: {mean_score:.4f}")
    print(
        f"Exploratory raw g-value means saved to {output_path}; "
        "these are not detector probabilities or calibrated decisions."
    )


def positive_int_list(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integers.") from exc
    if not values or any(value <= 0 or value > 100 for value in values):
        raise argparse.ArgumentTypeError("Percentages must be between 1 and 100.")
    return values


def depth_list(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated layer depths.") from exc
    if not values or any(value < len(SYNTHID_KEY_A) for value in values):
        raise argparse.ArgumentTypeError(
            f"Depths must be at least {len(SYNTHID_KEY_A)}; depth 30 is the baseline."
        )
    return values


def add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", default=str(DEFAULT_ROOT))
    parser.add_argument("--device", default="auto")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="Generate the 20-text SynthID corpus.")
    add_common_options(generate)
    generate.add_argument("--model", default=DEFAULT_MODEL)
    generate.set_defaults(func=command_generate)

    attack = commands.add_parser("attack", help="Create per-text transformation variants.")
    add_common_options(attack)
    attack.add_argument(
        "--attacks",
        nargs="+",
        choices=("dilution", "word_substitution", "paraphrase", "back_translation"),
        default=("dilution", "word_substitution", "paraphrase", "back_translation"),
    )
    attack.add_argument("--magnitudes", type=positive_int_list, default=list(MAGNITUDES))
    attack.add_argument("--paraphrase-model", default=PARAPHRASE_MODEL)
    attack.add_argument("--en-to-fr-model", default=EN_TO_FR_MODEL)
    attack.add_argument("--fr-to-en-model", default=FR_TO_EN_MODEL)
    attack.set_defaults(func=command_attack)

    score = commands.add_parser("score", help="Score base and attack texts with the published detector.")
    add_common_options(score)
    score.add_argument("--model", default=DEFAULT_MODEL)
    score.add_argument("--detector-model", default=DEFAULT_DETECTOR_MODEL)
    score.add_argument("--detector-subfolder", default=DEFAULT_DETECTOR_SUBFOLDER)
    score.set_defaults(func=command_score)

    layers = commands.add_parser(
        "layers",
        help="Generate a separate unwatermarked and 30/60/90-depth corpus.",
    )
    add_common_options(layers)
    layers.add_argument("--model", default=DEFAULT_MODEL)
    layers.add_argument("--depths", type=depth_list, default=list(LAYER_DEPTHS[1:]))
    layers.set_defaults(func=command_layers)

    score_layers = commands.add_parser(
        "score-layers",
        help="Compare raw mean g-values for the layer-depth corpus.",
    )
    add_common_options(score_layers)
    score_layers.add_argument("--model", default=DEFAULT_MODEL)
    score_layers.set_defaults(func=command_score_layers)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.func(args)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
