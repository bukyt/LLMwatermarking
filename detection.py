"""Generate plain or SynthID-watermarked text and check it with a trained detector.

Examples:
    python detection.py generate --prompt "Explain statistical watermarking" --output plain.txt
    python detection.py watermark --prompt "Explain statistical watermarking" --output marked.txt
    python detection.py detect --input marked.txt

The defaults use a public Qwen3-4B SynthID research detector and its matching
experiment key/profile. That key is public for reproducibility and must not be used
for production provenance.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BayesianDetectorModel,
    SynthIDTextWatermarkDetector,
    SynthIDTextWatermarkLogitsProcessor,
    SynthIDTextWatermarkingConfig,
)

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_DETECTOR_MODEL = "xlr8harder/synthid-qwen3-4b-instruct-2507-detectors"
DEFAULT_DETECTOR_SUBFOLDER = "same-model-matched/key-a/model"
SYNTHID_KEY_A = [
    1595753567, 211993291, 1626610973, 123719813, 571240442, 632688358,
    1890107887, 900780959, 1571948621, 1887750956, 1569774007, 1368496691,
    272393319, 142870043, 753507233, 1955472042, 998209172, 280344101,
    610001401, 1919749651, 1680992384, 1738322143, 1720502829, 829000807,
    2130571033, 638104239, 1888337225, 1378139789, 1706066356, 525438165,
]
SYNTHID_NGRAM_LEN = 5
SYNTHID_SAMPLING_TABLE_SEED = 0
SYNTHID_SAMPLING_TABLE_SIZE = 65_536
SYNTHID_CONTEXT_HISTORY_SIZE = 1024


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_name)


def load_generator(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model


def generate(args: argparse.Namespace, watermarked: bool) -> None:
    device = resolve_device(args.device)
    tokenizer, model = load_generator(args.model, device)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)
    generation_options = {
        "do_sample": True,
        "max_new_tokens": args.max_new_tokens,
        "temperature": 0.7,
        "top_k": 100,
        "top_p": 1.0,
    }

    if watermarked:
        generation_options["watermarking_config"] = SynthIDTextWatermarkingConfig(
            keys=SYNTHID_KEY_A,
            ngram_len=SYNTHID_NGRAM_LEN,
            sampling_table_seed=SYNTHID_SAMPLING_TABLE_SEED,
            sampling_table_size=SYNTHID_SAMPLING_TABLE_SIZE,
            context_history_size=SYNTHID_CONTEXT_HISTORY_SIZE,
        )

    with torch.inference_mode():
        sequences = model.generate(**inputs, **generation_options)

    text = tokenizer.decode(
        sequences[0, inputs["input_ids"].shape[-1] :],
        skip_special_tokens=True,
    )
    Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(f"{'Watermarked' if watermarked else 'Unwatermarked'} text saved to {args.output}")


def detect(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    detector_model = BayesianDetectorModel.from_pretrained(
        args.detector_model,
        subfolder=args.detector_subfolder,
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
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    detector = SynthIDTextWatermarkDetector(detector_model, logits_processor, tokenizer)

    text = Path(args.input).read_text(encoding="utf-8")
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
    with torch.inference_mode():
        posterior = detector(input_ids)[0].detach().cpu().item()

    print(
        json.dumps(
            {
                "input_token_count": input_ids.shape[-1],
                "watermarked_posterior_probability": posterior,
                "note": (
                    "Research score, not proof of watermarking. This detector's "
                    "published operating point was evaluated at 200 visible tokens."
                ),
            },
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    for name in ("generate", "watermark"):
        command = commands.add_parser(
            name,
            help="Generate text without watermarking." if name == "generate"
            else "Generate text with SynthID watermarking.",
        )
        command.add_argument("--prompt", required=True, help="Prompt to continue.")
        command.add_argument("--output", required=True, help="File to save generated text.")
        command.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID.")
        command.add_argument("--max-new-tokens", type=int, default=200)
        command.add_argument("--device", default="auto", help="Device such as auto, cpu, or cuda.")
    detector = commands.add_parser("detect", help="Test text with a trained SynthID detector.")
    detector.add_argument("--input", required=True, help="Text file to check.")
    detector.add_argument(
        "--detector-model",
        default=DEFAULT_DETECTOR_MODEL,
        help="Hugging Face repository or local path for the trained detector.",
    )
    detector.add_argument(
        "--detector-subfolder",
        default=DEFAULT_DETECTOR_SUBFOLDER,
        help="Detector bundle inside the repository.",
    )
    detector.add_argument("--model", default=DEFAULT_MODEL, help="Matching tokenizer model ID.")
    detector.add_argument("--device", default="auto", help="Device such as auto, cpu, or cuda.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "generate":
        generate(args, watermarked=False)
    elif args.command == "watermark":
        generate(args, watermarked=True)
    else:
        detect(args)


if __name__ == "__main__":
    main()
