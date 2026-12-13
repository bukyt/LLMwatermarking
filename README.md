# Statistical Watermarking of LLM-Generated Text

Code, data and paper for *"Statistical Watermarking of LLM-Generated Text: A Reproducible Evaluation and Robustness Analysis"* (University of Tartu, 2026).

The project tests the public **SynthID-Text** watermark on an open-weight model (Qwen3-4B-Instruct-2507). It then measures how often watermarked text is still detected:
1. at different text lengths,
2. after editing (back-translation, paraphrasing, word substitution, dilution), and
3. under layer inflation (deeper tournaments).

The paper's LaTeX source is in [`final/main.tex`](final/main.tex) and its figures are in [`final/figures/`](final/figures).

## Setup

- Python 3.12, PyTorch, Transformers 4.57, `sentence-transformers`, `nltk` (WordNet), Pillow/numpy.
- An NVIDIA GPU with about 12 GB of memory (the experiments ran on an RTX 3060 in fp16).
- Models are downloaded from Hugging Face:
  - `Qwen/Qwen3-4B-Instruct-2507` (generator)
  - `Qwen/Qwen3-1.7B` (paraphraser)
  - `Helsinki-NLP/opus-mt-en-fr` and `opus-mt-fr-en` (back-translation)
  - detector `xlr8harder/synthid-qwen3-4b-instruct-2507-detectors`, subfolder `same-model-matched/key-a/model`

The watermark keys are the **public research keys**, so this setup is for research only and is not secure.

## Repository layout

| File / folder | Purpose |
|---|---|
| `detection.py` | Generate plain or watermarked text and run the detector on a single text |
| `main400_experiments.py` | Main 400-token corpus: generate 20 watermarked and 100 unwatermarked texts, apply the four attacks at 50/75%, and score them |
| `main400_analysis.py` | Detection rate at 1% FPR, AUC and confidence intervals, plus the text-length (RQ1) analysis |
| `robustness_experiments.py` | Earlier robustness corpus with attacks at 1–75% strength, and their scoring |
| `calibration_experiments.py`, `statistical_analysis.py`, `score_null_tpr.py` | Detector thresholds at 1% FPR, computed from unwatermarked texts |
| `closeness_check.py` | Text preservation: semantic similarity and 5-gram retention |
| `token_tournament.py` | Custom closed-form, log-space tournament sampler, used for the layer-depth sweep |
| `generate_layer_sweep.py`, `regenerate_layers.py`, `score_*layer*.py`, `score_inflated_attack.py`, `score_depth30.py` | Layer-inflation experiments |
| `plot_*.py` | Paper figures (written to `final/figures/`) |
| `tournament_watermark.py`, `tournament_demo*/` | Small dependency-free demo of tournament watermarking with no LLM needed |
| `watermarked_texts/` | All generated, attacked and unwatermarked texts, with score CSVs |

## Reproducing the main results

```bash
python main400_experiments.py generate-base
python main400_experiments.py generate-null
python main400_experiments.py attack-backtrans
python main400_experiments.py attack-paraphrase
python main400_experiments.py attack-wordnet
python main400_experiments.py attack-dilution
python main400_experiments.py score
python main400_analysis.py
python closeness_check.py
python plot_attack_tpr_sweep.py
python plot_rq1.py
```

The layer-inflation results come from `generate_layer_sweep.py` and `score_layer_sweep.py`, followed by `plot_tournament_sweep.py` and `plot_layer_preservation.py`. The main seed is 2026, and each prompt uses its own fixed seed.

To check a single text:

```bash
python detection.py watermark --prompt "Explain statistical watermarking" --output marked.txt
python detection.py detect --input marked.txt
```

Use `--help` on any script to see all of its options.
