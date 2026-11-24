"""Token-level SynthID-Text tournament sampler for Qwen3-4B.

This implements the *non-distortionary* tournament sampling from Dathathri et
al. (Nature 2024): at each step draw 2**m candidate tokens iid from the model
distribution and run an m-layer knockout, layer ``l`` advancing the candidate
with the higher key-derived g-value ``g_l``.

Enumerating 2**m candidates is infeasible for m = 30..180, so we use the exact
closed form.  Let q be the distribution of survivors; for a pair match at layer
``l`` with Bernoulli(0.5) g-values, token v survives with probability

    s_l(v) = 0.5 * (1 - G_l + g_l(v)),   G_l = sum_v q(v) g_l(v),

so one knockout layer is exactly the update  q(v) <- q(v) * (1 - G_l + g_l(v)),
renormalised.  This is computed in log space (numerically stable at any depth),
which is the difference from the HF ``SynthIDTextWatermarkLogitsProcessor`` that
underflows beyond ~120 layers.

The g-function is a self-contained keyed PRF (blake2b): the n-gram context is
hashed with the key to a step seed r_t, and g_l(v) is the top bit of
``blake2b(r_t, v) * k_l`` for layer key ``k_l``.  Detection recomputes the mean
g-value over the first 30 keys, mirroring the "30-key configuration".

Usage:
    python token_tournament.py smoke          # one prompt, m=30 vs 180, sanity
    python token_tournament.py sweep          # 20 prompts x 6 depths
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import statistics
import struct
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

from detection import SYNTHID_KEY_A
from robustness_experiments import SEED, expanded_keys, prompt_records

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DETECT_LAYERS = 30
TEMPERATURE = 0.7
TOP_K = 100
ROOT = Path("watermarked_texts") / "layer_inflation" / "tournament"


def _prf(*parts: bytes) -> int:
    digest = hashlib.blake2b(digest_size=8)
    for part in parts:
        digest.update(len(part).to_bytes(4, "little"))
        digest.update(part)
    return int.from_bytes(digest.digest(), "little")


class TokenWatermark:
    """Keyed g-values for the tournament and its detector."""

    def __init__(self, keys: list[int], ngram: int = 4) -> None:
        self.keys = list(keys)
        self.layers = len(keys)
        self.ngram = ngram

    def step_seed(self, context_ids: list[int]) -> int:
        payload = b"".join(struct.pack("<I", i) for i in context_ids)
        return _prf(b"seed", payload)

    def g(self, step_seed: int, layer: int, token_id: int) -> int:
        """Bernoulli(0.5) g-value: top bit of blake2b(seed, token) * key_l."""
        base = _prf(b"g", step_seed.to_bytes(8, "little"), struct.pack("<I", token_id))
        return (base * self.keys[layer]) >> 63 & 1


class TournamentLogitsProcessor(LogitsProcessor):
    """Run one m-layer tournament per step and return the winner's log-distribution."""

    def __init__(self, watermark: TokenWatermark, temperature: float, top_k: int) -> None:
        self.watermark = watermark
        self.temperature = temperature
        self.top_k = top_k

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # scores: (batch, vocab) raw logits for the next token
        logits = scores.float() / self.temperature
        batch, vocab = logits.shape
        out = torch.full_like(logits, float("-inf"))
        for b in range(batch):
            topk_vals, topk_idx = logits[b].topk(self.top_k)  # (K,)
            step_seed = self.watermark.step_seed(
                input_ids[b, -self.watermark.ngram:].tolist()
            )
            g = torch.tensor(
                [self.watermark.g(step_seed, layer, int(t)) for t in topk_idx.tolist()
                 for layer in range(self.watermark.layers)],
                dtype=torch.float32, device=scores.device,
            ).view(self.top_k, self.watermark.layers)

            log_q = topk_vals - topk_vals.logsumexp(dim=0)
            for layer in range(self.watermark.layers):
                q = log_q.exp()
                g_l = g[:, layer]
                g_mass = (q * g_l).sum()
                factor = (1.0 - g_mass + g_l).clamp_min(1e-30)
                log_q = log_q + factor.log()
                log_q = log_q - log_q.logsumexp(dim=0)
            out[b].scatter_(0, topk_idx, log_q)
        return out


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int, watermark: TokenWatermark, seed: int) -> list[int]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, return_tensors="pt",
    ).to(model.device)
    processor = TournamentLogitsProcessor(watermark, TEMPERATURE, TOP_K)
    with torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
            max_new_tokens=max_new_tokens, logits_processor=[processor],
        )
    return output[0, inputs["input_ids"].shape[-1]:].tolist()


def mean_g(token_ids: list[int], watermark: TokenWatermark, n_layers: int | None = None) -> float:
    """Mean g-value over the first ``n_layers`` keys (default: all of ``watermark``)."""
    n_layers = watermark.layers if n_layers is None else n_layers
    values: list[int] = []
    for index in range(len(token_ids)):
        context = token_ids[max(0, index - watermark.ngram):index]
        step_seed = watermark.step_seed(context)
        for layer in range(n_layers):
            values.append(watermark.g(step_seed, layer, token_ids[index]))
    return sum(values) / len(values)


def _load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="cuda", local_files_only=True,
    )
    model.eval()
    return model, tokenizer


def smoke() -> None:
    model, tokenizer = _load()
    record = prompt_records()[0]
    seed = SEED + int(record["text_id"][:3])
    for depth in (30, 60, 120, 180):
        wm = TokenWatermark(expanded_keys(depth))
        start = time.time()
        ids = generate_text(model, tokenizer, record["prompt"], record["max_new_tokens"], wm, seed)
        det30 = TokenWatermark(expanded_keys(DETECT_LAYERS))
        matched = TokenWatermark(expanded_keys(depth))
        mg30 = mean_g(ids, det30, DETECT_LAYERS)
        mg_matched = mean_g(ids, matched, depth)
        text = tokenizer.decode(ids, skip_special_tokens=True)
        print(f"depth {depth:3d}: {len(ids)} tok  mean_g(30k)={mg30:.5f}  "
              f"mean_g(matched)={mg_matched:.5f}  {time.time()-start:.1f}s  | {text[:48]!r}", flush=True)


def sweep() -> None:
    model, tokenizer = _load()
    records = prompt_records()
    depths = (30, 60, 90, 120, 150, 180)
    det30 = TokenWatermark(expanded_keys(DETECT_LAYERS))
    rows = []
    for depth in depths:
        wm = TokenWatermark(expanded_keys(depth))
        for record in records:
            out_path = ROOT / f"depth_{depth}" / f"{record['text_id']}.txt"
            if out_path.exists():
                ids = tokenizer(out_path.read_text(encoding="utf-8"), return_tensors="pt")["input_ids"][0].tolist()
            else:
                seed = SEED + int(record["text_id"][:3])
                start = time.time()
                ids = generate_text(model, tokenizer, record["prompt"], record["max_new_tokens"], wm, seed)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(tokenizer.decode(ids, skip_special_tokens=True) + "\n", encoding="utf-8")
                print(f"depth {depth:3d} {record['text_id']} {time.time()-start:4.1f}s", flush=True)
            rows.append({
                "text_id": record["text_id"], "generation_depth": depth,
                "mean_g_30key": mean_g(ids, det30, DETECT_LAYERS),
                "mean_g_matched": mean_g(ids, wm, depth),
                "token_count": len(ids),
            })

    summary = ROOT / "sweep_scores.csv"
    summary.parent.mkdir(parents=True, exist_ok=True)
    with summary.open("w", encoding="utf-8") as stream:
        stream.write("text_id,generation_depth,mean_g_30key,mean_g_matched,token_count\n")
        for row in rows:
            stream.write(f"{row['text_id']},{row['generation_depth']},"
                         f"{row['mean_g_30key']:.6f},{row['mean_g_matched']:.6f},{row['token_count']}\n")
    print("\nresults (mean over 20 texts):")
    for key, label in (("mean_g_30key", "30-key detector (mismatch)"), ("mean_g_matched", "matched depth")):
        by_depth: dict[int, list[float]] = {}
        for row in rows:
            by_depth.setdefault(row["generation_depth"], []).append(row[key])
        print(f"  {label}:")
        for depth in depths:
            vals = by_depth[depth]
            print(f"    depth {depth:3d}: mean={statistics.fmean(vals):.6f} sd={statistics.stdev(vals):.6f}")
    print(f"wrote {summary}")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    (smoke if mode == "smoke" else sweep)()
