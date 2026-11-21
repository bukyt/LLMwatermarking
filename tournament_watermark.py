#!/usr/bin/env python3
"""A tiny, dependency-free SynthID-style tournament watermarking demo.

The point of this script is to make the *mechanism* of SynthID-Text
(Dathathri et al., Nature 2024) visible on a text you already have, without an
LLM, a GPU or a tokenizer download.

How the "model" works
---------------------
``dorian.txt`` is tokenised into word tokens.  By default the fake model is a
small **synonym model**: at each position it proposes the original word with
probability ``1 - synonym_mass`` and each of that word's curated synonyms with
the remaining mass::

    p(w) = 1 - synonym_mass      if w == original word
         = synonym_mass / N      for each of the N synonyms

Words without a synonym are deterministic, so the marked text stays readable
and the watermark only acts where the model is genuinely uncertain.  Pass
``--model ngram`` to use the older n-gram proposal, which is noisier but has a
much larger candidate pool.

At every position the model is *teacher-forced* on the original chapter, so the
unwatermarked and watermarked runs both face exactly the same proposal
distribution.  That isolates the effect of the sampler.

How the watermark works
-----------------------
This follows the Tournament sampling algorithm from the SynthID-Text paper:

1. Draw ``M = 2 ** m`` candidate tokens iid from ``p`` (duplicates allowed).
2. Shuffle the candidates and arrange them in a binary bracket.
3. In round ``l`` every pair is compared with that layer's random function
   ``g_l(context, token)`` in [0, 1); the higher score advances (ties are
   broken by a coin flip).
4. The last token standing is the output token.  Repeat for the next position,
   using the generated text itself as the context for ``g``.

The ``g`` functions are keyed hashes: the context is hashed with a secret key
to obtain a per-step seed ``r_t``, and each layer hashes
``(r_t, layer, token)``.  Detection recomputes the mean g-value of the text and
tests it against the null mean 0.5 with a one-sided z-test (plus an optional
empirical null over random keys).

The model is a toy, not a language model, so the generated text is locally
plausible but not globally coherent.  That is fine: the purpose is to see
*which words* the sampler picks and *why*.

Usage
-----
::

    python tournament_watermark.py
    python tournament_watermark.py --synonym-mass 0.7 --layers 4
    python tournament_watermark.py --model ngram --max-tokens 500

Outputs (in ``tournament_demo/`` by default)::

    original.txt  plain.txt  marked.txt
    report.html   trace.json summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_SOURCE = Path("dorian.txt")
DEFAULT_OUT_DIR = Path("tournament_demo")
WORD_RE = re.compile(r"[A-Za-z]+(?:['\u2019\-][A-Za-z]+)*")
TWO_POW_64 = 1 << 64

# A small, hand-curated thesaurus for the demo.  Keys are surface forms
# (lower-case), values are same-inflection synonyms, so a substitution needs no
# morphology.  Words that are not listed are simply never substituted, which is
# why the marked sample stays readable.  This is deliberately chapter-sized:
# there is no WordNet/NLTK dependency in this demo.
SYNONYMS: dict[str, list[str]] = {
    # people and things
    "man": ["gentleman", "fellow"],
    "men": ["gentlemen", "fellows"],
    "people": ["folk", "persons"],
    "friend": ["companion", "comrade"],
    "friends": ["companions", "comrades"],
    "fellow": ["chap", "companion"],
    "lady": ["woman", "gentlewoman"],
    "wife": ["spouse"],
    "painter": ["artist"],
    "artist": ["painter"],
    "portrait": ["picture", "painting", "likeness"],
    "picture": ["painting", "portrait", "image"],
    "thing": ["object", "matter", "item"],
    "life": ["existence", "being"],
    "beauty": ["loveliness", "comeliness", "splendour"],
    "time": ["moment"],
    "room": ["chamber"],
    "work": ["labour", "toil"],
    "reason": ["cause", "motive"],
    "world": ["earth", "globe"],
    "personality": ["character", "nature"],
    "day": ["daytime"],
    "idea": ["notion", "concept", "thought"],
    "summer": ["summertime"],
    "garden": ["grounds", "park"],
    "door": ["doorway", "portal"],
    "grass": ["turf", "lawn"],
    "expression": ["look", "countenance"],
    "name": ["title", "appellation"],
    "sound": ["noise", "tone"],
    "silence": ["stillness", "quiet"],
    "music": ["melody", "harmony"],
    "voice": ["tones", "speech"],
    "face": ["countenance", "visage"],
    "soul": ["spirit", "psyche"],
    "mind": ["intellect", "brain"],
    "dream": ["reverie", "vision"],
    "shadow": ["shade", "silhouette"],
    "wind": ["breeze", "draught"],
    "odor": ["scent", "smell", "fragrance"],
    "scent": ["fragrance", "perfume", "aroma"],
    "perfume": ["fragrance", "scent", "aroma"],
    "rose": ["bloom", "blossom"],
    "roses": ["blooms", "blossoms"],
    "flower": ["blossom", "bloom"],
    "flowers": ["blossoms", "blooms"],
    "sky": ["heavens", "firmament"],
    "night": ["nightfall", "darkness"],
    "sea": ["ocean"],
    "water": ["waters"],
    "air": ["atmosphere", "breeze"],
    "fear": ["dread", "terror"],
    "love": ["affection", "passion"],
    "joy": ["delight", "gladness"],
    "pain": ["anguish", "suffering"],
    "sorrow": ["grief", "sadness"],
    "pleasure": ["delight", "enjoyment"],
    "secret": ["mystery"],
    "power": ["strength", "might"],
    "truth": ["fact", "verity"],
    "story": ["tale"],
    "book": ["volume"],
    "house": ["dwelling", "residence"],
    "window": ["casement"],
    "morning": ["morn"],
    "evening": ["eve", "dusk"],
    "moment": ["instant", "minute"],
    # adjectives
    "young": ["youthful", "adolescent"],
    "old": ["aged", "elderly"],
    "strange": ["curious", "odd", "peculiar", "unusual"],
    "beautiful": ["lovely", "handsome", "comely"],
    "good": ["fine", "excellent", "worthy"],
    "great": ["grand", "magnificent", "excellent"],
    "long": ["lengthy", "extended"],
    "little": ["small", "tiny"],
    "heavy": ["weighty", "oppressive", "ponderous"],
    "soft": ["gentle", "tender", "mild"],
    "dark": ["dim", "gloomy", "shadowy"],
    "bright": ["radiant", "luminous", "vivid"],
    "cold": ["chill", "chilly"],
    "warm": ["mild", "balmy"],
    "big": ["large", "great", "huge"],
    "small": ["little", "tiny", "slight"],
    "rich": ["wealthy", "affluent"],
    "poor": ["destitute", "impoverished"],
    "new": ["fresh", "novel"],
    "true": ["genuine", "real"],
    "real": ["genuine", "actual"],
    "sure": ["certain", "positive"],
    "vain": ["conceited", "proud"],
    "proud": ["haughty", "arrogant"],
    "shy": ["timid", "bashful"],
    "brave": ["bold", "courageous"],
    "kind": ["gentle", "benevolent"],
    "cruel": ["harsh", "brutal"],
    "happy": ["glad", "joyful"],
    "tired": ["weary", "fatigued"],
    "afraid": ["fearful", "frightened"],
    "alone": ["solitary", "lone"],
    "free": ["unbound", "liberated"],
    "full": ["filled", "brimming"],
    "empty": ["vacant", "hollow"],
    "far": ["distant", "remote"],
    "high": ["lofty", "tall"],
    "deep": ["profound", "bottomless"],
    "wide": ["broad", "expansive"],
    "thick": ["dense", "heavy"],
    "thin": ["slender", "lean"],
    "hard": ["firm", "solid"],
    "easy": ["simple", "effortless"],
    "quick": ["swift", "rapid"],
    "slow": ["sluggish", "unhurried"],
    "loud": ["noisy", "booming"],
    "sudden": ["abrupt", "unexpected"],
    "usual": ["customary", "normal"],
    "rare": ["uncommon", "scarce"],
    "common": ["ordinary", "usual"],
    "dear": ["beloved", "cherished"],
    "extraordinary": ["remarkable", "exceptional"],
    "curious": ["odd", "strange"],
    "silly": ["foolish", "absurd"],
    "intellectual": ["cerebral", "thoughtful"],
    "perfect": ["flawless", "faultless"],
    "wonderful": ["marvellous", "splendid"],
    "terrible": ["dreadful", "awful"],
    "important": ["significant", "weighty"],
    "famous": ["renowned", "celebrated"],
    "clever": ["intelligent", "bright"],
    "foolish": ["silly", "unwise"],
    "lovely": ["beautiful", "charming"],
    "pale": ["white", "ashen"],
    "white": ["pale", "snowy"],
    "golden": ["gilded", "bright"],
    "best": ["finest"],
    "better": ["finer"],
    "least": ["smallest", "slightest"],
    "same": ["identical"],
    # verbs
    "tell": ["inform"],
    "say": ["remark", "observe", "state"],
    "said": ["replied", "remarked", "observed"],
    "believe": ["think", "trust", "credit"],
    "make": ["create", "produce", "craft"],
    "want": ["desire", "wish", "crave"],
    "told": ["informed"],
    "understand": ["comprehend", "grasp", "fathom"],
    "looking": ["gazing", "watching", "glancing"],
    "met": ["encountered", "greeted"],
    "send": ["dispatch", "transmit"],
    "see": ["observe", "perceive", "behold"],
    "made": ["created", "produced"],
    "suppose": ["imagine", "assume"],
    "married": ["wedded", "wed"],
    "murmured": ["whispered", "muttered"],
    "came": ["arrived", "approached"],
    "laugh": ["chuckle", "giggle"],
    "seem": ["appear", "look"],
    "exhibit": ["display", "show"],
    "knew": ["realized", "understood"],
    "live": ["dwell", "reside"],
    "explain": ["clarify", "describe"],
    "look": ["gaze", "glance", "observe"],
    "know": ["comprehend", "understand"],
    "felt": ["sensed", "experienced"],
    "seemed": ["appeared", "looked"],
    "smiled": ["grinned", "beamed"],
    "replied": ["answered", "responded"],
    "asked": ["questioned"],
    "began": ["started", "commenced"],
    "stopped": ["ceased", "halted"],
    "moved": ["stirred", "shifted"],
    "walked": ["strolled", "stepped"],
    "opened": ["unclosed", "unfastened"],
    "closed": ["shut", "sealed"],
    "took": ["grasped", "seized"],
    "gave": ["offered", "presented"],
    "found": ["discovered", "located"],
    "kept": ["retained", "maintained"],
    "brought": ["carried", "delivered"],
    "put": ["placed", "set"],
    "wrote": ["penned", "composed"],
    "read": ["perused", "studied"],
    "listened": ["attended"],
    "watched": ["observed", "viewed"],
    "waited": ["lingered", "tarried"],
    "changed": ["altered", "transformed"],
    "grew": ["developed", "expanded"],
    "fell": ["dropped", "descended"],
    "wished": ["desired", "longed"],
    "hoped": ["trusted", "expected"],
    "feared": ["dreaded", "doubted"],
    "loved": ["adored", "cherished"],
    "hated": ["loathed", "detested"],
    "sighed": ["exhaled", "breathed"],
    "nodded": ["inclined", "agreed"],
    "laughed": ["chuckled", "giggled"],
    "wept": ["sobbed", "mourned"],
    "played": ["performed", "enacted"],
    "worked": ["laboured", "toiled"],
    "lived": ["dwelt", "resided"],
    "died": ["perished", "passed"],
    "ended": ["finished", "concluded"],
    "helped": ["assisted", "aided"],
    "showed": ["displayed", "revealed"],
}

# Polysemous words whose synonyms would change the sense here: "a rich odor" is
# not "a wealthy odor", "a kind of" is not "a gentle of", "as usual" is an idiom.
# Keeping them out of the synonym pool is safer than a wrong-sense swap.
_POLYSEMOUS = {
    "rich", "kind", "usual", "great", "hard", "poor", "least", "same", "vain",
    "full", "far", "high", "deep", "wide", "make", "made", "see", "came",
    "took", "gave", "grew", "fell", "name", "long", "sound", "brought",
    "thin", "heavy", "world", "told", "thing", "look", "intellectual",
}
SYNONYMS = {word: options for word, options in SYNONYMS.items() if word not in _POLYSEMOUS}

# ---------------------------------------------------------------------------
# Tokenisation and surface rendering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Token:
    """A word occurrence, with its surface form and character span."""

    surface: str
    canon: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    return [
        Token(match.group(), match.group().lower(), match.start(), match.end())
        for match in WORD_RE.finditer(text)
    ]


def apply_case(word: str, template: str) -> str:
    """Render ``word`` with the capitalisation pattern of ``template``."""
    if len(template) > 1 and template.isupper():
        return word.upper()
    if template[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def render_text(text: str, tokens: Sequence[Token], chosen: Sequence[str]) -> str:
    """Re-insert chosen words into the original text, preserving spacing."""
    pieces: list[str] = []
    cursor = 0
    for token, word in zip(tokens, chosen):
        pieces.append(text[cursor : token.start])
        pieces.append(apply_case(word, token.surface))
        cursor = token.end
    line_end = text.find("\n", cursor)
    pieces.append(text[cursor : line_end if line_end != -1 else len(text)])
    pieces.append("\n")
    return "".join(pieces)


# ---------------------------------------------------------------------------
# Keyed random functions (the "random seed generator" and the g functions)
# ---------------------------------------------------------------------------


def prf(*parts: bytes) -> bytes:
    """Domain-separated 64-bit pseudo-random function."""
    digest = hashlib.blake2b(digest_size=8)
    for part in parts:
        digest.update(len(part).to_bytes(4, "little"))
        digest.update(part)
    return digest.digest()


@dataclass(frozen=True)
class Watermark:
    """The keyed part of the scheme: per-step seeds and per-layer g-values."""

    master_key: int
    layers: int
    ngram: int
    g_mode: str = "uniform"

    def step_seed(self, context: Sequence[str], key: int | None = None) -> bytes:
        """Hash the last ``ngram`` tokens and the key into the step seed r_t."""
        key_value = self.master_key if key is None else key
        key_bytes = key_value.to_bytes(16, "little", signed=False)
        payload = "\x1f".join(context).encode("utf-8")
        return prf(b"seed", key_bytes, payload)

    def g(self, step_seed: bytes, layer: int, token: str) -> float:
        """Layer-specific random score for a candidate token, in [0, 1]."""
        digest = prf(b"g", step_seed, layer.to_bytes(2, "little"), token.encode("utf-8"))
        value = int.from_bytes(digest, "little")
        if self.g_mode == "bernoulli":
            return 1.0 if value & 1 else 0.0
        return value / TWO_POW_64


# ---------------------------------------------------------------------------
# The fake model
# ---------------------------------------------------------------------------


class NgramTextModel:
    """An n-gram model estimated from the corpus, mixed with the true token.

    Contexts of length ``1 .. context_order - 1`` are counted; at generation
    time the longest context that was ever seen in the corpus is used.  The
    mixture with the original next word keeps the generated text close to the
    source while still giving the sampler real alternatives.
    """

    def __init__(
        self,
        tokens: Sequence[Token],
        context_mass: float,
        context_order: int = 3,
    ) -> None:
        if not 0.0 <= context_mass < 1.0:
            raise ValueError("context_mass must be in [0, 1).")
        if context_order < 1:
            raise ValueError("context_order must be at least 1.")
        self.tokens = list(tokens)
        self.context_mass = context_mass
        self.context_order = context_order
        self.unigram: Counter[str] = Counter(token.canon for token in tokens)
        self.unigram_total = sum(self.unigram.values())

        # contexts[(w_{t-n}, ..., w_{t-1})] -> Counter of w_t
        self.contexts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        for index, current in enumerate(self.tokens):
            for length in range(1, min(context_order, index + 1)):
                key = tuple(token.canon for token in self.tokens[index - length : index])
                self.contexts[key][current.canon] += 1

    def _distribution_for(self, index: int, length: int) -> dict[str, float] | None:
        key = tuple(token.canon for token in self.tokens[index - length : index])
        counts = self.contexts.get(key)
        if not counts:
            return None
        total = sum(counts.values())
        return {word: count / total for word, count in counts.items()}

    def proposal(self, index: int) -> dict[str, float]:
        """Teacher-forced next-token distribution at ``index``.

        The longest seen context dominates (0.8), with the next-shorter one as
        a backoff (0.2).  The unigram distribution is only a last resort: it
        would otherwise inject random vocabulary words into the candidate set.
        """
        true_word = self.tokens[index].canon
        max_length = min(self.context_order - 1, index)
        layers: list[dict[str, float]] = []
        for length in range(max_length, 0, -1):
            distribution = self._distribution_for(index, length)
            if distribution is not None:
                layers.append(distribution)

        if layers:
            if len(layers) == 1:
                weights = [1.0]
            else:
                weights = [0.8] + [0.2 / (len(layers) - 1)] * (len(layers) - 1)
        else:
            layers = [{word: count / self.unigram_total for word, count in self.unigram.items()}]
            weights = [1.0]

        weight_sum = sum(weights)
        base: dict[str, float] = defaultdict(float)
        for distribution, weight in zip(layers, weights):
            for word, probability in distribution.items():
                base[word] += (weight / weight_sum) * probability

        alpha = self.context_mass
        mixed = {word: alpha * probability for word, probability in base.items()}
        mixed[true_word] = mixed.get(true_word, 0.0) + (1.0 - alpha)
        return mixed


# ---------------------------------------------------------------------------
# Tournament sampling
# ---------------------------------------------------------------------------


class SynonymModel:
    """A toy lexical model: the source word, or one of its curated synonyms.

    Positions without a synonym are deterministic (probability 1 on the source
    word), so the watermark simply cannot act there.  That is the price of
    staying readable; the alternative is an unconstrained n-gram model, which
    produces fluent-looking but semantically random substitutions.
    """

    def __init__(
        self,
        tokens: Sequence[Token],
        synonyms: dict[str, list[str]],
        synonym_mass: float,
    ) -> None:
        if not 0.0 <= synonym_mass <= 1.0:
            raise ValueError("synonym_mass must be in [0, 1].")
        self.tokens = list(tokens)
        self.synonyms = synonyms
        self.synonym_mass = synonym_mass

    def proposal(self, index: int) -> dict[str, float]:
        word = self.tokens[index].canon
        options = [option for option in self.synonyms.get(word, []) if option != word]
        if not options:
            return {word: 1.0}
        distribution = {word: 1.0 - self.synonym_mass}
        share = self.synonym_mass / len(options)
        for option in options:
            distribution[option] = distribution.get(option, 0.0) + share
        return distribution


@dataclass
class Match:
    a: int
    b: int
    ga: float
    gb: float
    winner: int


@dataclass
class Tournament:
    candidates: list[str]
    order: list[int]
    rounds: list[list[Match]]
    winner: int
    g_values: list[list[float]]


def run_tournament(
    candidates: Sequence[str],
    step_seed: bytes,
    watermark: Watermark,
    rng: random.Random,
) -> Tournament:
    """Run one m-layer knockout tournament over ``candidates``."""
    layer_count = watermark.layers
    candidate_count = len(candidates)

    order = list(range(candidate_count))
    rng.shuffle(order)

    g_values: list[list[float]] = [[0.0] * layer_count for _ in range(candidate_count)]
    for index, candidate in enumerate(candidates):
        for layer in range(layer_count):
            g_values[index][layer] = watermark.g(step_seed, layer, candidate)

    field = order
    rounds: list[list[Match]] = []
    for layer in range(layer_count):
        matches: list[Match] = []
        winners: list[int] = []
        for offset in range(0, len(field), 2):
            a, b = field[offset], field[offset + 1]
            ga, gb = g_values[a][layer], g_values[b][layer]
            if ga > gb:
                winner = a
            elif gb > ga:
                winner = b
            else:
                winner = a if rng.random() < 0.5 else b
            matches.append(Match(a, b, ga, gb, winner))
            winners.append(winner)
        rounds.append(matches)
        field = winners

    return Tournament(list(candidates), order, rounds, field[0], g_values)


def generate(
    tokens: Sequence[Token],
    model: NgramTextModel,
    watermark: Watermark,
    *,
    seed: int,
    max_tokens: int,
    trace_cap: int,
    top_k: int,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Generate an unwatermarked and a watermarked sample of the same text."""
    candidate_count = 1 << watermark.layers
    # Separate streams: the candidate draws must not depend on the key, so the
    # unwatermarked sample is identical for every key.
    candidate_rng = random.Random(seed)
    tournament_rng = random.Random(seed ^ 0x5EED5EED)
    plain_tokens: list[str] = []
    marked_tokens: list[str] = []
    trace: list[dict[str, Any]] = []

    used = len(tokens) if max_tokens <= 0 else min(len(tokens), max_tokens)
    stride = max(1, used // max(1, trace_cap))
    for index in range(used):
        distribution = model.proposal(index)
        if top_k > 0 and len(distribution) > top_k:
            ranked = sorted(distribution.items(), key=lambda item: item[1], reverse=True)[:top_k]
            total = sum(probability for _, probability in ranked)
            distribution = {word: probability / total for word, probability in ranked}
        words = list(distribution)
        weights = [distribution[word] for word in words]
        candidates = candidate_rng.choices(words, weights=weights, k=candidate_count)

        context = marked_tokens[max(0, index - watermark.ngram) : index]
        step_seed = watermark.step_seed(context)
        tournament = run_tournament(candidates, step_seed, watermark, tournament_rng)

        # The first candidate draw is a valid iid sample from the model, so it
        # serves as the unwatermarked baseline for this exact step.
        plain_choice = candidates[0]
        marked_choice = candidates[tournament.winner]
        plain_tokens.append(plain_choice)
        marked_tokens.append(marked_choice)

        if index % stride == 0:
            trace.append(
                {
                    "position": index,
                    "original": tokens[index].surface,
                    "original_canon": tokens[index].canon,
                    "plain": plain_choice,
                    "marked": marked_choice,
                    "candidates": list(candidates),
                    "candidate_probs": [distribution[word] for word in candidates],
                    "order": tournament.order,
                    "rounds": [
                        [
                            {
                                "a": match.a,
                                "b": match.b,
                                "ga": match.ga,
                                "gb": match.gb,
                                "winner": match.winner,
                            }
                            for match in round_matches
                        ]
                        for round_matches in tournament.rounds
                    ],
                    "g_values": tournament.g_values,
                    "winner": tournament.winner,
                    "top_model_words": sorted(
                        distribution.items(), key=lambda item: -item[1]
                    )[:6],
                }
            )

    return plain_tokens, marked_tokens, trace


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def g_observations(
    words: Sequence[str],
    watermark: Watermark,
    key: int | None = None,
) -> list[float]:
    """Recompute every g-value of a text with its own token history."""
    values: list[float] = []
    for index, word in enumerate(words):
        context = words[max(0, index - watermark.ngram) : index]
        step_seed = watermark.step_seed(context, key=key)
        for layer in range(watermark.layers):
            values.append(watermark.g(step_seed, layer, word))
    return values


def score_text(
    words: Sequence[str],
    watermark: Watermark,
    key: int | None = None,
) -> dict[str, float]:
    """Mean g-value plus the analytic one-sided z-test against H0 (mean 0.5)."""
    values = g_observations(words, watermark, key=key)
    count = len(values)
    mean = sum(values) / count
    variance = 1.0 / 12.0 if watermark.g_mode == "uniform" else 0.25
    z = (mean - 0.5) / math.sqrt(variance / count)
    p_value = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {
        "tokens": len(words),
        "observations": count,
        "mean_g": mean,
        "z": z,
        "p_value": p_value,
    }


def null_means(
    words: Sequence[str],
    watermark: Watermark,
    trials: int,
    seed: int,
) -> list[float]:
    """Mean g-values of the same text under random watermark keys."""
    rng = random.Random(seed)
    return [
        score_text(words, watermark, key=rng.getrandbits(64))["mean_g"]
        for _ in range(max(0, trials))
    ]


def null_summary(means: Sequence[float], observed: float) -> dict[str, float]:
    """Calibrate the observed mean against the random-key draws."""
    mean = sum(means) / len(means)
    variance = sum((value - mean) ** 2 for value in means) / max(1, len(means) - 1)
    hits = sum(1 for value in means if value >= observed)
    return {
        "trials": len(means),
        "null_mean": mean,
        "null_std": math.sqrt(variance),
        "p_value": (1 + hits) / (1 + len(means)),
    }


def select_traces(trace: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Keep instructive positions, spread across the whole text."""
    if limit <= 0 or not trace:
        return []

    def interest(item: dict[str, Any]) -> tuple[bool, bool, int]:
        return (
            item["marked"] != item["original_canon"],
            item["marked"] != item["plain"],
            len(set(item["candidates"])),
        )

    bucket_count = min(4, limit)
    base, extra = divmod(limit, bucket_count)
    selected: list[dict[str, Any]] = []
    for bucket in range(bucket_count):
        start = len(trace) * bucket // bucket_count
        end = len(trace) * (bucket + 1) // bucket_count
        take = base + (1 if bucket < extra else 0)
        ranked = sorted(trace[start:end], key=interest, reverse=True)
        selected.extend(ranked[:take])
    return sorted(selected, key=lambda item: item["position"])


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def change_rate(a: Sequence[str], b: Sequence[str]) -> float:
    if not a:
        return 0.0
    return 100.0 * sum(left != right for left, right in zip(a, b)) / len(a)


def escape(value: str) -> str:
    return html.escape(value, quote=True)


def text_panel(
    text: str,
    tokens: Sequence[Token],
    chosen: Sequence[str],
    baseline: Sequence[str] | None,
    secondary: Sequence[str] | None = None,
) -> str:
    """Render a word sequence, highlighting substitutions."""
    pieces: list[str] = []
    cursor = 0
    for index, (token, word) in enumerate(zip(tokens, chosen)):
        pieces.append(escape(text[cursor : token.start]))
        surface = escape(apply_case(word, token.surface))
        classes: list[str] = []
        if secondary is not None and word != secondary[index]:
            classes.append("wm")
        elif baseline is not None and word != baseline[index]:
            classes.append("chg")
        if classes:
            pieces.append(f'<span class="{" ".join(classes)}">{surface}</span>')
        else:
            pieces.append(surface)
        cursor = token.end
    line_end = text.find("\n", cursor)
    pieces.append(escape(text[cursor : line_end if line_end != -1 else len(text)]))
    return "".join(pieces)


def bracket_svg(trace: dict[str, Any], layers: int) -> str:
    """Draw the knockout bracket, highlighting the path of the winner."""
    candidates: list[str] = trace["candidates"]
    order: list[int] = trace["order"]
    rounds: list[list[dict[str, float]]] = trace["rounds"]
    winner: int = trace["winner"]
    g_values: list[list[float]] = trace["g_values"]
    count = len(candidates)

    leaf_height = max(28.0, min(46.0, 620.0 / count))
    top = 26.0
    ys: list[list[float]] = [[top + index * leaf_height for index in range(count)]]
    for _ in range(layers):
        previous = ys[-1]
        ys.append([(previous[2 * k] + previous[2 * k + 1]) / 2 for k in range(len(previous) // 2)])

    leaf_right = 166.0
    spacing = 150.0
    node_x = [0.0] + [leaf_right + spacing * layer for layer in range(1, layers + 1)]
    width = node_x[-1] + 230.0
    height = ys[0][-1] + top + 8.0

    parts = [
        f'<svg class="bracket" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" '
        f'aria-label="Tournament bracket for one token">'
    ]

    # Layer captions.
    for layer in range(1, layers + 1):
        parts.append(
            f'<text x="{node_x[layer]:.1f}" y="14" class="cap">g<sub>{layer}</sub></text>'
        )

    # Edges, then the winning path on top.
    def child_x(layer: int) -> float:
        return leaf_right if layer == 1 else node_x[layer - 1]

    for layer in range(1, layers + 1):
        for match_index, match in enumerate(rounds[layer - 1]):
            parent_y = ys[layer][match_index]
            for child in (match["a"], match["b"]):
                child_position = 2 * match_index + (0 if child == match["a"] else 1)
                child_y = ys[layer - 1][child_position]
                parts.append(
                    f'<line x1="{child_x(layer):.1f}" y1="{child_y:.1f}" '
                    f'x2="{node_x[layer]:.1f}" y2="{parent_y:.1f}" class="edge"/>'
                )
    for layer in range(1, layers + 1):
        winning_match = next(
            (index for index, match in enumerate(rounds[layer - 1]) if match["winner"] == winner),
            None,
        )
        if winning_match is None:
            continue
        match = rounds[layer - 1][winning_match]
        parent_y = ys[layer][winning_match]
        for child in (match["a"], match["b"]):
            if child != winner:
                continue
            child_position = 2 * winning_match + (0 if child == match["a"] else 1)
            child_y = ys[layer - 1][child_position]
            parts.append(
                f'<line x1="{child_x(layer):.1f}" y1="{child_y:.1f}" '
                f'x2="{node_x[layer]:.1f}" y2="{parent_y:.1f}" class="edge win"/>'
            )

    # Leaves.
    for position, candidate_index in enumerate(order):
        y = ys[0][position]
        word = candidates[candidate_index]
        is_winner = candidate_index == winner
        rect_class = "leaf winner" if is_winner else "leaf"
        parts.append(
            f'<rect x="0" y="{y - leaf_height / 2 + 3:.1f}" width="{leaf_right - 6:.0f}" '
            f'height="{leaf_height - 6:.1f}" rx="5" class="{rect_class}"/>'
        )
        parts.append(
            f'<text x="7" y="{y + 4:.1f}" class="word">{escape(word)}</text>'
        )
        parts.append(
            f'<text x="{leaf_right - 12:.0f}" y="{y + 4:.1f}" class="gval" '
            f'text-anchor="end">{g_values[candidate_index][0]:.2f}</text>'
        )

    # Internal nodes.
    for layer in range(1, layers + 1):
        for node_index, y in enumerate(ys[layer]):
            parts.append(
                f'<circle cx="{node_x[layer]:.1f}" cy="{y:.1f}" r="4" class="node"/>'
            )

    # Final winner callout.
    final_y = ys[layers][0]
    parts.append(
        f'<rect x="{node_x[layers] + 26:.1f}" y="{final_y - 13:.1f}" width="180" '
        f'height="26" rx="6" class="champion"/>'
    )
    parts.append(
        f'<text x="{node_x[layers] + 36:.1f}" y="{final_y + 5:.1f}" class="champion-label">'
        f"x_t = {escape(candidates[winner])}</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def candidate_table(trace: dict[str, Any], layers: int) -> str:
    """Table of the sampled leaves, their model probabilities and g-values."""
    candidates: list[str] = trace["candidates"]
    order: list[int] = trace["order"]
    probabilities: list[float] = trace["candidate_probs"]
    g_values: list[list[float]] = trace["g_values"]
    winner: int = trace["winner"]

    rows = [
        "<table class='cands'><thead><tr>"
        "<th>leaf</th><th>candidate</th><th>model p</th>"
        + "".join(f"<th>g<sub>{layer}</sub></th>" for layer in range(1, layers + 1))
        + "<th>result</th></tr></thead><tbody>"
    ]
    for position, candidate_index in enumerate(order):
        cells = [
            f"<td class='num'>{position + 1}</td>",
            f"<td class='word'>{escape(candidates[candidate_index])}</td>",
            f"<td class='num'>{probabilities[candidate_index]:.3f}</td>",
        ]
        for layer in range(layers):
            value = g_values[candidate_index][layer]
            shade = 0.10 + 0.55 * value
            cells.append(
                f"<td class='num g' style='background:rgba(34,139,84,{shade:.2f})'>"
                f"{value:.2f}</td>"
            )
        if candidate_index == winner:
            cells.append("<td class='result win'>champion</td>")
        else:
            cells.append("<td class='result'>eliminated</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    rows.append("</tbody></table>")
    return "".join(rows)


def trace_card(trace: dict[str, Any], layers: int) -> str:
    top_words = ", ".join(
        f"{escape(word)} {probability:.2f}" for word, probability in trace["top_model_words"]
    )
    original_surface = trace["original"]
    plain_surface = apply_case(trace["plain"], original_surface)
    marked_surface = apply_case(trace["marked"], original_surface)
    return f"""
    <section class="card">
      <div class="card-head">
        <span class="pos">position {trace['position']}</span>
        <span class="pill">original <b>{escape(original_surface)}</b></span>
        <span class="pill plain">plain <b>{escape(plain_surface)}</b></span>
        <span class="pill marked">marked <b>{escape(marked_surface)}</b></span>
      </div>
      <p class="model-line">model proposes: {top_words}</p>
      <div class="bracket-wrap">{bracket_svg(trace, layers)}</div>
      {candidate_table(trace, layers)}
    </section>
    """


def score_rows(scores: dict[str, dict[str, float]], nulls: dict[str, dict[str, float]],
               empirical: dict[str, float]) -> str:
    rows = []
    for name in ("original", "plain", "marked"):
        score = scores[name]
        null = nulls.get(name, {})
        empirical_text = (
            f"{empirical[name]:.4f}" if name in empirical and empirical[name] is not None else "—"
        )
        rows.append(
            "<tr>"
            f"<td>{name}</td>"
            f"<td class='num'>{score['mean_g']:.4f}</td>"
            f"<td class='num'>{score['z']:.2f}</td>"
            f"<td class='num'>{score['p_value']:.2e}</td>"
            f"<td class='num'>{empirical_text}</td>"
            f"<td class='num'>{null.get('null_std', float('nan')):.4f}</td>"
            "</tr>"
        )
    return "".join(rows)


def build_report(
    *,
    source: Path,
    settings: dict[str, Any],
    text: str,
    tokens: Sequence[Token],
    original_words: Sequence[str],
    plain_words: Sequence[str],
    marked_words: Sequence[str],
    trace: list[dict[str, Any]],
    scores: dict[str, dict[str, float]],
    nulls: dict[str, dict[str, float]],
    empirical: dict[str, float],
    change_stats: dict[str, float],
) -> str:
    plain_panel = text_panel(text, tokens, plain_words, original_words)
    marked_panel = text_panel(text, tokens, marked_words, original_words, plain_words)
    original_panel = text_panel(text, tokens, original_words, None)
    cards = "".join(trace_card(item, settings["layers"]) for item in trace)
    detected = empirical.get("marked", scores["marked"]["p_value"]) < 0.01

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tournament watermarking demo</title>
<style>
  :root {{
    color-scheme: light;
    --ink: #18221c; --muted: #5b6b62; --line: #d8e2db;
    --paper: #fbfdfb; --accent: #1f7a4d; --chg: #ffe9a8; --wm: #c9f0d8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px; background: var(--paper); color: var(--ink);
    font: 15px/1.55 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }}
  h1 {{ font-size: 26px; margin: 0 0 4px; letter-spacing: -0.02em; }}
  h2 {{ font-size: 18px; margin: 34px 0 10px; }}
  .sub {{ color: var(--muted); margin: 0 0 18px; max-width: 82ch; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
  .stat {{ border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; background: #fff; }}
  .stat .k {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }}
  .stat .v {{ font-size: 22px; font-weight: 650; margin-top: 2px; }}
  .panel-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
  .panel-grid.scroll {{ max-height: 74vh; overflow-y: auto; padding-right: 6px; }}
  .panel {{ border: 1px solid var(--line); border-radius: 10px; background: #fff; padding: 12px; }}
  .panel h3 {{ margin: 0 0 8px; font-size: 14px; position: sticky; top: 0; z-index: 2;
               background: #fff; padding: 4px 0 6px; }}
  .text {{ white-space: pre-wrap; font: 13.5px/1.65 ui-monospace, SFMono-Regular, Consolas, monospace; }}
  .chg {{ background: var(--chg); border-radius: 3px; }}
  .wm {{ background: var(--wm); font-weight: 650; border-radius: 3px; }}
  .legend {{ display: flex; gap: 16px; color: var(--muted); font-size: 13px; margin: 8px 0 0; }}
  .swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; vertical-align: -2px; margin-right: 5px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid var(--line); padding: 6px 8px; text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .card {{ border: 1px solid var(--line); border-radius: 12px; background: #fff; padding: 14px 16px; margin-bottom: 14px; }}
  .card-head {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 4px; }}
  .pos {{ font-weight: 700; margin-right: 4px; }}
  .pill {{ border: 1px solid var(--line); border-radius: 999px; padding: 2px 10px; font-size: 13px; }}
  .pill.plain {{ background: #fff8dd; }}
  .pill.marked {{ background: #e5f8ec; }}
  .model-line {{ color: var(--muted); margin: 4px 0 8px; font-size: 13px; }}
  .bracket-wrap {{ overflow-x: auto; margin-bottom: 8px; }}
  .bracket {{ width: min(100%, 900px); height: auto; display: block; }}
  .bracket .edge {{ stroke: #b9c8bf; stroke-width: 1.5; fill: none; }}
  .bracket .edge.win {{ stroke: var(--accent); stroke-width: 3; }}
  .bracket .leaf {{ fill: #fff; stroke: #c9d6cd; stroke-width: 1; }}
  .bracket .leaf.winner {{ fill: #c9f0d8; stroke: var(--accent); stroke-width: 2; }}
  .bracket .word {{ font: 600 12.5px ui-monospace, Consolas, monospace; fill: #18221c; }}
  .bracket .gval {{ font: 11px ui-monospace, Consolas, monospace; fill: #6b7c72; }}
  .bracket .node {{ fill: #fff; stroke: #91a79a; stroke-width: 1.2; }}
  .bracket .cap {{ font: 11px ui-monospace, Consolas, monospace; fill: #6b7c72; text-anchor: middle; }}
  .bracket .champion {{ fill: #1f7a4d; }}
  .bracket .champion-label {{ font: 600 13px ui-monospace, Consolas, monospace; fill: #fff; }}
  .cands td.g {{ font-variant-numeric: tabular-nums; }}
  .cands td.result {{ color: var(--muted); }}
  .cands td.result.win {{ color: var(--accent); font-weight: 700; }}
  .badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12.5px; font-weight: 700; }}
  .badge.yes {{ background: #c9f0d8; color: #125c38; }}
  .badge.no {{ background: #f3e6e6; color: #8a2f2f; }}
  .note {{ color: var(--muted); font-size: 13px; max-width: 90ch; }}
  code {{ font: 12.5px ui-monospace, Consolas, monospace; background: #eef4ef; padding: 1px 5px; border-radius: 4px; }}
  @media (max-width: 980px) {{
    .grid, .panel-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
  <h1>Tournament watermarking, on Dorian Gray</h1>
  <p class="sub">
    The fake model is a <b>{escape(settings['model_label'])}</b> over
    <code>{escape(str(source))}</code>.  Both samples face the same proposals;
    the only difference is the sampler.  Each generation step draws
    <code>2<sup>{settings['layers']}</sup> = {1 << settings['layers']}</code>
    candidates, runs a {settings['layers']}-layer knockout, and keeps the winner.
  </p>

  <div class="grid">
    <div class="stat"><div class="k">words</div><div class="v">{len(tokens)}</div></div>
    <div class="stat"><div class="k">plain changed</div><div class="v">{change_stats['plain_vs_original']:.1f}%</div></div>
    <div class="stat"><div class="k">marked changed</div><div class="v">{change_stats['marked_vs_original']:.1f}%</div></div>
    <div class="stat"><div class="k">marked vs plain</div><div class="v">{change_stats['marked_vs_plain']:.1f}%</div></div>
  </div>
  <p class="note">
    The plain and marked columns are both samples from the same model, so the
    plain-vs-original and marked-vs-original rates include ordinary sampling noise.
    The marked-vs-plain rate is the watermark's marginal effect.
  </p>

  <h2>Detection</h2>
  <table>
    <thead><tr><th>text</th><th>mean g</th><th>z</th><th>analytic p</th>
    <th>empirical p</th><th>null sd</th></tr></thead>
    <tbody>{score_rows(scores, nulls, empirical)}</tbody>
  </table>
  <p class="note">
    Watermark verdict at &alpha; = 0.01:
    <span class="badge {'yes' if detected else 'no'}">{'watermark detected' if detected else 'no watermark'}</span>.
    The analytic p assumes independent observations; the empirical column re-scores the same
    text under random keys, which is the fair comparison.  The null sd shows how much the
    mean g-value moves by chance.
  </p>

  <h2>The text</h2>
  <div class="legend">
    <span><i class="swatch" style="background:var(--chg)"></i>differs from the original</span>
    <span><i class="swatch" style="background:var(--wm)"></i>marked differs from plain (the watermark's own change)</span>
  </div>
  <div class="panel-grid scroll">
    <div class="panel"><h3>original (teacher-forced model input)</h3>
      <div class="text">{original_panel}</div></div>
    <div class="panel"><h3>plain sample (no tournament)</h3>
      <div class="text">{plain_panel}</div></div>
    <div class="panel"><h3>marked sample (tournament)</h3>
      <div class="text">{marked_panel}</div></div>
  </div>

  <h2>Inside the tournament</h2>
  <p class="note">
    A spread of positions where the watermark changed the word or the two samplers
    disagreed.  Each leaf is one sampled candidate (duplicates are separate leaves); the
    number on the right is its round-1 g-value.  The green path is the winner's route
    through the layers.  The table lists the same leaves with their model probabilities
    and every layer's g-value.
  </p>
  {cards}

  <h2>Reproduce</h2>
  <pre class="note"><code>python tournament_watermark.py \\
  --source {escape(str(source))} --layers {settings['layers']} \\
  --model {settings['model']} --synonym-mass {settings['synonym_mass']} \\
  --ngram {settings['ngram']} --seed {settings['seed']} --key {settings['key']} \\
  --max-tokens {settings['max_tokens']} --null-trials {settings['null_trials']}</code></pre>
  <p class="note">
    This is a teaching implementation, not a production watermark: the model is a toy, the
    key is public, and the p-values are illustrative.  SynthID-Text uses a real LLM,
    <i>m</i> &asymp; 30 layers, and a vectorised tournament implementation.
  </p>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tournament (SynthID-style) watermarking on a plain-text file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="Text file to use as the fake model's corpus.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Directory for the generated text and report.")
    parser.add_argument("--layers", type=int, default=3,
                        help="Tournament layers m; each step samples 2**m candidates.")
    parser.add_argument("--ngram", type=int, default=4,
                        help="Context window H hashed into the per-step seed.")
    parser.add_argument("--model", choices=("synonyms", "ngram"), default="synonyms",
                        help="Proposal model: curated synonyms (readable) or n-gram (noisier).")
    parser.add_argument("--synonym-mass", type=float, default=0.85,
                        help="Probability mass on synonyms (rest keeps the source word).")
    parser.add_argument("--synonyms", choices=("curated", "embeddings", "hybrid"),
                        default="curated",
                        help="Synonym source: the built-in table, embedding neighbours, or both.")
    parser.add_argument("--embedding-model", default="bert-base-uncased",
                        help="Hugging Face model id or local directory with model.safetensors + vocab.txt.")
    parser.add_argument("--embedding-file", type=Path, default=None,
                        help="Optional .npz with 'words' and 'vectors' arrays (any embedding model).")
    parser.add_argument("--embedding-threshold", type=float, default=0.30,
                        help="Minimum cosine similarity for an embedding neighbour.")
    parser.add_argument("--embedding-top-k", type=int, default=2,
                        help="Number of embedding neighbours kept per word.")
    parser.add_argument("--synonyms-file", type=Path, default=None,
                        help="Optional JSON {word: [synonyms]} table to use instead of the built-in one.")
    parser.add_argument("--context-mass", type=float, default=0.45,
                        help="n-gram model only: mass on the n-gram proposal.")
    parser.add_argument("--context-order", type=int, default=3,
                        help="n-gram model only: longest context (3 = trigram, backoff to bigram).")
    parser.add_argument("--top-k", type=int, default=12,
                        help="n-gram model only: keep only the k most likely words (0 = all).")
    parser.add_argument("--seed", type=int, default=2026,
                        help="Seed for candidate draws and tie-breaking.")
    parser.add_argument("--key", type=int, default=0x53594E54484944,
                        help="Master watermark key (public demo default).")
    parser.add_argument("--max-tokens", type=int, default=0,
                        help="Limit the number of word tokens (0 = the whole file).")
    parser.add_argument("--trace-positions", type=int, default=8,
                        help="How many positions to draw in the HTML inspector.")
    parser.add_argument("--null-trials", type=int, default=200,
                        help="Random keys used for the empirical null (0 disables).")
    parser.add_argument("--g-values", choices=("uniform", "bernoulli"), default="uniform",
                        help="g-value distribution; the paper uses bernoulli(0.5).")
    parser.add_argument("--quiet", action="store_true", help="Only print the output paths.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not 1 <= args.layers <= 5:
        print("error: --layers must be between 1 and 5 (2**m candidates)", file=sys.stderr)
        return 2
    if args.ngram < 1:
        print("error: --ngram must be at least 1", file=sys.stderr)
        return 2
    if args.context_order < 1:
        print("error: --context-order must be at least 1", file=sys.stderr)
        return 2
    if not 0.0 <= args.context_mass < 1.0:
        print("error: --context-mass must be in [0, 1)", file=sys.stderr)
        return 2
    if not 0.0 <= args.synonym_mass <= 1.0:
        print("error: --synonym-mass must be in [0, 1]", file=sys.stderr)
        return 2
    if not 0 <= args.key < TWO_POW_64:
        print("error: --key must fit in 64 bits", file=sys.stderr)
        return 2

    source: Path = args.source
    if not source.is_file():
        print(f"error: source file not found: {source}", file=sys.stderr)
        return 2

    text = source.read_text(encoding="utf-8")
    tokens = tokenize(text)
    if not tokens:
        print(f"error: no word tokens found in {source}", file=sys.stderr)
        return 2

    used = len(tokens) if args.max_tokens <= 0 else min(len(tokens), args.max_tokens)
    synonyms = SYNONYMS
    synonym_source = "built-in curated table"
    if args.synonyms in ("embeddings", "hybrid"):
        try:
            from embedding_synonyms import build_synonyms

            embedded = build_synonyms(
                [token.canon for token in tokens[:used]],
                model_id=args.embedding_model,
                embedding_file=args.embedding_file,
                threshold=args.embedding_threshold,
                top_k=args.embedding_top_k,
            )
        except Exception as error:  # missing model, missing numpy, bad file, ...
            print(f"warning: embedding synonyms unavailable: {error}", file=sys.stderr)
            embedded = {}

        if args.synonyms == "hybrid":
            synonyms = dict(SYNONYMS)
            for word, options in embedded.items():
                synonyms.setdefault(word, options)
            synonym_source = f"hybrid (curated + {args.embedding_model})"
        else:
            synonyms = embedded
            synonym_source = f"{args.embedding_model} embeddings"

        if not synonyms:
            print("warning: no embedding synonyms found; using the curated table", file=sys.stderr)
            synonyms = SYNONYMS
            synonym_source = "built-in curated table"

    if args.synonyms_file is not None:
        synonyms = json.loads(args.synonyms_file.read_text(encoding="utf-8"))
        synonym_source = str(args.synonyms_file)
    if args.model == "synonyms":
        model = SynonymModel(tokens, synonyms, args.synonym_mass)
        model_label = (
            f"synonym model, synonym mass {args.synonym_mass:.2f} "
            f"({len(synonyms)} entries from {synonym_source})"
        )
    else:
        model = NgramTextModel(tokens, args.context_mass, args.context_order)
        model_label = (
            f"{args.context_order}-gram backoff mixture, "
            f"context mass {args.context_mass:.2f}, top-k {args.top_k or 'all'}"
        )
    watermark = Watermark(args.key, args.layers, args.ngram, args.g_values)

    plain_words, marked_words, trace = generate(
        tokens,
        model,
        watermark,
        seed=args.seed,
        max_tokens=used,
        trace_cap=max(400, args.trace_positions * 20),
        top_k=args.top_k,
    )
    trace = select_traces(trace, max(0, args.trace_positions))

    original_words = [token.canon for token in tokens[:used]]
    last_end = tokens[used - 1].end
    line_end = text.find("\n", last_end)
    original_text = text[:last_end] + text[last_end : line_end if line_end != -1 else len(text)] + "\n"
    plain_text = render_text(text, tokens[:used], plain_words)
    marked_text = render_text(text, tokens[:used], marked_words)

    scores = {
        "original": score_text(original_words, watermark),
        "plain": score_text(plain_words, watermark),
        "marked": score_text(marked_words, watermark),
    }
    nulls: dict[str, dict[str, float]] = {}
    empirical: dict[str, float] = {}
    if args.null_trials > 0:
        for name, words in (
            ("original", original_words),
            ("plain", plain_words),
            ("marked", marked_words),
        ):
            summary = null_summary(
                null_means(words, watermark, args.null_trials, args.seed + 1),
                scores[name]["mean_g"],
            )
            nulls[name] = summary
            empirical[name] = summary["p_value"]

    change_stats = {
        "plain_vs_original": change_rate(original_words, plain_words),
        "marked_vs_original": change_rate(original_words, marked_words),
        "marked_vs_plain": change_rate(plain_words, marked_words),
    }
    settings = {
        "source": str(source),
        "model": args.model,
        "model_label": model_label,
        "synonyms": args.synonyms,
        "synonym_source": synonym_source,
        "synonym_mass": args.synonym_mass,
        "layers": args.layers,
        "ngram": args.ngram,
        "context_mass": args.context_mass,
        "context_order": args.context_order,
        "top_k": args.top_k,
        "seed": args.seed,
        "key": args.key,
        "max_tokens": args.max_tokens,
        "null_trials": args.null_trials,
        "g_values": args.g_values,
        "candidates": 1 << args.layers,
    }

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "original.txt").write_text(original_text, encoding="utf-8")
    (out_dir / "plain.txt").write_text(plain_text, encoding="utf-8")
    (out_dir / "marked.txt").write_text(marked_text, encoding="utf-8")
    (out_dir / "trace.json").write_text(
        json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "settings": settings,
                "change_rates_percent": change_stats,
                "scores": scores,
                "null": nulls,
                "empirical_p": empirical,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / "report.html").write_text(
        build_report(
            source=source,
            settings=settings,
            text=text,
            tokens=tokens[:used],
            original_words=original_words,
            plain_words=plain_words,
            marked_words=marked_words,
            trace=trace,
            scores=scores,
            nulls=nulls,
            empirical=empirical,
            change_stats=change_stats,
        ),
        encoding="utf-8",
    )

    if not args.quiet:
        print(f"source            : {source} ({used} word tokens)")
        print(f"model             : {model_label}")
        print(
            f"watermark         : {args.layers} layers, {1 << args.layers} candidates/step, "
            f"H={args.ngram}, g={args.g_values}"
        )
        print(
            "words changed     : "
            f"plain {change_stats['plain_vs_original']:.1f}% | "
            f"marked {change_stats['marked_vs_original']:.1f}% | "
            f"marked vs plain {change_stats['marked_vs_plain']:.1f}%"
        )
        print(
            "mean g (z, p)     : "
            f"original {scores['original']['mean_g']:.4f} "
            f"({scores['original']['z']:.2f}, {scores['original']['p_value']:.1e}) | "
            f"plain {scores['plain']['mean_g']:.4f} "
            f"({scores['plain']['z']:.2f}, {scores['plain']['p_value']:.1e}) | "
            f"marked {scores['marked']['mean_g']:.4f} "
            f"({scores['marked']['z']:.2f}, {scores['marked']['p_value']:.1e})"
        )
        if args.null_trials > 0:
            print(
                f"empirical p       : original {empirical['original']:.4f} | "
                f"plain {empirical['plain']:.4f} | marked {empirical['marked']:.4f} "
                f"({args.null_trials} random keys)"
            )
        print()
        print("first changed positions (original -> plain / marked):")
        shown = 0
        for index in range(used):
            if plain_words[index] == original_words[index] and marked_words[index] == original_words[index]:
                continue
            print(
                f"  {index:4d}  {tokens[index].surface:<16} -> "
                f"{apply_case(plain_words[index], tokens[index].surface):<16} / "
                f"{apply_case(marked_words[index], tokens[index].surface)}"
            )
            shown += 1
            if shown >= 15:
                break
        print(f"\nwrote {out_dir / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
