"""Embedding-based synonym finder for the tournament watermarking demo.

Two sources are supported:

1. A local Hugging Face ``safetensors`` word-embedding matrix plus ``vocab.txt``
   (for example a cached ``bert-base-uncased``).  Only numpy is used; neither
   torch nor transformers is required.
2. A generic ``.npz`` file with a ``words`` string array and a ``vectors`` float
   array.  This is the hook for any other model (text-embedding-3, Llama, a
   sentence encoder, ...): export the word vectors once and pass
   ``--embedding-file``.

The vectors are *static*: a word has one vector regardless of context.  That
captures semantic relatedness, not strict synonymy, so some neighbours are
related words rather than interchangeable ones.  Candidates are restricted to
the source text's vocabulary and filtered (function words, morphological
variants, comparatives, antonyms) to keep the substitutions readable.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

FUNCTION_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "his",
    "her", "its", "our", "their", "some", "any", "no", "every", "each", "either",
    "neither", "both", "all", "few", "many", "much", "more", "most", "less",
    "least", "several", "such", "another", "other", "what", "which", "whose",
    "i", "me", "mine", "myself", "you", "yours", "yourself", "yourselves", "he",
    "him", "himself", "she", "hers", "herself", "it", "itself", "we", "us",
    "ours", "ourselves", "they", "them", "theirs", "themselves", "who", "whom",
    "one", "ones", "someone", "anyone", "everyone", "nobody", "anybody",
    "somebody", "everybody", "none", "nothing", "anything", "something",
    "everything", "whatever", "whoever", "whichever", "whenever", "wherever",
    "of", "in", "on", "at", "by", "for", "with", "about", "against", "between",
    "among", "amongst", "through", "throughout", "during", "before", "after",
    "above", "below", "under", "underneath", "over", "up", "down", "out", "off",
    "to", "from", "into", "onto", "upon", "within", "without", "beside",
    "besides", "beyond", "behind", "across", "along", "around", "near", "past",
    "since", "until", "till", "toward", "towards", "via", "per", "except",
    "despite", "amid", "amidst", "opposite", "outside", "inside", "abroad",
    "anywhere", "everywhere", "somewhere", "nowhere", "together", "apart",
    "away", "back", "forward", "backward", "home", "upstairs", "downstairs",
    "and", "or", "but", "nor", "yet", "so", "because", "although", "though",
    "while", "whilst", "whereas", "if", "unless", "as", "than", "whether",
    "plus", "minus", "however", "moreover", "furthermore", "nevertheless",
    "otherwise", "instead", "rather", "therefore", "thus", "hence", "indeed",
    "perhaps", "maybe", "also", "already", "again", "once", "twice", "ever",
    "never", "always", "often", "sometimes", "usually", "generally", "soon",
    "later", "now", "then", "here", "there", "when", "where", "why", "how",
    "only", "very", "too", "just", "even", "still", "almost", "enough", "quite",
    "well", "far", "first", "second", "third", "last", "next", "today",
    "tomorrow", "yesterday", "ago", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "doing", "done", "can", "could", "will", "would", "shall", "should", "may",
    "might", "must", "ought", "need", "dare", "used", "isn", "aren", "wasn",
    "weren", "hasn", "haven", "hadn", "doesn", "didn", "won", "wouldn",
    "couldn", "shouldn", "mustn", "needn", "shan", "let", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "hundred", "thousand", "million", "yes", "oh", "ah", "eh", "dear", "sir",
    "madam", "mr", "mrs", "miss", "don", "t", "s", "d", "ll", "re", "ve", "m",
}

ANTONYM_PAIRS = {
    frozenset(pair)
    for pair in [
        ("heavy", "light"), ("young", "old"), ("young", "elderly"), ("good", "bad"),
        ("rich", "poor"), ("big", "small"), ("long", "short"), ("high", "low"),
        ("hot", "cold"), ("dark", "light"), ("dark", "bright"), ("happy", "sad"),
        ("love", "hate"), ("fast", "slow"), ("early", "late"), ("near", "far"),
        ("full", "empty"), ("strong", "weak"), ("hard", "easy"), ("true", "false"),
        ("right", "wrong"), ("beautiful", "ugly"), ("clean", "dirty"),
        ("safe", "dangerous"), ("friend", "enemy"), ("peace", "war"), ("old", "new"),
        ("summer", "winter"), ("summer", "autumn"), ("summer", "spring"),
        ("winter", "spring"), ("winter", "autumn"), ("front", "rear"),
        ("front", "back"), ("begin", "end"), ("begin", "finish"),
    ]
}

IRREGULAR_PAST = {
    "said", "told", "knew", "thought", "made", "came", "took", "gave", "found",
    "left", "felt", "kept", "brought", "put", "wrote", "read", "heard", "ran",
    "saw", "went", "did", "had", "was", "were", "spoke", "stood", "lay", "led",
}
WORD_SPLIT = re.compile(r"[^a-z0-9]+")


def find_model_dir(model_id: str) -> Path | None:
    """Resolve a local model directory or a Hugging Face cache snapshot."""
    direct = Path(model_id)
    if (direct / "model.safetensors").is_file() and (direct / "vocab.txt").is_file():
        return direct

    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snapshots = hub / ("models--" + model_id.replace("/", "--")) / "snapshots"
    if snapshots.is_dir():
        candidates = sorted(
            snapshots.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True
        )
        for snapshot in candidates:
            if (snapshot / "model.safetensors").is_file() and (snapshot / "vocab.txt").is_file():
                return snapshot
    return None


def _read_vocab(path: Path) -> dict[str, int]:
    return {line: index for index, line in enumerate(path.read_text(encoding="utf-8").splitlines())}


def _load_safetensors_matrix(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        header_len = int.from_bytes(stream.read(8), "little")
        header = json.loads(stream.read(header_len))
        key = next((name for name in header if name.endswith("word_embeddings.weight")), None)
        if key is None:
            raise ValueError(f"No word_embeddings.weight tensor in {path}")
        info = header[key]
        start, end = info["data_offsets"]
        dtype = np.float32 if info["dtype"] == "F32" else np.float16
        stream.seek(8 + header_len + start)
        data = np.fromfile(stream, dtype=dtype, count=(end - start) // np.dtype(dtype).itemsize)
    return data.reshape(info["shape"])


def load_embedding_table(
    model_id: str = "bert-base-uncased",
    embedding_file: Path | None = None,
) -> tuple[list[str], np.ndarray, bool]:
    """Return ``(words, matrix, is_npz)`` for a local model or an .npz file."""
    if embedding_file is not None:
        data = np.load(embedding_file)
        words = [str(word) for word in data["words"]]
        matrix = np.asarray(data["vectors"], dtype=np.float32)
        if len(words) != len(matrix):
            raise ValueError("--embedding-file needs matching 'words' and 'vectors' arrays")
        return words, matrix, True

    model_dir = find_model_dir(model_id)
    if model_dir is None:
        raise FileNotFoundError(
            f"Could not find {model_id} (model.safetensors + vocab.txt) in the Hugging Face cache. "
            "Pass --embedding-model /path/to/model or --embedding-file vectors.npz."
        )
    vocab = _read_vocab(model_dir / "vocab.txt")
    matrix = _load_safetensors_matrix(model_dir / "model.safetensors")
    words = [""] * len(matrix)
    for token, index in vocab.items():
        if 0 <= index < len(words):
            words[index] = token
    return words, matrix, False


def _wordpiece_ids(word: str, vocab: dict[str, int]) -> list[int]:
    word = word.lower()
    if word in vocab:
        return [vocab[word]]
    pieces, start = [], 0
    while start < len(word):
        end, found = len(word), None
        while start < end:
            piece = word[start:end]
            if start > 0:
                piece = "##" + piece
            if piece in vocab:
                found = piece
                break
            end -= 1
        if found is None:
            return []
        pieces.append(vocab[found])
        start = end
    return pieces


def _text_vectors(
    unique: Sequence[str],
    words: Sequence[str],
    matrix: np.ndarray,
    is_npz: bool,
) -> dict[str, np.ndarray]:
    if is_npz:
        index = {word: position for position, word in enumerate(words)}
        return {word: matrix[index[word]] for word in unique if word in index}

    vocab = {word: position for position, word in enumerate(words) if word}
    vectors: dict[str, np.ndarray] = {}
    for word in unique:
        pieces: list[int] = []
        for part in WORD_SPLIT.split(word.lower()):
            if part:
                pieces.extend(_wordpiece_ids(part, vocab))
        if pieces:
            vectors[word] = matrix[pieces].mean(axis=0)
    return vectors


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)]
    return word


def _suffix_class(word: str) -> str:
    if word.endswith("ing"):
        return "ing"
    if word.endswith("ed") or word in IRREGULAR_PAST:
        return "past"
    if word.endswith("ly"):
        return "ly"
    if word.endswith("s") and not word.endswith("ss"):
        return "s"
    return "base"


def _acceptable(origin: str, candidate: str, function_words: set[str]) -> bool:
    if candidate == origin or candidate in function_words:
        return False
    if frozenset((origin, candidate)) in ANTONYM_PAIRS:
        return False
    if _stem(candidate) == _stem(origin):
        return False
    if candidate[:5] == origin[:5]:
        return False
    if candidate.endswith(("er", "est")) and candidate.startswith(origin[:-1]):
        return False
    if _suffix_class(origin) != _suffix_class(candidate):
        return False
    return True


def _reduce(matrix: np.ndarray) -> np.ndarray:
    """Centre and remove the first principal component (All-but-the-Top)."""
    centred = matrix - matrix.mean(axis=0, keepdims=True)
    sample = centred[:: max(1, len(centred) // 1000)]
    if len(sample) > 1:
        _, _, components = np.linalg.svd(sample, full_matrices=False)
        centred = centred - (centred @ components[:1].T) @ components[:1]
    return centred


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def build_synonyms(
    tokens: Sequence[str],
    *,
    model_id: str = "bert-base-uncased",
    embedding_file: Path | None = None,
    threshold: float = 0.30,
    top_k: int = 2,
    full_vocab: bool = False,
) -> dict[str, list[str]]:
    """Find nearest embedding neighbours for each content word in ``tokens``."""
    frequency = Counter(tokens)
    function_words = FUNCTION_WORDS | {word for word, _ in frequency.most_common(40)}
    unique = sorted(set(tokens))

    words, matrix, is_npz = load_embedding_table(model_id, embedding_file)
    matrix = _normalise(_reduce(np.asarray(matrix, dtype=np.float32)))
    vectors = _text_vectors(unique, words, matrix, is_npz)
    vectors = {word: _normalise(vector.reshape(1, -1))[0] for word, vector in vectors.items()}
    available = [word for word in unique if word in vectors]
    if len(available) < 2:
        return {}

    if full_vocab:
        candidates = [
            word
            for word in words
            if word and word in vectors and word.isalpha() and len(word) >= 3
        ]
    else:
        candidates = [word for word in available if word.isalpha() and len(word) >= 3]
    candidates = [word for word in candidates if word not in function_words]
    if len(candidates) < 2:
        return {}

    X = np.stack([vectors[word] for word in available])
    C = np.stack([vectors[word] for word in candidates])
    similarities = X @ C.T

    table: dict[str, list[str]] = {}
    for row, origin in enumerate(available):
        if origin in function_words:
            continue
        neighbours: list[str] = []
        for candidate_index in np.argsort(-similarities[row]):
            score = float(similarities[row][candidate_index])
            if score < threshold:
                break
            candidate = candidates[candidate_index]
            if not _acceptable(origin, candidate, function_words):
                continue
            neighbours.append(candidate)
            if len(neighbours) >= top_k:
                break
        if neighbours:
            table[origin] = neighbours
    return table
