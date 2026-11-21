# Tournament watermarking on Dorian Gray

A deliberately small implementation of the core idea in SynthID-Text
([Dathathri et al., *Nature* 2024](https://www.nature.com/articles/s41586-024-08025-4)):
draw `2^m` candidate tokens from a model, run an `m`-layer knockout tournament
in which the higher `g`-value advances, and detect the result by testing the
mean `g`-value of the text.

The fake model is a small **synonym model**: at each position it proposes the
original word or one of its synonyms, so every substituted word keeps its
meaning and the marked sample reads like Dorian Gray with a few words swapped.
The synonyms can be a hand-curated table (the readable default) or generated
from a pretrained **word-embedding model** (`--synonyms embeddings`).

## Run

```powershell
python tournament_watermark.py
```

Writes to `tournament_demo/`:

| file | what it is |
| --- | --- |
| `original.txt` | the chapter (the teacher-forced model input) |
| `plain.txt` | one unwatermarked sample from the same model |
| `marked.txt` | the watermarked sample |
| `report.html` | side-by-side text with highlights, detection table and tournament brackets |
| `trace.json` | per-position candidate lists, `g`-values and bracket results |
| `summary.json` | settings, change rates, scores and null calibration |

Open `report.html` in a browser. It has four sections: the summary cards, the
detection table, the highlighted text (all three panels share one scrollbar),
and an inspector showing the bracket for a spread of positions where the
watermark changed the word.

## The fake model

The chapter is tokenised into word tokens (whitespace and punctuation are kept
as separators, so the output keeps the original layout). At each position the
model proposes the source word and its synonyms:

```
p(original) = 1 - synonym_mass
p(synonym)  = synonym_mass / N          for each of the N synonyms
```

Words that are not in the synonym table are deterministic (probability 1 on the
original), so they are never substituted. That keeps the text readable and
means the watermark can only act where the model has a real choice.

The model is **teacher-forced**: at every position it sees the original
chapter, so the plain and watermarked runs face exactly the same proposal
distribution. That isolates the effect of the sampler.

### Where the synonyms come from

`--synonyms` selects the source:

- **`curated`** (default): the 170-entry table in the script. Every entry was
  checked by hand; polysemous words such as "rich", "kind" and "usual" are
  deliberately excluded because a synonym would change the sense ("a rich odor"
  is not "a wealthy odor"). This is the readable demo.
- **`embeddings`**: build the table automatically from a pretrained
  word-embedding model. The script reads a local Hugging Face `safetensors`
  word-embedding matrix (default `bert-base-uncased`, resolved from the HF cache
  or `--embedding-model`), keeps the nearest neighbours by cosine similarity,
  restricts them to the chapter's vocabulary and filters function words,
  morphological variants, comparatives and antonyms. Only numpy is used;
  torch/transformers are not required.
- **`hybrid`**: the curated entries plus embedding neighbours for words the
  curated table does not cover.

The embedding mode is more general but looser. A *static* BERT vector conflates
synonyms with related words, so it may propose `summer → June`,
`Persian → Greek`, `rich → wealth` or `lying → laying`. The curated mode avoids
those; the trade-off is coverage versus precision, not a bug.

Any other embedding model can be plugged in by exporting an `.npz` with a
`words` string array and a `vectors` float array:

```python
np.savez("my_vectors.npz", words=words, vectors=vectors)
```

then `--embedding-file my_vectors.npz`. That is the hook for
`text-embedding-3`, a Llama embedding head or a sentence encoder. (A contextual
model would give better synonyms than the static BERT table used here, but
torch/transformers and network access are not available in this environment.)

## The tournament

At each word position:

1. Draw `M = 2^m` candidate words i.i.d. from `p` (duplicates allowed, as in
   the paper).
2. Shuffle the candidates and arrange them in a binary bracket.
3. In round `l`, each pair is compared with the layer's random function
   `g_l(context, word)`; the higher score advances, ties are a coin flip.
4. The last word standing is the output. The next position uses the generated
   text as the context for `g`.

`g_l` is a keyed hash:

```
r_t = H(master_key, last H tokens)        # per-step seed
g_l = H(r_t, l, word) in [0, 1)           # layer-l score for a candidate
```

`H` is BLAKE2b. `H = 4` by default, matching the paper's context window.
Positions near the start of the text simply use the context available so far.

With `--layers 3` there are 8 candidates per step, and the report draws the
whole bracket. The paper reports `m ≈ 30` layers in production and provides a
vectorised implementation; the naive `2^m` draw is only practical for small
`m`, which is what this demo uses.

## Detection

The detector recomputes every `g`-value from the text alone (no model needed)
and takes the mean over positions and layers:

```
score = mean_{t,l} g_l(context(x_t), x_t)
```

Under the null (random key or unwatermarked text) the mean is 0.5. The script
reports a one-sided z-test, plus an **empirical null**: it re-scores the same
text under 200 random keys and reports the fraction that score at least as
high. The empirical null is the fair comparison because the analytic test
treats the observations as independent, while tokens are correlated through
the context window.

Default run on the whole chapter (3551 word tokens):

```
plain changed vs original : 8.7%
marked changed vs original: 8.4%
marked vs plain           : 4.9%
mean g: original 0.501 | plain 0.500 | marked 0.506
z     : original 0.36  | plain -0.12 | marked 2.03
emp. p: original 0.398 | plain 0.587 | marked 0.005   (200 random keys)
```

The marked text's mean `g` is about two standard errors above the null, while
the original and the plain sample sit at chance. The analytic test is modest
because only about 5% of the words are substituted; the empirical null is the
fair comparison, and no random key scored as high (the empirical `p` is at the
floor `1 / (trials + 1) = 0.005`).

A few substitutions from the inspector:

| position | original | plain | marked |
| --- | --- | --- | --- |
| 264 | strange | curious | unusual |
| 832 | understand | fathom | comprehend |
| 1288 | life | existence | being |
| 1568 | picture | portrait | painting |
| 1792 | know | comprehend | understand |
| 2208 | beauty | loveliness | splendour |

## Knobs

| flag | default | meaning |
| --- | --- | --- |
| `--model` | synonyms | proposal model: curated synonyms or `ngram` |
| `--synonyms` | curated | synonym source: `curated`, `embeddings` or `hybrid` |
| `--synonym-mass` | 0.85 | mass on the synonyms (rest keeps the source word) |
| `--embedding-model` | bert-base-uncased | HF id or local dir with `model.safetensors` + `vocab.txt` |
| `--embedding-file` | — | `.npz` with `words` and `vectors` (any embedding model) |
| `--embedding-threshold` | 0.30 | minimum cosine similarity for an embedding neighbour |
| `--embedding-top-k` | 2 | embedding neighbours kept per word |
| `--synonyms-file` | — | JSON `{word: [synonyms]}` table to use directly |
| `--layers` | 3 | tournament layers `m`; `2^m` candidates/step |
| `--ngram` | 4 | context window `H` hashed into the per-step seed |
| `--max-tokens` | 0 | 0 = whole file; e.g. 500 for a short demo |
| `--trace-positions` | 8 | number of brackets drawn in the report |
| `--null-trials` | 200 | random keys for the empirical null; 0 disables |
| `--g-values` | uniform | `bernoulli` uses the paper's 0/1 `g`-values |
| `--seed` | 2026 | candidate draws and tie-breaking |
| `--key` | public demo value | master watermark key |
| `--context-mass` | 0.45 | `--model ngram` only: mass on the n-gram proposal |
| `--context-order` | 3 | `--model ngram` only: longest context |
| `--top-k` | 12 | `--model ngram` only: keep the k most likely words |

Useful experiments:

```powershell
# a short, fast version
python tournament_watermark.py --max-tokens 500 --null-trials 50

# automatic synonyms from the local BERT word embeddings
python tournament_watermark.py --synonyms embeddings

# curated entries plus embedding extras
python tournament_watermark.py --synonyms hybrid

# fewer substitutions (more faithful text, weaker watermark)
python tournament_watermark.py --synonym-mass 0.6

# deeper tournament (16 candidates/step)
python tournament_watermark.py --layers 4

# the paper's Bernoulli(0.5) g-values
python tournament_watermark.py --g-values bernoulli

# the noisier n-gram proposal, for comparison
python tournament_watermark.py --model ngram --max-tokens 500
```

## Caveats

This is a teaching implementation, not a production watermark.

- The curated table is a small chapter-sized list. Words not in the table are
  never substituted, so the watermark has less room to act than with a full
  vocabulary. `--synonyms embeddings` broadens coverage but is looser.
- The embedding mode uses *static* word vectors. It measures semantic
  relatedness, not strict synonymy, so some substitutions are related words
  rather than interchangeable ones. A contextual model (BERT's MLM head,
  text-embedding-3, a Llama embedding) would do better; the `.npz` hook is
  there for exactly that.
- The key is public and the p-values are illustrative. A real deployment needs
  a secret key and a calibrated detector.
- Repeated context masking (which SynthID-Text uses for single-sequence
  non-distortion) is not implemented; this is closer to the distortionary
  variant.
- Word-level tokenisation differs from subword tokenisation, so the numbers
  are not directly comparable to the paper's token-level results.
