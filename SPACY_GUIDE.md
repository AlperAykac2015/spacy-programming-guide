# Comprehensive spaCy Programming Guide

> Target environment: **Python 3.13.7** (pyenv on macOS is fine), plus the NLP stack commonly paired with spaCy (NumPy, pandas, scikit-learn, matplotlib).
>
> spaCy is **not** present in your current `requirements-freeze3.txt`. The download script in this package will install it along with the models.

---

## Table of Contents

1. [What is spaCy and when to use it](#1-what-is-spacy-and-when-to-use-it)
2. [Installation](#2-installation)
3. [Models, pipelines, and the language class](#3-models-pipelines-and-the-language-class)
4. [Core data structures: `Doc`, `Token`, `Span`, `Lexeme`, `Vocab`](#4-core-data-structures-doc-token-span-lexeme-vocab)
5. [Tokenization](#5-tokenization)
6. [POS tagging and morphology](#6-pos-tagging-and-morphology)
7. [Lemmatization](#7-lemmatization)
8. [Named Entity Recognition (NER)](#8-named-entity-recognition-ner)
9. [Dependency parsing](#9-dependency-parsing)
10. [Sentence segmentation](#10-sentence-segmentation)
11. [Word vectors and similarity](#11-word-vectors-and-similarity)
12. [Rule-based matching: `Matcher`, `PhraseMatcher`, `EntityRuler`](#12-rule-based-matching)
13. [Custom pipeline components](#13-custom-pipeline-components)
14. [Custom attributes (extensions)](#14-custom-attributes-extensions)
15. [Visualization with displaCy](#15-visualization-with-displacy)
16. [Serialization and model persistence](#16-serialization-and-model-persistence)
17. [Efficient batch processing with `nlp.pipe`](#17-efficient-batch-processing-with-nlppipe)
18. [Training and fine-tuning](#18-training-and-fine-tuning)
19. [Multi-language support (including Turkish)](#19-multi-language-support-including-turkish)
20. [Integration with scikit-learn, pandas, and other libraries](#20-integration-with-scikit-learn-pandas-and-other-libraries)
21. [Common pitfalls and performance tips](#21-common-pitfalls-and-performance-tips)
22. [Example files in this package](#22-example-files-in-this-package)

---

## 1. What is spaCy and when to use it

spaCy is an industrial-strength NLP library focused on **production use**. Compared with NLTK (which is more of a teaching/experimentation toolkit) and Stanza (Stanford's deep-learning pipeline, which you're already using for Turkish), spaCy emphasizes:

- **Speed** — Cython under the hood, vectorized batch processing.
- **Opinionated pipelines** — a single `Doc` object flows through a fixed set of components (tokenizer → tagger → parser → NER → …).
- **Production features** — serialization, rule-based matching, training CLI, extensibility through custom components and extensions.
- **Statistical + rule-based hybrid** — you can combine trained models with deterministic patterns cleanly.

Typical use cases: entity extraction from documents, text classification, information extraction pipelines, pre-processing for downstream ML models, chatbots, search indexing.

**When _not_ to use spaCy alone**: very low-resource languages with no trained model (spaCy's blank models only tokenize), highly morphologically complex languages where Stanza may outperform spaCy (Turkish is a borderline case — see §19), or tasks requiring the latest transformer architectures where `spacy-transformers` is still useful but you may prefer Hugging Face directly.

---

## 2. Installation

### Base install

```bash
pip install spacy
```

For Python 3.13, make sure you have a recent spaCy (3.7+). If you hit a build error, try:

```bash
pip install -U pip setuptools wheel
pip install spacy
```

### Optional extras

```bash
# Transformer-based pipelines (en_core_web_trf, etc.)
pip install 'spacy[transformers]'

# Apple Silicon acceleration (M1/M2/M3)
pip install 'spacy[apple]'

# Language-specific tokenization dependencies (Japanese, Korean, Thai, Chinese)
pip install 'spacy[ja]'   # SudachiPy for Japanese
pip install 'spacy[ko]'   # Mecab-ko for Korean
```

### Download pretrained models

spaCy separates the library from its models. You install models after the library:

```bash
python -m spacy download en_core_web_sm     # ~12 MB, fast, no vectors
python -m spacy download en_core_web_md     # ~40 MB, has 300-d vectors
python -m spacy download en_core_web_lg     # ~560 MB, full vectors
python -m spacy download en_core_web_trf    # transformer-based, highest accuracy
```

Turkish and many other languages:

```bash
python -m spacy download xx_ent_wiki_sm     # multilingual NER
# Note: as of 2024–2026 there is no official tr_core_news_* model.
# Use the Turkish blank model (tokenizer only) or continue with Stanza
# for Turkish POS/lemma/parsing — see §19.
```

The `download_models.py` script in this package handles all of this programmatically.

---

## 3. Models, pipelines, and the Language class

A **spaCy model** is a Python package (like `en_core_web_sm`) containing trained weights and a pipeline config. Loading a model gives you a **`Language`** object, conventionally named `nlp`:

```python
import spacy
nlp = spacy.load("en_core_web_sm")
```

`nlp` is a callable that runs the full pipeline on a string and returns a `Doc`:

```python
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")
```

The pipeline is a list of components:

```python
print(nlp.pipe_names)
# ['tok2vec', 'tagger', 'parser', 'attribute_ruler', 'lemmatizer', 'ner']
```

You can disable components you don't need (big speedup):

```python
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

# Or temporarily:
with nlp.select_pipes(disable=["parser", "ner"]):
    doc = nlp(text)
```

### Blank pipelines

If you only need tokenization (e.g., for feeding another tool), use a blank pipeline:

```python
from spacy.lang.en import English
nlp = English()                 # tokenizer only
# Or language-agnostic:
nlp = spacy.blank("en")
```

---

## 4. Core data structures: `Doc`, `Token`, `Span`, `Lexeme`, `Vocab`

- **`Doc`** — a sequence of tokens representing a processed text. Iterable, sliceable, picklable.
- **`Token`** — a single token with dozens of attributes (`text`, `lemma_`, `pos_`, `tag_`, `dep_`, `ent_type_`, `is_alpha`, `is_stop`, …).
- **`Span`** — a slice of a `Doc`. Used for entities, noun chunks, custom spans.
- **`Lexeme`** — a context-independent entry in the vocabulary (shape, frequency, vector). Accessed via `nlp.vocab[word]`.
- **`Vocab`** — the shared vocabulary and string store across all `Doc`s created by the same `nlp`.

**Attribute naming convention**: `attr` (without underscore) returns an integer hash, `attr_` (with underscore) returns the human-readable string.

```python
token.pos      # 92  (integer)
token.pos_     # "VERB"  (string)
```

This matters for performance in hot loops — integer comparison beats string comparison.

---

## 5. Tokenization

spaCy's tokenizer is **rule-based and non-destructive**: `"".join(tok.text_with_ws for tok in doc) == doc.text` always.

The tokenizer applies:
1. **Prefix/suffix/infix rules** (punctuation stripping).
2. **Exceptions** (`"don't"` → `do`, `n't`; `"U.K."` stays intact).
3. **URL and email matching**.

```python
doc = nlp("Don't go to https://example.com, it's $5.99!")
for tok in doc:
    print(tok.text, tok.is_alpha, tok.is_stop, tok.like_url, tok.like_num)
```

### Customizing the tokenizer

Add a special case (e.g., for abbreviations — relevant to your Turkish work):

```python
from spacy.symbols import ORTH
nlp.tokenizer.add_special_case("Dr.", [{ORTH: "Dr."}])
nlp.tokenizer.add_special_case("T.C.", [{ORTH: "T.C."}])
```

Modify prefix/infix/suffix regexes — see `examples/02_tokenization.py`.

### Sentencizer vs parser-based sentences

Sentence boundaries come from the parser by default. For faster sentence splitting without syntactic parsing, add the `sentencizer` component (see §10).

---

## 6. POS tagging and morphology

Two POS attributes:
- **`token.pos_`** — coarse-grained Universal POS tag (NOUN, VERB, ADJ, …).
- **`token.tag_`** — fine-grained tag set specific to each language/treebank (NN, NNS, VBD, VBZ, …).

Morphological features live on `token.morph`:

```python
doc = nlp("She was reading books.")
for tok in doc:
    print(f"{tok.text:10} {tok.pos_:6} {tok.tag_:6} {tok.morph}")
# She        PRON   PRP    Case=Nom|Gender=Fem|Number=Sing|Person=3|PronType=Prs
# was        AUX    VBD    Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin
# reading    VERB   VBG    Aspect=Prog|Tense=Pres|VerbForm=Part
# books      NOUN   NNS    Number=Plur
# .          PUNCT  .
```

Get explanations with `spacy.explain("VBG")` → "verb, gerund or present participle".

---

## 7. Lemmatization

`token.lemma_` returns the base form. English uses a lookup + rule-based lemmatizer; many other languages use `trainable_lemmatizer` or `lookup` depending on the model.

```python
for tok in nlp("The striped bats were hanging on their feet."):
    print(tok.text, tok.lemma_)
# striped -> striped (or stripe, depending on POS)
# bats    -> bat
# were    -> be
# hanging -> hang
# feet    -> foot
```

**Note on agglutinative languages**: For Turkish, spaCy's built-in lemmatization is weak (often just lookup or identity). For your Turkish project you should continue to rely on Stanza or Zemberek — see §19.

---

## 8. Named Entity Recognition (NER)

Entities are accessed as `Span` objects:

```python
doc = nlp("Apple is looking at buying U.K. startup for $1 billion in 2025.")
for ent in doc.ents:
    print(ent.text, ent.label_, ent.start_char, ent.end_char)
# Apple     ORG       0   5
# U.K.      GPE       27  31
# $1 billion MONEY    44  54
# 2025      DATE      58  62
```

BILUO tags per token (`token.ent_iob_`, `token.ent_type_`) let you inspect the tagging scheme. `spacy.explain("ORG")` → "Companies, agencies, institutions, etc."

### Adding entities without retraining

Use the `EntityRuler` for deterministic rules (§12). For trained custom entities, see §18.

---

## 9. Dependency parsing

spaCy produces typed dependency trees. Key attributes per token:

- `token.head` — the parent token.
- `token.dep_` — dependency label (`nsubj`, `dobj`, `ROOT`, `prep`, …).
- `token.children`, `token.lefts`, `token.rights` — child iterators.
- `token.subtree`, `token.ancestors` — traversal helpers.
- `doc.noun_chunks` — base noun phrases (shortcut using parse).

```python
doc = nlp("Autonomous cars shift insurance liability toward manufacturers.")
for tok in doc:
    print(f"{tok.text:12} {tok.dep_:10} -> {tok.head.text}")
```

A classic extraction pattern — subject–verb–object triples:

```python
for tok in doc:
    if tok.dep_ == "ROOT":
        subj = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass")]
        obj  = [c for c in tok.children if c.dep_ in ("dobj", "attr", "pobj")]
        print(subj, tok, obj)
```

---

## 10. Sentence segmentation

Three strategies, fastest to slowest:

1. **`sentencizer`** — punctuation-based, no model required:
   ```python
   nlp = spacy.blank("en")
   nlp.add_pipe("sentencizer")
   ```
2. **Parser-based** (default in `en_core_web_sm`) — accurate but expensive.
3. **Custom rules** — add `@Language.component` that sets `token.is_sent_start`.

Iterate sentences via `doc.sents`:

```python
for sent in doc.sents:
    print(sent.text)
```

For abbreviation-heavy text (legal, medical, Turkish news), combining a custom pre-processor with the sentencizer often beats relying on the parser alone — exactly the pattern in your existing `turkish_stanza_abbreviations.py`.

---

## 11. Word vectors and similarity

Only `md`, `lg`, and `trf` models carry useful vectors. `sm` models have no static vectors (similarity will fall back to tensor similarity, which is noisy).

```python
nlp = spacy.load("en_core_web_md")

doc1 = nlp("I like fast cars")
doc2 = nlp("Sports vehicles are exciting")
print(doc1.similarity(doc2))

# Token-level
tok = nlp("banana")[0]
print(tok.vector.shape)    # (300,)
print(tok.has_vector, tok.vector_norm, tok.is_oov)
```

For modern semantic similarity you'll usually reach for sentence-transformers or OpenAI embeddings rather than spaCy's static vectors — but they remain a great lightweight option for filtering and clustering.

---

## 12. Rule-based matching

Three matchers:

### 12.1 `Matcher` — token-attribute patterns

Each pattern is a list of dicts, one per token. Attributes: `TEXT`, `LOWER`, `LEMMA`, `POS`, `TAG`, `DEP`, `SHAPE`, `IS_ALPHA`, `IS_DIGIT`, `LIKE_NUM`, `REGEX`, `IN`, `NOT_IN`, `OP` (quantifier).

```python
from spacy.matcher import Matcher
matcher = Matcher(nlp.vocab)
# Match "hello world" (any case) optionally followed by !
pattern = [{"LOWER": "hello"}, {"LOWER": "world"}, {"IS_PUNCT": True, "OP": "?"}]
matcher.add("HELLO_WORLD", [pattern])

doc = nlp("Hello world! Hello WORLD and goodbye.")
for match_id, start, end in matcher(doc):
    print(nlp.vocab.strings[match_id], doc[start:end].text)
```

Quantifiers (`OP`): `!` (0 occurrences), `?` (0 or 1), `+` (1 or more), `*` (0 or more).

### 12.2 `PhraseMatcher` — fast large-list matching

For matching thousands of literal phrases efficiently:

```python
from spacy.matcher import PhraseMatcher
phrase_matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
patterns = [nlp.make_doc(t) for t in ["New York", "San Francisco", "Los Angeles"]]
phrase_matcher.add("CITIES", patterns)
```

### 12.3 `EntityRuler` — rules that feed the `doc.ents` pipeline

```python
ruler = nlp.add_pipe("entity_ruler", before="ner")
ruler.add_patterns([
    {"label": "ORG", "pattern": "Anthropic"},
    {"label": "PRODUCT", "pattern": [{"LOWER": "claude"}, {"IS_DIGIT": True, "OP": "?"}]},
])
```

Patterns can be saved/loaded as JSONL:

```python
ruler.to_disk("./patterns.jsonl")
```

---

## 13. Custom pipeline components

Any function `Callable[[Doc], Doc]` can be a component. Register it with `@Language.component`:

```python
from spacy.language import Language

@Language.component("length_logger")
def length_logger(doc):
    print(f"[pipeline] doc length = {len(doc)}")
    return doc

nlp.add_pipe("length_logger", last=True)
```

For components that need state (config, resources), use `@Language.factory`:

```python
@Language.factory("acronym_expander", default_config={"mapping": {}})
def create_acronym_expander(nlp, name, mapping):
    return AcronymExpander(mapping)

class AcronymExpander:
    def __init__(self, mapping):
        self.mapping = mapping
    def __call__(self, doc):
        # ... modify doc or set extensions
        return doc
```

Components can be placed with `before=`, `after=`, `first=True`, `last=True`.

---

## 14. Custom attributes (extensions)

Attach data to `Doc`, `Token`, or `Span` without subclassing:

```python
from spacy.tokens import Doc, Token, Span

Doc.set_extension("word_count", getter=lambda d: len(d), force=True)
Token.set_extension("is_fruit", default=False, force=True)
Span.set_extension("upper_text", getter=lambda s: s.text.upper(), force=True)

doc = nlp("I ate an apple and a pear.")
for tok in doc:
    if tok.lemma_ in {"apple", "pear"}:
        tok._.is_fruit = True
print(doc._.word_count)
```

Access pattern: `obj._.name` (underscore + dot + name).

---

## 15. Visualization with displaCy

Two visualizers: `dep` (dependency tree) and `ent` (entities).

```python
from spacy import displacy

doc = nlp("Apple acquired a startup in Berlin for $2 billion.")

# In a Jupyter notebook:
displacy.render(doc, style="ent", jupyter=True)
displacy.render(doc, style="dep", jupyter=True)

# Save as SVG/HTML:
svg = displacy.render(doc, style="dep")
with open("tree.svg", "w", encoding="utf-8") as f:
    f.write(svg)

# Start a web server:
displacy.serve(doc, style="ent", port=5000)
```

---

## 16. Serialization and model persistence

### Pipelines
```python
nlp.to_disk("./my_pipeline")
nlp2 = spacy.load("./my_pipeline")
```

### Docs
```python
from spacy.tokens import DocBin

doc_bin = DocBin(attrs=["ENT_IOB", "ENT_TYPE", "LEMMA", "POS"])
for text in texts:
    doc_bin.add(nlp(text))
doc_bin.to_disk("./docs.spacy")

# Load back:
doc_bin = DocBin().from_disk("./docs.spacy")
docs = list(doc_bin.get_docs(nlp.vocab))
```

`DocBin` is the canonical format for training data and corpus storage.

### Single doc via bytes
```python
data = doc.to_bytes()
doc_copy = Doc(nlp.vocab).from_bytes(data)
```

---

## 17. Efficient batch processing with `nlp.pipe`

Never call `nlp(text)` in a loop over thousands of documents. Use `pipe`:

```python
for doc in nlp.pipe(texts, batch_size=50, n_process=1):
    ...

# Attach metadata:
for doc, context in nlp.pipe(pairs, as_tuples=True):
    print(context["id"], doc.text[:40])

# Multi-process (Unix/macOS fork; set n_process conservatively):
for doc in nlp.pipe(texts, n_process=4, batch_size=100):
    ...
```

Tune `batch_size` empirically. Disable unused components (§3) for a further 2–5× speedup.

---

## 18. Training and fine-tuning

spaCy v3 uses a **config-driven CLI** — you don't typically write training loops by hand. Workflow:

1. Create a config:
   ```bash
   python -m spacy init config ./config.cfg --lang en --pipeline ner
   ```
2. Prepare data as `DocBin` files (train + dev).
3. Train:
   ```bash
   python -m spacy train ./config.cfg --paths.train ./train.spacy --paths.dev ./dev.spacy --output ./output
   ```
4. Evaluate / package:
   ```bash
   python -m spacy evaluate ./output/model-best ./test.spacy
   python -m spacy package ./output/model-best ./dist
   ```

For NER, text classification, span categorization, and more, follow the same pattern with different pipeline components. See `examples/17_training_example.py` for a runnable minimal example that generates synthetic training data and trains a tiny NER model.

---

## 19. Multi-language support (including Turkish)

spaCy supports 70+ languages at the tokenizer level. Blank pipelines exist for essentially every language in the ISO list:

```python
nlp_tr = spacy.blank("tr")
doc = nlp_tr("Merhaba dünya! Bugün İstanbul'dayım.")
for tok in doc:
    print(tok.text, tok.is_alpha, tok.is_stop)
```

**But** blank pipelines only tokenize. For full POS/lemma/parse/NER you need a trained model, and there is **no official `tr_core_news_*` model** as of 2026.

**Practical advice for your Turkish project:**

| Task | Recommended tool |
|------|------------------|
| Sentence segmentation | Stanza (you're already using it) or spaCy sentencizer + your abbreviation module |
| Tokenization | Stanza, or spaCy blank Turkish tokenizer with custom special cases |
| Lemmatization | Stanza or Zemberek — spaCy blank has no lemmatizer |
| POS tagging | Stanza |
| NER | Stanza; or spaCy's `xx_ent_wiki_sm` (multilingual, limited labels: PER/LOC/ORG/MISC) |
| Rule-based matching | **spaCy `Matcher`/`EntityRuler` works perfectly in any language** — this is a great reason to pair spaCy with Stanza |

Common hybrid pattern (`examples/18_turkish_nlp.py` implements this):

1. Use **Stanza** for tokenization, lemmatization, POS, dependency parse.
2. Convert Stanza output into a spaCy `Doc` (manually set `words`, `lemmas`, `pos`, `heads`, `deps`).
3. Use spaCy's `Matcher` / `EntityRuler` / extensions / displaCy on that `Doc`.

---

## 20. Integration with scikit-learn, pandas, and other libraries

### pandas

```python
import pandas as pd
df = pd.DataFrame({"text": ["Apple is great.", "Google bought DeepMind."]})
df["doc"]    = list(nlp.pipe(df["text"]))
df["ents"]   = df["doc"].apply(lambda d: [(e.text, e.label_) for e in d.ents])
df["tokens"] = df["doc"].apply(lambda d: [t.text for t in d if not t.is_punct])
```

### scikit-learn

Use spaCy as a tokenizer/lemmatizer for `CountVectorizer` / `TfidfVectorizer`:

```python
from sklearn.feature_extraction.text import TfidfVectorizer

def spacy_tokenize(text):
    return [t.lemma_.lower() for t in nlp(text)
            if not t.is_stop and not t.is_punct and t.is_alpha]

vec = TfidfVectorizer(tokenizer=spacy_tokenize, lowercase=False, token_pattern=None)
X = vec.fit_transform(df["text"])
```

Or build feature matrices from spaCy's word vectors for downstream sklearn classifiers (`examples/19_sklearn_integration.py`).

### NLTK

You can use both together — spaCy for the main pipeline, NLTK for specialized sub-tasks (e.g., VADER sentiment):

```python
from nltk.sentiment.vader import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()
for sent in doc.sents:
    print(sent.text, sia.polarity_scores(sent.text))
```

### TensorFlow / PyTorch

Use `spacy-transformers` to plug in HuggingFace models, or extract vectors and feed into your own models.

---

## 21. Common pitfalls and performance tips

1. **Don't instantiate `nlp` inside a loop.** Load once, reuse.
2. **Use `nlp.pipe`** for batches (§17).
3. **Disable components you don't need** — this can halve runtime.
4. **Prefer integer attributes (`tok.pos`) over strings (`tok.pos_`)** inside hot loops.
5. **Use `PhraseMatcher` instead of `Matcher`** for large literal phrase lists.
6. **Beware `sm` model similarity** — no real vectors; use `md`/`lg` or an external embedding model.
7. **spaCy's `Doc` is not thread-safe** for writes; for multi-processing use `n_process=` on `nlp.pipe` rather than sharing `Doc`s across threads.
8. **Memory**: large corpora + `DocBin` can blow memory. Stream with generators and `pipe`.
9. **Custom tokenizers must preserve text round-trip**. If `"".join(t.text_with_ws) != doc.text`, downstream components will misbehave.
10. **Version mismatch between library and model**: `spacy.load("en_core_web_sm")` requires a compatible spaCy version. Always install models with `python -m spacy download` on the active interpreter — not via `pip` from stale URLs.

---

## 22. Example files in this package

| File | Covers |
|------|--------|
| `download_models.py` | Installs spaCy + downloads English & multilingual models |
| `examples/01_basics.py` | Loading a model, `Doc`/`Token` attributes, pipeline introspection |
| `examples/02_tokenization.py` | Tokenizer internals, special cases, custom infix/suffix |
| `examples/03_pos_morphology.py` | POS tags, fine-grained tags, morphological features |
| `examples/04_lemmatization.py` | Lemmatizer behavior across POS |
| `examples/05_ner.py` | Named entities, BILUO scheme, per-token entity attributes |
| `examples/06_dependency_parsing.py` | Dep trees, subtree/children traversal, SVO extraction |
| `examples/07_sentence_segmentation.py` | Parser vs sentencizer vs custom boundary rules |
| `examples/08_word_vectors_similarity.py` | Token/span/doc similarity, vector math |
| `examples/09_matcher.py` | Token-attribute patterns with quantifiers and callbacks |
| `examples/10_phrase_matcher.py` | Fast literal-list matching |
| `examples/11_entity_ruler.py` | Deterministic entities that play nicely with the NER |
| `examples/12_custom_components.py` | `@Language.component` and `@Language.factory` |
| `examples/13_custom_attributes.py` | `Doc`/`Token`/`Span` extensions |
| `examples/14_visualization.py` | displaCy dep and ent renderings → HTML/SVG |
| `examples/15_serialization.py` | `nlp.to_disk`, `DocBin`, byte-level round-trip |
| `examples/16_pipe_processing.py` | Batch processing, `as_tuples`, disabling components |
| `examples/17_training_example.py` | Minimal programmatic NER training with synthetic data |
| `examples/18_turkish_nlp.py` | Turkish tokenizer + Stanza-interop pattern |
| `examples/19_sklearn_integration.py` | TF-IDF with spaCy tokenizer, classifier training |

Data files live under `data/`:
- `sample_en.txt` — mixed English prose
- `sample_news.txt` — news-style article
- `sample_tr.txt` — Turkish text for multilingual / tokenization tests
- `patterns.jsonl` — `EntityRuler` patterns

---

## Quick reference cheat sheet

```python
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("Text here.")

# Tokens
for t in doc:
    t.text, t.lemma_, t.pos_, t.tag_, t.dep_, t.morph, t.is_stop, t.is_alpha

# Entities
for e in doc.ents:
    e.text, e.label_, e.start, e.end

# Sentences
for s in doc.sents:
    s.text

# Noun chunks
for nc in doc.noun_chunks:
    nc.text, nc.root.text, nc.root.dep_

# Similarity (md/lg/trf)
doc1.similarity(doc2)

# Matcher
from spacy.matcher import Matcher
m = Matcher(nlp.vocab)
m.add("NAME", [[{"LOWER": "hello"}]])
for mid, s, e in m(doc): ...

# Batch
for d in nlp.pipe(texts, batch_size=50, disable=["parser"]):
    ...

# Save / load
nlp.to_disk("out/")
spacy.load("out/")

# displaCy
from spacy import displacy
displacy.render(doc, style="ent")   # or "dep"
```

Happy parsing!
