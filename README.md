# spaCy Programming Guide — Quickstart

This package contains a comprehensive guide to spaCy plus runnable examples.

## Layout

```
spacy_guide/
├── SPACY_GUIDE.md              ← main guide (read this)
├── download_models.py          ← installs spaCy + downloads models
├── requirements.txt            ← spaCy version constraint
├── run_all.py                  ← runs every example in sequence
├── examples/                   ← 19 self-contained feature demos
│   ├── 01_basics.py
│   ├── 02_tokenization.py
│   ├── 03_pos_morphology.py
│   ├── 04_lemmatization.py
│   ├── 05_ner.py
│   ├── 06_dependency_parsing.py
│   ├── 07_sentence_segmentation.py
│   ├── 08_word_vectors_similarity.py
│   ├── 09_matcher.py
│   ├── 10_phrase_matcher.py
│   ├── 11_entity_ruler.py
│   ├── 12_custom_components.py
│   ├── 13_custom_attributes.py
│   ├── 14_visualization.py
│   ├── 15_serialization.py
│   ├── 16_pipe_processing.py
│   ├── 17_training_example.py
│   ├── 18_turkish_nlp.py
│   └── 19_sklearn_integration.py
└── data/
    ├── sample_en.txt
    ├── sample_news.txt
    ├── sample_tr.txt
    └── patterns.jsonl
```

## 5-minute setup (Python 3.13.7)

```bash
cd spacy_guide

# 1. Install spaCy and the small English model
python download_models.py

# 2. (Optional) Install the medium model for word vectors
python download_models.py --models en_core_web_md

# 3. (Optional) All standard models at once
python download_models.py --all

# 4. (Optional) Turkish setup
python download_models.py --turkish
```

## Run the examples

```bash
# Run one
python examples/01_basics.py

# Run all of them in order (takes a few minutes, downloads models as needed)
python run_all.py
```

## Notes for your environment

- Your existing `requirements-freeze3.txt` already includes NumPy, pandas,
  scikit-learn, matplotlib, and NLTK — everything the examples need besides
  spaCy itself.
- spaCy is not in your freeze file; `download_models.py` will install it.
- Example 18 (`18_turkish_nlp.py`) shows a hybrid Stanza+spaCy pattern that
  matches how you're already using Stanza. It can run with just spaCy;
  Stanza parts are skipped gracefully if Stanza isn't installed.
- Example 17 (`17_training_example.py`) trains a tiny NER model from
  scratch and takes ~30–60 seconds.

## Read the guide

Open `SPACY_GUIDE.md` in any Markdown viewer or in PyCharm. It has 22
sections covering installation, core concepts, each pipeline component,
rule-based matching, custom components, training, visualization, and
integration with pandas / scikit-learn / NLTK.
# spacy-programming-guide
