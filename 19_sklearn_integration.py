"""
19_sklearn_integration.py — Using spaCy as a tokenizer/lemmatizer and
feature extractor for scikit-learn models.

Three patterns:
  1. spaCy lemma tokenizer → TF-IDF → LogisticRegression
  2. spaCy word-vector centroid → LogisticRegression
  3. Combined features via FeatureUnion-like approach

Run:
    python examples/19_sklearn_integration.py
"""
from __future__ import annotations

import numpy as np
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin


# --- Toy dataset: tech vs food short texts ---------------------------------
TECH_TEXTS = [
    "The new GPU accelerates deep learning training significantly",
    "Python is a versatile programming language for data science",
    "Transformers have revolutionized natural language processing",
    "The database query was optimized using indexes and caching",
    "Kubernetes orchestrates containerized workloads at scale",
    "Neural networks learn representations from raw inputs",
    "The API returned a JSON response with status code 200",
    "Compilers translate high-level code into machine instructions",
    "Git branches let developers work on features in parallel",
    "The CPU core completed the benchmark in record time",
]

FOOD_TEXTS = [
    "The pasta was perfectly al dente with a rich tomato sauce",
    "She baked a delicious chocolate cake for her birthday",
    "Fresh basil and mozzarella make a simple but tasty pizza",
    "The soup had a creamy texture and was seasoned with herbs",
    "He grilled the salmon and served it with lemon and dill",
    "A crisp green salad pairs well with roasted chicken",
    "The pastry chef prepared an exquisite lemon tart",
    "Slow-roasted lamb falls off the bone after three hours",
    "The soufflé rose beautifully in the oven",
    "Dark chocolate and raspberries create a decadent dessert",
]

TEXTS = TECH_TEXTS + FOOD_TEXTS
LABELS = ["tech"] * len(TECH_TEXTS) + ["food"] * len(FOOD_TEXTS)


# -----------------------------------------------------------------------------
# 1. spaCy as a tokenizer function for sklearn vectorizers
# -----------------------------------------------------------------------------
def make_spacy_tokenizer():
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

    def tokenize(text: str) -> list[str]:
        doc = nlp(text)
        return [t.lemma_.lower() for t in doc
                if not t.is_stop and not t.is_punct and t.is_alpha]
    return tokenize


def demo_tfidf():
    print("=== 1. spaCy tokenizer → TF-IDF → LogReg ===")
    tokenize = make_spacy_tokenizer()

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,          # tokenizer already lowercases
            token_pattern=None,       # silence scikit-learn warning
            ngram_range=(1, 2),
            min_df=1,
        )),
        ("clf", LogisticRegression(max_iter=500)),
    ])

    scores = cross_val_score(pipe, TEXTS, LABELS, cv=4, scoring="accuracy")
    print(f"  4-fold CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

    pipe.fit(TEXTS, LABELS)
    for text in ("A transformer model achieved state-of-the-art results",
                 "I prefer homemade pizza with fresh basil",
                 "Roast the vegetables at 200 C for 30 minutes"):
        pred = pipe.predict([text])[0]
        print(f"  pred={pred:<4}  text={text!r}")


# -----------------------------------------------------------------------------
# 2. spaCy vector centroid as a feature vector
# -----------------------------------------------------------------------------
class SpacyVectorTransformer(BaseEstimator, TransformerMixin):
    """Turn each text into a single averaged word vector.

    Requires a spaCy model with vectors (en_core_web_md or lg).
    """

    def __init__(self, model: str = "en_core_web_md"):
        self.model = model
        self._nlp = None

    def _load(self):
        if self._nlp is None:
            try:
                self._nlp = spacy.load(self.model,
                                       disable=["parser", "ner",
                                                "tagger", "attribute_ruler",
                                                "lemmatizer"])
            except OSError:
                return None
        return self._nlp

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        nlp = self._load()
        if nlp is None:
            # Fallback: zero vectors of small dimensionality
            return np.zeros((len(X), 96), dtype=np.float32)
        vectors = np.vstack([nlp(t).vector for t in X])
        return vectors


def demo_vector_centroid():
    print("\n=== 2. spaCy word-vector centroid → LogReg ===")
    pipe = Pipeline([
        ("vec", SpacyVectorTransformer("en_core_web_md")),
        ("clf", LogisticRegression(max_iter=500)),
    ])

    # If md isn't installed we still want the demo to run (will print zero-vec warning)
    try:
        scores = cross_val_score(pipe, TEXTS, LABELS, cv=4, scoring="accuracy")
        print(f"  4-fold CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
    except Exception as exc:
        print(f"  Skipped: {exc}")
        return

    pipe.fit(TEXTS, LABELS)
    for text in ("GPU acceleration for machine learning workloads",
                 "A hearty bowl of ramen with pork belly"):
        print(f"  pred={pipe.predict([text])[0]:<5} text={text!r}")


# -----------------------------------------------------------------------------
# 3. Combine bag-of-lemmas + POS-filtered tokens
# -----------------------------------------------------------------------------
def demo_pos_filtered_tokens():
    print("\n=== 3. Noun-only and verb-only BoW + LogReg ===")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

    def nouns_only(text: str) -> list[str]:
        return [t.lemma_.lower() for t in nlp(text)
                if t.pos_ == "NOUN" and t.is_alpha]

    def verbs_only(text: str) -> list[str]:
        return [t.lemma_.lower() for t in nlp(text)
                if t.pos_ == "VERB" and t.is_alpha]

    for label, tok in [("nouns", nouns_only), ("verbs", verbs_only)]:
        pipe = Pipeline([
            ("bow", CountVectorizer(tokenizer=tok, lowercase=False,
                                    token_pattern=None, min_df=1)),
            ("clf", LogisticRegression(max_iter=500)),
        ])
        scores = cross_val_score(pipe, TEXTS, LABELS, cv=4, scoring="accuracy")
        print(f"  {label:<5} -> 4-fold CV accuracy: "
              f"{scores.mean():.3f} ± {scores.std():.3f}")


def main():
    demo_tfidf()
    demo_vector_centroid()
    demo_pos_filtered_tokens()


if __name__ == "__main__":
    main()
