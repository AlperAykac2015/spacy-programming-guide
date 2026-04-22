"""
08_word_vectors_similarity.py — Token, span, and doc similarity using
spaCy's static word vectors. Also simple vector arithmetic.

Requires `en_core_web_md` (or `lg`). `sm` has no real vectors and will
warn you about low-quality similarity. Run:
    python download_models.py --models en_core_web_md

Run:
    python examples/08_word_vectors_similarity.py
"""
from __future__ import annotations

import sys
import numpy as np
import spacy


def load_vector_model():
    for name in ("en_core_web_lg", "en_core_web_md", "en_core_web_sm"):
        try:
            nlp = spacy.load(name)
            if not nlp.vocab.vectors.size:
                # sm has no vectors; keep looking if possible
                if name == "en_core_web_sm":
                    print(f"[warn] Loaded {name}, but it has no vectors. "
                          "Install en_core_web_md for real similarity results.")
                    return nlp
                continue
            print(f"[ok] Using {name} (vectors: {nlp.vocab.vectors.shape})")
            return nlp
        except OSError:
            continue
    sys.exit("No English spaCy model installed. Run: python download_models.py")


def main() -> None:
    nlp = load_vector_model()

    # --- 1. Token vectors ---------------------------------------------------
    for word in ("banana", "apple", "dog", "computer", "asdfqwerty"):
        tok = nlp(word)[0]
        print(f"{word:<12} has_vector={tok.has_vector} is_oov={tok.is_oov} "
              f"norm={tok.vector_norm:.3f} shape={tok.vector.shape}")
    print()

    # --- 2. Pairwise token similarity --------------------------------------
    words = ["cat", "dog", "banana", "apple", "car", "truck", "king", "queen"]
    print("Pairwise similarity matrix:")
    toks = [nlp(w)[0] for w in words]
    header = "         " + " ".join(f"{w:>7}" for w in words)
    print(header)
    for a in toks:
        row = [f"{a.similarity(b):7.3f}" for b in toks]
        print(f"{a.text:<9}" + " ".join(row))
    print()

    # --- 3. Span and Doc similarity ----------------------------------------
    doc1 = nlp("I really love fast sports cars")
    doc2 = nlp("High-performance vehicles are thrilling")
    doc3 = nlp("Cats enjoy sleeping in the sun")
    print(f"doc1 <-> doc2 similarity: {doc1.similarity(doc2):.3f}")
    print(f"doc1 <-> doc3 similarity: {doc1.similarity(doc3):.3f}")
    print()

    # Span level: compare noun chunks from different sentences
    src = nlp("The president of France spoke about climate change yesterday.")
    tgt = nlp("A European leader commented on global warming recently.")
    for s in src.noun_chunks:
        best = max(tgt.noun_chunks, key=lambda n: s.similarity(n))
        print(f"  {s.text!r:<30} <->  {best.text!r:<30} sim={s.similarity(best):.3f}")
    print()

    # --- 4. Cosine similarity manually -------------------------------------
    def cosine(u, v):
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
    a = nlp("king")[0].vector
    b = nlp("queen")[0].vector
    print(f"Manual cosine(king, queen) = {cosine(a, b):.3f}")
    print()

    # --- 5. Vector arithmetic: classic king - man + woman ≈ queen ----------
    if nlp.vocab.vectors.size:
        king, man, woman = (nlp.vocab[w].vector for w in ("king", "man", "woman"))
        target = king - man + woman
        print("Looking for nearest words to (king - man + woman):")
        keys, _, scores = nlp.vocab.vectors.most_similar(
            np.asarray([target]), n=10
        )
        for k, score in zip(keys[0], scores[0]):
            word = nlp.vocab.strings[int(k)]
            print(f"  {word:<15} {score:.3f}")
    print()

    # --- 6. most_similar for a concrete word -------------------------------
    if nlp.vocab.vectors.size:
        target = nlp.vocab["python"].vector
        keys, _, scores = nlp.vocab.vectors.most_similar(
            np.asarray([target]), n=8
        )
        print("Nearest neighbors of 'python' in vocab:")
        for k, score in zip(keys[0], scores[0]):
            print(f"  {nlp.vocab.strings[int(k)]:<15} {score:.3f}")


if __name__ == "__main__":
    main()
