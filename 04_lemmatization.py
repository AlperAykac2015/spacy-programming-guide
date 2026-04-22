"""
04_lemmatization.py — How spaCy's lemmatizer works, and comparison with
NLTK's WordNet and Porter/Snowball stemmers for context.

Run:
    python examples/04_lemmatization.py

This script uses NLTK if available (it's in your requirements freeze).
"""
from __future__ import annotations

import spacy


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    sentences = [
        "The striped bats were hanging on their feet and ate their best meals.",
        "She studies linguistics; he studied computer science.",
        "Better late than never; geese flew south.",
        "I am running. He ran. They have run. We will have been running.",
    ]

    for s in sentences:
        doc = nlp(s)
        print(f"\nSentence: {s}")
        print(f"{'token':<14}{'lemma':<14}{'pos':<8}{'tag'}")
        for tok in doc:
            if tok.is_punct or tok.is_space:
                continue
            print(f"{tok.text:<14}{tok.lemma_:<14}{tok.pos_:<8}{tok.tag_}")

    # --- POS affects the lemma ---------------------------------------------
    print("\nPOS disambiguation matters:")
    for s in ["He will meeting us tomorrow.",    # parsed oddly → meeting as VERB
              "The meeting was productive."]:    # meeting as NOUN
        doc = nlp(s)
        for t in doc:
            if t.lemma_ in ("meet", "meeting"):
                print(f"  {s!r}  ->  text={t.text} lemma={t.lemma_} pos={t.pos_}")

    # --- Compare with NLTK stemmers and lemmatizer -------------------------
    try:
        import nltk
        # Silently ensure resources are present (one-time download).
        for res in ("wordnet", "omw-1.4", "punkt_tab"):
            try:
                nltk.data.find(res)
            except LookupError:
                try:
                    nltk.download(res, quiet=True)
                except Exception:
                    pass

        from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
        ps = PorterStemmer()
        ss = SnowballStemmer("english")
        wnl = WordNetLemmatizer()

        words = ["bats", "studies", "running", "better", "geese",
                 "children", "running", "flies", "was"]
        print(f"\n{'word':<12}{'spacy-lemma':<14}{'porter':<12}"
              f"{'snowball':<12}{'wordnet'}")
        for w in words:
            # spaCy wants context for best lemmatization; here we do single-word docs.
            sp = nlp(w)[0].lemma_
            print(f"{w:<12}{sp:<14}{ps.stem(w):<12}{ss.stem(w):<12}{wnl.lemmatize(w)}")
    except ImportError:
        print("\n(NLTK not installed — skipping comparison.)")

    # --- Important caveat for agglutinative languages ----------------------
    print(
        "\nNote on agglutinative languages (e.g., Turkish):\n"
        "  spaCy's English lemmatizer is strong, but for morphologically rich\n"
        "  languages like Turkish, spaCy's default lookup lemmatizer is\n"
        "  limited. Prefer Stanza or Zemberek for Turkish (see 18_turkish_nlp.py)."
    )


if __name__ == "__main__":
    main()
