"""
03_pos_morphology.py — Part-of-speech tags, fine-grained tags, and morphology.

Run:
    python examples/03_pos_morphology.py
"""
from __future__ import annotations

from collections import Counter
import spacy


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    text = (
        "She was reading three fascinating books while the children played outside. "
        "By 2030, autonomous vehicles will have reshaped commuting entirely."
    )
    doc = nlp(text)

    # --- 1. Coarse vs fine-grained POS --------------------------------------
    print(f"{'text':<14}{'POS':<8}{'TAG':<8}{'morph'}")
    print("-" * 80)
    for tok in doc:
        print(f"{tok.text:<14}{tok.pos_:<8}{tok.tag_:<8}{tok.morph}")

    # --- 2. Explain tags ----------------------------------------------------
    print("\nTag explanations:")
    for tag in ("NN", "VBG", "VBD", "MD", "JJ", "DT"):
        print(f"  {tag:<6} -> {spacy.explain(tag)}")

    # --- 3. POS distribution over the doc -----------------------------------
    print("\nPOS distribution:")
    counts = Counter(t.pos_ for t in doc if not t.is_space)
    for pos, n in counts.most_common():
        print(f"  {pos:<8} {n}")

    # --- 4. Filtering by POS ------------------------------------------------
    nouns = [t.text for t in doc if t.pos_ == "NOUN"]
    verbs = [t.text for t in doc if t.pos_ == "VERB"]
    adjs  = [t.text for t in doc if t.pos_ == "ADJ"]
    print(f"\nNouns:      {nouns}")
    print(f"Verbs:      {verbs}")
    print(f"Adjectives: {adjs}")

    # --- 5. Morphology as dict ---------------------------------------------
    print("\nMorphological features as dicts:")
    for tok in doc[:8]:
        feats = tok.morph.to_dict()
        if feats:
            print(f"  {tok.text:<12} {feats}")

    # --- 6. Query by morph feature -----------------------------------------
    print("\nPast-tense verbs:")
    for tok in doc:
        if tok.pos_ == "VERB" and tok.morph.get("Tense") == ["Past"]:
            print(f"  {tok.text}  ({tok.morph})")

    print("\nPlural nouns:")
    for tok in doc:
        if tok.pos_ == "NOUN" and tok.morph.get("Number") == ["Plur"]:
            print(f"  {tok.text}")

    # --- 7. Setting morph manually (useful when training) ------------------
    #   tok.morph = {"Number": "Plur", "Case": "Nom"}
    #   (attribute is writable on Token)

    # --- 8. Short utility: token_to_record ---------------------------------
    def token_to_record(tok) -> dict:
        return {
            "text": tok.text,
            "lemma": tok.lemma_,
            "pos": tok.pos_,
            "tag": tok.tag_,
            "morph": tok.morph.to_dict(),
            "is_stop": tok.is_stop,
            "is_alpha": tok.is_alpha,
        }

    print("\nFull token record for first 5 tokens:")
    for tok in doc[:5]:
        print(f"  {token_to_record(tok)}")


if __name__ == "__main__":
    main()
