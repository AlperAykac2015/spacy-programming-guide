"""
05_ner.py — Named entity recognition: accessing entities, inspecting BILUO
tags, programmatically adding/removing entities, and filtering.

Run:
    python examples/05_ner.py
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import spacy
from spacy.tokens import Span


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    # Try to use the news-like sample if available, else fall back to inline text.
    data_path = Path(__file__).resolve().parent.parent / "data" / "sample_news.txt"
    if data_path.exists():
        text = data_path.read_text(encoding="utf-8")
    else:
        text = (
            "OpenAI, founded in San Francisco in December 2015, "
            "announced on January 15, 2024 that it had raised $6.6 billion. "
            "Sam Altman said the funding will accelerate Apple's competitor. "
            "The deal values the company at more than $150 billion."
        )

    doc = nlp(text)

    # --- 1. List all entities -----------------------------------------------
    print("Entities found:")
    print(f"{'text':<30}{'label':<10}{'explanation'}")
    for ent in doc.ents:
        print(f"{ent.text:<30}{ent.label_:<10}{spacy.explain(ent.label_)}")
    print()

    # --- 2. Entity label distribution ---------------------------------------
    counts = Counter(e.label_ for e in doc.ents)
    print("Label distribution:", dict(counts))
    print()

    # --- 3. Per-token BILUO tags -------------------------------------------
    print("Per-token entity info (first 30 tokens):")
    for tok in doc[:30]:
        iob = tok.ent_iob_ or "O"
        typ = tok.ent_type_ or "-"
        print(f"  {tok.text:<18} iob={iob} type={typ}")
    print()

    # --- 4. Filter entities by label ---------------------------------------
    orgs = [e.text for e in doc.ents if e.label_ == "ORG"]
    people = [e.text for e in doc.ents if e.label_ == "PERSON"]
    money = [e.text for e in doc.ents if e.label_ == "MONEY"]
    print(f"Organizations: {orgs}")
    print(f"People:        {people}")
    print(f"Money:         {money}")
    print()

    # --- 5. Programmatically add an entity ---------------------------------
    # Suppose we know "PyCharm" should be labelled PRODUCT and the model misses it.
    text2 = "We use PyCharm and iTerm2 every day."
    doc2 = nlp(text2)
    print("Before manual entity addition:", [(e.text, e.label_) for e in doc2.ents])

    new_ents = list(doc2.ents)  # keep model's ents
    for keyword, label in [("PyCharm", "PRODUCT"), ("iTerm2", "PRODUCT")]:
        start = None
        for i, t in enumerate(doc2):
            if t.text == keyword:
                start = i
                break
        if start is not None:
            new_ents.append(Span(doc2, start, start + 1, label=label))

    # filter_spans resolves overlaps (keeping longest)
    from spacy.util import filter_spans
    doc2.ents = filter_spans(new_ents)
    print("After manual addition:        ", [(e.text, e.label_) for e in doc2.ents])
    print()

    # --- 6. Remove an entity label ------------------------------------------
    print("Removing all MONEY entities:")
    doc.ents = [e for e in doc.ents if e.label_ != "MONEY"]
    print("Remaining labels:", Counter(e.label_ for e in doc.ents))
    print()

    # --- 7. Accessing the Entity Recognizer component ----------------------
    ner = nlp.get_pipe("ner")
    print(f"NER component labels ({len(ner.labels)} total):")
    for label in sorted(ner.labels):
        print(f"  {label:<10} {spacy.explain(label)}")


if __name__ == "__main__":
    main()
