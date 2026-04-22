"""
10_phrase_matcher.py — Fast matching of large lists of literal phrases.

Use PhraseMatcher when you have hundreds/thousands of terms to match
(e.g., drug names, city lists, stopword lists, product catalogues).
It is substantially faster than Matcher for this use case.

Run:
    python examples/10_phrase_matcher.py
"""
from __future__ import annotations

import time
import spacy
from spacy.matcher import PhraseMatcher


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    # --- 1. Build a vocabulary of terms ------------------------------------
    terms = [
        "New York", "New York City", "NYC",
        "San Francisco", "Los Angeles", "Seattle",
        "Berlin", "Paris", "Tokyo", "London",
        "Istanbul", "Ankara", "İzmir",
    ]

    # attr="LOWER" makes matching case-insensitive (uses LOWER token attr).
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

    # We use nlp.make_doc (not nlp(...)) to skip the full pipeline —
    # we only need a Doc-shaped tokenization for the pattern.
    patterns = [nlp.make_doc(t) for t in terms]
    matcher.add("CITY", patterns)

    text = (
        "I flew from new york to Tokyo last summer. Berlin was cold, "
        "San Francisco was foggy, and LOS ANGELES was sunny. "
        "Next year I want to visit Istanbul and İzmir."
    )
    doc = nlp(text)
    for mid, s, e in matcher(doc):
        print(f"  CITY: {doc[s:e].text!r:<25} (span {s}–{e})")
    print()

    # --- 2. Add entities via PhraseMatcher ---------------------------------
    from spacy.tokens import Span
    from spacy.util import filter_spans

    new_ents = list(doc.ents)
    for mid, s, e in matcher(doc):
        new_ents.append(Span(doc, s, e, label="CITY"))
    doc.ents = filter_spans(new_ents)
    print("Entities after injecting CITY labels:")
    for ent in doc.ents:
        print(f"  {ent.text:<20} {ent.label_}")
    print()

    # --- 3. Multiple categories --------------------------------------------
    drug_terms = ["aspirin", "ibuprofen", "paracetamol", "acetaminophen"]
    disease_terms = ["diabetes", "hypertension", "asthma", "migraine"]

    medical = PhraseMatcher(nlp.vocab, attr="LOWER")
    medical.add("DRUG", [nlp.make_doc(t) for t in drug_terms])
    medical.add("DISEASE", [nlp.make_doc(t) for t in disease_terms])

    med_doc = nlp(
        "Patients with hypertension often take aspirin; for migraine, "
        "Ibuprofen or paracetamol is common. Asthma requires inhalers."
    )
    print(f"{'term':<20}{'label'}")
    for mid, s, e in medical(med_doc):
        label = nlp.vocab.strings[mid]
        print(f"  {med_doc[s:e].text!r:<20}{label}")
    print()

    # --- 4. Performance comparison -----------------------------------------
    # PhraseMatcher is substantially faster than Matcher for large lists.
    from spacy.matcher import Matcher

    many_terms = [f"term_{i:04d}" for i in range(2000)] + terms
    test_text = "Among many random tokens we mention New York and Tokyo today." * 50
    test_doc = nlp(test_text)

    # PhraseMatcher
    pm = PhraseMatcher(nlp.vocab, attr="LOWER")
    pm.add("T", [nlp.make_doc(t) for t in many_terms])
    t0 = time.perf_counter()
    for _ in range(50):
        pm(test_doc)
    pm_ms = (time.perf_counter() - t0) * 1000

    # Matcher (token-attr pattern per term)
    m = Matcher(nlp.vocab)
    for t in many_terms:
        pat = [{"LOWER": w.lower()} for w in t.split()]
        m.add("T", [pat])
    t0 = time.perf_counter()
    for _ in range(50):
        m(test_doc)
    m_ms = (time.perf_counter() - t0) * 1000

    print(f"PhraseMatcher: {pm_ms:8.1f} ms")
    print(f"Matcher:       {m_ms:8.1f} ms")
    print(f"Speedup:       {m_ms / pm_ms:.1f}x")


if __name__ == "__main__":
    main()
