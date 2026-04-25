"""
01_basics.py — Loading a pipeline and touring Doc / Token / Span attributes.

Run:
    python examples/01_basics.py

Prereq:
    python download_models.py
"""
from __future__ import annotations

import spacy
from spacy.tokens import Doc, Token, Span


def main() -> None:
    # --- Load a pretrained pipeline -----------------------------------------
    nlp = spacy.load("en_core_web_sm")
    print(f"Loaded: {nlp.meta['name']} v{nlp.meta['version']}")
    print(f"Language:        {nlp.lang}")
    print(f"Pipeline:        {nlp.pipe_names}")
    print(f"Disabled pipes:  {nlp.disabled}")
    print()

    # --- Build a Doc --------------------------------------------------------
    text = (
        "Apple Inc. is looking at buying a U.K. startup for $1 billion. "
        "Tim Cook announced the deal in Cupertino on January 5, 2026."
    )
    doc: Doc = nlp(text)
    assert isinstance(doc, Doc)
    print(f"Doc length (tokens): {len(doc)}")
    print(f"Raw text round-trip: {doc.text == text}")
    print()

    # --- Walk the tokens ----------------------------------------------------
    header = f"{'idx':>3} {'text':<12} {'lemma':<12} {'pos':<6} {'tag':<6} {'dep':<10} {'ent':<10}"
    print(header)
    print("-" * len(header))
    for tok in doc:
        ent = f"{tok.ent_iob_}-{tok.ent_type_}" if tok.ent_type_ else tok.ent_iob_
        print(f"{tok.i:>3} {tok.text:<12} {tok.lemma_:<12} "
              f"{tok.pos_:<6} {tok.tag_:<6} {tok.dep_:<10} {ent:<10}")
    print()

    # --- Boolean flags ------------------------------------------------------
    print("Token flag examples:")
    for tok in doc[:8]:
        flags = []
        if tok.is_alpha:   flags.append("alpha")
        if tok.is_digit:   flags.append("digit")
        if tok.is_stop:    flags.append("stop")
        if tok.is_punct:   flags.append("punct")
        if tok.like_num:   flags.append("like_num")
        if tok.like_url:   flags.append("like_url")
        if tok.is_title:   flags.append("title")
        print(f"  {tok.text:<12} -> {', '.join(flags) or '(none)'}")
    print()

    # --- Entities as Spans --------------------------------------------------
    print("Entities:")
    for ent in doc.ents:
        assert isinstance(ent, Span)
        print(f"  {ent.text:<20} label={ent.label_:<6} "
              f"span=[{ent.start},{ent.end})  chars=[{ent.start_char},{ent.end_char})"
              f" --> {ent.text}")
    print()

    # --- Noun chunks --------------------------------------------------------
    print("Noun chunks (base noun phrases):")
    for nc in doc.noun_chunks:
        print(f"  {nc.text!r:<40} root={nc.root.text!r} dep={nc.root.dep_}")
    print()

    # --- Sentences ----------------------------------------------------------
    print("Sentences:")
    for sent in doc.sents:
        print(f"  - {sent.text}")
    print()

    # --- Slicing a Doc returns a Span ---------------------------------------
    first_three: Span = doc[:3]
    print(f"First three tokens as span: {first_three.text!r}")
    print()

    # --- Hashes vs strings --------------------------------------------------
    # spaCy stores strings once in a shared StringStore and keeps integer
    # hashes on tokens for performance.
    t = doc[0]
    print(f"Token string: {t.text!r}  hash: {t.orth}")
    print(f"Lookup back:  {nlp.vocab.strings[t.orth]!r}")
    print()

    # --- Pipeline component inspection --------------------------------------
    print("Detailed pipeline:")
    for name, pipe in nlp.pipeline:
        print(f"  {name:<15} -> {type(pipe).__name__}")


if __name__ == "__main__":
    main()
