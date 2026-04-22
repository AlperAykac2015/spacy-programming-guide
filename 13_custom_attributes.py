"""
13_custom_attributes.py — Attaching custom attributes (extensions)
to Doc, Token, and Span using set_extension.

Three flavors:
  - default: simple attribute with default value
  - getter:  computed on access
  - method:  callable from the object

Run:
    python examples/13_custom_attributes.py
"""
from __future__ import annotations

import spacy
from spacy.tokens import Doc, Token, Span


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    # --- 1. Doc-level extensions -------------------------------------------
    # (force=True allows re-running the script in a REPL.)
    Doc.set_extension("word_count",
                      getter=lambda d: sum(1 for t in d if t.is_alpha),
                      force=True)

    Doc.set_extension("has_person",
                      getter=lambda d: any(e.label_ == "PERSON" for e in d.ents),
                      force=True)

    Doc.set_extension("sentiment_score", default=0.0, force=True)

    # --- 2. Token-level extensions -----------------------------------------
    Token.set_extension("is_fruit", default=False, force=True)

    FRUITS = {"apple", "banana", "orange", "pear", "mango", "kiwi", "peach"}
    def _is_fruit(tok: Token) -> bool:
        return tok.lemma_.lower() in FRUITS
    Token.set_extension("_is_fruit_computed", getter=_is_fruit, force=True)

    # Method-style extension: token.reversed()
    Token.set_extension("reversed", method=lambda tok: tok.text[::-1], force=True)

    # --- 3. Span-level extensions ------------------------------------------
    Span.set_extension("upper_text", getter=lambda s: s.text.upper(), force=True)
    Span.set_extension("label_description",
                       getter=lambda s: spacy.explain(s.label_) or "",
                       force=True)

    # --- 4. Use them -------------------------------------------------------
    doc = nlp("Alice ate a ripe banana and an apple in New York with Bob. "
              "She loved the peach pie too.")

    print(f"doc._.word_count   = {doc._.word_count}")
    print(f"doc._.has_person   = {doc._.has_person}")
    print()

    # Set the default value for the Doc
    doc._.sentiment_score = 0.87
    print(f"doc._.sentiment_score (after setting) = {doc._.sentiment_score}")
    print()

    # Mark tokens that are fruits (two approaches)
    for tok in doc:
        if tok._._is_fruit_computed:
            tok._.is_fruit = True
    fruits = [t.text for t in doc if t._.is_fruit]
    print(f"Fruit tokens: {fruits}")
    print()

    # Method-style extension
    print("reversed() method on first few tokens:")
    for tok in doc[:5]:
        print(f"  {tok.text!r} -> {tok._.reversed()!r}")
    print()

    # Span extensions on entities
    print("Entities with custom span attributes:")
    for ent in doc.ents:
        print(f"  {ent.text:<15} upper={ent._.upper_text:<15} "
              f"label={ent.label_} ({ent._.label_description})")
    print()

    # --- 5. Caveats --------------------------------------------------------
    print("Caveats:")
    print("  * force=True overwrites existing extension; without it, re-")
    print("    registering raises.")
    print("  * Use `default=` for writable fields, `getter=` for computed,")
    print("    `method=` for callables.")
    print("  * Extensions are process-local; they don't serialize with")
    print("    nlp.to_disk() unless you re-register them when loading.")


if __name__ == "__main__":
    main()
