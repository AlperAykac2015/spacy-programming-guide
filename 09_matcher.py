"""
09_matcher.py — Token-attribute-based rule matching with quantifiers
and callback functions.

Run:
    python examples/09_matcher.py
"""
from __future__ import annotations

import spacy
from spacy.matcher import Matcher


def main() -> None:
    nlp = spacy.load("en_core_web_sm")
    matcher = Matcher(nlp.vocab)

    # --- 1. A simple literal pattern ---------------------------------------
    matcher.add("HELLO_WORLD", [[{"LOWER": "hello"}, {"LOWER": "world"}]])

    # --- 2. Quantifiers: optional punctuation and repeated adjectives ------
    # "hello, brave new world!" style
    pattern_hello = [
        {"LOWER": "hello"},
        {"IS_PUNCT": True, "OP": "?"},
        {"POS": "ADJ", "OP": "*"},
        {"LOWER": "world"},
        {"IS_PUNCT": True, "OP": "?"},
    ]
    matcher.add("HELLO_WORLD_ANY", [pattern_hello])

    # --- 3. Attribute matching: version numbers ----------------------------
    # Things like "iPhone 15", "iPhone 15 Pro Max"
    iphone_pattern = [
        {"LOWER": "iphone"},
        {"LIKE_NUM": True},
        {"LOWER": {"IN": ["pro", "plus", "max", "mini"]}, "OP": "*"},
    ]
    matcher.add("IPHONE", [iphone_pattern])

    # --- 4. REGEX and IN/NOT_IN --------------------------------------------
    # Match dollar amounts: $XX, $X.XX, $X,XXX.XX
    money_pattern = [
        {"ORTH": "$"},
        {"TEXT": {"REGEX": r"^\d{1,3}(,\d{3})*(\.\d+)?$"}},
    ]
    matcher.add("USD", [money_pattern])

    # --- 5. Lemma-based pattern: any form of "like + NOUN" -----------------
    like_noun_pattern = [
        {"LEMMA": "like", "POS": "VERB"},
        {"POS": "DET", "OP": "?"},
        {"POS": "ADJ", "OP": "*"},
        {"POS": "NOUN"},
    ]
    matcher.add("LIKE_NOUN", [like_noun_pattern])

    # --- 6. Run the matcher ------------------------------------------------
    text = (
        "Hello, world! Hello beautiful brave new world. "
        "I upgraded to iPhone 15 Pro Max yesterday for $1,199.99. "
        "My friend prefers iPhone 14. I really like tacos. "
        "She loves the new phone."
    )
    doc = nlp(text)
    matches = matcher(doc)

    print(f"Found {len(matches)} match(es):")
    for match_id, start, end in matches:
        label = nlp.vocab.strings[match_id]
        span = doc[start:end]
        print(f"  [{label:<18}] {span.text!r:<40}  (tokens {start}–{end})")
    print()

    # --- 7. Best-match filtering (longest match at each position) ----------
    from spacy.util import filter_spans
    spans = [doc[s:e] for _, s, e in matches]
    best = filter_spans(spans)
    print("After filter_spans (longest wins on overlap):")
    for s in best:
        print(f"  {s.text!r}")
    print()

    # --- 8. Callback on match: attach to doc.ents --------------------------
    def set_entity(matcher_obj, doc, i, matches):
        match_id, start, end = matches[i]
        label = doc.vocab.strings[match_id]
        from spacy.tokens import Span
        ent = Span(doc, start, end, label=label)
        # De-duplicate with existing entities
        doc.ents = filter_spans(list(doc.ents) + [ent])

    matcher2 = Matcher(nlp.vocab)
    matcher2.add("PRODUCT_IPHONE",
                 [[{"LOWER": "iphone"}, {"LIKE_NUM": True},
                   {"LOWER": {"IN": ["pro", "plus", "max", "mini"]}, "OP": "*"}]],
                 on_match=set_entity)

    doc2 = nlp(text)
    matcher2(doc2)
    print("Entities after callback injection:")
    for e in doc2.ents:
        print(f"  {e.text:<25} {e.label_}")
    print()

    # --- 9. Multi-pattern labels (same ID, multiple patterns) --------------
    # Useful when one concept has many surface realizations.
    greeting_patterns = [
        [{"LOWER": "hello"}],
        [{"LOWER": "hi"}],
        [{"LOWER": "hey"}],
        [{"LOWER": "good"}, {"LOWER": {"IN": ["morning", "afternoon", "evening"]}}],
    ]
    m3 = Matcher(nlp.vocab)
    m3.add("GREETING", greeting_patterns)
    greetings_doc = nlp("Hello! Hi there. Hey you. Good morning, friend.")
    for mid, s, e in m3(greetings_doc):
        print(f"  GREETING: {greetings_doc[s:e].text!r}")


if __name__ == "__main__":
    main()
