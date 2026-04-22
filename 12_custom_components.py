"""
12_custom_components.py — Writing your own pipeline components using
@Language.component (stateless) and @Language.factory (stateful/configured).

Run:
    python examples/12_custom_components.py
"""
from __future__ import annotations

import spacy
from spacy.language import Language
from spacy.tokens import Doc


# --- 1. Stateless @Language.component -----------------------------------
@Language.component("length_logger")
def length_logger(doc: Doc) -> Doc:
    print(f"  [length_logger] len(doc)={len(doc)} text={doc.text[:30]!r}...")
    return doc


# --- 2. Another stateless: normalize whitespace ----------------------------
@Language.component("lowercase_marker")
def lowercase_marker(doc: Doc) -> Doc:
    """Set a Doc-level custom attribute: all-lowercase flag."""
    if not Doc.has_extension("all_lower"):
        Doc.set_extension("all_lower", default=None)
    doc._.all_lower = all(tok.text == tok.text.lower() for tok in doc if tok.is_alpha)
    return doc


# --- 3. Stateful factory: a keyword counter --------------------------------
@Language.factory(
    "keyword_counter",
    default_config={"keywords": [], "case_sensitive": False},
)
def create_keyword_counter(nlp, name: str, keywords: list[str], case_sensitive: bool):
    """Factory functions receive (nlp, name, **config)."""
    return KeywordCounter(keywords, case_sensitive)


class KeywordCounter:
    def __init__(self, keywords: list[str], case_sensitive: bool):
        self.keywords = set(keywords if case_sensitive else
                            [k.lower() for k in keywords])
        self.case_sensitive = case_sensitive
        if not Doc.has_extension("keyword_counts"):
            Doc.set_extension("keyword_counts", default=None)

    def __call__(self, doc: Doc) -> Doc:
        counts: dict[str, int] = {}
        for tok in doc:
            key = tok.text if self.case_sensitive else tok.text.lower()
            if key in self.keywords:
                counts[key] = counts.get(key, 0) + 1
        doc._.keyword_counts = counts
        return doc


# --- 4. A factory with a model resource (loaded once, reused) --------------
@Language.factory(
    "acronym_expander",
    default_config={"mapping": {}},
)
def create_acronym_expander(nlp, name: str, mapping: dict):
    return AcronymExpander(mapping)


class AcronymExpander:
    def __init__(self, mapping: dict):
        self.mapping = dict(mapping)
        if not Doc.has_extension("expansions"):
            Doc.set_extension("expansions", default=None)

    def __call__(self, doc: Doc) -> Doc:
        expansions = {}
        for tok in doc:
            if tok.text in self.mapping:
                expansions[tok.text] = self.mapping[tok.text]
        doc._.expansions = expansions
        return doc


def main() -> None:
    # --- A: simple component at the end of the pipeline --------------------
    nlp = spacy.load("en_core_web_sm")
    nlp.add_pipe("length_logger", last=True)
    nlp.add_pipe("lowercase_marker", last=True)

    print("Pipeline:", nlp.pipe_names)
    print()
    for text in ["hello world", "The Company released a Report."]:
        d = nlp(text)
        print(f"  all_lower={d._.all_lower}  for text={text!r}")
    print()

    # --- B: factory with configuration ------------------------------------
    nlp.add_pipe("keyword_counter",
                 config={"keywords": ["python", "turkish", "nlp"],
                         "case_sensitive": False},
                 last=True)
    doc = nlp("Python is great for NLP. I work on Turkish NLP projects. "
              "python, python, python.")
    print(f"keyword counts: {doc._.keyword_counts}")
    print()

    # --- C: factory with a mapping resource --------------------------------
    nlp.add_pipe("acronym_expander",
                 config={"mapping": {
                     "NLP": "Natural Language Processing",
                     "IDE": "Integrated Development Environment",
                     "GPU": "Graphics Processing Unit",
                 }},
                 last=True)
    doc = nlp("Our NLP team uses a GPU cluster and PyCharm as the IDE.")
    print(f"expansions: {doc._.expansions}")
    print()

    # --- D: component that removes unwanted tokens' flags ------------------
    # Example: mark certain low-info tokens as stop words.
    @Language.component("extra_stopwords")
    def extra_stopwords(doc: Doc) -> Doc:
        extras = {"basically", "literally", "actually"}
        for tok in doc:
            if tok.lower_ in extras:
                tok.is_stop = True
        return doc

    nlp2 = spacy.load("en_core_web_sm")
    nlp2.add_pipe("extra_stopwords", after="tagger")
    d = nlp2("This is basically the best result, literally.")
    print("Stopword marking after custom component:")
    for tok in d:
        print(f"  {tok.text:<12} is_stop={tok.is_stop}")
    print()

    # --- E: inspecting all components --------------------------------------
    print("Full pipeline after adding custom components:")
    for n, c in nlp.pipeline:
        print(f"  {n:<20} {type(c).__name__}")


if __name__ == "__main__":
    main()
