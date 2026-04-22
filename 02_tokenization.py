"""
02_tokenization.py — Tokenizer internals, special cases, and customization.

Run:
    python examples/02_tokenization.py
"""
from __future__ import annotations

import re
import spacy
from spacy.symbols import ORTH, NORM
from spacy.util import compile_prefix_regex, compile_suffix_regex, compile_infix_regex


def show_tokens(nlp, text: str, label: str = "") -> None:
    doc = nlp(text)
    print(f"\n[{label}] {text!r}")
    print("  tokens:", [t.text for t in doc])


def round_trip_property(nlp, text: str) -> None:
    """spaCy's tokenization is non-destructive: you can always reconstruct the text."""
    doc = nlp(text)
    reconstructed = "".join(t.text_with_ws for t in doc)
    assert reconstructed == text, f"round-trip failed: {reconstructed!r} != {text!r}"
    print(f"  round-trip OK for {text!r}")


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    # --- 1. Default behavior ------------------------------------------------
    show_tokens(nlp, "Don't split me: e.g. Dr. Smith paid $5.99.", "default")
    show_tokens(nlp, "Visit https://example.com or email me@x.io.", "urls/emails")
    show_tokens(nlp, "(C++17)   hyphen-separated   multiple   spaces.", "shapes")

    # --- 2. Round-trip invariant --------------------------------------------
    print("\nNon-destructive tokenization (text round-trip):")
    round_trip_property(nlp, "Hello,   world!  Multiple   spaces.")
    round_trip_property(nlp, "Line1\nLine2\tTabbed")

    # --- 3. Special cases for abbreviations ---------------------------------
    # Relevant to your Turkish work: add domain-specific abbreviations so they
    # don't get split across the dot.
    print("\nAdding special-case abbreviations:")
    show_tokens(nlp, "I work at T.C. and I.B.M. today.", "before special cases")
    nlp.tokenizer.add_special_case("T.C.", [{ORTH: "T.C."}])
    nlp.tokenizer.add_special_case("I.B.M.", [{ORTH: "I.B.M.", NORM: "IBM"}])
    show_tokens(nlp, "I work at T.C. and I.B.M. today.", "after special cases")

    # --- 4. Custom infix: split on "/" and "-" the way YOU want ------------
    print("\nCustomizing infix regex (split fiscal ranges like 2024/2025):")
    show_tokens(nlp, "Fiscal 2024/2025 revenue grew.", "before infix change")

    # Add "/" as an infix pattern so the tokenizer splits there.
    custom_infixes = list(nlp.Defaults.infixes) + [r"/"]
    infix_re = compile_infix_regex(custom_infixes)
    nlp.tokenizer.infix_finditer = infix_re.finditer
    show_tokens(nlp, "Fiscal 2024/2025 revenue grew.", "after infix change")

    # --- 5. Whitespace-only tokenizer (escape hatch) ------------------------
    print("\nWhitespace-only tokenizer (skip all rules):")
    nlp_ws = spacy.load("en_core_web_sm")

    class WhitespaceTokenizer:
        def __init__(self, vocab):
            self.vocab = vocab
        def __call__(self, text):
            from spacy.tokens import Doc
            words = text.split()
            spaces = [True] * (len(words) - 1) + [False] if words else []
            return Doc(self.vocab, words=words, spaces=spaces)

    nlp_ws.tokenizer = WhitespaceTokenizer(nlp_ws.vocab)
    show_tokens(nlp_ws, "Don't split me: e.g. Dr. Smith paid $5.99.", "whitespace tokenizer")

    # --- 6. Inspecting which rule produced what -----------------------------
    print("\nTokenizer.explain shows which rule split each token:")
    for tok_text, rule in nlp.tokenizer.explain("Don't worry — it's $3.99!"):
        print(f"  {tok_text!r:<15} <- {rule}")

    # --- 7. Prefix/suffix customization (stripping trailing slashes) --------
    print("\nCustom suffix: treat trailing '/' as its own token.")
    new_suffixes = list(nlp.Defaults.suffixes) + [r"/$"]
    suffix_re = compile_suffix_regex(new_suffixes)
    nlp.tokenizer.suffix_search = suffix_re.search
    show_tokens(nlp, "Visit docs/ for more.", "custom suffix")

    # --- 8. Language-specific tokenizer without a full model ----------------
    print("\nLanguage-specific blank pipelines tokenize correctly:")
    for lang in ("de", "fr", "es", "tr", "nl"):
        nlp_blank = spacy.blank(lang)
        toks = [t.text for t in nlp_blank("Merhaba dünya, n'aber?")]
        print(f"  [{lang}] {toks}")


if __name__ == "__main__":
    main()
