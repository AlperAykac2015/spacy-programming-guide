"""
07_sentence_segmentation.py — Three ways to split text into sentences:
parser-based (default), sentencizer (fast), and a custom rule-based
component. Also shows how to protect abbreviations.

Run:
    python examples/07_sentence_segmentation.py
"""
from __future__ import annotations

import time
import re
import spacy
from spacy.language import Language
from spacy.tokens import Doc


SAMPLE = (
    "Dr. Smith met with Mr. Johnson at 3 p.m. on Friday. "
    "They discussed Apple Inc.'s latest earnings in Cupertino, Calif. "
    "\"This is unprecedented,\" said Smith. Meanwhile, the Fed hiked rates by 0.25%."
)

# A few Turkish-style abbreviations to showcase multilingual handling.
SAMPLE_TR_LIKE = (
    "Prof. Dr. Ayşe Yılmaz, T.C. Sağlık Bakanlığı'nda görevli. "
    "İst. Üniv. öğretim üyesi olan Yılmaz, Hz. Mevlana üzerine çalışıyor. "
    "Dün saat 14.30'da Ankara'ya gitti."
)


def run_with(nlp, label, text=SAMPLE) -> None:
    t0 = time.perf_counter()
    doc = nlp(text)
    sents = list(doc.sents)
    dt = (time.perf_counter() - t0) * 1000
    print(f"\n[{label}] {len(sents)} sentence(s) in {dt:.1f} ms:")
    for s in sents:
        print(f"  - {s.text}")


def main() -> None:
    # --- 1. Parser-based (default) -----------------------------------------
    nlp_parser = spacy.load("en_core_web_sm")
    run_with(nlp_parser, "parser-based (default)")

    # --- 2. Sentencizer only (no parser, very fast) ------------------------
    nlp_sent = spacy.blank("en")
    nlp_sent.add_pipe("sentencizer")
    run_with(nlp_sent, "sentencizer only")

    # --- 3. Sentencizer with custom terminators ----------------------------
    nlp_sent2 = spacy.blank("en")
    nlp_sent2.add_pipe(
        "sentencizer",
        config={"punct_chars": [".", "!", "?", "…", ";"]},
    )
    run_with(nlp_sent2, "sentencizer (custom punct incl. ;)")

    # --- 4. Custom component: protect abbreviations -------------------------
    ABBREVIATIONS = {
        "dr.", "mr.", "mrs.", "ms.", "prof.", "inc.", "calif.", "fla.",
        "jr.", "sr.", "st.", "ave.", "p.m.", "a.m.",
        # Turkish-style tokens (caseless match below)
        "t.c.", "hz.", "prof.", "doç.", "yrd.", "öğr.", "gör.",
    }

    @Language.component("protect_abbreviations")
    def protect_abbreviations(doc: Doc) -> Doc:
        """Prevent sentence boundaries right after known abbreviations."""
        for i, tok in enumerate(doc[:-1]):
            if tok.text.lower() in ABBREVIATIONS:
                doc[i + 1].is_sent_start = False
        return doc

    nlp_custom = spacy.blank("en")
    nlp_custom.add_pipe("protect_abbreviations")
    nlp_custom.add_pipe("sentencizer")
    run_with(nlp_custom, "custom abbreviation-aware")

    # The exact same component can be reused on a Turkish pipeline:
    nlp_tr = spacy.blank("tr")
    nlp_tr.add_pipe("protect_abbreviations")
    nlp_tr.add_pipe("sentencizer")
    run_with(nlp_tr, "Turkish + abbreviation-aware", text=SAMPLE_TR_LIKE)

    # --- 5. Regex pre-split + sentencizer ----------------------------------
    # Sometimes it's easier to normalize tricky constructs BEFORE tokenization.
    TIME_PATTERN = re.compile(r"\b(\d{1,2})\.(\d{2})\b")     # 14.30 -> 14h30
    def pre_normalize(text: str) -> str:
        return TIME_PATTERN.sub(r"\1h\2", text)

    normalized = pre_normalize(SAMPLE_TR_LIKE)
    print("\nAfter regex normalization of time expressions:")
    print(f"  {normalized!r}")
    run_with(nlp_tr, "Turkish + pre-normalized", text=normalized)

    # --- 6. Benchmark sentencizer vs parser on 200 copies ------------------
    big = (SAMPLE + " ") * 200
    for label, nlp in [("parser", nlp_parser), ("sentencizer", nlp_sent)]:
        t0 = time.perf_counter()
        d = nlp(big)
        n = sum(1 for _ in d.sents)
        print(f"\nBenchmark [{label}]: {n} sents in {(time.perf_counter()-t0)*1000:.1f} ms")


if __name__ == "__main__":
    main()
