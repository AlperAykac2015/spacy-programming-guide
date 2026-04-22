"""
18_turkish_nlp.py — Turkish NLP patterns with spaCy.

Three approaches in order of increasing capability:
  (A) Pure spaCy blank Turkish tokenizer + rule-based matching
  (B) Multilingual NER model (xx_ent_wiki_sm) on Turkish text
  (C) Hybrid: Stanza for POS/lemma/parse, spaCy Doc as the data container
      for Matcher/EntityRuler/displaCy

(C) is the recommended pattern for your existing Turkish project.

Run:
    python examples/18_turkish_nlp.py
    python examples/18_turkish_nlp.py --install-stanza   # first time only
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import spacy
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_tr.txt"
SAMPLE_TR = (
    "T.C. Sağlık Bakanlığı, yeni bir kampanya başlattı. "
    "Prof. Dr. Ayşe Yılmaz, İstanbul Üniversitesi'nden, konuya ilişkin "
    "bir açıklama yaptı. Kampanya 15 Ocak 2025'te başlıyor ve 50 milyon "
    "TL bütçeyle yürütülecek. Ankara'da düzenlenen toplantıya Dr. Mehmet "
    "Demir de katıldı."
)


# -----------------------------------------------------------------------------
# (A) Blank spaCy tokenizer + custom rule matching
# -----------------------------------------------------------------------------
def demo_blank_tokenizer(text: str) -> None:
    print("\n=== (A) Blank Turkish tokenizer + PhraseMatcher ===")
    nlp = spacy.blank("tr")

    # Turkish abbreviation special cases (same pattern as your
    # turkish_stanza_abbreviations.py).
    from spacy.symbols import ORTH
    for abbr in ["T.C.", "Prof.", "Dr.", "Doç.", "Öğr.", "Gör."]:
        nlp.tokenizer.add_special_case(abbr, [{ORTH: abbr}])

    doc = nlp(text)
    print(f"Token count: {len(doc)}")
    print("First 15 tokens:", [t.text for t in doc[:15]])

    # Match Turkish cities with PhraseMatcher.
    cities = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya"]
    pm = PhraseMatcher(nlp.vocab, attr="LOWER")
    pm.add("CITY", [nlp.make_doc(c) for c in cities])
    for mid, s, e in pm(doc):
        print(f"  CITY match: {doc[s:e].text!r}")

    # Sentencize
    from spacy.language import Language

    @Language.component("tr_sent_abbrev")
    def tr_sent_abbrev(d: Doc) -> Doc:
        abbr = {"prof.", "dr.", "doç.", "öğr.", "gör.", "t.c.", "hz."}
        for i, tok in enumerate(d[:-1]):
            if tok.text.lower() in abbr:
                d[i + 1].is_sent_start = False
        return d

    nlp.add_pipe("tr_sent_abbrev")
    nlp.add_pipe("sentencizer")
    doc2 = nlp(text)
    print("Sentences:")
    for s in doc2.sents:
        print(f"  - {s.text}")


# -----------------------------------------------------------------------------
# (B) Multilingual NER on Turkish text
# -----------------------------------------------------------------------------
def demo_multilingual_ner(text: str) -> None:
    print("\n=== (B) Multilingual NER (xx_ent_wiki_sm) on Turkish text ===")
    try:
        nlp = spacy.load("xx_ent_wiki_sm")
    except OSError:
        print("  xx_ent_wiki_sm not installed. Run:")
        print("    python -m spacy download xx_ent_wiki_sm")
        return

    doc = nlp(text)
    print(f"Found {len(doc.ents)} entities (PER/LOC/ORG/MISC):")
    for e in doc.ents:
        print(f"  {e.text:<30} {e.label_}")


# -----------------------------------------------------------------------------
# (C) Hybrid: Stanza for linguistic analysis, spaCy Doc as data container
# -----------------------------------------------------------------------------
def demo_stanza_hybrid(text: str) -> None:
    print("\n=== (C) Stanza + spaCy hybrid ===")
    try:
        import stanza
    except ImportError:
        print("  Stanza not installed. Install with:")
        print("    pip install stanza")
        print("    python -c \"import stanza; stanza.download('tr')\"")
        print("  Then rerun this script.")
        return

    # Make sure Turkish models are available.
    try:
        stanza_nlp = stanza.Pipeline(
            lang="tr",
            processors="tokenize,mwt,pos,lemma,depparse",
            verbose=False,
            download_method=None,
        )
    except Exception as exc:
        print(f"  Stanza Turkish pipeline load failed: {exc}")
        print("  Try: python -c \"import stanza; stanza.download('tr')\"")
        return

    stanza_doc = stanza_nlp(text)

    # Convert Stanza output into a spaCy Doc so we can use spaCy tooling.
    spacy_nlp = spacy.blank("tr")
    words: list[str] = []
    spaces: list[bool] = []
    lemmas: list[str] = []
    pos_tags: list[str] = []
    tags: list[str] = []
    heads: list[int] = []          # absolute token indices
    deps: list[str] = []

    token_offset = 0
    for sent in stanza_doc.sentences:
        sent_start = token_offset
        for w in sent.words:
            words.append(w.text)
            # Best-effort space flag: trust Stanza's "no_space_after" misc if present.
            # We'll default to True and fix punctuation later.
            spaces.append(True)
            lemmas.append(w.lemma or w.text)
            pos_tags.append(w.upos or "")
            tags.append(w.xpos or w.upos or "")
            # Stanza head is 1-indexed within the sentence; 0 means root.
            h = w.head - 1 if w.head and w.head > 0 else w.id - 1
            heads.append(sent_start + h)
            deps.append(w.deprel or "dep")
            token_offset += 1

    # Fix spacing: no leading space before punctuation.
    for i in range(1, len(words)):
        if words[i] in ".,!?;:":
            spaces[i - 1] = False

    # Build the Doc. We set attributes that spaCy knows about.
    doc = Doc(
        spacy_nlp.vocab,
        words=words,
        spaces=spaces,
        lemmas=lemmas,
        pos=pos_tags,
        tags=tags,
        deps=deps,
        heads=heads,
    )

    print(f"Built spaCy Doc with {len(doc)} tokens from Stanza output.")
    print(f"{'text':<15}{'lemma':<15}{'pos':<8}{'dep':<12}{'head'}")
    for tok in doc[:15]:
        print(f"{tok.text:<15}{tok.lemma_:<15}{tok.pos_:<8}"
              f"{tok.dep_:<12}{tok.head.text}")

    # Now we can use any spaCy machinery on this Doc.
    print("\nNoun lemmas extracted via spaCy on Stanza-parsed Turkish:")
    nouns = [t.lemma_ for t in doc if t.pos_ == "NOUN"]
    print(f"  {nouns}")

    # PhraseMatcher works the same on hybrid Docs.
    pm = PhraseMatcher(spacy_nlp.vocab, attr="LOWER")
    pm.add("CITY", [spacy_nlp.make_doc(c) for c in ["İstanbul", "Ankara"]])
    for mid, s, e in pm(doc):
        print(f"  CITY hit: {doc[s:e].text!r}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def ensure_stanza():
    print("Installing stanza...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "stanza"])
    import stanza
    print("Downloading Turkish Stanza model (~200 MB)...")
    stanza.download("tr")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--install-stanza", action="store_true",
                    help="Install stanza and download Turkish models.")
    args = ap.parse_args()

    if args.install_stanza:
        ensure_stanza()
        return

    # Use data file if it exists, else inline sample.
    if DATA_PATH.exists():
        text = DATA_PATH.read_text(encoding="utf-8").strip()
    else:
        text = SAMPLE_TR

    demo_blank_tokenizer(text)
    demo_multilingual_ner(text)
    demo_stanza_hybrid(text)


if __name__ == "__main__":
    main()
