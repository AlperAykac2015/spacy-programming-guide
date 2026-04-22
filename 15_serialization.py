"""
15_serialization.py — Saving and loading pipelines, Docs, and DocBin
collections.

Run:
    python examples/15_serialization.py
"""
from __future__ import annotations

from pathlib import Path
import spacy
from spacy.tokens import Doc, DocBin


OUT_DIR = Path(__file__).resolve().parent.parent / "output"


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True, parents=True)

    # --- 1. Save and reload a pipeline -------------------------------------
    nlp = spacy.load("en_core_web_sm")

    # Add an EntityRuler to show that custom additions also persist.
    ruler = nlp.add_pipe("entity_ruler", before="ner",
                         config={"overwrite_ents": True})
    ruler.add_patterns([
        {"label": "ORG", "pattern": "Anthropic"},
        {"label": "LANG", "pattern": "Python"},
    ])

    pipeline_dir = OUT_DIR / "my_pipeline"
    nlp.to_disk(pipeline_dir)
    print(f"Wrote pipeline to {pipeline_dir}")

    nlp2 = spacy.load(pipeline_dir)
    assert "entity_ruler" in nlp2.pipe_names
    doc = nlp2("Anthropic released a new Python SDK.")
    print("Ents after reload:", [(e.text, e.label_) for e in doc.ents])
    print()

    # --- 2. Serialize a single Doc to/from bytes ---------------------------
    doc = nlp("The quick brown fox jumps over the lazy dog.")
    data = doc.to_bytes()
    print(f"Doc.to_bytes() produced {len(data)} bytes")

    reloaded = Doc(nlp.vocab).from_bytes(data)
    assert reloaded.text == doc.text
    assert [t.pos_ for t in reloaded] == [t.pos_ for t in doc]
    print("Byte round-trip OK.")
    print()

    # --- 3. DocBin for corpora ---------------------------------------------
    texts = [
        "Marie Curie was a physicist and chemist.",
        "She conducted pioneering research on radioactivity.",
        "Albert Einstein developed the theory of relativity.",
        "Alan Turing is widely considered the father of computer science.",
    ]

    # We specify which attributes to store. ENT_IOB/ENT_TYPE preserve entities.
    doc_bin = DocBin(
        attrs=["LEMMA", "POS", "TAG", "DEP", "ENT_IOB", "ENT_TYPE"],
        store_user_data=True,
    )
    for d in nlp.pipe(texts):
        doc_bin.add(d)

    corpus_path = OUT_DIR / "corpus.spacy"
    doc_bin.to_disk(corpus_path)
    print(f"Wrote corpus with {len(texts)} docs to {corpus_path} "
          f"({corpus_path.stat().st_size} bytes)")

    # --- 4. Stream the corpus back -----------------------------------------
    loaded_bin = DocBin().from_disk(corpus_path)
    docs = list(loaded_bin.get_docs(nlp.vocab))
    print(f"Loaded {len(docs)} docs. First one's entities: "
          f"{[(e.text, e.label_) for e in docs[0].ents]}")
    print()

    # --- 5. Merging DocBins ------------------------------------------------
    more = DocBin(attrs=["LEMMA", "POS"])
    more.add(nlp("Ada Lovelace wrote algorithms in 1843."))
    doc_bin.merge(more)
    print(f"After merge: {len(list(doc_bin.get_docs(nlp.vocab)))} docs")
    print()

    # --- 6. Why NOT to pickle a Doc directly --------------------------------
    #
    # `pickle.dumps(doc)` works but is ~5-10x larger and requires the same
    # Vocab on the other side. Prefer to_bytes() / DocBin for persistence.

    # --- 7. Custom extensions and serialization ----------------------------
    # Doc extensions do NOT automatically serialize. You need to re-register
    # them on load and use `store_user_data=True` + `default=` to preserve
    # written values, or recompute with a getter.
    Doc.set_extension("topic", default=None, force=True)

    doc = nlp("Anthropic released a new Python SDK.")
    doc._.topic = "technology"

    single_bytes = doc.to_bytes(exclude=[])
    new_doc = Doc(nlp.vocab).from_bytes(single_bytes)
    print(f"Custom attr 'topic' after round-trip (needs re-registration): "
          f"{new_doc._.topic}")
    print()

    print("Done. Artifacts written under", OUT_DIR)


if __name__ == "__main__":
    main()
