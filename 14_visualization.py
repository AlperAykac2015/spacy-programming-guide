"""
14_visualization.py — displaCy dependency and entity visualizations.

Writes HTML/SVG files to ./output/ (created if missing).

Run:
    python examples/14_visualization.py

To serve interactively:
    # In Python:  spacy.displacy.serve(doc, style="ent", port=5000)
"""
from __future__ import annotations

from pathlib import Path
import spacy
from spacy import displacy


OUT_DIR = Path(__file__).resolve().parent.parent / "output"


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True, parents=True)

    nlp = spacy.load("en_core_web_sm")

    text_ent = (
        "On November 3, 2024, Apple reported quarterly earnings of "
        "$94.9 billion. CEO Tim Cook highlighted growth in India and Turkey."
    )
    text_dep = "Autonomous cars shift insurance liability toward manufacturers."

    doc_ent = nlp(text_ent)
    doc_dep = nlp(text_dep)

    # --- 1. Render NER as HTML ---------------------------------------------
    html_ent = displacy.render(doc_ent, style="ent", page=True)
    (OUT_DIR / "ner.html").write_text(html_ent, encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'ner.html'}")

    # --- 2. Render dependency tree as SVG ----------------------------------
    svg_dep = displacy.render(doc_dep, style="dep", jupyter=False,
                              options={"compact": True, "distance": 100})
    (OUT_DIR / "dep.svg").write_text(svg_dep, encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'dep.svg'}")

    # --- 3. Custom entity colors -------------------------------------------
    colors = {
        "ORG":    "#ffcc80",
        "MONEY":  "#a5d6a7",
        "PERSON": "#90caf9",
        "GPE":    "#f48fb1",
        "DATE":   "#ce93d8",
    }
    options = {"ents": list(colors), "colors": colors}
    html_custom = displacy.render(doc_ent, style="ent", page=True, options=options)
    (OUT_DIR / "ner_custom_colors.html").write_text(html_custom, encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'ner_custom_colors.html'}")

    # --- 4. Manual entity "doc" (no model required) ------------------------
    manual = {
        "text": "Ada Lovelace wrote the first algorithm in 1843.",
        "ents": [
            {"start":  0, "end": 12, "label": "PERSON"},
            {"start": 19, "end": 34, "label": "WORK_OF_ART"},
            {"start": 38, "end": 42, "label": "DATE"},
        ],
        "title": None,
    }
    html_manual = displacy.render(manual, style="ent", manual=True, page=True)
    (OUT_DIR / "ner_manual.html").write_text(html_manual, encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'ner_manual.html'}")

    # --- 5. Manual dependency visualization (no model) ---------------------
    manual_dep = {
        "words": [
            {"text": "Apple", "tag": "PROPN"},
            {"text": "bought", "tag": "VERB"},
            {"text": "a", "tag": "DET"},
            {"text": "startup", "tag": "NOUN"},
            {"text": ".", "tag": "PUNCT"},
        ],
        "arcs": [
            {"start": 0, "end": 1, "label": "nsubj", "dir": "left"},
            {"start": 2, "end": 3, "label": "det",   "dir": "left"},
            {"start": 1, "end": 3, "label": "dobj",  "dir": "right"},
        ],
    }
    svg_manual = displacy.render(manual_dep, style="dep", manual=True)
    (OUT_DIR / "dep_manual.svg").write_text(svg_manual, encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'dep_manual.svg'}")

    # --- 6. Render multiple docs at once -----------------------------------
    big_texts = [
        "Paris is the capital of France.",
        "Anthropic was founded in 2021 in San Francisco.",
        "The Turkish lira weakened against the dollar.",
    ]
    docs = list(nlp.pipe(big_texts))
    html_multi = displacy.render(docs, style="ent", page=True)
    (OUT_DIR / "ner_multi.html").write_text(html_multi, encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'ner_multi.html'}")

    print("\nOpen the files in your browser. "
          "To serve interactively in a browser tab:\n"
          "  spacy.displacy.serve(doc, style='ent', port=5000)")


if __name__ == "__main__":
    main()
