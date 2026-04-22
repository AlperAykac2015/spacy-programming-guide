"""
11_entity_ruler.py — Adding deterministic entity rules to the pipeline.

EntityRuler is the right tool when you want rules and the trained NER
model to work together. Patterns can be literal strings or token-attribute
dicts (same format as Matcher patterns), and they can be saved/loaded
as JSONL.

Run:
    python examples/11_entity_ruler.py
"""
from __future__ import annotations

import json
from pathlib import Path
import spacy


PATTERNS_PATH = Path(__file__).resolve().parent.parent / "data" / "patterns.jsonl"


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    # Place the EntityRuler BEFORE the NER so its spans win over model ents.
    # Use overwrite_ents=True to replace model entities that conflict.
    ruler = nlp.add_pipe(
        "entity_ruler",
        before="ner",
        config={"overwrite_ents": True, "validate": True},
    )

    # --- 1. Literal-string patterns ----------------------------------------
    literal_patterns = [
        {"label": "ORG", "pattern": "Anthropic"},
        {"label": "ORG", "pattern": "Claude Code"},
        {"label": "LANG", "pattern": "Python"},
        {"label": "LANG", "pattern": "Rust"},
        {"label": "LANG", "pattern": "Turkish"},
    ]

    # --- 2. Token-pattern rules (same syntax as Matcher) -------------------
    token_patterns = [
        # "Claude 4.7", "Claude Opus 4.7"
        {"label": "MODEL",
         "pattern": [{"LOWER": "claude"},
                     {"LOWER": {"IN": ["opus", "sonnet", "haiku"]}, "OP": "?"},
                     {"TEXT": {"REGEX": r"^\d+(\.\d+)?$"}}]},
        # Version strings like v1.2.3
        {"label": "VERSION",
         "pattern": [{"TEXT": {"REGEX": r"^v\d+(\.\d+){1,2}$"}}]},
        # USD amounts
        {"label": "MONEY",
         "pattern": [{"ORTH": "$"},
                     {"TEXT": {"REGEX": r"^\d{1,3}(,\d{3})*(\.\d+)?$"}}]},
    ]

    ruler.add_patterns(literal_patterns + token_patterns)

    # --- 3. Try it out ------------------------------------------------------
    text = (
        "I used Claude Opus 4.7 to rewrite a Python module for my Turkish NLP "
        "project, then deployed with Claude Code v1.2.3 on a $1,299.99 laptop. "
        "Anthropic released the update yesterday."
    )
    doc = nlp(text)
    print("Entities:")
    for ent in doc.ents:
        print(f"  {ent.text:<25} {ent.label_}")
    print()

    # --- 4. Save patterns to JSONL and reload ------------------------------
    print(f"Saving patterns to {PATTERNS_PATH} ...")
    PATTERNS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PATTERNS_PATH.open("w", encoding="utf-8") as f:
        for pat in ruler.patterns:
            f.write(json.dumps(pat, ensure_ascii=False) + "\n")
    print(f"Wrote {len(ruler.patterns)} pattern(s).")

    # Round-trip: fresh pipeline, load patterns from disk.
    nlp2 = spacy.load("en_core_web_sm")
    ruler2 = nlp2.add_pipe("entity_ruler", before="ner",
                           config={"overwrite_ents": True})
    with PATTERNS_PATH.open("r", encoding="utf-8") as f:
        ruler2.add_patterns([json.loads(line) for line in f if line.strip()])
    doc2 = nlp2(text)
    print("Round-trip test — entities match:",
          [(e.text, e.label_) for e in doc.ents] ==
          [(e.text, e.label_) for e in doc2.ents])
    print()

    # --- 5. IDs on patterns (useful for knowledge-base linking) ------------
    nlp3 = spacy.load("en_core_web_sm")
    ruler3 = nlp3.add_pipe("entity_ruler", before="ner",
                           config={"overwrite_ents": True})
    ruler3.add_patterns([
        {"label": "ORG", "pattern": "Apple", "id": "apple-computer"},
        {"label": "ORG", "pattern": "Apple Inc.", "id": "apple-computer"},
        {"label": "FRUIT", "pattern": "apple"},  # lowercase
    ])
    doc3 = nlp3("Apple Inc. released a new MacBook. I ate an apple.")
    for ent in doc3.ents:
        kb_id = ent.ent_id_ or "-"
        print(f"  {ent.text!r:<15} {ent.label_:<6} kb_id={kb_id}")


if __name__ == "__main__":
    main()
