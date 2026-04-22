"""
17_training_example.py — A minimal, self-contained NER training example
that creates its own synthetic data and trains a tiny model from scratch.

This is meant to illustrate the *programmatic* training loop. For real
projects, prefer the config-based workflow:
    python -m spacy init config config.cfg --lang en --pipeline ner
    python -m spacy train config.cfg --output ./out \\
        --paths.train ./train.spacy --paths.dev ./dev.spacy

Run:
    python examples/17_training_example.py
"""
from __future__ import annotations

import random
from pathlib import Path

import spacy
from spacy.language import Language
from spacy.training import Example
from spacy.tokens import DocBin


OUT_DIR = Path(__file__).resolve().parent.parent / "output"


# --- 1. Synthetic labeled data -----------------------------------------------
# Each tuple is (text, {"entities": [(start_char, end_char, label), ...]}).
TRAIN_DATA: list[tuple[str, dict]] = [
    ("I love eating apples and bananas.",           {"entities": [(14, 20, "FRUIT"), (25, 32, "FRUIT")]}),
    ("She picked a ripe mango from the tree.",      {"entities": [(18, 23, "FRUIT")]}),
    ("Kiwi and pear go well in a salad.",           {"entities": [(0, 4, "FRUIT"), (9, 13, "FRUIT")]}),
    ("The peach was sweeter than the orange.",      {"entities": [(4, 9, "FRUIT"), (31, 37, "FRUIT")]}),
    ("Strawberries are my favorite fruit.",         {"entities": [(0, 12, "FRUIT")]}),
    ("He bought grapes, plums, and apricots.",      {"entities": [(10, 16, "FRUIT"), (18, 23, "FRUIT"), (29, 37, "FRUIT")]}),
    ("Pineapple and watermelon are perfect summer fruits.",
                                                    {"entities": [(0, 9, "FRUIT"), (14, 24, "FRUIT")]}),
    ("Blueberries and raspberries grow in the garden.",
                                                    {"entities": [(0, 11, "FRUIT"), (16, 27, "FRUIT")]}),
    ("A lemon gives a zesty flavor to the cake.",   {"entities": [(2, 7, "FRUIT")]}),
    ("Figs and dates are dried fruits.",            {"entities": [(0, 4, "FRUIT"), (9, 14, "FRUIT")]}),
    ("Nobody eats cherries in the winter.",         {"entities": [(12, 20, "FRUIT")]}),
    ("Pomegranate seeds are tangy and sweet.",      {"entities": [(0, 11, "FRUIT")]}),
]

DEV_DATA: list[tuple[str, dict]] = [
    ("I think apple pie tastes better than cherry pie.",
                                                    {"entities": [(8, 13, "FRUIT"), (37, 43, "FRUIT")]}),
    ("We harvested peaches and plums yesterday.",   {"entities": [(13, 20, "FRUIT"), (25, 30, "FRUIT")]}),
    ("A bowl of strawberries with cream is delightful.",
                                                    {"entities": [(10, 22, "FRUIT")]}),
]


# --- 2. Training loop --------------------------------------------------------
def build_examples(nlp: Language, data: list[tuple[str, dict]]) -> list[Example]:
    """Turn (text, annotations) tuples into spaCy Example objects."""
    examples: list[Example] = []
    for text, ann in data:
        doc = nlp.make_doc(text)
        examples.append(Example.from_dict(doc, ann))
    return examples


def train_ner(n_iter: int = 30, random_seed: int = 42) -> Language:
    random.seed(random_seed)
    spacy.util.fix_random_seed(random_seed)

    # Blank English pipeline; add a fresh NER component.
    nlp = spacy.blank("en")
    ner = nlp.add_pipe("ner")
    ner.add_label("FRUIT")

    # Only train the NER component.
    other_pipes = [p for p in nlp.pipe_names if p != "ner"]

    train_examples = build_examples(nlp, TRAIN_DATA)

    # Initialize the model with a small representative sample.
    optimizer = nlp.initialize(lambda: train_examples)

    with nlp.disable_pipes(*other_pipes):
        for it in range(n_iter):
            random.shuffle(train_examples)
            losses: dict = {}

            # Batch the examples; compounding batch size is a common idiom.
            batches = spacy.util.minibatch(
                train_examples,
                size=spacy.util.compounding(2.0, 16.0, 1.001),
            )
            for batch in batches:
                nlp.update(batch, drop=0.25, losses=losses, sgd=optimizer)

            if it % 5 == 0 or it == n_iter - 1:
                print(f"  it={it:>3}  losses={losses}")
    return nlp


# --- 3. Evaluation -----------------------------------------------------------
def evaluate(nlp: Language, data: list[tuple[str, dict]]) -> dict:
    examples = build_examples(nlp, data)
    # Run the pipeline on the gold texts so Example has predictions.
    for ex in examples:
        ex.predicted = nlp(ex.reference.text)
    scorer = spacy.scorer.Scorer()
    results = scorer.score(examples)
    return {
        "ents_p": results.get("ents_p"),
        "ents_r": results.get("ents_r"),
        "ents_f": results.get("ents_f"),
        "ents_per_type": results.get("ents_per_type"),
    }


def main() -> None:
    print("Training tiny NER model on synthetic FRUIT data...")
    nlp = train_ner(n_iter=30)

    print("\nEvaluation on dev set:")
    metrics = evaluate(nlp, DEV_DATA)
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\nPredictions on held-out sentences:")
    for text in (
        "I bought a basket of cherries and peaches.",
        "The mango smoothie was delicious.",
        "Computers are fast and reliable.",          # no entities expected
    ):
        doc = nlp(text)
        ents = [(e.text, e.label_) for e in doc.ents]
        print(f"  {text!r:<55} -> {ents}")

    # --- 4. Save the trained pipeline --------------------------------------
    out = OUT_DIR / "fruit_ner"
    out.parent.mkdir(parents=True, exist_ok=True)
    nlp.to_disk(out)
    print(f"\nSaved trained pipeline to {out}")

    # --- 5. Also save training data as DocBin (the "real" data format) -----
    def to_docbin(nlp_, data_):
        db = DocBin()
        for text, ann in data_:
            d = nlp_.make_doc(text)
            ents = []
            for start, end, label in ann["entities"]:
                span = d.char_span(start, end, label=label,
                                   alignment_mode="contract")
                if span is not None:
                    ents.append(span)
            d.ents = ents
            db.add(d)
        return db

    train_db = to_docbin(nlp, TRAIN_DATA)
    dev_db   = to_docbin(nlp, DEV_DATA)
    train_db.to_disk(OUT_DIR / "train.spacy")
    dev_db.to_disk(OUT_DIR / "dev.spacy")
    print(f"Saved train.spacy and dev.spacy to {OUT_DIR} "
          "(use these with `python -m spacy train`).")


if __name__ == "__main__":
    main()
