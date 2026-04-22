"""
06_dependency_parsing.py — Walking the dependency tree, extracting
subject–verb–object triples, noun chunks, and related patterns.

Run:
    python examples/06_dependency_parsing.py
"""
from __future__ import annotations

import spacy
from spacy.tokens import Token


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    text = (
        "Autonomous cars shift insurance liability toward manufacturers. "
        "Google acquired DeepMind in 2014 for a reported 400 million pounds. "
        "The engineer fixed the bug that had crashed the server."
    )
    doc = nlp(text)

    # --- 1. Print each token with its head and dependency label ------------
    print(f"{'token':<14}{'dep':<12}{'head':<14}{'children'}")
    print("-" * 80)
    for tok in doc:
        children = [c.text for c in tok.children]
        print(f"{tok.text:<14}{tok.dep_:<12}{tok.head.text:<14}{children}")
    print()

    # --- 2. Explain dependency labels --------------------------------------
    print("Dependency label explanations:")
    for dep in ("nsubj", "dobj", "prep", "pobj", "amod", "det", "ROOT", "acl", "relcl"):
        print(f"  {dep:<8} -> {spacy.explain(dep)}")
    print()

    # --- 3. Subject – Verb – Object extraction -----------------------------
    def extract_svo(sent):
        """Yield (subject, verb, object) tuples from a sentence span."""
        for tok in sent:
            if tok.pos_ == "VERB" or (tok.pos_ == "AUX" and tok.dep_ == "ROOT"):
                subs = [w for w in tok.lefts  if w.dep_ in ("nsubj", "nsubjpass")]
                objs = [w for w in tok.rights if w.dep_ in ("dobj", "attr", "oprd")]
                if not objs:
                    # Pull objects out of prepositional phrases
                    for prep in [w for w in tok.rights if w.dep_ == "prep"]:
                        objs.extend([w for w in prep.rights if w.dep_ == "pobj"])
                for s in subs:
                    for o in objs:
                        yield s, tok, o

    print("Subject–Verb–Object triples:")
    for sent in doc.sents:
        for s, v, o in extract_svo(sent):
            print(f"  ({s.text}, {v.lemma_}, {o.text})")
    print()

    # --- 4. Noun chunks -----------------------------------------------------
    print("Noun chunks:")
    for nc in doc.noun_chunks:
        print(f"  {nc.text!r:<35} root={nc.root.text!r} root_dep={nc.root.dep_} "
              f"root_head={nc.root.head.text!r}")
    print()

    # --- 5. Subtree traversal ----------------------------------------------
    # Get the full subtree under the first verb.
    verb = next((t for t in doc if t.pos_ == "VERB"), None)
    if verb is not None:
        subtree = list(verb.subtree)
        print(f"Subtree of first verb ({verb.text!r}):")
        print("  ", " ".join(t.text for t in subtree))
    print()

    # --- 6. Find the root of each sentence ---------------------------------
    print("Sentence roots:")
    for sent in doc.sents:
        print(f"  {sent.text!r:<80} root={sent.root.text} ({sent.root.pos_})")
    print()

    # --- 7. Relative clauses -----------------------------------------------
    print("Relative-clause modifiers:")
    for tok in doc:
        if tok.dep_ == "relcl":
            head = tok.head
            clause = " ".join(t.text for t in tok.subtree)
            print(f"  '{head.text}'  <-- relcl  '{clause}'")
    print()

    # --- 8. Token-distance helpers -----------------------------------------
    def path_to_root(tok: Token):
        steps = [tok]
        while steps[-1].head is not steps[-1]:
            steps.append(steps[-1].head)
        return steps

    sample = doc[2]
    print(f"Path from {sample.text!r} to root:")
    print("  " + " -> ".join(f"{t.text}({t.dep_})" for t in path_to_root(sample)))


if __name__ == "__main__":
    main()
