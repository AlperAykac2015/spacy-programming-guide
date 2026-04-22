"""
16_pipe_processing.py — Efficient batch processing with nlp.pipe,
as_tuples, disable, and n_process.

Run:
    python examples/16_pipe_processing.py
"""
from __future__ import annotations

import time
import spacy


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - t0) * 1000


def main() -> None:
    nlp = spacy.load("en_core_web_sm")

    # Generate a synthetic corpus.
    base = [
        "Apple released a new product this quarter.",
        "The cat sat on the mat.",
        "Scientists discovered a new exoplanet.",
        "The economy is expected to slow down.",
        "Turkish is an agglutinative language.",
    ]
    corpus = [s for _ in range(200) for s in base]  # 1000 short docs
    print(f"Corpus size: {len(corpus)} documents\n")

    # --- 1. Naive loop (slow) ----------------------------------------------
    def naive():
        return [nlp(t) for t in corpus]

    _, t_naive = timed(naive)
    print(f"Naive   nlp(t) loop:        {t_naive:8.1f} ms")

    # --- 2. nlp.pipe -------------------------------------------------------
    def with_pipe():
        return list(nlp.pipe(corpus, batch_size=50))

    _, t_pipe = timed(with_pipe)
    print(f"nlp.pipe batched:          {t_pipe:8.1f} ms  "
          f"(speedup vs naive: {t_naive / t_pipe:.2f}x)")

    # --- 3. Disabling unused components -----------------------------------
    def pipe_disabled():
        return list(nlp.pipe(corpus, batch_size=50,
                             disable=["parser", "ner", "attribute_ruler",
                                      "lemmatizer"]))

    _, t_disabled = timed(pipe_disabled)
    print(f"nlp.pipe + disable parser+NER+lemma: {t_disabled:8.1f} ms  "
          f"(speedup: {t_naive / t_disabled:.2f}x)")

    # --- 4. select_pipes context manager ----------------------------------
    def with_select_pipes():
        with nlp.select_pipes(disable=["parser", "ner"]):
            return list(nlp.pipe(corpus, batch_size=50))
    _, t_sel = timed(with_select_pipes)
    print(f"select_pipes(disable):     {t_sel:8.1f} ms")

    # --- 5. as_tuples=True: attach metadata -------------------------------
    pairs = [(t, {"id": i, "source": "synthetic"}) for i, t in enumerate(corpus[:5])]
    print("\nas_tuples=True:")
    for doc, meta in nlp.pipe(pairs, as_tuples=True):
        print(f"  [{meta['id']:>3}] len={len(doc):>3}  first_ent="
              f"{doc.ents[0].text if doc.ents else '-'}")

    # --- 6. Multi-process (Unix/macOS) -----------------------------------
    # On macOS (your platform) this uses fork; set n_process conservatively.
    # We only run this in a small demo to avoid long startup in scripts.
    #
    # Try 2 processes on a tiny subset.
    small = corpus[:200]

    def with_processes():
        return list(nlp.pipe(small, n_process=2, batch_size=25))

    try:
        _, t_mp = timed(with_processes)
        print(f"\nn_process=2 on 200 docs:   {t_mp:8.1f} ms")
    except Exception as exc:
        print(f"\nMulti-process run skipped: {exc}")

    # --- 7. Streaming -----------------------------------------------------
    # nlp.pipe accepts any iterable, so memory is bounded when you feed a
    # generator and consume lazily.
    def stream_texts():
        for _ in range(3):
            for t in base:
                yield t

    print("\nStreaming with a generator:")
    for i, doc in enumerate(nlp.pipe(stream_texts(), batch_size=5)):
        if i < 3:
            print(f"  {i:>2} {doc.text!r}")


if __name__ == "__main__":
    main()
