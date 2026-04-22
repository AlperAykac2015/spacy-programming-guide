"""
download_models.py
==================
Installs spaCy (if missing) and downloads commonly-used pretrained models.

Usage
-----
    python download_models.py                    # installs spacy + en_core_web_sm
    python download_models.py --all              # also md, lg, multilingual NER
    python download_models.py --models en_core_web_md xx_ent_wiki_sm
    python download_models.py --turkish          # installs Turkish tokenizer assets

Tested with Python 3.13.7. spaCy 3.7+ is required for Py 3.13.

The script is idempotent: models already installed are detected and skipped.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import subprocess
import sys
from typing import Iterable


# -----------------------------------------------------------------------------
# Model catalogue
# -----------------------------------------------------------------------------

# Sizes are approximate; update as new spaCy versions ship.
MODELS: dict[str, dict[str, str]] = {
    "en_core_web_sm": {
        "size": "~12 MB",
        "description": "English small: tagger, parser, NER. No vectors.",
    },
    "en_core_web_md": {
        "size": "~40 MB",
        "description": "English medium: includes 300-d static word vectors.",
    },
    "en_core_web_lg": {
        "size": "~560 MB",
        "description": "English large: full-sized vectors.",
    },
    "en_core_web_trf": {
        "size": "~440 MB",
        "description": "English transformer-based pipeline (roberta-base). Highest accuracy.",
    },
    "xx_ent_wiki_sm": {
        "size": "~11 MB",
        "description": "Multilingual NER (PER/LOC/ORG/MISC). Works for Turkish, German, etc.",
    },
    "xx_sent_ud_sm": {
        "size": "~4 MB",
        "description": "Multilingual sentence segmenter.",
    },
}

DEFAULT_MODELS = ["en_core_web_sm"]
ALL_MODELS = ["en_core_web_sm", "en_core_web_md", "xx_ent_wiki_sm", "xx_sent_ud_sm"]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _run(cmd: list[str]) -> int:
    """Run a subprocess, stream output, return return code."""
    print(f"\n$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def _is_installed(pkg: str) -> bool:
    """Return True if an importable package/module exists."""
    return importlib.util.find_spec(pkg) is not None


def ensure_spacy() -> None:
    """Install spaCy if not already available."""
    if _is_installed("spacy"):
        import spacy  # noqa: F401  (just to read the version)
        print(f"[ok] spaCy already installed (version {spacy.__version__}).")
        return

    print("[info] spaCy not found — installing...")
    rc = _run([sys.executable, "-m", "pip", "install", "-U", "spacy"])
    if rc != 0:
        sys.exit("[error] Failed to install spaCy. See pip output above.")
    # Re-check
    importlib.invalidate_caches()
    if not _is_installed("spacy"):
        sys.exit("[error] spaCy still not importable after install.")
    import spacy
    print(f"[ok] Installed spaCy {spacy.__version__}.")


def ensure_extras(extras: Iterable[str]) -> None:
    """Optionally install useful companion packages."""
    wanted = [e for e in extras if not _is_installed(e.replace("-", "_"))]
    if not wanted:
        return
    print(f"[info] Installing extra packages: {', '.join(wanted)}")
    _run([sys.executable, "-m", "pip", "install", *wanted])


def model_installed(name: str) -> bool:
    """Check whether a spaCy model package is importable."""
    return importlib.util.find_spec(name) is not None


def download_model(name: str) -> None:
    """Download a spaCy model using the official CLI."""
    if model_installed(name):
        print(f"[ok] Model '{name}' already installed — skipping.")
        return
    meta = MODELS.get(name, {})
    size = meta.get("size", "?")
    desc = meta.get("description", "")
    print(f"[info] Downloading {name} ({size}) — {desc}")
    rc = _run([sys.executable, "-m", "spacy", "download", name])
    if rc != 0:
        print(f"[warn] Failed to download '{name}' (rc={rc}). "
              f"This may be a model that doesn't exist for your spaCy version.")


def validate_installation() -> None:
    """Load each installed model once to confirm it works."""
    import spacy
    print("\n[validate] Confirming installed pipelines load correctly...")
    for name in MODELS:
        if model_installed(name):
            try:
                nlp = spacy.load(name)
                pipes = ", ".join(nlp.pipe_names) or "(no components)"
                print(f"  ✓ {name:25} lang={nlp.lang}  pipes=[{pipes}]")
            except Exception as exc:  # pragma: no cover
                print(f"  ✗ {name:25} FAILED: {exc}")


def list_catalogue() -> None:
    print("Available models:")
    for name, meta in MODELS.items():
        marker = "✓" if model_installed(name) else " "
        print(f"  [{marker}] {name:25} {meta['size']:10} {meta['description']}")


# -----------------------------------------------------------------------------
# Turkish-specific helpers
# -----------------------------------------------------------------------------

def setup_turkish() -> None:
    """
    Turkish has no official tr_core_news_* model as of 2026.
    What we CAN do:
      - verify that spaCy's blank Turkish tokenizer loads,
      - install the multilingual NER model (xx_ent_wiki_sm),
      - recommend Stanza for full Turkish pipeline support.
    """
    import spacy
    print("\n[turkish] Setting up Turkish NLP support...")
    try:
        nlp_tr = spacy.blank("tr")
        sample = "Merhaba dünya! Bugün İstanbul'dayım."
        toks = [t.text for t in nlp_tr(sample)]
        print(f"  ✓ Turkish blank tokenizer OK: {toks}")
    except Exception as exc:
        print(f"  ✗ Turkish blank tokenizer failed: {exc}")

    # Multilingual NER covers Turkish
    download_model("xx_ent_wiki_sm")

    print(
        "\n  NOTE: spaCy ships no full Turkish pipeline. For POS, lemma,\n"
        "        and dependency parsing in Turkish, use Stanza:\n"
        "            pip install stanza\n"
        "            python -c \"import stanza; stanza.download('tr')\"\n"
        "        The example examples/18_turkish_nlp.py shows a hybrid setup.\n"
    )


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Install spaCy and download pretrained models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--models",
        nargs="*",
        default=None,
        metavar="MODEL",
        help="Specific model names to download.",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help=f"Download the standard set: {', '.join(ALL_MODELS)}",
    )
    p.add_argument(
        "--turkish",
        action="store_true",
        help="Run the Turkish NLP setup (blank tokenizer check + multilingual NER).",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List the model catalogue and whether each is installed.",
    )
    p.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip the post-install validation step.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    ensure_spacy()

    if args.list:
        list_catalogue()
        return

    if args.models:
        targets = args.models
    elif args.all:
        targets = ALL_MODELS
    else:
        targets = DEFAULT_MODELS

    print(f"\n[plan] Will attempt to install: {', '.join(targets)}")
    for model in targets:
        download_model(model)

    if args.turkish:
        setup_turkish()

    if not args.no_validate:
        validate_installation()

    print("\n[done] Setup complete. Try:\n"
          "    python examples/01_basics.py")


if __name__ == "__main__":
    main()
