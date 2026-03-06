#!/usr/bin/env python3
"""
scripts/prepare_data.py – Parse the *local* 20 Newsgroups dataset and
produce a cleaned JSONL corpus at ``data/corpus.jsonl``.

Data source:
  The 20 Newsgroups dataset is expected to already exist on disk as an
  extracted directory tree.  **No download is attempted.**  This avoids
  the Python 3.10+ ``TarFile.extraction_filter`` incompatibility that
  breaks ``sklearn.datasets.fetch_20newsgroups``.

  Expected layout::

      20_newsgroups/
        alt.atheism/
          <numeric-filename>
          ...
        comp.graphics/
          ...
        ...
        talk.religion.misc/
          ...

  Each sub-folder is a newsgroup category; each file inside it is a
  single Usenet post encoded as Latin-1 (the original encoding used
  by the UCI archive).

Why remove headers and footers?
  The dataset's Usenet messages include ``From:``, ``Subject:``,
  ``Organization:``, and long signature blocks.  These metadata lines
  introduce information leakage (the sender's organisation often
  correlates with the newsgroup) and noise (signature ASCII art).  Our
  preprocessing pipeline (``core/preprocessing.py``) strips them so
  that embeddings capture *content-level* semantics only.

Output: ``data/corpus.jsonl`` – one JSON object per line::

    {
      "id": 0,
      "doc_id": 0,
      "newsgroup": "sci.space",
      "category": "sci.space",
      "raw": "...",
      "cleaned": "...",
      "text": "..."
    }

  * ``id`` / ``doc_id`` are identical (kept for backward compatibility
    with ``scripts/build_index.py`` which reads ``id``).
  * ``newsgroup`` / ``category`` are identical (same reason).
  * ``raw`` is the original file content.
  * ``cleaned`` / ``text`` are identical – the output of our cleaning
    pipeline.

Usage::

    python scripts/prepare_data.py                         # default path
    python scripts/prepare_data.py --dataset_path 20_newsgroups
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Allow running from repo root:  python scripts/prepare_data.py
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.preprocessing import clean_document

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("data")
OUTPUT_PATH = OUTPUT_DIR / "corpus.jsonl"

# The original UCI 20 Newsgroups files are encoded as Latin-1.
# We try Latin-1 first; if a file somehow uses UTF-8 we fall back.
_ENCODINGS = ("latin-1", "utf-8", "cp1252")


# ═══════════════════════════════════════════════════════════════════════════
# Core loader – works entirely offline
# ═══════════════════════════════════════════════════════════════════════════

def load_local_newsgroups(dataset_path: str) -> List[Dict]:
    """Read every document from the local 20 Newsgroups directory tree.

    Parameters
    ----------
    dataset_path : str
        Path to the extracted ``20_newsgroups/`` folder.

    Returns
    -------
    list[dict]
        Each dict has keys ``doc_id`` (int), ``category`` (str),
        ``raw_text`` (str).

    Raises
    ------
    FileNotFoundError
        If *dataset_path* does not exist or contains no category folders.
    """
    root = Path(dataset_path)

    # ── Validate ----------------------------------------------------------
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {root.resolve()}\n"
            f"Please extract the 20 Newsgroups archive so that category "
            f"sub-folders (e.g. 'alt.atheism/', 'sci.space/') are directly "
            f"inside '{root}'."
        )

    # Collect category directories (skip hidden files / non-dirs).
    category_dirs = sorted(
        [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )
    if not category_dirs:
        raise FileNotFoundError(
            f"No category sub-folders found inside {root.resolve()}.  "
            f"Expected folders like 'alt.atheism/', 'comp.graphics/', …"
        )

    logger.info("Found %d categories in %s", len(category_dirs), root)

    documents: List[Dict] = []
    doc_id = 0

    for cat_dir in category_dirs:
        category = cat_dir.name
        logger.info("Processing category: %s", category)

        # Sort files for deterministic ordering across runs.
        files = sorted(cat_dir.iterdir())

        for fpath in files:
            if not fpath.is_file():
                continue

            # Try multiple encodings; the dataset is predominantly Latin-1.
            raw_text = None
            for enc in _ENCODINGS:
                try:
                    raw_text = fpath.read_text(encoding=enc)
                    break
                except (UnicodeDecodeError, ValueError):
                    continue

            if raw_text is None:
                logger.warning("Skipping unreadable file: %s", fpath)
                continue

            documents.append(
                {
                    "doc_id": doc_id,
                    "category": category,
                    "raw_text": raw_text,
                }
            )
            doc_id += 1

            # Progress log every 1 000 documents.
            if doc_id % 1000 == 0:
                logger.info("Processed %d documents …", doc_id)

    logger.info(
        "Loaded %d documents across %d categories.", len(documents), len(category_dirs)
    )
    return documents


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    # ── CLI arguments -----------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Parse the local 20 Newsgroups dataset into data/corpus.jsonl"
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="20_newsgroups",
        help="Path to the extracted 20_newsgroups/ directory (default: 20_newsgroups)",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load from local directory ─────────────────────────────────────
    documents = load_local_newsgroups(args.dataset_path)

    # ── Clean and write JSONL ─────────────────────────────────────────
    logger.info("Cleaning documents and writing to %s …", OUTPUT_PATH)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for doc in documents:
            cleaned = clean_document(doc["raw_text"])
            record = {
                # Primary keys requested by the user
                "doc_id": doc["doc_id"],
                "category": doc["category"],
                "text": cleaned,
                # Backward-compatible keys consumed by scripts/build_index.py
                "id": doc["doc_id"],
                "newsgroup": doc["category"],
                "raw": doc["raw_text"],
                "cleaned": cleaned,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Wrote %d records to %s", len(documents), OUTPUT_PATH)


if __name__ == "__main__":
    main()
