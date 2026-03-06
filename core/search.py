"""
core/search.py – Retrieval logic: given a query embedding, search the
FAISS / NumPy vector store for top-K similar documents and return
enriched result snippets.

Design notes:
─────────────
• The function is kept *stateless* – it accepts a VectorStore and a
  MetadataStore as arguments so callers can inject test doubles.
• Returned results include `doc_id`, `score`, `snippet` (cleaned text
  preview), and `newsgroup` label so the API layer can pass them
  through without further DB look-ups.
• We deliberately return the *cleaned* snippet rather than the raw text
  so the user sees the same text that was embedded (no surprise
  headers / signatures).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np

from core.vector_store import MetadataStore, VectorStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default hyper-parameter
# ---------------------------------------------------------------------------
DEFAULT_TOP_K: int = 10


def search_documents(
    query_vec: np.ndarray,
    vector_store: VectorStore,
    metadata_store: MetadataStore,
    top_k: int = DEFAULT_TOP_K,
) -> List[Dict[str, Any]]:
    """Retrieve top-K documents most similar to `query_vec`.

    Returns a list of dicts like::

        {
            "doc_id": 42,
            "score": 0.87,
            "snippet": "Some newsgroup text ...",
            "newsgroup": "sci.space"
        }

    The list is ordered by descending similarity.
    """
    hits = vector_store.search(query_vec, top_k=top_k)

    # Batch-fetch metadata for all hit IDs.
    doc_ids = [doc_id for doc_id, _ in hits]
    meta_map = {m["doc_id"]: m for m in metadata_store.get_many(doc_ids)}

    results: List[Dict[str, Any]] = []
    for doc_id, score in hits:
        meta = meta_map.get(doc_id, {})
        results.append(
            {
                "doc_id": doc_id,
                "score": round(float(score), 4),
                "snippet": meta.get("cleaned_snippet", ""),
                "newsgroup": meta.get("newsgroup", ""),
            }
        )

    if results:
        logger.debug(
            "search_documents: top_k=%d  returned=%d  best_score=%.4f  worst_score=%.4f",
            top_k, len(results), results[0]["score"], results[-1]["score"],
        )
    else:
        logger.warning("search_documents: no results found (index empty?)")

    return results
