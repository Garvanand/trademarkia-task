"""
core/vector_store.py – FAISS-based approximate nearest-neighbour index with
SQLite metadata persistence.

Architecture decisions:
───────────────────────
1. **FAISS IndexFlatIP (inner-product)**:
   Because we L2-normalise all embeddings at encoding time, inner-product
   (IP) is equivalent to cosine similarity.  `IndexFlatIP` gives exact
   results (no quantisation error) and is fast enough for ~20 k documents
   on a laptop.  For larger corpora we would swap in `IndexIVFFlat` or
   `IndexHNSWFlat` without changing the API.

2. **Fallback to brute-force NumPy**:
   If `faiss-cpu` fails to install (e.g., on certain ARM chips or older
   Python builds), we provide a pure-NumPy fallback that computes cosine
   similarity via matrix multiply on normalised vectors.  The fallback is
   feature-complete but ~10× slower for large indices.

3. **SQLite for metadata**:
   We store `(doc_id, original_text_snippet, cleaned_text_snippet,
   newsgroup_label, cluster_distribution_json)` in SQLite.  SQLite is
   zero-config, file-based, and ships with Python – perfect for a
   lightweight, single-machine deployment.  The table is indexed on
   `doc_id` for O(1) look-ups when returning search results.

4. **Persistence**:
   The FAISS index is written / read with `faiss.write_index` /
   `faiss.read_index`.  The NumPy fallback stores the raw matrix as
   `.npy`.  Both are in `data/`.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Try to import FAISS; fall back gracefully.
# ---------------------------------------------------------------------------
try:
    import faiss

    FAISS_AVAILABLE = True
    logger.debug("faiss-cpu detected – using FAISS for ANN.")
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning(
        "faiss-cpu not installed – falling back to brute-force NumPy search. "
        "Install faiss-cpu for faster retrieval:  pip install faiss-cpu"
    )

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = Path("data")
DEFAULT_INDEX_PATH = DEFAULT_DATA_DIR / "faiss.index"
DEFAULT_FALLBACK_PATH = DEFAULT_DATA_DIR / "embeddings_index.npy"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "metadata.db"


# ═══════════════════════════════════════════════════════════════════════════
# SQLite metadata store
# ═══════════════════════════════════════════════════════════════════════════

class MetadataStore:
    """Lightweight SQLite store for document metadata.

    Schema:
      doc_id             INTEGER PRIMARY KEY
      original_snippet   TEXT      – first 500 chars of raw text
      cleaned_snippet    TEXT      – first 500 chars of cleaned text
      newsgroup          TEXT      – ground-truth label
      cluster_dist       TEXT      – JSON array of per-cluster probabilities
    """

    _SNIPPET_LEN = 500

    def __init__(self, db_path: Union[str, Path] = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")  # safe concurrent reads
        self._create_table()

    def _create_table(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id           INTEGER PRIMARY KEY,
                original_snippet TEXT,
                cleaned_snippet  TEXT,
                newsgroup        TEXT,
                cluster_dist     TEXT
            )
        """)
        self._conn.commit()

    # -- Insert / Bulk insert ------------------------------------------------

    def upsert(
        self,
        doc_id: int,
        original_text: str,
        cleaned_text: str,
        newsgroup: str,
        cluster_dist: Optional[List[float]] = None,
    ) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO documents
               (doc_id, original_snippet, cleaned_snippet, newsgroup, cluster_dist)
               VALUES (?, ?, ?, ?, ?)""",
            (
                doc_id,
                original_text[: self._SNIPPET_LEN],
                cleaned_text[: self._SNIPPET_LEN],
                newsgroup,
                json.dumps(cluster_dist) if cluster_dist else None,
            ),
        )

    def bulk_upsert(
        self,
        records: List[Tuple[int, str, str, str, Optional[List[float]]]],
        commit: bool = True,
    ) -> None:
        """Insert many records efficiently.

        Each record: (doc_id, original_text, cleaned_text, newsgroup, cluster_dist).
        """
        rows = [
            (
                r[0],
                r[1][: self._SNIPPET_LEN],
                r[2][: self._SNIPPET_LEN],
                r[3],
                json.dumps(r[4]) if r[4] else None,
            )
            for r in records
        ]
        self._conn.executemany(
            """INSERT OR REPLACE INTO documents
               (doc_id, original_snippet, cleaned_snippet, newsgroup, cluster_dist)
               VALUES (?, ?, ?, ?, ?)""",
            rows,
        )
        if commit:
            self._conn.commit()

    # -- Query ---------------------------------------------------------------

    def get(self, doc_id: int) -> Optional[Dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_dict(row)

    def get_many(self, doc_ids: List[int]) -> List[Dict[str, Any]]:
        placeholders = ",".join("?" for _ in doc_ids)
        cur = self._conn.execute(
            f"SELECT * FROM documents WHERE doc_id IN ({placeholders})", doc_ids
        )
        return [self._row_to_dict(r) for r in cur.fetchall()]

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    # -- Helpers -------------------------------------------------------------

    @staticmethod
    def _row_to_dict(row) -> Dict[str, Any]:
        return {
            "doc_id": row[0],
            "original_snippet": row[1],
            "cleaned_snippet": row[2],
            "newsgroup": row[3],
            "cluster_dist": json.loads(row[4]) if row[4] else None,
        }

    def close(self) -> None:
        self._conn.close()


# ═══════════════════════════════════════════════════════════════════════════
# Vector index (FAISS or NumPy fallback)
# ═══════════════════════════════════════════════════════════════════════════

class VectorStore:
    """Unified API for vector similarity search.

    Supports:
      • FAISS IndexFlatIP  (preferred)
      • brute-force NumPy  (fallback)
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self._index = None  # FAISS index object (if available)
        self._matrix: Optional[np.ndarray] = None  # fallback matrix
        self._use_faiss = FAISS_AVAILABLE
        self._n = 0

    # -- Build ---------------------------------------------------------------

    def build(self, embeddings: np.ndarray) -> None:
        """Build the index from an (N, dim) float32 matrix.

        Embeddings MUST be L2-normalised so that inner-product == cosine sim.
        """
        assert embeddings.ndim == 2 and embeddings.shape[1] == self.dim
        self._n = embeddings.shape[0]
        if self._use_faiss:
            self._index = faiss.IndexFlatIP(self.dim)
            self._index.add(embeddings)
            logger.info("Built FAISS IndexFlatIP with %d vectors.", self._n)
        else:
            self._matrix = embeddings.copy()
            logger.info("Built NumPy brute-force index with %d vectors.", self._n)

    # -- Search --------------------------------------------------------------

    def search(self, query_vec: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return list of (doc_id, score) sorted by descending similarity.

        `query_vec` shape: (dim,) – must be L2-normalised.
        """
        query_vec = query_vec.reshape(1, -1).astype(np.float32)
        if self._use_faiss and self._index is not None:
            scores, ids = self._index.search(query_vec, top_k)
            results = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        else:
            # Brute-force cosine similarity via matrix multiply (vectors normalised).
            sims = (self._matrix @ query_vec.T).flatten()
            top_idx = np.argsort(sims)[::-1][:top_k]
            results = [(int(i), float(sims[i])) for i in top_idx]
        return results

    # -- Persistence ---------------------------------------------------------

    def save(
        self,
        index_path: Union[str, Path] = DEFAULT_INDEX_PATH,
        fallback_path: Union[str, Path] = DEFAULT_FALLBACK_PATH,
    ) -> None:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        if self._use_faiss and self._index is not None:
            faiss.write_index(self._index, str(index_path))
            logger.info("FAISS index saved to %s", index_path)
        elif self._matrix is not None:
            np.save(str(fallback_path), self._matrix)
            logger.info("NumPy index saved to %s", fallback_path)

    def load(
        self,
        index_path: Union[str, Path] = DEFAULT_INDEX_PATH,
        fallback_path: Union[str, Path] = DEFAULT_FALLBACK_PATH,
    ) -> None:
        if self._use_faiss and Path(index_path).exists():
            self._index = faiss.read_index(str(index_path))
            self._n = self._index.ntotal
            logger.info("Loaded FAISS index (%d vectors) from %s", self._n, index_path)
        elif Path(fallback_path).exists():
            self._matrix = np.load(str(fallback_path)).astype(np.float32)
            self._n = self._matrix.shape[0]
            self._use_faiss = False
            logger.info("Loaded NumPy index (%d vectors) from %s", self._n, fallback_path)
        else:
            raise FileNotFoundError(
                f"No index found at {index_path} or {fallback_path}.  "
                "Run scripts/build_index.py first."
            )

    @property
    def size(self) -> int:
        return self._n
