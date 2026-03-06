"""
core/cache.py – Semantic cache with cluster-bucketed look-up.

This module implements a *semantic* cache that avoids redundant search
computation for queries that are semantically similar to ones already seen.

┌─────────────────────────── Architecture ─────────────────────────────┐
│                                                                      │
│  1.  embed(query) → q_vec                                            │
│  2.  dominant_cluster = argmax(cosine(q_vec, centroids))             │
│  3.  Look up cached entries whose dominant_cluster matches.          │
│  4.  Within that bucket, find the nearest cached embedding by        │
│      cosine similarity (via a per-cluster FAISS index or NumPy).     │
│  5.  If best_similarity ≥ CACHE_SIM_THRESH → **cache hit**.          │
│      Return the stored result, increment hit_count.                  │
│  6.  Else → **cache miss**.                                          │
│      Run full retrieval, store result + embedding in cache, return.  │
│                                                                      │
│  Cluster-bucketing keeps the per-lookup search space small as the    │
│  cache grows.  Instead of scanning *all* cached embeddings we only   │
│  scan those in the same dominant cluster (≈ 1/K of all entries).     │
└──────────────────────────────────────────────────────────────────────┘

Persistence:
  • SQLite database at `data/cache.db` with columns:
    (id, query_text, query_embedding_blob, result_json,
     dominant_cluster, timestamp, hit_count).
  • A per-cluster FAISS IndexFlatIP (or NumPy matrix) is rebuilt from
    rows at startup, so the cache survives restarts.

CACHE_SIM_THRESH discussion:
  • 0.95 – very strict; almost only near-duplicate queries hit.
  • 0.90 – balanced; semantically equivalent paraphrases hit.
  • 0.85 – aggressive; loosely related queries may hit.
  We default to 0.90 based on typical all-MiniLM-L6-v2 similarity
  distributions; the `experiments/tune_cache.py` script lets you sweep.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Try FAISS
# ---------------------------------------------------------------------------
try:
    import faiss
    _FAISS = True
except ImportError:
    _FAISS = False

# ---------------------------------------------------------------------------
# Tunable hyper-parameter
# ---------------------------------------------------------------------------
CACHE_SIM_THRESH: float = 0.90

# ---------------------------------------------------------------------------
# Pure helpers (unit-testable)
# ---------------------------------------------------------------------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors.

    Both vectors should ideally be L2-normalised already (which our
    embedding model guarantees), in which case this is just the dot product.
    We include the denominator for safety.
    """
    dot = float(np.dot(a, b))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
    return dot / denom


def _vec_to_blob(vec: np.ndarray) -> bytes:
    """Serialise a float32 vector to bytes for SQLite BLOB storage."""
    return vec.astype(np.float32).tobytes()


def _blob_to_vec(blob: bytes, dim: int) -> np.ndarray:
    """Deserialise bytes back to a float32 vector."""
    return np.frombuffer(blob, dtype=np.float32).copy()


# ═══════════════════════════════════════════════════════════════════════════
# Semantic Cache
# ═══════════════════════════════════════════════════════════════════════════

class SemanticCache:
    """Cluster-bucketed semantic cache backed by SQLite + per-cluster FAISS.

    Parameters
    ----------
    db_path : path to the cache SQLite database.
    n_clusters : total cluster count (from GMM).
    dim : embedding dimensionality.
    sim_thresh : cosine-similarity threshold for a cache hit.
    """

    def __init__(
        self,
        db_path: str | Path = "data/cache.db",
        n_clusters: int = 20,
        dim: int = 384,
        sim_thresh: float = CACHE_SIM_THRESH,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.n_clusters = n_clusters
        self.dim = dim
        self.sim_thresh = sim_thresh

        # Global hit / miss counters (survive flush via DB; also held in-memory).
        self._hits: int = 0
        self._misses: int = 0
        self._sim_sum: float = 0.0  # running sum of hit similarities

        # Per-cluster buckets: cluster_id -> list of (row_id, embedding)
        # Rebuilt from DB at construction time.
        self._buckets: Dict[int, List[Tuple[int, np.ndarray]]] = {
            c: [] for c in range(n_clusters)
        }

        # Per-cluster FAISS indices (rebuilt lazily).
        self._faiss_indices: Dict[int, Any] = {}

        # SQLite connection
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()
        self._load_from_db()

    # -- Schema --------------------------------------------------------------

    def _create_tables(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS cache_entries (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text        TEXT NOT NULL,
                query_embedding   BLOB NOT NULL,
                result_json       TEXT NOT NULL,
                dominant_cluster  INTEGER NOT NULL,
                timestamp         REAL NOT NULL,
                hit_count         INTEGER DEFAULT 0
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS cache_stats (
                key   TEXT PRIMARY KEY,
                value INTEGER DEFAULT 0
            )
        """)
        # Initialise stats rows if absent.
        self._conn.execute(
            "INSERT OR IGNORE INTO cache_stats (key, value) VALUES ('hits', 0)"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO cache_stats (key, value) VALUES ('misses', 0)"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO cache_stats (key, value) VALUES ('sim_sum', 0)"
        )
        self._conn.commit()

    # -- Bootstrap in-memory structures from DB rows -------------------------

    def _load_from_db(self) -> None:
        """Rebuild per-cluster buckets and counters from persisted rows."""
        cur = self._conn.execute(
            "SELECT id, query_embedding, dominant_cluster FROM cache_entries"
        )
        for row_id, blob, cluster in cur.fetchall():
            vec = _blob_to_vec(blob, self.dim)
            bucket = cluster if 0 <= cluster < self.n_clusters else 0
            self._buckets[bucket].append((row_id, vec))

        # Load counters
        row = self._conn.execute(
            "SELECT value FROM cache_stats WHERE key='hits'"
        ).fetchone()
        self._hits = row[0] if row else 0
        row = self._conn.execute(
            "SELECT value FROM cache_stats WHERE key='misses'"
        ).fetchone()
        self._misses = row[0] if row else 0
        row = self._conn.execute(
            "SELECT value FROM cache_stats WHERE key='sim_sum'"
        ).fetchone()
        self._sim_sum = float(row[0]) if row else 0.0

        total = sum(len(b) for b in self._buckets.values())
        logger.info(
            "SemanticCache loaded: %d entries across %d clusters "
            "(hits=%d, misses=%d, thresh=%.2f)",
            total, self.n_clusters, self._hits, self._misses, self.sim_thresh,
        )

        # Rebuild FAISS indices
        self._rebuild_faiss_indices()

    def _rebuild_faiss_indices(self) -> None:
        """Build a small FAISS IndexFlatIP per non-empty cluster bucket."""
        self._faiss_indices.clear()
        if not _FAISS:
            return  # will use brute-force fallback
        for cid, entries in self._buckets.items():
            if not entries:
                continue
            mat = np.array([e[1] for e in entries], dtype=np.float32)
            idx = faiss.IndexFlatIP(self.dim)
            idx.add(mat)
            self._faiss_indices[cid] = idx

    # -- Public API ----------------------------------------------------------

    def lookup(
        self, query_vec: np.ndarray, dominant_cluster: int
    ) -> Optional[Dict[str, Any]]:
        """Search the cache bucket for a semantically similar query.

        Returns a dict with keys (query_text, result, similarity, row_id)
        if a hit is found, else None.
        """
        bucket = self._buckets.get(dominant_cluster, [])
        if not bucket:
            return None

        best_sim = -1.0
        best_idx = -1  # index inside the bucket list
        best_row_id = -1

        # -- FAISS fast path --------------------------------------------------
        if _FAISS and dominant_cluster in self._faiss_indices:
            qv = query_vec.reshape(1, -1).astype(np.float32)
            scores, ids = self._faiss_indices[dominant_cluster].search(qv, 1)
            if ids[0][0] >= 0:
                best_idx = int(ids[0][0])
                best_sim = float(scores[0][0])
                best_row_id = bucket[best_idx][0]
        else:
            # -- Brute-force fallback -----------------------------------------
            for i, (row_id, cached_vec) in enumerate(bucket):
                sim = cosine_similarity(query_vec, cached_vec)
                if sim > best_sim:
                    best_sim = sim
                    best_idx = i
                    best_row_id = row_id

        if best_sim < self.sim_thresh:
            return None

        # Fetch full row from DB
        cur = self._conn.execute(
            "SELECT query_text, result_json FROM cache_entries WHERE id = ?",
            (best_row_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None  # defensive

        return {
            "query_text": row[0],
            "result": json.loads(row[1]),
            "similarity": round(best_sim, 4),
            "row_id": best_row_id,
        }

    def record_hit(self, row_id: int, similarity: float = 1.0) -> None:
        """Increment hit_count for a cache entry and global stats."""
        self._conn.execute(
            "UPDATE cache_entries SET hit_count = hit_count + 1 WHERE id = ?",
            (row_id,),
        )
        self._hits += 1
        self._sim_sum += similarity
        self._conn.execute(
            "UPDATE cache_stats SET value = ? WHERE key = 'hits'",
            (self._hits,),
        )
        self._conn.execute(
            "UPDATE cache_stats SET value = ? WHERE key = 'sim_sum'",
            (self._sim_sum,),
        )
        self._conn.commit()

    def record_miss(self) -> None:
        """Increment global miss counter."""
        self._misses += 1
        self._conn.execute(
            "UPDATE cache_stats SET value = ? WHERE key = 'misses'",
            (self._misses,),
        )
        self._conn.commit()

    def store(
        self,
        query_text: str,
        query_vec: np.ndarray,
        result: Any,
        dominant_cluster: int,
    ) -> int:
        """Insert a new cache entry and update the in-memory bucket.

        Returns the new row id.
        """
        blob = _vec_to_blob(query_vec)
        cur = self._conn.execute(
            """INSERT INTO cache_entries
               (query_text, query_embedding, result_json, dominant_cluster, timestamp, hit_count)
               VALUES (?, ?, ?, ?, ?, 0)""",
            (query_text, blob, json.dumps(result), dominant_cluster, time.time()),
        )
        self._conn.commit()
        row_id = cur.lastrowid

        # Update in-memory bucket
        self._buckets.setdefault(dominant_cluster, []).append(
            (row_id, query_vec.astype(np.float32))
        )

        # Incrementally update FAISS index for this cluster
        if _FAISS:
            if dominant_cluster not in self._faiss_indices:
                idx = faiss.IndexFlatIP(self.dim)
                self._faiss_indices[dominant_cluster] = idx
            self._faiss_indices[dominant_cluster].add(
                query_vec.reshape(1, -1).astype(np.float32)
            )

        return row_id

    # -- Stats ---------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Return aggregate cache statistics."""
        total = sum(len(b) for b in self._buckets.values())
        total_requests = self._hits + self._misses
        avg_sim = round(self._sim_sum / self._hits, 4) if self._hits else None
        return {
            "total_entries": total,
            "hit_count": self._hits,
            "miss_count": self._misses,
            "hit_rate": round(self._hits / total_requests, 4) if total_requests else 0.0,
            "avg_similarity": avg_sim,
        }

    # -- Flush ---------------------------------------------------------------

    def flush(self) -> None:
        """Clear all cache entries and reset stats."""
        self._conn.execute("DELETE FROM cache_entries")
        self._conn.execute("UPDATE cache_stats SET value = 0")
        self._conn.commit()
        self._hits = 0
        self._misses = 0
        self._sim_sum = 0.0
        self._buckets = {c: [] for c in range(self.n_clusters)}
        self._faiss_indices.clear()
        logger.info("Semantic cache flushed.")

    def close(self) -> None:
        self._conn.close()
