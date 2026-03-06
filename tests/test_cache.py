"""
tests/test_cache.py – Unit tests for the semantic cache.

Tests validate:
  1. Cache miss on first query (empty cache).
  2. Cache hit when the same embedding is looked up again.
  3. Cache miss when the query is below threshold similarity.
  4. Stats counters track correctly.
  5. Flush clears all entries and resets stats.

These tests use a temporary SQLite database and do NOT require the full
pipeline (no FAISS index, no embedding model, no server).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from core.cache import SemanticCache, cosine_similarity


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def cache_dir(tmp_path: Path) -> Path:
    """Create a fresh temp directory for test cache DB."""
    return tmp_path


@pytest.fixture()
def cache(cache_dir: Path) -> SemanticCache:
    """Return a SemanticCache with a small number of clusters."""
    return SemanticCache(
        db_path=cache_dir / "test_cache.db",
        n_clusters=5,
        dim=8,          # tiny dimension for fast tests
        sim_thresh=0.90,
    )


def _random_vec(dim: int = 8, seed: int = 0) -> np.ndarray:
    """Generate a normalised random vector."""
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-10)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestCosineHelper:
    """Test the pure cosine_similarity function."""

    def test_identical_vectors(self):
        v = _random_vec(8, seed=1)
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-5)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-5)


class TestSemanticCache:

    def test_miss_on_empty_cache(self, cache: SemanticCache):
        """A query into an empty cache should return None (miss)."""
        q_vec = _random_vec(dim=8, seed=42)
        result = cache.lookup(q_vec, dominant_cluster=0)
        assert result is None

    def test_hit_after_store(self, cache: SemanticCache):
        """Storing a result and looking it up with the same vector → hit."""
        q_vec = _random_vec(dim=8, seed=42)
        fake_result = [{"doc_id": 1, "score": 0.99, "snippet": "hello", "newsgroup": "sci.space"}]

        # Store
        row_id = cache.store(
            query_text="test query",
            query_vec=q_vec,
            result=fake_result,
            dominant_cluster=2,
        )
        assert row_id >= 1

        # Look up with *identical* vector → should hit (sim=1.0 >= 0.90)
        hit = cache.lookup(q_vec, dominant_cluster=2)
        assert hit is not None
        assert hit["query_text"] == "test query"
        assert hit["similarity"] >= 0.99
        assert hit["result"] == fake_result

    def test_miss_when_different_cluster(self, cache: SemanticCache):
        """Looking up in a different cluster bucket → miss."""
        q_vec = _random_vec(dim=8, seed=42)
        cache.store("q", q_vec, [{"doc": 1}], dominant_cluster=0)

        # Search in cluster 3 (no entries stored there)
        result = cache.lookup(q_vec, dominant_cluster=3)
        assert result is None

    def test_miss_below_threshold(self, cache: SemanticCache):
        """A dissimilar vector in the same cluster → miss."""
        v1 = _random_vec(dim=8, seed=10)
        v2 = _random_vec(dim=8, seed=99)  # different random seed → low similarity
        # Ensure they are actually dissimilar enough
        sim = cosine_similarity(v1, v2)

        cache.store("q1", v1, [{"doc": 1}], dominant_cluster=1)

        if sim < cache.sim_thresh:
            assert cache.lookup(v2, dominant_cluster=1) is None
        else:
            # If by chance similar, just skip this assertion
            pass

    def test_stats_counters(self, cache: SemanticCache):
        """Hit and miss counters are tracked correctly."""
        q_vec = _random_vec(dim=8, seed=42)
        cache.store("q", q_vec, [{"x": 1}], dominant_cluster=0)

        # Record one miss
        cache.record_miss()
        st = cache.stats()
        assert st["miss_count"] == 1

        # Record one hit
        hit = cache.lookup(q_vec, dominant_cluster=0)
        assert hit is not None
        cache.record_hit(hit["row_id"], hit["similarity"])
        st = cache.stats()
        assert st["hit_count"] == 1
        assert st["total_entries"] == 1
        assert st["avg_similarity"] is not None
        assert st["avg_similarity"] >= 0.99

    def test_flush_clears_everything(self, cache: SemanticCache):
        """After flush the cache should be empty and stats reset."""
        q_vec = _random_vec(dim=8, seed=42)
        cache.store("q", q_vec, [{"x": 1}], dominant_cluster=0)
        cache.record_miss()

        cache.flush()
        st = cache.stats()
        assert st["total_entries"] == 0
        assert st["hit_count"] == 0
        assert st["miss_count"] == 0
        assert cache.lookup(q_vec, dominant_cluster=0) is None
