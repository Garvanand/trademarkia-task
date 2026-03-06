"""
tests/test_api.py – Integration tests for the FastAPI endpoints using
the built-in TestClient.

These tests **mock** the SearchService so they run without embedding
models, FAISS indices, or data artefacts.  This keeps CI fast and tests
the API contract in isolation.

Tests:
  1. POST /query returns correct JSON structure on miss.
  2. POST /query returns correct JSON structure on hit.
  3. GET /cache/stats returns valid stats JSON.
  4. DELETE /cache returns confirmation message.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# Patch the service *before* importing the app module so the router
# sees the mocked service when it registers.
from app.models import QueryResponse, CacheStatsResponse, MessageResponse, HealthResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_service():
    """Create a mock SearchService with sensible defaults."""
    svc = MagicMock()
    svc.ready = True
    return svc


@pytest.fixture()
def client(mock_service):
    """Return a FastAPI TestClient with the service module patched."""
    with patch("app.api.service", mock_service), \
         patch("app.main.service", mock_service):
        from app.main import app
        yield TestClient(app)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestQueryEndpoint:

    def test_cache_miss_response_structure(self, client, mock_service):
        """POST /query on a miss should return correct JSON fields."""
        mock_service.handle_query.return_value = {
            "query": "space exploration",
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "result": [
                {"doc_id": 1, "score": 0.95, "snippet": "NASA launched …", "newsgroup": "sci.space"},
                {"doc_id": 2, "score": 0.88, "snippet": "ESA mission …", "newsgroup": "sci.space"},
            ],
            "dominant_cluster": 5,
            "latency_ms": 42.5,
        }

        resp = client.post("/query", json={"query": "space exploration"})
        assert resp.status_code == 200
        body = resp.json()

        # Validate schema
        assert body["query"] == "space exploration"
        assert body["cache_hit"] is False
        assert body["matched_query"] is None
        assert body["similarity_score"] is None
        assert isinstance(body["result"], list)
        assert len(body["result"]) == 2
        assert body["result"][0]["doc_id"] == 1
        assert body["dominant_cluster"] == 5
        assert body["latency_ms"] == 42.5

    def test_cache_hit_response_structure(self, client, mock_service):
        """POST /query on a hit should include matched_query and similarity."""
        mock_service.handle_query.return_value = {
            "query": "space news",
            "cache_hit": True,
            "matched_query": "space exploration",
            "similarity_score": 0.93,
            "result": [
                {"doc_id": 1, "score": 0.95, "snippet": "NASA …", "newsgroup": "sci.space"},
            ],
            "dominant_cluster": 5,
            "latency_ms": 3.1,
        }

        resp = client.post("/query", json={"query": "space news"})
        assert resp.status_code == 200
        body = resp.json()

        assert body["cache_hit"] is True
        assert body["matched_query"] == "space exploration"
        assert body["similarity_score"] == 0.93
        assert body["latency_ms"] == 3.1

    def test_custom_top_k(self, client, mock_service):
        """POST /query with custom top_k passes it to handle_query."""
        mock_service.handle_query.return_value = {
            "query": "test",
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "result": [],
            "dominant_cluster": 0,
            "latency_ms": 10.0,
        }

        resp = client.post("/query", json={"query": "test", "top_k": 5})
        assert resp.status_code == 200
        mock_service.handle_query.assert_called_once_with("test", top_k=5)

    def test_empty_query_rejected(self, client, mock_service):
        """POST /query with empty string should be rejected by Pydantic."""
        resp = client.post("/query", json={"query": ""})
        assert resp.status_code == 422  # Unprocessable Entity


class TestCacheStatsEndpoint:

    def test_stats_structure(self, client, mock_service):
        """GET /cache/stats returns the expected keys."""
        mock_service.cache_stats.return_value = {
            "total_entries": 10,
            "hit_count": 3,
            "miss_count": 7,
            "hit_rate": 0.3,
            "avg_similarity": 0.9435,
        }

        resp = client.get("/cache/stats")
        assert resp.status_code == 200
        body = resp.json()

        assert body["total_entries"] == 10
        assert body["hit_count"] == 3
        assert body["miss_count"] == 7
        assert body["hit_rate"] == 0.3
        assert body["avg_similarity"] == 0.9435


class TestHealthEndpoint:

    def test_health_returns_info(self, client, mock_service):
        """GET /health returns service health information."""
        mock_service.health_info.return_value = {
            "status": "ok",
            "documents_indexed": 19997,
            "clusters": 30,
            "vector_dimension": 384,
            "cache_threshold": 0.90,
        }

        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["documents_indexed"] == 19997
        assert body["clusters"] == 30
        assert body["vector_dimension"] == 384


class TestFlushCacheEndpoint:

    def test_flush_returns_message(self, client, mock_service):
        """DELETE /cache returns a confirmation message."""
        mock_service.flush_cache.return_value = None

        resp = client.delete("/cache")
        assert resp.status_code == 200
        body = resp.json()
        assert "message" in body
