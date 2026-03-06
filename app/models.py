"""
app/models.py – Pydantic request / response schemas for the FastAPI service.

We use Pydantic v2 (`model_config = ConfigDict(...)` style).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════
# Request models
# ═══════════════════════════════════════════════════════════════════════════

class QueryRequest(BaseModel):
    """Body of POST /query."""
    query: str = Field(..., min_length=1, description="Natural-language query string.")
    top_k: int = Field(10, ge=1, le=100, description="Number of results to return.")


# ═══════════════════════════════════════════════════════════════════════════
# Response models
# ═══════════════════════════════════════════════════════════════════════════

class SearchHit(BaseModel):
    doc_id: int
    score: float
    snippet: str
    newsgroup: str


class QueryResponse(BaseModel):
    """JSON returned by POST /query."""
    query: str
    cache_hit: bool
    matched_query: Optional[str] = None
    similarity_score: Optional[float] = None
    result: List[SearchHit]
    dominant_cluster: int
    latency_ms: float = Field(..., description="End-to-end query latency in milliseconds.")


class CacheStatsResponse(BaseModel):
    """JSON returned by GET /cache/stats."""
    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float
    avg_similarity: Optional[float] = Field(None, description="Average similarity score of cache hits.")


class HealthResponse(BaseModel):
    """JSON returned by GET /health."""
    status: str
    documents_indexed: int
    clusters: int
    vector_dimension: int
    cache_threshold: float


class MessageResponse(BaseModel):
    """Generic message envelope."""
    message: str
