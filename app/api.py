"""
app/api.py – FastAPI route definitions.

Endpoints:
  POST   /query        – semantic search with cache
  GET    /cache/stats  – cache hit/miss statistics
  DELETE /cache        – flush the cache
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from app.models import (
    CacheStatsResponse,
    HealthResponse,
    MessageResponse,
    QueryRequest,
    QueryResponse,
    SearchHit,
)
from app.service import service

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    """Readiness / health check endpoint."""
    if not service.ready:
        raise HTTPException(status_code=503, detail="Service not ready.")
    return HealthResponse(**service.health_info())


@router.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest):
    """Semantic search with transparent semantic caching.

    On cache hit the response includes `matched_query` (the cached query
    text that matched) and `similarity_score`.  On cache miss those
    fields are null and a fresh retrieval is performed.
    """
    if not service.ready:
        raise HTTPException(
            status_code=503,
            detail="Service not ready – data artefacts may not be built yet.",
        )

    raw = service.handle_query(body.query, top_k=body.top_k)

    # Convert raw result dicts to SearchHit models
    hits = [SearchHit(**h) for h in raw["result"]]

    return QueryResponse(
        query=raw["query"],
        cache_hit=raw["cache_hit"],
        matched_query=raw["matched_query"],
        similarity_score=raw["similarity_score"],
        result=hits,
        dominant_cluster=raw["dominant_cluster"],
        latency_ms=raw["latency_ms"],
    )


@router.get("/cache/stats", response_model=CacheStatsResponse)
async def cache_stats():
    """Return aggregate cache statistics."""
    if not service.ready:
        raise HTTPException(status_code=503, detail="Service not ready.")
    return CacheStatsResponse(**service.cache_stats())


@router.delete("/cache", response_model=MessageResponse)
async def flush_cache():
    """Flush the semantic cache and reset statistics."""
    if not service.ready:
        raise HTTPException(status_code=503, detail="Service not ready.")
    service.flush_cache()
    return MessageResponse(message="Cache flushed successfully.")
