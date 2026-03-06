"""
app/service.py – High-level orchestration layer.

This module wires together all core components and exposes a single
`handle_query()` function that the API routes call:

    embed → check cache → (hit? return cached) → search → store in cache → return

It also manages lazy initialisation of heavy objects (embedding model,
vector store, clustering artefacts, cache) so the FastAPI app starts
quickly and loads resources on first request.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from core.cache import SemanticCache
from core.clustering import dominant_cluster_for_vector, load_clustering_artifacts
from core.embeddings import EmbeddingModel
from core.search import search_documents, DEFAULT_TOP_K
from core.vector_store import MetadataStore, VectorStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (overridable via environment variables)
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
CACHE_SIM_THRESH = float(os.getenv("CACHE_SIM_THRESH", "0.90"))
TOP_K = int(os.getenv("TOP_K", str(DEFAULT_TOP_K)))


class SearchService:
    """Singleton-style service that owns all heavy resources.

    Call `init()` once (typically at FastAPI startup) to load artifacts.
    """

    def __init__(self) -> None:
        self._embed_model: Optional[EmbeddingModel] = None
        self._vector_store: Optional[VectorStore] = None
        self._metadata_store: Optional[MetadataStore] = None
        self._cache: Optional[SemanticCache] = None
        self._centroids: Optional[np.ndarray] = None
        self._pca = None  # Optional PCA from clustering
        self._n_clusters: int = 0
        self._ready = False

    # -- Initialisation ------------------------------------------------------

    def init(self, data_dir: Path = DATA_DIR) -> None:
        """Load all persistent artefacts into memory."""
        logger.info("Initialising SearchService from %s …", data_dir)

        # 1. Embedding model (lazy; loads weights on first encode call)
        self._embed_model = EmbeddingModel()

        # 2. FAISS / NumPy vector index
        self._vector_store = VectorStore(dim=self._embed_model.dim)
        self._vector_store.load(
            index_path=data_dir / "faiss.index",
            fallback_path=data_dir / "embeddings_index.npy",
        )

        # 3. SQLite metadata
        self._metadata_store = MetadataStore(db_path=data_dir / "metadata.db")

        # 4. Clustering artefacts (GMM centroids + optional PCA)
        _, _, self._centroids, self._pca = load_clustering_artifacts(data_dir)
        self._n_clusters = self._centroids.shape[0]

        # 5. Semantic cache
        self._cache = SemanticCache(
            db_path=data_dir / "cache.db",
            n_clusters=self._n_clusters,
            dim=self._embed_model.dim,
            sim_thresh=CACHE_SIM_THRESH,
        )

        self._ready = True
        logger.info(
            "SearchService ready (index=%d docs, clusters=%d, cache_thresh=%.2f).",
            self._vector_store.size, self._n_clusters, CACHE_SIM_THRESH,
        )

    @property
    def ready(self) -> bool:
        return self._ready

    # -- Query handling ------------------------------------------------------

    def handle_query(self, query_text: str, top_k: int = TOP_K) -> Dict[str, Any]:
        """End-to-end query pipeline.

        Returns a dict matching the QueryResponse schema.
        """
        assert self._ready, "SearchService not initialised – call init() first."
        t0 = time.perf_counter()

        # 1. Embed the query
        q_vec = self._embed_model.embed_query(query_text, normalize=True)

        # 2. Determine dominant cluster
        dom_cluster = dominant_cluster_for_vector(
            q_vec, self._centroids, pca=self._pca
        )

        # 3. Cache look-up (cluster-bucketed)
        cached = self._cache.lookup(q_vec, dominant_cluster=dom_cluster)

        if cached is not None:
            # ── Cache HIT ───────────────────────────────────────────────
            self._cache.record_hit(cached["row_id"], cached["similarity"])
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            logger.info(
                "CACHE HIT  query=%r  matched=%r  sim=%.4f  cluster=%d  latency=%.1fms",
                query_text, cached["query_text"], cached["similarity"],
                dom_cluster, latency_ms,
            )
            return {
                "query": query_text,
                "cache_hit": True,
                "matched_query": cached["query_text"],
                "similarity_score": cached["similarity"],
                "result": cached["result"],
                "dominant_cluster": dom_cluster,
                "latency_ms": latency_ms,
            }

        # ── Cache MISS ──────────────────────────────────────────────────
        self._cache.record_miss()

        # 4. Full retrieval
        results = search_documents(
            q_vec,
            vector_store=self._vector_store,
            metadata_store=self._metadata_store,
            top_k=top_k,
        )

        # 5. Store in cache
        self._cache.store(
            query_text=query_text,
            query_vec=q_vec,
            result=results,
            dominant_cluster=dom_cluster,
        )

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "CACHE MISS query=%r  cluster=%d  results=%d  latency=%.1fms",
            query_text, dom_cluster, len(results), latency_ms,
        )

        return {
            "query": query_text,
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "result": results,
            "dominant_cluster": dom_cluster,
            "latency_ms": latency_ms,
        }

    # -- Cache management (exposed to API routes) ----------------------------

    def cache_stats(self) -> Dict[str, Any]:
        assert self._ready
        return self._cache.stats()

    def flush_cache(self) -> None:
        assert self._ready
        self._cache.flush()

    def health_info(self) -> Dict[str, Any]:
        """Return health/readiness information for the /health endpoint."""
        return {
            "status": "ok" if self._ready else "unavailable",
            "documents_indexed": self._vector_store.size if self._vector_store else 0,
            "clusters": self._n_clusters,
            "vector_dimension": self._embed_model.dim if self._embed_model else 0,
            "cache_threshold": CACHE_SIM_THRESH,
        }


# ---------------------------------------------------------------------------
# Module-level singleton used by the API layer.
# ---------------------------------------------------------------------------
service = SearchService()
