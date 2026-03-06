"""
app/main.py – FastAPI application entry-point.

Start with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000

The SearchService is initialised at startup via the FastAPI `lifespan`
context manager so that all heavy artefacts (embedding model, FAISS
index, GMM centroids, cache DB) are loaded once before any request is
served.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import router
from app.service import service

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan (replaces on_event("startup") / on_event("shutdown"))
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load resources on startup, release on shutdown."""
    logger.info("Starting up – loading artefacts …")
    try:
        service.init()
        info = service.health_info()
        logger.info("═" * 60)
        logger.info("  SERVICE READY")
        logger.info("  Documents indexed : %d", info["documents_indexed"])
        logger.info("  Clusters (GMM)    : %d", info["clusters"])
        logger.info("  Vector dimension  : %d", info["vector_dimension"])
        logger.info("  Cache threshold   : %.2f", info["cache_threshold"])
        logger.info("═" * 60)
    except Exception:
        logger.exception("Failed to initialise SearchService.  "
                         "Have you run scripts/prepare_data.py and scripts/build_index.py?")
        # We still start so the /docs page is available;
        # endpoints will return 503 until artefacts exist.
    yield
    logger.info("Shutting down.")


# ---------------------------------------------------------------------------
# Application instance
# ---------------------------------------------------------------------------
app = FastAPI(
    title="20 Newsgroups Semantic Search + Cache",
    description=(
        "Lightweight semantic search with fuzzy clustering and an "
        "in-process semantic cache.  Built for the 20 Newsgroups dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router)
