#!/usr/bin/env python3
"""
scripts/build_index.py – Read the cleaned corpus, compute embeddings,
build the FAISS index, fit the GMM clustering, and persist all artefacts
to ``data/``.

This is the *one-time offline build step*.  After running this script
the FastAPI server can be started immediately.

Artefacts produced
──────────────────
  data/embeddings.npy       – (N, 384) float32 matrix
  data/faiss.index          – FAISS IndexFlatIP (or embeddings_index.npy fallback)
  data/metadata.db          – SQLite with per-doc snippets and cluster dists
  data/gmm_model.pkl        – fitted GaussianMixture
  data/pca_model.pkl        – fitted PCA (if dimensionality reduction used)
  data/cluster_probs.npy    – (N, K) per-doc cluster probabilities
  data/centroids.npy        – (K, pca_dim) cluster centroids
  data/cluster_selection.json – BIC/AIC evidence for cluster-count choice

Typical runtime on a laptop CPU: 3–8 minutes (dominated by embedding).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.embeddings import EmbeddingModel, save_embeddings
from core.vector_store import MetadataStore, VectorStore
from core.clustering import (
    sweep_cluster_count,
    fit_gmm,
    save_clustering_artifacts,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = Path("data")
CORPUS_PATH = DATA_DIR / "corpus.jsonl"


def load_corpus():
    """Read corpus.jsonl -> list[dict]."""
    records = []
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    logger.info("Loaded %d records from %s", len(records), CORPUS_PATH)
    return records


def main() -> None:
    if not CORPUS_PATH.exists():
        logger.error("Corpus not found at %s.  Run scripts/prepare_data.py first.", CORPUS_PATH)
        sys.exit(1)

    records = load_corpus()
    cleaned_texts = [r["cleaned"] for r in records]
    raw_texts = [r["raw"] for r in records]
    newsgroups = [r["newsgroup"] for r in records]
    doc_ids = [r["id"] for r in records]

    # ── 1. Compute embeddings ───────────────────────────────────────────
    logger.info("Computing embeddings with all-MiniLM-L6-v2 …")
    t0 = time.time()
    model = EmbeddingModel()
    embeddings = model.embed_texts(cleaned_texts, show_progress=True, normalize=True)
    save_embeddings(embeddings, DATA_DIR / "embeddings.npy")
    logger.info("Embeddings computed in %.1f s  shape=%s", time.time() - t0, embeddings.shape)

    # ── 2. Build FAISS / NumPy vector index ─────────────────────────────
    logger.info("Building vector index …")
    vs = VectorStore(dim=model.dim)
    vs.build(embeddings)
    vs.save(
        index_path=DATA_DIR / "faiss.index",
        fallback_path=DATA_DIR / "embeddings_index.npy",
    )

    # ── 3. Cluster selection (BIC sweep) ────────────────────────────────
    logger.info("Running cluster-count sweep (BIC/AIC) …")
    t0 = time.time()
    evidence = sweep_cluster_count(
        embeddings,
        k_range=range(5, 31),
        reduce_dim=True,
        pca_dim=50,
    )
    best_k = evidence["best_k"]
    logger.info("Cluster sweep done in %.1f s.  Best K=%d", time.time() - t0, best_k)

    # Persist the evidence table so notebooks / reviewers can inspect it.
    evidence_path = DATA_DIR / "cluster_selection.json"
    with open(evidence_path, "w") as f:
        json.dump(
            {
                "k_range": evidence["k_range"],
                "bics": [float(b) for b in evidence["bics"]],
                "aics": [float(a) for a in evidence["aics"]],
                "best_k": best_k,
            },
            f,
            indent=2,
        )
    logger.info("Cluster selection evidence saved to %s", evidence_path)

    # ── 4. Fit final GMM ───────────────────────────────────────────────
    logger.info("Fitting final GMM with K=%d …", best_k)
    gmm, cluster_probs, centroids = fit_gmm(
        embeddings,
        n_components=best_k,
        pca=evidence["pca"],
        reduced=evidence["reduced"],
    )
    save_clustering_artifacts(
        gmm, cluster_probs, centroids, evidence["pca"], data_dir=DATA_DIR
    )

    # ── 5. Persist metadata (SQLite) ───────────────────────────────────
    logger.info("Writing metadata to SQLite …")
    meta = MetadataStore(db_path=DATA_DIR / "metadata.db")
    batch = []
    for i, doc_id in enumerate(doc_ids):
        batch.append((
            doc_id,
            raw_texts[i],
            cleaned_texts[i],
            newsgroups[i],
            cluster_probs[i].tolist(),
        ))
    meta.bulk_upsert(batch)
    meta.close()

    logger.info("All artefacts written to %s/.  Ready to serve!", DATA_DIR)


if __name__ == "__main__":
    main()
