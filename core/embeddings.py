"""
core/embeddings.py – Thin wrapper around a Sentence-Transformers model.

Model choice justification:
────────────────────────────
We use **`sentence-transformers/all-MiniLM-L6-v2`** because:
  • It is one of the smallest high-quality sentence embedding models
    (80 MB, 6-layer MiniLM distilled from a larger model).
  • Produces 384-dimensional embeddings – compact enough for efficient
    FAISS indexing and cosine similarity on a laptop CPU.
  • Ranks highly on the STS benchmark (Spearman ~0.84) while being
    >5× faster than larger models like `all-mpnet-base-v2`.
  • Widely adopted, well-tested, and available offline via HuggingFace.
  • We intentionally avoid GPU-only models to stay within the
    "run-on-a-single-laptop" constraint.

The wrapper exposes:
  • `embed_texts(texts)` – batch encode with progress.
  • `embed_query(text)` – single-query encode (faster path).
  • Persistence helpers to save/load numpy embeddings to disk.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default hyper-parameters (exposed as module-level constants).
# ---------------------------------------------------------------------------
DEFAULT_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
# Batch size for encoding – 64 is a good CPU-friendly default.
DEFAULT_BATCH_SIZE: int = 64
# Embedding dimensionality (set by the chosen model).
EMBEDDING_DIM: int = 384


class EmbeddingModel:
    """Lazy-loading wrapper around SentenceTransformer.

    The model is loaded on first use so the import itself stays cheap.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = DEFAULT_BATCH_SIZE,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        # `device` – if None, sentence-transformers picks CPU/GPU automatically.
        self._device = device

    # -- Lazy loader ----------------------------------------------------------

    def _load_model(self):
        """Load the SentenceTransformer model on first use.

        Guarded by an import check so we give a clear error message if
        the package is missing, and by a try/except around model init
        so dependency-version mismatches (e.g. huggingface_hub removing
        ``cached_download``) surface with actionable advice.
        """
        if self._model is not None:
            return

        # --- import guard ---------------------------------------------------
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install -r requirements.txt"
            )

        # --- model initialisation -------------------------------------------
        logger.info(f"Loading embedding model: {self.model_name}")
        try:
            self._model = SentenceTransformer(self.model_name, device=self._device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load model '{self.model_name}'. This is often "
                f"caused by incompatible huggingface_hub / transformers "
                f"versions.  Run:  pip install -r requirements.txt\n"
                f"Original error: {exc}"
            ) from exc

        logger.info(
            "Model loaded (dim=%d).",
            self._model.get_sentence_embedding_dimension(),
        )

    # -- Public API -----------------------------------------------------------

    def embed_texts(
        self,
        texts: List[str],
        show_progress: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode a batch of texts → (N, dim) float32 numpy array.

        `normalize=True` makes all vectors unit-length so that inner product
        equals cosine similarity – this is a FAISS-friendly optimisation.
        """
        self._load_model()
        embeddings: np.ndarray = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode a single query string → (dim,) float32 vector."""
        self._load_model()
        vec: np.ndarray = self._model.encode(
            [text],
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        return vec[0].astype(np.float32)

    @property
    def dim(self) -> int:
        """Return embedding dimensionality (without loading the model)."""
        return EMBEDDING_DIM


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_embeddings(embeddings: np.ndarray, path: Union[str, Path]) -> None:
    """Save a numpy array of embeddings to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), embeddings)
    logger.info("Saved embeddings (%s) to %s", embeddings.shape, path)


def load_embeddings(path: Union[str, Path]) -> np.ndarray:
    """Load a numpy array of embeddings from disk."""
    return np.load(str(path)).astype(np.float32)
