"""
core/clustering.py – Fuzzy (soft) clustering via Gaussian Mixture Models.

Design decisions:
─────────────────
1. **Gaussian Mixture Model (GMM) for soft clustering**:
   Unlike K-Means which assigns each document to exactly one cluster,
   GMM produces a probability *distribution* across clusters for every
   document (`predict_proba`).  This directly satisfies the "fuzzy /
   soft clustering" requirement.

2. **Model selection via BIC (Bayesian Information Criterion)**:
   BIC balances model fit (log-likelihood) against complexity (number of
   parameters).  Lower BIC is better.  We sweep `n_components` in a
   configurable range (default 5..30) and pick the value with the lowest
   BIC.  AIC is also computed and logged for comparison.

   Why BIC over AIC?  BIC penalises complexity more heavily, which is
   desirable when our goal is *interpretable* clusters rather than
   maximum likelihood.

3. **Covariance type = 'diag'**:
   Full covariance matrices scale as O(d²·K) in 384 dimensions – that's
   ~150 k params per component and very slow.  Diagonal matrices assume
   feature independence *within* each cluster, which is a reasonable
   approximation for L2-normalised sentence embeddings where
   dimensions are already fairly decorrelated.  'tied' is another
   lightweight option but prevents per-cluster shape variation.

4. **Dimensionality reduction before GMM (optional)**:
   GMM can struggle in very high dimensions.  If the user enables
   `reduce_dim`, we run PCA to 50 dimensions first.  The cluster
   assignments are still mapped back to the original embedding space.

5. **Persistence**:
   The fitted GMM object and the PCA transformer (if used) are saved
   with `joblib.dump`.  The per-document probability matrix is saved as
   `.npy`.  Cluster centroids (GMM means) are saved separately for fast
   query-time look-up.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hyperparameters (tunable via CLI / env).
# ---------------------------------------------------------------------------
DEFAULT_K_RANGE = range(5, 31)  # sweep 5 to 30 components inclusive
DEFAULT_COV_TYPE = "diag"       # see docstring above
DEFAULT_PCA_DIM = 50            # used only when reduce_dim=True
DEFAULT_RANDOM_STATE = 42       # reproducibility


# ═══════════════════════════════════════════════════════════════════════════
# Cluster selection: BIC / AIC sweep
# ═══════════════════════════════════════════════════════════════════════════

def sweep_cluster_count(
    embeddings: np.ndarray,
    k_range: range = DEFAULT_K_RANGE,
    covariance_type: str = DEFAULT_COV_TYPE,
    random_state: int = DEFAULT_RANDOM_STATE,
    reduce_dim: bool = True,
    pca_dim: int = DEFAULT_PCA_DIM,
) -> Dict[str, object]:
    """Fit GMMs for every k in `k_range` and return BIC/AIC evidence.

    Returns dict with keys:
      k_range      – list of k values tested
      bics         – list of BIC scores
      aics         – list of AIC scores
      best_k       – k with lowest BIC
      pca          – fitted PCA object (or None)
      reduced      – reduced embeddings (or original)
    """
    X = embeddings.astype(np.float32)

    pca_obj: Optional[PCA] = None
    if reduce_dim and X.shape[1] > pca_dim:
        logger.info("Reducing dim %d → %d with PCA before GMM sweep.", X.shape[1], pca_dim)
        pca_obj = PCA(n_components=pca_dim, random_state=random_state)
        X = pca_obj.fit_transform(X).astype(np.float32)

    bics, aics = [], []
    for k in k_range:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=random_state,
            max_iter=200,
            n_init=2,
        )
        gmm.fit(X)
        bics.append(gmm.bic(X))
        aics.append(gmm.aic(X))
        logger.info("k=%2d  BIC=%.1f  AIC=%.1f", k, bics[-1], aics[-1])

    best_idx = int(np.argmin(bics))
    best_k = list(k_range)[best_idx]
    logger.info("==> Best k by BIC: %d (BIC=%.1f)", best_k, bics[best_idx])

    return {
        "k_range": list(k_range),
        "bics": bics,
        "aics": aics,
        "best_k": best_k,
        "pca": pca_obj,
        "reduced": X,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Fit final model & compute distributions
# ═══════════════════════════════════════════════════════════════════════════

def fit_gmm(
    embeddings: np.ndarray,
    n_components: int,
    covariance_type: str = DEFAULT_COV_TYPE,
    random_state: int = DEFAULT_RANDOM_STATE,
    pca: Optional[PCA] = None,
    reduced: Optional[np.ndarray] = None,
) -> Tuple[GaussianMixture, np.ndarray, np.ndarray]:
    """Fit the final GMM and return (model, cluster_probs, centroids).

    Parameters
    ----------
    embeddings : raw (or already reduced) embeddings
    n_components : chosen cluster count
    pca : pre-fitted PCA (from sweep) or None
    reduced : pre-reduced embeddings (reuse if available)

    Returns
    -------
    gmm           – fitted GaussianMixture
    cluster_probs – (N, K) matrix of per-document cluster probabilities
    centroids     – (K, dim) cluster means in the *reduced* space
    """
    if reduced is not None:
        X = reduced
    elif pca is not None:
        X = pca.transform(embeddings).astype(np.float32)
    else:
        X = embeddings

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type=covariance_type,
        random_state=random_state,
        max_iter=300,
        n_init=3,
    )
    gmm.fit(X)
    cluster_probs = gmm.predict_proba(X).astype(np.float32)  # (N, K)
    centroids = gmm.means_.astype(np.float32)                  # (K, dim)

    logger.info(
        "Fitted GMM: K=%d, converged=%s, n_iter=%d",
        n_components, gmm.converged_, gmm.n_iter_,
    )
    return gmm, cluster_probs, centroids


# ═══════════════════════════════════════════════════════════════════════════
# Dominance helpers (used at query time)
# ═══════════════════════════════════════════════════════════════════════════

def dominant_cluster_for_vector(
    vec: np.ndarray,
    centroids: np.ndarray,
    pca: Optional[PCA] = None,
) -> int:
    """Return the dominant cluster index for a single (possibly unreduced) vector.

    Algorithm:
      1. Project `vec` through PCA (if given) to the reduced space.
      2. Compute cosine similarity to each centroid.
      3. Return argmax.

    We use cosine similarity (not Mahalanobis) for speed.  Centroids
    are in the same embedding space as the cluster model.
    """
    if pca is not None:
        vec = pca.transform(vec.reshape(1, -1)).flatten().astype(np.float32)
    # Cosine similarity = dot product of normalised vectors.
    vec_norm = vec / (np.linalg.norm(vec) + 1e-10)
    cent_norms = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-10)
    sims = cent_norms @ vec_norm
    return int(np.argmax(sims))


# ═══════════════════════════════════════════════════════════════════════════
# Persistence
# ═══════════════════════════════════════════════════════════════════════════

def save_clustering_artifacts(
    gmm: GaussianMixture,
    cluster_probs: np.ndarray,
    centroids: np.ndarray,
    pca: Optional[PCA],
    data_dir: Union[str, Path] = "data",
) -> None:
    """Persist all clustering artefacts to `data_dir/`."""
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)

    joblib.dump(gmm, d / "gmm_model.pkl")
    np.save(str(d / "cluster_probs.npy"), cluster_probs)
    np.save(str(d / "centroids.npy"), centroids)
    if pca is not None:
        joblib.dump(pca, d / "pca_model.pkl")
    logger.info("Clustering artefacts saved to %s/", d)


def load_clustering_artifacts(
    data_dir: Union[str, Path] = "data",
) -> Tuple[GaussianMixture, np.ndarray, np.ndarray, Optional[PCA]]:
    """Load all clustering artefacts from `data_dir/`."""
    d = Path(data_dir)
    gmm = joblib.load(d / "gmm_model.pkl")
    cluster_probs = np.load(str(d / "cluster_probs.npy"))
    centroids = np.load(str(d / "centroids.npy"))
    pca = None
    pca_path = d / "pca_model.pkl"
    if pca_path.exists():
        pca = joblib.load(pca_path)
    logger.info("Loaded clustering artefacts from %s/", d)
    return gmm, cluster_probs, centroids, pca
