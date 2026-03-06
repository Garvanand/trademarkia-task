# 20 Newsgroups – Semantic Search + Fuzzy Clustering + Semantic Cache

A production-ready system that combines **semantic search**,
**soft/fuzzy clustering** (Gaussian Mixture Model), and a
**cluster-bucketed semantic cache** – all served through a **FastAPI**
REST API – over the classic 20 Newsgroups dataset (~20 k documents).

---

## Architecture

```
                    ┌──────────────────────────────────────┐
                    │           FastAPI  (app/)             │
                    │  /query  /health  /cache/stats /cache │
                    └──────────┬───────────────────────────┘
                               │
                     ┌─────────▼──────────┐
                     │  SearchService      │
                     │  (app/service.py)   │
                     └──┬──────┬──────┬───┘
                        │      │      │
               ┌────────▼┐ ┌──▼────┐ ┌▼──────────┐
               │ Embed   │ │ Cache │ │ Search     │
               │ (MiniLM)│ │ (SQLite│ │ (FAISS +  │
               │ 384-dim │ │ +FAISS)│ │  metadata)│
               └─────────┘ └───────┘ └───────────┘
                                │
                        ┌───────▼────────┐
                        │  GMM Clustering │
                        │  (30 clusters,  │
                        │   PCA → 50-D)   │
                        └────────────────┘
```

**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` – 384-dim,
80 MB, fast on CPU, high STS accuracy.

**Semantic cache flow:**
1. Embed the query → `q_vec`
2. Assign dominant cluster via GMM centroids
3. Search only the matching cluster bucket in cache (FAISS IndexFlatIP)
4. If cosine similarity ≥ threshold (default 0.90) → **cache hit**, return stored result
5. Else → **cache miss**, run full FAISS retrieval, store result in cache

---

## Features

| Feature | Detail |
|---|---|
| **Semantic Search** | `all-MiniLM-L6-v2` embeddings + FAISS IndexFlatIP (exact inner-product) |
| **Fuzzy Clustering** | GMM with diagonal covariance, BIC-based K selection (K=5..30) |
| **Semantic Cache** | Cluster-bucketed cosine cache; tunable threshold via `CACHE_SIM_THRESH` |
| **REST API** | FastAPI with `/query`, `/health`, `/cache/stats`, `/cache` endpoints |
| **Latency tracking** | Every query response includes `latency_ms` |
| **Configurable top_k** | Pass `top_k` per request (1–100, default 10) |
| **Persistence** | All artefacts (index, metadata, clusters, cache) in `data/` |
| **NumPy fallback** | Graceful degradation when `faiss-cpu` is unavailable |

---

## Quick Start

### 1. Create virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare data

Place the `20_newsgroups/` directory (from the standard tarball) next to
the project root, then run:

```bash
python scripts/prepare_data.py --dataset_path ./20_newsgroups
```

This reads all newsgroup files, applies the cleaning pipeline
(header/signature/quote removal), and writes `data/corpus.jsonl`
(~20 k documents).

### 4. Build index & clustering

```bash
python scripts/build_index.py
```

This step (~3-5 min on CPU):
- Computes 384-dim sentence embeddings for every document.
- Builds a FAISS IndexFlatIP.
- Sweeps GMM cluster count K=5..30 using BIC/AIC.
- Fits the final GMM and saves centroids + per-document cluster distributions.
- Writes all artefacts to `data/`.

### 5. Start the server

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

You'll see a startup summary in the logs:

```
════════════════════════════════════════════════════════════
  SERVICE READY
  Documents indexed : 19997
  Clusters (GMM)    : 30
  Vector dimension  : 384
  Cache threshold   : 0.90
════════════════════════════════════════════════════════════
```

---

## API Reference & Examples

### `POST /query` – Semantic search

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the latest developments in space exploration?"}' | python -m json.tool
```

Response (cache miss):
```json
{
  "query": "What are the latest developments in space exploration?",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": [
    {
      "doc_id": 1234,
      "score": 0.8712,
      "snippet": "NASA announced a new lunar mission …",
      "newsgroup": "sci.space"
    }
  ],
  "dominant_cluster": 12,
  "latency_ms": 48.32
}
```

With custom `top_k`:
```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "graphics card benchmarks", "top_k": 5}'
```

Repeat the same (or a paraphrased) query and get a **cache hit**:
```json
{
  "query": "space exploration news",
  "cache_hit": true,
  "matched_query": "What are the latest developments in space exploration?",
  "similarity_score": 0.9234,
  "result": [ "..." ],
  "dominant_cluster": 12,
  "latency_ms": 3.14
}
```

### `GET /health` – Health check

```bash
curl -s http://localhost:8000/health | python -m json.tool
```

```json
{
  "status": "ok",
  "documents_indexed": 19997,
  "clusters": 30,
  "vector_dimension": 384,
  "cache_threshold": 0.90
}
```

### `GET /cache/stats` – Cache statistics

```bash
curl -s http://localhost:8000/cache/stats | python -m json.tool
```

```json
{
  "total_entries": 15,
  "hit_count": 8,
  "miss_count": 15,
  "hit_rate": 0.3478,
  "avg_similarity": 0.9435
}
```

### `DELETE /cache` – Flush cache

```bash
curl -s -X DELETE http://localhost:8000/cache | python -m json.tool
```

```json
{
  "message": "Cache flushed successfully."
}
```

### Interactive docs

Browse **http://localhost:8000/docs** for the auto-generated Swagger UI.

---

## How Cluster Count Was Chosen

We use **Gaussian Mixture Models** and select the optimal number of
components (K) by minimising **BIC** (Bayesian Information Criterion).

1. Embeddings are projected to 50 dimensions via PCA (to make GMM
   tractable in high-dimensional space).
2. GMMs with K = 5, 6, …, 30 are fitted with diagonal covariance.
3. BIC is computed for each K.  BIC = −2·log(L) + p·log(n), penalising
   complexity more than AIC.
4. The K with the lowest BIC is selected (typically around 20–30,
   reflecting the 20 underlying newsgroups).

Evidence is saved to `data/cluster_selection.json`.  Run the notebook
for a visual plot:

```bash
python notebooks/cluster_selection.py
```

---

## Experiments – Cache Threshold Tuning

```bash
# With server running on port 8000:
python experiments/tune_cache.py
```

This sends original queries, exact duplicates, and paraphrases through
the API and reports hit/miss rates and latency.  To test different
thresholds, restart the server with:

```bash
# Linux / macOS
CACHE_SIM_THRESH=0.85 python -m uvicorn app.main:app --port 8000

# Windows (PowerShell)
$env:CACHE_SIM_THRESH="0.85"; python -m uvicorn app.main:app --port 8000
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

All tests mock heavy-weight components (embedding model, FAISS, SQLite
data) and run in seconds without data artefacts.

**Test suite** (16 tests):
- `test_cache.py` – cosine helper (2), semantic cache ops (6)
- `test_api.py` – query miss/hit/top_k (3), empty query rejected (1),
  health (1), cache stats (1), cache flush (1)

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DATA_DIR` | `data` | Directory containing built artefacts |
| `CACHE_SIM_THRESH` | `0.90` | Cosine similarity threshold for cache hits |
| `TOP_K` | `10` | Default number of search results |

---

## Project Structure

```
├── README.md
├── requirements.txt
├── Dockerfile
├── .gitignore
├── app/
│   ├── main.py          # FastAPI entrypoint + lifespan
│   ├── api.py           # Route definitions (/query, /health, /cache)
│   ├── service.py       # Orchestration layer (embed → cache → search)
│   └── models.py        # Pydantic v2 request/response schemas
├── core/
│   ├── preprocessing.py # Text cleaning pipeline
│   ├── embeddings.py    # Sentence-Transformer wrapper
│   ├── vector_store.py  # FAISS index + SQLite metadata store
│   ├── clustering.py    # GMM soft clustering + BIC sweep
│   ├── search.py        # Retrieval logic
│   └── cache.py         # Cluster-bucketed semantic cache
├── scripts/
│   ├── prepare_data.py  # Parse local 20_newsgroups/ → data/corpus.jsonl
│   └── build_index.py   # Compute embeddings, build index, fit GMM
├── experiments/
│   └── tune_cache.py    # Cache threshold sweep
├── notebooks/
│   ├── cluster_selection.py     # CLI evidence viewer
│   └── cluster_selection.ipynb  # Jupyter notebook
├── tests/
│   ├── test_cache.py    # Cache unit tests (8)
│   └── test_api.py      # API integration tests (8)
└── data/                # Generated artefacts (git-ignored)
    ├── corpus.jsonl
    ├── embeddings.npy
    ├── faiss.index
    ├── metadata.db
    ├── gmm_model.pkl
    ├── centroids.npy
    ├── cluster_probs.npy
    ├── cluster_selection.json
    └── cache.db
```

---

## Docker

```bash
docker build -t newsgroups-search .
docker run -p 8000:8000 newsgroups-search
```

The Dockerfile runs `prepare_data.py` and `build_index.py` at build time
so the image is ready to serve immediately.

---

## Dependency Pinning

Versions are pinned in `requirements.txt` to avoid known
incompatibilities:

| Package | Pin | Reason |
|---|---|---|
| `huggingface_hub` | `==0.23.5` | Last release with `cached_download` (required by `sentence-transformers==2.2.2`) |
| `sentence-transformers` | `==2.2.2` | Stable; known-compatible with the above hub version |
| `transformers` | `==4.36.2` | Requires `huggingface_hub>=0.19.3` – satisfied by 0.23.5 |

---

## Key Design Decisions

| Decision | Justification |
|---|---|
| **all-MiniLM-L6-v2** | 80 MB, 384-dim, fast on CPU, high STS accuracy |
| **FAISS IndexFlatIP** | Exact inner-product search; fast enough for ~20 k docs |
| **NumPy fallback** | Graceful degradation when faiss-cpu is unavailable |
| **GMM (diag covariance)** | Soft/fuzzy clusters + probabilistic assignment + scalable in 50-D |
| **BIC for K selection** | Penalises complexity; prefers interpretable K |
| **Cluster-bucketed cache** | Keeps per-lookup scans O(cache_size / K) |
| **SQLite for metadata + cache** | Zero-config, file-based, ships with Python |
| **CACHE_SIM_THRESH = 0.90** | Balanced: catches paraphrases, avoids false hits |
| **Latency tracking** | Every response includes `latency_ms` for observability |
| **Per-request top_k** | Callers control result count without server restart |
