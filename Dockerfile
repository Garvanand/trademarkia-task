# ─────────────────────────────────────────────────────────────────────
# Dockerfile – 20 Newsgroups Semantic Search Service
#
# Multi-stage build:
#   1. Install Python dependencies.
#   2. Download dataset and build index (offline step).
#   3. Start uvicorn on port 8000.
#
# Build:   docker build -t newsgroups-search .
# Run:     docker run -p 8000:8000 newsgroups-search
# ─────────────────────────────────────────────────────────────────────

FROM python:3.11-slim AS base

WORKDIR /app

# Install system deps for numpy / faiss (minimal)
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

# ── Install Python packages ─────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy source code ────────────────────────────────────────────────
COPY . .

# ── Build data artefacts (runs at image build time) ─────────────────
RUN python scripts/prepare_data.py && \
    python scripts/build_index.py

# ── Expose port and run server ──────────────────────────────────────
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
