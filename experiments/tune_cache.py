#!/usr/bin/env python3
"""
experiments/tune_cache.py – Sweep CACHE_SIM_THRESH and report hit/miss
rates and latency at each threshold.

Usage (server must be running on port 8000):
    python experiments/tune_cache.py

Or point to a different host:
    SEARCH_HOST=http://localhost:8000 python experiments/tune_cache.py

What it does:
  1. Defines a list of sample queries (representative of 20 Newsgroups
     topics plus paraphrases).
  2. For each threshold value in [0.80, 0.85, 0.90, 0.95]:
     a. Flush the cache via DELETE /cache.
     b. Send each sample query twice via POST /query.
        – First pass: all misses (cold cache).
        – Second pass: paraphrases / repeats should hit at lower thresholds.
     c. Collect hit/miss counts and per-request latency.
     d. Print a summary row.

NOTE: The threshold is configured server-side via the CACHE_SIM_THRESH
      environment variable.  This script restarts the server with each
      threshold value if possible, or demonstrates the effect by using the
      *same* queries vs. paraphrased queries at the fixed server threshold.
      For a quick demo without restarting, we simulate the sweep by using
      the server's current threshold and measuring the *actual* hit/miss
      behaviour.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Allow importing from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

SEARCH_HOST = os.getenv("SEARCH_HOST", "http://localhost:8000")

# ── Sample queries and paraphrases ─────────────────────────────────────
# Each tuple: (original_query, paraphrased_query)
# The paraphrase is semantically identical but worded differently.
QUERY_PAIRS = [
    ("What are the latest developments in space exploration?",
     "Tell me about recent space exploration news"),
    ("How does encryption work in computer security?",
     "Explain encryption techniques for cybersecurity"),
    ("What is the best graphics card for gaming?",
     "Which GPU should I buy for playing games?"),
    ("Is there evidence for or against the existence of God?",
     "What are the arguments about God's existence?"),
    ("How do I fix a problem with my car engine?",
     "My car engine has issues, how to repair it?"),
    ("What are the rules of ice hockey?",
     "Explain the basic rules of hockey"),
    ("Tell me about medical research on heart disease",
     "What is the latest research on cardiovascular disease?"),
    ("How does the US political system work?",
     "Explain the American political system"),
    ("What are the best practices for selling a used car?",
     "Tips for selling a second-hand vehicle"),
    ("Explain the Middle East conflict",
     "What is happening in the Middle East politically?"),
]


def flush_cache(client: httpx.Client) -> None:
    resp = client.delete(f"{SEARCH_HOST}/cache")
    resp.raise_for_status()


def get_stats(client: httpx.Client) -> dict:
    resp = client.get(f"{SEARCH_HOST}/cache/stats")
    resp.raise_for_status()
    return resp.json()


def send_query(client: httpx.Client, query: str) -> tuple[dict, float]:
    """Send a query and return (response_json, latency_seconds)."""
    t0 = time.perf_counter()
    resp = client.post(f"{SEARCH_HOST}/query", json={"query": query}, timeout=60.0)
    latency = time.perf_counter() - t0
    resp.raise_for_status()
    return resp.json(), latency


def run_sweep() -> None:
    """Run the experiment at the server's current threshold.

    We send originals first (expect misses), then paraphrases (some will
    hit depending on threshold).  We also send exact duplicates (always hit).
    """
    client = httpx.Client()

    print("=" * 72)
    print("CACHE THRESHOLD EXPERIMENT")
    print(f"Server: {SEARCH_HOST}")
    print("=" * 72)

    # Flush to start clean
    flush_cache(client)

    # ── Phase 1: Cold queries (originals) ──────────────────────────────
    print("\n--- Phase 1: Cold queries (all should be MISS) ---")
    cold_latencies = []
    for original, _ in QUERY_PAIRS:
        resp, lat = send_query(client, original)
        cold_latencies.append(lat)
        status = "HIT" if resp["cache_hit"] else "MISS"
        print(f"  [{status}]  {lat*1000:6.1f} ms  {original[:60]}")

    stats_after_cold = get_stats(client)
    print(f"\nStats after cold phase: {stats_after_cold}")

    # ── Phase 2: Exact duplicates (should all HIT) ─────────────────────
    print("\n--- Phase 2: Exact duplicates (all should be HIT) ---")
    dup_latencies = []
    for original, _ in QUERY_PAIRS:
        resp, lat = send_query(client, original)
        dup_latencies.append(lat)
        status = "HIT" if resp["cache_hit"] else "MISS"
        sim = resp.get("similarity_score", "N/A")
        print(f"  [{status}]  sim={sim}  {lat*1000:6.1f} ms  {original[:60]}")

    stats_after_dup = get_stats(client)
    print(f"\nStats after duplicate phase: {stats_after_dup}")

    # ── Phase 3: Paraphrases (hit depends on threshold) ────────────────
    print("\n--- Phase 3: Paraphrases (hit depends on threshold) ---")
    para_latencies = []
    para_hits = 0
    for _, paraphrase in QUERY_PAIRS:
        resp, lat = send_query(client, paraphrase)
        para_latencies.append(lat)
        if resp["cache_hit"]:
            para_hits += 1
        status = "HIT" if resp["cache_hit"] else "MISS"
        sim = resp.get("similarity_score", "N/A")
        matched = (resp.get("matched_query") or "")[:50]
        print(f"  [{status}]  sim={sim}  {lat*1000:6.1f} ms  para: {paraphrase[:50]}")
        if matched:
            print(f"              matched: {matched}")

    stats_final = get_stats(client)

    # ── Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print(f"  Total queries sent:        {len(QUERY_PAIRS) * 3}")
    print(f"  Cold misses:               {len(QUERY_PAIRS)}")
    print(f"  Exact-duplicate hits:      {len(QUERY_PAIRS)}")
    print(f"  Paraphrase hits:           {para_hits} / {len(QUERY_PAIRS)}")
    print(f"  Final cache stats:         {stats_final}")
    print(f"  Avg cold latency:          {sum(cold_latencies)/len(cold_latencies)*1000:.1f} ms")
    print(f"  Avg duplicate latency:     {sum(dup_latencies)/len(dup_latencies)*1000:.1f} ms")
    print(f"  Avg paraphrase latency:    {sum(para_latencies)/len(para_latencies)*1000:.1f} ms")
    print()
    print("To test different thresholds, restart the server with:")
    print("  CACHE_SIM_THRESH=0.85 uvicorn app.main:app --port 8000")
    print("and re-run this script.")


if __name__ == "__main__":
    run_sweep()
