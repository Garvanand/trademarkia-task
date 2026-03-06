#!/usr/bin/env python3
"""
notebooks/cluster_selection.py – Cluster count selection evidence.

This script loads the BIC/AIC evidence saved by `scripts/build_index.py`
and prints a summary table.  It can also generate a matplotlib plot
(if matplotlib is available) showing BIC and AIC as a function of K.

Run after `scripts/build_index.py`:
    python notebooks/cluster_selection.py

The cluster count is chosen by **minimising BIC** (Bayesian Information
Criterion).  BIC penalises model complexity more than AIC, favouring
simpler (fewer-cluster) models when the improvement in fit is marginal.
This is appropriate here because:
  • We want clusters that are *interpretable* (not just good density
    estimators).
  • Over-segmenting a 20-topic dataset into 50+ clusters would make
    the cache bucketing less effective (too many tiny buckets).

Typical result on the 20 Newsgroups dataset:
  The BIC curve drops steeply from K=5 to ~K=15, then flattens.  The
  minimum is usually near K=18–22, reflecting the 20 ground-truth
  newsgroups (but not exactly 20, because some groups share vocabulary,
  e.g. sci.* topics overlap).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DATA_DIR = Path("data")
EVIDENCE_PATH = DATA_DIR / "cluster_selection.json"


def main() -> None:
    if not EVIDENCE_PATH.exists():
        print(f"ERROR: {EVIDENCE_PATH} not found.  Run scripts/build_index.py first.")
        sys.exit(1)

    with open(EVIDENCE_PATH) as f:
        ev = json.load(f)

    k_range = ev["k_range"]
    bics = ev["bics"]
    aics = ev["aics"]
    best_k = ev["best_k"]

    # ── Table ───────────────────────────────────────────────────────────
    print("=" * 50)
    print("  Cluster Selection Evidence (GMM + BIC/AIC)")
    print("=" * 50)
    print(f"  {'K':>4}  {'BIC':>14}  {'AIC':>14}")
    print("  " + "-" * 36)
    for k, bic, aic in zip(k_range, bics, aics):
        marker = " <-- best" if k == best_k else ""
        print(f"  {k:>4}  {bic:>14.1f}  {aic:>14.1f}{marker}")

    print()
    print(f"  Selected K = {best_k}  (lowest BIC)")
    print()

    # ── Optional plot ───────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(k_range, bics, "o-", label="BIC", linewidth=2)
        ax.plot(k_range, aics, "s--", label="AIC", linewidth=2, alpha=0.7)
        ax.axvline(best_k, color="red", linestyle=":", label=f"Best K={best_k}")
        ax.set_xlabel("Number of clusters (K)")
        ax.set_ylabel("Information Criterion")
        ax.set_title("Cluster Selection: BIC & AIC vs. K")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        plot_path = DATA_DIR / "cluster_selection_plot.png"
        fig.savefig(plot_path, dpi=150)
        print(f"  Plot saved to {plot_path}")
    except ImportError:
        print("  (matplotlib not installed – skipping plot)")


if __name__ == "__main__":
    main()
