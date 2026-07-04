"""
make_provisional_labels.py

Purpose
-------
Produce PROVISIONAL refinement labels so that Phase 3 can start building and
testing its pipeline before the final labeling method is chosen. These labels
are a PLACEHOLDER: results computed on them have no scientific meaning yet. They
exist only so the Phase-3 code can run end-to-end on realistically-shaped labels.

How the labels are made
-----------------------
- Score: the SBERT axis score (axis_score), the best validated signal so far.
- Threshold: axis_score = 0, the NATURAL neutral point of the axis. The axis is
  built as (refinement_pole_centroid - non_refinement_pole_centroid), so a score
  above 0 leans toward the refinement pole and below 0 toward the non-refinement
  pole. Using 0 needs no arbitrary parameter and does NOT touch the gold set.
  (For reference the script also prints where an Otsu threshold would fall, as a
  diagnostic; it is not used.)

Output
------
- data/processed/labels_provisional.csv  (conversation_id, refinement)
  Phase 3 obtains the full labeled dataset by merging this on conversation_id
  with dataset_full.parquet. When the final labels are ready, replace this file
  and re-merge; Phase 3 code does not change.

Run from the project root:
    python src/make_provisional_labels.py
"""

import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

SIGNALS_PATH = "data/processed/sbert_signals.parquet"
OUT_PATH = "data/processed/labels_provisional.csv"

SCORE_COL = "axis_score"
THRESHOLD = 0.0  # natural neutral point of the axis


def otsu_threshold(values, bins=256):
    """Otsu's method: threshold that best separates the score histogram into two
    groups (max between-class variance). Printed only as a diagnostic."""
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    total = hist.sum()
    w0 = np.cumsum(hist)
    w1 = total - w0
    valid = (w0 > 0) & (w1 > 0)
    mean_total = (hist * centers).sum()
    cum_mean = np.cumsum(hist * centers)
    mu0 = np.where(w0 > 0, cum_mean / np.where(w0 > 0, w0, 1), 0)
    mu1 = np.where(w1 > 0, (mean_total - cum_mean) / np.where(w1 > 0, w1, 1), 0)
    between = w0 * w1 * (mu0 - mu1) ** 2
    between[~valid] = -1
    return centers[int(np.argmax(between))]


def main():
    sig = pd.read_parquet(SIGNALS_PATH)
    if SCORE_COL not in sig.columns:
        raise ValueError(f"{SCORE_COL} not in {SIGNALS_PATH}")

    n = len(sig)
    sig["refinement"] = (sig[SCORE_COL] >= THRESHOLD).astype(int)

    out = sig[["conversation_id", "refinement"]].copy()
    out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    n_pos = int(out["refinement"].sum())
    otsu = otsu_threshold(sig[SCORE_COL].values)

    print("PROVISIONAL labels (placeholder — not scientifically meaningful yet)")
    print(f"  rows: {n}")
    print(f"  threshold: {SCORE_COL} >= {THRESHOLD} (natural neutral point)")
    print(f"  refinement=1: {n_pos} ({n_pos/n:.1%})  |  refinement=0: {n-n_pos}")
    print(f"  [diagnostic] Otsu threshold would be at {otsu:.4f} "
          f"(not used; for comparison)")
    print(f"  saved -> {OUT_PATH}")
    print("\nPhase 3: merge this on conversation_id with dataset_full.parquet.")
    print("Replace this file with the final labels when ready (same format).")


if __name__ == "__main__":
    main()
