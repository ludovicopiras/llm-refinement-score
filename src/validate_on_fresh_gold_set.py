"""
validate_on_fresh_gold_set.py

Purpose
-------
Single, central evaluation script. All labeling methods (SBERT, NLI) save a
per-conversation score to parquet; this script joins those scores to a gold set
and computes the metrics. No model is reloaded and nothing is recomputed -- the
gold set evaluates the scores, it does not change them, so this runs in a second.

By default it evaluates on the FRESH gold set (the unbiased judge). Point
GOLD_PATH to the development gold only if you want the (optimistic) dev numbers.

Metrics (per score column)
--------------------------
- AUC-ROC : threshold-free, the main metric.
- AUC-PR  : threshold-free, more informative under class imbalance
  (Saito & Rehmsmeier 2015).
- Precision / Recall / F1 at the F1-optimal threshold: an honest BEST-CASE
  operating point (threshold chosen on the same data -> optimistic upper bound;
  the AUCs are the robust numbers).

Reads whichever score files exist, so it works before or after running NLI.

Run from the project root:
    python src/validate_on_fresh_gold_set.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve)

sys.stdout.reconfigure(encoding="utf-8")

GOLD_PATH = "data/processed/gold_fresh.csv"

# (file, score columns) -- read only those that exist.
SCORE_FILES = [
    ("data/processed/sbert_signals.parquet",
     ["axis_score", "u2a1_sim", "u1u2_sim", "combined3"]),
    ("data/processed/sbert_axis_scores.parquet", ["refine_score"]),
    ("data/processed/nli_scores_default.parquet", ["nli_score"]),
]


def metrics(y, scores):
    """Return (auc_roc, auc_pr, precision, recall, f1, threshold)."""
    auc_roc = roc_auc_score(y, scores)
    auc_pr = average_precision_score(y, scores)
    prec, rec, thr = precision_recall_curve(y, scores)
    f1 = np.divide(2 * prec * rec, prec + rec,
                   out=np.zeros_like(prec), where=(prec + rec) > 0)
    i = int(np.argmax(f1[:-1])) if len(thr) > 0 else 0
    return auc_roc, auc_pr, prec[i], rec[i], f1[i], thr[i]


def main():
    gold = pd.read_csv(GOLD_PATH, encoding="utf-8-sig")[
        ["conversation_id", "annotation"]]
    print(f"Gold: {os.path.basename(GOLD_PATH)} ({len(gold)} rows)")
    print(f"Distribution:\n{gold['annotation'].value_counts().to_string()}")

    dev = gold[gold["annotation"] != "incerto"].copy()
    dev["y"] = (dev["annotation"] == "correggi").astype(int)
    print(f"\nEvaluation rows (excl. incerto): {len(dev)}  "
          f"(positives: {dev['y'].sum()})")

    print("\n" + "=" * 70)
    print("METRICS  (AUC-ROC / AUC-PR are robust; F1 is best-case at its optimal "
          "threshold)")
    print("=" * 70)
    print(f"{'signal':16s} {'AUC-ROC':>8s} {'AUC-PR':>8s} "
          f"{'prec':>6s} {'rec':>6s} {'F1':>6s}  n")

    for path, cols in SCORE_FILES:
        if not os.path.exists(path):
            continue
        scores = pd.read_parquet(path)
        merged = dev.merge(scores, on="conversation_id", how="left")
        for col in cols:
            if col not in merged.columns:
                continue
            sub = merged.dropna(subset=[col])
            if sub["y"].nunique() < 2:
                continue
            roc, pr, p, r, f1, _ = metrics(sub["y"].values, sub[col].values)
            print(f"{col:16s} {roc:8.3f} {pr:8.3f} {p:6.3f} {r:6.3f} "
                  f"{f1:6.3f}  {len(sub)}")

    print("\nBaseline AUC-PR (random) ~ positive rate = "
          f"{dev['y'].mean():.3f}. AUC-PR above this is informative.")


if __name__ == "__main__":
    main()
