"""
labeling_classifier.py

Purpose
-------
Combine the three SBERT signals (axis_score, u2a1_sim, u1u2_sim) with a learned
logistic regression, and validate it HONESTLY on the FRESH gold set via
cross-validation. The fresh gold has 44 'correggi' that were never used as axis
seeds, so this is the first clean evaluation of the learned combination.

Why cross-validation
--------------------
Training and scoring on the same rows inflates the result. Stratified k-fold
trains on k-1 folds and scores the held-out fold, rotating; "stratified" keeps
the positive ratio stable per fold (needed under imbalance). The reported metrics
are computed on the out-of-fold predictions (each row scored by a model that did
not see it).

Metrics (matching the log's validation plan)
--------------------------------------------
- AUC-ROC and AUC-PR: threshold-free, the main numbers. AUC-PR is more
  informative under class imbalance (Saito & Rehmsmeier 2015).
- Precision / Recall / F1 at the threshold that MAXIMIZES F1. This is reported
  honestly as a BEST-CASE (oracle-threshold) operating point, since the threshold
  is chosen on the same data; the threshold-free AUCs are the robust anchors.

Calibrated expectation: on the fresh gold the individual signals are weak
(axis ~0.62; the two similarities at chance), so the combination cannot be much
higher. The value here is an honest, validated number, not a performance jump.

Inputs
------
- data/processed/sbert_signals.parquet
- data/processed/gold_fresh.csv

Run from the project root:
    python src/labeling_classifier.py
"""

import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_fscore_support,
                             precision_recall_curve)

sys.stdout.reconfigure(encoding="utf-8")

SIGNALS_PATH = "data/processed/sbert_signals.parquet"
GOLD_PATH = "data/processed/gold_fresh.csv"
FEATURES = ["axis_score", "u2a1_sim", "u1u2_sim"]
N_FOLDS = 5


def best_f1_threshold(y, scores):
    """Return (threshold, precision, recall, f1) at the F1-maximizing point."""
    prec, rec, thr = precision_recall_curve(y, scores)
    # precision_recall_curve returns one more prec/rec than thresholds.
    f1 = np.divide(2 * prec * rec, prec + rec,
                   out=np.zeros_like(prec), where=(prec + rec) > 0)
    best = np.argmax(f1[:-1]) if len(thr) > 0 else 0
    return thr[best], prec[best], rec[best], f1[best]


def main():
    signals = pd.read_parquet(SIGNALS_PATH)
    gold = pd.read_csv(GOLD_PATH, encoding="utf-8-sig")[
        ["conversation_id", "annotation"]]

    df = gold.merge(signals, on="conversation_id", how="left")
    df = df[df["annotation"] != "incerto"].dropna(subset=FEATURES).copy()
    df["y"] = (df["annotation"] == "correggi").astype(int)

    print(f"Fresh gold rows used (excl. incerto): {len(df)}")
    print(f"Positives (correggi): {df['y'].sum()}  "
          f"Negatives: {(df['y'] == 0).sum()}")

    X = df[FEATURES].values
    y = df["y"].values

    # Out-of-fold predictions via stratified CV.
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=7)
    oof = np.zeros(len(y))
    coefs = []
    for tr, te in skf.split(X, y):
        scaler = StandardScaler().fit(X[tr])
        clf = LogisticRegression(class_weight="balanced", max_iter=1000)
        clf.fit(scaler.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(scaler.transform(X[te]))[:, 1]
        coefs.append(clf.coef_[0])

    # Threshold-free metrics (the robust anchors).
    auc_roc = roc_auc_score(y, oof)
    auc_pr = average_precision_score(y, oof)

    # F1-optimal operating point (reported as best-case).
    thr, prec, rec, f1 = best_f1_threshold(y, oof)

    print("\n" + "=" * 60)
    print("CLASSIFIER — cross-validated on the FRESH gold set")
    print("=" * 60)
    print(f"  AUC-ROC : {auc_roc:.3f}   (threshold-free, main metric)")
    print(f"  AUC-PR  : {auc_pr:.3f}   (threshold-free, better under imbalance)")
    print(f"  Best-case operating point (F1-optimal threshold = {thr:.3f}):")
    print(f"    precision {prec:.3f} | recall {rec:.3f} | F1 {f1:.3f}")
    print("    (threshold chosen on the same data -> optimistic upper bound;")
    print("     the AUCs above are the robust numbers.)")

    # Single-signal AUC-ROC baselines on the same rows, for comparison.
    print("\nSingle-signal AUC-ROC (same fresh rows, for comparison):")
    for f in FEATURES:
        print(f"  {f:12s}: {roc_auc_score(y, df[f].values):.3f}")

    # Learned weights (averaged across folds).
    print("\nLearned feature weights (averaged, standardized):")
    for f, w in zip(FEATURES, np.mean(coefs, axis=0)):
        print(f"  {f:12s}: {w:+.3f}")


if __name__ == "__main__":
    main()
