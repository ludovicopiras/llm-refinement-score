"""
Trains Snorkel's LabelModel on the label matrix and produces the final labels.

Fits the LabelModel on the three LF votes (fixed seed for reproducibility),
prints LF diagnostics (coverage, overlaps, conflicts, learned weights), compares
against majority vote on the gold sets, and saves the binarized labels.

Vote convention: -1 = abstain, 0 = non-refinement, 1 = refinement.

Input:  data/processed/label_matrix_snorkel.parquet
        data/processed/gold_fresh.csv  (dev gold set, 400 annotated conversations)
        data/processed/gold_test.csv   (held-out test gold set, 400 annotated)
Output: data/processed/labels_snorkel.csv
        (conversation_id, refinement, prob_refine)

Run from the project root:
    python src/run_label_model_snorkel.py
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = "data/processed"
MATRIX_PATH = f"{DATA_DIR}/label_matrix_snorkel.parquet"
DEV_PATH = f"{DATA_DIR}/gold_fresh.csv"
TEST_PATH = f"{DATA_DIR}/gold_test.csv"
OUT_PATH = f"{DATA_DIR}/labels_snorkel.csv"

LF_COLS = ["lf_sbert", "lf_nli", "lf_lexical"]
LABEL_COL = "annotation"
ID_COL = "conversation_id"
REFINE_LABEL = "correggi"
SEED = 42
BIN_THR = 0.5      # binarization threshold for the final label


def load_gold_binary(path):
    """Load a gold set, binarize it (correggi = 1, everything else = 0),
    dropping the uncertain cases."""
    g = pd.read_csv(path, encoding="utf-8-sig")
    if LABEL_COL not in g.columns:
        raise SystemExit(f"{path}: column '{LABEL_COL}' not found. "
                         f"Columns: {list(g.columns)}")
    g = g[g[LABEL_COL] != "incerto"].copy()
    g["y"] = (g[LABEL_COL] == REFINE_LABEL).astype(int)
    return g[[ID_COL, "y"]]


def evaluate(name, prob_refine, ids, gold):
    """AUC and F1 of a set of probabilities against a binary gold set."""
    d = pd.DataFrame({ID_COL: ids, "p": prob_refine}).merge(gold, on=ID_COL, how="inner")
    if d["y"].nunique() < 2:
        print(f"  {name}: only one class in the gold set, AUC not computable")
        return
    auc = roc_auc_score(d["y"], d["p"])
    f1 = f1_score(d["y"], (d["p"] >= BIN_THR).astype(int))
    print(f"  {name:<22} n={len(d):<4} AUC={auc:.3f}  F1@{BIN_THR}={f1:.3f}")


def main():
    # Robust imports: module paths differ across snorkel versions.
    try:
        from snorkel.labeling.model import LabelModel
    except ImportError:
        from snorkel.labeling.model.label_model import LabelModel
    try:
        from snorkel.labeling import LFAnalysis
    except ImportError:
        from snorkel.labeling.analysis import LFAnalysis
    try:
        from snorkel.labeling import MajorityLabelVoter
    except ImportError:
        from snorkel.labeling.model.baselines import MajorityLabelVoter

    if not os.path.exists(MATRIX_PATH):
        raise SystemExit(f"Missing label matrix: {MATRIX_PATH} "
                         "(run labeling_functions_snorkel.py first)")

    mat = pd.read_parquet(MATRIX_PATH)
    ids = mat[ID_COL].values
    L = mat[LF_COLS].values.astype(int)   # [n, 3], values in {-1, 0, 1}
    print(f"Label matrix: {L.shape[0]} conversations x {L.shape[1]} LFs")

    # --- LF diagnostics (coverage, overlaps, conflicts) ---
    print("\n--- LFAnalysis ---")
    print(LFAnalysis(L).lf_summary(est_weights=None).to_string())

    # --- Correlation between the LF columns ---
    print("\n--- LF correlation (Pearson on the votes) ---")
    print(pd.DataFrame(L, columns=LF_COLS).corr().round(2).to_string())
    print("(high values = redundant LFs, which should not be double-counted)")

    # --- Fit the LabelModel (cardinality=2: refine / non-refine) ---
    print("\n--- Training the LabelModel ---")
    label_model = LabelModel(cardinality=2, verbose=False)
    label_model.fit(L, seed=SEED, n_epochs=500, log_freq=100)

    weights = label_model.get_weights()
    print("Learned weights (estimated LF reliability, no gold set involved):")
    for lf, w in zip(LF_COLS, weights):
        print(f"  {lf:<12} {w:.3f}")

    # P(refine) over the whole dataset (column 1).
    proba_lm = label_model.predict_proba(L)[:, 1]

    # Majority vote as a baseline (unweighted average).
    mv = MajorityLabelVoter(cardinality=2)
    proba_mv = mv.predict_proba(L)[:, 1]

    # --- Evaluation on the dev gold set ---
    print("\n--- Evaluation on the dev gold set ---")
    dev = load_gold_binary(DEV_PATH)
    evaluate("LabelModel", proba_lm, ids, dev)
    evaluate("MajorityVote", proba_mv, ids, dev)
    print("  (LabelModel ~ MajorityVote is expected with few dense LFs: "
          "see the density regimes in the Snorkel paper)")

    # --- Final labels (binarized) ---
    refinement = (proba_lm >= BIN_THR).astype(int)
    out = pd.DataFrame({
        ID_COL: ids,
        "refinement": refinement,
        "prob_refine": proba_lm,
    })
    out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    pos = int(refinement.sum())
    print(f"\nFinal labels: refine={pos} ({pos/len(out):.1%}), "
          f"non-refine={len(out)-pos}")
    print(f"Saved -> {OUT_PATH}")

    # --- Final evaluation on the held-out test gold set ---
    if TEST_PATH and os.path.exists(TEST_PATH):
        print("\n--- Final evaluation on the held-out test gold set ---")
        test = load_gold_binary(TEST_PATH)
        evaluate("LabelModel (TEST)", proba_lm, ids, test)
        evaluate("MajorityVote (TEST)", proba_mv, ids, test)
    else:
        print(f"\n[note] Test gold set not found at {TEST_PATH}: "
              "final evaluation skipped.")


if __name__ == "__main__":
    main()
