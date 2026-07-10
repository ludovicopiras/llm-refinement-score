"""
run_label_model_snorkel.py  (FILE 5)

Scopo
-----
Addestra il LabelModel di Snorkel sulla label matrix (3 LF), produce le etichette
probabilistiche, le binarizza, valuta contro il majority vote, e salva le
etichette finali di refinement per la Fase 3.

Pipeline
--------
1. Carica la label matrix (lf_sbert, lf_nli, lf_lexical).
2. Addestra LabelModel (seed fisso -> riproducibile).
3. Diagnostica LF: coverage, overlaps, conflicts, pesi appresi, correlazione.
4. Valutazione sul DEV (gold_fresh): AUC del LabelModel vs Majority Vote
   -> replica in piccolo del confronto label-model-vs-media del paper.
5. Binarizza a 0.5 -> etichette finali su tutto il dataset.
6. Valutazione finale sul TEST (~200), UNA VOLTA SOLA.

Convenzione voti: -1 abstain, 0 non-refine, 1 refine.

Input:
  data/processed/label_matrix_snorkel.parquet  (conversation_id, lf_sbert, lf_nli, lf_lexical)
  data/processed/gold_fresh.csv                 (DEV: conversation_id, annotation)
  data/processed/gold_set_annotated.csv         (TEST ~200; opzionale, per la valutazione finale)

Output:
  data/processed/labels_snorkel.csv             (conversation_id, refinement, prob_refine)

Esecuzione (locale, dalla root):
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
TEST_PATH = f"{DATA_DIR}/gold_test.csv"   # metti None se non esiste
OUT_PATH = f"{DATA_DIR}/labels_snorkel.csv"

LF_COLS = ["lf_sbert", "lf_nli", "lf_lexical"]
LABEL_COL = "annotation"
ID_COL = "conversation_id"
REFINE_LABEL = "correggi"
SEED = 42
BIN_THR = 0.5      # binarizzazione dell'etichetta finale


def load_gold_binary(path):
    """Carica un gold, binarizza (correggi=1, resto=0), esclude 'incerto'."""
    g = pd.read_csv(path, encoding="utf-8-sig")
    if LABEL_COL not in g.columns:
        raise SystemExit(f"{path}: colonna '{LABEL_COL}' assente. "
                         f"Colonne: {list(g.columns)}")
    g = g[g[LABEL_COL] != "incerto"].copy()
    g["y"] = (g[LABEL_COL] == REFINE_LABEL).astype(int)
    return g[[ID_COL, "y"]]


def evaluate(name, prob_refine, ids, gold):
    """AUC + F1 di un set di probabilita' contro un gold binario."""
    d = pd.DataFrame({ID_COL: ids, "p": prob_refine}).merge(gold, on=ID_COL, how="inner")
    if d["y"].nunique() < 2:
        print(f"  {name}: una sola classe nel gold, AUC non calcolabile")
        return
    auc = roc_auc_score(d["y"], d["p"])
    f1 = f1_score(d["y"], (d["p"] >= BIN_THR).astype(int))
    print(f"  {name:<22} n={len(d):<4} AUC={auc:.3f}  F1@{BIN_THR}={f1:.3f}")


def main():
    # Import robusto: in versioni diverse di snorkel i percorsi cambiano.
    # NON mascheriamo l'errore reale (prima stampava un fuorviante "non installato").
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
        raise SystemExit(f"Manca la label matrix: {MATRIX_PATH} "
                         "(esegui prima labeling_functions_snorkel.py)")

    mat = pd.read_parquet(MATRIX_PATH)
    ids = mat[ID_COL].values
    L = mat[LF_COLS].values.astype(int)   # [n, 3] con valori in {-1,0,1}
    print(f"Label matrix: {L.shape[0]} conversazioni x {L.shape[1]} LF")

    # --- Diagnostica LF (coverage, overlaps, conflicts) ---
    print("\n--- LFAnalysis ---")
    print(LFAnalysis(L).lf_summary(est_weights=None).to_string())

    # --- Correlazione tra le colonne LF (Esempio 3.1 del paper) ---
    print("\n--- Correlazione tra LF (Pearson sui voti) ---")
    print(pd.DataFrame(L, columns=LF_COLS).corr().round(2).to_string())
    print("(valori alti = LF ridondanti: il paper avverte di non doppio-contarle)")

    # --- Addestra il LabelModel (cardinality=2: refine / non-refine) ---
    print("\n--- Addestramento LabelModel ---")
    label_model = LabelModel(cardinality=2, verbose=False)
    label_model.fit(L, seed=SEED, n_epochs=500, log_freq=100)

    weights = label_model.get_weights()
    print("Pesi appresi (affidabilita' stimata per LF, senza gold):")
    for lf, w in zip(LF_COLS, weights):
        print(f"  {lf:<12} {w:.3f}")

    # Probabilita' P(refine) su tutto il dataset (colonna 1).
    proba_lm = label_model.predict_proba(L)[:, 1]

    # Majority vote come confronto (baseline "media non pesata").
    mv = MajorityLabelVoter(cardinality=2)
    proba_mv = mv.predict_proba(L)[:, 1]

    # --- Valutazione sul DEV ---
    print("\n--- Valutazione sul DEV (gold_fresh) ---")
    dev = load_gold_binary(DEV_PATH)
    evaluate("LabelModel", proba_lm, ids, dev)
    evaluate("MajorityVote", proba_mv, ids, dev)
    print("  (se LabelModel ~ MajorityVote: atteso con poche LF dense, "
          "vedi Sez. 3 del paper sui regimi di densita')")

    # --- Etichette finali (binarizzate) ---
    refinement = (proba_lm >= BIN_THR).astype(int)
    out = pd.DataFrame({
        ID_COL: ids,
        "refinement": refinement,
        "prob_refine": proba_lm,
    })
    out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    pos = int(refinement.sum())
    print(f"\nEtichette finali: refine={pos} ({pos/len(out):.1%}), "
          f"non-refine={len(out)-pos}")
    print(f"Salvato -> {OUT_PATH}")

    # --- Valutazione finale sul TEST (una volta sola) ---
    if TEST_PATH and os.path.exists(TEST_PATH):
        print("\n--- Valutazione FINALE sul TEST (~200) [una volta sola] ---")
        test = load_gold_binary(TEST_PATH)
        evaluate("LabelModel (TEST)", proba_lm, ids, test)
        evaluate("MajorityVote (TEST)", proba_mv, ids, test)
    else:
        print(f"\n[nota] TEST set non trovato in {TEST_PATH}: "
              "valutazione finale saltata. Impostala quando disponibile.")


if __name__ == "__main__":
    main()
