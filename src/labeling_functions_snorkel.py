"""
labeling_functions_snorkel.py  (FILE 4)

Scopo
-----
Assembla la LABEL MATRIX di Snorkel: legge i tre segnali gia' calcolati
(SBERT, NLI, lessicale), li trasforma in voti secondo la convenzione Snorkel,
e produce una matrice (n_conversazioni x 3) pronta per il LabelModel.

Convenzione Snorkel per i voti
------------------------------
  -1 = ABSTAIN (astensione)
   0 = NON-refinement
   1 = REFINEMENT

Le tre labeling function
------------------------
  LF_sbert    : axis_score >= soglia -> 1, altrimenti 0   (densa, mai astiene)
  LF_nli      : nli_score  >= soglia -> 1, altrimenti 0   (densa, mai astiene)
  LF_lexical  : lexical_vote e' gia' {1, -1}              (sparsa, 1 o astensione)

Soglie
------
Default = soglie NATURALI, non tarate sul gold:
  - SBERT: 0.0  (punto neutro geometrico dell'asse: sopra pende verso refine)
  - NLI:   0.5  (equiprobabilita' entailment/contradiction dopo rinormalizz.)
Scelta metodologica: soglie naturali -> non consumano il dev, sono giustificabili
a priori, e riducono il rischio di overfitting del dev (piccolo). Se il label
model desse risultati scadenti, si possono aggiustare GROSSOLANAMENTE sul dev,
documentandolo. Override via SBERT_THR / NLI_THR (variabili d'ambiente).

Input (data/processed/)
-----------------------
  sbert_axis_snorkel.parquet   (conversation_id, axis_score)
  nli_scores_snorkel.parquet   (conversation_id, nli_score)
  lexical_votes_snorkel.parquet(conversation_id, lexical_vote)  [gia' {1,-1}]

Output
------
  label_matrix_snorkel.parquet
    (conversation_id, lf_sbert, lf_nli, lf_lexical)

Esecuzione (locale, dalla root):
    python src/labeling_functions_snorkel.py
"""

import os
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = "data/processed"
SBERT_PATH = f"{DATA_DIR}/sbert_axis_snorkel.parquet"
NLI_PATH = f"{DATA_DIR}/nli_scores_snorkel.parquet"
LEX_PATH = f"{DATA_DIR}/lexical_votes_snorkel.parquet"
OUT_PATH = f"{DATA_DIR}/label_matrix_snorkel.parquet"

# Soglie naturali (override via env).
SBERT_THR = float(os.environ.get("SBERT_THR", "0.0"))
NLI_THR = float(os.environ.get("NLI_THR", "0.5"))

ABSTAIN, NONREF, REFINE = -1, 0, 1


def main():
    for p in (SBERT_PATH, NLI_PATH, LEX_PATH):
        if not os.path.exists(p):
            raise SystemExit(f"Manca l'ingrediente: {p}")

    sbert = pd.read_parquet(SBERT_PATH)     # conversation_id, axis_score
    nli = pd.read_parquet(NLI_PATH)         # conversation_id, nli_score
    lex = pd.read_parquet(LEX_PATH)         # conversation_id, lexical_vote

    # Merge sui tre segnali. inner: teniamo le conversazioni presenti in tutti.
    m = sbert.merge(nli, on="conversation_id", how="inner") \
             .merge(lex, on="conversation_id", how="inner")
    print(f"Conversazioni con tutti e tre i segnali: {len(m)}")
    if len(m) != len(sbert):
        print(f"[nota] SBERT ne aveva {len(sbert)}: "
              f"{len(sbert)-len(m)} perse nel merge (id non allineati).")

    # LF dense: soglia -> {0,1}
    m["lf_sbert"] = (m["axis_score"] >= SBERT_THR).astype(int)
    m["lf_nli"] = (m["nli_score"] >= NLI_THR).astype(int)

    # LF lessicale: gia' {1,-1}. Assicuriamo che non contenga 0 per errore.
    lex_vals = set(m["lexical_vote"].unique())
    if not lex_vals.issubset({REFINE, ABSTAIN}):
        raise SystemExit(f"lexical_vote contiene valori inattesi: {lex_vals} "
                         f"(atteso solo {{1, -1}}).")
    m["lf_lexical"] = m["lexical_vote"].astype(int)

    out = m[["conversation_id", "lf_sbert", "lf_nli", "lf_lexical"]].copy()
    os.makedirs(DATA_DIR, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    # --- Diagnostica: copertura e distribuzione voti per LF ---
    print(f"\nSoglie usate: SBERT>={SBERT_THR}, NLI>={NLI_THR}")
    print(f"\n{'LF':<12}{'vota 1':>9}{'vota 0':>9}{'astiene':>9}")
    for lf in ["lf_sbert", "lf_nli", "lf_lexical"]:
        v1 = int((out[lf] == REFINE).sum())
        v0 = int((out[lf] == NONREF).sum())
        va = int((out[lf] == ABSTAIN).sum())
        print(f"{lf:<12}{v1:>9}{v0:>9}{va:>9}")

    # --- Accordo grezzo tra le LF dense (contesto, non e' correlazione vera) ---
    agree = (out["lf_sbert"] == out["lf_nli"]).mean()
    print(f"\nAccordo grezzo SBERT vs NLI: {agree:.1%} "
          f"(la correlazione vera la stima il LabelModel)")

    print(f"\nSalvato -> {OUT_PATH}")


if __name__ == "__main__":
    main()
