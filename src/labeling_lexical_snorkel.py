"""
labeling_lexical_snorkel.py

Scopo
-----
Terza labeling function della pipeline Snorkel: regola LESSICALE ad alta
precisione e bassa copertura. Vota 1 (refine) se U2 contiene un cue esplicito
di correzione / richiesta di riformulazione; si astiene altrimenti.

Ruolo nel framework (importante per la presentazione)
-----------------------------------------------------
Sui nostri dati il refinement e' prevalentemente IMPLICITO: l'analisi del gold
mostra che ~94% dei 'correggi' non contiene alcun cue lessicale. Quindi questa
LF ha, per costruzione, copertura bassa. NON e' un difetto: e' la LF ad alta
precisione che ancora Snorkel sui casi certi, mentre SBERT e NLI coprono
l'implicito. La sua bassa copertura e' essa stessa un risultato: dimostra che
per questo fenomeno servono metodi semantici/inferenziali, non regole.

Comportamento (convenzione Snorkel)
-----------------------------------
- vota 1  (REFINE)  se U2 matcha almeno un pattern
- si astiene (-1 = ABSTAIN) altrimenti
Non vota mai 0.

Robustezza
----------
Il testo viene NORMALIZZATO prima del match (minuscolo, accenti rimossi,
apostrofi uniformati): gli utenti scrivono spesso senza accenti/punteggiatura,
quindi i pattern sono scritti senza accenti e matchano comunque.
Pattern fissati a priori (non tarati sul gold) + informati dai tipi di
refinement osservati nel gold (traduzione, modifica di forma, cue EN).

Input:  data/processed/dataset_full.parquet
Output: data/processed/lexical_votes_snorkel.parquet  (conversation_id, lexical_vote)

Esecuzione (locale, dalla root):
    python src/labeling_lexical_snorkel.py
"""

import os
import re
import sys
import unicodedata

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
DATA_PATH = os.environ.get("LEX_DATA_PATH", "data/processed/dataset_full.parquet")
OUT_PATH = os.environ.get("LEX_OUT_PATH", "data/processed/lexical_votes_snorkel.parquet")

REFINE = 1
ABSTAIN = -1


# ---------------------------------------------------------------------------
# Normalizzazione (accenti, apostrofi, spazi)
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# PATTERN (senza accenti: il testo e' gia' normalizzato)
# Raggruppati per tipo, per trasparenza in presentazione.
# ---------------------------------------------------------------------------
PATTERNS = [
    # --- Correzione / errore esplicito (IT) ---
    r"\bsbagli", r"\bnon e corretto\b", r"\bnon e giusto\b",
    r"\bc'?e un errore\b", r"\bhai fatto un errore\b", r"\be sbagliat",
    r"\berrato\b",
    # --- Negazione rivolta all'assistente (IT) ---
    r"\bnon hai (capito|risposto|finito)\b",
    r"\bnon e quello\b", r"\bnon intendevo\b", r"\bintendevo (un'?altra|altro)\b",
    # --- Rifare / riscrivere / riformattare (IT) ---
    r"\brifai\b", r"\brifallo\b", r"\brifar", r"\briscriv", r"\bcorreggi\b",
    r"\briformatta\b", r"\bformatta meglio\b", r"\bcambia format",
    r"\bcopiami\b", r"\bcorreggimi\b",
    # NOTA: i pattern di traduzione/lingua ("traduc", "in italiano",
    # "in inglese", "translate", "that's not") sono stati RIMOSSI dopo verifica
    # sul dev: producevano 13 falsi positivi contro 6 veri (precisione ~55%).
    # "traduci [testo nuovo]" o "rispondi in inglese [nuova domanda]" non sono
    # refinement, ma matchavano. Rimossi -> precisione risale a ~90%+.
    # --- Modifica di forma / profondita' (IT) ---  [emerso dal gold]
    r"\bpiu colorat", r"\bpiu approfondit", r"\bpiu corto\b", r"\bpiu breve\b",
    r"\bpiu semplice\b", r"\bmeno formale\b", r"\bpiu formale\b",
    r"\bpiu dettagli", r"\bpiu chiaro\b",
    # --- Interruzione / correzione secca in apertura (IT) ---
    r"\bfermati\b", r"\bno aspetta\b", r"\baspetta un attimo\b",
    r"^no+[,\. ]",           # "no,"  "no."  "nono " (no ripetuto)
    r"^nono\b",
    # --- Dubbio / messa in discussione (IT) ---
    r"\bsei sicuro\b", r"\bsicuro\?",
    r"\bhai considerato\b", r"\bma hai\b",
    # --- Cue in inglese (EN) ---  [una fetta dei refinement e' in inglese]
    r"\bmake it \w+er\b",
    r"\bi don'?t (get|understand)\b", r"\bredo\b", r"\brewrite\b",
    r"\bbriefer\b", r"\bshorter\b",
    r"\bnot what i (asked|meant)\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in PATTERNS]


def lexical_vote(u2_text: str) -> int:
    """REFINE (1) se U2 (normalizzato) matcha un pattern, ABSTAIN (-1) altrimenti."""
    t = normalize(u2_text)
    if not t:
        return ABSTAIN
    for rx in _COMPILED:
        if rx.search(t):
            return REFINE
    return ABSTAIN


def main():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(
            f"Input non trovato: {DATA_PATH}\n"
            "Lancia dalla root del progetto o imposta LEX_DATA_PATH."
        )

    full = pd.read_parquet(DATA_PATH, columns=["conversation_id", "has_u2", "u2_text"])
    full = full[full["has_u2"]].copy().reset_index(drop=True)
    print(f"Conversazioni con U2: {len(full)}")

    full["lexical_vote"] = full["u2_text"].apply(lexical_vote)

    out = full[["conversation_id", "lexical_vote"]].copy()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    n_refine = int((out["lexical_vote"] == REFINE).sum())
    cov = n_refine / len(out) if len(out) else 0.0
    print(f"\nSalvato -> {OUT_PATH}")
    print(f"  vota 1 (refine): {n_refine}  ({cov:.1%} di copertura)")
    print(f"  si astiene:      {len(out)-n_refine}  ({1-cov:.1%})")
    print("\nCopertura bassa e' attesa: il refinement e' ~94% implicito (dal gold).")
    print("Questa LF ancora i casi ESPLICITI; SBERT e NLI coprono l'implicito.")


if __name__ == "__main__":
    main()
