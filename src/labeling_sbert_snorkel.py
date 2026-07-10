"""
labeling_sbert_snorkel.py

Scopo
-----
Costruisce l'asse semantico refinement <-> non-refinement (SemAxis, An et al.
2018) e proietta ogni U2 su di esso, producendo un axis_score per conversazione.
Questo score sara' usato come UNA delle labeling function nella pipeline Snorkel
(vedi labeling_functions_snorkel.py).

Scelta metodologica (importante)
--------------------------------
L'asse e' costruito ESCLUSIVAMENTE da frasi-ancora definite a priori. NON usa i
U2 del gold set come semi. Questo evita ogni contaminazione: il dev e il test
gold restano giudici completamente indipendenti dell'asse.
(In un secondo momento sara' possibile arricchire il polo refinement con semi
reali presi da un mini gold set SEPARATO, disgiunto da dev e test.)

Tecnica: Transformer (Vaswani 2017) -> Sentence-BERT (Reimers & Gurevych 2019)
-> SemAxis (An et al. 2018), adattato da parole a frasi/messaggi.

Input
-----
- dataset_full.parquet  (colonne: conversation_id, has_u2, u2_text)

Output
------
- sbert_axis_snorkel.parquet  (conversation_id, axis_score)

Esecuzione (locale, dalla root del progetto)
--------------------------------------------
    python src/labeling_sbert_snorkel.py

I percorsi sono relativi alla root del progetto; se lanci da altrove, modifica
DATA_PATH e OUT_PATH qui sotto oppure passali come variabili d'ambiente.
"""

import os
import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Output UTF-8 (evita crash su console Windows cp1252 con gli accenti).
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# CONFIG (path relativi alla root del progetto; override via variabili d'ambiente)
# ---------------------------------------------------------------------------
DATA_PATH = os.environ.get("SBERT_DATA_PATH", "data/processed/dataset_full.parquet")
OUT_PATH = os.environ.get("SBERT_OUT_PATH", "data/processed/sbert_axis_snorkel.parquet")

# Modello leggero multilingue (scelta validata; il modello pesante non dava
# guadagni reali). Fissato per nome cosi' e' identico in locale e su Colab.
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

BATCH_SIZE = 64

# ---------------------------------------------------------------------------
# SEMI: solo frasi-ancora definite a priori (nessun seme dal gold)
# ---------------------------------------------------------------------------
REFINE_OPERATIONALIZED = [
    # Correzione esplicita / errore.
    "no, non è quello che intendevo", "non è corretto", "hai sbagliato",
    "intendevo un'altra cosa", "no, that's not what I meant", "that's wrong",
    "that's not what I asked",
    # Richiesta di rifare / riscrivere / riformattare.
    "rifallo", "riscrivilo meglio", "correggi questo", "redo it",
    "riformatta", "formatta meglio", "riscrivi in un altro modo",
    # Incompletezza / interruzione.
    "manca una parte", "ti sei fermato troppo presto",
    "non hai risposto alla domanda", "non hai finito", "you missed something",
    "you stopped too early", "fermati", "no aspetta", "aspetta un attimo",
    # Richiesta di maggior rigore / completezza.
    "fammi vedere tutti i passaggi", "spiega meglio nel dettaglio",
    "sii più preciso",
    # Segnalazione di problema fattuale.
    "questo non funziona, controlla l'errore",
    "il risultato è sbagliato, ricontrolla",
    "c'è un errore", "qui c'è un errore", "hai fatto un errore",
    # Dubbio / messa in discussione.
    "sei sicuro?", "sei sicuro di questo?", "non sono sicuro sia giusto",
    # Richieste di chiarimento / incomprensione.
    "cosa intendi?", "non ho capito", "non hai capito",
    "puoi spiegare meglio?", "what do you mean?", "I don't understand",
]

NONREFINE_SEEDS = [
    "perfetto, grazie", "ottimo, va bene così", "chiaro, grazie mille",
    "adesso parliamo di altro", "ho una nuova domanda", "perfect, thank you",
    "great, that works", "now something different",
]


# ---------------------------------------------------------------------------
# Funzioni
# ---------------------------------------------------------------------------
def normalize(vectors):
    """L2-normalizza ogni riga (vettore unitario)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def build_axis(model, refine_seeds, nonref_seeds):
    """Costruisce il vettore-asse unitario dai due poli di semi.

    axis = centroide(refine) - centroide(nonref), poi normalizzato.
    Un U2 proiettato su questo asse ha score > 0 se pende verso il polo
    refinement, < 0 verso il polo non-refinement.
    """
    refine_vecs = normalize(model.encode(refine_seeds))
    nonref_vecs = normalize(model.encode(nonref_seeds))
    axis = refine_vecs.mean(axis=0) - nonref_vecs.mean(axis=0)
    return axis / np.linalg.norm(axis)


def main():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(
            f"Input non trovato: {DATA_PATH}\n"
            "Lancia dalla root del progetto o imposta SBERT_DATA_PATH."
        )

    print(f"Carico il modello: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    full = pd.read_parquet(
        DATA_PATH, columns=["conversation_id", "has_u2", "u2_text"]
    )
    full = full[full["has_u2"]].copy().reset_index(drop=True)
    print(f"Conversazioni con U2: {len(full)}")

    print(f"Costruisco l'asse ({len(REFINE_OPERATIONALIZED)} semi refinement, "
          f"{len(NONREFINE_SEEDS)} semi non-refinement)...")
    axis = build_axis(model, REFINE_OPERATIONALIZED, NONREFINE_SEEDS)

    print(f"Embedding di {len(full)} messaggi U2...")
    u2_vecs = normalize(
        model.encode(full["u2_text"].tolist(),
                     show_progress_bar=True, batch_size=BATCH_SIZE)
    )

    # Proiezione sull'asse: prodotto scalare tra U2 normalizzato e asse unitario.
    axis_score = u2_vecs @ axis

    out = pd.DataFrame({
        "conversation_id": full["conversation_id"],
        "axis_score": axis_score,
    })

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nSalvato -> {OUT_PATH}")
    print(f"axis_score: min={axis_score.min():.3f}  max={axis_score.max():.3f}  "
          f"media={axis_score.mean():.3f}  std={axis_score.std():.3f}")
    print("Fatto. La soglia di binarizzazione sara' scelta sul dev in "
          "labeling_functions_snorkel.py.")


if __name__ == "__main__":
    main()
