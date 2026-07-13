"""
Semantic axis labeling function (SemAxis, An et al. 2018).

Builds a refinement <-> non-refinement axis from a-priori anchor phrases using
Sentence-BERT embeddings, then projects each U2 onto it to produce an axis_score.

Input:  data/processed/dataset_full.parquet
Output: data/processed/sbert_axis_snorkel.parquet  (conversation_id, axis_score)

Run from the project root:
    python src/labeling_sbert_snorkel.py
"""

import os
import sys

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# UTF-8 output (prevents crashes on Windows cp1252 consoles with accented chars).
sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# CONFIG (paths relative to the project root; override via env variables)
# ---------------------------------------------------------------------------
DATA_PATH = os.environ.get("SBERT_DATA_PATH", "data/processed/dataset_full.parquet")
OUT_PATH = os.environ.get("SBERT_OUT_PATH", "data/processed/sbert_axis_snorkel.parquet")

# Lightweight multilingual model: validated choice, the larger model gave no
# real gains. Pinned by name so it is identical locally and on Colab.
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

BATCH_SIZE = 64

# ---------------------------------------------------------------------------
# ANCHOR PHRASES: defined a priori, no seeds taken from the gold set
# ---------------------------------------------------------------------------
REFINE_OPERATIONALIZED = [
    # Explicit correction / error.
    "no, non è quello che intendevo", "non è corretto", "hai sbagliato",
    "intendevo un'altra cosa", "no, that's not what I meant", "that's wrong",
    "that's not what I asked",
    # Request to redo / rewrite / reformat.
    "rifallo", "riscrivilo meglio", "correggi questo", "redo it",
    "riformatta", "formatta meglio", "riscrivi in un altro modo",
    # Incompleteness / interruption.
    "manca una parte", "ti sei fermato troppo presto",
    "non hai risposto alla domanda", "non hai finito", "you missed something",
    "you stopped too early", "fermati", "no aspetta", "aspetta un attimo",
    # Request for more rigour / completeness.
    "fammi vedere tutti i passaggi", "spiega meglio nel dettaglio",
    "sii più preciso",
    # Factual problem reported.
    "questo non funziona, controlla l'errore",
    "il risultato è sbagliato, ricontrolla",
    "c'è un errore", "qui c'è un errore", "hai fatto un errore",
    # Doubt / challenge.
    "sei sicuro?", "sei sicuro di questo?", "non sono sicuro sia giusto",
    # Clarification requests / misunderstanding.
    "cosa intendi?", "non ho capito", "non hai capito",
    "puoi spiegare meglio?", "what do you mean?", "I don't understand",
]

NONREFINE_SEEDS = [
    "perfetto, grazie", "ottimo, va bene così", "chiaro, grazie mille",
    "adesso parliamo di altro", "ho una nuova domanda", "perfect, thank you",
    "great, that works", "now something different",
]


def normalize(vectors):
    """L2-normalize each row (unit vector)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def build_axis(model, refine_seeds, nonref_seeds):
    """Build the unit axis vector from the two anchor poles.

    axis = centroid(refine) - centroid(nonref), then normalized.
    A U2 projected onto this axis scores > 0 if it leans toward the refinement
    pole, < 0 toward the non-refinement pole.
    """
    refine_vecs = normalize(model.encode(refine_seeds))
    nonref_vecs = normalize(model.encode(nonref_seeds))
    axis = refine_vecs.mean(axis=0) - nonref_vecs.mean(axis=0)
    return axis / np.linalg.norm(axis)


def main():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(
            f"Input not found: {DATA_PATH}\n"
            "Run from the project root or set SBERT_DATA_PATH."
        )

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    full = pd.read_parquet(
        DATA_PATH, columns=["conversation_id", "has_u2", "u2_text"]
    )
    full = full[full["has_u2"]].copy().reset_index(drop=True)
    print(f"Conversations with U2: {len(full)}")

    print(f"Building the axis ({len(REFINE_OPERATIONALIZED)} refinement anchors, "
          f"{len(NONREFINE_SEEDS)} non-refinement anchors)...")
    axis = build_axis(model, REFINE_OPERATIONALIZED, NONREFINE_SEEDS)

    print(f"Embedding {len(full)} U2 messages...")
    u2_vecs = normalize(
        model.encode(full["u2_text"].tolist(),
                     show_progress_bar=True, batch_size=BATCH_SIZE)
    )

    # Projection onto the axis: dot product between normalized U2 and unit axis.
    axis_score = u2_vecs @ axis

    out = pd.DataFrame({
        "conversation_id": full["conversation_id"],
        "axis_score": axis_score,
    })

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nSaved -> {OUT_PATH}")
    print(f"axis_score: min={axis_score.min():.3f}  max={axis_score.max():.3f}  "
          f"mean={axis_score.mean():.3f}  std={axis_score.std():.3f}")
    print("Done. The binarization threshold is applied in "
          "labeling_functions_snorkel.py.")


if __name__ == "__main__":
    main()
