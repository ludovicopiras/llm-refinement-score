"""
labeling_nli_snorkel.py

Scopo
-----
Seconda labeling function della pipeline Snorkel: score NLI zero-shot per ogni
conversazione, con la configurazione selezionata sul dev tra 42 candidate.

Configurazione congelata (vincitrice sul dev, AUC ~0.75)
-------------------------------------------------------
- modello:  Jiva/xlm-roberta-large-it-mnli  (NLI mirato sull'italiano)
- premessa: solo U2  (il contesto A1 non aiuta: u2_only batte a1_u2 sul dev)
- ipotesi:  "La risposta precedente è sbagliata o incompleta."
Selezione documentata: notebook di esplorazione delle 42 configurazioni.
La premessa/ipotesi/modello sono state scelte sul DEV (gold_fresh); la stima
finale non distorta va fatta sul TEST gold, toccato una volta sola.

Metodo (Yin et al. 2019): P(entailment) rinormalizzato contro P(contradiction),
ignorando neutral -> score in [0,1]. Gli indici entailment/contradiction sono
letti dalla config del modello (NON hard-coded): xlm-roberta-large-it-mnli ha
id2label {0:neutral, 1:entailment, 2:contradiction}, ordine diverso dai modelli
MoritzLaurer, ma il codice lo gestisce automaticamente.

ATTENZIONE — costo computazionale
---------------------------------
xlm-roberta-large e' pesante: su CPU (es. 8 GB RAM) e' molto lento. Va eseguito
su GPU (Colab T4). Lo score prodotto e' deterministico dato il modello (sola
inferenza, nessun training), quindi CPU e GPU danno risultati praticamente
identici a meno di differenze float alla ~6a cifra, invisibili dopo la
binarizzazione. L'output e' un artefatto versionato: chi non ha GPU lo legge
dal file, non lo rigenera.

Input:  data/processed/dataset_full.parquet
Output: data/processed/nli_scores_snorkel.parquet  (conversation_id, nli_score)

Esecuzione (GPU consigliata):
    python src/labeling_nli_snorkel.py
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# CONFIG CONGELATA
# ---------------------------------------------------------------------------
DATA_PATH = os.environ.get("NLI_DATA_PATH", "data/processed/dataset_full.parquet")
OUT_PATH = os.environ.get("NLI_OUT_PATH", "data/processed/nli_scores_snorkel.parquet")

MODEL_NAME = "Jiva/xlm-roberta-large-it-mnli"
HYPOTHESIS = "La risposta precedente è sbagliata o incompleta."
U2_CHARS = 600          # troncamento U2 (premessa = solo U2)
BATCH_SIZE = 16         # abbassa a 8 se la GPU va out-of-memory


def build_premise(u2_text: str) -> str:
    """Premessa = solo U2 (configurazione u2_only)."""
    return f"Messaggio dell'utente: {str(u2_text)[:U2_CHARS]}"


def main():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(
            f"Input non trovato: {DATA_PATH}\n"
            "Lancia dalla root del progetto o imposta NLI_DATA_PATH."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[avviso] GPU non disponibile: xlm-roberta-large su CPU e' MOLTO "
              "lento. Consigliato eseguire su Colab T4.")

    print(f"Carico il modello: {MODEL_NAME}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device).eval()

    # Indici letti dalla config (NON hard-coded): robusto all'ordine delle label.
    l2i = {v.lower(): k for k, v in mdl.config.id2label.items()}
    ent_idx, con_idx = l2i["entailment"], l2i["contradiction"]
    print(f"id2label: {mdl.config.id2label}  ->  ent={ent_idx}, con={con_idx}")

    full = pd.read_parquet(DATA_PATH, columns=["conversation_id", "has_u2", "u2_text"])
    full = full[full["has_u2"]].copy().reset_index(drop=True)
    premises = [build_premise(t) for t in full["u2_text"]]
    print(f"Conversazioni da scorare: {len(premises)}")

    scores = np.zeros(len(premises))
    with torch.no_grad():
        for s in range(0, len(premises), BATCH_SIZE):
            batch = premises[s:s + BATCH_SIZE]
            enc = tok(batch, [HYPOTHESIS] * len(batch), truncation=True,
                      padding=True, max_length=512, return_tensors="pt").to(device)
            logits = mdl(**enc).logits
            pair = torch.softmax(
                torch.stack([logits[:, ent_idx], logits[:, con_idx]], dim=1), dim=1)
            scores[s:s + len(batch)] = pair[:, 0].cpu().numpy()
            if s % (BATCH_SIZE * 25) == 0:
                print(f"  {s}/{len(premises)}")

    out = pd.DataFrame({
        "conversation_id": full["conversation_id"],
        "nli_score": scores,
    })
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)
    print(f"\nSalvato -> {OUT_PATH}")
    print(f"nli_score: min={scores.min():.3f} max={scores.max():.3f} "
          f"media={scores.mean():.3f} std={scores.std():.3f}")


if __name__ == "__main__":
    main()
