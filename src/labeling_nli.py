"""
labeling_nli.py

Purpose
-------
Zero-shot refinement detection via Natural Language Inference (NLI), COMPUTE ONLY
(no evaluation here; metrics are computed by validate_on_fresh_gold_set.py).

We reframe "is this U2 a refinement?" as an ENTAILMENT question: does the
conversation context (premise) entail the hypothesis "the user is correcting /
contesting the previous answer"? The entailment probability becomes the score.

Scientific grounding (verified)
-------------------------------
- Entailment-as-classification: Yin, Hay & Roth (2019), EMNLP (arXiv:1909.00161).
- Cross-lingual NLI: Conneau et al. (2018), XNLI, EMNLP. NOTE: Italian is not an
  XNLI language; Italian support comes from the base model's multilingual
  pre-training, so performance on Italian is expected below the fine-tuning
  languages -- reported honestly.
- Model: mDeBERTa-v3-base fine-tuned on XNLI + multilingual-NLI (~2.7M pairs).

Design
------
- PREMISE = full context U1 + A1(truncated) + U2, because refinement lives in the
  RELATION between the follow-up and the prior answer, not in U2 alone.
- HYPOTHESIS = a single statement (binary: refinement yes/no). NLI is very
  sensitive to wording, so several positively-phrased IT/EN formulations are
  provided; pick the best by validation. The chosen one is active below.
- SCORE = P(entailment) renormalized against P(contradiction) (ignoring neutral),
  the standard zero-shot reduction (Yin et al.).

This is a labeling step (U2 allowed), not the Phase-3 prediction step -> no leak.

Hardware
--------
mDeBERTa-base (~560 MB) runs on CPU but is slow on 8 GB RAM; this should be run
on a machine with more resources than Nicolo's computer. Lower BATCH_SIZE if
memory is tight.

Inputs
------
- data/processed/dataset_full.parquet

Output
------
- data/processed/nli_scores.parquet  (conversation_id, nli_score)

Run from the project root:
    python src/labeling_nli.py
"""

import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.stdout.reconfigure(encoding="utf-8")

# --- Config ---
DATA_PATH = "data/processed/dataset_full.parquet"
OUT_PATH = "data/processed/nli_scores_default.parquet"

# NLI model. Default = base multilingual. To try another, swap the active line.
#   A) "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"  (default)
#   B) "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"            (smaller/faster)
#   C) "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"   (large EN-only)
MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

# The refinement hypothesis. Several candidates; the active one is last. NLI is
# sensitive to wording, so test these by validation and keep the best.
#   1) "In questo messaggio l'utente corregge o contesta la risposta precedente perché non lo soddisfa."
#   2) "Questo messaggio esprime insoddisfazione verso la risposta precedente."
#   3) "Con questo messaggio l'utente chiede di rifare o migliorare la risposta precedente."
#   4) "In this message the user is correcting or challenging the previous answer because it was not satisfactory."
#   5) "With this message the user wants the assistant to redo or improve the previous answer."
HYPOTHESIS = "In questo messaggio l'utente corregge o contesta la risposta precedente perché non lo soddisfa."

# Truncation budgets (characters) to stay within the model token limit.
U1_CHARS = 400
A1_CHARS = 800
U2_CHARS = 600

BATCH_SIZE = 8  # lower if memory is tight


def build_premise(row):
    """Assemble the full-context premise from U1, A1, U2 (truncated)."""
    u1 = str(row["u1_text"])[:U1_CHARS]
    a1 = str(row["a1_text"])[:A1_CHARS]
    u2 = str(row["u2_text"])[:U2_CHARS]
    return (f"Domanda iniziale dell'utente: {u1}\n"
            f"Risposta dell'assistente: {a1}\n"
            f"Messaggio successivo dell'utente: {u2}")


def main():
    print("Loading NLI model:", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()

    # Read entailment/contradiction indices from the config (don't hard-code).
    label2id = {v.lower(): k for k, v in model.config.id2label.items()}
    ent_idx = label2id.get("entailment", 0)
    con_idx = label2id.get("contradiction", 2)
    print(f"Label mapping: {model.config.id2label}")
    print(f"Entailment index {ent_idx}, contradiction index {con_idx}")

    full = pd.read_parquet(DATA_PATH, columns=["conversation_id", "has_u2",
                                               "u1_text", "a1_text", "u2_text"])
    full = full[full["has_u2"]].copy().reset_index(drop=True)
    premises = [build_premise(r) for _, r in full.iterrows()]

    scores = np.zeros(len(premises))
    print(f"\nScoring {len(premises)} conversations via NLI...")
    with torch.no_grad():
        for start in range(0, len(premises), BATCH_SIZE):
            batch = premises[start:start + BATCH_SIZE]
            enc = tokenizer(batch, [HYPOTHESIS] * len(batch),
                            truncation=True, padding=True, max_length=512,
                            return_tensors="pt")
            logits = model(**enc).logits
            ent = logits[:, ent_idx]
            con = logits[:, con_idx]
            pair = torch.softmax(torch.stack([ent, con], dim=1), dim=1)
            scores[start:start + len(batch)] = pair[:, 0].numpy()
            if start % (BATCH_SIZE * 20) == 0:
                print(f"  {start}/{len(premises)}")

    pd.DataFrame({"conversation_id": full["conversation_id"],
                  "nli_score": scores}).to_parquet(OUT_PATH, index=False)
    print(f"\nSaved -> {OUT_PATH}")
    print("Done (compute only). Evaluate with validate_on_fresh_gold_set.py.")


if __name__ == "__main__":
    main()
