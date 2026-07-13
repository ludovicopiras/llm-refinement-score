"""
Zero-shot NLI labeling function (Yin et al. 2019).

Scores each U2 by how strongly it entails the hypothesis that the previous
answer was inadequate. P(entailment) is renormalized against P(contradiction),
ignoring neutral, giving a score in [0, 1].

Configuration selected on the dev set among 42 candidates:
xlm-roberta-large-it-mnli, U2-only premise, hypothesis
"La risposta precedente è sbagliata o incompleta".

Requires a GPU: xlm-roberta-large is very slow on CPU.

Input:  data/processed/dataset_full.parquet
Output: data/processed/nli_scores_snorkel.parquet  (conversation_id, nli_score)

Run from the project root:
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
# FROZEN CONFIG
# ---------------------------------------------------------------------------
DATA_PATH = os.environ.get("NLI_DATA_PATH", "data/processed/dataset_full.parquet")
OUT_PATH = os.environ.get("NLI_OUT_PATH", "data/processed/nli_scores_snorkel.parquet")

MODEL_NAME = "Jiva/xlm-roberta-large-it-mnli"
HYPOTHESIS = "La risposta precedente è sbagliata o incompleta."
U2_CHARS = 600          # U2 truncation (premise = U2 only)
BATCH_SIZE = 16         # lower to 8 if the GPU runs out of memory


def build_premise(u2_text: str) -> str:
    """Premise = U2 only (u2_only configuration)."""
    return f"Messaggio dell'utente: {str(u2_text)[:U2_CHARS]}"


def main():
    if not os.path.exists(DATA_PATH):
        raise SystemExit(
            f"Input not found: {DATA_PATH}\n"
            "Run from the project root or set NLI_DATA_PATH."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[warning] No GPU available: xlm-roberta-large is VERY slow on "
              "CPU. Running on a GPU is strongly recommended.")

    print(f"Loading model: {MODEL_NAME}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device).eval()

    # Label indices read from the model config, not hard-coded: robust to models
    # that order entailment/neutral/contradiction differently.
    l2i = {v.lower(): k for k, v in mdl.config.id2label.items()}
    ent_idx, con_idx = l2i["entailment"], l2i["contradiction"]
    print(f"id2label: {mdl.config.id2label}  ->  ent={ent_idx}, con={con_idx}")

    full = pd.read_parquet(DATA_PATH, columns=["conversation_id", "has_u2", "u2_text"])
    full = full[full["has_u2"]].copy().reset_index(drop=True)
    premises = [build_premise(t) for t in full["u2_text"]]
    print(f"Conversations to score: {len(premises)}")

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
    print(f"\nSaved -> {OUT_PATH}")
    print(f"nli_score: min={scores.min():.3f} max={scores.max():.3f} "
          f"mean={scores.mean():.3f} std={scores.std():.3f}")


if __name__ == "__main__":
    main()
