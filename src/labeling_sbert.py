"""
labeling_sbert.py

Purpose
-------
SBERT weakly-supervised labeling, COMPUTE ONLY (no evaluation here; metrics are
computed centrally by validate_on_fresh_gold_set.py).

It does two things in one pass:
  1. Builds a refinement<->non-refinement semantic AXIS (SemAxis, An et al. 2018)
     from seed phrases, comparing three seed sets, and projects every U2 on it.
  2. Computes two CONTEXT signals: U2<->A1 similarity and U1<->U2 similarity.
All per-conversation scores are saved to parquet for later evaluation.

Technique chain: Transformer (Vaswani 2017) -> Sentence-BERT embeddings
(Reimers & Gurevych 2019) -> SemAxis (An et al. 2018), adapted to sentences.

The three seed sets (for the refinement pole)
---------------------------------------------
1. OPERATIONALIZED: our own phrasings of repair/dissatisfaction categories,
   IT+EN, grouped by pattern. NOT verbatim quotes; our operationalization.
2. PAPER_EN: verbatim English "Challenge" cues from Zhang et al. (2026),
   arXiv:2604.00518, Appendix A4, Table A3 (a "Challenge" contests a prior
   message -> matches refinement; we use their Challenge list, not Repair).
3. PAPER_EN_IT: those cues + an Italian operationalization of them (the Italian
   part is ours, to cover our mostly-Italian data).
All three are combined with the same real-data seeds (gold 'correggi').

The three signals saved
-----------------------
- axis_score : projection of U2 on the axis (best seed set). "Does U2 sound
  like a refinement?"
- u2a1_sim   : U2 vs A1-opening cosine similarity. "Does U2 stay on the
  answer's topic?"
- u1u2_sim   : U1 vs U2 cosine similarity. "Does U2 re-ask the original
  question?" (a dissatisfaction cue in query-reformulation work).
Plus combined3 = standardized sum of the three (an untuned linear baseline; the
learned combination lives in labeling_classifier.py).

Honesty note
------------
Real-data seeds come from the DEVELOPMENT gold set, so that gold set is consumed
as development material. Evaluation on it would be optimistic; the unbiased
evaluation is on the FRESH gold set (handled by the validation script).

Inputs
------
- data/processed/dataset_full.parquet
- data/processed/gold_set_annotated.csv  (development gold, for seeds)

Output
------
- data/processed/sbert_axis_scores.parquet  (conversation_id, refine_score)
- data/processed/sbert_signals.parquet      (conversation_id, axis_score,
  u2a1_sim, u1u2_sim, combined3)

Run from the project root:
    python src/labeling_sbert.py
"""

import sys
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Force UTF-8 output so the Windows cp1252 console does not crash on accents.
sys.stdout.reconfigure(encoding="utf-8")

# --- Config ---
DATA_PATH = "data/processed/dataset_full.parquet"
# Seeds come from the combined collaborator gold (tommaso/ludovico/valerio),
# produced by merge_gold_fresh.py.
GOLD_PATH = "data/processed/gold_fresh.csv"
AXIS_OUT = "data/processed/sbert_axis_scores.parquet"
SIGNALS_OUT = "data/processed/sbert_signals.parquet"

# Default = light model (validated choice; the heavy model gave no real gain).
# To try the heavy model, swap MODEL_NAME and add a "_heavy" suffix to the two
# output paths above so you do not overwrite the light-model files.
#   light: "paraphrase-multilingual-MiniLM-L12-v2"
#   heavy: "paraphrase-multilingual-mpnet-base-v2"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

A1_CONTEXT_CHARS = 500  # leading chars of A1 used as context

# Which seed set to use for the SAVED axis_score / refine_score. All three are
# built and compared, but only the chosen one is saved as the working signal.
BEST_SEED_SET = "operationalized"

# ---------------------------------------------------------------------------
# SEED SETS
# ---------------------------------------------------------------------------
REFINE_OPERATIONALIZED = [
    # Explicit correction / wrongness.
    "no, non è quello che intendevo", "non è corretto", "hai sbagliato",
    "intendevo un'altra cosa", "no, that's not what I meant", "that's wrong",
    "that's not what I asked",
    # Redo / rewrite request.
    "rifallo", "riscrivilo meglio", "correggi questo", "redo it",
    # Incompleteness / interruption.
    "manca una parte", "ti sei fermato troppo presto",
    "non hai risposto alla domanda", "non hai finito", "you missed something",
    "you stopped too early",
    # Request for more rigor / completeness.
    "fammi vedere tutti i passaggi", "spiega meglio nel dettaglio",
    "sii più preciso",
    # Factual problem report.
    "questo non funziona, controlla l'errore",
    "il risultato è sbagliato, ricontrolla",
    # Clarification requests.
    "cosa intendi?", "non ho capito", "puoi spiegare meglio?",
    "what do you mean?", "I don't understand",
]

# Verbatim English "Challenge" cues, Zhang et al. (2026), Appendix A4, Table A3.
REFINE_PAPER_EN = [
    "source?", "citation", "that's wrong", "that is wrong", "what do you mean",
    "what does that mean", "not allowed", "stop", "you can't", "you cant",
    "disagree", "incorrect", "misleading", "prove it", "evidence?", "how so",
    "why do you think", "i don't think", "i dont think", "that doesn't",
    "that doesnt", "not true", "no,", "wrong",
]

# Our Italian operationalization of the same Challenge cues (not from the paper).
REFINE_PAPER_IT = [
    "fonte?", "citazione", "è sbagliato", "cosa intendi", "cosa significa",
    "non sono d'accordo", "non è corretto", "fuorviante", "dimostralo",
    "prove?", "come mai", "perché pensi", "non penso", "non credo",
    "non è vero", "no,", "sbagliato",
]

NONREFINE_SEEDS = [
    "perfetto, grazie", "ottimo, va bene così", "chiaro, grazie mille",
    "adesso parliamo di altro", "ho una nuova domanda", "perfect, thank you",
    "great, that works", "now something different",
]


def normalize(vectors):
    """L2-normalize each row vector (unit length)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def pick_data_seeds(gold_with_text, label):
    """All real U2 examples of a label, excluding long outliers."""
    pool = gold_with_text[gold_with_text["annotation"] == label].copy()
    pool = pool[pool["u2_text"].str.len().between(5, 200)]
    return pool["u2_text"].tolist()


def build_axis(model, refine_seeds, nonref_seeds):
    """Build the unit axis vector from the two seed lists."""
    refine_vecs = normalize(model.encode(refine_seeds))
    nonref_vecs = normalize(model.encode(nonref_seeds))
    axis = refine_vecs.mean(axis=0) - nonref_vecs.mean(axis=0)
    return axis / np.linalg.norm(axis)


def zscore(series):
    return (series - series.mean()) / series.std()


def main():
    print("Loading model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    full = pd.read_parquet(DATA_PATH, columns=["conversation_id", "has_u2",
                                               "u1_text", "u2_text", "a1_text"])
    full = full[full["has_u2"]].copy().reset_index(drop=True)

    gold = pd.read_csv(GOLD_PATH, encoding="utf-8-sig")[
        ["conversation_id", "annotation"]]
    gold_text = gold.merge(full[["conversation_id", "u2_text"]],
                           on="conversation_id", how="left")

    # Real-data seeds (shared by all seed sets). The collaborator gold uses the
    # 4-category schema, so the non-refinement pole uses 'chiudi_o_nuovo'.
    refine_data = pick_data_seeds(gold_text, "correggi")
    nonref_data = pick_data_seeds(gold_text, "chiudi_o_nuovo")
    nonref_seeds = NONREFINE_SEEDS + nonref_data
    print(f"Real-data seeds: {len(refine_data)} correggi + "
          f"{len(nonref_data)} chiudi_o_nuovo")

    seed_sets = {
        "operationalized": REFINE_OPERATIONALIZED + refine_data,
        "paper_en": REFINE_PAPER_EN + refine_data,
        "paper_en_it": REFINE_PAPER_EN + REFINE_PAPER_IT + refine_data,
    }

    # Embed U1, U2, and the A1 opening once.
    print(f"\nEmbedding {len(full)} U2 messages...")
    u2_vecs = normalize(model.encode(full["u2_text"].tolist(),
                                     show_progress_bar=True, batch_size=64))
    print("Embedding U1 messages...")
    u1_vecs = normalize(model.encode(full["u1_text"].tolist(),
                                     show_progress_bar=True, batch_size=64))
    print(f"Embedding A1 openings (first {A1_CONTEXT_CHARS} chars)...")
    a1_vecs = normalize(model.encode(
        full["a1_text"].str.slice(0, A1_CONTEXT_CHARS).tolist(),
        show_progress_bar=True, batch_size=64))

    # Build each seed set's axis and project U2; keep all for saving the chosen
    # one, but compute every set so the choice stays reproducible.
    axis_scores = {}
    for name, refine_seeds in seed_sets.items():
        axis = build_axis(model, refine_seeds, nonref_seeds)
        axis_scores[name] = u2_vecs @ axis
        print(f"Built axis for seed set '{name}' ({len(refine_seeds)} seeds)")

    chosen = axis_scores[BEST_SEED_SET]

    # Context signals.
    u2a1_sim = np.sum(u2_vecs * a1_vecs, axis=1)
    u1u2_sim = np.sum(u1_vecs * u2_vecs, axis=1)

    # Save the chosen axis score (axis-only output, kept for compatibility).
    pd.DataFrame({"conversation_id": full["conversation_id"],
                  "refine_score": chosen}).to_parquet(AXIS_OUT, index=False)
    print(f"\nSaved axis score ('{BEST_SEED_SET}') -> {AXIS_OUT}")

    # Save all three signals + the untuned standardized-sum combination.
    out = pd.DataFrame({
        "conversation_id": full["conversation_id"],
        "axis_score": chosen,
        "u2a1_sim": u2a1_sim,
        "u1u2_sim": u1u2_sim,
    })
    out["combined3"] = (zscore(out["axis_score"]) + zscore(out["u2a1_sim"])
                        + zscore(out["u1u2_sim"]))
    out.to_parquet(SIGNALS_OUT, index=False)
    print(f"Saved signals -> {SIGNALS_OUT}")
    print("\nDone (compute only). Evaluate with validate_on_fresh_gold_set.py.")


if __name__ == "__main__":
    main()
