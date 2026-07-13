"""
Assembles the Snorkel label matrix from the three precomputed signals.

Applies the binarization thresholds to the two continuous scores (semantic axis
and NLI) and combines them with the lexical votes into an (n_conversations x 3)
matrix ready for the LabelModel.

Snorkel vote convention: -1 = abstain, 0 = non-refinement, 1 = refinement.
Thresholds: semantic axis >= 0.0 (the geometric neutral point of the axis),
NLI >= 0.5 (equiprobability between entailment and contradiction).
Both can be overridden via the SBERT_THR / NLI_THR env variables.

Input:  data/processed/{sbert_axis, nli_scores, lexical_votes}_snorkel.parquet
Output: data/processed/label_matrix_snorkel.parquet
        (conversation_id, lf_sbert, lf_nli, lf_lexical)

Run from the project root:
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

# Natural thresholds.
SBERT_THR = float(os.environ.get("SBERT_THR", "0.0"))
NLI_THR = float(os.environ.get("NLI_THR", "0.5"))

ABSTAIN, NONREF, REFINE = -1, 0, 1


def main():
    for p in (SBERT_PATH, NLI_PATH, LEX_PATH):
        if not os.path.exists(p):
            raise SystemExit(f"Missing input: {p}")

    sbert = pd.read_parquet(SBERT_PATH)     # conversation_id, axis_score
    nli = pd.read_parquet(NLI_PATH)         # conversation_id, nli_score
    lex = pd.read_parquet(LEX_PATH)         # conversation_id, lexical_vote

    # Inner merge: keep only conversations present in all three signals.
    m = sbert.merge(nli, on="conversation_id", how="inner") \
             .merge(lex, on="conversation_id", how="inner")
    print(f"Conversations with all three signals: {len(m)}")
    if len(m) != len(sbert):
        print(f"[note] the semantic axis had {len(sbert)}: "
              f"{len(sbert)-len(m)} lost in the merge (unaligned ids).")

    # Dense LFs: threshold -> {0, 1}
    m["lf_sbert"] = (m["axis_score"] >= SBERT_THR).astype(int)
    m["lf_nli"] = (m["nli_score"] >= NLI_THR).astype(int)

    # Lexical LF: already {1, -1}. Guard against an unexpected 0.
    lex_vals = set(m["lexical_vote"].unique())
    if not lex_vals.issubset({REFINE, ABSTAIN}):
        raise SystemExit(f"lexical_vote contains unexpected values: {lex_vals} "
                         f"(expected only {{1, -1}}).")
    m["lf_lexical"] = m["lexical_vote"].astype(int)

    out = m[["conversation_id", "lf_sbert", "lf_nli", "lf_lexical"]].copy()
    os.makedirs(DATA_DIR, exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    # --- Diagnostics: vote distribution per LF ---
    print(f"\nThresholds used: SBERT>={SBERT_THR}, NLI>={NLI_THR}")
    print(f"\n{'LF':<12}{'votes 1':>9}{'votes 0':>9}{'abstains':>10}")
    for lf in ["lf_sbert", "lf_nli", "lf_lexical"]:
        v1 = int((out[lf] == REFINE).sum())
        v0 = int((out[lf] == NONREF).sum())
        va = int((out[lf] == ABSTAIN).sum())
        print(f"{lf:<12}{v1:>9}{v0:>9}{va:>10}")

    # --- Raw agreement between the dense LFs (context, not a true correlation) ---
    agree = (out["lf_sbert"] == out["lf_nli"]).mean()
    print(f"\nRaw agreement, semantic axis vs NLI: {agree:.1%} "
          f"(the true correlation is estimated by the LabelModel)")

    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
