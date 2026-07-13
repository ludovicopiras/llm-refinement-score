"""
Lexical labeling function: high-precision, low-coverage rule.

Votes REFINE (1) if U2 contains an explicit correction cue, abstains (-1)
otherwise. It never votes 0. Text is normalized before matching (lowercase,
accents stripped, apostrophes unified), so patterns are written without accents.

Input:  data/processed/dataset_full.parquet
Output: data/processed/lexical_votes_snorkel.parquet  (conversation_id, lexical_vote)

Run from the project root:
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
# Normalization (accents, apostrophes, whitespace)
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# PATTERNS (accent-free: the text is already normalized), grouped by type
# ---------------------------------------------------------------------------
PATTERNS = [
    # --- Explicit correction / error (IT) ---
    r"\bsbagli", r"\bnon e corretto\b", r"\bnon e giusto\b",
    r"\bc'?e un errore\b", r"\bhai fatto un errore\b", r"\be sbagliat",
    r"\berrato\b",
    # --- Negation addressed to the assistant (IT) ---
    r"\bnon hai (capito|risposto|finito)\b",
    r"\bnon e quello\b", r"\bnon intendevo\b", r"\bintendevo (un'?altra|altro)\b",
    # --- Redo / rewrite / reformat (IT) ---
    r"\brifai\b", r"\brifallo\b", r"\brifar", r"\briscriv", r"\bcorreggi\b",
    r"\briformatta\b", r"\bformatta meglio\b", r"\bcambia format",
    r"\bcopiami\b", r"\bcorreggimi\b",
    # NOTE: translation/language patterns ("traduc", "in italiano", "in inglese",
    # "translate", "that's not") were REMOVED after checking them on the dev set:
    # they produced 13 false positives against 6 true ones (~55% precision).
    # "traduci [new text]" or "rispondi in inglese [new question]" are not
    # refinements but matched anyway. Removing them brought precision back to ~90%+.
    # --- Change of form / depth (IT) ---
    r"\bpiu colorat", r"\bpiu approfondit", r"\bpiu corto\b", r"\bpiu breve\b",
    r"\bpiu semplice\b", r"\bmeno formale\b", r"\bpiu formale\b",
    r"\bpiu dettagli", r"\bpiu chiaro\b",
    # --- Interruption / blunt correction at the start (IT) ---
    r"\bfermati\b", r"\bno aspetta\b", r"\baspetta un attimo\b",
    r"^no+[,\. ]",           # "no,"  "no."  "nono " (repeated "no")
    r"^nono\b",
    # --- Doubt / challenge (IT) ---
    r"\bsei sicuro\b", r"\bsicuro\?",
    r"\bhai considerato\b", r"\bma hai\b",
    # --- English cues (EN): part of the refinements are in English ---
    r"\bmake it \w+er\b",
    r"\bi don'?t (get|understand)\b", r"\bredo\b", r"\brewrite\b",
    r"\bbriefer\b", r"\bshorter\b",
    r"\bnot what i (asked|meant)\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in PATTERNS]


def lexical_vote(u2_text: str) -> int:
    """REFINE (1) if the normalized U2 matches a pattern, ABSTAIN (-1) otherwise."""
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
            f"Input not found: {DATA_PATH}\n"
            "Run from the project root or set LEX_DATA_PATH."
        )

    full = pd.read_parquet(DATA_PATH, columns=["conversation_id", "has_u2", "u2_text"])
    full = full[full["has_u2"]].copy().reset_index(drop=True)
    print(f"Conversations with U2: {len(full)}")

    full["lexical_vote"] = full["u2_text"].apply(lexical_vote)

    out = full[["conversation_id", "lexical_vote"]].copy()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_parquet(OUT_PATH, index=False)

    n_refine = int((out["lexical_vote"] == REFINE).sum())
    cov = n_refine / len(out) if len(out) else 0.0
    print(f"\nSaved -> {OUT_PATH}")
    print(f"  votes 1 (refine): {n_refine}  ({cov:.1%} coverage)")
    print(f"  abstains:         {len(out)-n_refine}  ({1-cov:.1%})")
    print("\nLow coverage is expected: most refinements are not so explicit.")
    


if __name__ == "__main__":
    main()
