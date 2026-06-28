"""
inspect_correggi.py

Purpose
-------
Before we can build a keyword-based refinement detector, we need to SEE how
refinement is actually phrased in our own data. This script prints every U2
that the annotator marked as 'correggi' in the gold set, with its full text.

We read these examples by eye to derive high-precision keyword patterns from
real usage, instead of inventing them from intuition (biased) or extracting
them statistically from only 29 positives (dominated by topic artifacts, see
PHASE2_LOG decision D1).

It also prints a sample of 'nuovo' and 'chiudi' examples for contrast, so we can
check that the patterns we choose do NOT also fire on non-refinement messages.

This is an INSPECTION script. It does not classify or write any file.

Inputs
------
- data/processed/gold_set_annotated.csv   (200 hand-annotated rows)
- data/processed/dataset_full.parquet     (to recover full, untruncated U2 text)

Run from the project root:
    python src/inspect_correggi.py
"""

import pandas as pd
import sys

# Force UTF-8 output so Windows' default cp1252 console encoding does not
# crash on accented characters (common in Italian text).
sys.stdout.reconfigure(encoding="utf-8")

# --- File paths (relative to the project root) ---
GOLD_PATH = "data/processed/gold_set_annotated.csv"
DATA_PATH = "data/processed/dataset_full.parquet"

# How many contrast examples to show for the negative categories.
N_CONTRAST = 25


def load_data():
    """Load the gold set and join it with the parquet to get full U2 text.

    The CSV stores U2 truncated at 2000 chars for display, so we pull the
    complete text from the parquet using conversation_id as the join key.
    """
    gold = pd.read_csv(GOLD_PATH, encoding="utf-8-sig")
    full = pd.read_parquet(DATA_PATH, columns=["conversation_id", "u2_text"])

    # Keep the hand label, replace the truncated text with the full one.
    gold = gold[["conversation_id", "annotation"]].merge(
        full, on="conversation_id", how="left"
    )
    return gold


def print_group(df, label, max_rows=None):
    """Print every U2 in a given annotation group, numbered, with its length."""
    group = df[df["annotation"] == label]
    if max_rows is not None:
        group = group.head(max_rows)

    print(f"\n{'=' * 70}")
    print(f"ANNOTATION = '{label}'  (showing {len(group)} rows)")
    print(f"{'=' * 70}")

    for i, (_, row) in enumerate(group.iterrows(), start=1):
        text = str(row["u2_text"])
        print(f"\n[{i:02d}] (len={len(text)} chars)")
        print(text)


def main():
    gold = load_data()

    # The positive class we want to learn the language of.
    print_group(gold, "correggi")

    # Contrast classes: we want patterns that fire here as little as possible.
    print_group(gold, "nuovo", max_rows=N_CONTRAST)
    print_group(gold, "chiudi")  # only 1 row, show it all

    print(f"\n{'=' * 70}")
    print("Done. Read the 'correggi' block and note recurring phrasings.")
    print("Then check those phrasings do NOT appear in the 'nuovo' block.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
