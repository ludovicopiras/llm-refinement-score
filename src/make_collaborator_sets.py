"""
make_collaborator_sets.py

Purpose
-------
Build the validation gold set as a hybrid annotation design for 3 collaborators:
  - a SHARED CORE of 80 conversations annotated by ALL THREE (to measure
    inter-annotator agreement),
  - plus an EXCLUSIVE quota per collaborator (107 / 107 / 106) for volume.
Total unique conversations: 80 + 107 + 107 + 106 = 400.

Each collaborator gets ONE ready-to-use CSV (shared core first, then their
exclusive part). They do not sample anything themselves: no overlap mistakes,
no collision with the development gold set.

Rigor / reproducibility
------------------------
- We sample only from has_u2 == True rows.
- We EXCLUDE the 200 conversation_ids already used in the development gold set
  (gold_set_annotated.csv), so the validation set is fresh.
- A single fixed RANDOM_SEED makes the whole selection reproducible: anyone can
  re-run this and get the exact same split.
- Exclusive quotas are disjoint by construction (we slice one shuffled pool).
- The shared core is placed first in every file and flagged, so a collaborator
  short on time still completes the agreement core before their exclusive part.

Output
------
- data/processed/to_annotate_collab1.csv
- data/processed/to_annotate_collab2.csv
- data/processed/to_annotate_collab3.csv
All inside data/ (git-ignored). Full U2/U1/A1 text is included so the HTML
generator the collaborators run does NOT need the parquet.

Run from the project root:
    python src/make_collaborator_sets.py
"""

import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# --- Config ---
DATA_PATH = "data/processed/dataset_full.parquet"
GOLD_PATH = "data/processed/gold_set_annotated.csv"
OUT_DIR = "data/processed"

RANDOM_SEED = 7  # fixed for reproducibility; documented in PHASE2_LOG

SHARED_CORE = 80          # annotated by all three
EXCLUSIVE = [107, 107, 106]  # one exclusive quota per collaborator
TOTAL_UNIQUE = SHARED_CORE + sum(EXCLUSIVE)  # 400

DISPLAY_TRUNC = 2000  # truncate long texts in the CSV for readability


def truncate(text, limit=DISPLAY_TRUNC):
    """Truncate a text for display, noting the real length when cut."""
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f" [...TRUNCATED, real length: {len(text)} chars]"


def main():
    # Load the full dataset and keep only rows with a U2 to judge.
    cols = ["conversation_id", "u1_text", "a1_text", "u2_text", "feat__u1_lang"]
    df = pd.read_parquet(DATA_PATH, columns=cols + ["has_u2"])
    df = df[df["has_u2"]].copy()
    print(f"Rows with has_u2=True: {len(df)}")

    # Exclude conversation_ids already used in the development gold set.
    gold = pd.read_csv(GOLD_PATH, encoding="utf-8-sig")
    used_ids = set(gold["conversation_id"])
    df = df[~df["conversation_id"].isin(used_ids)].copy()
    print(f"After excluding {len(used_ids)} development gold ids: {len(df)}")

    if len(df) < TOTAL_UNIQUE:
        raise ValueError(
            f"Not enough rows ({len(df)}) for {TOTAL_UNIQUE} needed."
        )

    # One reproducible shuffle, then slice disjoint blocks.
    pool = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    core = pool.iloc[:SHARED_CORE]
    rest = pool.iloc[SHARED_CORE:TOTAL_UNIQUE]

    # Split the rest into the three exclusive quotas.
    e1 = rest.iloc[:EXCLUSIVE[0]]
    e2 = rest.iloc[EXCLUSIVE[0]:EXCLUSIVE[0] + EXCLUSIVE[1]]
    e3 = rest.iloc[EXCLUSIVE[0] + EXCLUSIVE[1]:]

    exclusives = [e1, e2, e3]

    # Sanity check: no overlap between exclusive quotas.
    all_excl_ids = pd.concat(exclusives)["conversation_id"]
    assert all_excl_ids.is_unique, "Exclusive quotas overlap! Check the slicing."

    for i, excl in enumerate(exclusives, start=1):
        # Shared core first (flagged), then this collaborator's exclusive part.
        block = pd.concat([core.assign(block="shared_core"),
                           excl.assign(block="exclusive")], ignore_index=True)

        out = pd.DataFrame({
            "conversation_id": block["conversation_id"],
            "block": block["block"],
            "u1_text": block["u1_text"].map(truncate),
            "a1_text": block["a1_text"].map(truncate),
            "u2_text": block["u2_text"].map(truncate),
            "u2_len_real": block["u2_text"].map(lambda t: len(str(t))),
            "feat__u1_lang": block["feat__u1_lang"],
            "annotation": "",  # collaborator fills this
        })

        path = f"{OUT_DIR}/to_annotate_collab{i}.csv"
        out.to_csv(path, index=False, encoding="utf-8-sig")
        n_core = (out["block"] == "shared_core").sum()
        n_excl = (out["block"] == "exclusive").sum()
        print(f"collab{i}: {len(out)} rows  ({n_core} shared + {n_excl} exclusive)"
              f"  -> {path}")

    print(f"\nTotal unique conversations: {TOTAL_UNIQUE}")
    print(f"Shared core (all three annotate): {SHARED_CORE}")
    print("Reminder: collaborators do the shared_core block FIRST.")


if __name__ == "__main__":
    main()
