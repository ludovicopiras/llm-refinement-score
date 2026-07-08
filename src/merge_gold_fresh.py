"""
merge_gold_fresh.py

Purpose
-------
Merge the fresh collaborator gold sets (Tommaso, Ludovico) into one validation
gold set, measuring inter-annotator agreement on the shared core and resolving
final labels. Also reports label distributions per annotator and overall.

Design
------
- SHARED_CORE rows (80, annotated by BOTH): compute Cohen's kappa between the two
  annotators, then resolve the final label. With two annotators, "majority" is
  not possible on disagreements, so:
    * if they agree -> that label.
    * if they disagree -> mark as 'incerto' (conservative: a case two people
      read differently is genuinely ambiguous). This is documented and honest.
- EXCLUSIVE rows: single annotation, taken as-is.
- Output gold_fresh.csv has the SAME structure the eval scripts expect
  (conversation_id + annotation), so they join to the precomputed signals.

Binary mapping (for AUC, same as before)
----------------------------------------
'correggi' = positive (refinement). Everything decided that is not 'correggi'
is negative. 'incerto' is excluded from AUC evaluation, as in development.

Inputs (adjust paths if needed)
-------------------------------
- Tommaso and Ludovico CSVs (utf-8-sig), with columns including
  conversation_id, block, annotation.

Output
------
- data/processed/gold_fresh.csv
- prints kappa and distributions.

Run from the project root:
    python src/merge_gold_fresh.py
"""

import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# --- Paths ---
# Each collaborator places the two annotated CSVs in data/processed/ (same idea
# as the raw files: the data/ folder is git-ignored, so the CSVs live locally /
# on Drive, and the script reads them with a RELATIVE path that works on any
# machine). Download the two files from Drive into data/processed/ and run.
PATH_A = "data/processed/gold_set_tommaso.csv"
PATH_B = "data/processed/gold_set_ludovico.csv"
NAME_A = "tommaso"
NAME_B = "ludovico"
OUT_PATH = "data/processed/gold_fresh.csv"


def cohen_kappa(labels_a, labels_b):
    """Cohen's kappa between two label lists (no sklearn dependency)."""
    labels_a = list(labels_a)
    labels_b = list(labels_b)
    n = len(labels_a)
    cats = sorted(set(labels_a) | set(labels_b))
    # Observed agreement.
    po = sum(1 for x, y in zip(labels_a, labels_b) if x == y) / n
    # Expected agreement by chance.
    pe = 0.0
    for c in cats:
        pa = labels_a.count(c) / n
        pb = labels_b.count(c) / n
        pe += pa * pb
    return (po - pe) / (1 - pe) if pe != 1 else 1.0, po


def main():
    a = pd.read_csv(PATH_A, encoding="utf-8-sig", sep=";")
    b = pd.read_csv(PATH_B, encoding="utf-8-sig", sep=";")

    print(f"{NAME_A}: {len(a)} rows | {NAME_B}: {len(b)} rows")
    print(f"\n{NAME_A} distribution:\n{a['annotation'].value_counts().to_string()}")
    print(f"\n{NAME_B} distribution:\n{b['annotation'].value_counts().to_string()}")

    # --- Shared core: align by conversation_id and measure agreement. ---
    core_a = a[a["block"] == "shared_core"][["conversation_id", "annotation"]]
    core_b = b[b["block"] == "shared_core"][["conversation_id", "annotation"]]
    core = core_a.merge(core_b, on="conversation_id", how="inner",
                        suffixes=(f"_{NAME_A}", f"_{NAME_B}"))
    print(f"\nShared-core rows matched by id: {len(core)} (expected 80)")

    la = core[f"annotation_{NAME_A}"]
    lb = core[f"annotation_{NAME_B}"]
    kappa, po = cohen_kappa(la, lb)
    print(f"\nInter-annotator agreement on shared core:")
    print(f"  raw agreement: {po:.3f}")
    print(f"  Cohen's kappa: {kappa:.3f}")
    print("  (kappa: <0.2 slight, 0.2-0.4 fair, 0.4-0.6 moderate, "
          "0.6-0.8 substantial, >0.8 almost perfect)")

    # Resolve shared-core final label: agree -> label; disagree -> 'incerto'.
    resolved = []
    n_disagree = 0
    for _, r in core.iterrows():
        va, vb = r[f"annotation_{NAME_A}"], r[f"annotation_{NAME_B}"]
        if va == vb:
            resolved.append(va)
        else:
            resolved.append("incerto")
            n_disagree += 1
    core["annotation"] = resolved
    print(f"\nShared-core disagreements set to 'incerto': {n_disagree}/{len(core)}")

    core_final = core[["conversation_id", "annotation"]]

    # --- Exclusive rows: take single annotation from each annotator. ---
    excl_a = a[a["block"] == "exclusive"][["conversation_id", "annotation"]]
    excl_b = b[b["block"] == "exclusive"][["conversation_id", "annotation"]]

    # --- Combine all unique rows into the fresh gold set. ---
    gold_fresh = pd.concat([core_final, excl_a, excl_b], ignore_index=True)
    gold_fresh = gold_fresh.drop_duplicates(subset="conversation_id")
    gold_fresh.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\n{'='*55}")
    print(f"FRESH GOLD SET: {len(gold_fresh)} unique conversations -> {OUT_PATH}")
    print(f"{'='*55}")
    print("Final distribution:")
    print(gold_fresh["annotation"].value_counts().to_string())
    pos = (gold_fresh["annotation"] == "correggi").sum()
    decided = (gold_fresh["annotation"] != "incerto").sum()
    print(f"\nPositives (correggi): {pos}")
    print(f"Decided (non-incerto) for AUC: {decided}")
    print("These 'correggi' are FRESH: none was used as an axis seed, so this")
    print("gives the first unbiased validation.")


if __name__ == "__main__":
    main()
