"""
merge_gold_fresh.py

Purpose
-------
Merge the three collaborator gold sets (tommaso, ludovico, valerio) into one
combined gold file: agreement on the shared core, majority resolution, single
annotation on exclusive rows. Reports Fleiss' kappa and distributions.


All three collaborators share the same 4-category schema
(correggi, approfondisci, chiudi_o_nuovo, incerto), so no label remapping needed.

Structure
---------
- Each file has a 'block' column: shared_core / exclusive.
- Shared core (annotated by all three): Fleiss' kappa; final label by majority,
  ties -> 'incerto'.
- Exclusive rows: single annotation, taken as-is.

Inputs (data/processed/, utf-8-sig)
-----------------------------------
- gold_set_tommaso.csv, gold_set_ludovico.csv, gold_set_valerio.csv

Output
------
- data/processed/gold_fresh.csv  (conversation_id, annotation)

Run:
    python src/merge_gold_fresh.py
"""

import sys
import os
from collections import Counter
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = "data/processed"
OUT_PATH = "data/processed/gold_fresh.csv"

COLLAB_FILES = {
    "tommaso":  f"{DATA_DIR}/gold_set_tommaso.csv",
    "ludovico": f"{DATA_DIR}/gold_set_ludovico.csv",
    "valerio":  f"{DATA_DIR}/gold_set_valerio.csv",
}


def fleiss_kappa(rows):
    """Fleiss' kappa. rows: list of {category: count} per item, each item rated
    by the same number of raters."""
    if not rows:
        return float("nan")
    cats = sorted({c for r in rows for c in r})
    n_raters = sum(rows[0].values())
    N = len(rows)
    P = []
    for r in rows:
        s = sum(cnt * (cnt - 1) for cnt in r.values())
        P.append(s / (n_raters * (n_raters - 1)))
    Pbar = sum(P) / N
    pj = {c: 0 for c in cats}
    for r in rows:
        for c in cats:
            pj[c] += r.get(c, 0)
    for c in cats:
        pj[c] /= (N * n_raters)
    Pe = sum(v * v for v in pj.values())
    return (Pbar - Pe) / (1 - Pe) if Pe != 1 else 1.0


def main():
    collab = {}
    for name, path in COLLAB_FILES.items():
        if not os.path.exists(path):
            print(f"[warning] missing {path}, skipping {name}")
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        collab[name] = df
        print(f"{name}: {len(df)} rows | "
              f"{df['annotation'].value_counts().to_dict()}")

    if not collab:
        raise SystemExit("No collaborator gold sets found.")

    # --- Shared core: agreement + majority resolution ---
    core_frames = {n: d[d["block"] == "shared_core"][
        ["conversation_id", "annotation"]].set_index("conversation_id")["annotation"]
        for n, d in collab.items()}
    core = pd.DataFrame(core_frames).dropna()  # ids rated by all present collabs
    print(f"\nShared-core rows rated by all {len(collab)} collaborators: {len(core)}")

    if len(core) > 0:
        counts_per_item = [dict(Counter(core.loc[i].tolist())) for i in core.index]
        fk = fleiss_kappa(counts_per_item)
        print(f"Fleiss' kappa (shared core): {fk:.3f}")
        print("  (<0.2 slight, 0.2-0.4 fair, 0.4-0.6 moderate, "
              "0.6-0.8 substantial, >0.8 almost perfect)")

        resolved, ties = {}, 0
        for i in core.index:
            top = Counter(core.loc[i].tolist()).most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                resolved[i] = "incerto"
                ties += 1
            else:
                resolved[i] = top[0][0]
        print(f"Shared-core ties set to 'incerto': {ties}/{len(core)}")
        core_final = pd.DataFrame({"conversation_id": list(resolved),
                                   "annotation": list(resolved.values())})
    else:
        core_final = pd.DataFrame(columns=["conversation_id", "annotation"])

    # --- Exclusive rows ---
    excl = [d[d["block"] == "exclusive"][["conversation_id", "annotation"]]
            for d in collab.values()]

    # --- Combine, dedup (shared core wins over any duplicate) ---
    combined = pd.concat([core_final] + excl, ignore_index=True)
    combined = combined.drop_duplicates(subset="conversation_id", keep="first")
    combined.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    print(f"\n{'='*55}")
    print(f"COMBINED GOLD (3 collaborators): {len(combined)} unique -> {OUT_PATH}")
    print(f"{'='*55}")
    print(combined["annotation"].value_counts().to_string())
    print(f"\ncorreggi (usable as axis seeds): "
          f"{(combined['annotation']=='correggi').sum()}")


if __name__ == "__main__":
    main()
