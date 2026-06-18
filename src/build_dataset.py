"""
build_dataset.py — build the Phase-1 dataset from raw ChatGPT export JSONs.

Run from the project root:
    python src/build_dataset.py

Reads:   data/raw/conversations-*.json
Writes:  data/processed/dataset_full.parquet
"""

import json
import logging
import sys
from pathlib import Path

import pandas as pd

# Allow importing parser.py from the same src/ directory
sys.path.insert(0, str(Path(__file__).parent))
from parser import extract_row  # noqa: E402

# ---------------------------------------------------------------------------
# Constants — edit these to change paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
OUT_PATH = Path(__file__).parent.parent / "data" / "processed" / "dataset_full.parquet"

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    files = sorted(DATA_DIR.glob("conversations-*.json"))
    if not files:
        logger.error(f"No JSON files found in {DATA_DIR}. Did you place the export there?")
        sys.exit(1)

    logger.info(f"Found {len(files)} JSON files in {DATA_DIR}")

    rows: list[dict] = []
    n_processed = 0
    n_dropped   = 0

    for fpath in files:
        try:
            with open(fpath, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Skipping {fpath.name}: {e}")
            continue

        convs = data if isinstance(data, list) else [data]
        for conv in convs:
            n_processed += 1
            row = extract_row(conv, fpath.name)
            if row is None:
                n_dropped += 1
            else:
                rows.append(row)

    if not rows:
        logger.error("No rows extracted. Check the data format.")
        sys.exit(1)

    df = pd.DataFrame(rows)

    # Ensure correct dtypes
    df["has_u2"]                  = df["has_u2"].astype(bool)
    df["feat__u1_has_attachment"] = df["feat__u1_has_attachment"].astype(bool)
    df["feat__a1_has_code"]       = df["feat__a1_has_code"].astype(bool)
    df["feat__a1_has_citations"]  = df["feat__a1_has_citations"].astype(bool)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)

    # ------------------------------------------------------------------
    # Summary report
    # ------------------------------------------------------------------
    n_kept    = len(df)
    n_has_u2  = int(df["has_u2"].sum())
    pct_has_u2 = 100 * n_has_u2 / n_kept if n_kept else 0.0

    print(f"\n{'='*55}")
    print(f"Conversations processed:   {n_processed}")
    print(f"Rows kept:                 {n_kept}")
    print(f"Rows dropped (no U1→A1):  {n_dropped}  ({100*n_dropped/n_processed:.1f}%)")
    print(f"{'='*55}")
    print(f"CLASS BALANCE PREVIEW")
    print(f"  has_u2 = True  (positive): {n_has_u2:5d}  ({pct_has_u2:.1f}%)")
    print(f"  has_u2 = False (negative): {n_kept - n_has_u2:5d}  ({100-pct_has_u2:.1f}%)")
    print(f"{'='*55}")
    print(f"Saved → {OUT_PATH}")
    print(f"{'='*55}")

    # Null counts
    null_counts = df.isnull().sum()
    null_counts = null_counts[null_counts > 0]
    print("\nNull counts per column:")
    if null_counts.empty:
        print("  (none)")
    else:
        print(null_counts.to_string())

    # Model slug distribution
    print("\nfeat__model_slug distribution (top 10):")
    print(df["feat__model_slug"].value_counts().head(10).to_string())

    # Language distribution
    print("\nfeat__u1_lang distribution (top 10):")
    print(df["feat__u1_lang"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
