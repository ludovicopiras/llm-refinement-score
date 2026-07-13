"""
Compute false-positive stats against the original dataset.

Run from the project root, for example:
    python src/false_positive_has_u2_stats.py data/processed/stacking_predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_DATASET_PATH = Path("data/processed/dataset_full.parquet")
ID_COLUMN = "conversation_id"
TRUE_LABEL_COLUMN = "true_label"
PRED_LABEL_COLUMN = "pred_label"
HAS_U2_COLUMN = "has_u2"


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def require_columns(df: pd.DataFrame, columns: list[str], source: Path) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"Missing columns in {source}: {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def normalize_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series

    normalized = series.astype(str).str.strip().str.lower()
    return normalized.map(
        {
            "true": True,
            "1": True,
            "yes": True,
            "y": True,
            "false": False,
            "0": False,
            "no": False,
            "n": False,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Given a test-set predictions CSV, count false positives and "
            "the percentage whose original dataset row has has_u2 = false."
        )
    )
    parser.add_argument("predictions_csv", type=Path, help="Predictions CSV path.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=f"Original dataset path. Default: {DEFAULT_DATASET_PATH}",
    )
    parser.add_argument("--id-column", default=ID_COLUMN)
    parser.add_argument("--true-column", default=TRUE_LABEL_COLUMN)
    parser.add_argument("--pred-column", default=PRED_LABEL_COLUMN)
    parser.add_argument("--has-u2-column", default=HAS_U2_COLUMN)
    parser.add_argument("--positive-label", type=int, default=1)
    parser.add_argument("--negative-label", type=int, default=0)
    args = parser.parse_args()

    predictions = read_table(args.predictions_csv)
    require_columns(
        predictions,
        [args.id_column, args.true_column, args.pred_column],
        args.predictions_csv,
    )

    dataset = read_table(args.dataset)
    require_columns(dataset, [args.id_column, args.has_u2_column], args.dataset)

    false_positives = predictions[
        (predictions[args.true_column] == args.negative_label)
        & (predictions[args.pred_column] == args.positive_label)
    ].copy()

    merged = false_positives.merge(
        dataset[[args.id_column, args.has_u2_column]],
        on=args.id_column,
        how="left",
        validate="one_to_one",
    )

    has_u2 = normalize_bool(merged[args.has_u2_column])
    total_false_positives = len(merged)
    false_positives_has_u2_false = int((has_u2 == False).sum())  # noqa: E712
    missing_dataset_rows = int(has_u2.isna().sum())

    percentage = (
        100 * false_positives_has_u2_false / total_false_positives
        if total_false_positives
        else 0.0
    )

    print(f"Predictions file: {args.predictions_csv}")
    print(f"Original dataset: {args.dataset}")
    print(f"Total false positives: {total_false_positives}")
    print(f"False positives with has_u2 = false: {false_positives_has_u2_false}")
    print(f"Percentage: {percentage:.2f}%")

    if missing_dataset_rows:
        print(
            "WARNING: "
            f"{missing_dataset_rows} false positives were not found in the dataset."
        )


if __name__ == "__main__":
    main()
