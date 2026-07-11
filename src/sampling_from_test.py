"""
Inspect high-confidence false positives from a final predictions CSV.

Given a predictions file, this module prints the top predicted refinements
with the highest probability for false positives and true positives, together
with the associated U2 text.
"""

from pathlib import Path
import argparse
import textwrap

import pandas as pd


DATASET_PATH = Path("data/processed/dataset_full.parquet")
DEFAULT_PREDICTIONS_PATH = Path(
    "data/processed/stacking_predictions.csv"
)

ID_COLUMN = "conversation_id"
TRUE_LABEL_COLUMN = "true_label"
PRED_LABEL_COLUMN = "pred_label"
POSITIVE_LABEL = 1
DEFAULT_TOP_N = 3
PROBABILITY_COLUMN_CANDIDATES = [
    "stacking_probability",
    "xgboost_probability",
    "voting_probability",
    "refinement_probability",
    "probability",
]


def _read_table(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")

    if suffix == ".parquet":
        return pd.read_parquet(path)

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(
        f"Unsupported file format {suffix!r}. Use CSV, Parquet, or Excel."
    )


def _infer_probability_column(predictions, probability_column=None):
    if probability_column is not None:
        if probability_column not in predictions.columns:
            raise ValueError(
                f"Probability column {probability_column!r} not found. "
                f"Available columns: {list(predictions.columns)}"
            )

        return probability_column

    for column in PROBABILITY_COLUMN_CANDIDATES:
        if column in predictions.columns:
            return column

    probability_like_columns = [
        column
        for column in predictions.columns
        if "prob" in column.lower()
    ]

    if len(probability_like_columns) == 1:
        return probability_like_columns[0]

    raise ValueError(
        "Could not infer the probability column. Pass --probability-column. "
        f"Probability-like columns found: {probability_like_columns}"
    )


def _load_u2_text(dataset_path=DATASET_PATH):
    dataset = _read_table(dataset_path)
    required_columns = [ID_COLUMN, "u2_text"]
    missing_columns = [
        column for column in required_columns
        if column not in dataset.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_path} is missing required columns: {missing_columns}"
        )

    return dataset[required_columns].drop_duplicates(subset=[ID_COLUMN])


def _top_predicted_refinements(
    predictions,
    probability_column,
    top_n,
    positive_label,
    true_positive,
):
    if true_positive:
        mask = (
            (predictions[PRED_LABEL_COLUMN] == positive_label)
            & (predictions[TRUE_LABEL_COLUMN] == positive_label)
        )
    else:
        mask = (
            (predictions[PRED_LABEL_COLUMN] == positive_label)
            & (predictions[TRUE_LABEL_COLUMN] != positive_label)
        )

    return predictions[mask].copy().sort_values(
        probability_column,
        ascending=False,
    ).head(top_n)


def _attach_u2_text(samples, dataset_path, probability_column):
    if samples.empty:
        return samples.assign(u2_text=pd.Series(dtype=object))

    text_data = _load_u2_text(dataset_path)
    sampled = samples.merge(
        text_data,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
    )

    missing_text = sampled["u2_text"].isna()
    if missing_text.any():
        missing_ids = sampled.loc[missing_text, ID_COLUMN].tolist()
        raise ValueError(
            "Could not find u2_text for some sampled conversation_ids: "
            f"{missing_ids}"
        )

    return sampled[
        [
            ID_COLUMN,
            TRUE_LABEL_COLUMN,
            PRED_LABEL_COLUMN,
            probability_column,
            "u2_text",
        ]
    ]


def top_refinement_samples(
    predictions_path=DEFAULT_PREDICTIONS_PATH,
    dataset_path=DATASET_PATH,
    probability_column=None,
    top_n=DEFAULT_TOP_N,
    positive_label=POSITIVE_LABEL,
):
    """
    Return top false-positive and true-positive refinements by probability.

    False positives have pred_label == positive_label and true_label !=
    positive_label. True positives have both labels equal to positive_label.
    """

    predictions = _read_table(predictions_path)
    required_prediction_columns = [
        ID_COLUMN,
        TRUE_LABEL_COLUMN,
        PRED_LABEL_COLUMN,
    ]
    missing_prediction_columns = [
        column for column in required_prediction_columns
        if column not in predictions.columns
    ]

    if missing_prediction_columns:
        raise ValueError(
            f"{predictions_path} is missing required columns: "
            f"{missing_prediction_columns}"
        )

    probability_column = _infer_probability_column(
        predictions,
        probability_column=probability_column,
    )

    predictions = predictions.copy()
    predictions[TRUE_LABEL_COLUMN] = pd.to_numeric(
        predictions[TRUE_LABEL_COLUMN],
        errors="raise",
    ).astype(int)
    predictions[PRED_LABEL_COLUMN] = pd.to_numeric(
        predictions[PRED_LABEL_COLUMN],
        errors="raise",
    ).astype(int)
    predictions[probability_column] = pd.to_numeric(
        predictions[probability_column],
        errors="raise",
    )

    false_positives = _top_predicted_refinements(
        predictions=predictions,
        probability_column=probability_column,
        top_n=top_n,
        positive_label=positive_label,
        true_positive=False,
    )
    true_positives = _top_predicted_refinements(
        predictions=predictions,
        probability_column=probability_column,
        top_n=top_n,
        positive_label=positive_label,
        true_positive=True,
    )

    false_positives = _attach_u2_text(
        false_positives,
        dataset_path=dataset_path,
        probability_column=probability_column,
    )
    true_positives = _attach_u2_text(
        true_positives,
        dataset_path=dataset_path,
        probability_column=probability_column,
    )

    _print_samples(
        title="False positives",
        sampled=false_positives,
        probability_column=probability_column,
        predictions_path=predictions_path,
    )
    _print_samples(
        title="True positives",
        sampled=true_positives,
        probability_column=probability_column,
        predictions_path=predictions_path,
    )

    return {
        "false_positives": false_positives,
        "true_positives": true_positives,
    }


def top_false_positive_refinements(*args, **kwargs):
    """
    Backward-compatible wrapper returning only the false-positive sample.
    """

    return top_refinement_samples(*args, **kwargs)["false_positives"]


def _print_samples(title, sampled, probability_column, predictions_path):
    print("=" * 80)
    print(title)
    print(f"\nSource predictions: {predictions_path}")
    print(f"Probability column: {probability_column}")
    print(f"Selected rows: {len(sampled)}\n")

    if sampled.empty:
        print(f"No {title.lower()} refinement predictions found.\n")
        return

    for rank, row in enumerate(sampled.itertuples(index=False), start=1):
        row_dict = row._asdict()
        probability = row_dict[probability_column]

        print("=" * 80)
        print(f"{rank}. conversation_id: {row_dict[ID_COLUMN]}")
        print(f"Probability: {probability:.6f}")
        print(f"true_label: {row_dict[TRUE_LABEL_COLUMN]}")
        print(f"pred_label: {row_dict[PRED_LABEL_COLUMN]}")
        print("\nU2:")
        print(textwrap.fill(str(row_dict["u2_text"]), width=100))
        print()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Print top false-positive and true-positive refinement predictions with U2."
        )
    )
    parser.add_argument(
        "--predictions-path",
        default=DEFAULT_PREDICTIONS_PATH,
        type=Path,
        help="Final predictions CSV/Parquet/Excel file.",
    )
    parser.add_argument(
        "--dataset-path",
        default=DATASET_PATH,
        type=Path,
        help="Dataset containing conversation_id and u2_text.",
    )
    parser.add_argument(
        "--probability-column",
        default=None,
        help="Probability column. If omitted, it is inferred.",
    )
    parser.add_argument(
        "--top-n",
        default=DEFAULT_TOP_N,
        type=int,
        help="Number of rows to print.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    top_refinement_samples(
        predictions_path=args.predictions_path,
        dataset_path=args.dataset_path,
        probability_column=args.probability_column,
        top_n=args.top_n,
    )


if __name__ == "__main__":
    main()
