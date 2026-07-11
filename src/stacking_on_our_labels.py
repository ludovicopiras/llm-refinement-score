"""
Evaluate the saved stacking meta-model on our manual labels.

Expected input labels file:
    conversation_id, refinement

The script does not create a new train/test split. It reuses the exact TEST
conversation_ids and base-model probabilities saved by stacking.py in
stacking_predictions.csv, then evaluates the saved meta-model against the new
labels. If the labels file is partial, missing conversation_ids from the
original dataset are treated as true_label = 0.
"""

from pathlib import Path
import argparse
import pickle

import pandas as pd
from sklearn.metrics import confusion_matrix

from data_split import DATA_PATH
from stacking import (
    OUT_META_MODEL,
    OUT_PREDICTIONS,
    POSITIVE_LABEL,
    _compute_metrics,
    _positive_proba,
)


OUR_LABELS_PATH = Path("data/processed/our_labels.csv")
DATASET_PATH = DATA_PATH
OUTPUT_PREDICTIONS_PATH = Path(
    "data/processed/stacking_on_our_labels_predictions.csv"
)
OUTPUT_METRICS_PATH = Path(
    "data/processed/stacking_on_our_labels_metrics.csv"
)

ID_COLUMN = "conversation_id"
LABEL_COLUMN = "refinment"
LABEL_COLUMN_ALIASES = ["refinment", "refinement"]
REQUIRE_FULL_TEST_COVERAGE = True


def _read_table(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")

    if suffix == ".parquet":
        return pd.read_parquet(path)

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(
        f"Unsupported input format {suffix!r}. Use CSV, Parquet, or Excel."
    )


def load_our_labels(labels_path, label_column=LABEL_COLUMN):
    """
    Load a partial labels file and normalize its label column to true_label.
    """

    labels = _read_table(labels_path)

    if ID_COLUMN not in labels.columns:
        raise ValueError(f"Missing required column: {ID_COLUMN!r}")

    candidate_label_columns = [
        label_column,
        *LABEL_COLUMN_ALIASES,
    ]
    label_column_found = next(
        (
            column
            for column in candidate_label_columns
            if column in labels.columns
        ),
        None,
    )

    if label_column_found is None:
        raise ValueError(
            "Missing label column. Expected one of: "
            f"{sorted(set(candidate_label_columns))}"
        )

    labels = labels[[ID_COLUMN, label_column_found]].copy()
    labels = labels.rename(columns={label_column_found: "true_label"})
    labels = labels.dropna(subset=[ID_COLUMN, "true_label"])

    duplicated_ids = labels[ID_COLUMN].duplicated(keep=False)
    if duplicated_ids.any():
        duplicated_examples = labels.loc[duplicated_ids, ID_COLUMN].head(10).tolist()
        raise ValueError(
            "The labels file contains duplicated conversation_id values. "
            f"Examples: {duplicated_examples}"
        )

    labels["true_label"] = pd.to_numeric(
        labels["true_label"],
        errors="raise",
    ).astype(int)

    invalid_labels = sorted(set(labels["true_label"]) - {0, 1})
    if invalid_labels:
        raise ValueError(
            f"The label column must contain only 0/1 values. Found: {invalid_labels}"
        )

    return labels


def load_dataset_conversation_ids(dataset_path=DATASET_PATH):
    """
    Load the conversation_id universe from the dataset used by stacking.py.
    """

    dataset = _read_table(dataset_path)

    if ID_COLUMN not in dataset.columns:
        raise ValueError(f"{dataset_path} is missing {ID_COLUMN!r}.")

    ids = dataset[[ID_COLUMN]].dropna().drop_duplicates().copy()

    if ids.empty:
        raise ValueError(f"{dataset_path} contains no valid {ID_COLUMN} values.")

    return ids


def complete_labels_with_dataset_universe(
    labels_path,
    dataset_path=DATASET_PATH,
    label_column=LABEL_COLUMN,
):
    """
    Merge partial labels with the full dataset universe.

    Labels explicitly present in our_labels.csv are preserved. Conversations
    missing from that file are assigned true_label = 0, then checked.
    """

    partial_labels = load_our_labels(labels_path, label_column=label_column)
    dataset_ids = load_dataset_conversation_ids(dataset_path)

    labels = dataset_ids.merge(
        partial_labels,
        on=ID_COLUMN,
        how="left",
        indicator=True,
        validate="one_to_one",
    )

    missing_from_labels = labels["_merge"].eq("left_only")
    labels.loc[missing_from_labels, "true_label"] = 0

    missing_values_after_fill = labels["true_label"].isna().sum()
    if missing_values_after_fill:
        raise ValueError(
            "Some labels are still missing after filling absent conversations "
            f"with 0: {missing_values_after_fill}"
        )

    labels["true_label"] = labels["true_label"].astype(int)

    defaulted_labels = labels.loc[missing_from_labels, "true_label"]
    if not defaulted_labels.eq(0).all():
        raise ValueError(
            "Expected all conversations missing from our_labels.csv to receive "
            "label 0, but found non-zero values after the merge."
        )

    labels_not_in_dataset = sorted(
        set(partial_labels[ID_COLUMN]) - set(dataset_ids[ID_COLUMN])
    )
    if labels_not_in_dataset:
        print(
            f"Ignoring {len(labels_not_in_dataset)} labels whose conversation_id "
            "is not present in the dataset used by stacking.py."
        )

    print(
        f"Loaded {len(partial_labels)} explicit labels from {labels_path}; "
        f"defaulted {int(missing_from_labels.sum())} dataset conversations to 0."
    )
    print("Verified: all conversations missing from our_labels.csv have label 0.")

    return labels[[ID_COLUMN, "true_label"]]


def load_saved_meta_model(meta_model_path=OUT_META_MODEL):
    """
    Load the fitted stacking meta-model and its stored threshold.
    """

    meta_model_path = Path(meta_model_path)

    if not meta_model_path.exists():
        raise FileNotFoundError(
            f"Saved stacking meta-model not found: {meta_model_path}. "
            "Run src/stacking.py first."
        )

    with meta_model_path.open("rb") as f:
        bundle = pickle.load(f)

    required_keys = ["meta_model", "base_model_names", "threshold"]
    missing_keys = [key for key in required_keys if key not in bundle]

    if missing_keys:
        raise ValueError(
            f"Saved meta-model bundle is missing keys: {missing_keys}"
        )

    return bundle


def build_meta_features(stacking_predictions, base_model_names):
    """
    Convert base__ columns from stacking_predictions.csv to the feature names
    expected by the saved meta-model.
    """

    missing_columns = [
        f"base__{model_name}"
        for model_name in base_model_names
        if f"base__{model_name}" not in stacking_predictions.columns
    ]

    if missing_columns:
        raise ValueError(
            "stacking_predictions.csv is missing base probability columns: "
            f"{missing_columns}"
        )

    return pd.DataFrame(
        {
            model_name: stacking_predictions[f"base__{model_name}"].to_numpy(
                dtype=float
            )
            for model_name in base_model_names
        },
        index=stacking_predictions.index,
    )


def _check_test_coverage(
    stacking_predictions,
    labels,
    require_full_test_coverage=REQUIRE_FULL_TEST_COVERAGE,
):
    test_ids = set(stacking_predictions[ID_COLUMN])
    label_ids = set(labels[ID_COLUMN])
    missing_ids = sorted(test_ids - label_ids)
    extra_ids = sorted(label_ids - test_ids)

    if missing_ids and require_full_test_coverage:
        raise ValueError(
            "The labels file does not cover the full stacking TEST set. "
            f"Missing {len(missing_ids)} of {len(test_ids)} test IDs. "
            f"Examples: {missing_ids[:10]}"
        )

    if missing_ids:
        print(
            "Warning: evaluating on a subset because the labels file is missing "
            f"{len(missing_ids)} of {len(test_ids)} stacking TEST IDs."
        )

    if extra_ids:
        print(
            f"Ignoring {len(extra_ids)} completed dataset labels whose "
            "conversation_id is not in the stacking TEST set."
        )


def _metrics_table(y_true, y_probability, threshold):
    metrics, y_pred = _compute_metrics(y_true, y_probability, threshold)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return (
        pd.DataFrame(
            [
                {
                    "split": "stacking_test_on_our_labels",
                    "threshold": threshold,
                    **metrics,
                    "TN": int(tn),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TP": int(tp),
                }
            ]
        ),
        y_pred,
    )


def evaluate_stacking_on_our_labels(
    labels_path=OUR_LABELS_PATH,
    dataset_path=DATASET_PATH,
    stacking_predictions_path=OUT_PREDICTIONS,
    meta_model_path=OUT_META_MODEL,
    output_predictions_path=OUTPUT_PREDICTIONS_PATH,
    output_metrics_path=OUTPUT_METRICS_PATH,
    label_column=LABEL_COLUMN,
    require_full_test_coverage=REQUIRE_FULL_TEST_COVERAGE,
):
    """
    Re-evaluate the saved stacking meta-model on the original stacking TEST set,
    replacing the old labels with our new labels.
    """

    labels = complete_labels_with_dataset_universe(
        labels_path=labels_path,
        dataset_path=dataset_path,
        label_column=label_column,
    )
    stacking_predictions = pd.read_csv(
        stacking_predictions_path,
        encoding="utf-8-sig",
    )

    if ID_COLUMN not in stacking_predictions.columns:
        raise ValueError(
            f"{stacking_predictions_path} is missing {ID_COLUMN!r}."
        )

    stacking_predictions = stacking_predictions.rename(
        columns={
            "true_label": "stacking_original_true_label",
            "pred_label": "stacking_original_pred_label",
            "stacking_probability": "stacking_original_probability",
        }
    )

    _check_test_coverage(
        stacking_predictions=stacking_predictions,
        labels=labels,
        require_full_test_coverage=require_full_test_coverage,
    )

    bundle = load_saved_meta_model(meta_model_path)
    meta_model = bundle["meta_model"]
    base_model_names = bundle["base_model_names"]
    threshold = float(bundle["threshold"])
    positive_label = bundle.get("positive_label", POSITIVE_LABEL)

    evaluation_data = stacking_predictions.merge(
        labels,
        on=ID_COLUMN,
        how="inner",
        validate="one_to_one",
    )

    if evaluation_data.empty:
        raise ValueError(
            "No overlap between the new labels and the stacking TEST set."
        )

    X_meta = build_meta_features(evaluation_data, base_model_names)
    stacking_probability = _positive_proba(
        meta_model,
        X_meta,
        positive_label=positive_label,
    )

    y_true = evaluation_data["true_label"].astype(int).to_numpy()
    metrics_table, y_pred = _metrics_table(
        y_true=y_true,
        y_probability=stacking_probability,
        threshold=threshold,
    )

    output_predictions = pd.DataFrame(
        {
            ID_COLUMN: evaluation_data[ID_COLUMN].values,
            "true_label": y_true,
            "pred_label": y_pred,
            "stacking_probability": stacking_probability,
            "threshold": threshold,
            "stacking_original_true_label": evaluation_data.get(
                "stacking_original_true_label",
                pd.NA,
            ),
            "stacking_original_pred_label": evaluation_data.get(
                "stacking_original_pred_label",
                pd.NA,
            ),
            "stacking_original_probability": evaluation_data.get(
                "stacking_original_probability",
                pd.NA,
            ),
        }
    )
    output_predictions = pd.concat(
        [
            output_predictions,
            evaluation_data[
                [f"base__{model_name}" for model_name in base_model_names]
            ].reset_index(drop=True),
        ],
        axis=1,
    )
    output_predictions = output_predictions.sort_values(
        "stacking_probability",
        ascending=False,
    )

    output_predictions_path = Path(output_predictions_path)
    output_metrics_path = Path(output_metrics_path)
    output_predictions_path.parent.mkdir(parents=True, exist_ok=True)
    output_metrics_path.parent.mkdir(parents=True, exist_ok=True)

    output_predictions.to_csv(
        output_predictions_path,
        index=False,
        encoding="utf-8-sig",
    )
    metrics_table.to_csv(
        output_metrics_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nEvaluation rows:")
    print(f"{len(evaluation_data)} / {len(stacking_predictions)} stacking TEST rows")
    print("\nMetrics on our labels:")
    print(metrics_table.round(4).to_string(index=False))
    print(f"\nSaved predictions to: {output_predictions_path}")
    print(f"Saved metrics to: {output_metrics_path}")

    return {
        "predictions": output_predictions,
        "metrics": metrics_table,
        "meta_model": meta_model,
        "base_model_names": base_model_names,
        "threshold": threshold,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the saved stacking meta-model on a labels file containing "
            "conversation_id and refinment."
        )
    )
    parser.add_argument(
        "--labels-path",
        default=OUR_LABELS_PATH,
        type=Path,
        help="CSV/Parquet/Excel file with conversation_id and refinment.",
    )
    parser.add_argument(
        "--label-column",
        default=LABEL_COLUMN,
        help="Name of the label column. Defaults to refinment.",
    )
    parser.add_argument(
        "--dataset-path",
        default=DATASET_PATH,
        type=Path,
        help="Dataset used by stacking.py; missing labels are filled from this ID universe.",
    )
    parser.add_argument(
        "--allow-partial-test-coverage",
        action="store_true",
        help="Evaluate on the labelled subset if some stacking TEST IDs are missing.",
    )
    parser.add_argument(
        "--stacking-predictions-path",
        default=OUT_PREDICTIONS,
        type=Path,
        help="TEST predictions produced by src/stacking.py.",
    )
    parser.add_argument(
        "--meta-model-path",
        default=OUT_META_MODEL,
        type=Path,
        help="Saved stacking meta-model pickle produced by src/stacking.py.",
    )
    parser.add_argument(
        "--output-predictions-path",
        default=OUTPUT_PREDICTIONS_PATH,
        type=Path,
        help="Where to save predictions with our labels.",
    )
    parser.add_argument(
        "--output-metrics-path",
        default=OUTPUT_METRICS_PATH,
        type=Path,
        help="Where to save metrics with our labels.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    evaluate_stacking_on_our_labels(
        labels_path=args.labels_path,
        dataset_path=args.dataset_path,
        stacking_predictions_path=args.stacking_predictions_path,
        meta_model_path=args.meta_model_path,
        output_predictions_path=args.output_predictions_path,
        output_metrics_path=args.output_metrics_path,
        label_column=args.label_column,
        require_full_test_coverage=not args.allow_partial_test_coverage,
    )


if __name__ == "__main__":
    main()
