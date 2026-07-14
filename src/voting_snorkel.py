from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from data_split import load_merge_and_split
from voting import (
    OUT_MODEL,
    load_saved_voting_model,
    predict_with_saved_voting_model,
)


SNORKEL_LABELS_PATH = Path("data/processed/labels_snorkel.csv")
OUT_PREDICTIONS = Path("data/processed/voting_predictions_snorkel_on_original_test.csv")


def compute_metrics(y_true, y_pred, y_proba):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "brier_score": brier_score_loss(y_true, y_proba),
        "log_loss": log_loss(y_true, y_proba, labels=[0, 1]),
    }

    return metrics


def main():
    # 1. Reconstruct the original train/test split.
    # This must use the same dataset, original labels, random_state and test_size
    # used when the saved model was trained.
    (
        X_train,
        X_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
    ) = load_merge_and_split()

    print(f"\nOriginal X_test shape: {X_test.shape}")
    print(f"Original test ids: {len(ids_test)}")

    # 2. Build a test dataframe with the original test features + conversation_id.
    X_test_original = X_test.copy().reset_index(drop=True)
    ids_test = pd.Series(ids_test).reset_index(drop=True)

    test_df = X_test_original.copy()
    test_df.insert(0, "conversation_id", ids_test.values)

    # To avoid merge problems if conversation_id is read with different types
    test_df["conversation_id"] = test_df["conversation_id"].astype(str)

    # 3. Load Snorkel labels.
    labels_snorkel = pd.read_csv(SNORKEL_LABELS_PATH, encoding="utf-8-sig")

    print(f"\nSnorkel labels shape: {labels_snorkel.shape}")
    print(f"Snorkel labels columns: {labels_snorkel.columns.tolist()}")

    required_cols = ["conversation_id", "refinement"]
    missing = [c for c in required_cols if c not in labels_snorkel.columns]

    if missing:
        raise ValueError(f"Missing required columns in Snorkel labels: {missing}")

    labels_snorkel = labels_snorkel[required_cols].copy()
    labels_snorkel = labels_snorkel.dropna(subset=["refinement"])
    labels_snorkel["conversation_id"] = labels_snorkel["conversation_id"].astype(str)
    labels_snorkel["refinement"] = labels_snorkel["refinement"].astype(int)

    if labels_snorkel["conversation_id"].duplicated().any():
        duplicated_ids = labels_snorkel.loc[
            labels_snorkel["conversation_id"].duplicated(),
            "conversation_id",
        ].head(10)

        raise ValueError(
            "Duplicated conversation_id values found in labels_snorkel.csv. "
            f"Examples: {duplicated_ids.tolist()}"
        )

    print("\nSnorkel label distribution on full Snorkel file:")
    print(labels_snorkel["refinement"].value_counts())

    print("\nSnorkel label distribution on full Snorkel file (%):")
    print((labels_snorkel["refinement"].value_counts(normalize=True) * 100).round(2))

    # 4. Keep all conversations from the original test set.
    # If a test observation has no Snorkel label, assign refinement = 0.
    test_snorkel = test_df.merge(
        labels_snorkel,
        on="conversation_id",
        how="left",
    )

    print(f"\nOriginal test set size: {len(test_df)}")
    print(f"Test set size after left merge with Snorkel labels: {len(test_snorkel)}")

    if test_snorkel.empty:
        raise ValueError(
            "The test dataframe is empty after merge. "
            "Check conversation_id alignment."
        )

    missing_test_labels = test_snorkel["refinement"].isna().sum()

    print(
        f"\nOriginal test observations without a Snorkel label: {missing_test_labels}"
    )

    if missing_test_labels > 0:
        print(
            "These observations will be assigned refinement = 0."
        )

    # Assign 0 to observations without a Snorkel label
    test_snorkel["refinement"] = test_snorkel["refinement"].fillna(0).astype(int)

    print("\nFinal Snorkel label distribution inside original test set:")
    print(test_snorkel["refinement"].value_counts())

    print("\nFinal Snorkel label distribution inside original test set (%):")
    print((test_snorkel["refinement"].value_counts(normalize=True) * 100).round(2))

    # 5. Load saved voting model.
    model_bundle = load_saved_voting_model(OUT_MODEL)

    print(f"\nLoaded saved voting model from: {OUT_MODEL}")
    print(f"Models: {model_bundle['model_names']}")
    print(f"Weights: {model_bundle['weights']}")
    print(f"Threshold: {model_bundle['threshold']}")

    # 6. Predict only on the original test-set observations that have Snorkel labels.
    predictions = predict_with_saved_voting_model(
        model_bundle=model_bundle,
        X_new=test_snorkel,
        return_base_probabilities=True,
    )

    # 7. Add identifiers and true Snorkel labels.
    predictions.insert(0, "conversation_id", test_snorkel["conversation_id"].values)
    predictions["true_label_snorkel"] = test_snorkel["refinement"].values

    # Optional: keep also the original test labels used in the old experiment.
    # These are not used for evaluation here, but can be useful for comparison.
    y_test_original = pd.Series(y_test).reset_index(drop=True)
    original_label_map = pd.DataFrame(
        {
            "conversation_id": ids_test.astype(str),
            "true_label_original": y_test_original.astype(int),
        }
    )

    predictions = predictions.merge(
        original_label_map,
        on="conversation_id",
        how="left",
    )

    # 8. Compute metrics against Snorkel labels.
    y_true = predictions["true_label_snorkel"]
    y_pred = predictions["pred_label"]
    y_proba = predictions["voting_probability"]

    metrics = compute_metrics(y_true, y_pred, y_proba)

    print("\nMetrics on Snorkel labels, restricted to the original test set:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, digits=4))

    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    # 9. Save predictions.
    OUT_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUT_PREDICTIONS, index=False, encoding="utf-8-sig")

    print(f"\nSaved predictions to: {OUT_PREDICTIONS}")


if __name__ == "__main__":
    main()