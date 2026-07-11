from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
import pickle



INPUT_PATH = Path("data/processed/stacking_predictions.csv")
OUTPUT_PATH = Path("data/processed/model_metrics_comparison.csv")


predictions = pd.read_csv(INPUT_PATH)

models = {
    "Stacking": "stacking_probability",
    "Logistic Regression": "base__logistic",
    "SVM": "base__svm",
    "Naive Bayes": "base__naive_bayes",
    "XGBoost": "base__xgboost",
}

required_columns = ["true_label", "pred_label", *models.values()]
missing_columns = [
    column for column in required_columns
    if column not in predictions.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

predictions[required_columns] = predictions[required_columns].apply(
    pd.to_numeric,
    errors="coerce",
)

n_before = len(predictions)
predictions = predictions.dropna(subset=required_columns).copy()
n_dropped = n_before - len(predictions)

if n_dropped > 0:
    print(f"Removed {n_dropped} rows containing missing values.")

y_true = predictions["true_label"].astype(int).to_numpy()
y_stacking_pred = predictions["pred_label"].astype(int).to_numpy()

if set(np.unique(y_true)) != {0, 1}:
    raise ValueError(
        "The true_label column must contain both classes 0 and 1."
    )

if not set(np.unique(y_stacking_pred)).issubset({0, 1}):
    raise ValueError(
        "The pred_label column must contain only classes 0 and 1."
    )

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_stacking_pred,
    labels=[0, 1],
).ravel()
stacking_confusion_matrix = {
    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp),
}

results = []

for model_name, probability_column in models.items():
    y_probability = predictions[probability_column].to_numpy(dtype=float)

    if np.any((y_probability < 0) | (y_probability > 1)):
        raise ValueError(
            f"The column {probability_column} contains probabilities "
            "outside the interval [0, 1]."
        )

    # Avoid log loss issues by clipping probabilities to a small range away from 0 and 1
    y_probability_clipped = np.clip(
        y_probability,
        1e-15,
        1 - 1e-15,
    )

    results.append(
        {
            "Model": model_name,
            "ROC-AUC": roc_auc_score(y_true, y_probability),
            "PR-AUC": average_precision_score(y_true, y_probability),
            "Brier": brier_score_loss(y_true, y_probability),
            "Log loss": log_loss(
                y_true,
                y_probability_clipped,
                labels=[0, 1],
            ),
        }
    )

metrics_table = pd.DataFrame(results)
confusion_columns = list(stacking_confusion_matrix)

for column in confusion_columns:
    metrics_table[column] = pd.Series(
        [pd.NA] * len(metrics_table),
        dtype="Int64",
    )

metrics_table.loc[
    metrics_table["Model"].eq("Stacking"),
    confusion_columns,
] = list(stacking_confusion_matrix.values())

metrics_table.to_csv(
    OUTPUT_PATH,
    index=False,
    float_format="%.4f",
)

print(metrics_table.round(4).to_string(index=False))
print(f"\nTable saved in: {OUTPUT_PATH.resolve()}")


with open("data/processed/stacking_base_models.pkl", "rb") as f:
    saved = pickle.load(f)

for model_name, grid in saved["base_models"].items():
    print(model_name)
    print(grid.best_params_)
    print(grid.best_score_)
